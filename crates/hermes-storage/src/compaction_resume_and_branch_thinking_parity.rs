//! Cold resume counts and the retired signed thinking a branch inherits.
//!
//! A branch replays its parent's transcript, so the signed thinking the parent
//! retired at a committed compaction, or had refused, must not go out again on
//! the branch's first request. Both store paths that create a branch child
//! ([`create_session`] with the branch marker, and the canonical branch receipt
//! built by [`branch_in_transaction`]) copy the parent's set in the transaction
//! that creates the child, through one owner ([`branch_model_config`]). Reset
//! and delegate children copy no transcript and start with none. A review fork
//! that replays the parent's rows without a store of its own inherits the set
//! as a detached copy ([`inherit_rejected_thinking_on`]).
//!
//! A cold resume has no live session since the restart, so the stored row is
//! the only witness of the conversation's compactions. The resume snapshot
//! reports `max(live, stored)` ([`snapshot_usage_on`]) beside the row's real
//! token totals.
//!
//! The statements read and write the reference `sessions` and `messages`
//! shape ([`init_reference_schema`]): `model_config` JSON text, the
//! `parent_session_id` lineage, `end_reason`, and `compression_count`.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::time::{SystemTime, UNIX_EPOCH};

use hermes_core::{HermesError, HermesResult};
use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};
use serde_json::{Map, Value};

use crate::worker_exec_id_and_store_identity_parity::local_identity;

/// Session `model_config` key holding the retired and rejected signed-thinking
/// fingerprints.
pub const ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY: &str = "_anthropic_rejected_thinking";

/// The `model_config` keys a branch child starts with, copied from its parent.
///
/// The branch copies the parent's transcript, so the blocks a committed
/// compaction or a signature refusal retired would otherwise go out again on
/// its first request. The copy is detached: what the branch learns later never
/// reaches the parent.
pub const BRANCH_MODEL_CONFIG_KEYS: &[&str] = &[ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY];

/// Conversation-level keys a compression continuation carries over from its
/// parent. A branch, reset, or delegate is its own conversation and carries
/// none.
pub const CONVERSATION_MODEL_CONFIG_KEYS: &[&str] = &[
    "onboarding_run",
    "prompt_refresh_epoch",
    "_chat_adopted",
    "cron_inbox",
    "cron_inbox_continued",
    "_worktrees",
];

/// Marker naming the row a branch was forked from.
pub const BRANCHED_FROM_KEY: &str = "_branched_from";

/// Marker naming the newest message row a canonical branch receipt copied.
pub const FORK_AFTER_ROW_ID_KEY: &str = "_fork_after_row_id";

/// Marker naming the row a reset continues from.
pub const RESET_FROM_KEY: &str = "_reset_from";

/// Marker naming the row a delegate runs for.
pub const DELEGATE_FROM_KEY: &str = "_delegate_from";

/// End reason of a parent whose child continues its compacted transcript.
pub const COMPRESSION_END_REASON: &str = "compression";

/// Title source of a title the requester chose.
pub const TITLE_SOURCE_USER: &str = "user";

/// Defensive bound on one compression-chain walk.
const CHAIN_CAP: usize = 1000;

/// The reference `sessions` and `messages` tables this module reads and writes.
///
/// `sessions` carries the `model_config` JSON text, the lineage link, the end
/// reason, the stored compaction count, and the usage counters a resume
/// snapshot reports. `messages` carries the rows a branch copies.
const REFERENCE_SCHEMA_SQL: &str = "
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    created_source TEXT NULL,
    title TEXT NULL,
    title_source TEXT NULL,
    model TEXT NULL,
    model_config TEXT NULL,
    session_key TEXT NULL,
    parent_session_id TEXT NULL,
    cwd TEXT NULL,
    end_reason TEXT NULL,
    ended_at REAL NULL,
    compression_count INTEGER NULL,
    message_count INTEGER NOT NULL DEFAULT 0,
    tool_call_count INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
    api_call_count INTEGER NOT NULL DEFAULT 0,
    started_at REAL NOT NULL,
    last_activity_at REAL NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    tool_calls TEXT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    compacted INTEGER NOT NULL DEFAULT 0,
    timestamp REAL NULL
);
";

/// One hop of a compression-chain walk: the child that continues a parent
/// whose transcript was compacted.
const CHAIN_STEP_SQL: &str = "
SELECT child.id
FROM sessions AS child
JOIN sessions AS parent ON parent.id = child.parent_session_id
WHERE child.parent_session_id = ?1
  AND child.id <> ?1
  AND parent.end_reason = 'compression'
  AND child.session_key IS parent.session_key
  AND json_extract(child.model_config, '$._branched_from') IS NULL
  AND json_extract(child.model_config, '$._delegate_from') IS NULL
  AND json_extract(child.model_config, '$._reset_from') IS NULL
ORDER BY child.started_at, child.id
LIMIT 1
";

/// Keep-existing constructor upsert of one session row.
const UPSERT_SESSION_SQL: &str = "
INSERT INTO sessions (
    id, source, created_source, model, model_config, session_key,
    parent_session_id, cwd, started_at
) VALUES (
    ?1, ?2, ?2, ?3, ?4, ?5, ?6,
    COALESCE(?7, (SELECT parent.cwd FROM sessions parent WHERE parent.id = ?6)),
    ?8
)
ON CONFLICT(id) DO UPDATE SET
    source = CASE
        WHEN sessions.source = 'unknown'
        THEN COALESCE(excluded.source, 'unknown')
        ELSE sessions.source
    END,
    model = COALESCE(sessions.model, excluded.model),
    model_config = CASE
        WHEN excluded.model_config IS NOT NULL
             AND json_type(sessions.model_config, '$._reset_from') IS NOT NULL
             AND json_remove(sessions.model_config, '$._reset_from') = '{}'
        THEN json_set(
            json_remove(excluded.model_config, '$._delegate_from'),
            '$._reset_from',
            json_extract(sessions.model_config, '$._reset_from')
        )
        ELSE COALESCE(sessions.model_config, excluded.model_config)
    END,
    session_key = COALESCE(sessions.session_key, excluded.session_key),
    parent_session_id = COALESCE(sessions.parent_session_id, excluded.parent_session_id),
    cwd = COALESCE(sessions.cwd, excluded.cwd),
    created_source = CASE
        WHEN COALESCE(sessions.created_source, '') IN ('', 'unknown', 'local')
        THEN COALESCE(NULLIF(excluded.created_source, 'local'), sessions.created_source)
        ELSE sessions.created_source
    END
";

/// Create the reference `sessions` and `messages` tables this module's
/// statements read and write.
///
/// Call it on a fresh connection before the other functions. A table that
/// already exists is left as it is, so a store whose `sessions` table predates
/// the `model_config`, `end_reason`, or `compression_count` columns keeps its
/// shape and the statements answer a storage error for the missing column.
///
/// # Errors
///
/// Returns any SQLite error produced while creating the tables.
pub fn init_reference_schema(connection: &Connection) -> rusqlite::Result<()> {
    connection.execute_batch(REFERENCE_SCHEMA_SQL)
}

/// The fork marker a child carries in `model_config`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SessionLineageKind {
    /// No fork marker: a plain child row.
    #[default]
    Unmarked,
    /// A run on behalf of its parent.
    Delegate,
    /// A fork that replays the parent's transcript.
    Branch,
    /// A fresh start that keeps only the lineage link.
    Reset,
}

impl SessionLineageKind {
    /// The marker key this kind writes, naming the parent row.
    #[must_use]
    pub const fn marker(self) -> Option<&'static str> {
        match self {
            Self::Unmarked => None,
            Self::Delegate => Some(DELEGATE_FROM_KEY),
            Self::Branch => Some(BRANCHED_FROM_KEY),
            Self::Reset => Some(RESET_FROM_KEY),
        }
    }
}

/// Creation command for one session row.
#[derive(Debug, Clone, Default)]
pub struct NewSession {
    /// Id of the row to create; must not be empty.
    pub session_id: String,
    /// Creating surface label; must not be empty.
    pub source: String,
    /// Route name the row starts on, when the creator chose one.
    pub model: Option<String>,
    /// Working directory the row starts with.
    pub cwd: Option<String>,
    /// Routing key the row answers on.
    pub session_key: Option<String>,
    /// The row this one continues or forks from.
    pub parent_session_id: Option<String>,
    /// The fork marker the child writes.
    pub lineage_kind: SessionLineageKind,
    /// The creator's own `model_config` keys, read as an object.
    pub model_config: Option<Map<String, Value>>,
}

impl NewSession {
    /// Refuse an empty id or source, and a marked child without a parent.
    ///
    /// # Errors
    ///
    /// Returns a validation error for an empty id or source, or for a lineage
    /// kind other than [`SessionLineageKind::Unmarked`] without a parent.
    pub fn validate(&self) -> HermesResult<()> {
        if self.session_id.is_empty() {
            return Err(HermesError::Validation(
                "NewSession session_id must not be empty".to_owned(),
            ));
        }
        if self.source.is_empty() {
            return Err(HermesError::Validation(
                "NewSession source must not be empty".to_owned(),
            ));
        }
        if self.lineage_kind != SessionLineageKind::Unmarked
            && self.parent_session_id.as_deref().is_none_or(str::is_empty)
        {
            return Err(HermesError::Validation(format!(
                "lineage kind {} requires parent_session_id",
                self.lineage_kind_name()
            )));
        }
        Ok(())
    }

    fn lineage_kind_name(&self) -> &'static str {
        match self.lineage_kind {
            SessionLineageKind::Unmarked => "none",
            SessionLineageKind::Delegate => "delegate",
            SessionLineageKind::Branch => "branch",
            SessionLineageKind::Reset => "reset",
        }
    }
}

/// Upsert the row of `spec` and return its id in one `IMMEDIATE` transaction.
///
/// The keep-existing constructor upsert runs inside the transaction: an
/// existing row keeps every column an earlier writer set, and a new branch
/// child starts with its parent's [`BRANCH_MODEL_CONFIG_KEYS`].
///
/// # Errors
///
/// Returns a validation error for an invalid spec and a storage error when the
/// transaction fails.
pub fn create_session(connection: &mut Connection, spec: &NewSession) -> HermesResult<String> {
    let transaction = connection
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(storage_error)?;
    let session_id = insert_session_row_in_transaction(&transaction, spec)?;
    transaction.commit().map_err(storage_error)?;
    Ok(session_id)
}

/// Transaction-taking body of the keep-existing constructor upsert.
///
/// The creator's own keys come first, then the lineage kind's marker naming the
/// parent. A config holding both a reset and a delegate marker drops the
/// delegate marker when the row answers on a routing key: a reset row is the
/// chat itself, and a delegate marker riding the incoming config would hide it
/// from every list while it keeps the route.
///
/// A row that does not exist yet and whose `_branched_from` names its parent
/// starts with the parent's [`BRANCH_MODEL_CONFIG_KEYS`] under its own keys,
/// read from the parent row inside this transaction. A row that exists already
/// is a re-upsert and keeps the config it has. A child without a parent row
/// still stands, with no inherited key.
///
/// # Errors
///
/// Returns a validation error for an invalid spec and a storage error when a
/// statement fails.
pub fn insert_session_row_in_transaction(
    transaction: &Transaction<'_>,
    spec: &NewSession,
) -> HermesResult<String> {
    spec.validate()?;
    let parent_session_id = spec
        .parent_session_id
        .as_deref()
        .filter(|parent| !parent.is_empty());
    let mut model_config = spec.model_config.clone().unwrap_or_default();
    if let Some(marker) = spec.lineage_kind.marker() {
        let parent = parent_session_id.unwrap_or_default();
        model_config.insert(marker.to_owned(), Value::from(parent));
    }
    let marked = |key: &str| model_config.get(key).is_some_and(|value| !value.is_null());
    if spec
        .session_key
        .as_deref()
        .is_some_and(|key| !key.is_empty())
        && marked(RESET_FROM_KEY)
        && marked(DELEGATE_FROM_KEY)
    {
        model_config.remove(DELEGATE_FROM_KEY);
    }
    let prior_exists: bool = transaction
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM sessions WHERE id = ?1)",
            params![spec.session_id.as_str()],
            |row| row.get(0),
        )
        .map_err(storage_error)?;
    let branch_parent = parent_session_id.filter(|parent| {
        !prior_exists
            && model_config.get(BRANCHED_FROM_KEY).and_then(Value::as_str) == Some(*parent)
    });
    if let Some(parent_session_id) = branch_parent {
        let parent_cell = model_config_cell_on(transaction, parent_session_id)?;
        model_config = branch_model_config(parent_cell.as_ref(), &model_config);
    }
    let cell = config_cell(&model_config)?;
    transaction
        .execute(
            UPSERT_SESSION_SQL,
            params![
                spec.session_id.as_str(),
                spec.source.as_str(),
                spec.model.as_deref(),
                cell,
                spec.session_key.as_deref(),
                spec.parent_session_id.as_deref(),
                spec.cwd.as_deref(),
                now_seconds(),
            ],
        )
        .map_err(storage_error)?;
    Ok(spec.session_id.clone())
}

/// `model_config` for a branch child of a parent whose stored `model_config`
/// is `parent_model_config`.
///
/// The stored cell is read tolerantly ([`parse_model_config`]): JSON text, an
/// object, `None`, or anything malformed all answer without an error. The
/// parent's [`BRANCH_MODEL_CONFIG_KEYS`] sit under the child's own keys, so a
/// key the child already carries keeps the child's value. Every value is a
/// deep copy, so a later change on the branch never reaches the parent. Every
/// branch writer composes the child's config through this function, in the
/// transaction that creates the child row.
#[must_use]
pub fn branch_model_config(
    parent_model_config: Option<&Value>,
    model_config: &Map<String, Value>,
) -> Map<String, Value> {
    let parent = parse_model_config(parent_model_config);
    let mut branched = Map::new();
    for key in BRANCH_MODEL_CONFIG_KEYS {
        if let Some(value) = parent.get(*key) {
            branched.insert((*key).to_owned(), value.clone());
        }
    }
    for (key, value) in model_config {
        branched.insert(key.clone(), value.clone());
    }
    branched
}

/// Tolerant `model_config` decode: JSON text or an object reads as a copy;
/// anything else reads as empty.
///
/// JSON text parses only into an object. Blank text, text that is not JSON, a
/// JSON document that is not an object, and every other cell kind all read as
/// an empty object.
#[must_use]
pub fn parse_model_config(raw: Option<&Value>) -> Map<String, Value> {
    match raw {
        Some(Value::String(text)) => match serde_json::from_str::<Value>(text) {
            Ok(Value::Object(object)) => object,
            _ => Map::new(),
        },
        Some(Value::Object(object)) => object.clone(),
        _ => Map::new(),
    }
}

/// The child row a compression, branch, or reset publish inserts.
#[derive(Debug, Clone, Default)]
pub struct ChildSessionRow {
    /// Id of the child row.
    pub session_id: String,
    /// Creating surface label the child is published with.
    pub source: String,
    /// Route name the child starts on.
    pub model: Option<String>,
    /// The markers and keys this publish writes.
    pub model_config: Option<Map<String, Value>>,
    /// Working directory the child starts with; the parent's when unset.
    pub cwd: Option<String>,
}

/// Insert the child row a compression, branch, reset, or delegate publish
/// creates, on an open write transaction.
///
/// A continuation (none of `_branched_from`, `_reset_from`, or `_delegate_from`
/// is present) carries the parent's [`CONVERSATION_MODEL_CONFIG_KEYS`] and
/// routing key. A branch, reset, or delegate is its own conversation and
/// carries neither. A child carrying `_branched_from` then takes the parent's
/// [`BRANCH_MODEL_CONFIG_KEYS`] through [`branch_model_config`], read from the
/// parent row inside this transaction. An empty config is stored as NULL.
///
/// # Errors
///
/// Returns a not-found error when the parent row is missing and a storage error
/// when a statement fails.
pub fn publish_child_session_row_in_transaction(
    transaction: &Transaction<'_>,
    parent_session_id: &str,
    child: &ChildSessionRow,
) -> HermesResult<()> {
    let parent: Option<(Option<String>, Option<String>, Option<String>)> = transaction
        .query_row(
            "SELECT model_config, cwd, session_key FROM sessions WHERE id = ?1",
            params![parent_session_id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()
        .map_err(storage_error)?;
    let Some((parent_model_config, parent_cwd, parent_session_key)) = parent else {
        return Err(HermesError::NotFound(format!(
            "session {parent_session_id}"
        )));
    };
    let parent_cell = parent_model_config.map(Value::String);
    let incoming = child.model_config.clone().unwrap_or_default();
    let continuation = [BRANCHED_FROM_KEY, RESET_FROM_KEY, DELEGATE_FROM_KEY]
        .into_iter()
        .all(|key| !incoming.contains_key(key));
    let mut model_config = Map::new();
    if continuation {
        let parent_config = parse_model_config(parent_cell.as_ref());
        for key in CONVERSATION_MODEL_CONFIG_KEYS {
            if let Some(value) = parent_config.get(*key) {
                model_config.insert((*key).to_owned(), value.clone());
            }
        }
    }
    for (key, value) in &incoming {
        model_config.insert(key.clone(), value.clone());
    }
    if model_config.contains_key(BRANCHED_FROM_KEY) {
        model_config = branch_model_config(parent_cell.as_ref(), &model_config);
    }
    let cell = config_cell(&model_config)?;
    let cwd = child.cwd.clone().or(parent_cwd);
    let session_key = if continuation {
        parent_session_key
    } else {
        None
    };
    transaction
        .execute(
            "INSERT INTO sessions (
                 id, source, created_source, model, model_config, session_key,
                 parent_session_id, cwd, started_at
             ) VALUES (?1, ?2, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                child.session_id.as_str(),
                child.source.as_str(),
                child.model.as_deref(),
                cell,
                session_key.as_deref(),
                parent_session_id,
                cwd,
                now_seconds(),
            ],
        )
        .map_err(storage_error)?;
    Ok(())
}

/// The inputs of a canonical branch receipt its store steps read.
#[derive(Debug, Clone, Default)]
pub struct BranchRequest {
    /// Profile the child row belongs to.
    pub profile_id: String,
    /// Principal that requested the branch; the child id derives from it.
    pub principal_id: String,
    /// Request identity the child id derives from.
    pub request_id: String,
    /// Creating surface label the child is published with.
    pub source: String,
    /// Route name the child starts on.
    pub model: Option<String>,
    /// Working directory the child starts with.
    pub cwd: Option<String>,
    /// Title the requester chose for the branch; unset or blank keeps none.
    pub title: Option<String>,
    /// Newest parent row the branch copies, when the requester cut the branch
    /// at a row; every active row is copied when unset.
    pub through_message_id: Option<i64>,
}

/// The result of a canonical branch receipt's store steps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchReceipt {
    /// Id of the child row.
    pub session_id: String,
    /// Row the child was branched from: the parent's active transcript.
    pub branched_from: String,
    /// Newest message row the branch copied, `0` when it copied none.
    pub fork_after_row_id: i64,
    /// Rows the branch copied.
    pub message_count: usize,
    /// Tool calls the copied rows carry.
    pub tool_call_count: usize,
}

/// The store steps of a canonical branch receipt, on an open write transaction.
///
/// The child row is published for the active transcript of `session_id` (its
/// compression tip) with the `_branched_from` marker, so it starts with the
/// parent's retired set. The active rows of that transcript are copied into the
/// child. The receipt then stamps `_fork_after_row_id` with
/// [`stamp_fork_after_row_id_in_transaction`], which patches the stored config
/// instead of replacing it, so the marker and the inherited keys stand. The
/// child title is set only when the request carries one.
///
/// # Errors
///
/// Returns a storage error when a statement fails.
pub fn branch_in_transaction(
    transaction: &Transaction<'_>,
    session_id: &str,
    request: &BranchRequest,
) -> HermesResult<BranchReceipt> {
    let target = compression_tip_on(transaction, session_id)?;
    let child_session_id = local_identity(
        &request.profile_id,
        &request.principal_id,
        &request.request_id,
    );
    let model_config =
        Map::from_iter([(BRANCHED_FROM_KEY.to_owned(), Value::from(target.clone()))]);
    publish_child_session_row_in_transaction(
        transaction,
        &target,
        &ChildSessionRow {
            session_id: child_session_id.clone(),
            source: request.source.clone(),
            model: request.model.clone(),
            model_config: Some(model_config),
            cwd: request.cwd.clone(),
        },
    )?;
    let copied = branch_rows_on(transaction, &target, request.through_message_id)?;
    let tool_call_count =
        copy_message_rows_in_transaction(transaction, &child_session_id, &copied)?;
    let fork_after_row_id = newest_message_row_on(transaction, &child_session_id)?;
    stamp_fork_after_row_id_in_transaction(
        transaction,
        &child_session_id,
        copied.len(),
        tool_call_count,
        fork_after_row_id,
    )?;
    let title = request
        .title
        .as_deref()
        .map(str::trim)
        .filter(|title| !title.is_empty());
    if let Some(title) = title {
        transaction
            .execute(
                "UPDATE sessions SET title = ?1, title_source = ?2 WHERE id = ?3",
                params![title, TITLE_SOURCE_USER, child_session_id.as_str()],
            )
            .map_err(storage_error)?;
    }
    Ok(BranchReceipt {
        session_id: child_session_id,
        branched_from: target,
        fork_after_row_id,
        message_count: copied.len(),
        tool_call_count,
    })
}

/// Stamp a canonical branch receipt on its child row, on an open write
/// transaction.
///
/// `_fork_after_row_id` is patched into the stored config with `json_set`, so
/// the `_branched_from` marker, the inherited retired set, and every other key
/// the child row was published with are kept. A NULL config is read as `{}`.
///
/// # Errors
///
/// Returns a storage error when the stored config is not JSON text, or when the
/// update fails.
pub fn stamp_fork_after_row_id_in_transaction(
    transaction: &Transaction<'_>,
    child_session_id: &str,
    message_count: usize,
    tool_call_count: usize,
    fork_after_row_id: i64,
) -> HermesResult<()> {
    transaction
        .execute(
            "UPDATE sessions
             SET message_count = ?1,
                 tool_call_count = ?2,
                 model_config = json_set(
                     COALESCE(model_config, '{}'), '$._fork_after_row_id', ?3
                 )
             WHERE id = ?4",
            params![
                count_to_i64(message_count)?,
                count_to_i64(tool_call_count)?,
                fork_after_row_id,
                child_session_id
            ],
        )
        .map_err(storage_error)?;
    Ok(())
}

/// The ids of the compression chain `session_id` starts: root first, through
/// its tip.
///
/// Each hop follows the child that continues a parent ended by compression on
/// the parent's routing key, skipping branch, delegate, and reset children. The
/// walk stops at a repeated id and is bounded at a fixed hop cap.
///
/// # Errors
///
/// Returns a storage error when a step cannot be read.
pub fn compression_chain_on(
    connection: &Connection,
    session_id: &str,
) -> HermesResult<Vec<String>> {
    if session_id.is_empty() {
        return Ok(Vec::new());
    }
    let mut chain = vec![session_id.to_owned()];
    let mut seen = BTreeSet::from([session_id.to_owned()]);
    let mut current = session_id.to_owned();
    for _ in 0..CHAIN_CAP {
        let child: Option<String> = connection
            .query_row(CHAIN_STEP_SQL, params![current.as_str()], |row| row.get(0))
            .optional()
            .map_err(storage_error)?;
        let next = child.filter(|child| !child.is_empty() && !seen.contains(child));
        let Some(next) = next else {
            return Ok(chain);
        };
        current.clone_from(&next);
        seen.insert(next.clone());
        chain.push(next);
    }
    Ok(chain)
}

/// The active transcript of `session_id`: the tip of its compression chain, or
/// the id itself when no continuation exists.
///
/// # Errors
///
/// Returns a storage error when the chain cannot be read.
pub fn compression_tip_on(connection: &Connection, session_id: &str) -> HermesResult<String> {
    let chain = compression_chain_on(connection, session_id)?;
    Ok(chain.last().cloned().unwrap_or_default())
}

/// The row holding the conversation's stored compaction count: the active
/// transcript (compression tip).
///
/// # Errors
///
/// Returns a storage error when the tip cannot be read.
pub fn compression_count_target_on(
    connection: &Connection,
    session_id: &str,
) -> HermesResult<String> {
    compression_tip_on(connection, session_id)
}

/// The compactions the active transcript's row recorded, for a snapshot read
/// with no live session since a restart.
///
/// A display read never fails the resume it rides on: an unreadable tip or row,
/// a missing row, and a missing column all answer `0`.
#[must_use]
pub fn stored_compression_count_on(connection: &Connection, session_id: &str) -> u64 {
    compression_count_target_on(connection, session_id)
        .and_then(|target| compression_count_on(connection, &target))
        .unwrap_or(0)
}

/// Compactions of this conversation: the count a live session carries and the
/// count a bound engine counted, whichever is higher.
#[must_use]
pub fn carried_compression_count(carried: Option<u64>, own: Option<u64>) -> u64 {
    carried.unwrap_or(0).max(own.unwrap_or(0))
}

/// The persisted count of committed compactions for one session row.
///
/// A missing row, a NULL cell, and a negative count answer `0`.
///
/// # Errors
///
/// Returns a storage error when the row cannot be read.
pub fn compression_count_on(connection: &Connection, session_id: &str) -> HermesResult<u64> {
    if session_id.is_empty() {
        return Ok(0);
    }
    let cell: Option<i64> = connection
        .query_row(
            "SELECT compression_count FROM sessions WHERE id = ?1",
            params![session_id],
            |row| row.get::<_, Option<i64>>(0),
        )
        .optional()
        .map_err(storage_error)?
        .flatten();
    Ok(u64::try_from(cell.unwrap_or(0)).unwrap_or(0))
}

/// Persist the committed-compaction count for one session row, clamped at 0.
///
/// # Errors
///
/// Returns a storage error when the update fails.
pub fn set_compression_count_on(
    connection: &Connection,
    session_id: &str,
    count: i64,
) -> HermesResult<()> {
    if session_id.is_empty() {
        return Ok(());
    }
    connection
        .execute(
            "UPDATE sessions SET compression_count = ?1 WHERE id = ?2",
            params![count.max(0), session_id],
        )
        .map_err(storage_error)?;
    Ok(())
}

/// Keep the active transcript's row at least at the live count.
///
/// A compaction no local session committed would otherwise be lost on a
/// restart, when the live count is gone. `committed_target` names the
/// transcript a compress receipt committed, when the caller resolved it; that
/// commit counts from the stored value when it leads a count a restart left
/// cold. Otherwise the target is the active transcript of `session_id`.
///
/// Best-effort: a failing read or write never fails the commit it rides on, and
/// the live count stands.
pub fn store_compression_count_on(
    connection: &Connection,
    session_id: &str,
    live: &mut u64,
    committed_target: Option<&str>,
) {
    if let Err(error) = try_store_compression_count(connection, session_id, live, committed_target)
    {
        tracing::debug!(%error, "stored compaction count was not updated");
    }
}

/// The cumulative counters a session row carries into a usage snapshot.
#[allow(clippy::struct_field_names)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StoredCounters {
    /// Prompt tokens the row accounted without cache reads and writes.
    pub input_tokens: i64,
    /// Completion tokens the row accounted.
    pub output_tokens: i64,
    /// Cache reads the row accounted.
    pub cache_read_tokens: i64,
    /// Cache writes the row accounted.
    pub cache_write_tokens: i64,
    /// Reasoning tokens the row accounted.
    pub reasoning_tokens: i64,
    /// Calls the row counted.
    pub api_call_count: i64,
    /// Route name the row runs on; empty when unset.
    pub model: String,
}

/// Read the cumulative counters of one session row.
///
/// A NULL cell reads as `0`.
///
/// # Errors
///
/// Returns a storage error when the row cannot be read.
pub fn stored_counters_on(
    connection: &Connection,
    session_id: &str,
) -> HermesResult<Option<StoredCounters>> {
    connection
        .query_row(
            "SELECT input_tokens, output_tokens, cache_read_tokens, cache_write_tokens,
                    reasoning_tokens, api_call_count, model
             FROM sessions WHERE id = ?1",
            params![session_id],
            |row| {
                Ok(StoredCounters {
                    input_tokens: row.get::<_, Option<i64>>(0)?.unwrap_or(0),
                    output_tokens: row.get::<_, Option<i64>>(1)?.unwrap_or(0),
                    cache_read_tokens: row.get::<_, Option<i64>>(2)?.unwrap_or(0),
                    cache_write_tokens: row.get::<_, Option<i64>>(3)?.unwrap_or(0),
                    reasoning_tokens: row.get::<_, Option<i64>>(4)?.unwrap_or(0),
                    api_call_count: row.get::<_, Option<i64>>(5)?.unwrap_or(0),
                    model: row.get::<_, Option<String>>(6)?.unwrap_or_default(),
                })
            },
        )
        .optional()
        .map_err(storage_error)
}

/// A session row's cumulative counters in the shape a usage snapshot reads.
///
/// The row's `input_tokens` excludes cache reads and writes, so the prompt total
/// adds them back for the cache hit rate.
#[must_use]
pub fn stored_stats(counters: &StoredCounters) -> Map<String, Value> {
    Map::from_iter([
        (
            "input_tokens".to_owned(),
            Value::from(counters.input_tokens),
        ),
        (
            "output_tokens".to_owned(),
            Value::from(counters.output_tokens),
        ),
        (
            "cache_read_tokens".to_owned(),
            Value::from(counters.cache_read_tokens),
        ),
        (
            "cache_write_tokens".to_owned(),
            Value::from(counters.cache_write_tokens),
        ),
        (
            "reasoning_tokens".to_owned(),
            Value::from(counters.reasoning_tokens),
        ),
        (
            "prompt_tokens".to_owned(),
            Value::from(
                counters
                    .input_tokens
                    .saturating_add(counters.cache_read_tokens)
                    .saturating_add(counters.cache_write_tokens),
            ),
        ),
        (
            "completion_tokens".to_owned(),
            Value::from(counters.output_tokens),
        ),
        (
            "total_tokens".to_owned(),
            Value::from(counters.input_tokens.saturating_add(counters.output_tokens)),
        ),
        ("api_calls".to_owned(), Value::from(counters.api_call_count)),
        ("model".to_owned(), Value::from(counters.model.clone())),
    ])
}

/// The status-bar view of one stats map, with absent figures omitted rather
/// than fabricated as zeros.
///
/// `compressions` rides when a context source is attached. A cold snapshot adds
/// its stored count explicitly after this projection.
#[must_use]
pub fn tui_usage(stats: &Map<String, Value>) -> Map<String, Value> {
    let mut usage = Map::new();
    usage.insert(
        "model".to_owned(),
        Value::from(
            stats
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or_default(),
        ),
    );
    usage.insert(
        "input".to_owned(),
        Value::from(counter_or(stats, "input_tokens", "prompt_tokens")),
    );
    usage.insert(
        "output".to_owned(),
        Value::from(counter_or(stats, "output_tokens", "completion_tokens")),
    );
    usage.insert(
        "reasoning".to_owned(),
        Value::from(counter(stats, "reasoning_tokens")),
    );
    usage.insert(
        "prompt".to_owned(),
        Value::from(counter(stats, "prompt_tokens")),
    );
    usage.insert(
        "completion".to_owned(),
        Value::from(counter(stats, "completion_tokens")),
    );
    usage.insert(
        "total".to_owned(),
        Value::from(counter(stats, "total_tokens")),
    );
    usage.insert("calls".to_owned(), Value::from(counter(stats, "api_calls")));
    if stats
        .get("context_source")
        .is_some_and(|value| !value.is_null())
    {
        usage.insert(
            "compressions".to_owned(),
            Value::from(counter(stats, "compression_count")),
        );
    }
    let prompt_total = counter(stats, "prompt_tokens");
    let cache_read = counter(stats, "cache_read_tokens");
    if prompt_total > 0 && cache_read > 0 {
        usage.insert(
            "cache_hit_pct".to_owned(),
            Value::from(cache_hit_pct(cache_read, prompt_total)),
        );
    }
    for (key, source) in [
        ("avg_latency_s", "avg_latency_s"),
        ("avg_tps", "tokens_per_s"),
    ] {
        if let Some(value) = stats.get(source).and_then(number)
            && value.is_finite()
        {
            usage.insert(key.to_owned(), Value::from(round_to_one_decimal(value)));
        }
    }
    if let Some(value) = stats.get("active_subagents").and_then(as_integer) {
        usage.insert("active_subagents".to_owned(), Value::from(value));
    }
    if let Some(value) = stats.get("plan_gauge").filter(|value| value.is_object()) {
        usage.insert("plan_gauge".to_owned(), value.clone());
    }
    if let Some(value) = stats.get("prompt_cache_warm_until").and_then(number) {
        usage.insert("cache_warm_until".to_owned(), Value::from(value));
    }
    if let Some(value) = stats
        .get("prompt_cache_miss")
        .filter(|value| value.is_object())
    {
        usage.insert("cache_miss".to_owned(), value.clone());
    }
    usage
}

/// The usage event payload: the status-bar view nested under `usage`, beside
/// the same counters at the top level.
#[must_use]
pub fn usage_frame(stats: &Map<String, Value>) -> Map<String, Value> {
    let mut frame = Map::new();
    frame.insert("usage".to_owned(), Value::Object(tui_usage(stats)));
    for (key, value) in stats {
        frame.insert(key.clone(), value.clone());
    }
    frame
}

/// The status-bar usage a cold resume snapshot carries.
///
/// With no live session bound, the logical `session_id` row answers with its
/// cumulative counters. The active compression tip supplies only `stored` in
/// `compressions = max(carried, stored)`, where `carried` is the count this
/// process still holds (the live session and a bound engine, whichever is
/// higher). The count always rides beside the logical row's totals, never
/// alone, so a client never paints the count over zeroed totals. A missing
/// logical row answers `None`.
///
/// # Errors
///
/// Returns a storage error when the logical session row cannot be read.
pub fn snapshot_usage_on(
    connection: &Connection,
    session_id: &str,
    carried: Option<u64>,
) -> HermesResult<Option<Map<String, Value>>> {
    let Some(counters) = stored_counters_on(connection, session_id)? else {
        return Ok(None);
    };
    let stored = stored_compression_count_on(connection, session_id);
    let count = carried_compression_count(carried, Some(stored));
    let mut stats = stored_stats(&counters);
    stats.insert("compression_count".to_owned(), Value::from(count));
    let mut usage = tui_usage(&stats);
    usage.insert("compressions".to_owned(), Value::from(count));
    Ok(Some(usage))
}

/// The retired and rejected signed-thinking fingerprints of one session row.
///
/// The stored cell is read tolerantly: a missing row, a NULL cell, a malformed
/// config, and a key holding anything but an array of strings all read as an
/// empty set. Empty entries and repeats are dropped.
///
/// # Errors
///
/// Returns a storage error when the row cannot be read.
pub fn rejected_thinking_fingerprints_on(
    connection: &Connection,
    session_id: &str,
) -> HermesResult<BTreeSet<String>> {
    if session_id.is_empty() {
        return Ok(BTreeSet::new());
    }
    let text: Option<String> = connection
        .query_row(
            "SELECT model_config FROM sessions WHERE id = ?1",
            params![session_id],
            |row| row.get(0),
        )
        .optional()
        .map_err(storage_error)?
        .flatten();
    let cell = text.map(Value::String);
    let config = parse_model_config(cell.as_ref());
    Ok(fingerprints_from(&config))
}

/// A detached copy of the parent's retired and rejected signed-thinking
/// fingerprints, for a request that replays the parent's rows without a store
/// of its own.
///
/// The copy is intentionally detached: what the fork learns must never reach
/// the parent.
///
/// # Errors
///
/// Returns a storage error when the parent row cannot be read.
pub fn inherit_rejected_thinking_on(
    connection: &Connection,
    parent_session_id: &str,
) -> HermesResult<BTreeSet<String>> {
    rejected_thinking_fingerprints_on(connection, parent_session_id)
}

/// A review request that replays a parent transcript on its own route.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackgroundReviewFork {
    /// The route the review request runs on.
    pub route: String,
    /// The parent's retired and rejected fingerprints, copied.
    pub rejected_thinking: BTreeSet<String>,
}

impl BackgroundReviewFork {
    /// Build the request state for a review routed to `route`.
    ///
    /// Whatever the route, the fork replays the parent's rows, so it starts
    /// with an independent copy of the parent's fingerprints. The route decides
    /// whether suppression applies when the request is assembled.
    ///
    /// # Errors
    ///
    /// Returns a storage error when the parent row cannot be read.
    pub fn build_on(
        connection: &Connection,
        parent_session_id: &str,
        route: &str,
    ) -> HermesResult<Self> {
        Ok(Self {
            route: route.to_owned(),
            rejected_thinking: inherit_rejected_thinking_on(connection, parent_session_id)?,
        })
    }

    /// The fork's own `model_config`: `request_config` with the inherited
    /// fingerprints under their key as a sorted array, when the set is not
    /// empty.
    #[must_use]
    pub fn model_config(&self, request_config: &Map<String, Value>) -> Map<String, Value> {
        let mut config = request_config.clone();
        if !self.rejected_thinking.is_empty() {
            config.insert(
                ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY.to_owned(),
                Value::Array(
                    self.rejected_thinking
                        .iter()
                        .cloned()
                        .map(Value::from)
                        .collect(),
                ),
            );
        }
        config
    }
}

/// One message row a branch copies.
#[derive(Debug, Clone, PartialEq)]
struct BranchRow {
    role: String,
    content: String,
    tool_calls: Option<String>,
    active: i64,
    compacted: i64,
    timestamp: Option<f64>,
}

fn try_store_compression_count(
    connection: &Connection,
    session_id: &str,
    live: &mut u64,
    committed_target: Option<&str>,
) -> HermesResult<()> {
    let mut target = committed_target.unwrap_or_default().to_owned();
    if target.is_empty() {
        target = compression_count_target_on(connection, session_id)?;
    }
    let stored = compression_count_on(connection, &target)?;
    if committed_target.is_some() {
        *live = (*live).max(stored.saturating_add(1));
    }
    if *live > stored {
        let count = i64::try_from(*live).map_err(|_| {
            HermesError::Storage(format!("compaction count {live} exceeds the stored range"))
        })?;
        set_compression_count_on(connection, &target, count)?;
    }
    Ok(())
}

fn branch_rows_on(
    connection: &Connection,
    session_id: &str,
    through_message_id: Option<i64>,
) -> HermesResult<Vec<BranchRow>> {
    let mut statement = connection
        .prepare(
            "SELECT role, content, tool_calls, active, compacted, timestamp
             FROM messages
             WHERE session_id = ?1 AND active = 1 AND (?2 IS NULL OR id <= ?2)
             ORDER BY id",
        )
        .map_err(storage_error)?;
    let rows = statement
        .query_map(params![session_id, through_message_id], |row| {
            Ok(BranchRow {
                role: row.get(0)?,
                content: row.get(1)?,
                tool_calls: row.get(2)?,
                active: row.get(3)?,
                compacted: row.get(4)?,
                timestamp: row.get(5)?,
            })
        })
        .map_err(storage_error)?;
    let mut collected = Vec::new();
    for row in rows {
        collected.push(row.map_err(storage_error)?);
    }
    Ok(collected)
}

fn copy_message_rows_in_transaction(
    connection: &Connection,
    child_session_id: &str,
    rows: &[BranchRow],
) -> HermesResult<usize> {
    let mut tool_call_count = 0;
    for row in rows {
        connection
            .execute(
                "INSERT INTO messages (
                     session_id, role, content, tool_calls, active, compacted, timestamp
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    child_session_id,
                    row.role.as_str(),
                    row.content.as_str(),
                    row.tool_calls.as_deref(),
                    row.active,
                    row.compacted,
                    row.timestamp,
                ],
            )
            .map_err(storage_error)?;
        tool_call_count += tool_calls_len(row.tool_calls.as_deref());
    }
    Ok(tool_call_count)
}

fn newest_message_row_on(connection: &Connection, session_id: &str) -> HermesResult<i64> {
    let newest: Option<i64> = connection
        .query_row(
            "SELECT MAX(id) FROM messages WHERE session_id = ?1",
            params![session_id],
            |row| row.get(0),
        )
        .map_err(storage_error)?;
    Ok(newest.unwrap_or(0))
}

fn tool_calls_len(text: Option<&str>) -> usize {
    text.and_then(|text| serde_json::from_str::<Value>(text).ok())
        .and_then(|value| value.as_array().map(Vec::len))
        .unwrap_or(0)
}

fn fingerprints_from(config: &Map<String, Value>) -> BTreeSet<String> {
    let mut fingerprints = BTreeSet::new();
    if let Some(items) = config
        .get(ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY)
        .and_then(Value::as_array)
    {
        for item in items {
            if let Some(value) = item.as_str()
                && !value.is_empty()
            {
                fingerprints.insert(value.to_owned());
            }
        }
    }
    fingerprints
}

fn counter(stats: &Map<String, Value>, key: &str) -> i64 {
    stats.get(key).and_then(as_integer).unwrap_or(0)
}

fn counter_or(stats: &Map<String, Value>, primary: &str, fallback: &str) -> i64 {
    let value = counter(stats, primary);
    if value == 0 {
        counter(stats, fallback)
    } else {
        value
    }
}

fn as_integer(value: &Value) -> Option<i64> {
    value
        .as_i64()
        .or_else(|| value.as_u64().and_then(|number| i64::try_from(number).ok()))
}

fn number(value: &Value) -> Option<f64> {
    value.as_f64()
}

fn cache_hit_pct(cache_read: i64, prompt_total: i64) -> i64 {
    if prompt_total <= 0 {
        return 0;
    }
    let denominator = i128::from(prompt_total);
    let quotient = i128::from(cache_read) * 100 / denominator;
    let remainder = i128::from(cache_read) * 100 % denominator;
    let doubled_remainder = remainder * 2;
    let rounded = if doubled_remainder > denominator
        || (doubled_remainder == denominator && quotient % 2 == 1)
    {
        quotient + 1
    } else {
        quotient
    };
    i64::try_from(rounded.clamp(0, 100)).unwrap_or(100)
}

fn round_to_one_decimal(value: f64) -> f64 {
    (value * 10.0).round_ties_even() / 10.0
}

fn model_config_cell_on(connection: &Connection, session_id: &str) -> HermesResult<Option<Value>> {
    let text: Option<String> = connection
        .query_row::<Option<String>, _, _>(
            "SELECT model_config FROM sessions WHERE id = ?1",
            params![session_id],
            |row| row.get(0),
        )
        .optional()
        .map_err(storage_error)?
        .flatten();
    Ok(text.map(Value::String))
}

fn config_cell(model_config: &Map<String, Value>) -> HermesResult<Option<String>> {
    if model_config.is_empty() {
        return Ok(None);
    }
    let text = serde_json::to_string(model_config).map_err(HermesError::from)?;
    Ok(Some(text))
}

fn count_to_i64(count: usize) -> HermesResult<i64> {
    i64::try_from(count)
        .map_err(|_| HermesError::Storage(format!("row count {count} exceeds the stored range")))
}

#[allow(clippy::needless_pass_by_value)]
fn storage_error(error: rusqlite::Error) -> HermesError {
    HermesError::Storage(error.to_string())
}

fn now_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |duration| duration.as_secs_f64())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use rusqlite::{Connection, params};

    use super::*;

    const KEY: &str = ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY;

    fn memory() -> Connection {
        let connection = Connection::open_in_memory().expect("in-memory database");
        init_reference_schema(&connection).expect("reference schema");
        connection
    }

    fn retired_set(values: &[&str]) -> BTreeSet<String> {
        values.iter().copied().map(str::to_owned).collect()
    }

    fn fingerprint_list(values: &[&str]) -> Value {
        Value::Array(values.iter().map(|value| Value::from(*value)).collect())
    }

    fn insert_row(
        connection: &Connection,
        session_id: &str,
        parent_session_id: Option<&str>,
        session_key: Option<&str>,
        started_at: f64,
        end_reason: Option<&str>,
    ) {
        connection
            .execute(
                "INSERT INTO sessions (
                     id, source, created_source, parent_session_id, session_key,
                     started_at, end_reason
                 ) VALUES (?1, 'cli', 'cli', ?2, ?3, ?4, ?5)",
                params![
                    session_id,
                    parent_session_id,
                    session_key,
                    started_at,
                    end_reason
                ],
            )
            .expect("session row");
    }

    fn insert_message(
        connection: &Connection,
        session_id: &str,
        role: &str,
        content: &str,
        active: i64,
        tool_calls: Option<&str>,
    ) {
        connection
            .execute(
                "INSERT INTO messages (session_id, role, content, tool_calls, active, compacted)
                 VALUES (?1, ?2, ?3, ?4, ?5, 0)",
                params![session_id, role, content, tool_calls, active],
            )
            .expect("message row");
    }

    fn read_config(connection: &Connection, session_id: &str) -> Map<String, Value> {
        let text: Option<String> = connection
            .query_row(
                "SELECT model_config FROM sessions WHERE id = ?1",
                params![session_id],
                |row| row.get(0),
            )
            .expect("config cell");
        let cell = text.map(Value::String);
        parse_model_config(cell.as_ref())
    }

    fn write_config(connection: &Connection, session_id: &str, config: &Map<String, Value>) {
        let text = serde_json::to_string(config).expect("config text");
        connection
            .execute(
                "UPDATE sessions SET model_config = ?1 WHERE id = ?2",
                params![text, session_id],
            )
            .expect("write config");
    }

    fn patch_model_config(connection: &Connection, session_id: &str, patch: Map<String, Value>) {
        let mut config = read_config(connection, session_id);
        for (key, value) in patch {
            config.insert(key, value);
        }
        write_config(connection, session_id, &config);
    }

    fn config_key(connection: &Connection, session_id: &str, key: &str) -> Option<Value> {
        read_config(connection, session_id).get(key).cloned()
    }

    fn fingerprints(connection: &Connection, session_id: &str) -> BTreeSet<String> {
        rejected_thinking_fingerprints_on(connection, session_id).expect("fingerprints")
    }

    fn seed_parent(connection: &Connection, session_id: &str, retired: &[&str]) {
        insert_row(connection, session_id, None, None, 1.0, None);
        insert_message(connection, session_id, "user", "hi", 1, None);
        insert_message(connection, session_id, "assistant", "hello", 1, None);
        if !retired.is_empty() {
            let mut patch = Map::new();
            patch.insert(KEY.to_owned(), fingerprint_list(retired));
            patch_model_config(connection, session_id, patch);
        }
    }

    fn seed_usage(connection: &Connection, session_id: &str, input: i64, output: i64) {
        connection
            .execute(
                "UPDATE sessions
                 SET input_tokens = ?1, output_tokens = ?2, cache_read_tokens = 0,
                     cache_write_tokens = 0, reasoning_tokens = 0, api_call_count = 1
                 WHERE id = ?3",
                params![input, output, session_id],
            )
            .expect("seed usage");
    }

    fn message_ids(connection: &Connection, session_id: &str) -> Vec<i64> {
        let mut statement = connection
            .prepare("SELECT id FROM messages WHERE session_id = ?1 ORDER BY id")
            .expect("message statement");
        let rows = statement
            .query_map(params![session_id], |row| row.get::<_, i64>(0))
            .expect("message rows");
        let mut ids = Vec::new();
        for row in rows {
            ids.push(row.expect("message id"));
        }
        ids
    }

    fn message_contents(connection: &Connection, session_id: &str) -> Vec<String> {
        let mut statement = connection
            .prepare("SELECT content FROM messages WHERE session_id = ?1 ORDER BY id")
            .expect("content statement");
        let rows = statement
            .query_map(params![session_id], |row| row.get::<_, String>(0))
            .expect("content rows");
        let mut contents = Vec::new();
        for row in rows {
            contents.push(row.expect("content"));
        }
        contents
    }

    fn branch(
        connection: &mut Connection,
        session_id: &str,
        request: &BranchRequest,
    ) -> BranchReceipt {
        let transaction = connection
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .expect("branch transaction");
        let receipt =
            branch_in_transaction(&transaction, session_id, request).expect("branch receipt");
        transaction.commit().expect("branch commit");
        receipt
    }

    fn branch_request(request_id: &str) -> BranchRequest {
        BranchRequest {
            profile_id: "profile".to_owned(),
            principal_id: "owner".to_owned(),
            request_id: request_id.to_owned(),
            source: "cli".to_owned(),
            model: Some("route-one".to_owned()),
            cwd: Some("work".to_owned()),
            title: Some("Fork one".to_owned()),
            through_message_id: None,
        }
    }

    fn branch_spec(
        parent: &str,
        child: &str,
        kind: SessionLineageKind,
        config: Option<Map<String, Value>>,
    ) -> NewSession {
        NewSession {
            session_id: child.to_owned(),
            source: "cli".to_owned(),
            parent_session_id: Some(parent.to_owned()),
            lineage_kind: kind,
            model_config: config,
            ..NewSession::default()
        }
    }

    fn child_spec(case: &str, parent: &str, child: &str) -> (NewSession, bool) {
        match case {
            "lineage_branch" => (
                branch_spec(parent, child, SessionLineageKind::Branch, None),
                true,
            ),
            "marker_branch" => (
                branch_spec(
                    parent,
                    child,
                    SessionLineageKind::Unmarked,
                    Some(Map::from_iter([
                        ("max_iterations".to_owned(), Value::from(9)),
                        (BRANCHED_FROM_KEY.to_owned(), Value::from(parent)),
                    ])),
                ),
                true,
            ),
            "cli_branch" => (
                branch_spec(
                    parent,
                    child,
                    SessionLineageKind::Unmarked,
                    Some(Map::from_iter([
                        ("max_iterations".to_owned(), Value::from(9)),
                        ("reasoning_config".to_owned(), Value::Null),
                        (BRANCHED_FROM_KEY.to_owned(), Value::from(parent)),
                    ])),
                ),
                true,
            ),
            "reset" => (
                branch_spec(parent, child, SessionLineageKind::Reset, None),
                false,
            ),
            "delegate" => (
                branch_spec(parent, child, SessionLineageKind::Delegate, None),
                false,
            ),
            _ => (
                branch_spec(parent, child, SessionLineageKind::Unmarked, None),
                false,
            ),
        }
    }

    #[test]
    fn parse_model_config_reads_text_objects_and_refuses_other_cells() {
        let object = Value::Object(Map::from_iter([("k".to_owned(), Value::from(1))]));
        assert_eq!(
            parse_model_config(Some(&object))
                .get("k")
                .and_then(Value::as_i64),
            Some(1)
        );
        let text = Value::String("{\"k\":2}".to_owned());
        assert_eq!(
            parse_model_config(Some(&text))
                .get("k")
                .and_then(Value::as_i64),
            Some(2)
        );
        assert_eq!(
            parse_model_config(Some(&Value::String("null".to_owned()))),
            Map::new()
        );
        assert_eq!(
            parse_model_config(Some(&Value::String("   ".to_owned()))),
            Map::new()
        );
        assert_eq!(
            parse_model_config(Some(&Value::String("[1,2]".to_owned()))),
            Map::new()
        );
        assert_eq!(parse_model_config(Some(&Value::from(3))), Map::new());
        assert_eq!(parse_model_config(None), Map::new());
    }

    #[test]
    fn branch_model_config_inherits_only_the_branch_keys() {
        let parent = Value::Object(Map::from_iter([
            (KEY.to_owned(), fingerprint_list(&["fp-a"])),
            ("other".to_owned(), Value::from(1)),
        ]));
        let mut child = Map::new();
        child.insert("max_iterations".to_owned(), Value::from(9));
        let branched = branch_model_config(Some(&parent), &child);
        assert_eq!(
            branched.get(KEY).and_then(Value::as_array).map(Vec::len),
            Some(1)
        );
        assert!(branched.get("other").is_none());
        assert_eq!(
            branched.get("max_iterations").and_then(Value::as_i64),
            Some(9)
        );
    }

    #[test]
    fn branch_model_config_lets_the_child_override_an_inherited_key() {
        let parent = Value::Object(Map::from_iter([(
            KEY.to_owned(),
            fingerprint_list(&["fp-parent"]),
        )]));
        let mut child = Map::new();
        child.insert(KEY.to_owned(), fingerprint_list(&["fp-child"]));
        let branched = branch_model_config(Some(&parent), &child);
        assert_eq!(
            branched.get(KEY).and_then(Value::as_array),
            Some(&vec![Value::from("fp-child")])
        );
    }

    #[test]
    fn branch_model_config_reads_a_json_text_parent() {
        let parent = Value::Object(Map::from_iter([(
            KEY.to_owned(),
            fingerprint_list(&["fp-a"]),
        )]));
        let text = Value::String(serde_json::to_string(&parent).expect("parent text"));
        let branched = branch_model_config(Some(&text), &Map::new());
        assert_eq!(
            branched.get(KEY).and_then(Value::as_array).map(Vec::len),
            Some(1)
        );
    }

    #[test]
    fn branch_model_config_tolerates_a_malformed_parent() {
        let malformed = Value::String("{not json".to_owned());
        assert_eq!(
            branch_model_config(Some(&malformed), &Map::new()),
            Map::new()
        );
        let array = Value::Array(vec![Value::from(1)]);
        assert_eq!(branch_model_config(Some(&array), &Map::new()), Map::new());
        assert_eq!(branch_model_config(None, &Map::new()), Map::new());
    }

    #[test]
    fn branch_model_config_returns_an_independent_copy() {
        let parent = Value::Object(Map::from_iter([(
            KEY.to_owned(),
            fingerprint_list(&["fp-a"]),
        )]));
        let mut child = Map::new();
        child.insert("nested".to_owned(), fingerprint_list(&["a"]));
        let mut branched = branch_model_config(Some(&parent), &child);
        if let Some(items) = branched.get_mut(KEY).and_then(Value::as_array_mut) {
            items.push(Value::from("fp-b"));
        }
        if let Some(items) = branched.get_mut("nested").and_then(Value::as_array_mut) {
            items.push(Value::from("b"));
        }
        assert_eq!(
            branched.get(KEY).and_then(Value::as_array).map(Vec::len),
            Some(2)
        );
        assert_eq!(
            parent.get(KEY).and_then(Value::as_array).map(Vec::len),
            Some(1)
        );
        assert_eq!(
            child.get("nested").and_then(Value::as_array).map(Vec::len),
            Some(1)
        );
    }

    #[test]
    fn branch_writers_start_with_the_parents_set() {
        let mut connection = memory();
        let cases: [&[&str]; 3] = [&[], &["fp-a"], &["fp-a", "fp-b"]];
        let writers = [
            "lineage_branch",
            "marker_branch",
            "cli_branch",
            "reset",
            "delegate",
            "plain_child",
        ];
        for (index, retired) in cases.into_iter().enumerate() {
            let parent = format!("parent-{index}");
            seed_parent(&connection, &parent, retired);
            for case in writers {
                let child = format!("child-{index}-{case}");
                let (spec, is_branch) = child_spec(case, &parent, &child);
                create_session(&mut connection, &spec).expect("create child");
                let expected = if is_branch {
                    retired_set(retired)
                } else {
                    BTreeSet::new()
                };
                assert_eq!(fingerprints(&connection, &child), expected, "writer {case}");
                if case == "marker_branch" || case == "cli_branch" {
                    assert_eq!(
                        config_key(&connection, &child, "max_iterations")
                            .and_then(|value| value.as_i64()),
                        Some(9)
                    );
                }
                if case == "cli_branch" {
                    assert_eq!(
                        config_key(&connection, &child, "reasoning_config"),
                        Some(Value::Null)
                    );
                }
                let mut learned = Map::new();
                learned.insert(KEY.to_owned(), fingerprint_list(&["fp-learned"]));
                patch_model_config(&connection, &child, learned);
                assert_eq!(fingerprints(&connection, &parent), retired_set(retired));
            }
        }
    }

    #[test]
    fn a_branch_child_of_a_missing_parent_stands_with_none() {
        let mut connection = memory();
        let mut config = Map::new();
        config.insert(BRANCHED_FROM_KEY.to_owned(), Value::from("absent-parent"));
        let spec = branch_spec(
            "absent-parent",
            "orphan",
            SessionLineageKind::Unmarked,
            Some(config),
        );
        create_session(&mut connection, &spec).expect("create orphan");
        assert_eq!(fingerprints(&connection, "orphan"), BTreeSet::new());
        assert_eq!(
            config_key(&connection, "orphan", BRANCHED_FROM_KEY)
                .and_then(|value| { value.as_str().map(str::to_owned) }),
            Some("absent-parent".to_owned())
        );
    }

    #[test]
    fn an_unparented_branch_marker_inherits_nothing() {
        let mut connection = memory();
        seed_parent(&connection, "named-parent", &["fp-a"]);
        let mut config = Map::new();
        config.insert(BRANCHED_FROM_KEY.to_owned(), Value::from("named-parent"));
        let spec = NewSession {
            session_id: "unparented-marker".to_owned(),
            source: "cli".to_owned(),
            parent_session_id: None,
            model_config: Some(config),
            ..NewSession::default()
        };
        let transaction = connection
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .expect("insert transaction");
        assert_eq!(
            insert_session_row_in_transaction(&transaction, &spec).expect("insert"),
            "unparented-marker"
        );
        transaction.commit().expect("insert commit");
        assert_eq!(
            fingerprints(&connection, "unparented-marker"),
            BTreeSet::new()
        );
        assert_eq!(
            config_key(&connection, "unparented-marker", BRANCHED_FROM_KEY)
                .and_then(|value| value.as_str().map(str::to_owned)),
            Some("named-parent".to_owned())
        );
    }

    #[test]
    fn a_fork_stamp_treats_a_null_config_as_empty() {
        let mut connection = memory();
        insert_row(&connection, "null-stamp", None, None, 1.0, None);
        let transaction = connection
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .expect("stamp transaction");
        stamp_fork_after_row_id_in_transaction(&transaction, "null-stamp", 0, 0, 4).expect("stamp");
        transaction.commit().expect("stamp commit");
        assert_eq!(
            config_key(&connection, "null-stamp", FORK_AFTER_ROW_ID_KEY)
                .and_then(|value| value.as_i64()),
            Some(4)
        );
    }

    #[test]
    fn a_branch_marker_for_another_parent_inherits_nothing() {
        let mut connection = memory();
        seed_parent(&connection, "named-parent", &["fp-a"]);
        insert_row(&connection, "actual-parent", None, None, 1.0, None);
        let mut config = Map::new();
        config.insert(BRANCHED_FROM_KEY.to_owned(), Value::from("named-parent"));
        let spec = branch_spec(
            "actual-parent",
            "other-marker",
            SessionLineageKind::Unmarked,
            Some(config),
        );
        create_session(&mut connection, &spec).expect("create child");
        assert_eq!(fingerprints(&connection, "other-marker"), BTreeSet::new());
    }

    #[test]
    fn an_existing_row_keeps_its_config_on_reupsert() {
        let mut connection = memory();
        let mut first_config = Map::new();
        first_config.insert("max_iterations".to_owned(), Value::from(1));
        let first = NewSession {
            session_id: "existing".to_owned(),
            source: "cli".to_owned(),
            model_config: Some(first_config),
            ..NewSession::default()
        };
        create_session(&mut connection, &first).expect("create");
        let mut second_config = Map::new();
        second_config.insert("max_iterations".to_owned(), Value::from(9));
        second_config.insert("later".to_owned(), Value::from(true));
        let second = NewSession {
            session_id: "existing".to_owned(),
            source: "cli".to_owned(),
            model_config: Some(second_config),
            ..NewSession::default()
        };
        create_session(&mut connection, &second).expect("re-upsert");
        assert_eq!(
            config_key(&connection, "existing", "max_iterations").and_then(|value| value.as_i64()),
            Some(1)
        );
        assert!(config_key(&connection, "existing", "later").is_none());
    }

    #[test]
    fn a_reset_only_config_takes_the_specs_config_and_keeps_the_marker() {
        let mut connection = memory();
        insert_row(&connection, "reset-row", None, Some("key"), 1.0, None);
        let mut marker_only = Map::new();
        marker_only.insert(RESET_FROM_KEY.to_owned(), Value::from("origin"));
        write_config(&connection, "reset-row", &marker_only);
        let mut spec_config = Map::new();
        spec_config.insert("max_iterations".to_owned(), Value::from(9));
        spec_config.insert(DELEGATE_FROM_KEY.to_owned(), Value::from("delegate"));
        spec_config.insert(RESET_FROM_KEY.to_owned(), Value::from("new"));
        let spec = NewSession {
            session_id: "reset-row".to_owned(),
            source: "cli".to_owned(),
            model_config: Some(spec_config),
            ..NewSession::default()
        };
        create_session(&mut connection, &spec).expect("upsert");
        assert_eq!(
            config_key(&connection, "reset-row", "max_iterations").and_then(|value| value.as_i64()),
            Some(9)
        );
        assert_eq!(
            config_key(&connection, "reset-row", RESET_FROM_KEY)
                .and_then(|value| value.as_str().map(str::to_owned)),
            Some("origin".to_owned())
        );
        assert!(config_key(&connection, "reset-row", DELEGATE_FROM_KEY).is_none());
    }

    #[test]
    fn the_reset_delegate_cleanup_guard_drops_the_delegate_marker() {
        let mut connection = memory();
        for (index, session_key) in [Some("key"), None].into_iter().enumerate() {
            let mut config = Map::new();
            config.insert(RESET_FROM_KEY.to_owned(), Value::from("parent"));
            config.insert(DELEGATE_FROM_KEY.to_owned(), Value::from("parent"));
            let session_id = format!("guarded-{index}");
            let spec = NewSession {
                session_id: session_id.clone(),
                source: "cli".to_owned(),
                session_key: session_key.map(str::to_owned),
                model_config: Some(config),
                ..NewSession::default()
            };
            create_session(&mut connection, &spec).expect("create");
            assert!(config_key(&connection, &session_id, RESET_FROM_KEY).is_some());
            if session_key.is_none() {
                assert!(config_key(&connection, &session_id, DELEGATE_FROM_KEY).is_some());
            } else {
                assert!(config_key(&connection, &session_id, DELEGATE_FROM_KEY).is_none());
            }
        }
    }

    #[test]
    fn new_session_validation_refuses_empty_fields_and_unparented_markers() {
        assert!(matches!(
            NewSession::default().validate(),
            Err(HermesError::Validation(_))
        ));
        let no_source = NewSession {
            session_id: "s".to_owned(),
            ..NewSession::default()
        };
        assert!(matches!(
            no_source.validate(),
            Err(HermesError::Validation(_))
        ));
        let plain = NewSession {
            session_id: "s".to_owned(),
            source: "cli".to_owned(),
            ..NewSession::default()
        };
        assert!(plain.validate().is_ok());
        let unparented = NewSession {
            session_id: "s".to_owned(),
            source: "cli".to_owned(),
            lineage_kind: SessionLineageKind::Branch,
            ..NewSession::default()
        };
        assert!(matches!(
            unparented.validate(),
            Err(HermesError::Validation(_))
        ));
        let parented = NewSession {
            session_id: "s".to_owned(),
            source: "cli".to_owned(),
            parent_session_id: Some("parent".to_owned()),
            lineage_kind: SessionLineageKind::Branch,
            ..NewSession::default()
        };
        assert!(parented.validate().is_ok());
    }

    #[test]
    fn create_session_commits_the_row() {
        let mut connection = memory();
        let spec = NewSession {
            session_id: "created".to_owned(),
            source: "cli".to_owned(),
            ..NewSession::default()
        };
        let session_id = create_session(&mut connection, &spec).expect("create");
        assert_eq!(session_id, "created");
        assert!(
            snapshot_usage_on(&connection, "created", None)
                .expect("snapshot")
                .is_some()
        );
    }

    #[test]
    fn the_canonical_branch_receipt_starts_the_child_with_the_parents_set() {
        let mut connection = memory();
        seed_parent(&connection, "receipt-parent", &["fp-a", "fp-b"]);
        insert_message(&connection, "receipt-parent", "user", "third", 1, None);
        let mut other = Map::new();
        other.insert("other".to_owned(), Value::from(1));
        patch_model_config(&connection, "receipt-parent", other);
        let request = branch_request("request-1");
        let receipt = branch(&mut connection, "receipt-parent", &request);
        let child = local_identity("profile", "owner", "request-1");
        assert_eq!(receipt.session_id, child);
        assert_eq!(receipt.branched_from, "receipt-parent");
        assert_eq!(receipt.message_count, 3);
        assert_eq!(
            fingerprints(&connection, &child),
            retired_set(&["fp-a", "fp-b"])
        );
        assert!(config_key(&connection, &child, "other").is_none());
        assert_eq!(
            config_key(&connection, &child, BRANCHED_FROM_KEY)
                .and_then(|value| value.as_str().map(str::to_owned)),
            Some("receipt-parent".to_owned())
        );
        let newest = message_ids(&connection, child.as_str())
            .last()
            .copied()
            .unwrap_or(0);
        assert_eq!(receipt.fork_after_row_id, newest);
        assert_eq!(
            config_key(&connection, &child, FORK_AFTER_ROW_ID_KEY).and_then(|value| value.as_i64()),
            Some(newest)
        );
        let title: Option<String> = connection
            .query_row(
                "SELECT title FROM sessions WHERE id = ?1",
                params![child.as_str()],
                |row| row.get(0),
            )
            .expect("title");
        assert_eq!(title.as_deref(), Some("Fork one"));
        let title_source: Option<String> = connection
            .query_row(
                "SELECT title_source FROM sessions WHERE id = ?1",
                params![child.as_str()],
                |row| row.get(0),
            )
            .expect("title source");
        assert_eq!(title_source.as_deref(), Some(TITLE_SOURCE_USER));
    }

    #[test]
    fn the_canonical_branch_receipt_targets_the_compression_tip() {
        let mut connection = memory();
        insert_row(
            &connection,
            "root",
            None,
            Some("key"),
            1.0,
            Some(COMPRESSION_END_REASON),
        );
        insert_message(&connection, "root", "user", "q", 1, None);
        let mut root_config = Map::new();
        root_config.insert(KEY.to_owned(), fingerprint_list(&["fp-old"]));
        write_config(&connection, "root", &root_config);
        insert_row(&connection, "tip", Some("root"), Some("key"), 2.0, None);
        for index in 0..3 {
            insert_message(&connection, "tip", "user", &format!("q{index}"), 1, None);
        }
        let mut tip_config = Map::new();
        tip_config.insert(KEY.to_owned(), fingerprint_list(&["fp-a", "fp-b"]));
        write_config(&connection, "tip", &tip_config);
        let receipt = branch(&mut connection, "root", &branch_request("tip-request"));
        assert_eq!(receipt.branched_from, "tip");
        assert_eq!(receipt.message_count, 3);
        assert_eq!(
            fingerprints(&connection, &receipt.session_id),
            retired_set(&["fp-a", "fp-b"])
        );
        assert_eq!(
            config_key(&connection, &receipt.session_id, BRANCHED_FROM_KEY)
                .and_then(|value| value.as_str().map(str::to_owned)),
            Some("tip".to_owned())
        );
    }

    #[test]
    fn the_canonical_branch_receipt_copies_only_active_rows() {
        let mut connection = memory();
        insert_row(&connection, "active-parent", None, None, 1.0, None);
        insert_message(&connection, "active-parent", "user", "kept-one", 1, None);
        insert_message(&connection, "active-parent", "user", "retired", 0, None);
        insert_message(
            &connection,
            "active-parent",
            "assistant",
            "kept-two",
            1,
            None,
        );
        let receipt = branch(
            &mut connection,
            "active-parent",
            &branch_request("active-request"),
        );
        assert_eq!(receipt.message_count, 2);
        assert_eq!(
            message_contents(&connection, &receipt.session_id),
            vec!["kept-one".to_owned(), "kept-two".to_owned()]
        );
    }

    #[test]
    fn the_canonical_branch_receipt_cuts_at_the_requested_row() {
        let mut connection = memory();
        insert_row(&connection, "cut-parent", None, None, 1.0, None);
        for index in 0..4 {
            insert_message(
                &connection,
                "cut-parent",
                "user",
                &format!("row{index}"),
                1,
                None,
            );
        }
        let parent_ids = message_ids(&connection, "cut-parent");
        let cut = parent_ids.get(1).copied().expect("second row");
        let mut request = branch_request("cut-request");
        request.through_message_id = Some(cut);
        let receipt = branch(&mut connection, "cut-parent", &request);
        assert_eq!(receipt.message_count, 2);
        assert_eq!(
            message_contents(&connection, &receipt.session_id),
            vec!["row0".to_owned(), "row1".to_owned()]
        );
        assert_eq!(
            receipt.fork_after_row_id,
            message_ids(&connection, &receipt.session_id)
                .last()
                .copied()
                .unwrap_or(0)
        );
    }

    #[test]
    fn the_canonical_branch_receipt_counts_tool_calls() {
        let mut connection = memory();
        insert_row(&connection, "tool-parent", None, None, 1.0, None);
        insert_message(
            &connection,
            "tool-parent",
            "assistant",
            "one",
            1,
            Some(r#"[{"id":"one"},{"id":"two"}]"#),
        );
        insert_message(&connection, "tool-parent", "user", "two", 1, None);
        let receipt = branch(
            &mut connection,
            "tool-parent",
            &branch_request("tool-request"),
        );
        assert_eq!(receipt.tool_call_count, 2);
        assert_eq!(
            config_key(&connection, &receipt.session_id, FORK_AFTER_ROW_ID_KEY)
                .and_then(|value| value.as_i64()),
            Some(receipt.fork_after_row_id)
        );
    }

    #[test]
    fn the_canonical_branch_receipt_sets_a_title_only_when_one_is_asked_for() {
        let mut connection = memory();
        insert_row(&connection, "title-parent", None, None, 1.0, None);
        insert_message(&connection, "title-parent", "user", "hi", 1, None);
        let titled = branch(
            &mut connection,
            "title-parent",
            &branch_request("titled-request"),
        );
        let titled_title: Option<String> = connection
            .query_row(
                "SELECT title FROM sessions WHERE id = ?1",
                params![titled.session_id.as_str()],
                |row| row.get(0),
            )
            .expect("title");
        assert_eq!(titled_title.as_deref(), Some("Fork one"));
        let mut untitled_request = branch_request("untitled-request");
        untitled_request.title = Some("   ".to_owned());
        let untitled = branch(&mut connection, "title-parent", &untitled_request);
        let untitled_title: Option<String> = connection
            .query_row(
                "SELECT title FROM sessions WHERE id = ?1",
                params![untitled.session_id.as_str()],
                |row| row.get(0),
            )
            .expect("title");
        assert!(untitled_title.is_none());
    }

    #[test]
    fn a_fork_stamp_keeps_the_marker_and_the_inherited_set() {
        let mut connection = memory();
        insert_row(&connection, "stamp-parent", None, None, 1.0, None);
        insert_row(
            &connection,
            "stamp-child",
            Some("stamp-parent"),
            None,
            2.0,
            None,
        );
        let mut config = Map::new();
        config.insert(BRANCHED_FROM_KEY.to_owned(), Value::from("stamp-parent"));
        config.insert(KEY.to_owned(), fingerprint_list(&["fp-a"]));
        config.insert(FORK_AFTER_ROW_ID_KEY.to_owned(), Value::from(99));
        write_config(&connection, "stamp-child", &config);
        let transaction = connection
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .expect("stamp transaction");
        stamp_fork_after_row_id_in_transaction(&transaction, "stamp-child", 2, 1, 5)
            .expect("stamp");
        transaction.commit().expect("stamp commit");
        assert_eq!(
            config_key(&connection, "stamp-child", FORK_AFTER_ROW_ID_KEY)
                .and_then(|value| value.as_i64()),
            Some(5)
        );
        assert_eq!(
            config_key(&connection, "stamp-child", BRANCHED_FROM_KEY)
                .and_then(|value| value.as_str().map(str::to_owned)),
            Some("stamp-parent".to_owned())
        );
        assert_eq!(
            fingerprints(&connection, "stamp-child"),
            retired_set(&["fp-a"])
        );
        let counts: (i64, i64) = connection
            .query_row(
                "SELECT message_count, tool_call_count FROM sessions WHERE id = 'stamp-child'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .expect("counts");
        assert_eq!(counts, (2, 1));
    }

    #[test]
    fn a_continuation_child_inherits_conversation_keys_but_not_the_set() {
        let mut connection = memory();
        insert_row(
            &connection,
            "continuation-parent",
            None,
            Some("key"),
            1.0,
            Some(COMPRESSION_END_REASON),
        );
        let mut config = Map::new();
        config.insert("_worktrees".to_owned(), Value::from("tree"));
        config.insert(KEY.to_owned(), fingerprint_list(&["fp-a"]));
        write_config(&connection, "continuation-parent", &config);
        let transaction = connection
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .expect("publish transaction");
        publish_child_session_row_in_transaction(
            &transaction,
            "continuation-parent",
            &ChildSessionRow {
                session_id: "continuation".to_owned(),
                source: "cli".to_owned(),
                ..ChildSessionRow::default()
            },
        )
        .expect("publish");
        transaction.commit().expect("publish commit");
        assert_eq!(
            config_key(&connection, "continuation", "_worktrees")
                .and_then(|value| value.as_str().map(str::to_owned)),
            Some("tree".to_owned())
        );
        assert!(config_key(&connection, "continuation", KEY).is_none());
    }

    #[test]
    fn a_published_continuation_inherits_the_parent_key_and_is_chain_followable() {
        let mut connection = memory();
        insert_row(
            &connection,
            "published-parent",
            None,
            Some("key"),
            1.0,
            Some(COMPRESSION_END_REASON),
        );
        seed_usage(&connection, "published-parent", 1, 2);
        let transaction = connection
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .expect("publish transaction");
        publish_child_session_row_in_transaction(
            &transaction,
            "published-parent",
            &ChildSessionRow {
                session_id: "published-child".to_owned(),
                source: "cli".to_owned(),
                ..ChildSessionRow::default()
            },
        )
        .expect("publish");
        transaction.commit().expect("publish commit");
        set_compression_count_on(&connection, "published-child", 7).expect("child count");
        assert_eq!(
            compression_chain_on(&connection, "published-parent").expect("chain"),
            vec!["published-parent".to_owned(), "published-child".to_owned()]
        );
        assert_eq!(
            compression_tip_on(&connection, "published-parent").expect("tip"),
            "published-child"
        );
        assert_eq!(
            stored_compression_count_on(&connection, "published-parent"),
            7
        );
        let usage = snapshot_usage_on(&connection, "published-parent", None)
            .expect("snapshot")
            .expect("row");
        assert_eq!(usage.get("compressions").and_then(Value::as_u64), Some(7));
        assert_eq!(usage.get("input").and_then(Value::as_i64), Some(1));
        assert_eq!(usage.get("output").and_then(Value::as_i64), Some(2));
        assert_eq!(usage.get("total").and_then(Value::as_i64), Some(3));
    }

    #[test]
    fn reset_and_delegate_publishes_start_with_none() {
        let mut connection = memory();
        seed_parent(&connection, "publish-parent", &["fp-a"]);
        let parent_config = Map::from_iter(
            CONVERSATION_MODEL_CONFIG_KEYS
                .iter()
                .map(|key| ((*key).to_owned(), Value::from(*key))),
        );
        patch_model_config(&connection, "publish-parent", parent_config);
        for (child, marker) in [
            ("reset-child", RESET_FROM_KEY),
            ("delegate-child", DELEGATE_FROM_KEY),
        ] {
            let mut config = Map::new();
            config.insert(marker.to_owned(), Value::from("publish-parent"));
            let transaction = connection
                .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
                .expect("publish transaction");
            publish_child_session_row_in_transaction(
                &transaction,
                "publish-parent",
                &ChildSessionRow {
                    session_id: child.to_owned(),
                    source: "cli".to_owned(),
                    model_config: Some(config),
                    ..ChildSessionRow::default()
                },
            )
            .expect("publish");
            transaction.commit().expect("publish commit");
            assert_eq!(fingerprints(&connection, child), BTreeSet::new());
            assert_eq!(config_key(&connection, child, KEY), None);
            for key in CONVERSATION_MODEL_CONFIG_KEYS {
                assert_eq!(
                    config_key(&connection, child, key),
                    None,
                    "{marker} inherited {key}"
                );
            }
            assert_eq!(
                config_key(&connection, child, marker)
                    .and_then(|value| value.as_str().map(str::to_owned)),
                Some("publish-parent".to_owned())
            );
        }
    }

    #[test]
    fn rejected_thinking_fingerprints_ignore_malformed_entries() {
        let connection = memory();
        insert_row(&connection, "thinking", None, None, 1.0, None);
        let mut config = Map::new();
        config.insert(
            KEY.to_owned(),
            Value::Array(vec![
                Value::from("fp-a"),
                Value::from(""),
                Value::from(7),
                Value::Null,
                Value::from("fp-b"),
                Value::from("fp-a"),
            ]),
        );
        write_config(&connection, "thinking", &config);
        assert_eq!(
            fingerprints(&connection, "thinking"),
            retired_set(&["fp-a", "fp-b"])
        );
        assert_eq!(fingerprints(&connection, "absent"), BTreeSet::new());
    }

    #[test]
    fn inherit_rejected_thinking_copies_the_parents_set() {
        let connection = memory();
        seed_parent(&connection, "thinking-parent", &["fp-a", "fp-b"]);
        let mut inherited =
            inherit_rejected_thinking_on(&connection, "thinking-parent").expect("inherit");
        assert_eq!(inherited, retired_set(&["fp-a", "fp-b"]));
        inherited.insert("fp-c".to_owned());
        assert_eq!(
            fingerprints(&connection, "thinking-parent"),
            retired_set(&["fp-a", "fp-b"])
        );
    }

    #[test]
    fn a_review_fork_for_another_route_inherits_the_parents_set() {
        let connection = memory();
        seed_parent(&connection, "review-parent", &["fp-a", "fp-b"]);
        let fork = BackgroundReviewFork::build_on(&connection, "review-parent", "other-route")
            .expect("fork");
        assert_eq!(fork.route, "other-route");
        assert_eq!(fork.rejected_thinking, retired_set(&["fp-a", "fp-b"]));
        let mut request_config = Map::new();
        request_config.insert("max_iterations".to_owned(), Value::from(2));
        let config = fork.model_config(&request_config);
        assert_eq!(
            config.get(KEY).and_then(Value::as_array).map(Vec::len),
            Some(2)
        );
        assert_eq!(
            config.get("max_iterations").and_then(Value::as_i64),
            Some(2)
        );
    }

    #[test]
    fn a_review_fork_config_write_never_reaches_the_parent() {
        let connection = memory();
        seed_parent(&connection, "review-parent", &["fp-a"]);
        let mut fork = BackgroundReviewFork::build_on(&connection, "review-parent", "same-route")
            .expect("fork");
        fork.rejected_thinking.insert("fp-c".to_owned());
        let config = fork.model_config(&Map::new());
        assert_eq!(
            config.get(KEY).and_then(Value::as_array).map(Vec::len),
            Some(2)
        );
        assert_eq!(
            fingerprints(&connection, "review-parent"),
            retired_set(&["fp-a"])
        );
        seed_parent(&connection, "empty-parent", &[]);
        let empty = BackgroundReviewFork::build_on(&connection, "empty-parent", "same-route")
            .expect("empty fork");
        assert!(empty.model_config(&Map::new()).get(KEY).is_none());
    }

    #[test]
    fn cold_resume_reports_the_rows_count_beside_its_totals() {
        let connection = memory();
        let cases = [
            (0i64, 0i64, 0i64),
            (1, 3, 4),
            (7, 1_000_000, 2),
            (500, 0, 9),
        ];
        for (index, (stored, input, output)) in cases.into_iter().enumerate() {
            let session_id = format!("cold-{index}");
            insert_row(&connection, &session_id, None, None, 1.0, None);
            seed_usage(&connection, &session_id, input, output);
            set_compression_count_on(&connection, &session_id, stored).expect("stored count");
            let usage = snapshot_usage_on(&connection, &session_id, None)
                .expect("snapshot")
                .expect("row");
            assert_eq!(
                usage.get("compressions").and_then(Value::as_u64),
                Some(u64::try_from(stored).expect("stored")),
                "stored {stored}"
            );
            assert_eq!(
                usage.get("input").and_then(Value::as_i64),
                Some(input),
                "stored {stored}"
            );
            assert_eq!(usage.get("output").and_then(Value::as_i64), Some(output));
            assert_eq!(
                usage.get("total").and_then(Value::as_i64),
                Some(input + output)
            );
        }
    }

    #[test]
    fn cold_resume_combines_logical_row_totals_with_the_active_tip_count() {
        let connection = memory();
        insert_row(
            &connection,
            "resume-root",
            None,
            Some("key"),
            1.0,
            Some(COMPRESSION_END_REASON),
        );
        seed_usage(&connection, "resume-root", 1, 2);
        set_compression_count_on(&connection, "resume-root", 0).expect("root count");
        insert_row(
            &connection,
            "resume-tip",
            Some("resume-root"),
            Some("key"),
            2.0,
            None,
        );
        seed_usage(&connection, "resume-tip", 10, 20);
        set_compression_count_on(&connection, "resume-tip", 7).expect("tip count");
        assert_eq!(
            compression_chain_on(&connection, "resume-root").expect("chain"),
            vec!["resume-root".to_owned(), "resume-tip".to_owned()]
        );
        assert_eq!(
            compression_tip_on(&connection, "resume-root").expect("tip"),
            "resume-tip"
        );
        let usage = snapshot_usage_on(&connection, "resume-root", Some(3))
            .expect("snapshot")
            .expect("row");
        assert_eq!(usage.get("compressions").and_then(Value::as_u64), Some(7));
        assert_eq!(usage.get("input").and_then(Value::as_i64), Some(1));
        assert_eq!(usage.get("output").and_then(Value::as_i64), Some(2));
        assert_eq!(usage.get("total").and_then(Value::as_i64), Some(3));
        assert_eq!(stored_compression_count_on(&connection, "resume-root"), 7);
    }

    #[test]
    fn a_higher_live_count_takes_precedence() {
        let connection = memory();
        let cases = [(0u64, 1u64), (3, 4), (5, 2), (50, 50)];
        for (index, (stored, live)) in cases.into_iter().enumerate() {
            let session_id = format!("precedence-{index}");
            insert_row(&connection, &session_id, None, None, 1.0, None);
            set_compression_count_on(
                &connection,
                &session_id,
                i64::try_from(stored).expect("stored"),
            )
            .expect("stored count");
            let usage = snapshot_usage_on(&connection, &session_id, Some(live))
                .expect("snapshot")
                .expect("row");
            assert_eq!(
                usage.get("compressions").and_then(Value::as_u64),
                Some(stored.max(live))
            );
            assert_eq!(
                carried_compression_count(Some(live), Some(stored)),
                stored.max(live)
            );
        }
    }

    #[test]
    fn null_and_negative_stored_counts_read_as_zero() {
        let connection = memory();
        insert_row(&connection, "nullable-count", None, None, 1.0, None);
        assert_eq!(
            compression_count_on(&connection, "nullable-count").expect("null count"),
            0
        );
        set_compression_count_on(&connection, "nullable-count", -7).expect("clamped count");
        assert_eq!(
            compression_count_on(&connection, "nullable-count").expect("negative count"),
            0
        );
        assert_eq!(
            compression_count_on(&connection, "absent-count").expect("missing count"),
            0
        );
    }

    #[test]
    fn an_unreadable_stored_count_does_not_fail_a_snapshot() {
        let connection = memory();
        insert_row(&connection, "legacy-count", None, None, 1.0, None);
        seed_usage(&connection, "legacy-count", 3, 4);
        connection
            .execute("ALTER TABLE sessions DROP COLUMN compression_count", [])
            .expect("legacy schema");
        let usage = snapshot_usage_on(&connection, "legacy-count", None)
            .expect("snapshot")
            .expect("row");
        assert_eq!(usage.get("compressions").and_then(Value::as_u64), Some(0));
        assert_eq!(usage.get("input").and_then(Value::as_i64), Some(3));
        assert_eq!(usage.get("output").and_then(Value::as_i64), Some(4));
        assert_eq!(usage.get("total").and_then(Value::as_i64), Some(7));
    }

    #[test]
    fn cold_resume_answers_none_without_a_row() {
        let connection = memory();
        assert!(
            snapshot_usage_on(&connection, "missing", None)
                .expect("snapshot")
                .is_none()
        );
        assert_eq!(stored_compression_count_on(&connection, "missing"), 0);
        let bare = Connection::open_in_memory().expect("memory");
        assert_eq!(stored_compression_count_on(&bare, "missing"), 0);
    }

    #[test]
    fn tui_usage_requires_a_context_source_for_compressions() {
        let mut stats = Map::new();
        stats.insert("input_tokens".to_owned(), Value::from(100));
        stats.insert("output_tokens".to_owned(), Value::from(20));
        stats.insert("total_tokens".to_owned(), Value::from(120));
        stats.insert("compression_count".to_owned(), Value::from(4u64));
        let usage = tui_usage(&stats);
        assert!(usage.get("compressions").is_none());
        assert!(usage.get("context_source").is_none());
        assert_eq!(usage.get("input").and_then(Value::as_i64), Some(100));
        assert_eq!(usage.get("total").and_then(Value::as_i64), Some(120));
        stats.insert("context_source".to_owned(), Value::from("provider_usage"));
        assert_eq!(
            tui_usage(&stats)
                .get("compressions")
                .and_then(Value::as_u64),
            Some(4)
        );
    }

    #[test]
    fn a_usage_frame_carries_the_nested_counters() {
        let mut stats = Map::new();
        stats.insert("input_tokens".to_owned(), Value::from(10));
        stats.insert("compression_count".to_owned(), Value::from(2u64));
        stats.insert("context_source".to_owned(), Value::from("provider_usage"));
        let frame = usage_frame(&stats);
        assert_eq!(frame.get("input_tokens").and_then(Value::as_i64), Some(10));
        assert_eq!(
            frame
                .get("usage")
                .and_then(|usage| usage.get("compressions"))
                .and_then(Value::as_u64),
            Some(2)
        );
    }

    #[test]
    fn stored_stats_adds_cache_tokens_back_to_the_prompt_total() {
        let counters = StoredCounters {
            input_tokens: 10,
            output_tokens: 5,
            cache_read_tokens: 2,
            cache_write_tokens: 3,
            reasoning_tokens: 1,
            api_call_count: 4,
            model: "route-one".to_owned(),
        };
        let stats = stored_stats(&counters);
        assert_eq!(stats.get("prompt_tokens").and_then(Value::as_i64), Some(15));
        assert_eq!(
            stats.get("completion_tokens").and_then(Value::as_i64),
            Some(5)
        );
        assert_eq!(stats.get("total_tokens").and_then(Value::as_i64), Some(15));
        assert_eq!(stats.get("api_calls").and_then(Value::as_i64), Some(4));
        assert_eq!(
            stats.get("model").and_then(Value::as_str),
            Some("route-one")
        );
    }

    #[test]
    fn a_committed_target_counts_from_the_stored_value() {
        let connection = memory();
        insert_row(&connection, "commit", None, None, 1.0, None);
        set_compression_count_on(&connection, "commit", 3).expect("stored");
        let mut live = 0u64;
        store_compression_count_on(&connection, "commit", &mut live, Some("commit"));
        assert_eq!(live, 4);
        assert_eq!(
            compression_count_on(&connection, "commit").expect("count"),
            4
        );
    }

    #[test]
    fn store_compression_count_keeps_the_live_count_when_it_leads() {
        let connection = memory();
        insert_row(&connection, "lead", None, None, 1.0, None);
        let mut live = 2u64;
        store_compression_count_on(&connection, "lead", &mut live, None);
        assert_eq!(live, 2);
        assert_eq!(compression_count_on(&connection, "lead").expect("count"), 2);
    }

    #[test]
    fn store_compression_count_never_lowers_a_stored_count() {
        let connection = memory();
        insert_row(&connection, "kept", None, None, 1.0, None);
        set_compression_count_on(&connection, "kept", 5).expect("stored");
        let mut live = 0u64;
        store_compression_count_on(&connection, "kept", &mut live, None);
        assert_eq!(live, 0);
        assert_eq!(compression_count_on(&connection, "kept").expect("count"), 5);
    }

    #[test]
    fn store_compression_count_never_fails_the_caller() {
        let connection = Connection::open_in_memory().expect("memory");
        let mut live = 2u64;
        store_compression_count_on(&connection, "absent", &mut live, None);
        assert_eq!(live, 2);
    }

    #[test]
    fn compression_chain_answers_the_row_itself_without_a_child() {
        let connection = memory();
        insert_row(
            &connection,
            "alone",
            None,
            None,
            1.0,
            Some(COMPRESSION_END_REASON),
        );
        assert_eq!(
            compression_chain_on(&connection, "alone").expect("chain"),
            vec!["alone".to_owned()]
        );
        assert_eq!(
            compression_tip_on(&connection, "alone").expect("tip"),
            "alone"
        );
        assert_eq!(
            compression_chain_on(&connection, "").expect("empty chain"),
            Vec::<String>::new()
        );
        assert_eq!(
            compression_tip_on(&connection, "").expect("empty tip"),
            String::new()
        );
    }

    #[test]
    fn compression_chain_follows_a_compression_continuation() {
        let connection = memory();
        insert_row(
            &connection,
            "chain-root",
            None,
            Some("key"),
            1.0,
            Some(COMPRESSION_END_REASON),
        );
        insert_row(
            &connection,
            "chain-tip",
            Some("chain-root"),
            Some("key"),
            2.0,
            None,
        );
        assert_eq!(
            compression_chain_on(&connection, "chain-root").expect("chain"),
            vec!["chain-root".to_owned(), "chain-tip".to_owned()]
        );
        insert_row(
            &connection,
            "reset-ended",
            None,
            Some("key"),
            3.0,
            Some("session_reset"),
        );
        insert_row(
            &connection,
            "reset-child",
            Some("reset-ended"),
            Some("key"),
            4.0,
            None,
        );
        assert_eq!(
            compression_chain_on(&connection, "reset-ended").expect("chain"),
            vec!["reset-ended".to_owned()]
        );
    }

    #[test]
    fn compression_chain_skips_branch_reset_and_delegate_children() {
        let mut connection = memory();
        insert_row(
            &connection,
            "chain-parent",
            None,
            Some("key"),
            1.0,
            Some(COMPRESSION_END_REASON),
        );
        for (kind, child) in [
            (SessionLineageKind::Branch, "branch-child"),
            (SessionLineageKind::Reset, "reset-child"),
            (SessionLineageKind::Delegate, "delegate-child"),
        ] {
            let spec = NewSession {
                session_id: child.to_owned(),
                source: "cli".to_owned(),
                session_key: Some("key".to_owned()),
                parent_session_id: Some("chain-parent".to_owned()),
                lineage_kind: kind,
                ..NewSession::default()
            };
            create_session(&mut connection, &spec).expect("create child");
        }
        assert_eq!(
            compression_chain_on(&connection, "chain-parent").expect("chain"),
            vec!["chain-parent".to_owned()]
        );
        insert_row(
            &connection,
            "plain-continuation",
            Some("chain-parent"),
            Some("key"),
            5.0,
            None,
        );
        assert_eq!(
            compression_chain_on(&connection, "chain-parent").expect("chain"),
            vec!["chain-parent".to_owned(), "plain-continuation".to_owned()]
        );
    }

    #[test]
    fn compression_chain_stops_at_a_repeated_row() {
        let connection = memory();
        insert_row(
            &connection,
            "cycle-a",
            None,
            None,
            1.0,
            Some(COMPRESSION_END_REASON),
        );
        insert_row(
            &connection,
            "cycle-b",
            Some("cycle-a"),
            None,
            2.0,
            Some(COMPRESSION_END_REASON),
        );
        connection
            .execute(
                "UPDATE sessions SET parent_session_id = 'cycle-b' WHERE id = 'cycle-a'",
                [],
            )
            .expect("cycle");
        assert_eq!(
            compression_chain_on(&connection, "cycle-a").expect("chain"),
            vec!["cycle-a".to_owned(), "cycle-b".to_owned()]
        );
        assert_eq!(
            compression_tip_on(&connection, "cycle-a").expect("tip"),
            "cycle-b"
        );
    }
}
