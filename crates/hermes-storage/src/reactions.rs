//! Canonical user reaction metadata across stored copies and compaction.
//!
//! Reactions live inside a message row's `display_metadata` under the
//! [`REACTIONS_METADATA_KEY`] key, never in the model-facing content. This
//! module ports the upstream storage rules:
//!
//! - One reaction per author per message, with tapback set/replace/clear
//!   semantics.
//! - A write updates every stored copy of the same message identity across
//!   the session's compression lineage (live rows and archived rows alike).
//! - Reading unseen reactions is tolerant of malformed legacy metadata and
//!   supports a read-only pass plus an identity-filtered mark-seen pass so a
//!   compaction between the two passes cannot lose or repeat an announcement.
//! - Compaction copies inherit the current stored reactions instead of a
//!   stale live snapshot or a stripped copy.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashSet};

use hermes_core::{HermesError, HermesResult, Message, Role, SessionId};
use rusqlite::types::Value as SqlValue;
use rusqlite::{Connection, OptionalExtension, Transaction, params, params_from_iter};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::history_identity::{DisplayDigest, HistoryCopy, resolve_history};

/// Display-metadata key holding the reaction list.
pub const REACTIONS_METADATA_KEY: &str = "reactions";

/// One well-formed stored reaction entry.
///
/// Unknown fields are retained through `extra` so a read/write round trip does
/// not discard metadata written by a newer or older host.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MessageReaction {
    /// The reaction emoji text.
    #[serde(default)]
    pub emoji: String,
    /// Who set the reaction (`user`, `assistant`, or a transport identity).
    #[serde(default)]
    pub author: String,
    /// Unix timestamp when the reaction was recorded, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<f64>,
    /// Whether the reaction has already been announced to the model.
    #[serde(default)]
    pub seen: bool,
    /// Unknown fields preserved verbatim.
    #[serde(flatten, default)]
    pub extra: BTreeMap<String, Value>,
}

impl MessageReaction {
    /// Decode one reaction object tolerantly.
    ///
    /// Upstream `_reaction_list` keeps every well-formed object and reads the
    /// known fields with Python truthiness/coercion rules. Missing or
    /// wrongly-typed known fields default rather than discarding the entry.
    #[must_use]
    pub fn from_map(map: &Map<String, Value>) -> Self {
        let emoji = map.get("emoji").map_or_default(value_to_text);
        let author = map.get("author").map_or_default(value_to_text);
        let at = map.get("at").and_then(value_to_f64);
        let seen = map.get("seen").and_then(Value::as_bool).unwrap_or(false);
        let mut extra = BTreeMap::new();
        for (key, value) in map {
            if !matches!(key.as_str(), "emoji" | "author" | "at" | "seen") {
                extra.insert(key.clone(), value.clone());
            }
        }
        Self {
            emoji,
            author,
            at,
            seen,
            extra,
        }
    }

    /// Encode this reaction as a JSON object.
    #[must_use]
    pub fn to_value(&self) -> Value {
        let mut map = Map::new();
        for (key, value) in &self.extra {
            map.insert(key.clone(), value.clone());
        }
        map.insert("emoji".to_owned(), Value::String(self.emoji.clone()));
        map.insert("author".to_owned(), Value::String(self.author.clone()));
        if let Some(at) = self.at
            && let Some(number) = serde_json::Number::from_f64(at)
        {
            map.insert("at".to_owned(), Value::Number(number));
        }
        if self.seen {
            map.insert("seen".to_owned(), Value::Bool(true));
        }
        Value::Object(map)
    }
}

/// One unseen reaction as announced to a turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnseenReaction {
    /// The addressed row id (an archived copy reports its original row id).
    pub row_id: i64,
    /// The stored role of the reacted-to message.
    pub role: String,
    /// The reaction emoji text.
    pub emoji: String,
    /// The message content shown as the snippet.
    pub text: String,
}

/// A row location for read/update bookkeeping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum CopyTable {
    /// A live `messages` row.
    Live,
    /// An archived `messages_archive` row.
    Archive,
}

/// One stored copy that may carry reaction metadata.
#[derive(Debug, Clone)]
struct CopyRow {
    table: CopyTable,
    /// Live row id or archive id used for the `UPDATE` predicate.
    storage_id: i64,
    /// Public row id: live id or archived `original_id`.
    row_id: i64,
    message_uid: Option<String>,
    role: String,
    content: String,
    metadata_raw: Option<String>,
    /// Stored display kind, which can mark the row model-only.
    #[allow(dead_code)]
    display_kind: Option<String>,
}

impl CopyRow {
    /// The message identity used to deduplicate copies across lineage rows.
    fn identity_key(&self) -> IdentityKey {
        match self.message_uid.as_deref().filter(|uid| !uid.is_empty()) {
            Some(uid) => IdentityKey::Uid(uid.to_owned()),
            None => IdentityKey::Row(self.row_id),
        }
    }
}

/// Identity used when deduplicating reactions across copied stored rows.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum IdentityKey {
    Uid(String),
    Row(i64),
}

/// Tolerant display-metadata decode.
///
/// A malformed legacy blob is treated as absent metadata instead of failing
/// the caller, matching upstream `_decode_display_metadata`.
#[must_use]
pub fn decode_display_metadata(raw: Option<&str>) -> Option<Map<String, Value>> {
    let raw = raw?;
    if raw.trim().is_empty() {
        return None;
    }
    serde_json::from_str::<Value>(raw)
        .ok()
        .and_then(|value| value.as_object().cloned())
}

/// Extract well-formed reaction objects from display metadata.
#[must_use]
pub fn reaction_list_from_meta(meta: Option<&Map<String, Value>>) -> Vec<MessageReaction> {
    let Some(reactions) = meta
        .and_then(|meta| meta.get(REACTIONS_METADATA_KEY))
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    reactions
        .iter()
        .filter_map(Value::as_object)
        .map(MessageReaction::from_map)
        .collect()
}

/// Extract well-formed reaction objects from raw display-metadata JSON.
#[must_use]
pub fn reaction_list_from_raw(raw: Option<&str>) -> Vec<MessageReaction> {
    let meta = decode_display_metadata(raw);
    reaction_list_from_meta(meta.as_ref())
}

/// Merge current stored reactions onto a compacted copy's metadata.
///
/// The live message's reactions are the ones it was loaded with; the stored
/// row's are current. This strips stale live reaction entries and installs the
/// stored ones, leaving every other metadata key untouched.
#[must_use]
pub fn preserve_stored_reactions(
    loaded: Option<&Map<String, Value>>,
    stored_raw: Option<&str>,
) -> Option<Map<String, Value>> {
    let stored_meta = decode_display_metadata(stored_raw);
    let stored_reactions = reaction_list_from_meta(stored_meta.as_ref());
    if loaded.is_none() && stored_reactions.is_empty() {
        return None;
    }
    let mut metadata = loaded.cloned().unwrap_or_default();
    metadata.remove(REACTIONS_METADATA_KEY);
    if !stored_reactions.is_empty() {
        metadata.insert(
            REACTIONS_METADATA_KEY.to_owned(),
            Value::Array(
                stored_reactions
                    .iter()
                    .map(MessageReaction::to_value)
                    .collect(),
            ),
        );
    }
    if metadata.is_empty() {
        None
    } else {
        Some(metadata)
    }
}

/// Build the current stored-reaction map for one session's compression lineage.
///
/// Every `(message_uid, role)` that has a stored live or archived row is
/// present in the returned map, even when its reaction list is empty, so a
/// compaction can distinguish "original existed with no reactions" (strip the
/// carried stale reactions) from "no original exists" (leave the message's own
/// metadata alone). An identity whose every stored row is hidden from the
/// display history (withdrawn, or model-only) is present with an empty list,
/// so a compaction copy of that hidden row strips the stale reactions it
/// carried instead of resurrecting them.
pub(crate) fn stored_reaction_index(
    connection: &Connection,
    session_id: &SessionId,
) -> HermesResult<BTreeMap<(String, String), Vec<MessageReaction>>> {
    let lineage = crate::store::transcript_lineage_on(connection, session_id)?;
    let placeholders = sql_placeholders(lineage.len());
    let mut index: BTreeMap<(String, String), Vec<MessageReaction>> = BTreeMap::new();

    let live_sql = format!(
        "SELECT id, message_uid, role, display_metadata FROM messages \
         WHERE session_id IN ({placeholders}) \
           AND message_uid IS NOT NULL AND message_uid != '' \
         ORDER BY id ASC"
    );
    let live_params: Vec<SqlValue> = lineage
        .iter()
        .map(|id| SqlValue::Text(id.as_str().to_owned()))
        .collect();
    let mut statement = connection.prepare(live_sql.as_str()).map_err(sql_error)?;
    let rows = statement
        .query_map(params_from_iter(live_params.iter()), |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, Option<String>>(3)?,
            ))
        })
        .map_err(sql_error)?;
    let mut live_rows: Vec<(i64, String, String, Option<String>)> = Vec::new();
    for row in rows {
        live_rows.push(row.map_err(sql_error)?);
    }
    drop(statement);

    let archive_sql = format!(
        "SELECT original_id, message_uid, role, display_metadata FROM messages_archive \
         WHERE session_id IN ({placeholders}) \
           AND message_uid IS NOT NULL AND message_uid != '' \
         ORDER BY archive_id DESC"
    );
    let mut statement = connection
        .prepare(archive_sql.as_str())
        .map_err(sql_error)?;
    let rows = statement
        .query_map(params_from_iter(live_params.iter()), |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, Option<String>>(3)?,
            ))
        })
        .map_err(sql_error)?;
    let mut archive_rows: Vec<(i64, String, String, Option<String>)> = Vec::new();
    for row in rows {
        archive_rows.push(row.map_err(sql_error)?);
    }
    drop(statement);

    // A row a display read would hide (withdrawn identity, model-only) never
    // contributes its reactions to a compaction copy, but its identity stays
    // in the index mapped to an empty list: a compaction copy of that hidden
    // row must strip the stale reactions it carried instead of treating them
    // as unknown new rows and resurrecting them.
    let visible = visible_row_positions(connection, session_id, &lineage)?;
    for (row_id, uid, role, raw) in live_rows {
        if !visible.contains(&row_id) {
            index.entry((uid, role)).or_default();
            continue;
        }
        index.insert((uid, role), reaction_list_from_raw(raw.as_deref()));
    }
    for (row_id, uid, role, raw) in archive_rows {
        if !visible.contains(&row_id) {
            index.entry((uid, role)).or_default();
            continue;
        }
        index
            .entry((uid, role))
            .or_insert_with(|| reaction_list_from_raw(raw.as_deref()));
    }
    // A takeback deletes both the live row and its archived copy while
    // recording the withdrawn identity in `removed_message_identities`, so
    // no live/archived scan can see it any more. The identity still pins its
    // (uid, role) to an empty list here: a compaction copy that still
    // carries the withdrawn reactions must strip them instead of treating
    // them as unknown new rows and resurrecting them.
    for member in crate::store::session_lineage_for_tombstones(connection, session_id)? {
        let mut statement = connection
            .prepare(
                "SELECT message_uid, role FROM removed_message_identities \
                 WHERE session_id = ?1 \
                   AND message_uid IS NOT NULL AND message_uid != '' \
                   AND role IS NOT NULL AND role != ''",
            )
            .map_err(sql_error)?;
        let rows = statement
            .query_map(params![member.as_str()], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })
            .map_err(sql_error)?;
        for row in rows {
            let (uid, role) = row.map_err(sql_error)?;
            index.entry((uid, role)).or_default();
        }
    }
    Ok(index)
}

/// Apply a stored-reaction index to one message before writing it as a copy.
pub(crate) fn apply_reaction_index(
    message: &Message,
    index: &BTreeMap<(String, String), Vec<MessageReaction>>,
) -> Message {
    let Some(uid) = message.uid.as_deref().filter(|uid| !uid.is_empty()) else {
        return message.clone();
    };
    if !matches!(message.role, Role::User | Role::Assistant) {
        return message.clone();
    }
    let Some(stored) = index.get(&(uid.to_owned(), role_to_str(message.role).to_owned())) else {
        return message.clone();
    };
    let mut metadata = message.display_metadata.clone().unwrap_or_default();
    metadata.remove(REACTIONS_METADATA_KEY);
    if !stored.is_empty() {
        metadata.insert(
            REACTIONS_METADATA_KEY.to_owned(),
            Value::Array(stored.iter().map(MessageReaction::to_value).collect()),
        );
    }
    let mut copy = message.clone();
    copy.display_metadata = if metadata.is_empty() {
        None
    } else {
        Some(metadata)
    };
    copy
}

impl crate::store::StateStore {
    /// Set, replace, or clear one author's reaction on every stored copy of a
    /// message in the session's visible resume lineage.
    ///
    /// `emoji = None` (or an empty string) clears the author's reaction; the
    /// same emoji again also clears (tapback semantics); a different emoji
    /// replaces it. `None` is returned when `message_row_id` does not belong to
    /// the session's visible lineage, and nothing is written in that case.
    ///
    /// # Errors
    ///
    /// Returns a storage error when the metadata cannot be serialized within
    /// the display-metadata bound or the database write fails.
    pub fn set_message_reaction(
        &self,
        session_id: &SessionId,
        message_row_id: i64,
        emoji: Option<&str>,
        author: &str,
    ) -> HermesResult<Option<Vec<MessageReaction>>> {
        if session_id.as_str().is_empty() {
            return Ok(None);
        }
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .map_err(sql_error)?;
        let lineage = crate::store::transcript_lineage_on(&transaction, session_id)?;
        let Some((message_uid, role)) = addressed_identity(&transaction, &lineage, message_row_id)?
        else {
            return Ok(None);
        };
        let copies = message_copies(
            &transaction,
            session_id,
            &lineage,
            message_row_id,
            message_uid.as_deref(),
            &role,
        )?;
        let Some(addressed) = copies.iter().find(|copy| copy.row_id == message_row_id) else {
            return Ok(None);
        };
        let existing = reaction_list_from_raw(addressed.metadata_raw.as_deref());
        let previous_emoji = existing
            .iter()
            .find(|reaction| reaction.author == author)
            .map(|reaction| reaction.emoji.clone());
        let mut reactions: Vec<MessageReaction> = existing
            .into_iter()
            .filter(|reaction| reaction.author != author)
            .collect();
        let next_emoji = emoji.filter(|emoji| !emoji.is_empty());
        if let Some(next_emoji) = next_emoji
            && previous_emoji.as_deref() != Some(next_emoji)
        {
            reactions.push(MessageReaction {
                emoji: next_emoji.to_owned(),
                author: author.to_owned(),
                at: Some(now_reaction_time()),
                seen: false,
                extra: BTreeMap::new(),
            });
        }
        let encoded_reactions =
            Value::Array(reactions.iter().map(MessageReaction::to_value).collect());
        let mut written = BTreeSet::new();
        for copy in &copies {
            if !written.insert((copy.table, copy.storage_id)) {
                continue;
            }
            let mut metadata =
                decode_display_metadata(copy.metadata_raw.as_deref()).unwrap_or_default();
            if reactions.is_empty() {
                metadata.remove(REACTIONS_METADATA_KEY);
            } else {
                metadata.insert(REACTIONS_METADATA_KEY.to_owned(), encoded_reactions.clone());
            }
            let serialized = crate::store::serialize_display_metadata(if metadata.is_empty() {
                None
            } else {
                Some(&metadata)
            })?;
            update_copy_metadata(&transaction, copy, serialized.as_deref())?;
        }
        transaction.commit().map_err(sql_error)?;
        Ok(Some(reactions))
    }

    /// Return `author`'s not-yet-announced reactions on the active and
    /// compaction-archived rows of the session's resume lineage, in row order.
    ///
    /// With `mark = true` the returned reactions are marked seen in the same
    /// transaction. `mark = false` performs a read-only pass. `only` limits a
    /// marking pass to the entries an earlier read returned (matched by row id
    /// and emoji, then applied to every copy by message identity), so a
    /// reaction set since the read stays unseen.
    ///
    /// Malformed legacy reaction metadata is ignored without failing the read.
    ///
    /// # Errors
    ///
    /// Returns a storage error when the database read or write fails.
    pub fn take_unseen_reactions(
        &self,
        session_id: &SessionId,
        author: &str,
        mark: bool,
        only: Option<&[UnseenReaction]>,
    ) -> HermesResult<Vec<UnseenReaction>> {
        if session_id.as_str().is_empty() {
            return Ok(Vec::new());
        }
        if !mark {
            let connection = self.lock()?;
            return unseen_reactions_on(&connection, session_id, author, None);
        }
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .map_err(sql_error)?;
        let lineage = crate::store::transcript_lineage_on(&transaction, session_id)?;
        let rows = reaction_bearing_rows(&transaction, session_id, &lineage)?;
        let all_unseen = unseen_from_rows(&rows, author);
        let filtered = filter_found(&all_unseen, only);
        let result = collect_unseen(&filtered);
        if !filtered.is_empty() {
            let wanted: Option<HashSet<(IdentityKey, String)>> = only.map(|_| {
                filtered
                    .iter()
                    .map(|(row, reaction)| (row.identity_key(), reaction.emoji.clone()))
                    .collect()
            });
            let mut updated: BTreeSet<(CopyTable, i64)> = BTreeSet::new();
            for row in &rows {
                if updated.contains(&(row.table, row.storage_id)) {
                    continue;
                }
                let mut metadata =
                    decode_display_metadata(row.metadata_raw.as_deref()).unwrap_or_default();
                let mut reactions = reaction_list_from_meta(Some(&metadata));
                let mut changed = false;
                let key_identity = row.identity_key();
                for reaction in &mut reactions {
                    if reaction.author != author || reaction.seen {
                        continue;
                    }
                    if let Some(wanted) = &wanted
                        && !wanted.contains(&(key_identity.clone(), reaction.emoji.clone()))
                    {
                        continue;
                    }
                    reaction.seen = true;
                    changed = true;
                }
                if changed {
                    metadata.insert(
                        REACTIONS_METADATA_KEY.to_owned(),
                        Value::Array(reactions.iter().map(MessageReaction::to_value).collect()),
                    );
                    let serialized = crate::store::serialize_display_metadata(Some(&metadata))?;
                    update_copy_metadata(&transaction, row, serialized.as_deref())?;
                    updated.insert((row.table, row.storage_id));
                }
            }
        }
        transaction.commit().map_err(sql_error)?;
        Ok(result)
    }

    /// Return the newest open session row matching one origin across every
    /// known id of one messaging chat.
    ///
    /// This is the production-table counterpart of the upstream routing
    /// repository's multi-chat `session_for_origin`: every id in `chat_ids` is
    /// weighed together, ASCII case folding applies to the platform, and an
    /// open row is one without a durable `StateStore` stop marker. With
    /// `user_id`, the newest exact sender match wins; without it, rows carrying
    /// more than one distinct non-empty sender read `None`.
    ///
    /// # Errors
    ///
    /// Returns a storage error when the database read fails.
    pub fn session_for_origin_chats(
        &self,
        platform: &str,
        chat_ids: &[String],
        thread_id: Option<&str>,
        user_id: Option<&str>,
    ) -> HermesResult<Option<SessionId>> {
        crate::chat_routing::session_for_origin_production(
            self, platform, chat_ids, thread_id, user_id,
        )
    }
}

/// Read one addressed row's identity from live rows, then archived copies.
fn addressed_identity(
    connection: &Connection,
    lineage: &[SessionId],
    message_row_id: i64,
) -> HermesResult<Option<(Option<String>, String)>> {
    let placeholders = sql_placeholders(lineage.len());
    let live_sql = format!(
        "SELECT message_uid, role FROM messages \
         WHERE id = ? AND session_id IN ({placeholders})"
    );
    let mut params = vec![SqlValue::Integer(message_row_id)];
    params.extend(
        lineage
            .iter()
            .map(|id| SqlValue::Text(id.as_str().to_owned())),
    );
    let live: Option<(Option<String>, String)> = connection
        .query_row(&live_sql, params_from_iter(params.iter()), |row| {
            Ok((row.get(0)?, row.get(1)?))
        })
        .optional()
        .map_err(sql_error)?;
    if live.is_some() {
        return Ok(live);
    }
    let archive_sql = format!(
        "SELECT message_uid, role FROM messages_archive \
         WHERE original_id = ? AND session_id IN ({placeholders}) \
         ORDER BY archive_id DESC LIMIT 1"
    );
    connection
        .query_row(&archive_sql, params_from_iter(params.iter()), |row| {
            Ok((row.get(0)?, row.get(1)?))
        })
        .optional()
        .map_err(sql_error)
}

/// Load every live and archived copy matching one message identity.
///
/// Copies a display read would hide (a withdrawn identity, a model-only row)
/// are left out, so a reaction never lands on or announces through a row the
/// transcript no longer shows.
fn message_copies(
    connection: &Connection,
    session_id: &SessionId,
    lineage: &[SessionId],
    message_row_id: i64,
    message_uid: Option<&str>,
    role: &str,
) -> HermesResult<Vec<CopyRow>> {
    let placeholders = sql_placeholders(lineage.len());
    let mut copies = Vec::new();
    if let Some(uid) = message_uid.filter(|uid| !uid.is_empty()) {
        let live_sql = format!(
            "SELECT id, id, message_uid, role, content, display_metadata, display_kind \
             FROM messages \
             WHERE session_id IN ({placeholders}) AND message_uid = ? AND role = ? \
             ORDER BY id ASC"
        );
        let mut params: Vec<SqlValue> = lineage
            .iter()
            .map(|id| SqlValue::Text(id.as_str().to_owned()))
            .collect();
        params.push(SqlValue::Text(uid.to_owned()));
        params.push(SqlValue::Text(role.to_owned()));
        collect_copies(connection, &live_sql, &params, CopyTable::Live, &mut copies)?;

        let archive_sql = format!(
            "SELECT archive_id, original_id, message_uid, role, content, display_metadata, \
             display_kind \
             FROM messages_archive \
             WHERE session_id IN ({placeholders}) AND message_uid = ? AND role = ? \
             ORDER BY archive_id ASC"
        );
        collect_copies(
            connection,
            &archive_sql,
            &params,
            CopyTable::Archive,
            &mut copies,
        )?;
    } else {
        let live_sql = format!(
            "SELECT id, id, message_uid, role, content, display_metadata, display_kind \
             FROM messages \
             WHERE session_id IN ({placeholders}) AND id = ?"
        );
        let mut params: Vec<SqlValue> = lineage
            .iter()
            .map(|id| SqlValue::Text(id.as_str().to_owned()))
            .collect();
        params.push(SqlValue::Integer(message_row_id));
        collect_copies(connection, &live_sql, &params, CopyTable::Live, &mut copies)?;

        let archive_sql = format!(
            "SELECT archive_id, original_id, message_uid, role, content, display_metadata, \
             display_kind \
             FROM messages_archive \
             WHERE session_id IN ({placeholders}) AND original_id = ? \
             ORDER BY archive_id ASC"
        );
        collect_copies(
            connection,
            &archive_sql,
            &params,
            CopyTable::Archive,
            &mut copies,
        )?;
    }
    let visible = visible_row_positions(connection, session_id, lineage)?;
    copies.retain(|copy| visible.contains(&copy.row_id));
    copies.sort_by_key(|copy| {
        (
            copy.row_id != message_row_id,
            copy.table == CopyTable::Archive,
        )
    });
    Ok(copies)
}

fn collect_copies(
    connection: &Connection,
    query: &str,
    query_params: &[SqlValue],
    table: CopyTable,
    output: &mut Vec<CopyRow>,
) -> HermesResult<()> {
    let mut statement = connection.prepare(query).map_err(sql_error)?;
    let rows = statement
        .query_map(params_from_iter(query_params.iter()), |row| {
            Ok(CopyRow {
                table,
                storage_id: row.get(0)?,
                row_id: row.get(1)?,
                message_uid: row.get(2)?,
                role: row.get(3)?,
                content: row.get(4)?,
                metadata_raw: row.get(5)?,
                display_kind: row.get(6)?,
            })
        })
        .map_err(sql_error)?;
    for row in rows {
        output.push(row.map_err(sql_error)?);
    }
    Ok(())
}

fn update_copy_metadata(
    transaction: &Transaction<'_>,
    copy: &CopyRow,
    serialized: Option<&str>,
) -> HermesResult<()> {
    match copy.table {
        CopyTable::Live => {
            transaction
                .execute(
                    "UPDATE messages SET display_metadata = ?2 WHERE id = ?1",
                    params![copy.storage_id, serialized],
                )
                .map_err(sql_error)?;
        }
        CopyTable::Archive => {
            transaction
                .execute(
                    "UPDATE messages_archive SET display_metadata = ?2 WHERE archive_id = ?1",
                    params![copy.storage_id, serialized],
                )
                .map_err(sql_error)?;
        }
    }
    Ok(())
}

/// Load every reaction-bearing row in the given lineage that a display read
/// would still show.
///
/// Rows hidden by a removal tombstone and model-only rows never contribute an
/// unseen reaction, so a withdrawn or hidden row cannot resurrect in a
/// reaction note.
fn reaction_bearing_rows(
    connection: &Connection,
    session_id: &SessionId,
    lineage: &[SessionId],
) -> HermesResult<Vec<CopyRow>> {
    let placeholders = sql_placeholders(lineage.len());
    let params: Vec<SqlValue> = lineage
        .iter()
        .map(|id| SqlValue::Text(id.as_str().to_owned()))
        .collect();
    let mut rows = Vec::new();
    let live_sql = format!(
        "SELECT id, id, message_uid, role, content, display_metadata, display_kind \
         FROM messages \
         WHERE session_id IN ({placeholders}) \
           AND display_metadata IS NOT NULL \
           AND display_metadata LIKE '%reactions%' \
         ORDER BY id ASC"
    );
    collect_copies(connection, &live_sql, &params, CopyTable::Live, &mut rows)?;
    let archive_sql = format!(
        "SELECT archive_id, original_id, message_uid, role, content, display_metadata, \
         display_kind \
         FROM messages_archive \
         WHERE session_id IN ({placeholders}) \
           AND display_metadata IS NOT NULL \
           AND display_metadata LIKE '%reactions%' \
         ORDER BY archive_id ASC"
    );
    collect_copies(
        connection,
        &archive_sql,
        &params,
        CopyTable::Archive,
        &mut rows,
    )?;
    let visible = visible_row_positions(connection, session_id, lineage)?;
    rows.retain(|row| visible.contains(&row.row_id));
    Ok(rows)
}

/// The row positions a display-history read would still show across `lineage`.
///
/// This mirrors the display read's resolution: every live and archived row of
/// the lineage resolves beside the lineage's removal tombstones, so an
/// identity whose newest copy was taken back hides its remaining copies, a
/// newer copy revives its identity, and a model-only row never takes a slot.
fn visible_row_positions(
    connection: &Connection,
    session_id: &SessionId,
    lineage: &[SessionId],
) -> HermesResult<BTreeSet<i64>> {
    let mut copies: Vec<HistoryCopy> = Vec::new();
    for member in lineage {
        let params: Vec<SqlValue> = vec![SqlValue::Text(member.as_str().to_owned())];
        let live_sql = "SELECT id, role, content, tool_calls_json, tool_call_id, tool_name, \
         message_uid, display_kind, display_metadata, created_at \
         FROM messages WHERE session_id = ?1 ORDER BY id ASC";
        collect_history_copies(connection, live_sql, &params, member.as_str(), &mut copies)?;
        let archive_sql = "SELECT original_id, role, content, tool_calls_json, tool_call_id, \
         tool_name, message_uid, display_kind, display_metadata, created_at \
         FROM messages_archive WHERE session_id = ?1 ORDER BY archive_id ASC";
        collect_history_copies(
            connection,
            archive_sql,
            &params,
            member.as_str(),
            &mut copies,
        )?;
    }
    for member in crate::store::session_lineage_for_tombstones(connection, session_id)? {
        crate::store::append_removed_identity_copies(
            connection,
            &member,
            member.as_str(),
            &mut copies,
        )?;
    }
    Ok(resolve_history(&copies).visible_ids.into_iter().collect())
}

/// Append one scanned row's display copy, marking model-only rows.
fn collect_history_copies(
    connection: &Connection,
    query: &str,
    query_params: &[SqlValue],
    segment: &str,
    output: &mut Vec<HistoryCopy>,
) -> HermesResult<()> {
    let mut statement = connection.prepare(query).map_err(sql_error)?;
    let rows = statement
        .query_map(params_from_iter(query_params.iter()), |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, Option<String>>(3)?,
                row.get::<_, Option<String>>(4)?,
                row.get::<_, Option<String>>(5)?,
                row.get::<_, Option<String>>(6)?,
                row.get::<_, Option<String>>(7)?,
                row.get::<_, Option<String>>(8)?,
                row.get::<_, String>(9)?,
            ))
        })
        .map_err(sql_error)?;
    for row in rows {
        let (
            id,
            role,
            content,
            tool_calls_json,
            tool_call_id,
            tool_name,
            message_uid,
            display_kind,
            metadata_raw,
            created_at,
        ) = row.map_err(sql_error)?;
        let mut copy = HistoryCopy::display(
            id,
            segment.to_owned(),
            DisplayDigest::text(role, content, stored_timestamp(&created_at)).with_tools(
                tool_call_id,
                tool_name,
                tool_calls_json.unwrap_or_default(),
            ),
        );
        if let Some(uid) = message_uid.as_deref().filter(|uid| !uid.is_empty()) {
            copy = copy.with_uid(uid.to_owned());
        }
        if row_is_model_only(display_kind.as_deref(), metadata_raw.as_deref()) {
            copy = copy.model_only();
        }
        output.push(copy);
    }
    Ok(())
}

/// The second-resolution Unix timestamp of one stored `created_at` cell.
///
/// A blank or malformed cell reads as `0`, which only weakens a legacy
/// digest pairing without failing the read.
fn stored_timestamp(created_at: &str) -> i64 {
    time::OffsetDateTime::parse(created_at, &time::format_description::well_known::Rfc3339)
        .map_or(0, |value| {
            value.to_offset(time::UtcOffset::UTC).unix_timestamp()
        })
}

/// Whether a row's stored columns mark it model-only and never displayable.
fn row_is_model_only(display_kind: Option<&str>, metadata_raw: Option<&str>) -> bool {
    hermes_core::is_hidden_display_kind(display_kind)
        || hermes_core::is_machinery_display_kind(display_kind)
        || decode_display_metadata(metadata_raw)
            .and_then(|meta| meta.get("model_only").and_then(Value::as_bool))
            == Some(true)
}

fn unseen_reactions_on(
    connection: &Connection,
    session_id: &SessionId,
    author: &str,
    only: Option<&[UnseenReaction]>,
) -> HermesResult<Vec<UnseenReaction>> {
    let lineage = crate::store::transcript_lineage_on(connection, session_id)?;
    let rows = reaction_bearing_rows(connection, session_id, &lineage)?;
    let found = unseen_from_rows(&rows, author);
    let filtered = filter_found(&found, only);
    Ok(collect_unseen(&filtered))
}

fn unseen_from_rows<'a>(rows: &'a [CopyRow], author: &str) -> Vec<(&'a CopyRow, MessageReaction)> {
    let mut found = Vec::new();
    for row in rows {
        let metadata = decode_display_metadata(row.metadata_raw.as_deref());
        for reaction in reaction_list_from_meta(metadata.as_ref()) {
            if reaction.author == author && !reaction.seen {
                found.push((row, reaction));
            }
        }
    }
    found
}

fn filter_found<'a>(
    found: &[(&'a CopyRow, MessageReaction)],
    only: Option<&[UnseenReaction]>,
) -> Vec<(&'a CopyRow, MessageReaction)> {
    let Some(only) = only else {
        return found.to_vec();
    };
    let requested: HashSet<(i64, String)> = only
        .iter()
        .map(|entry| (entry.row_id, entry.emoji.clone()))
        .collect();
    let wanted: HashSet<(IdentityKey, String)> = found
        .iter()
        .filter(|(row, reaction)| requested.contains(&(row.row_id, reaction.emoji.clone())))
        .map(|(row, reaction)| (row.identity_key(), reaction.emoji.clone()))
        .collect();
    found
        .iter()
        .filter(|(row, reaction)| wanted.contains(&(row.identity_key(), reaction.emoji.clone())))
        .cloned()
        .collect()
}

fn collect_unseen(found: &[(&CopyRow, MessageReaction)]) -> Vec<UnseenReaction> {
    let mut seen_keys: HashSet<(IdentityKey, String)> = HashSet::new();
    let mut pending = Vec::new();
    for (row, reaction) in found {
        let key = (row.identity_key(), reaction.emoji.clone());
        if !seen_keys.insert(key) {
            continue;
        }
        pending.push(UnseenReaction {
            row_id: row.row_id,
            role: row.role.clone(),
            emoji: reaction.emoji.clone(),
            text: row.content.clone(),
        });
    }
    pending
}

fn value_to_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Bool(flag) => flag.to_string(),
        Value::Number(number) => number.to_string(),
        Value::Null | Value::Array(_) | Value::Object(_) => String::new(),
    }
}

fn value_to_f64(value: &Value) -> Option<f64> {
    value.as_f64().or_else(|| {
        value.as_i64().map(|integer| {
            #[allow(clippy::cast_precision_loss)]
            let number = integer as f64;
            number
        })
    })
}

fn now_reaction_time() -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let nanos = time::OffsetDateTime::now_utc().unix_timestamp_nanos() as f64;
    nanos / 1_000_000_000.0
}

fn sql_placeholders(count: usize) -> String {
    std::iter::repeat_n("?", count)
        .collect::<Vec<_>>()
        .join(", ")
}

fn role_to_str(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

#[allow(clippy::needless_pass_by_value)]
fn sql_error(error: rusqlite::Error) -> HermesError {
    HermesError::Storage(error.to_string())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use hermes_core::{SessionMetadata, TokenUsage};
    use serde_json::json;
    use time::OffsetDateTime;

    use super::*;
    use crate::store::StateStore;

    fn session_meta(id: &str) -> SessionMetadata {
        let now = OffsetDateTime::now_utc();
        SessionMetadata {
            id: SessionId(id.to_owned()),
            title: format!("Session {id}"),
            platform: "cli".to_owned(),
            provider: "test-provider".to_owned(),
            model: "test-model".to_owned(),
            cwd: ".".to_owned(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
            turn_started_at: None,
        }
    }

    fn message(role: Role, content: &str, uid: Option<&str>) -> Message {
        let mut message = match role {
            Role::System => Message::system(content),
            Role::User => Message::user(content),
            Role::Assistant => Message::assistant(content, None, Vec::new()),
            Role::Tool => Message::tool_result("call-1", "tool", content),
        };
        message.uid = uid.map(str::to_owned);
        message
    }

    fn store_with_session(id: &str) -> StateStore {
        let store = StateStore::open_in_memory().unwrap();
        store.create_session(&session_meta(id)).unwrap();
        store
    }

    #[test]
    fn reaction_note_snippet_is_scrubbed_by_type_not_by_failure() {
        let mut meta = Map::new();
        meta.insert(
            "reactions".to_owned(),
            json!([
                {"emoji": "👍", "author": "user", "at": 1.5},
                {"emoji": 3, "author": "user", "seen": true},
                "not an object",
                null
            ]),
        );
        let reactions = reaction_list_from_meta(Some(&meta));
        assert_eq!(reactions.len(), 2);
        assert_eq!(reactions[0].emoji, "👍");
        assert_eq!(reactions[0].at, Some(1.5));
        assert_eq!(reactions[1].emoji, "3");
        assert!(reactions[1].seen);
    }

    #[test]
    fn malformed_legacy_reaction_metadata_is_tolerated() {
        assert!(reaction_list_from_raw(Some("{not json")).is_empty());
        assert!(reaction_list_from_raw(Some("[]")).is_empty());
        assert_eq!(
            decode_display_metadata(Some("{\"reactions\":"))
                .as_ref()
                .map(Map::len),
            None
        );
        let mut meta = Map::new();
        meta.insert("reactions".to_owned(), Value::String("broken".to_owned()));
        assert!(reaction_list_from_meta(Some(&meta)).is_empty());
    }

    #[test]
    fn tapback_set_replace_clear_updates_every_copy() {
        let store = store_with_session("react-copy");
        let session = SessionId("react-copy".to_owned());
        let row_id = store
            .append_message(
                &session,
                &message(Role::Assistant, "use flexbox", Some("a-1")),
            )
            .unwrap();

        let first = store
            .set_message_reaction(&session, row_id, Some("👍"), "user")
            .unwrap()
            .unwrap();
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].emoji, "👍");
        assert_eq!(first[0].author, "user");
        assert!(!first[0].seen);

        let replaced = store
            .set_message_reaction(&session, row_id, Some("🎉"), "user")
            .unwrap()
            .unwrap();
        assert_eq!(replaced.len(), 1);
        assert_eq!(replaced[0].emoji, "🎉");

        let cleared = store
            .set_message_reaction(&session, row_id, Some("🎉"), "user")
            .unwrap()
            .unwrap();
        assert!(cleared.is_empty());
        let loaded = store.load_messages(&session).unwrap();
        assert!(loaded[0].display_metadata.is_none());

        let again = store
            .set_message_reaction(&session, row_id, Some("👍"), "user")
            .unwrap()
            .unwrap();
        assert_eq!(again.len(), 1);
        assert!(
            store
                .set_message_reaction(&session, row_id, None, "user")
                .unwrap()
                .unwrap()
                .is_empty()
        );
        assert!(
            store
                .set_message_reaction(&SessionId("missing".to_owned()), row_id, Some("👍"), "user")
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn compaction_archive_and_replacement_keep_current_reactions_visible() {
        let store = store_with_session("react-compact");
        let session = SessionId("react-compact".to_owned());
        store
            .append_message(
                &session,
                &message(Role::User, "how do i center a div", Some("u-1")),
            )
            .unwrap();
        let assistant_row = store
            .append_message(
                &session,
                &message(Role::Assistant, "use flexbox", Some("a-1")),
            )
            .unwrap();
        store
            .set_message_reaction(&session, assistant_row, Some("👍"), "user")
            .unwrap();

        // Replace the transcript the way compaction does: the archived row and
        // the fresh copy both carry the current reaction.
        let mut carried_user = message(Role::User, "how do i center a div", Some("u-1"));
        carried_user.display_metadata = Some(Map::new());
        let mut carried_assistant = message(Role::Assistant, "use flexbox", Some("a-1"));
        carried_assistant.display_metadata = Some(Map::new());
        store
            .replace_messages_compressed(
                &session,
                &[carried_user.clone(), carried_assistant.clone()],
                "compacted",
            )
            .unwrap();

        let loaded = store.load_messages(&session).unwrap();
        assert_eq!(
            reaction_list_from_meta(loaded[1].display_metadata.as_ref())[0].emoji,
            "👍"
        );
        let unseen = store
            .take_unseen_reactions(&session, "user", false, None)
            .unwrap();
        assert_eq!(unseen.len(), 1);
        assert_eq!(unseen[0].emoji, "👍");
        assert_eq!(unseen[0].text, "use flexbox");

        // Reacting through the archived row id reaches the live copy too.
        store
            .set_message_reaction(&session, assistant_row, Some("🔥"), "user")
            .unwrap();
        let seen_after = store
            .take_unseen_reactions(&session, "user", true, None)
            .unwrap();
        assert_eq!(seen_after.len(), 1);
        assert_eq!(seen_after[0].emoji, "🔥");
        assert!(
            store
                .take_unseen_reactions(&session, "user", false, None)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn in_place_compaction_rewrites_preserve_reactions_and_read_only_take_is_safe() {
        let store = store_with_session("react-inplace");
        let session = SessionId("react-inplace".to_owned());
        store
            .append_message(&session, &message(Role::User, "question", Some("u-1")))
            .unwrap();
        let assistant_row = store
            .append_message(&session, &message(Role::Assistant, "answer", Some("a-1")))
            .unwrap();
        store
            .set_message_reaction(&session, assistant_row, Some("👍"), "user")
            .unwrap();

        // A failed/stopped turn reads the note without marking it.
        let pending = store
            .take_unseen_reactions(&session, "user", false, None)
            .unwrap();
        assert_eq!(pending.len(), 1);
        let not_marked = store
            .take_unseen_reactions(&session, "user", false, None)
            .unwrap();
        assert_eq!(not_marked.len(), 1);

        // A compaction copied the carried message while the note was pending.
        let mut carried = message(Role::Assistant, "answer", Some("a-1"));
        carried.display_metadata = Some(Map::new());
        let watermark: i64 = store
            .lock()
            .unwrap()
            .query_row(
                "SELECT COALESCE(MAX(id), 0) FROM messages WHERE session_id = ?1",
                params![session.as_str()],
                |row| row.get(0),
            )
            .unwrap();
        assert!(
            store
                .try_acquire_compression_lock(&session, "holder", 60)
                .unwrap()
        );
        store
            .replace_messages_in_place_compressed(
                &session,
                &[message(Role::User, "summary", Some("s-1"))],
                &[carried],
                watermark,
                "holder",
                "compacted",
            )
            .unwrap();
        store.release_compression_lock(&session, "holder").unwrap();

        let loaded = store.load_messages(&session).unwrap();
        let assistant = loaded
            .iter()
            .find(|message| message.uid.as_deref() == Some("a-1"))
            .unwrap();
        assert_eq!(
            reaction_list_from_meta(assistant.display_metadata.as_ref())[0].emoji,
            "👍"
        );

        // The filtered mark pass follows the saved identity into the rewritten copy.
        let marked = store
            .take_unseen_reactions(&session, "user", true, Some(&pending))
            .unwrap();
        assert_eq!(marked.len(), 1);
        assert!(
            store
                .take_unseen_reactions(&session, "user", false, None)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn a_reaction_set_after_a_read_stays_unseen_when_marking_the_older_read() {
        let store = store_with_session("react-filter");
        let session = SessionId("react-filter".to_owned());
        let first = store
            .append_message(&session, &message(Role::Assistant, "first", Some("a-1")))
            .unwrap();
        let second = store
            .append_message(&session, &message(Role::Assistant, "second", Some("a-2")))
            .unwrap();
        store
            .set_message_reaction(&session, first, Some("👍"), "user")
            .unwrap();
        let read = store
            .take_unseen_reactions(&session, "user", false, None)
            .unwrap();
        assert_eq!(read.len(), 1);
        store
            .set_message_reaction(&session, second, Some("🎉"), "user")
            .unwrap();
        let marked = store
            .take_unseen_reactions(&session, "user", true, Some(&read))
            .unwrap();
        assert_eq!(marked.len(), 1);
        assert_eq!(marked[0].row_id, first);
        let left = store
            .take_unseen_reactions(&session, "user", false, None)
            .unwrap();
        assert_eq!(left.len(), 1);
        assert_eq!(left[0].row_id, second);
        assert_eq!(left[0].emoji, "🎉");
    }

    #[test]
    fn lineage_copies_all_receive_the_same_reaction() {
        let store = StateStore::open_in_memory().unwrap();
        let parent = SessionId("react-parent".to_owned());
        store
            .create_session(&session_meta(parent.as_str()))
            .unwrap();
        let parent_row = store
            .append_message(
                &parent,
                &message(Role::Assistant, "shared answer", Some("shared-1")),
            )
            .unwrap();
        store.stop_session(&parent, "compression").unwrap();
        let mut child_meta = session_meta("react-child");
        child_meta.parent_session_id = Some(parent.clone());
        child_meta.platform = "compression".to_owned();
        store.create_session(&child_meta).unwrap();
        store
            .set_session_lineage_kind(&child_meta.id, "compression")
            .unwrap();
        store
            .append_message(
                &child_meta.id,
                &message(Role::Assistant, "shared answer", Some("shared-1")),
            )
            .unwrap();
        store
            .set_message_reaction(&child_meta.id, parent_row, Some("👍"), "user")
            .unwrap();
        for session in [&parent, &child_meta.id] {
            let loaded = store.load_messages(session).unwrap();
            assert_eq!(
                reaction_list_from_meta(loaded[0].display_metadata.as_ref())[0].emoji,
                "👍",
                "session {}",
                session.as_str()
            );
        }
        let unseen = store
            .take_unseen_reactions(&child_meta.id, "user", true, None)
            .unwrap();
        assert_eq!(unseen.len(), 1);
        assert_eq!(unseen[0].text, "shared answer");
        for session in [&parent, &child_meta.id] {
            let loaded = store.load_messages(session).unwrap();
            assert!(reaction_list_from_meta(loaded[0].display_metadata.as_ref())[0].seen);
        }
    }

    #[test]
    fn reaction_metadata_preserves_other_display_keys() {
        let store = store_with_session("react-keys");
        let session = SessionId("react-keys".to_owned());
        let mut msg = message(Role::Assistant, "answer", Some("a-1"));
        let mut meta = Map::new();
        meta.insert("display_hint".to_owned(), Value::String("keep".to_owned()));
        msg.display_metadata = Some(meta);
        let row = store.append_message(&session, &msg).unwrap();
        store
            .set_message_reaction(&session, row, Some("👍"), "user")
            .unwrap();
        let loaded = store.load_messages(&session).unwrap();
        let meta = loaded[0].display_metadata.as_ref().unwrap();
        assert_eq!(meta.get("display_hint"), Some(&json!("keep")));
        assert_eq!(
            meta.get("reactions")
                .and_then(Value::as_array)
                .map(Vec::len),
            Some(1)
        );
    }

    #[test]
    fn a_taken_back_identitys_lineage_copies_never_announce_its_reaction() {
        let store = StateStore::open_in_memory().unwrap();
        let parent = SessionId("react-takeback-parent".to_owned());
        store
            .create_session(&session_meta(parent.as_str()))
            .unwrap();
        let parent_row = store
            .append_message(
                &parent,
                &message(Role::Assistant, "shared answer", Some("shared-1")),
            )
            .unwrap();
        store.stop_session(&parent, "compression").unwrap();
        let mut child_meta = session_meta("react-takeback-child");
        child_meta.parent_session_id = Some(parent.clone());
        child_meta.platform = "compression".to_owned();
        store.create_session(&child_meta).unwrap();
        store
            .set_session_lineage_kind(&child_meta.id, "compression")
            .unwrap();
        store
            .append_message(
                &child_meta.id,
                &message(Role::User, "how do i center a div", Some("u-1")),
            )
            .unwrap();
        store
            .append_message(
                &child_meta.id,
                &message(Role::Assistant, "shared answer", Some("shared-1")),
            )
            .unwrap();
        store
            .set_message_reaction(&child_meta.id, parent_row, Some("👍"), "user")
            .unwrap();
        let seen_before = store
            .take_unseen_reactions(&child_meta.id, "user", false, None)
            .unwrap();
        assert_eq!(seen_before.len(), 1);

        // Compaction archives the child's copy, then the retry takes the whole
        // exchange back: the identity is withdrawn even though the parent's
        // copy still carries the reaction metadata.
        let mut carried_user = message(Role::User, "how do i center a div", Some("u-1"));
        carried_user.display_metadata = Some(Map::new());
        let mut carried_assistant = message(Role::Assistant, "shared answer", Some("shared-1"));
        carried_assistant.display_metadata = Some(Map::new());
        store
            .replace_messages_compressed(
                &child_meta.id,
                &[carried_user, carried_assistant],
                "compacted",
            )
            .unwrap();
        let takeback = store.retry_last_user_turn(&child_meta.id).unwrap();
        assert!(takeback.is_some());

        let unseen = store
            .take_unseen_reactions(&child_meta.id, "user", false, None)
            .unwrap();
        assert!(unseen.is_empty(), "{unseen:?}");
        assert!(
            store
                .set_message_reaction(&child_meta.id, parent_row, Some("🔥"), "user")
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn a_model_only_row_never_announces_or_spreads_its_reaction() {
        let store = store_with_session("react-model-only");
        let session = SessionId("react-model-only".to_owned());
        let row = store
            .append_message(
                &session,
                &message(Role::Assistant, "machine note", Some("m-1")),
            )
            .unwrap();
        {
            let connection = store.lock().unwrap();
            connection
                .execute(
                    "UPDATE messages SET display_kind = 'hidden', \
                     display_metadata = ?2 WHERE id = ?1",
                    params![
                        row,
                        json!({"reactions": [{"emoji": "👍", "author": "user"}]}).to_string()
                    ],
                )
                .unwrap();
        }
        let unseen = store
            .take_unseen_reactions(&session, "user", false, None)
            .unwrap();
        assert!(unseen.is_empty(), "{unseen:?}");
        assert!(
            store
                .set_message_reaction(&session, row, Some("🔥"), "user")
                .unwrap()
                .is_none()
        );
        let guard = store.lock().unwrap();
        let index = stored_reaction_index(&guard, &session).unwrap();
        // The hidden identity stays in the index with an empty list, so a
        // compaction copy strips the stale reactions instead of keeping them.
        assert_eq!(
            index.get(&("m-1".to_owned(), "assistant".to_owned())),
            Some(&Vec::new()),
            "{index:?}"
        );
        drop(guard);

        // A compaction copy of the hidden row loses the stale reactions.
        let mut copy = message(Role::Assistant, "machine note", Some("m-1"));
        copy.display_metadata = Some(
            json!({"reactions": [{"emoji": "👍", "author": "user"}]})
                .as_object()
                .unwrap()
                .clone(),
        );
        let applied = apply_reaction_index(&copy, &index);
        assert!(reaction_list_from_meta(applied.display_metadata.as_ref()).is_empty());
    }

    #[test]
    fn compaction_of_a_tombstoned_row_strips_the_reactions_it_carried() {
        let store = StateStore::open_in_memory().unwrap();
        let parent = SessionId("react-tomb-parent".to_owned());
        store
            .create_session(&session_meta(parent.as_str()))
            .unwrap();
        store.stop_session(&parent, "compression").unwrap();
        let mut child_meta = session_meta("react-tomb-child");
        child_meta.parent_session_id = Some(parent.clone());
        child_meta.platform = "compression".to_owned();
        store.create_session(&child_meta).unwrap();
        store
            .set_session_lineage_kind(&child_meta.id, "compression")
            .unwrap();
        store
            .append_message(
                &child_meta.id,
                &message(Role::User, "how do i center a div", Some("u-9")),
            )
            .unwrap();
        let row = store
            .append_message(
                &child_meta.id,
                &message(Role::Assistant, "shared answer", Some("shared-9")),
            )
            .unwrap();
        store
            .set_message_reaction(&child_meta.id, row, Some("👍"), "user")
            .unwrap();

        // Compaction archives the child's copy, then the retry takes the
        // exchange back: the identity is withdrawn, but the archived copy
        // still carries the reaction metadata.
        let mut carried_user = message(Role::User, "how do i center a div", Some("u-9"));
        carried_user.display_metadata = Some(Map::new());
        let mut carried_assistant = message(Role::Assistant, "shared answer", Some("shared-9"));
        carried_assistant.display_metadata = Some(Map::new());
        store
            .replace_messages_compressed(
                &child_meta.id,
                &[carried_user, carried_assistant],
                "compacted",
            )
            .unwrap();
        assert!(
            store
                .retry_last_user_turn(&child_meta.id)
                .unwrap()
                .is_some()
        );

        let guard = store.lock().unwrap();
        let index = stored_reaction_index(&guard, &child_meta.id).unwrap();
        drop(guard);
        // The withdrawn identity is retained with no reactions, so a copy
        // that still carries them is stripped rather than resurrected.
        assert_eq!(
            index.get(&("shared-9".to_owned(), "assistant".to_owned())),
            Some(&Vec::new()),
            "{index:?}"
        );
        let mut stale_copy = message(Role::Assistant, "shared answer", Some("shared-9"));
        stale_copy.display_metadata = Some(
            json!({"reactions": [{"emoji": "👍", "author": "user"}]})
                .as_object()
                .unwrap()
                .clone(),
        );
        let applied = apply_reaction_index(&stale_copy, &index);
        assert!(reaction_list_from_meta(applied.display_metadata.as_ref()).is_empty());
        let unseen = store
            .take_unseen_reactions(&child_meta.id, "user", false, None)
            .unwrap();
        assert!(unseen.is_empty(), "{unseen:?}");
    }
}
