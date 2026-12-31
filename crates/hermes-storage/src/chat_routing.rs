//! Multi-id chat-origin session routing and the reference routing repository.
//!
//! A Telegram group that becomes a supergroup changes its chat id. Delivery
//! code therefore looks up a conversation under every id the chat is known
//! by, weighing all of those rows together instead of probing one id at a
//! time. This module ports the upstream routing repository contract for that
//! tuple lookup and exposes the same rules over the live [`StateStore`]
//! session origin columns.

#![forbid(unsafe_code)]

use hermes_core::{HermesError, HermesResult, SessionId};
use rusqlite::types::Value as SqlValue;
use rusqlite::{Connection, params, params_from_iter};

use crate::store::StateStore;

/// One session row in the reference routing schema.
#[derive(Debug, Clone, PartialEq)]
pub struct RoutingSessionRow {
    /// Session id.
    pub id: String,
    /// Originating platform/source label.
    pub source: String,
    /// Session key; `None` marks an unkeyed row no origin lookup may return.
    pub session_key: Option<String>,
    /// Chat id the row belongs to.
    pub chat_id: Option<String>,
    /// Thread/topic id when the chat is threaded.
    pub thread_id: Option<String>,
    /// Sender id when the session is sender-scoped.
    pub user_id: Option<String>,
    /// End timestamp; `None` marks an open session.
    pub ended_at: Option<f64>,
    /// Start timestamp used for newest-first ordering.
    pub started_at: f64,
}

/// In-memory routing repository mirroring the upstream contract reference.
#[derive(Debug, Clone, Default)]
pub struct InMemoryRoutingRepository {
    rows: Vec<RoutingSessionRow>,
}

impl InMemoryRoutingRepository {
    /// Create an empty repository.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert or replace one session row.
    pub fn insert(&mut self, row: RoutingSessionRow) {
        self.rows.retain(|existing| existing.id != row.id);
        self.rows.push(row);
    }

    /// Mark one session row ended at `ended_at`.
    pub fn end(&mut self, id: &str, ended_at: f64) -> bool {
        let Some(row) = self.rows.iter_mut().find(|row| row.id == id) else {
            return false;
        };
        row.ended_at = Some(ended_at);
        true
    }

    /// The newest open keyed session for one platform across every id in
    /// `chat_ids`.
    ///
    /// Empty `platform` or an empty chat-id list answers `None`. The source is
    /// ASCII case-folded, a `user_id` lookup prefers the newest exact sender
    /// match and falls back to a single senderless row, and without `user_id`
    /// rows carrying more than one distinct non-empty (stripped) user read
    /// `None`.
    #[must_use]
    pub fn session_for_origin(
        &self,
        platform: &str,
        chat_ids: &[String],
        thread_id: Option<&str>,
        user_id: Option<&str>,
    ) -> Option<String> {
        select_session_for_origin(&self.rows, platform, chat_ids, thread_id, user_id)
    }
}

/// Initialize the reference routing schema used by the SQLite parity tests.
///
/// # Errors
///
/// Returns a storage error when the schema cannot be created.
pub fn init_routing_schema(connection: &Connection) -> HermesResult<()> {
    connection
        .execute_batch(
            "CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                session_key TEXT NULL,
                chat_id TEXT NULL,
                thread_id TEXT NULL,
                user_id TEXT NULL,
                ended_at REAL NULL,
                started_at REAL NOT NULL
            );",
        )
        .map_err(sql_error)
}

/// Insert one reference routing session row.
///
/// # Errors
///
/// Returns a storage error when the insert fails.
pub fn insert_routing_session(
    connection: &Connection,
    row: &RoutingSessionRow,
) -> HermesResult<()> {
    connection
        .execute(
            "INSERT OR REPLACE INTO sessions (
                id, source, session_key, chat_id, thread_id, user_id, ended_at, started_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                row.id,
                row.source,
                row.session_key,
                row.chat_id,
                row.thread_id,
                row.user_id,
                row.ended_at,
                row.started_at,
            ],
        )
        .map_err(sql_error)?;
    Ok(())
}

/// Query the reference routing schema with the upstream tuple-chat rules.
///
/// # Errors
///
/// Returns a storage error when the query fails.
pub fn session_for_origin_on(
    connection: &Connection,
    platform: &str,
    chat_ids: &[String],
    thread_id: Option<&str>,
    user_id: Option<&str>,
) -> HermesResult<Option<String>> {
    let chat_ids = normalized_chat_ids(chat_ids);
    if platform.is_empty() || chat_ids.is_empty() {
        return Ok(None);
    }
    let placeholders = sql_placeholders(chat_ids.len());
    let mut query = format!(
        "SELECT id, source, session_key, chat_id, thread_id, user_id, ended_at, started_at \
         FROM sessions \
         WHERE LOWER(source) = LOWER(?1) \
           AND session_key IS NOT NULL \
           AND chat_id IN ({placeholders}) \
           AND ended_at IS NULL"
    );
    let mut query_params: Vec<SqlValue> = Vec::new();
    query_params.push(SqlValue::Text(platform.to_owned()));
    query_params.extend(chat_ids.iter().cloned().map(SqlValue::Text));
    if let Some(thread_id) = thread_id {
        query.push_str(" AND COALESCE(thread_id, '') = ?");
        query_params.push(SqlValue::Text(thread_id.to_owned()));
    }
    query.push_str(" ORDER BY started_at DESC, id DESC");
    let mut statement = connection.prepare(query.as_str()).map_err(sql_error)?;
    let rows = statement
        .query_map(params_from_iter(query_params.iter()), |row| {
            Ok(RoutingSessionRow {
                id: row.get(0)?,
                source: row.get(1)?,
                session_key: row.get(2)?,
                chat_id: row.get(3)?,
                thread_id: row.get(4)?,
                user_id: row.get(5)?,
                ended_at: row.get(6)?,
                started_at: row.get(7)?,
            })
        })
        .map_err(sql_error)?;
    let mut collected = Vec::new();
    for row in rows {
        collected.push(row.map_err(sql_error)?);
    }
    Ok(select_session_for_origin(
        &collected, platform, &chat_ids, thread_id, user_id,
    ))
}

/// Live-store multi-chat origin lookup called by `StateStore`.
///
/// The production sessions table attributes a row through `platform`,
/// `chat_id`, optional `thread_id`, and `user_id`; a durable `session_stops`
/// row marks a closed session. Newest `created_at` wins, matching the
/// reference resolver's start-time ordering.
pub(crate) fn session_for_origin_production(
    store: &StateStore,
    platform: &str,
    chat_ids: &[String],
    thread_id: Option<&str>,
    user_id: Option<&str>,
) -> HermesResult<Option<SessionId>> {
    let chat_ids = normalized_chat_ids(chat_ids);
    if platform.trim().is_empty() || chat_ids.is_empty() {
        return Ok(None);
    }
    let connection = store.lock()?;
    let placeholders = sql_placeholders(chat_ids.len());
    let mut query = format!(
        "SELECT s.id, s.user_id FROM sessions AS s \
         WHERE LOWER(s.platform) = LOWER(?1) \
           AND s.chat_id IN ({placeholders}) \
           AND NOT EXISTS ( \
               SELECT 1 FROM session_stops AS stop WHERE stop.session_id = s.id \
           )"
    );
    let mut query_params: Vec<SqlValue> = Vec::new();
    query_params.push(SqlValue::Text(platform.to_owned()));
    query_params.extend(chat_ids.into_iter().map(SqlValue::Text));
    if let Some(thread_id) = thread_id {
        query.push_str(" AND COALESCE(s.thread_id, '') = ?");
        query_params.push(SqlValue::Text(thread_id.to_owned()));
    }
    query.push_str(" ORDER BY s.created_at DESC, s.id DESC");
    let mut statement = connection.prepare(query.as_str()).map_err(sql_error)?;
    let rows = statement
        .query_map(params_from_iter(query_params.iter()), |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, Option<String>>(1)?))
        })
        .map_err(sql_error)?;
    let mut candidates = Vec::new();
    for row in rows {
        candidates.push(row.map_err(sql_error)?);
    }
    Ok(select_id_from_pairs(&candidates, user_id).map(SessionId))
}

fn select_session_for_origin(
    rows: &[RoutingSessionRow],
    platform: &str,
    chat_ids: &[String],
    thread_id: Option<&str>,
    user_id: Option<&str>,
) -> Option<String> {
    let chat_ids = normalized_chat_ids(chat_ids);
    if platform.is_empty() || chat_ids.is_empty() {
        return None;
    }
    let folded = ascii_lower(platform);
    let mut matching: Vec<&RoutingSessionRow> = rows
        .iter()
        .filter(|row| {
            row.session_key.is_some()
                && row.ended_at.is_none()
                && ascii_lower(blank(&row.source)) == folded
                && row
                    .chat_id
                    .as_deref()
                    .is_some_and(|chat_id| chat_ids.iter().any(|known| known == chat_id))
                && thread_id.is_none_or(|thread_id| {
                    blank(row.thread_id.as_deref().unwrap_or_default()) == thread_id
                })
        })
        .collect();
    matching.sort_by(|left, right| {
        right
            .started_at
            .partial_cmp(&left.started_at)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| right.id.cmp(&left.id))
    });
    let pairs: Vec<(String, Option<String>)> = matching
        .into_iter()
        .map(|row| (row.id.clone(), row.user_id.clone()))
        .collect();
    select_id_from_pairs(&pairs, user_id)
}

/// Apply the upstream sender-disambiguation rules to newest-first candidates.
fn select_id_from_pairs(
    rows: &[(String, Option<String>)],
    user_id: Option<&str>,
) -> Option<String> {
    if rows.is_empty() {
        return None;
    }
    let target = user_id.map(str::trim).filter(|target| !target.is_empty());
    if let Some(target) = target {
        if let Some((id, _)) = rows
            .iter()
            .find(|(_, stored)| stored.as_deref().map(str::trim) == Some(target))
        {
            return Some(id.clone());
        }
        let senderless: Vec<&(String, Option<String>)> = rows
            .iter()
            .filter(|(_, stored)| stored.as_deref().map_or_default(str::trim).is_empty())
            .collect();
        return if senderless.len() == 1 {
            Some(senderless[0].0.clone())
        } else {
            None
        };
    }
    let distinct: std::collections::BTreeSet<String> = rows
        .iter()
        .filter_map(|(_, stored)| {
            let trimmed = stored.as_deref().map_or_default(str::trim);
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        })
        .collect();
    if distinct.len() > 1 {
        return None;
    }
    Some(rows[0].0.clone())
}

fn normalized_chat_ids(chat_ids: &[String]) -> Vec<String> {
    chat_ids
        .iter()
        .filter(|chat_id| !chat_id.is_empty())
        .cloned()
        .collect()
}

fn blank(value: &str) -> &str {
    value.trim()
}

fn ascii_lower(value: &str) -> String {
    value
        .bytes()
        .map(|byte| {
            if byte.is_ascii_uppercase() {
                char::from(byte + 32)
            } else {
                char::from(byte)
            }
        })
        .collect()
}

fn sql_placeholders(count: usize) -> String {
    std::iter::repeat_n("?", count)
        .collect::<Vec<_>>()
        .join(", ")
}

#[allow(clippy::needless_pass_by_value)]
fn sql_error(error: rusqlite::Error) -> HermesError {
    HermesError::Storage(error.to_string())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use hermes_core::{SessionMetadata, TokenUsage};
    use time::OffsetDateTime;

    use super::*;
    use crate::models::SessionOrigin;

    const SOURCE: &str = "Telegram";

    fn row(
        id: &str,
        source: &str,
        chat_id: &str,
        user_id: Option<&str>,
        started_at: f64,
    ) -> RoutingSessionRow {
        RoutingSessionRow {
            id: id.to_owned(),
            source: source.to_owned(),
            session_key: Some(format!("key:{id}")),
            chat_id: Some(chat_id.to_owned()),
            thread_id: None,
            user_id: user_id.map(str::to_owned),
            ended_at: None,
            started_at,
        }
    }

    #[test]
    fn tuple_chat_lookup_weighs_all_ids_together() {
        let connection = Connection::open_in_memory().unwrap();
        init_routing_schema(&connection).unwrap();
        insert_routing_session(
            &connection,
            &row("gr-o-old", SOURCE, "310", Some("alice"), 10.0),
        )
        .unwrap();
        insert_routing_session(
            &connection,
            &row("gr-o-new", SOURCE, "311", Some("bob"), 20.0),
        )
        .unwrap();
        let ids = vec!["311".to_owned(), "310".to_owned()];
        assert_eq!(
            session_for_origin_on(&connection, SOURCE, &ids, None, Some("alice")).unwrap(),
            Some("gr-o-old".to_owned())
        );
        assert_eq!(
            session_for_origin_on(&connection, SOURCE, &ids, None, Some("bob")).unwrap(),
            Some("gr-o-new".to_owned())
        );
        assert_eq!(
            session_for_origin_on(&connection, SOURCE, &ids, None, Some("carol")).unwrap(),
            None
        );
        assert_eq!(
            session_for_origin_on(&connection, SOURCE, &ids, None, None).unwrap(),
            None
        );
        assert_eq!(
            session_for_origin_on(&connection, SOURCE, &[], None, None).unwrap(),
            None
        );
    }

    #[test]
    fn senderless_fallback_and_ascii_fold_rules_match_the_contract() {
        let mut repository = InMemoryRoutingRepository::new();
        // A single senderless shared row is the fallback for any unknown sender.
        repository.insert(row("shared", SOURCE, "300", None, 10.0));
        repository.insert(row("bob", SOURCE, "300", Some("bob"), 20.0));
        assert_eq!(
            repository.session_for_origin(SOURCE, &["300".to_owned()], None, Some("carol")),
            Some("shared".to_owned())
        );
        assert_eq!(
            repository.session_for_origin(SOURCE, &["300".to_owned()], None, Some("  bob ")),
            Some("bob".to_owned())
        );
        // One distinct sender plus a senderless row resolves to the newest row.
        assert_eq!(
            repository.session_for_origin(SOURCE, &["300".to_owned()], None, None),
            Some("bob".to_owned())
        );
        // Two distinct senders in one chat make an unfiltered lookup ambiguous.
        repository.insert(row("alice", SOURCE, "300", Some("alice"), 25.0));
        assert_eq!(
            repository.session_for_origin(SOURCE, &["300".to_owned()], None, None),
            None
        );
        // ASCII-only folding: a non-ASCII platform label keeps its distinctive case.
        repository.insert(row("umlaut", "Ärger", "500", None, 30.0));
        assert_eq!(
            repository.session_for_origin("ärger", &["500".to_owned()], None, None),
            None
        );
        assert_eq!(
            repository.session_for_origin("Ärger", &["500".to_owned()], None, None),
            Some("umlaut".to_owned())
        );
        // Thread and ended filters match exactly.
        let mut threaded = repository.clone();
        threaded.insert(RoutingSessionRow {
            thread_id: Some("7".to_owned()),
            ..row("thread", SOURCE, "700", Some("alice"), 40.0)
        });
        assert_eq!(
            threaded.session_for_origin(SOURCE, &["700".to_owned()], Some("7"), Some("alice")),
            Some("thread".to_owned())
        );
        assert!(threaded.end("thread", 50.0));
        assert_eq!(
            threaded.session_for_origin(SOURCE, &["700".to_owned()], Some("7"), Some("alice")),
            None
        );
    }

    #[test]
    fn inbox_reference_keeps_every_candidate_under_one_chat() {
        // The legacy in-memory repository also filters out unkeyed rows.
        let mut repository = InMemoryRoutingRepository::new();
        let mut unkeyed = row("unkeyed", SOURCE, "310", Some("alice"), 99.0);
        unkeyed.session_key = None;
        repository.insert(unkeyed);
        repository.insert(row("keyed", SOURCE, "310", Some("alice"), 10.0));
        assert_eq!(
            repository.session_for_origin(SOURCE, &["310".to_owned()], None, Some("alice")),
            Some("keyed".to_owned())
        );
    }

    fn session_meta(id: &str) -> SessionMetadata {
        let now = OffsetDateTime::now_utc();
        SessionMetadata {
            id: SessionId(id.to_owned()),
            title: format!("Session {id}"),
            platform: "telegram".to_owned(),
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

    #[test]
    fn production_store_looks_up_all_known_chat_ids_and_skips_stopped_rows() {
        let store = StateStore::open_in_memory().unwrap();
        let old = SessionId("telegram-old".to_owned());
        let new = SessionId("telegram-new".to_owned());
        let stopped = SessionId("telegram-stopped".to_owned());
        for id in [&old, &new, &stopped] {
            store.create_session(&session_meta(id.as_str())).unwrap();
        }
        store
            .set_session_origin(
                &old,
                &SessionOrigin {
                    user_id: Some("alice".to_owned()),
                    chat_id: Some("-310".to_owned()),
                    chat_type: Some("group".to_owned()),
                },
            )
            .unwrap();
        store
            .set_session_origin(
                &new,
                &SessionOrigin {
                    user_id: Some("bob".to_owned()),
                    chat_id: Some("-311".to_owned()),
                    chat_type: Some("group".to_owned()),
                },
            )
            .unwrap();
        store.stop_session(&old, "compression").unwrap();
        store
            .set_session_origin(
                &stopped,
                &SessionOrigin {
                    user_id: Some("bob".to_owned()),
                    chat_id: Some("-311".to_owned()),
                    chat_type: Some("group".to_owned()),
                },
            )
            .unwrap();
        store.stop_session(&stopped, "reset").unwrap();
        let ids = vec!["-311".to_owned(), "-310".to_owned()];
        assert_eq!(
            store
                .session_for_origin_chats("telegram", &ids, None, Some("bob"))
                .unwrap(),
            Some(new.clone())
        );
        assert_eq!(
            store
                .session_for_origin_chats("telegram", &ids, None, Some("carol"))
                .unwrap(),
            None
        );
        // A stopped row is closed and never answers its sender.
        assert_eq!(
            store
                .session_for_origin_chats("telegram", &ids, None, Some("alice"))
                .unwrap(),
            None
        );
        // One distinct open sender resolves even without a sender filter.
        assert_eq!(
            store
                .session_for_origin_chats("TELEGRAM", &ids, None, None)
                .unwrap(),
            Some(new)
        );
    }

    #[test]
    fn production_origin_lookup_never_crosses_forum_topics() {
        let store = StateStore::open_in_memory().unwrap();
        let first = SessionId("topic-one".to_owned());
        let second = SessionId("topic-two".to_owned());
        for id in [&first, &second] {
            store.create_session(&session_meta(id.as_str())).unwrap();
            store
                .set_session_origin(
                    id,
                    &SessionOrigin {
                        user_id: Some("alice".to_owned()),
                        chat_id: Some("-100700".to_owned()),
                        chat_type: Some("group".to_owned()),
                    },
                )
                .unwrap();
        }
        store.set_session_thread_id(&first, Some("11")).unwrap();
        store.set_session_thread_id(&second, Some("22")).unwrap();
        let ids = vec!["-100700".to_owned()];
        assert_eq!(
            store
                .session_for_origin_chats("telegram", &ids, Some("11"), Some("alice"))
                .unwrap(),
            Some(first)
        );
        assert_eq!(
            store
                .session_for_origin_chats("telegram", &ids, Some("22"), Some("alice"))
                .unwrap(),
            Some(second)
        );
        assert_eq!(
            store
                .session_for_origin_chats("telegram", &ids, Some("33"), Some("alice"))
                .unwrap(),
            None
        );
    }

    #[test]
    fn metadata_writes_merge_siblings_and_require_a_session() {
        let store = StateStore::open_in_memory().unwrap();
        let id = SessionId("metadata-merge".to_owned());
        store.create_session(&session_meta(id.as_str())).unwrap();
        store
            .set_session_metadata_value(&id, &serde_json::json!({"first": 1}))
            .unwrap();
        store
            .set_session_metadata_value(&id, &serde_json::json!({"second": 2}))
            .unwrap();
        assert_eq!(
            store.session_metadata_value(&id).unwrap(),
            Some(serde_json::json!({"first": 1, "second": 2}))
        );
        assert!(matches!(
            store.set_session_metadata_value(
                &SessionId("missing".to_owned()),
                &serde_json::json!({"second": 2})
            ),
            Err(HermesError::NotFound(_))
        ));
    }
}
