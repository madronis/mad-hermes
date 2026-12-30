//! Display identity resolution for a history query.
//!
//! A transcript may hold several copies of one logical message: the live row,
//! an archived copy left by an in-place compaction, and a copy carried into a
//! compression child. Copies normally share `message_uid`. A rotation written
//! before the uid was carried stored the parent's tail in the child under new
//! uids, so only the display digest (role, content, timestamp, tool columns)
//! links them. This module resolves those identities once per query and reports
//! the row ids a display read may show.
//!
//! Two rules keep distinct messages distinct:
//!
//! * Equal messages with different uids inside one segment are different
//!   messages. A legacy copy pairs the nth equal message of one segment with
//!   the nth of another segment, never with another copy in its own segment.
//! * A carried uid is reserved across every segment before a same-second
//!   lookalike that appears earlier in the child can claim its number.

use std::collections::{BTreeMap, BTreeSet, HashMap, btree_map::Entry};
use std::time::{Duration, Instant};

use hermes_core::{HermesError, HermesResult};
use rusqlite::{Connection, OptionalExtension, params};

/// Durable disposition of one history row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistoryCopyState {
    /// Active live row.
    Live,
    /// Archived (compacted) generation that is still durable.
    Archived,
    /// Taken back by a rewind or `/retry`; it is not a display occurrence.
    Removed,
}

/// One row a display query reads, ordered by `id` before resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct HistoryCopy {
    /// SQLite row id; ordering and tie-breaking use it.
    pub id: i64,
    /// Transcript segment the row belongs to (a session or a compression child).
    pub segment: String,
    /// Durable per-occurrence identity, when the row carries one.
    pub uid: Option<String>,
    /// Durable identities of rows a compaction merged into this one.
    pub absorbed_uids: Vec<String>,
    /// Display digest shared by legacy copies of one logical message.
    pub digest: DisplayDigest,
    /// Whether this row is live, archived, or taken back.
    pub state: HistoryCopyState,
    /// Whether this row is a compaction summary carrier.
    pub summary: bool,
    /// Whether this row is model-only and never takes a display slot.
    pub model_only: bool,
    /// Whether a later copy of the same identity already supersedes this row.
    pub later_copy: bool,
}

impl HistoryCopy {
    /// Construct a live row with no durable identity.
    #[must_use]
    pub fn display(id: i64, segment: impl Into<String>, digest: DisplayDigest) -> Self {
        Self {
            id,
            segment: segment.into(),
            uid: None,
            absorbed_uids: Vec::new(),
            digest,
            state: HistoryCopyState::Live,
            summary: false,
            model_only: false,
            later_copy: false,
        }
    }

    /// Attach a durable per-occurrence identity.
    #[must_use]
    pub fn with_uid(mut self, uid: impl Into<String>) -> Self {
        self.uid = Some(uid.into());
        self
    }

    /// Mark this row as the merged carrier of the listed identities.
    #[must_use]
    pub fn with_absorbed_uids(mut self, absorbed_uids: Vec<String>) -> Self {
        self.absorbed_uids = absorbed_uids;
        self
    }

    /// Mark this row as taken back.
    #[must_use]
    pub fn taken_back(mut self) -> Self {
        self.state = HistoryCopyState::Removed;
        self
    }

    /// Mark this row as an archived generation.
    #[must_use]
    pub fn archived(mut self) -> Self {
        self.state = HistoryCopyState::Archived;
        self
    }

    /// Mark this row as a compaction summary carrier.
    #[must_use]
    pub fn summary(mut self) -> Self {
        self.summary = true;
        self
    }

    /// Mark this row as model-only.
    #[must_use]
    pub fn model_only(mut self) -> Self {
        self.model_only = true;
        self
    }

    /// Mark this row as superseded by a later copy.
    #[must_use]
    pub fn later_copy(mut self) -> Self {
        self.later_copy = true;
        self
    }
}

/// Provider-facing comparison key of a legacy display copy.
///
/// Text is never compared directly across logical messages: two equal prompts
/// on the same clock tick are still two messages. This digest only pairs copies
/// that a rotation stored under new identities. The payload columns are
/// compared through their SHA-256 digests, never their plaintext, so a
/// tombstone can pair with a live lookalike without retaining the removed
/// payload.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DisplayDigest {
    /// Stored role discriminator.
    pub role: String,
    /// SHA-256 hex digest of the stored text payload.
    pub content_digest: String,
    /// Stored second-resolution timestamp.
    pub timestamp: i64,
    /// Matching tool-call id, when the row is a tool result.
    pub tool_call_id: Option<String>,
    /// Tool name, when the row is a tool result.
    pub tool_name: Option<String>,
    /// SHA-256 hex digest of the serialized tool calls.
    pub tool_calls_digest: String,
}

impl DisplayDigest {
    /// Construct the digest of a row with no tool columns.
    #[must_use]
    pub fn text(role: impl Into<String>, content: impl Into<String>, timestamp: i64) -> Self {
        Self {
            role: role.into(),
            content_digest: crate::store::sha256_hex_of(&content.into()),
            timestamp,
            tool_call_id: None,
            tool_name: None,
            tool_calls_digest: crate::store::sha256_hex_of(""),
        }
    }

    /// Add the tool columns that make two same-text rows different messages.
    #[must_use]
    pub fn with_tools(
        mut self,
        tool_call_id: Option<String>,
        tool_name: Option<String>,
        tool_calls: impl Into<String>,
    ) -> Self {
        self.tool_calls_digest = crate::store::sha256_hex_of(&tool_calls.into());
        self.tool_call_id = tool_call_id;
        self.tool_name = tool_name;
        self
    }

    /// Construct a tombstone digest directly from persisted hash columns.
    ///
    /// The plaintext is unavailable by design: a removed row's payload is
    /// never retained, so the pairing key is the stored SHA-256 digest.
    #[must_use]
    pub fn hashed(
        role: impl Into<String>,
        content_digest: impl Into<String>,
        timestamp: i64,
        tool_call_id: Option<String>,
        tool_name: Option<String>,
        tool_calls_digest: impl Into<String>,
    ) -> Self {
        Self {
            role: role.into(),
            content_digest: content_digest.into(),
            timestamp,
            tool_call_id,
            tool_name,
            tool_calls_digest: tool_calls_digest.into(),
        }
    }
}

/// One identity a copy stands for.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CopyIdentity {
    /// Content identity shared by legacy copies across segments.
    Digest(DisplayDigest),
    /// A durable per-occurrence identity, including an absorbed one.
    Uid(String),
    /// Which equal message of a segment a legacy copy stands for.
    Nth(usize, DisplayDigest),
}

/// The rows a display query may show, plus how much identity work it did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryResolution {
    /// Display row ids in transcript order.
    pub visible_ids: Vec<i64>,
    /// Distinct identities whose newest copy was taken back.
    pub removed_identities: usize,
    /// Identity entries resolved while scanning the query's rows.
    pub resolved_identities: usize,
}

/// Resolve the display rows of one history query.
///
/// The scanner runs in row-id order, resolves each copy's identities once, and
/// chooses the newest live row per display slot. A slot whose selected copy
/// names an identity whose newest copy was taken back stays hidden.
#[must_use]
pub fn resolve_history(copies: &[HistoryCopy]) -> HistoryResolution {
    let lineage = has_uid_lineage(copies);
    resolve_history_with_lineage(copies, lineage)
}

/// Resolve display rows while the caller states whether uids span segments.
///
/// `lineage` is true when a rotation carried uids between segments, so a legacy
/// digest may pair copies that do not share a uid. A row set with no lineage
/// compares durable uids only.
#[must_use]
pub fn resolve_history_with_lineage(copies: &[HistoryCopy], lineage: bool) -> HistoryResolution {
    let mut ordered = copies.to_vec();
    ordered.sort_by_key(|copy| copy.id);
    let removed_timestamps: BTreeSet<i64> = ordered
        .iter()
        .filter(|copy| copy.state == HistoryCopyState::Removed)
        .map(|copy| copy.digest.timestamp)
        .collect();
    let mut digest_copies = DigestCopies::default();
    if lineage {
        digest_copies.reserve_carried(&ordered, &removed_timestamps);
    }
    let mut removed_state: BTreeMap<CopyIdentity, bool> = BTreeMap::new();
    let mut first_slots: BTreeMap<String, DisplayKey> = BTreeMap::new();
    let mut groups: BTreeMap<DisplayKey, GroupState> = BTreeMap::new();
    let mut resolved_identities = 0_usize;
    for copy in &ordered {
        // A model-only row never takes a display slot, so it must not touch
        // the removal state either: the skip runs before the state update,
        // keeping a model-only lookalike from clearing a removal tombstone
        // that shares its identity.
        if copy.model_only {
            continue;
        }
        let identities = build_identities(
            copy,
            lineage,
            &removed_timestamps,
            &mut digest_copies,
            &mut resolved_identities,
        );
        let removed_now = copy.state == HistoryCopyState::Removed;
        for identity in &identities {
            // A digest identity is what an anonymous row stands for, and equal
            // anonymous rows in one second are indistinguishable, so a removed
            // digest never comes back: a live lookalike with a higher row id
            // cannot un-hide it by overwriting the entry. Uid-bearing
            // identities keep the newest copy's state, because a later row
            // (a re-sent prompt, a merged carrier) legitimately revives them.
            let digest_lookalike = matches!(identity, CopyIdentity::Digest(_));
            match removed_state.entry(identity.clone()) {
                Entry::Vacant(vacant) => {
                    vacant.insert(removed_now);
                }
                Entry::Occupied(mut occupied) => {
                    if removed_now || !digest_lookalike {
                        occupied.insert(removed_now);
                    }
                }
            }
        }
        if copy.state == HistoryCopyState::Removed || copy.later_copy {
            continue;
        }
        let key = display_key(copy, &first_slots);
        if let Some(uid) = copy.uid.as_deref().filter(|uid| !uid.is_empty()) {
            first_slots
                .entry(uid.to_owned())
                .or_insert_with(|| key.clone());
            for absorbed in &copy.absorbed_uids {
                if !absorbed.is_empty() {
                    first_slots
                        .entry(absorbed.clone())
                        .or_insert_with(|| key.clone());
                }
            }
        }
        let group = groups
            .entry(key)
            .or_insert_with(|| GroupState::new(copy.id));
        group.first_id = group.first_id.min(copy.id);
        if copy.state == HistoryCopyState::Archived {
            group.archived.push((copy.id, identities));
        } else {
            group.live.push((copy.id, identities));
        }
    }
    let mut shown: Vec<(i64, i64)> = Vec::new();
    for group in groups.values() {
        if group.live.len() > 1 {
            for (id, identities) in &group.live {
                if !taken_back(identities, &removed_state) {
                    shown.push((group.first_id, *id));
                }
            }
        } else if let Some((id, identities)) = group.live.first() {
            if !taken_back(identities, &removed_state) {
                shown.push((group.first_id, *id));
            }
        } else if let Some((id, identities)) = group.archived.first()
            && !taken_back(identities, &removed_state)
        {
            shown.push((group.first_id, *id));
        }
    }
    shown.sort_unstable();
    let visible_ids = shown.into_iter().map(|(_, id)| id).collect();
    let removed_identities = removed_state.values().filter(|removed| **removed).count();
    HistoryResolution {
        visible_ids,
        removed_identities,
        resolved_identities,
    }
}

/// The visible row ids of one history query.
#[must_use]
pub fn visible_history_ids(copies: &[HistoryCopy]) -> Vec<i64> {
    resolve_history(copies).visible_ids
}

/// One display slot's live and archived occurrences.
#[derive(Debug)]
struct GroupState {
    first_id: i64,
    live: Vec<(i64, Vec<CopyIdentity>)>,
    archived: Vec<(i64, Vec<CopyIdentity>)>,
}

impl GroupState {
    fn new(first_id: i64) -> Self {
        Self {
            first_id,
            live: Vec::new(),
            archived: Vec::new(),
        }
    }
}

/// A display slot: one row's own slot, or one uid inside one segment.
///
/// Rows without a uid are never folded, so equal anonymous rows stay distinct.
/// A uid is a slot per segment; a carried uid across a rotation is the same
/// logical message but a separate group, linked by its digest identities.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum DisplayKey {
    Uid { segment: String, uid: String },
    Row(i64),
}

fn taken_back(identities: &[CopyIdentity], removed: &BTreeMap<CopyIdentity, bool>) -> bool {
    identities
        .iter()
        .any(|identity| removed.get(identity).copied().unwrap_or(false))
}

fn has_uid_lineage(copies: &[HistoryCopy]) -> bool {
    let mut segments: HashMap<String, String> = HashMap::new();
    for copy in copies {
        let Some(uid) = copy.uid.as_deref().filter(|uid| !uid.is_empty()) else {
            continue;
        };
        if let Some(segment) = segments.get(uid) {
            if segment != &copy.segment {
                return true;
            }
        } else {
            segments.insert(uid.to_owned(), copy.segment.clone());
        }
    }
    false
}

fn display_key(copy: &HistoryCopy, first_slots: &BTreeMap<String, DisplayKey>) -> DisplayKey {
    let Some(uid) = copy.uid.as_deref().filter(|uid| !uid.is_empty()) else {
        return DisplayKey::Row(copy.id);
    };
    if copy.summary {
        let folded = std::iter::once(uid)
            .chain(copy.absorbed_uids.iter().map(String::as_str))
            .filter(|candidate| !candidate.is_empty())
            .find_map(|candidate| first_slots.get(candidate).cloned());
        if let Some(key) = folded {
            return key;
        }
    }
    DisplayKey::Uid {
        segment: copy.segment.clone(),
        uid: uid.to_owned(),
    }
}

fn build_identities(
    copy: &HistoryCopy,
    lineage: bool,
    removed_timestamps: &BTreeSet<i64>,
    digest_copies: &mut DigestCopies,
    resolved_identities: &mut usize,
) -> Vec<CopyIdentity> {
    let uid = copy.uid.as_deref().filter(|uid| !uid.is_empty());
    let legacy = lineage || uid.is_none();
    let removed = copy.state == HistoryCopyState::Removed;
    let mut identities = Vec::new();
    if legacy && (removed || removed_timestamps.contains(&copy.digest.timestamp)) {
        identities.extend(digest_copies.identities(&copy.digest, &copy.segment, uid, removed));
    }
    if let Some(uid) = uid {
        identities.push(CopyIdentity::Uid(uid.to_owned()));
    }
    for absorbed in &copy.absorbed_uids {
        if !absorbed.is_empty() {
            identities.push(CopyIdentity::Uid(absorbed.clone()));
        }
    }
    *resolved_identities = resolved_identities.saturating_add(identities.len());
    identities
}

/// The legacy digest identities of a display read's rows.
///
/// Equal rows with different uids inside one segment are different messages,
/// so the link pairs the nth equal message of one segment with the nth of
/// another, never two of the same segment. A carried uid is reserved across
/// every segment it appears in before any same-second lookalike is numbered.
#[derive(Debug, Default)]
struct DigestCopies {
    segments: HashMap<String, BTreeSet<String>>,
    numbers: HashMap<DisplayDigest, HashMap<String, usize>>,
    taken: HashMap<(String, DisplayDigest), BTreeSet<usize>>,
    next_free: HashMap<(DisplayDigest, Vec<String>), usize>,
}

impl DigestCopies {
    /// Reserve each carried uid in every segment that holds a removed copy of
    /// its timestamp, so an earlier child lookalike cannot claim its number.
    fn reserve_carried(&mut self, copies: &[HistoryCopy], removed_timestamps: &BTreeSet<i64>) {
        self.segments.clear();
        for copy in copies {
            let Some(uid) = copy.uid.as_deref().filter(|uid| !uid.is_empty()) else {
                continue;
            };
            if removed_timestamps.contains(&copy.digest.timestamp) {
                self.segments
                    .entry(uid.to_owned())
                    .or_default()
                    .insert(copy.segment.clone());
            }
        }
    }

    /// The identities `uid` stands for inside `segment`.
    ///
    /// A removed row carries its numbered identity only, so its removal hides
    /// that occurrence rather than every equal row. A visible row also carries
    /// the bare digest so a legacy copy in another segment folds onto it.
    fn identities(
        &mut self,
        digest: &DisplayDigest,
        segment: &str,
        uid: Option<&str>,
        gone: bool,
    ) -> Vec<CopyIdentity> {
        let Some(uid) = uid.filter(|uid| !uid.is_empty()) else {
            return vec![CopyIdentity::Digest(digest.clone())];
        };
        let number = self.number_for(digest, segment, uid);
        self.taken
            .entry((segment.to_owned(), digest.clone()))
            .or_default()
            .insert(number);
        let nth = CopyIdentity::Nth(number, digest.clone());
        if gone {
            vec![nth]
        } else {
            vec![nth, CopyIdentity::Digest(digest.clone())]
        }
    }

    fn number_for(&mut self, digest: &DisplayDigest, segment: &str, uid: &str) -> usize {
        if let Some(number) = self
            .numbers
            .get(digest)
            .and_then(|numbers| numbers.get(uid))
            .copied()
        {
            return number;
        }
        let mut destinations: Vec<String> = self.segments.get(uid).map_or_else(
            || vec![segment.to_owned()],
            |segments| segments.iter().cloned().collect(),
        );
        destinations.sort();
        destinations.dedup();
        let key = (digest.clone(), destinations.clone());
        let mut number = self.next_free.get(&key).copied().unwrap_or(0);
        loop {
            let blocked = destinations.iter().any(|destination| {
                self.taken
                    .get(&(destination.clone(), digest.clone()))
                    .is_some_and(|numbers| numbers.contains(&number))
            });
            if !blocked {
                break;
            }
            number = number.saturating_add(1);
        }
        for destination in &destinations {
            self.taken
                .entry((destination.clone(), digest.clone()))
                .or_default()
                .insert(number);
        }
        self.next_free.insert(key, number.saturating_add(1));
        self.numbers
            .entry(digest.clone())
            .or_default()
            .insert(uid.to_owned(), number);
        number
    }
}

/// The index a fresh store builds over `(session_id, message_uid)`.
pub const UID_INDEX: &str = "idx_messages_session_uid";

/// The side table listing a message's copies by uid, filled incrementally.
///
/// A store that already had history cannot build the index in one
/// `CREATE INDEX`: SQLite holds the write lock while the build reads every
/// message body, so no process could start a session or save a message for the
/// length of that history. Such a store gets this side table with the index's
/// columns instead, filled like the upstream `message_rare_rows`: triggers keep
/// it current for every writer and [`backfill_uid_rows`] walks the history in
/// short steps. Until the walk is done [`uid_lookup_available`] offers nothing
/// and reads take their grouped pass, as they do without the index.
pub const UID_ROWS_TABLE: &str = "message_uid_rows";

/// The `state_meta` key recording that a walk went by rowid.
const UID_ROWS_BY_ROWID_KEY: &str = "message_uid_rows_by_rowid";

/// The marker value before a walk starts: past every rowid.
const UID_ROWS_MAX_ID: i64 = i64::MAX;

/// Rows scanned per walk chunk, newest rowids first.
const UID_ROWS_CHUNK: i64 = 512;

/// The table, its triggers, and the walk's starting point.
///
/// The marker row with the empty session id holds the first rowid the walk has
/// covered: `COALESCE(MAX(rowid) + 1, 0)` is 0 on an empty store, so a fresh
/// walk has nothing to do. Every statement is idempotent, so an open that
/// repeats it changes nothing.
const UID_ROWS_CREATE_SQL: &str = "
CREATE TABLE IF NOT EXISTS message_uid_rows (
    session_id TEXT NOT NULL,
    message_uid TEXT NOT NULL,
    id INTEGER NOT NULL,
    PRIMARY KEY (session_id, message_uid, id)
) WITHOUT ROWID;
CREATE TRIGGER IF NOT EXISTS messages_uid_rows_insert
AFTER INSERT ON messages WHEN new.message_uid IS NOT NULL BEGIN
    INSERT OR IGNORE INTO message_uid_rows VALUES (new.session_id, new.message_uid, new.rowid);
END;
CREATE TRIGGER IF NOT EXISTS messages_uid_rows_update
AFTER UPDATE OF session_id, message_uid ON messages WHEN new.message_uid IS NOT NULL BEGIN
    INSERT OR IGNORE INTO message_uid_rows VALUES (new.session_id, new.message_uid, new.rowid);
END;
CREATE TRIGGER IF NOT EXISTS messages_uid_rows_delete
AFTER DELETE ON messages WHEN old.message_uid IS NOT NULL BEGIN
    DELETE FROM message_uid_rows
    WHERE session_id = old.session_id AND message_uid = old.message_uid AND id = old.rowid;
END;
CREATE TABLE IF NOT EXISTS state_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
INSERT INTO message_uid_rows SELECT '', '', (SELECT COALESCE(MAX(rowid) + 1, 0) FROM messages)
WHERE NOT EXISTS (SELECT 1 FROM message_uid_rows WHERE session_id = '');
";

/// Whether the store carries the uid index.
pub fn uid_index_exists(connection: &Connection) -> HermesResult<bool> {
    connection
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = ?1",
            params![UID_INDEX],
            |_| Ok(()),
        )
        .optional()
        .map_err(|error| HermesError::Storage(error.to_string()))
        .map(|found| found.is_some())
}

/// Whether a table exists in the store.
fn uid_rows_table_exists(connection: &Connection, table: &str) -> HermesResult<bool> {
    connection
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1",
            params![table],
            |_| Ok(()),
        )
        .optional()
        .map_err(|error| HermesError::Storage(error.to_string()))
        .map(|found| found.is_some())
}

/// The first rowid the uid-rows walk has covered: 0 once the walk is done,
/// past every rowid before it starts.
pub fn uid_rows_covered_from(connection: &Connection) -> HermesResult<i64> {
    uid_rows_marker(connection)?.unwrap_or(UID_ROWS_MAX_ID)
}

/// The `('','')` marker row's value: `None` when the table or the marker row
/// is absent.
fn uid_rows_marker(connection: &Connection) -> HermesResult<Option<i64>> {
    if !uid_rows_table_exists(connection, UID_ROWS_TABLE)? {
        return Ok(None);
    }
    uid_rows_marker_value(connection)
}

/// The `('','')` marker row's value, without checking that the table exists.
fn uid_rows_marker_value(connection: &Connection) -> HermesResult<Option<i64>> {
    connection
        .query_row(
            "SELECT id FROM message_uid_rows WHERE session_id = '' AND message_uid = ''",
            [],
            |row| row.get::<_, i64>(0),
        )
        .optional()
        .map_err(|error| HermesError::Storage(error.to_string()))
}

/// Whether a message's copies can be sought by `(session_id, message_uid)`.
///
/// True when the store has the index or a complete side table. A store with
/// neither keeps the grouped pass, as it does without the index.
#[must_use]
pub fn uid_lookup_available(connection: &Connection) -> HermesResult<bool> {
    if uid_index_exists(connection)? {
        return Ok(true);
    }
    Ok(uid_rows_covered_from(connection)? == 0)
}

/// The rowids of one message's copies, sought by uid.
///
/// The side table only says where to look: the join checks the row still
/// carries that uid, so an entry whose row changed or went away is harmless.
/// The seek reads `messages.rowid`, so a store converted from JSONL whose
/// `messages.id` is TEXT still returns integer rowids.
#[must_use]
pub fn uid_row_ids(
    connection: &Connection,
    session_id: &str,
    message_uid: &str,
) -> HermesResult<Vec<i64>> {
    let mut rows = Vec::new();
    if uid_index_exists(connection)? {
        let mut statement = connection
            .prepare(
                "SELECT id FROM messages WHERE session_id = ?1 AND message_uid = ?2 \
                 AND message_uid IS NOT NULL ORDER BY id",
            )
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        let mapped = statement
            .query_map(params![session_id, message_uid], |row| row.get::<_, i64>(0))
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        for row in mapped {
            rows.push(row.map_err(|error| HermesError::Storage(error.to_string()))?);
        }
        return Ok(rows);
    }
    let mut statement = connection
        .prepare(
            "SELECT m.rowid FROM message_uid_rows AS listed \
             JOIN messages AS m ON m.rowid = listed.id \
             WHERE listed.session_id = ?1 AND listed.message_uid = ?2 \
             AND m.session_id = ?1 AND m.message_uid = ?2 \
             ORDER BY m.rowid",
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    let mapped = statement
        .query_map(params![session_id, message_uid], |row| row.get::<_, i64>(0))
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    for row in mapped {
        rows.push(row.map_err(|error| HermesError::Storage(error.to_string()))?);
    }
    Ok(rows)
}

/// One budgeted step of the uid-rows walk over existing history, newest
/// rowids first.
///
/// The scan reads message bodies and holds no lock; each chunk's entries are a
/// short write of their own. A busy store is retried on the next step. A store
/// that has the index or a complete table is a no-op.
pub fn backfill_uid_rows(connection: &Connection, budget: Duration) -> HermesResult<()> {
    if uid_index_exists(connection)? {
        return Ok(());
    }
    ensure_uid_rows_schema(connection)?;
    // A walk an older release finished by `id` skipped the rows of a store
    // converted from JSONL, whose `id TEXT` compares as text. Walk it again,
    // finished or not, now that the walk is keyed on rowid.
    if uid_rows_covered_from(connection)? != UID_ROWS_MAX_ID && skipped_text_ids(connection)? {
        restart_uid_rows_walk(connection)?;
    }
    let mut covered = uid_rows_covered_from(connection)?;
    let started = Instant::now();
    while covered > 0 {
        if started.elapsed() >= budget {
            break;
        }
        let low = covered.saturating_sub(UID_ROWS_CHUNK).max(0);
        let rows = scan_uid_rows(connection, low, covered)?;
        record_uid_rows(connection, &rows, low)?;
        covered = low;
    }
    Ok(())
}

/// Create the side table, its triggers, and the walk's starting point.
///
/// The check, the creates, and the marker repair run in one savepoint, so a
/// crash can never leave a table without its walk marker (which would look
/// like a walk that never started and restart on every step). A store that
/// already carries the table and its marker keeps both: an open must not wait
/// on another process's write lock.
fn ensure_uid_rows_schema(connection: &Connection) -> HermesResult<()> {
    connection
        .execute_batch("SAVEPOINT uid_rows_schema")
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    match ensure_uid_rows_schema_body(connection) {
        Ok(()) => connection
            .execute_batch("RELEASE uid_rows_schema")
            .map_err(|error| HermesError::Storage(error.to_string())),
        Err(error) => {
            let _ = connection.execute_batch("ROLLBACK TO uid_rows_schema");
            let _ = connection.execute_batch("RELEASE uid_rows_schema");
            Err(error)
        }
    }
}

/// The check-and-create body of [`ensure_uid_rows_schema`], inside its savepoint.
fn ensure_uid_rows_schema_body(connection: &Connection) -> HermesResult<()> {
    if !uid_rows_table_exists(connection, UID_ROWS_TABLE)? {
        return connection
            .execute_batch(UID_ROWS_CREATE_SQL)
            .map_err(|error| HermesError::Storage(error.to_string()));
    }
    // The table exists: repair a missing marker row so the walk has a starting
    // point again. A table without its marker would otherwise look like a walk
    // that never started and restart on every step.
    if uid_rows_marker_value(connection)?.is_none() {
        connection
            .execute(
                "INSERT OR IGNORE INTO message_uid_rows SELECT '', '', (SELECT COALESCE(MAX(rowid) + 1, 0) FROM messages)",
                [],
            )
            .map_err(|error| HermesError::Storage(error.to_string()))?;
    }
    Ok(())
}

/// Whether the messages table declares a TEXT `id` and the walk has not yet
/// recorded that it went by rowid.
fn skipped_text_ids(connection: &Connection) -> HermesResult<bool> {
    let text_id = connection
        .query_row(
            "SELECT 1 FROM pragma_table_info('messages') WHERE name = 'id' AND type = 'TEXT'",
            [],
            |_| Ok(()),
        )
        .optional()
        .map_err(|error| HermesError::Storage(error.to_string()))?
        .is_some();
    if !text_id {
        return Ok(false);
    }
    connection
        .query_row(
            "SELECT 1 FROM state_meta WHERE key = ?1",
            params![UID_ROWS_BY_ROWID_KEY],
            |_| Ok(()),
        )
        .optional()
        .map_err(|error| HermesError::Storage(error.to_string()))
        .map(|found| found.is_none())
}

/// Reset the walk's starting point to the newest rowid and record that the
/// walk went by rowid, so a later step does not restart again.
///
/// The marker repair, the reset, and the `state_meta` write run in one
/// savepoint: the marker row must exist before the reset moves it, and the
/// record must not claim a restart that never happened.
fn restart_uid_rows_walk(connection: &Connection) -> HermesResult<()> {
    connection
        .execute_batch("SAVEPOINT uid_rows_restart")
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    match restart_uid_rows_walk_body(connection) {
        Ok(()) => connection
            .execute_batch("RELEASE uid_rows_restart")
            .map_err(|error| HermesError::Storage(error.to_string())),
        Err(error) => {
            let _ = connection.execute_batch("ROLLBACK TO uid_rows_restart");
            let _ = connection.execute_batch("RELEASE uid_rows_restart");
            Err(error)
        }
    }
}

/// The body of [`restart_uid_rows_walk`], inside its savepoint.
fn restart_uid_rows_walk_body(connection: &Connection) -> HermesResult<()> {
    // Ensure the marker row exists before recording the restart: a missing
    // marker would make the reset a no-op and the walk restart forever.
    if uid_rows_marker_value(connection)?.is_none() {
        connection
            .execute(
                "INSERT OR IGNORE INTO message_uid_rows SELECT '', '', (SELECT COALESCE(MAX(rowid) + 1, 0) FROM messages)",
                [],
            )
            .map_err(|error| HermesError::Storage(error.to_string()))?;
    }
    connection
        .execute(
            "UPDATE message_uid_rows SET id = (SELECT COALESCE(MAX(rowid) + 1, 0) FROM messages) \
             WHERE session_id = '' AND message_uid = ''",
            [],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    connection
        .execute(
            "INSERT OR REPLACE INTO state_meta(key, value) VALUES (?1, '1')",
            params![UID_ROWS_BY_ROWID_KEY],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    Ok(())
}

/// Read one chunk of the walk: the rows whose rowid lies in `[low, high)` and
/// that carry a uid.
fn scan_uid_rows(
    connection: &Connection,
    low: i64,
    high: i64,
) -> HermesResult<Vec<(String, String, i64)>> {
    let mut statement = connection
        .prepare(
            "SELECT session_id, message_uid, rowid FROM messages \
             WHERE rowid >= ?1 AND rowid < ?2 AND message_uid IS NOT NULL",
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    let mapped = statement
        .query_map(params![low, high], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, i64>(2)?,
            ))
        })
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    let mut rows = Vec::new();
    for row in mapped {
        rows.push(row.map_err(|error| HermesError::Storage(error.to_string()))?);
    }
    Ok(rows)
}

/// Record one chunk's entries and move the marker down to `covered`.
///
/// The marker only moves down: another gateway on this store may have walked
/// further, and its progress is never given back. The entries and the marker
/// move commit in one savepoint, so a chunk is one atomic write instead of
/// one autocommit per entry.
fn record_uid_rows(
    connection: &Connection,
    rows: &[(String, String, i64)],
    covered: i64,
) -> HermesResult<()> {
    connection
        .execute_batch("SAVEPOINT uid_rows_chunk")
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    match record_uid_rows_chunk(connection, rows, covered) {
        Ok(()) => connection
            .execute_batch("RELEASE uid_rows_chunk")
            .map_err(|error| HermesError::Storage(error.to_string())),
        Err(error) => {
            let _ = connection.execute_batch("ROLLBACK TO uid_rows_chunk");
            let _ = connection.execute_batch("RELEASE uid_rows_chunk");
            Err(error)
        }
    }
}

/// The body of [`record_uid_rows`], inside its savepoint.
fn record_uid_rows_chunk(
    connection: &Connection,
    rows: &[(String, String, i64)],
    covered: i64,
) -> HermesResult<()> {
    if !rows.is_empty() {
        let mut statement = connection
            .prepare("INSERT OR IGNORE INTO message_uid_rows VALUES (?1, ?2, ?3)")
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        for (session_id, message_uid, id) in rows {
            statement
                .execute(params![session_id, message_uid, id])
                .map_err(|error| HermesError::Storage(error.to_string()))?;
        }
    }
    connection
        .execute(
            "UPDATE message_uid_rows SET id = ?1 WHERE session_id = '' AND message_uid = '' AND id > ?1",
            params![covered],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::time::Duration;

    use rusqlite::Connection;

    use super::{
        CopyIdentity, DisplayDigest, HistoryCopy, UID_ROWS_TABLE, backfill_uid_rows,
        resolve_history, resolve_history_with_lineage, uid_index_exists, uid_lookup_available,
        uid_row_ids, uid_rows_covered_from, visible_history_ids,
    };

    const WALK_BUDGET: Duration = Duration::from_secs(30);

    fn messages_table(connection: &Connection, id_type: &str) {
        connection
            .execute_batch(&format!(
                "CREATE TABLE messages (
                    id {id_type} PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    message_uid TEXT NULL
                );"
            ))
            .unwrap();
    }

    fn append(connection: &Connection, session_id: &str, uid: Option<&str>) {
        connection
            .execute(
                "INSERT INTO messages(session_id, message_uid) VALUES (?1, ?2)",
                rusqlite::params![session_id, uid],
            )
            .unwrap();
    }

    fn listed(connection: &Connection) -> Vec<(String, String, i64)> {
        let mut statement = connection
            .prepare("SELECT session_id, message_uid, id FROM message_uid_rows WHERE session_id != '' ORDER BY id")
            .unwrap();
        let rows = statement
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, i64>(2)?,
                ))
            })
            .unwrap();
        rows.collect::<rusqlite::Result<Vec<_>>>().unwrap()
    }

    fn user(text: &str, timestamp: i64) -> DisplayDigest {
        DisplayDigest::text("user", text, timestamp)
    }

    fn assistant(text: &str, timestamp: i64) -> DisplayDigest {
        DisplayDigest::text("assistant", text, timestamp)
    }

    #[test]
    fn a_removed_copy_hides_the_parent_copy_it_was_carried_from() {
        let copies = vec![
            HistoryCopy::display(1, "parent", user("earlier", 100)).with_uid("parent-q"),
            HistoryCopy::display(2, "parent", user("continue", 200)).with_uid("carried-q"),
            HistoryCopy::display(3, "child", user("continue", 200))
                .with_uid("carried-q")
                .taken_back(),
            HistoryCopy::display(4, "child", assistant("new answer", 200))
                .with_uid("carried-a")
                .taken_back(),
        ];

        let resolution = resolve_history(&copies);
        assert_eq!(resolution.visible_ids, vec![1]);
        assert!(resolution.removed_identities >= 2);
    }

    #[test]
    fn a_later_visible_row_that_absorbed_an_identity_keeps_the_message() {
        let copies = vec![
            HistoryCopy::display(1, "s", user("part", 100))
                .with_uid("part")
                .archived(),
            HistoryCopy::display(2, "s", user("part", 100))
                .with_uid("part")
                .taken_back(),
            HistoryCopy::display(3, "s", user("merged", 100))
                .with_uid("merged")
                .with_absorbed_uids(vec!["part".to_owned()])
                .summary(),
        ];

        assert_eq!(
            visible_history_ids(&copies),
            vec![3],
            "the merged carrier stands for the archived part it absorbed"
        );
    }

    #[test]
    fn removing_a_merged_question_takes_its_archived_parts_back() {
        let copies = vec![
            HistoryCopy::display(1, "s", user("part one", 100))
                .with_uid("part-one")
                .archived(),
            HistoryCopy::display(2, "s", user("part two", 100))
                .with_uid("part-two")
                .archived(),
            HistoryCopy::display(3, "s", user("merged", 100))
                .with_uid("merged")
                .with_absorbed_uids(vec!["part-one".to_owned(), "part-two".to_owned()])
                .taken_back(),
            HistoryCopy::display(4, "s", assistant("kept answer", 100)).with_uid("answer"),
        ];

        assert_eq!(visible_history_ids(&copies), vec![4]);
    }

    #[test]
    fn an_equal_question_asked_in_the_same_second_stays_distinct() {
        let copies = vec![
            HistoryCopy::display(1, "s", user("yes", 100))
                .with_uid("first")
                .archived(),
            HistoryCopy::display(2, "s", user("yes", 100)).with_uid("second"),
            HistoryCopy::display(3, "s", user("yes", 100))
                .with_uid("second")
                .taken_back(),
            HistoryCopy::display(4, "s", assistant("answer", 100)).with_uid("answer"),
        ];

        assert_eq!(visible_history_ids(&copies), vec![1, 4]);
    }

    #[test]
    fn a_carried_identity_is_reserved_before_an_earlier_child_lookalike() {
        let parent =
            HistoryCopy::display(1, "parent", user("copied question", 200)).with_uid("carried");
        let own = HistoryCopy::display(2, "child", user("copied question", 200)).with_uid("own");
        let carried = HistoryCopy::display(3, "child", user("copied question", 200))
            .with_uid("carried")
            .taken_back();
        let copies = vec![parent, own, carried];

        let resolution = resolve_history_with_lineage(&copies, true);
        assert_eq!(
            resolution.visible_ids,
            vec![2],
            "taking back the carried uid hides both of its copies and never the child's own"
        );
    }

    #[test]
    fn equal_anonymous_rows_are_never_folded_together() {
        let copies = vec![
            HistoryCopy::display(1, "s", user("same", 100)),
            HistoryCopy::display(2, "s", user("same", 100)),
        ];

        assert_eq!(visible_history_ids(&copies), vec![1, 2]);
    }

    #[test]
    fn a_removed_legacy_copy_pairs_by_its_occurrence_number() {
        let parent_first = HistoryCopy::display(1, "parent", user("same", 100)).with_uid("p1");
        let parent_second = HistoryCopy::display(2, "parent", user("same", 100)).with_uid("p2");
        let child_first = HistoryCopy::display(3, "child", user("same", 100))
            .with_uid("c1")
            .taken_back();
        let child_second = HistoryCopy::display(4, "child", user("same", 100)).with_uid("c2");
        let copies = vec![parent_first, parent_second, child_first, child_second];

        let resolution = resolve_history_with_lineage(&copies, true);
        assert_eq!(
            resolution.visible_ids,
            vec![2, 4],
            "the first equal copy on each side pairs, so removing it leaves the second pair visible"
        );
    }

    #[test]
    fn a_removed_row_without_a_uid_hides_equal_anonymous_rows() {
        let copies = vec![
            HistoryCopy::display(1, "parent", user("same", 100)),
            HistoryCopy::display(2, "child", user("same", 100)).taken_back(),
        ];

        assert_eq!(visible_history_ids(&copies), Vec::<i64>::new());
    }

    #[test]
    fn a_live_anonymous_lookalike_after_a_removed_copy_cannot_unhide_it() {
        let copies = vec![
            HistoryCopy::display(1, "s", user("same", 100)).taken_back(),
            HistoryCopy::display(2, "s", user("same", 100)),
        ];

        assert_eq!(
            visible_history_ids(&copies),
            Vec::<i64>::new(),
            "removed-before-live row-id order must not un-hide the removed identity"
        );
    }

    #[test]
    fn a_resend_under_the_removed_uid_keeps_the_newest_copy_visible() {
        let copies = vec![
            HistoryCopy::display(1, "s", user("question", 100))
                .with_uid("prompt")
                .taken_back(),
            HistoryCopy::display(2, "s", user("question", 100)).with_uid("prompt"),
        ];

        assert_eq!(
            visible_history_ids(&copies),
            vec![2],
            "the re-sent copy under the same durable identity is the newest copy, so it shows"
        );
    }

    #[test]
    fn model_only_and_superseded_rows_never_take_a_display_slot() {
        let copies = vec![
            HistoryCopy::display(1, "s", user("shown", 100)).with_uid("shown"),
            HistoryCopy::display(2, "s", user("hidden", 100))
                .with_uid("hidden")
                .model_only(),
            HistoryCopy::display(3, "s", user("old copy", 100))
                .with_uid("old")
                .later_copy(),
        ];

        assert_eq!(visible_history_ids(&copies), vec![1]);
    }

    #[test]
    fn a_model_only_row_cannot_clear_a_removal_tombstone() {
        let copies = vec![
            HistoryCopy::display(1, "s", user("question", 100)).with_uid("prompt"),
            HistoryCopy::display(2, "s", user("question", 100))
                .with_uid("prompt")
                .taken_back(),
            HistoryCopy::display(3, "s", user("restated copy", 100))
                .with_uid("prompt")
                .model_only(),
        ];

        assert_eq!(
            visible_history_ids(&copies),
            Vec::<i64>::new(),
            "a model-only lookalike sharing the removed identity must not \
             overwrite the removal state and un-hide the taken-back copy"
        );
    }

    #[test]
    fn a_model_only_row_does_not_reserve_a_slot_for_its_uid() {
        let copies = vec![
            HistoryCopy::display(1, "s", user("shown", 100)).with_uid("shown"),
            HistoryCopy::display(2, "s", user("hidden carrier", 100))
                .with_uid("carrier")
                .model_only(),
            HistoryCopy::display(3, "s", user("after", 100)).with_uid("after"),
        ];

        let resolution = resolve_history(&copies);
        assert_eq!(resolution.visible_ids, vec![1, 3]);
        assert_eq!(
            resolution.removed_identities, 0,
            "a model-only row never contributes removal state"
        );
    }

    #[test]
    fn identity_resolution_scans_each_row_once_and_is_stable() {
        let mut copies = Vec::new();
        for index in 0..256_i64 {
            let mut copy = HistoryCopy::display(
                index,
                "s",
                user(if index % 2 == 0 { "even" } else { "odd" }, index),
            )
            .with_uid(format!("uid-{index}"));
            if index % 7 == 0 {
                copy = copy.taken_back();
            }
            copies.push(copy);
        }

        let first = resolve_history(&copies);
        let second = resolve_history(&copies);
        assert_eq!(first, second);
        assert!(
            first.resolved_identities <= copies.len().saturating_mul(2),
            "each row resolves its uid identities at most once"
        );
    }

    #[test]
    fn a_nth_identity_is_only_equal_within_the_same_number() {
        assert_eq!(
            CopyIdentity::Nth(0, user("same", 100)),
            CopyIdentity::Nth(0, user("same", 100))
        );
        assert_ne!(
            CopyIdentity::Nth(0, user("same", 100)),
            CopyIdentity::Nth(1, user("same", 100))
        );
    }

    #[test]
    fn uid_lookup_reports_the_index_then_the_completed_side_table() {
        let connection = Connection::open_in_memory().unwrap();
        messages_table(&connection, "INTEGER");
        append(&connection, "s", Some("u1"));
        assert!(!uid_index_exists(&connection).unwrap());
        assert!(!uid_lookup_available(&connection).unwrap());
        assert_eq!(
            uid_rows_covered_from(&connection).unwrap(),
            i64::MAX,
            "a store without the table has not started its walk"
        );

        backfill_uid_rows(&connection, WALK_BUDGET).unwrap();
        assert!(uid_lookup_available(&connection).unwrap());
        assert_eq!(uid_rows_covered_from(&connection).unwrap(), 0);

        connection
            .execute_batch(
                "CREATE INDEX idx_messages_session_uid ON messages(session_id, message_uid) \
                 WHERE message_uid IS NOT NULL;",
            )
            .unwrap();
        assert!(uid_index_exists(&connection).unwrap());
        assert!(uid_lookup_available(&connection).unwrap());
    }

    #[test]
    fn the_walk_fills_every_row_newest_first_in_short_steps() {
        let connection = Connection::open_in_memory().unwrap();
        messages_table(&connection, "INTEGER");
        for index in 0..1_300 {
            append(&connection, "s", Some(&format!("uid-{index}")));
        }
        append(&connection, "s", None);

        // A zero budget leaves the walk incomplete.
        backfill_uid_rows(&connection, Duration::from_secs(0)).unwrap();
        assert_eq!(
            listed(&connection).len(),
            0,
            "no chunk is read when the budget is already spent"
        );
        assert!(!uid_lookup_available(&connection).unwrap());

        backfill_uid_rows(&connection, WALK_BUDGET).unwrap();
        let rows = listed(&connection);
        assert_eq!(rows.len(), 1_300);
        assert!(rows.iter().all(|(_, uid, _)| uid.starts_with("uid-")));
        assert_eq!(uid_rows_covered_from(&connection).unwrap(), 0);
        assert!(uid_lookup_available(&connection).unwrap());
    }

    #[test]
    fn the_walk_seeks_a_text_id_store_by_rowid_so_no_row_is_skipped() {
        let connection = Connection::open_in_memory().unwrap();
        // A store converted from JSONL keeps `id TEXT`, which compares as
        // text: with ids 1 to 12, MAX(id) is '9' and a walk by id matched
        // only a few rows, yet recorded itself as complete.
        messages_table(&connection, "TEXT");
        for index in 1..=12 {
            connection
                .execute(
                    "INSERT INTO messages(id, session_id, message_uid) VALUES (?1, 's', ?2)",
                    rusqlite::params![index.to_string(), format!("uid-{index}")],
                )
                .unwrap();
        }

        backfill_uid_rows(&connection, WALK_BUDGET).unwrap();
        let rows = listed(&connection);
        assert_eq!(
            rows.len(),
            12,
            "every rowid is listed, not only the text-max prefix"
        );
        assert_eq!(uid_rows_covered_from(&connection).unwrap(), 0);
        assert!(uid_lookup_available(&connection).unwrap());
    }

    #[test]
    fn a_walk_an_older_release_marked_done_is_walked_again() {
        let connection = Connection::open_in_memory().unwrap();
        messages_table(&connection, "TEXT");
        for index in 1..=12 {
            connection
                .execute(
                    "INSERT INTO messages(id, session_id, message_uid) VALUES (?1, 's', ?2)",
                    rusqlite::params![index.to_string(), format!("uid-{index}")],
                )
                .unwrap();
        }
        backfill_uid_rows(&connection, WALK_BUDGET).unwrap();
        assert_eq!(listed(&connection).len(), 12);

        // An older release walked by id, skipped rows, and was marked done.
        connection
            .execute_batch(
                "DELETE FROM message_uid_rows WHERE session_id != '';
                 DELETE FROM state_meta WHERE key = 'message_uid_rows_by_rowid';",
            )
            .unwrap();
        assert_eq!(listed(&connection).len(), 0);
        assert!(
            uid_lookup_available(&connection).unwrap(),
            "the marker still claims the walk is complete"
        );

        backfill_uid_rows(&connection, WALK_BUDGET).unwrap();
        assert_eq!(
            listed(&connection).len(),
            12,
            "the incomplete walk is refilled once"
        );
        assert!(uid_lookup_available(&connection).unwrap());
    }

    #[test]
    fn the_triggers_keep_the_side_table_current_for_every_writer() {
        let connection = Connection::open_in_memory().unwrap();
        messages_table(&connection, "INTEGER");
        backfill_uid_rows(&connection, WALK_BUDGET).unwrap();

        append(&connection, "s", Some("fresh"));
        let fresh = connection
            .query_row(
                "SELECT id FROM messages WHERE message_uid = 'fresh'",
                [],
                |row| row.get::<_, i64>(0),
            )
            .unwrap();
        assert_eq!(
            listed(&connection),
            vec![("s".to_owned(), "fresh".to_owned(), fresh)]
        );

        connection
            .execute("DELETE FROM messages WHERE message_uid = 'fresh'", [])
            .unwrap();
        assert_eq!(listed(&connection).len(), 0);
    }

    #[test]
    fn uid_row_ids_seeks_copies_through_the_index_and_the_side_table() {
        let connection = Connection::open_in_memory().unwrap();
        messages_table(&connection, "INTEGER");
        for _ in 0..3 {
            append(&connection, "s", Some("shared"));
        }
        append(&connection, "other", Some("shared"));
        append(&connection, "s", Some("alone"));
        append(&connection, "s", None);

        // Without the index the side table seeks.
        backfill_uid_rows(&connection, WALK_BUDGET).unwrap();
        let sought = uid_row_ids(&connection, "s", "shared").unwrap();
        assert_eq!(sought.len(), 3);
        assert_eq!(
            uid_row_ids(&connection, "other", "shared").unwrap().len(),
            1
        );
        assert_eq!(uid_row_ids(&connection, "s", "alone").unwrap().len(), 1);
        assert_eq!(uid_row_ids(&connection, "s", "missing").unwrap().len(), 0);

        // With the index the seek is the same.
        connection
            .execute_batch(
                "CREATE INDEX idx_messages_session_uid ON messages(session_id, message_uid) \
                 WHERE message_uid IS NOT NULL;",
            )
            .unwrap();
        assert_eq!(uid_row_ids(&connection, "s", "shared").unwrap(), sought);
    }

    #[test]
    fn a_row_whose_uid_changed_is_not_listed_under_the_old_uid() {
        let connection = Connection::open_in_memory().unwrap();
        messages_table(&connection, "INTEGER");
        backfill_uid_rows(&connection, WALK_BUDGET).unwrap();
        append(&connection, "s", Some("before"));
        let id = connection
            .query_row(
                "SELECT id FROM messages WHERE message_uid = 'before'",
                [],
                |row| row.get::<_, i64>(0),
            )
            .unwrap();
        connection
            .execute(
                "UPDATE messages SET message_uid = 'after' WHERE id = ?1",
                rusqlite::params![id],
            )
            .unwrap();
        // The update trigger inserts the new uid; the join checks the row
        // still carries the uid the entry names.
        assert_eq!(uid_row_ids(&connection, "s", "before").unwrap().len(), 0);
        assert_eq!(uid_row_ids(&connection, "s", "after").unwrap(), vec![id]);
    }

    #[test]
    fn the_side_table_is_named_for_its_lookup() {
        assert_eq!(UID_ROWS_TABLE, "message_uid_rows");
    }

    #[test]
    fn a_missing_marker_row_is_repaired_and_the_walk_completes() {
        let connection = Connection::open_in_memory().unwrap();
        messages_table(&connection, "INTEGER");
        for index in 0..5 {
            append(&connection, "s", Some(&format!("uid-{index}")));
        }
        backfill_uid_rows(&connection, WALK_BUDGET).unwrap();
        assert_eq!(uid_rows_covered_from(&connection).unwrap(), 0);
        assert_eq!(listed(&connection).len(), 5);

        // Delete the marker row: the side table exists without its walk
        // marker, which looks like a walk that never started.
        connection
            .execute(
                "DELETE FROM message_uid_rows WHERE session_id = '' AND message_uid = ''",
                [],
            )
            .unwrap();
        assert_eq!(
            uid_rows_covered_from(&connection).unwrap(),
            i64::MAX,
            "a missing marker looks like a walk that never started"
        );
        assert!(!uid_lookup_available(&connection).unwrap());

        backfill_uid_rows(&connection, WALK_BUDGET).unwrap();
        assert_eq!(
            uid_rows_covered_from(&connection).unwrap(),
            0,
            "the marker is repaired and the walk completes"
        );
        assert!(uid_lookup_available(&connection).unwrap());
        assert_eq!(listed(&connection).len(), 5);
    }

    #[test]
    fn uid_row_ids_returns_rowids_for_a_text_id_store() {
        let connection = Connection::open_in_memory().unwrap();
        messages_table(&connection, "TEXT");
        for index in 1..=3 {
            connection
                .execute(
                    "INSERT INTO messages(id, session_id, message_uid) VALUES (?1, 's', ?2)",
                    rusqlite::params![index.to_string(), format!("uid-{index}")],
                )
                .unwrap();
        }
        backfill_uid_rows(&connection, WALK_BUDGET).unwrap();

        // The side table stores rowids, so a TEXT `messages.id` is never read
        // as an integer: the seek returns the rowid, not the text id.
        let rowid = connection
            .query_row(
                "SELECT rowid FROM messages WHERE message_uid = 'uid-2'",
                [],
                |row| row.get::<_, i64>(0),
            )
            .unwrap();
        assert_eq!(uid_row_ids(&connection, "s", "uid-2").unwrap(), vec![rowid]);
    }
}
