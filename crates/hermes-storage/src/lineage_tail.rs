//! Bounded latest-page reads over a compression lineage.
//!
//! A suffix is sufficient only when every row left out is provably before the
//! page. Settled uid copies already own earlier display slots, so they neither
//! raise the reach nor stretch the timestamp probe. Settlement examines every
//! segment, preventing an earlier trimmed original from erasing a later rewrite.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use rusqlite::types::Value;
use rusqlite::{Connection, OptionalExtension, Params, params, params_from_iter};

const TABLE: &str = "lineage_tail_messages";
const COLUMNS: &str = "id, session_id, role, content, timestamp, message_uid, \
    absorbed_message_uids, active, compacted, _compressed_summary, display_metadata, \
    display_order, display_kind, tool_calls, tool_call_id, tool_name";
const INFLIGHT_RESTATEMENT_KEY: &str = "compaction_inflight_task_restatement";
const INFLIGHT_REPLAY_HEADER: &str = "[STILL IN PROGRESS \u{2014} this is the active request, \
     restated after the compaction boundary because it was not finished yet. Continue it; do not \
     start over.]";

/// Create the private schema used by the lineage pager.
///
/// This schema is independent of the production `messages` table owned by
/// [`crate::store::StateStore`]. Call it before using the readers or
/// [`insert_lineage_row`] on a fresh connection.
///
/// # Errors
///
/// Returns any SQLite error produced while creating the table or its indexes.
pub fn init_lineage_tail_schema(connection: &Connection) -> rusqlite::Result<()> {
    connection.execute_batch(
        "CREATE TABLE IF NOT EXISTS lineage_tail_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            timestamp,
            message_uid TEXT,
            absorbed_message_uids TEXT,
            active INTEGER NOT NULL,
            compacted INTEGER NOT NULL,
            _compressed_summary INTEGER NOT NULL DEFAULT 0,
            display_metadata TEXT,
            display_order INTEGER,
            display_kind TEXT,
            tool_calls TEXT,
            tool_call_id TEXT,
            tool_name TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_lineage_tail_messages_session_id
            ON lineage_tail_messages(session_id, id);
        CREATE INDEX IF NOT EXISTS idx_lineage_tail_messages_session_uid
            ON lineage_tail_messages(session_id, message_uid);
        CREATE INDEX IF NOT EXISTS idx_lineage_tail_messages_display_page
            ON lineage_tail_messages(session_id, display_order, id);",
    )
}

/// Durable state of a transcript row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowState {
    /// Current model input and a display occurrence.
    Live,
    /// Retired by compaction but still a display occurrence.
    Archived,
    /// Taken back and excluded from the display.
    Removed,
}

/// One SQLite transcript row used by the lineage pager.
#[derive(Debug, Clone, PartialEq)]
pub struct LineageRow {
    /// Monotonic SQLite row id, ignored by [`insert_lineage_row`].
    pub id: i64,
    /// Compression segment containing the row.
    pub segment: String,
    /// Stored message role.
    pub role: String,
    /// Stored message body.
    pub content: String,
    /// Stored numeric or legacy non-numeric timestamp.
    pub timestamp: Value,
    /// Durable per-occurrence identity.
    pub uid: Option<String>,
    /// Identities merged into this row by compaction.
    pub absorbed_uids: Vec<String>,
    /// Live, archived, or removed state.
    pub state: RowState,
    /// Whether this is a compaction summary carrier.
    pub summary: bool,
    /// Whether display metadata marks the row model-only.
    pub model_only: bool,
    /// Whether this row restates an in-flight compaction request.
    pub inflight_restatement: bool,
    /// Display slot link, when one was stored.
    pub display_order: Option<i64>,
    /// Optional display classification.
    pub display_kind: Option<String>,
    /// Serialized tool calls, excluding tool rows from text trimming.
    pub tool_calls: Option<String>,
    /// Identifier pairing a tool result with its call.
    pub tool_call_id: Option<String>,
    /// Name of the tool that produced the result.
    pub tool_name: Option<String>,
}

impl LineageRow {
    fn uid(&self) -> Option<&str> {
        self.uid.as_deref().filter(|uid| !uid.is_empty())
    }

    fn occurrence(&self) -> bool {
        self.state != RowState::Removed
            && self.uid().is_some()
            && !self.summary
            && !self.model_only
            && !self.inflight_restatement
            && !self
                .content
                .trim_start()
                .starts_with(INFLIGHT_REPLAY_HEADER)
    }

    fn shares_uid(&self, shared: &BTreeSet<String>) -> bool {
        self.uid().is_some_and(|uid| shared.contains(uid))
            || self.absorbed_uids.iter().any(|uid| shared.contains(uid))
    }
}

/// Insert one row into the pager's private table and return its allocated id.
///
/// The row's `id` is ignored. Call [`init_lineage_tail_schema`] first when the
/// connection may not already contain the private schema.
///
/// # Errors
///
/// Returns any SQLite error or absorbed-uid JSON serialization error.
pub fn insert_lineage_row(connection: &Connection, row: &LineageRow) -> rusqlite::Result<i64> {
    let absorbed = serde_json::to_string(&row.absorbed_uids)
        .map_err(|error| rusqlite::Error::ToSqlConversionFailure(Box::new(error)))?;
    let metadata = serde_json::json!({
        "model_only": row.model_only,
        (INFLIGHT_RESTATEMENT_KEY): row.inflight_restatement,
    })
    .to_string();
    let (active, compacted) = match row.state {
        RowState::Live => (true, false),
        RowState::Archived => (false, true),
        RowState::Removed => (false, false),
    };
    let sql = format!(
        "INSERT INTO {TABLE}(
            session_id, role, content, timestamp, message_uid, absorbed_message_uids,
            active, compacted, _compressed_summary, display_metadata, display_order,
            display_kind, tool_calls, tool_call_id, tool_name
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)"
    );
    connection.execute(
        &sql,
        params![
            row.segment,
            row.role,
            row.content,
            row.timestamp,
            row.uid,
            absorbed,
            active,
            compacted,
            row.summary,
            metadata,
            row.display_order,
            row.display_kind,
            row.tool_calls,
            row.tool_call_id,
            row.tool_name
        ],
    )?;
    Ok(connection.last_insert_rowid())
}

/// Stable key for walking latest pages towards older messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LineageCursor {
    /// First durable row id of the first message on the returned page.
    pub durable_id: i64,
    /// Display position of that message.
    pub position: i64,
}

/// One chronological slice selected from the newest end of a lineage.
#[derive(Debug, Clone, PartialEq)]
pub struct LineagePage {
    /// Display rows, oldest first within the page.
    pub rows: Vec<LineageRow>,
    /// Whether another older page exists.
    pub has_more: bool,
    /// Cursor to pass back for the preceding page.
    pub next_cursor: Option<LineageCursor>,
}

/// A fast page and evidence that it avoided a whole-lineage display scan.
#[derive(Debug, Clone, PartialEq)]
pub struct TailPage {
    /// Selected page.
    pub page: LineagePage,
    /// Suffix rows passed through display projection.
    pub rows_read: usize,
    /// Copies excluded because their slots precede the cut.
    pub settled_ids: BTreeSet<i64>,
    /// Numeric timestamp bounds used for the left-out-row probe.
    pub probe_range: Option<(f64, f64)>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Stamp {
    Number(u64),
    Text(String),
    Blob(Vec<u8>),
    Null,
}

#[allow(clippy::cast_precision_loss)]
fn numeric(value: &Value) -> Option<f64> {
    let number = match value {
        Value::Integer(integer) => *integer as f64,
        Value::Real(real) => *real,
        _ => return None,
    };
    number.is_finite().then_some(number)
}

fn stamp(value: &Value) -> Stamp {
    match numeric(value) {
        Some(number) if number.to_bits() == (-0.0_f64).to_bits() => Stamp::Number(0),
        Some(number) => Stamp::Number(number.to_bits()),
        None => match value {
            Value::Text(text) => Stamp::Text(text.clone()),
            Value::Blob(bytes) => Stamp::Blob(bytes.clone()),
            _ => Stamp::Null,
        },
    }
}

type TextKey = (String, String, Stamp, Option<String>, String);
type ToolKey = (String, String, String, String, Stamp, Option<String>);

fn text_key(row: &LineageRow, content: &str) -> Option<TextKey> {
    Some((
        row.uid()?.to_owned(),
        row.role.clone(),
        stamp(&row.timestamp),
        row.display_kind.clone(),
        content.to_owned(),
    ))
}

fn tool_key(row: &LineageRow) -> Option<ToolKey> {
    Some((
        row.uid()?.to_owned(),
        row.role.clone(),
        row.tool_call_id
            .clone()
            .filter(|call_id| !call_id.is_empty())?,
        row.tool_name.clone().filter(|name| !name.is_empty())?,
        stamp(&row.timestamp),
        row.display_kind.clone(),
    ))
}

fn later_copy_ids(rows: &[LineageRow]) -> BTreeSet<i64> {
    let mut text_originals: BTreeMap<TextKey, (RowState, String)> = BTreeMap::new();
    let mut tool_originals: BTreeMap<ToolKey, (RowState, String)> = BTreeMap::new();
    let mut hidden = BTreeSet::new();
    for row in rows.iter().filter(|row| row.occurrence()) {
        if row.tool_calls.is_none()
            && row.display_kind.as_deref() != Some("steer")
            && matches!(row.role.as_str(), "user" | "assistant")
            && let Some(key) = text_key(row, &row.content)
        {
            if let Some((state, segment)) = text_originals.get(&key) {
                if *state == RowState::Archived || segment != &row.segment {
                    hidden.insert(row.id);
                }
            } else if row.content.trim() != row.content
                && let Some(stripped) = text_key(row, row.content.trim())
            {
                text_originals.insert(stripped, (row.state, row.segment.clone()));
            }
        }
        let Some(key) = tool_key(row) else {
            continue;
        };
        if let Some((state, segment)) = tool_originals.get(&key) {
            if *state == RowState::Archived || segment != &row.segment {
                hidden.insert(row.id);
            }
        } else {
            tool_originals.insert(key, (row.state, row.segment.clone()));
        }
    }
    hidden
}

#[derive(Default)]
struct UidGroup {
    ids: Vec<i64>,
    live: Vec<i64>,
}

/// The uid groups of one read, with the timestamps another segment shares.
///
/// Every display key carries the row timestamp, so a unique-uid row can hand
/// off across segments only when another segment shares its timestamp.
#[derive(Default)]
struct UidGroups {
    groups: BTreeMap<(String, String), UidGroup>,
    lineage: bool,
    shared_timestamps: BTreeSet<Stamp>,
}

fn uid_groups(rows: &[LineageRow], hidden: &BTreeSet<i64>) -> UidGroups {
    let mut groups: BTreeMap<(String, String), UidGroup> = BTreeMap::new();
    let mut segments: BTreeSet<&str> = BTreeSet::new();
    let mut timestamp_segments: BTreeMap<Stamp, BTreeSet<String>> = BTreeMap::new();
    for row in rows {
        if hidden.contains(&row.id) || !row.occurrence() {
            continue;
        }
        let Some(uid) = row.uid() else { continue };
        let group = groups
            .entry((row.segment.clone(), uid.to_owned()))
            .or_default();
        group.ids.push(row.id);
        if row.state == RowState::Live {
            group.live.push(row.id);
        }
        segments.insert(row.segment.as_str());
        timestamp_segments
            .entry(stamp(&row.timestamp))
            .or_default()
            .insert(row.segment.clone());
    }
    let shared_timestamps = timestamp_segments
        .into_iter()
        .filter(|(_, holders)| holders.len() > 1)
        .map(|(timestamp, _)| timestamp)
        .collect();
    UidGroups {
        groups,
        lineage: segments.len() > 1,
        shared_timestamps,
    }
}

fn settled_copy_ids(
    rows: &[LineageRow],
    copies: &[LineageRow],
    shared: &BTreeSet<String>,
    since: i64,
) -> BTreeSet<i64> {
    let hidden = later_copy_ids(copies);
    let groups = uid_groups(copies, &hidden);
    rows.iter()
        .filter(|row| {
            if !row.occurrence() || !row.absorbed_uids.is_empty() {
                return false;
            }
            let Some(uid) = row.uid().filter(|uid| shared.contains(*uid)) else {
                return false;
            };
            hidden.contains(&row.id)
                || groups
                    .groups
                    .get(&(row.segment.clone(), uid.to_owned()))
                    .is_some_and(|group| {
                        group.ids.first().is_some_and(|first| *first < since)
                            && group.live.len() <= 1
                    })
        })
        .map(|row| row.id)
        .collect()
}

struct Slot {
    position: i64,
    shown: i64,
    members: BTreeSet<i64>,
}

struct Projection {
    rows: Vec<LineageRow>,
    first_ids: BTreeMap<i64, i64>,
    positions: BTreeMap<i64, i64>,
    members: BTreeMap<i64, BTreeSet<i64>>,
}

fn project(rows: &[LineageRow]) -> Projection {
    let hidden = later_copy_ids(rows);
    let groups = uid_groups(rows, &hidden);
    let by_id: BTreeMap<i64, &LineageRow> = rows.iter().map(|row| (row.id, row)).collect();
    let mut handoffs: BTreeMap<TextKey, i64> = BTreeMap::new();
    let mut slots: BTreeMap<i64, Slot> = BTreeMap::new();
    let mut uid_slots: BTreeMap<(String, String), i64> = BTreeMap::new();
    for row in rows {
        if row.state == RowState::Removed || row.model_only || hidden.contains(&row.id) {
            continue;
        }
        let Some(key) = slot_id(row, &groups, &mut handoffs) else {
            if let Some(key) = row
                .uid()
                .and_then(|uid| uid_slots.get(&(row.segment.clone(), uid.to_owned())))
                && let Some(slot) = slots.get_mut(key)
            {
                slot.members.insert(row.id);
            }
            continue;
        };
        if let Some(uid) = row.uid() {
            uid_slots.insert((row.segment.clone(), uid.to_owned()), key);
        }
        let slot = slots.entry(key).or_insert_with(|| Slot {
            position: row.id,
            shown: row.id,
            members: BTreeSet::new(),
        });
        slot.position = slot.position.min(row.id);
        slot.members.insert(row.id);
        if by_id.get(&slot.shown).is_none_or(|current| {
            (row.state == RowState::Live, row.id) > (current.state == RowState::Live, current.id)
        }) {
            slot.shown = row.id;
        }
    }
    let mut slots: Vec<Slot> = slots.into_values().collect();
    slots.sort_by_key(|slot| (slot.position, slot.shown));
    let mut projection = Projection {
        rows: Vec::with_capacity(slots.len()),
        first_ids: BTreeMap::new(),
        positions: BTreeMap::new(),
        members: BTreeMap::new(),
    };
    for slot in slots {
        let Some(row) = by_id.get(&slot.shown) else {
            continue;
        };
        projection.rows.push((*row).clone());
        projection.positions.insert(slot.shown, slot.position);
        projection.first_ids.insert(
            slot.shown,
            slot.members.first().copied().unwrap_or(slot.position),
        );
        projection.members.insert(slot.shown, slot.members);
    }
    projection
}

fn slot_id(
    row: &LineageRow,
    groups: &UidGroups,
    handoffs: &mut BTreeMap<TextKey, i64>,
) -> Option<i64> {
    let Some(uid) = row.uid().filter(|_| row.occurrence()) else {
        return Some(row.id);
    };
    let group = groups.groups.get(&(row.segment.clone(), uid.to_owned()))?;
    if group.live.len() > 1 {
        return (row.state == RowState::Live).then_some(row.id);
    }
    if group.ids.first() != Some(&row.id) {
        return None;
    }
    if groups.lineage
        && group.ids.len() == 1
        && groups.shared_timestamps.contains(&stamp(&row.timestamp))
    {
        let handoff = text_key(row, &row.content)?;
        return Some(handoffs.get(&handoff).copied().unwrap_or_else(|| {
            handoffs.insert(handoff, row.id);
            row.id
        }));
    }
    Some(row.id)
}

fn uid_list(raw: Option<&str>) -> Vec<String> {
    raw.and_then(|raw| serde_json::from_str::<Vec<serde_json::Value>>(raw).ok())
        .unwrap_or_default()
        .iter()
        .filter_map(serde_json::Value::as_str)
        .filter(|uid| !uid.is_empty())
        .map(str::to_owned)
        .collect()
}

fn metadata_flag(raw: &str, key: &str) -> bool {
    // Cheap substring pre-filter: a stored JSON string that does not hold the
    // key's text cannot decode to that key, so skip the JSON parse.
    if raw.is_empty() || !raw.contains(key) {
        return false;
    }
    serde_json::from_str::<serde_json::Value>(raw)
        .ok()
        .and_then(|value| value.get(key).and_then(serde_json::Value::as_bool))
        .unwrap_or(false)
}

/// Whether `row` is a plain tool output: a tool result with no tool calls.
fn is_plain_tool_output(row: &LineageRow) -> bool {
    row.role == "tool" && row.tool_calls.is_none()
}

fn decode_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<LineageRow> {
    let absorbed: Option<String> = row.get(6)?;
    let active: bool = row.get(7)?;
    let compacted: bool = row.get(8)?;
    let metadata: Option<String> = row.get(10)?;
    let state = if active {
        RowState::Live
    } else if compacted {
        RowState::Archived
    } else {
        RowState::Removed
    };
    Ok(LineageRow {
        id: row.get(0)?,
        segment: row.get(1)?,
        role: row.get(2)?,
        content: row.get(3)?,
        timestamp: row.get(4)?,
        uid: row.get(5)?,
        absorbed_uids: uid_list(absorbed.as_deref()),
        state,
        summary: row.get(9)?,
        model_only: metadata
            .as_deref()
            .is_some_and(|raw| metadata_flag(raw, "model_only")),
        inflight_restatement: metadata
            .as_deref()
            .is_some_and(|raw| metadata_flag(raw, INFLIGHT_RESTATEMENT_KEY)),
        display_order: row.get(11)?,
        display_kind: row.get(12)?,
        tool_calls: row.get(13)?,
        tool_call_id: row.get(14)?,
        tool_name: row.get(15)?,
    })
}

fn read_query<P: Params>(
    connection: &Connection,
    sql: &str,
    parameters: P,
) -> rusqlite::Result<Vec<LineageRow>> {
    let mut statement = connection.prepare(sql)?;
    statement.query_map(parameters, decode_row)?.collect()
}

fn placeholders(count: usize, first: usize) -> String {
    (0..count)
        .map(|offset| format!("?{}", first.saturating_add(offset)))
        .collect::<Vec<_>>()
        .join(",")
}

fn all_lineage_rows(
    connection: &Connection,
    segments: &[&str],
) -> rusqlite::Result<Vec<LineageRow>> {
    if segments.is_empty() {
        return Ok(Vec::new());
    }
    let sql = format!(
        "SELECT {COLUMNS} FROM {TABLE} WHERE session_id IN ({}) \
         AND (active = 1 OR compacted = 1) ORDER BY id",
        placeholders(segments.len(), 1)
    );
    read_query(connection, &sql, params_from_iter(segments.iter().copied()))
}

struct Reference {
    id: i64,
    uid: Option<String>,
    absorbed: Option<String>,
}

fn left_out_references(
    connection: &Connection,
    segments: &[&str],
    tip: &str,
    since: i64,
) -> rusqlite::Result<Vec<Reference>> {
    let cut = segments.len().saturating_add(1);
    let sql = format!(
        "SELECT id, message_uid, absorbed_message_uids FROM {TABLE} \
         WHERE session_id IN ({}) AND NOT (session_id = ?{cut} AND id >= ?{}) ORDER BY id",
        placeholders(segments.len(), 1),
        cut.saturating_add(1)
    );
    let mut values: Vec<Value> = segments
        .iter()
        .map(|id| Value::Text((*id).to_owned()))
        .collect();
    values.extend([Value::Text(tip.to_owned()), Value::Integer(since)]);
    let mut statement = connection.prepare(&sql)?;
    let rows = statement.query_map(params_from_iter(values), |row| {
        Ok(Reference {
            id: row.get(0)?,
            uid: row.get(1)?,
            absorbed: row.get(2)?,
        })
    })?;
    rows.collect()
}

fn forward_links(
    connection: &Connection,
    tip: &str,
    since: i64,
) -> rusqlite::Result<BTreeSet<i64>> {
    let mut statement = connection.prepare(
        "SELECT display_order FROM lineage_tail_messages \
         WHERE session_id = ?1 AND id < ?2 AND (active = 1 OR compacted = 1) \
         AND display_order >= ?2 ORDER BY display_order",
    )?;
    let rows = statement.query_map(params![tip, since], |row| row.get::<_, i64>(0))?;
    rows.collect()
}

fn shared_timestamps(
    connection: &Connection,
    segments: &[&str],
    tip: &str,
    since: i64,
    range: Option<(f64, f64)>,
) -> rusqlite::Result<BTreeSet<u64>> {
    let Some((minimum, maximum)) = range else {
        return Ok(BTreeSet::new());
    };
    let extra = segments.len().saturating_add(1);
    let sql = format!(
        "SELECT DISTINCT timestamp FROM {TABLE} WHERE session_id IN ({}) \
         AND timestamp BETWEEN ?{extra} AND ?{} AND NOT (session_id = ?{} AND id >= ?{})",
        placeholders(segments.len(), 1),
        extra.saturating_add(1),
        extra.saturating_add(2),
        extra.saturating_add(3)
    );
    let mut values: Vec<Value> = segments
        .iter()
        .map(|id| Value::Text((*id).to_owned()))
        .collect();
    values.extend([
        Value::Real(minimum),
        Value::Real(maximum),
        Value::Text(tip.to_owned()),
        Value::Integer(since),
    ]);
    let mut statement = connection.prepare(&sql)?;
    let rows = statement.query_map(params_from_iter(values), |row| row.get::<_, Value>(0))?;
    let mut stamps = BTreeSet::new();
    for value in rows {
        if let Stamp::Number(key) = stamp(&value?) {
            stamps.insert(key);
        }
    }
    Ok(stamps)
}

fn lineage_copies(
    connection: &Connection,
    segments: &[&str],
    shared: &BTreeSet<String>,
) -> rusqlite::Result<Vec<LineageRow>> {
    if shared.is_empty() {
        return Ok(Vec::new());
    }
    let sql = format!(
        "SELECT {COLUMNS} FROM {TABLE} WHERE session_id IN ({}) AND message_uid IN ({}) \
         AND (active = 1 OR compacted = 1) ORDER BY id",
        placeholders(segments.len(), 1),
        placeholders(shared.len(), segments.len().saturating_add(1))
    );
    let values: Vec<&str> = segments
        .iter()
        .copied()
        .chain(shared.iter().map(String::as_str))
        .collect();
    read_query(connection, &sql, params_from_iter(values))
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum TimestampProbe {
    Empty,
    Range(f64, f64),
    NonNumeric,
}

fn timestamp_range(rows: &[LineageRow], settled: &BTreeSet<i64>) -> TimestampProbe {
    let mut range: Option<(f64, f64)> = None;
    for row in rows.iter().filter(|row| !settled.contains(&row.id)) {
        let Some(number) = numeric(&row.timestamp) else {
            return TimestampProbe::NonNumeric;
        };
        range = Some(range.map_or((number, number), |(low, high)| {
            (low.min(number), high.max(number))
        }));
    }
    range.map_or(TimestampProbe::Empty, |(minimum, maximum)| {
        TimestampProbe::Range(minimum, maximum)
    })
}

struct Suffix {
    rows: Vec<LineageRow>,
    since: i64,
    left_out_max: i64,
    shared_stamps: BTreeSet<u64>,
    shared_uids: BTreeSet<String>,
    linked: BTreeSet<i64>,
    settled: BTreeSet<i64>,
    projection: Projection,
    probe_range: Option<(f64, f64)>,
}

impl Suffix {
    fn reach(&self) -> i64 {
        let reached: BTreeSet<i64> = self
            .rows
            .iter()
            .filter(|row| {
                !self.settled.contains(&row.id)
                    && (matches!(stamp(&row.timestamp), Stamp::Number(key) if self.shared_stamps.contains(&key))
                        || row.shares_uid(&self.shared_uids)
                        || self.linked.contains(&row.id)
                        || (self.since > 0 && row.display_order.unwrap_or(self.since) < self.since))
            })
            .map(|row| row.id)
            .collect();
        let mut furthest = reached.iter().max().copied().unwrap_or(0);
        for members in self.projection.members.values() {
            if !reached.is_disjoint(members) {
                furthest = furthest.max(members.iter().max().copied().unwrap_or(0));
            }
        }
        furthest.max(self.left_out_max)
    }
}

fn read_suffix(
    connection: &Connection,
    segments: &[&str],
    since: i64,
) -> rusqlite::Result<Option<Suffix>> {
    let Some(tip) = segments.last().copied() else {
        return Ok(None);
    };
    let rows = read_query(
        connection,
        &format!(
            "SELECT {COLUMNS} FROM {TABLE} WHERE session_id = ?1 AND id >= ?2 \
                  AND (active = 1 OR compacted = 1) ORDER BY id"
        ),
        params![tip, since],
    )?;
    let mut suffix_uids = BTreeSet::new();
    for row in &rows {
        suffix_uids.extend(row.uid().map(str::to_owned));
        suffix_uids.extend(row.absorbed_uids.iter().cloned());
    }
    let references = left_out_references(connection, segments, tip, since)?;
    let mut shared_uids = BTreeSet::new();
    for held in &references {
        let mut held_uids = BTreeSet::new();
        held_uids.extend(
            held.uid
                .as_deref()
                .filter(|uid| !uid.is_empty())
                .map(str::to_owned),
        );
        held_uids.extend(uid_list(held.absorbed.as_deref()));
        shared_uids.extend(held_uids.intersection(&suffix_uids).cloned());
    }
    let linked = forward_links(connection, tip, since)?;
    let copies = lineage_copies(connection, segments, &shared_uids)?;
    let settled = settled_copy_ids(&rows, &copies, &shared_uids, since);
    let probe_range = match timestamp_range(&rows, &settled) {
        TimestampProbe::Empty => None,
        TimestampProbe::Range(minimum, maximum) => Some((minimum, maximum)),
        TimestampProbe::NonNumeric => return Ok(None),
    };
    let shared_stamps = shared_timestamps(connection, segments, tip, since, probe_range)?;
    let left_out_max = references
        .iter()
        .map(|held| held.id)
        .max()
        .unwrap_or(0)
        .max(since.saturating_sub(1));
    let projection = project(&rows);
    Ok(Some(Suffix {
        rows,
        since,
        left_out_max,
        shared_stamps,
        shared_uids,
        linked,
        settled,
        projection,
        probe_range,
    }))
}

fn page_for(
    rows: &[LineageRow],
    projection: &Projection,
    limit: usize,
    before: Option<LineageCursor>,
) -> LineagePage {
    let end = before.map_or(rows.len(), |cursor| {
        rows.iter()
            .position(|row| {
                projection.first_ids.get(&row.id).copied().unwrap_or(row.id) == cursor.durable_id
            })
            .or_else(|| {
                rows.iter().position(|row| {
                    projection.positions.get(&row.id).copied().unwrap_or(row.id) >= cursor.position
                })
            })
            .unwrap_or(rows.len())
    });
    let start = end.saturating_sub(limit);
    let selected = rows[start..end].to_vec();
    let next_cursor = selected.first().map(|row| LineageCursor {
        durable_id: projection.first_ids.get(&row.id).copied().unwrap_or(row.id),
        position: projection.positions.get(&row.id).copied().unwrap_or(row.id),
    });
    LineagePage {
        rows: selected,
        has_more: start > 0,
        next_cursor,
    }
}

fn fast_candidate(
    suffix: Suffix,
    limit: usize,
    before: Option<LineageCursor>,
    omit_tool_outputs: bool,
) -> Option<TailPage> {
    let reach = suffix.reach();
    if before.is_some_and(|cursor| cursor.durable_id <= reach) {
        return None;
    }
    let elsewhere: BTreeSet<i64> = suffix
        .projection
        .members
        .values()
        .filter(|members| !suffix.settled.is_disjoint(members))
        .flat_map(BTreeSet::iter)
        .copied()
        .collect();
    let rows: Vec<LineageRow> = suffix
        .projection
        .rows
        .iter()
        .filter(|row| {
            suffix
                .projection
                .positions
                .get(&row.id)
                .copied()
                .unwrap_or(row.id)
                > reach
                && !elsewhere.contains(&row.id)
                && !(omit_tool_outputs && is_plain_tool_output(row))
        })
        .cloned()
        .collect();
    let page = page_for(&rows, &suffix.projection, limit, before);
    page.has_more.then_some(TailPage {
        page,
        rows_read: suffix.rows.len(),
        settled_ids: suffix.settled,
        probe_range: suffix.probe_range,
    })
}

/// Read a latest page from the smallest provably independent tip suffix.
///
/// `None` requests the whole-lineage reader when a cut or numeric range cannot
/// prove that the suffix page is identical. `omit_tool_outputs` filters plain
/// tool outputs inside the tail page instead of bypassing tail paging.
pub fn read_fast_tail_page(
    connection: &Connection,
    segments: &[&str],
    limit: usize,
    before: Option<LineageCursor>,
    omit_tool_outputs: bool,
) -> rusqlite::Result<Option<TailPage>> {
    if segments.is_empty() || limit == 0 {
        return Ok(None);
    }
    let tip = segments.last().copied().unwrap_or_default();
    let newest = before.map_or(i64::MAX, |cursor| cursor.durable_id);
    let mut window = limit.saturating_mul(4);
    for _ in 0..16 {
        let offset = i64::try_from(window).unwrap_or(i64::MAX);
        let cut = connection
            .prepare(
                "SELECT id FROM lineage_tail_messages WHERE session_id = ?1 AND id <= ?2 \
                 ORDER BY id DESC LIMIT 1 OFFSET ?3",
            )?
            .query_row(params![tip, newest, offset], |row| row.get::<_, i64>(0))
            .optional()?;
        let Some(since) = cut else { break };
        let Some(suffix) = read_suffix(connection, segments, since)? else {
            return Ok(None);
        };
        if let Some(page) = fast_candidate(suffix, limit, before, omit_tool_outputs) {
            return Ok(Some(page));
        }
        let Some(next) = window.checked_mul(4) else {
            break;
        };
        window = next;
    }
    Ok(None)
}

/// Read the same page contract through full-lineage display projection.
///
/// This is the correctness reference and safe fallback for [`read_fast_tail_page`].
/// `omit_tool_outputs` filters plain tool outputs before paging.
pub fn read_whole_lineage_page(
    connection: &Connection,
    segments: &[&str],
    limit: usize,
    before: Option<LineageCursor>,
    omit_tool_outputs: bool,
) -> rusqlite::Result<LineagePage> {
    let rows = all_lineage_rows(connection, segments)?;
    let projection = project(&rows);
    let rows: Vec<LineageRow> = projection
        .rows
        .iter()
        .filter(|row| !(omit_tool_outputs && is_plain_tool_output(row)))
        .cloned()
        .collect();
    Ok(page_for(&rows, &projection, limit, before))
}

/// Runtime notice prefixes that make a user row ineligible for the plain fast
/// path, in their unbracketed spelling.
const PLAIN_UNBRACKETED_PREFIXES: &[&str] = &["cronjob response:", "cronjob output:", "system:"];

/// Whether `text` opens with a runtime notice prefix in its unbracketed
/// spelling, matching across flexible whitespace.
///
/// Port of upstream `timeline.py` (`_PLAIN_UNBRACKETED_PREFIX_RE`). A
/// bracketed prefix needs no entry: a row opening with `[` already fails the
/// plain fast path.
#[must_use]
pub fn is_plain_unbracketed_prefix(text: &str) -> bool {
    PLAIN_UNBRACKETED_PREFIXES
        .iter()
        .any(|prefix| prefix_matches(text, prefix))
}

/// Whether `text` opens with `prefix`, matching each whitespace run flexibly
/// and requiring a following whitespace or the end of the text.
fn prefix_matches(text: &str, prefix: &str) -> bool {
    let mut text_chars = text.char_indices().peekable();
    let mut prefix_words = prefix.split_whitespace();
    let Some(first) = prefix_words.next() else {
        return false;
    };
    if !consume_word(&mut text_chars, first) {
        return false;
    }
    for word in prefix_words {
        let mut seen_whitespace = false;
        while let Some(&(_, ch)) = text_chars.peek() {
            if ch.is_whitespace() {
                text_chars.next();
                seen_whitespace = true;
            } else {
                break;
            }
        }
        if !seen_whitespace || !consume_word(&mut text_chars, word) {
            return false;
        }
    }
    match text_chars.peek() {
        None => true,
        Some(&(_, ch)) => ch.is_whitespace(),
    }
}

/// Consume `word` from `chars`, ASCII case-insensitively.
fn consume_word<I>(chars: &mut std::iter::Peekable<I>, word: &str) -> bool
where
    I: Iterator<Item = (usize, char)>,
{
    for expected in word.chars() {
        match chars.peek() {
            Some(&(_, ch)) if ch.eq_ignore_ascii_case(&expected) => {
                chars.next();
            }
            _ => return false,
        }
    }
    true
}

/// Read a lineage through one snapshot generation.
///
/// Port of upstream `timeline.py` (`_lineage_read`). The initial walk happens
/// once; only a pinned snapshot re-walks so every statement shares that
/// generation. An unpinned read-only holder already did its own single-hop
/// walk, so the initial ids are reused. Returns `None` when the lineage has
/// fewer than two ids.
pub fn read_lineage_through_snapshot<F, R>(
    initial: Vec<i64>,
    pinned: bool,
    rewalk: F,
    read: impl FnOnce(&[i64]) -> R,
) -> Option<R>
where
    F: FnOnce() -> Vec<i64>,
{
    if initial.len() < 2 {
        return None;
    }
    let lineage = if pinned { rewalk() } else { initial };
    (lineage.len() > 1).then(|| read(&lineage))
}

#[cfg(test)]
mod tests {
    use rusqlite::types::Value;
    use rusqlite::{Connection, params};

    use super::{
        INFLIGHT_REPLAY_HEADER, LineageCursor, LineagePage, LineageRow, RowState,
        init_lineage_tail_schema, insert_lineage_row, is_plain_tool_output,
        is_plain_unbracketed_prefix, read_fast_tail_page, read_lineage_through_snapshot,
        read_whole_lineage_page,
    };

    fn ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
        result.unwrap_or_else(|error| panic!("test operation failed: {error:?}"))
    }

    fn database() -> Connection {
        let connection = ok(Connection::open_in_memory());
        ok(connection.execute_batch(
            "CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                reasoning TEXT,
                tool_calls_json TEXT,
                tool_call_id TEXT,
                tool_name TEXT,
                created_at TEXT NOT NULL
            );",
        ));
        ok(init_lineage_tail_schema(&connection));
        ok(init_lineage_tail_schema(&connection));
        connection
    }

    fn row(segment: &str, content: &str, timestamp: &Value, uid: Option<&str>) -> LineageRow {
        LineageRow {
            id: 0,
            segment: segment.to_owned(),
            role: "assistant".to_owned(),
            content: content.to_owned(),
            timestamp: timestamp.clone(),
            uid: uid.map(str::to_owned),
            absorbed_uids: Vec::new(),
            state: RowState::Live,
            summary: false,
            model_only: false,
            inflight_restatement: false,
            display_order: None,
            display_kind: None,
            tool_calls: None,
            tool_call_id: None,
            tool_name: None,
        }
    }

    fn add(
        connection: &Connection,
        segment: &str,
        content: &str,
        timestamp: i64,
        uid: Option<&str>,
    ) -> i64 {
        add_with_time(
            connection,
            segment,
            content,
            &Value::Integer(timestamp),
            uid,
        )
    }

    fn add_with_time(
        connection: &Connection,
        segment: &str,
        content: &str,
        timestamp: &Value,
        uid: Option<&str>,
    ) -> i64 {
        ok(insert_lineage_row(
            connection,
            &row(segment, content, timestamp, uid),
        ))
    }

    fn fill(connection: &Connection, segment: &str, count: i64, start: i64) {
        for index in 0..count {
            add(
                connection,
                segment,
                &format!("m{index}"),
                start.saturating_add(index),
                Some(&format!("u{start}-{index}")),
            );
        }
    }

    fn archive(connection: &Connection, segment: &str) {
        ok(connection.execute(
            "UPDATE lineage_tail_messages SET active = 0, compacted = 1 WHERE session_id = ?1",
            params![segment],
        ));
    }

    fn walk(
        connection: &Connection,
        segments: &[&str],
        fast: bool,
        limit: usize,
    ) -> Vec<LineagePage> {
        let mut pages = Vec::new();
        let mut cursor: Option<LineageCursor> = None;
        for _ in 0..1000 {
            let page = if fast {
                match ok(read_fast_tail_page(
                    connection, segments, limit, cursor, false,
                )) {
                    Some(tail) => tail.page,
                    None => ok(read_whole_lineage_page(
                        connection, segments, limit, cursor, false,
                    )),
                }
            } else {
                ok(read_whole_lineage_page(
                    connection, segments, limit, cursor, false,
                ))
            };
            cursor = page.next_cursor;
            let more = page.has_more;
            pages.push(page);
            if !more {
                return pages;
            }
        }
        panic!("cursor walk did not terminate")
    }

    #[test]
    fn private_schema_does_not_read_production_messages() {
        let connection = database();
        ok(connection.execute(
            "INSERT INTO messages(session_id, seq, role, content, created_at)
             VALUES ('tip', 1, 'assistant', 'production', 'now')",
            [],
        ));
        let stored = add(&connection, "tip", "private", 1, Some("private"));
        assert_eq!(stored, 1);
        let page = ok(read_whole_lineage_page(
            &connection,
            &["tip"],
            4,
            None,
            false,
        ));
        assert_eq!(page.rows.len(), 1);
        assert_eq!(page.rows[0].content, "private");
        let production_count: i64 =
            ok(connection.query_row("SELECT COUNT(*) FROM messages", [], |row| row.get(0)));
        assert_eq!(production_count, 1);
    }

    #[test]
    fn just_compacted_chat_opens_without_reading_all_of_it() {
        let connection = database();
        fill(&connection, "tip", 400, 10);
        archive(&connection, "tip");
        for index in 0..8 {
            add(
                &connection,
                "tip",
                &format!("m{index}"),
                10 + index,
                Some(&format!("u10-{index}")),
            );
        }
        fill(&connection, "tip", 10, 2_000_000);
        let tail = ok(read_fast_tail_page(&connection, &["tip"], 4, None, false))
            .unwrap_or_else(|| panic!("settled copies forced a whole-lineage fallback"));
        assert!(tail.rows_read < 40, "read {} rows", tail.rows_read);
        assert!(!tail.settled_ids.is_empty());
        assert!(
            tail.probe_range
                .is_some_and(|(minimum, _)| minimum >= 2_000_000.0)
        );
        assert_eq!(
            walk(&connection, &["tip"], true, 5),
            walk(&connection, &["tip"], false, 5)
        );
    }

    #[test]
    fn rewritten_message_hidden_by_earlier_segment_stays_on_its_page() {
        let connection = database();
        add(&connection, "parent", "  answer  ", 2, Some("shared"));
        add(&connection, "tip", "child", 3, Some("child"));
        add(&connection, "tip", "answer", 2, Some("shared"));
        fill(&connection, "tip", 140, 10);
        archive(&connection, "tip");
        add(&connection, "tip", "rewritten", 2, Some("shared"));
        fill(&connection, "tip", 5, 1_000);
        let fast = walk(&connection, &["parent", "tip"], true, 4);
        assert_eq!(fast, walk(&connection, &["parent", "tip"], false, 4));
        assert_eq!(
            fast.iter()
                .flat_map(|page| &page.rows)
                .filter(|row| row.content == "rewritten")
                .count(),
            1
        );
    }

    #[test]
    fn removed_and_non_tip_forward_links_do_not_inflate_reach() {
        let connection = database();
        let parent = add(&connection, "parent", "parent", 1, Some("parent"));
        fill(&connection, "tip", 40, 10);
        archive(&connection, "tip");
        fill(&connection, "tip", 6, 1_000);
        let target: i64 = ok(connection.query_row(
            "SELECT id FROM lineage_tail_messages
             WHERE session_id = 'tip' AND timestamp = 1003",
            [],
            |row| row.get(0),
        ));
        ok(connection.execute(
            "UPDATE lineage_tail_messages SET display_order = ?2 WHERE id = ?1",
            params![parent, target],
        ));
        ok(connection.execute(
            "UPDATE lineage_tail_messages
             SET active = 0, compacted = 0, display_order = ?1
             WHERE session_id = 'tip' AND message_uid = 'u10-0'",
            params![target],
        ));
        let tail = ok(read_fast_tail_page(
            &connection,
            &["parent", "tip"],
            4,
            None,
            false,
        ))
        .unwrap_or_else(|| panic!("stale forward links forced a whole-lineage read"));
        let whole = ok(read_whole_lineage_page(
            &connection,
            &["parent", "tip"],
            4,
            None,
            false,
        ));
        assert_eq!(tail.page, whole);
        assert_eq!(
            tail.page
                .rows
                .iter()
                .map(|row| row.content.as_str())
                .collect::<Vec<_>>(),
            ["m2", "m3", "m4", "m5"]
        );
        assert_eq!(
            walk(&connection, &["parent", "tip"], true, 4),
            walk(&connection, &["parent", "tip"], false, 4)
        );
    }

    #[test]
    fn inflight_restatement_does_not_hide_a_later_rewrite() {
        let connection = database();
        let mut restatement = row("parent", "answer", &Value::Integer(2), Some("shared"));
        restatement.role = "user".to_owned();
        restatement.state = RowState::Archived;
        restatement.inflight_restatement = true;
        ok(insert_lineage_row(&connection, &restatement));
        fill(&connection, "tip", 40, 10);
        archive(&connection, "tip");
        let mut rewrite = row("tip", "answer", &Value::Integer(2), Some("shared"));
        rewrite.role = "user".to_owned();
        let rewritten = ok(insert_lineage_row(&connection, &rewrite));
        fill(&connection, "tip", 6, 1_000);
        let fast = walk(&connection, &["parent", "tip"], true, 4);
        assert_eq!(fast, walk(&connection, &["parent", "tip"], false, 4));
        assert_eq!(
            fast.iter()
                .flat_map(|page| &page.rows)
                .filter(|row| row.id == rewritten)
                .count(),
            1
        );
        let mut replay = row("tip", "answer", &Value::Integer(2), Some("replay"));
        replay
            .content
            .insert_str(0, &format!("{INFLIGHT_REPLAY_HEADER}\n"));
        assert!(!replay.occurrence());
        assert!(row("tip", "answer", &Value::Integer(2), Some("plain")).occurrence());
    }

    #[test]
    fn later_tool_result_copies_settle_by_call_identity() {
        let connection = database();
        let timestamp = Value::Integer(2);
        let mut original = row("parent", "old result", &timestamp, Some("shared"));
        original.role = "tool".to_owned();
        original.state = RowState::Archived;
        original.tool_call_id = Some("call-1".to_owned());
        original.tool_name = Some("read_file".to_owned());
        ok(insert_lineage_row(&connection, &original));
        fill(&connection, "tip", 40, 10);
        archive(&connection, "tip");
        let mut copy = row("tip", "new result", &timestamp, Some("shared"));
        copy.role = "tool".to_owned();
        copy.tool_call_id = Some("call-1".to_owned());
        copy.tool_name = Some("read_file".to_owned());
        let copied_id = ok(insert_lineage_row(&connection, &copy));
        fill(&connection, "tip", 6, 1_000);
        let tail = ok(read_fast_tail_page(
            &connection,
            &["parent", "tip"],
            4,
            None,
            false,
        ))
        .unwrap_or_else(|| panic!("tool copies forced a whole-lineage read"));
        assert!(tail.settled_ids.contains(&copied_id));
        assert_eq!(
            walk(&connection, &["parent", "tip"], true, 4),
            walk(&connection, &["parent", "tip"], false, 4)
        );
    }

    #[test]
    fn absorbed_uids_are_never_settled() {
        let connection = database();
        fill(&connection, "tip", 40, 10);
        archive(&connection, "tip");
        let mut absorbed = row("tip", "m0", &Value::Integer(10), Some("u10-0"));
        absorbed.absorbed_uids = vec!["merged".to_owned()];
        let copy = ok(insert_lineage_row(&connection, &absorbed));
        fill(&connection, "tip", 6, 1_000);
        let tail = ok(read_fast_tail_page(&connection, &["tip"], 4, None, false))
            .unwrap_or_else(|| panic!("absorbed copy unexpectedly prevented all fast reads"));
        let offset = i64::try_from(tail.rows_read.saturating_sub(1)).unwrap_or(i64::MAX);
        let since: i64 = ok(connection.query_row(
            "SELECT id FROM lineage_tail_messages WHERE session_id = 'tip'
             ORDER BY id DESC LIMIT 1 OFFSET ?1",
            params![offset],
            |row| row.get(0),
        ));
        assert!(
            copy >= since,
            "absorbed copy {copy} was outside the scanned suffix beginning at {since}"
        );
        assert!(!tail.settled_ids.contains(&copy));
        assert_eq!(
            walk(&connection, &["tip"], true, 4),
            walk(&connection, &["tip"], false, 4)
        );
    }

    #[test]
    fn empty_and_cut_less_tips_fall_back_cleanly() {
        let connection = database();
        assert!(ok(read_fast_tail_page(&connection, &["tip"], 4, None, false)).is_none());
        assert!(
            !ok(read_whole_lineage_page(
                &connection,
                &["tip"],
                4,
                None,
                false
            ))
            .has_more
        );
        add(&connection, "tip", "only", 1, Some("one"));
        assert!(ok(read_fast_tail_page(&connection, &["tip"], 4, None, false)).is_none());
        assert_eq!(
            walk(&connection, &["tip"], true, 4),
            walk(&connection, &["tip"], false, 4)
        );
    }

    #[test]
    fn duplicate_timestamps_keep_cursor_parity() {
        let connection = database();
        add(&connection, "parent", "old", 50, Some("old"));
        fill(&connection, "tip", 20, 100);
        add(&connection, "tip", "same-a", 50, Some("same-a"));
        add(&connection, "tip", "same-b", 50, Some("same-b"));
        fill(&connection, "tip", 5, 200);
        assert_eq!(
            walk(&connection, &["parent", "tip"], true, 3),
            walk(&connection, &["parent", "tip"], false, 3)
        );
    }

    #[test]
    fn non_numeric_timestamps_fall_back_cleanly() {
        let connection = database();
        fill(&connection, "tip", 20, 1);
        add_with_time(
            &connection,
            "tip",
            "legacy",
            &Value::Text("yesterday".to_owned()),
            Some("legacy"),
        );
        assert!(ok(read_fast_tail_page(&connection, &["tip"], 2, None, false)).is_none());
        assert_eq!(
            walk(&connection, &["tip"], true, 3),
            walk(&connection, &["tip"], false, 3)
        );
    }

    #[test]
    fn omit_tool_outputs_filters_plain_tool_results_inside_the_tail_page() {
        let connection = database();
        let mut tool = row("tip", "tool output", &Value::Integer(1), Some("tool-1"));
        tool.role = "tool".to_owned();
        let tool_id = ok(insert_lineage_row(&connection, &tool));
        fill(&connection, "tip", 10, 2);
        let whole = ok(read_whole_lineage_page(
            &connection,
            &["tip"],
            100,
            None,
            false,
        ));
        assert!(whole.rows.iter().any(|row| row.id == tool_id));
        let omitted = ok(read_whole_lineage_page(
            &connection,
            &["tip"],
            100,
            None,
            true,
        ));
        assert!(!omitted.rows.iter().any(|row| row.id == tool_id));
        assert_eq!(omitted.rows.len() + 1, whole.rows.len());
        assert!(is_plain_tool_output(&tool));
        assert!(!is_plain_tool_output(&row(
            "tip",
            "plain",
            &Value::Integer(1),
            Some("u")
        )));
    }

    #[test]
    fn omit_tool_outputs_keeps_the_fast_page_contract() {
        let connection = database();
        fill(&connection, "tip", 40, 10);
        archive(&connection, "tip");
        let mut tool = row("tip", "tool output", &Value::Integer(10), Some("tool-1"));
        tool.role = "tool".to_owned();
        ok(insert_lineage_row(&connection, &tool));
        fill(&connection, "tip", 6, 1_000);
        let fast = ok(read_fast_tail_page(&connection, &["tip"], 4, None, true))
            .unwrap_or_else(|| panic!("omitting tool outputs forced a whole-lineage read"));
        assert!(!fast.page.rows.iter().any(|row| row.role == "tool"));
        let whole = ok(read_whole_lineage_page(
            &connection,
            &["tip"],
            4,
            None,
            true,
        ));
        assert_eq!(fast.page, whole);
    }

    #[test]
    fn shared_timestamps_gate_the_cross_segment_handoff() {
        let connection = database();
        // A unique-uid row in the parent segment and a same-timestamp row in
        // the tip: the handoff may run because another segment shares it.
        add(&connection, "parent", "answer", 2, Some("shared"));
        add(&connection, "tip", "child", 3, Some("child"));
        add(&connection, "tip", "answer", 2, Some("shared"));
        fill(&connection, "tip", 140, 10);
        archive(&connection, "tip");
        add(&connection, "tip", "rewritten", 2, Some("shared"));
        fill(&connection, "tip", 5, 1_000);
        assert_eq!(
            walk(&connection, &["parent", "tip"], true, 4),
            walk(&connection, &["parent", "tip"], false, 4)
        );
    }

    #[test]
    fn plain_unbracketed_prefixes_match_flexible_whitespace_only() {
        assert!(is_plain_unbracketed_prefix("Cronjob Response: nightly"));
        assert!(is_plain_unbracketed_prefix("cronjob   response:\tnightly"));
        assert!(is_plain_unbracketed_prefix("system:"));
        assert!(is_plain_unbracketed_prefix("System: \nnext"));
        assert!(!is_plain_unbracketed_prefix("systematic review"));
        assert!(!is_plain_unbracketed_prefix("cronjob response"));
        assert!(!is_plain_unbracketed_prefix("[Cronjob Response] nightly"));
        assert!(!is_plain_unbracketed_prefix("plain user words"));
    }

    #[test]
    fn lineage_read_reuses_the_initial_walk_without_a_pinned_snapshot() {
        let initial = vec![1, 2, 3];
        let mut rewalks = 0;
        let read = |lineage: &[i64]| lineage.to_vec();
        let result = read_lineage_through_snapshot(
            initial.clone(),
            false,
            || {
                rewalks += 1;
                vec![9]
            },
            read,
        );
        assert_eq!(result, Some(initial.clone()));
        assert_eq!(rewalks, 0);

        let result = read_lineage_through_snapshot(
            initial,
            true,
            || {
                rewalks += 1;
                vec![4, 5]
            },
            read,
        );
        assert_eq!(result, Some(vec![4, 5]));
        assert_eq!(rewalks, 1);
    }

    #[test]
    fn lineage_read_refuses_a_short_lineage() {
        let read = |lineage: &[i64]| lineage.to_vec();
        assert_eq!(
            read_lineage_through_snapshot(vec![1], true, || vec![1, 2], read),
            None
        );
        assert_eq!(
            read_lineage_through_snapshot(Vec::new(), false, || vec![1, 2], read),
            None
        );
    }
}
