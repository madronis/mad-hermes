//! Read-only session, turn-fact, and inventory services for plugin callers.
//!
//! Store adapters provide an already profile-scoped snapshot. Every failure is
//! translated to [`SessionStoreError`] with a fixed message: no database path,
//! schema, or backend reason crosses the plugin boundary. Unknown sessions read
//! as empty, while a blocked store never reads as an empty profile.

#![allow(clippy::struct_excessive_bools)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use hermes_core::{HermesError, HermesResult};

/// Largest page a read-only session call accepts.
pub const MAX_SESSION_ROWS: usize = 100;

/// Default session-list page size.
pub const DEFAULT_SESSION_ROWS: usize = 20;

const INTERNAL_LISTING_SOURCES: &[&str] = &["tool", "oneshot", "kanban"];

/// A blocked, missing-permission, or otherwise failing profile store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionStoreError;

impl fmt::Display for SessionStoreError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("the profile's session store is unavailable")
    }
}

impl std::error::Error for SessionStoreError {}

/// Result of a profile-scoped session-store operation.
pub type SessionStoreResult<T> = Result<T, SessionStoreError>;

/// Whether raw transcript rows or only model-active rows are read.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TranscriptView {
    /// Every stored row, including hidden and compaction-internal rows.
    #[default]
    Display,
    /// Only rows still supplied to the model.
    Active,
}

/// Session-list filters and pagination.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionListQuery {
    /// Page size from 1 through 100.
    pub limit: usize,
    /// Number of newest matching sessions to skip.
    pub offset: usize,
    /// Optional exact source allowlist. An explicit empty list matches none.
    pub sources: Option<BTreeSet<String>>,
    /// Sources removed after the allowlist.
    pub exclude_sources: BTreeSet<String>,
    /// Include archived records.
    pub include_archived: bool,
    /// Include hidden records.
    pub include_hidden: bool,
    /// Include background sources that listings normally suppress.
    pub include_internal: bool,
    /// Populate the first shown user-message preview.
    pub include_preview: bool,
}

impl Default for SessionListQuery {
    fn default() -> Self {
        Self {
            limit: DEFAULT_SESSION_ROWS,
            offset: 0,
            sources: None,
            exclude_sources: BTreeSet::new(),
            include_archived: false,
            include_hidden: false,
            include_internal: false,
            include_preview: false,
        }
    }
}

/// One stored conversation as the SDK exposes it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SessionInfo {
    /// Stable session identifier.
    pub session_id: String,
    /// How the session was created.
    pub source: String,
    /// Display title.
    pub title: String,
    /// Model selected for the conversation.
    pub model: String,
    /// Start time in epoch seconds.
    pub started_at: f64,
    /// Last activity in epoch seconds, when known.
    pub last_active: Option<f64>,
    /// Number of stored messages.
    pub message_count: usize,
    /// Number of stored tool calls.
    pub tool_call_count: usize,
    /// Revision of rewrites to existing transcript rows.
    pub transcript_revision: u64,
    /// Parent session, when this continues, branches, or was delegated.
    pub parent_session_id: Option<String>,
    /// End time in epoch seconds, when known.
    pub ended_at: Option<f64>,
    /// Preview requested by a listing call, otherwise absent.
    pub preview: Option<String>,
}

/// How a stored row is presented internally.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MessageDisplayKind {
    /// Ordinary chat content.
    #[default]
    Ordinary,
    /// Never shown in the chat.
    Hidden,
    /// A compaction record that is not itself a user-visible message.
    CompactionSummary,
    /// Mid-turn user input shown as typed rather than as model instructions.
    Steering,
    /// A system notice reserved for the model.
    Notice,
    /// Hidden model input whose user-authored fallback may be shown.
    WithheldPrompt,
    /// Expanded skill instructions shown as their original slash command.
    SkillInvocation,
    /// Internal session metadata.
    SessionMeta,
}

/// One piece of stored message content.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MessagePart {
    /// UTF-8 text.
    Text(String),
    /// Non-text content such as an image or attachment.
    Media,
}

/// Whether generic tool output may be shortened during a backward role scan.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ToolOutputKind {
    /// Ordinary output that can dominate a transcript backward scan.
    #[default]
    Generic,
    /// A structured card that must remain whole, such as a patch.
    Card,
}

/// One stored transcript row.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredMessage {
    /// Stable row identifier, unique within the profile.
    pub id: i64,
    /// Role such as `user`, `assistant`, or `tool`.
    pub role: String,
    /// Ordered text and media parts.
    pub content: Vec<MessagePart>,
    /// Timestamp in epoch seconds.
    pub timestamp: f64,
    /// Tool that produced this row, when applicable.
    pub tool_name: Option<String>,
    /// Internal display classification.
    pub display_kind: MessageDisplayKind,
    /// Whether the row remains model-active.
    pub active: bool,
    /// Chat projection for a compaction record.
    pub projected_text: Option<String>,
    /// Original input for a steering row.
    pub steered_text: Option<String>,
    /// User-authored fallback for withheld model input.
    pub withheld_text: Option<String>,
    /// Original slash command for expanded skill instructions.
    pub skill_invocation: Option<String>,
    /// Generic or card-shaped tool output.
    pub tool_output_kind: ToolOutputKind,
}

impl StoredMessage {
    /// Build an ordinary active text row.
    pub fn text(id: i64, role: &str, text: &str) -> Self {
        Self {
            id,
            role: role.to_owned(),
            content: vec![MessagePart::Text(text.to_owned())],
            timestamp: 0.0,
            tool_name: None,
            display_kind: MessageDisplayKind::Ordinary,
            active: true,
            projected_text: None,
            steered_text: None,
            withheld_text: None,
            skill_invocation: None,
            tool_output_kind: ToolOutputKind::Generic,
        }
    }

    fn raw_text(&self) -> String {
        self.content
            .iter()
            .filter_map(|part| match part {
                MessagePart::Text(text) => Some(text.as_str()),
                MessagePart::Media => None,
            })
            .collect()
    }

    fn has_media(&self) -> bool {
        self.content
            .iter()
            .any(|part| matches!(part, MessagePart::Media))
    }

    fn shown(&self) -> Option<SessionMessage> {
        if self.role == "session_meta" || self.display_kind == MessageDisplayKind::SessionMeta {
            return None;
        }
        let projected = matches!(self.display_kind, MessageDisplayKind::CompactionSummary)
            .then_some(self.projected_text.as_deref())
            .flatten();
        if (self.display_kind == MessageDisplayKind::Hidden
            || self.display_kind == MessageDisplayKind::Notice
            || self.display_kind == MessageDisplayKind::CompactionSummary)
            && projected.is_none()
        {
            return None;
        }
        let mut text = projected.map_or_else(|| self.raw_text(), str::to_owned);
        if text
            .trim_start()
            .get(..8)
            .is_some_and(|probe| probe.eq_ignore_ascii_case("[system:"))
        {
            return None;
        }
        if self.role == "user" && self.display_kind == MessageDisplayKind::Steering {
            text = self.steered_text.clone().unwrap_or(text);
        }
        if self.display_kind == MessageDisplayKind::WithheldPrompt {
            text = self.withheld_text.clone()?;
        }
        if self.display_kind == MessageDisplayKind::SkillInvocation {
            text = self.skill_invocation.clone()?;
        }
        if text.trim().is_empty() && !self.has_media() && self.role != "tool" {
            return None;
        }
        Some(SessionMessage {
            role: self.role.clone(),
            text,
            timestamp: self.timestamp,
            tool_name: self.tool_name.clone(),
            message_id: Some(self.id.to_string()),
        })
    }

    fn shorten_for_backward_scan(&mut self) {
        if self.role == "tool" && self.tool_output_kind == ToolOutputKind::Generic {
            for part in &mut self.content {
                if let MessagePart::Text(text) = part {
                    *text = text.chars().take(1).collect();
                }
            }
        }
    }
}

/// One message returned by a transcript read or last-message scan.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionMessage {
    /// Stored role.
    pub role: String,
    /// Raw transcript text, or chat-visible text for a last-message result.
    pub text: String,
    /// Timestamp in epoch seconds.
    pub timestamp: f64,
    /// Tool name, when stored.
    pub tool_name: Option<String>,
    /// Stored row identifier as a decimal string.
    pub message_id: Option<String>,
}

/// Whether a parent relation participates in compression lineage.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SessionRelation {
    /// No continuation parent.
    #[default]
    Root,
    /// Ordinary compression continuation.
    Compression,
    /// Compression rotation of one `--source tool` run.
    ToolCompression,
    /// A branch, which does not belong to the parent's compression chain.
    Branch,
    /// A delegated child, never listed and not a compression continuation.
    Delegate,
    /// A reset boundary, not a compression continuation.
    Reset,
}

/// One profile-owned stored session and its detached transcript rows.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredSession {
    /// Summary exposed to the caller.
    pub info: SessionInfo,
    /// Relation to `parent_session_id`.
    pub relation: SessionRelation,
    /// Why this session ended, used to recognize compression rotations.
    pub end_reason: Option<String>,
    /// Whether the session is archived.
    pub archived: bool,
    /// Whether normal listings hide this session.
    pub hidden: bool,
    /// Stored rows in ascending row order.
    pub messages: Vec<StoredMessage>,
}

impl StoredSession {
    /// Construct a minimal root session.
    pub fn new(id: &str, source: &str, started_at: f64) -> Self {
        Self {
            info: SessionInfo {
                session_id: id.to_owned(),
                source: source.to_owned(),
                started_at,
                last_active: Some(started_at),
                ..SessionInfo::default()
            },
            relation: SessionRelation::Root,
            end_reason: None,
            archived: false,
            hidden: false,
            messages: Vec::new(),
        }
    }
}

/// A fully profile-scoped read snapshot.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProfileSessionSnapshot {
    /// Every session the plugin's owning profile may inspect.
    pub sessions: Vec<StoredSession>,
}

/// Host-side read interface. Implementations must scope by profile internally.
pub trait PluginSessionStore: Send + Sync {
    /// Read a detached snapshot or report a backend failure privately.
    fn snapshot(&self) -> Result<ProfileSessionSnapshot, String>;
}

/// Deterministic in-memory store for offline hosts and contract tests.
#[derive(Debug, Default)]
pub struct InMemorySessionStore {
    snapshot: ProfileSessionSnapshot,
    failure: Option<String>,
}

impl InMemorySessionStore {
    /// Build a readable store over `sessions`.
    pub fn new(sessions: Vec<StoredSession>) -> Self {
        Self {
            snapshot: ProfileSessionSnapshot { sessions },
            failure: None,
        }
    }

    /// Build a store that always fails closed.
    pub fn unavailable(private_reason: impl Into<String>) -> Self {
        Self {
            snapshot: ProfileSessionSnapshot::default(),
            failure: Some(private_reason.into()),
        }
    }
}

impl PluginSessionStore for InMemorySessionStore {
    fn snapshot(&self) -> Result<ProfileSessionSnapshot, String> {
        match &self.failure {
            Some(reason) => Err(reason.clone()),
            None => Ok(self.snapshot.clone()),
        }
    }
}

/// Read-only SDK facade serving one profile.
#[derive(Clone)]
pub struct SessionReader {
    store: Arc<dyn PluginSessionStore>,
}

impl fmt::Debug for SessionReader {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("SessionReader(profile-scoped)")
    }
}

impl SessionReader {
    /// Bind a read facade to a store that has already scoped itself by profile.
    pub fn new(store: Arc<dyn PluginSessionStore>) -> Self {
        Self { store }
    }

    fn read(&self) -> SessionStoreResult<ProfileSessionSnapshot> {
        self.store.snapshot().map_err(|_| SessionStoreError)
    }

    /// Return one exact session, including hidden, archived, and background sessions.
    pub fn get(&self, session_id: &str) -> SessionStoreResult<Option<SessionInfo>> {
        validate_session_id(session_id)?;
        Ok(self
            .read()?
            .sessions
            .into_iter()
            .find(|session| session.info.session_id == session_id)
            .map(|session| session.info))
    }

    /// List newest conversations first, collapsing chat lineages but not tool rotations.
    pub fn list(&self, query: &SessionListQuery) -> SessionStoreResult<Vec<SessionInfo>> {
        validate_window(query.limit, query.offset)?;
        if query.sources.as_ref().is_some_and(BTreeSet::is_empty) {
            return Ok(Vec::new());
        }
        let snapshot = self.read()?;
        let index = SessionIndex::new(&snapshot);
        let mut candidates: Vec<&StoredSession> = snapshot
            .sessions
            .iter()
            .filter(|session| {
                !session.info.session_id.is_empty()
                    && session.relation != SessionRelation::Delegate
                    && (query.include_archived || !session.archived)
                    && (query.include_hidden || !session.hidden)
                    && (query.include_internal
                        || !INTERNAL_LISTING_SOURCES.contains(&session.info.source.as_str()))
                    && query
                        .sources
                        .as_ref()
                        .is_none_or(|sources| sources.contains(session.info.source.as_str()))
                    && !query.exclude_sources.contains(session.info.source.as_str())
            })
            .collect();
        candidates.sort_by(|left, right| {
            right
                .info
                .last_active
                .unwrap_or(right.info.started_at)
                .total_cmp(&left.info.last_active.unwrap_or(left.info.started_at))
                .then_with(|| left.info.session_id.cmp(&right.info.session_id))
        });
        let mut selected = BTreeMap::<String, &StoredSession>::new();
        for session in candidates {
            let key = if session.info.source == "tool" {
                session.info.session_id.clone()
            } else {
                compression_lineage(&index, &session.info.session_id)
                    .first()
                    .cloned()
                    .unwrap_or_else(|| session.info.session_id.clone())
            };
            selected.entry(key).or_insert(session);
        }
        let mut listed: Vec<&StoredSession> = selected.into_values().collect();
        listed.sort_by(|left, right| {
            right
                .info
                .last_active
                .unwrap_or(right.info.started_at)
                .total_cmp(&left.info.last_active.unwrap_or(left.info.started_at))
                .then_with(|| left.info.session_id.cmp(&right.info.session_id))
        });
        Ok(listed
            .into_iter()
            .skip(query.offset)
            .take(query.limit)
            .map(|session| {
                let mut info = session.info.clone();
                if query.include_preview {
                    info.preview = session.messages.iter().find_map(|message| {
                        (message.role == "user")
                            .then(|| message.shown().map(|shown| shown.text))
                            .flatten()
                    });
                }
                info
            })
            .collect())
    }

    /// Return compression IDs oldest first, joining rotations of a tool run.
    pub fn lineage(&self, session_id: &str) -> SessionStoreResult<Vec<String>> {
        validate_session_id(session_id)?;
        let snapshot = self.read()?;
        let index = SessionIndex::new(&snapshot);
        Ok(compression_lineage(&index, session_id))
    }

    /// Read transcript rows oldest first with newest-row pagination.
    ///
    /// An omitted limit reads at most [`MAX_SESSION_ROWS`] newest rows, and the
    /// stored rows are sliced by reference before any clone.
    pub fn transcript(
        &self,
        session_id: &str,
        limit: Option<usize>,
        offset: usize,
        view: TranscriptView,
    ) -> SessionStoreResult<Vec<SessionMessage>> {
        validate_session_id(session_id)?;
        let limit = limit.unwrap_or(MAX_SESSION_ROWS);
        validate_window(limit, offset)?;
        let snapshot = self.read()?;
        let Some(session) = find_session(&snapshot, session_id) else {
            return Ok(Vec::new());
        };
        let mut rows: Vec<&StoredMessage> = session
            .messages
            .iter()
            .filter(|message| view == TranscriptView::Display || message.active)
            .collect();
        rows.sort_by_key(|message| message.id);
        let end = rows.len().saturating_sub(offset);
        let start = end.saturating_sub(limit);
        Ok(rows
            .get(start..end)
            .unwrap_or_default()
            .iter()
            .map(|message| SessionMessage {
                role: message.role.clone(),
                text: message.raw_text(),
                timestamp: message.timestamp,
                tool_name: message.tool_name.clone(),
                message_id: Some(message.id.to_string()),
            })
            .collect())
    }

    /// Answer the newest chat-visible message for up to 100 unique sessions.
    pub fn last_messages(
        &self,
        session_ids: &[String],
        roles: Option<&BTreeSet<String>>,
    ) -> SessionStoreResult<BTreeMap<String, SessionMessage>> {
        if roles.is_some_and(BTreeSet::is_empty) {
            return Ok(BTreeMap::new());
        }
        let unique: BTreeSet<String> = session_ids
            .iter()
            .map(|id| {
                validate_session_id(id)?;
                Ok(id.clone())
            })
            .collect::<SessionStoreResult<_>>()?;
        if unique.len() > MAX_SESSION_ROWS {
            return Err(validation("at most 100 session IDs may be read"));
        }
        if unique.is_empty() {
            return Ok(BTreeMap::new());
        }
        let snapshot = self.read()?;
        let index = SessionIndex::new(&snapshot);
        let shorten = roles.is_some_and(|roles| !roles.contains("tool"));
        let mut found = BTreeMap::new();
        for id in unique {
            if index.get(&id).is_none() {
                continue;
            }
            let direct = latest_shown(&index, std::slice::from_ref(&id), roles, shorten);
            let message = direct.or_else(|| {
                let lineage = compression_lineage(&index, &id);
                (lineage.len() > 1)
                    .then(|| latest_shown(&index, &lineage, roles, shorten))
                    .flatten()
            });
            if let Some(message) = message {
                found.insert(id, message);
            }
        }
        Ok(found)
    }
}

fn latest_shown(
    index: &SessionIndex<'_>,
    lineage: &[String],
    roles: Option<&BTreeSet<String>>,
    shorten: bool,
) -> Option<SessionMessage> {
    for id in lineage.iter().rev() {
        let Some(session) = index.get(id) else {
            continue;
        };
        let mut rows: Vec<&StoredMessage> = session.messages.iter().collect();
        rows.sort_by_key(|message| message.id);
        for message in rows.into_iter().rev() {
            if roles.is_some_and(|roles| !roles.contains(message.role.as_str())) {
                continue;
            }
            let mut row = message.clone();
            if shorten {
                row.shorten_for_backward_scan();
            }
            if let Some(shown) = row.shown() {
                return Some(shown);
            }
        }
    }
    None
}

fn validate_session_id(id: &str) -> SessionStoreResult<()> {
    if id.is_empty() || id.len() > 256 || id.chars().any(char::is_control) {
        return Err(validation("invalid session ID"));
    }
    Ok(())
}

fn validate_window(limit: usize, _offset: usize) -> SessionStoreResult<()> {
    if !(1..=MAX_SESSION_ROWS).contains(&limit) {
        return Err(validation("limit must be between 1 and 100"));
    }
    Ok(())
}

fn validation(message: &str) -> SessionStoreError {
    let _ = message;
    SessionStoreError
}

fn find_session<'a>(snapshot: &'a ProfileSessionSnapshot, id: &str) -> Option<&'a StoredSession> {
    snapshot
        .sessions
        .iter()
        .find(|session| session.info.session_id == id)
}

/// Session-ID index for O(log n) lookups over one read snapshot.
///
/// Built once per listing, lineage, or last-message call, so walking parent hops
/// does not rescan the whole snapshot for every step.
struct SessionIndex<'a> {
    sessions: &'a [StoredSession],
    by_id: BTreeMap<&'a str, &'a StoredSession>,
}

impl<'a> SessionIndex<'a> {
    fn new(snapshot: &'a ProfileSessionSnapshot) -> Self {
        let mut by_id = BTreeMap::new();
        for session in &snapshot.sessions {
            by_id
                .entry(session.info.session_id.as_str())
                .or_insert(session);
        }
        Self {
            sessions: &snapshot.sessions,
            by_id,
        }
    }

    fn get(&self, id: &str) -> Option<&'a StoredSession> {
        self.by_id.get(id).copied()
    }
}

fn compression_lineage(index: &SessionIndex<'_>, id: &str) -> Vec<String> {
    let Some(target) = index.get(id) else {
        return Vec::new();
    };
    if target.info.source == "tool" {
        return rotation_lineage(index, target);
    }
    lineage_to_root(index, target)
}

fn lineage_to_root(index: &SessionIndex<'_>, target: &StoredSession) -> Vec<String> {
    let mut current = Some(target);
    let mut reverse = Vec::new();
    let mut seen = BTreeSet::new();
    while let Some(session) = current {
        if !seen.insert(session.info.session_id.clone()) {
            break;
        }
        reverse.push(session.info.session_id.clone());
        current = match session.relation {
            SessionRelation::Compression | SessionRelation::ToolCompression => session
                .info
                .parent_session_id
                .as_deref()
                .and_then(|parent| index.get(parent)),
            _ => None,
        };
    }
    reverse.reverse();
    reverse
}

fn rotation_lineage(index: &SessionIndex<'_>, target: &StoredSession) -> Vec<String> {
    let root = lineage_to_root(index, target);
    let Some(root_id) = root.first() else {
        return vec![target.info.session_id.clone()];
    };
    let mut lineage = Vec::new();
    let mut current = index.get(root_id);
    let mut seen = BTreeSet::new();
    while let Some(session) = current {
        if !seen.insert(session.info.session_id.clone()) {
            break;
        }
        lineage.push(session.info.session_id.clone());
        if session.end_reason.as_deref() != Some("compression") {
            break;
        }
        let mut children: Vec<&StoredSession> = index
            .sessions
            .iter()
            .filter(|child| {
                child.relation == SessionRelation::ToolCompression
                    && child.info.parent_session_id.as_deref()
                        == Some(session.info.session_id.as_str())
            })
            .collect();
        children.sort_by(|left, right| {
            left.info
                .started_at
                .total_cmp(&right.info.started_at)
                .then_with(|| left.info.session_id.cmp(&right.info.session_id))
        });
        current = children.first().copied();
    }
    if lineage.contains(&target.info.session_id) {
        lineage
    } else {
        vec![target.info.session_id.clone()]
    }
}

/// Separates curated user and agent memory documents.
pub const CURATED_MEMORY_DELIMITER: &str = "\n§\n";

/// The client that announced itself for one turn, not an authorization fact.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClientInfo {
    /// Client-reported name.
    pub name: Option<String>,
    /// Client-reported version.
    pub version: Option<String>,
    /// Client-reported kind.
    pub kind: Option<String>,
}

/// One client connection viewing the calling session.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClientPresence {
    /// Client-reported name.
    pub name: Option<String>,
    /// Client-reported kind.
    pub kind: Option<String>,
    /// Seconds since the last reported input.
    pub idle_seconds: Option<f64>,
    /// What the idle interval measures: `system`, `page`, or `input`.
    pub basis: Option<String>,
    /// Whether the client reported that it can alert the user.
    pub can_alert: Option<bool>,
    /// Stable connection identifier.
    pub connection_id: String,
}

/// Read-only facts about the currently running call.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TurnFacts {
    /// Local source label, empty for messaging, cron, and outside a session.
    pub source: String,
    /// Platform bound to the session.
    pub platform: String,
    /// Fork origin, or empty for the main conversation.
    pub fork_origin: String,
    /// Internal trigger of this turn.
    pub turn_origin: Option<String>,
    /// Client that sent the turn.
    pub turn_client: Option<ClientInfo>,
    /// Clients currently viewing the session.
    pub viewers: Vec<ClientPresence>,
    /// Platforms to which a webhook turn already delivers.
    pub webhook_delivery_platforms: Option<Vec<String>>,
    /// Whether this is a delegated child agent.
    pub delegated_child: bool,
    /// Whether the current process belongs to a delegated child.
    pub delegated_subprocess: bool,
    /// Kanban task owned by this worker.
    pub kanban_task_id: Option<String>,
}

impl TurnFacts {
    /// Whether this call is a delegated child, optionally including subprocesses.
    pub fn in_delegated_child(&self, include_subprocesses: bool) -> bool {
        self.delegated_child || (include_subprocesses && self.delegated_subprocess)
    }
}

/// A platform listed without loading a deferred adapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegisteredPlatform {
    /// Canonical platform name.
    pub name: String,
    /// Plugin that owns it, empty for a core or pending platform.
    pub plugin_name: String,
}

/// Deterministically merged platform inventory.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlatformInventoryBuilder {
    entries: BTreeMap<String, String>,
}

impl PlatformInventoryBuilder {
    /// Record a pending core platform, retaining any later loaded ownership.
    pub fn pending(&mut self, name: &str) {
        self.entries.entry(name.to_owned()).or_default();
    }

    /// Record a loaded platform and its owner.
    pub fn loaded(&mut self, name: &str, plugin_name: &str) {
        self.entries.insert(name.to_owned(), plugin_name.to_owned());
    }

    /// Record a deferred plugin declaration without importing or invoking it.
    pub fn deferred(&mut self, pending_names: &BTreeSet<String>, name: &str, plugin_name: &str) {
        if pending_names.contains(name) {
            self.entries.insert(name.to_owned(), plugin_name.to_owned());
        }
    }

    /// Sorted point-in-time inventory; listing grants no invocation rights.
    pub fn build(self) -> Vec<RegisteredPlatform> {
        self.entries
            .into_iter()
            .map(|(name, plugin_name)| RegisteredPlatform { name, plugin_name })
            .collect()
    }
}

/// Copyable command prefix for one serving profile.
pub fn cli_prefix(profile: &str, active_profile: &str) -> HermesResult<String> {
    fn validate(value: &str) -> bool {
        let mut characters = value.chars();
        characters.next().is_some_and(|first| {
            (first.is_ascii_alphabetic() || first == '_')
                && characters.all(|character| {
                    character.is_ascii_alphanumeric() || matches!(character, '_' | '-')
                })
        })
    }
    if !validate(profile) || !validate(active_profile) {
        return Err(HermesError::Validation("invalid profile name".to_owned()));
    }
    if profile == active_profile && profile == "default" {
        return Ok("hermes".to_owned());
    }
    Ok(format!("hermes -p {profile}"))
}

/// Set a plugin database's SQLite journal mode and return the actual mode.
///
/// WAL is attempted first by default. If the build or filesystem cannot enable
/// it, the function falls back to `DELETE`; every error is bounded and path-free.
pub fn configure_sqlite(
    connection: &rusqlite::Connection,
    prefer_wal: bool,
) -> HermesResult<String> {
    if prefer_wal {
        match connection.query_row("PRAGMA journal_mode=WAL", [], |row| row.get::<_, String>(0)) {
            Ok(mode) if mode.eq_ignore_ascii_case("wal") => return Ok(mode.to_ascii_lowercase()),
            _ => {}
        }
    }
    connection
        .query_row("PRAGMA journal_mode=DELETE", [], |row| {
            row.get::<_, String>(0)
        })
        .map(|mode| mode.to_ascii_lowercase())
        .map_err(|_| HermesError::Storage("SQLite journal mode could not be configured".to_owned()))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn reader(sessions: Vec<StoredSession>) -> SessionReader {
        SessionReader::new(Arc::new(InMemorySessionStore::new(sessions)))
    }

    fn at(session: &mut StoredSession, message: StoredMessage) {
        session.info.message_count += 1;
        session.messages.push(message);
    }

    #[test]
    fn listing_filters_and_collapses_lineages_without_losing_tip_parent() {
        let mut root = StoredSession::new("root", "telegram", 1.0);
        root.info.title = "old".to_owned();
        let mut tip = StoredSession::new("tip", "telegram", 2.0);
        tip.info.last_active = Some(8.0);
        tip.info.parent_session_id = Some("root".to_owned());
        tip.info.title = "new".to_owned();
        tip.relation = SessionRelation::Compression;
        let mut tool_root = StoredSession::new("tool-root", "tool", 3.0);
        tool_root.end_reason = Some("compression".to_owned());
        let mut tool_tip = StoredSession::new("tool-tip", "tool", 4.0);
        tool_tip.info.parent_session_id = Some("tool-root".to_owned());
        tool_tip.relation = SessionRelation::ToolCompression;
        let mut delegated = StoredSession::new("child", "telegram", 5.0);
        delegated.relation = SessionRelation::Delegate;
        let mut archived = StoredSession::new("archived", "telegram", 6.0);
        archived.archived = true;
        let sessions = vec![root, tip, tool_root, tool_tip, delegated, archived];
        let reader = reader(sessions);
        assert_eq!(
            reader
                .list(&SessionListQuery::default())
                .unwrap()
                .iter()
                .map(|row| row.session_id.as_str())
                .collect::<Vec<_>>(),
            vec!["tip"]
        );
        let query = SessionListQuery {
            include_internal: true,
            ..SessionListQuery::default()
        };
        assert_eq!(
            reader.lineage("tool-tip").unwrap(),
            vec!["tool-root", "tool-tip"]
        );
        assert_eq!(reader.list(&query).unwrap().len(), 3);
        let empty = SessionListQuery {
            sources: Some(BTreeSet::new()),
            ..query.clone()
        };
        assert_eq!(reader.list(&empty).unwrap(), Vec::new());
        assert_eq!(
            reader.get("archived").unwrap().unwrap().session_id,
            "archived"
        );
        assert!(
            reader
                .list(&SessionListQuery {
                    sources: Some(BTreeSet::from(["telegram".to_owned()])),
                    include_archived: true,
                    ..query
                })
                .unwrap()
                .iter()
                .any(|row| row.session_id == "archived")
        );
    }

    #[test]
    fn transcript_offsets_views_and_last_messages_use_distinct_projection() {
        let mut session = StoredSession::new("s", "telegram", 1.0);
        at(&mut session, StoredMessage::text(1, "user", "first"));
        let mut hidden = StoredMessage::text(2, "user", "hidden");
        hidden.display_kind = MessageDisplayKind::Hidden;
        at(&mut session, hidden);
        let mut steering = StoredMessage::text(3, "user", "internal steering instructions");
        steering.display_kind = MessageDisplayKind::Steering;
        steering.steered_text = Some("as typed".to_owned());
        steering.active = false;
        at(&mut session, steering);
        let mut skill = StoredMessage::text(4, "user", "expanded skill body");
        skill.display_kind = MessageDisplayKind::SkillInvocation;
        skill.skill_invocation = Some("/work fix it".to_owned());
        at(&mut session, skill);
        at(&mut session, StoredMessage::text(5, "assistant", ""));
        let reader = reader(vec![session]);
        let transcript = reader
            .transcript("s", None, 0, TranscriptView::Display)
            .unwrap();
        assert_eq!(transcript.len(), 5);
        assert_eq!(transcript[1].text, "hidden");
        let active = reader
            .transcript("s", None, 0, TranscriptView::Active)
            .unwrap();
        assert_eq!(active.len(), 4);
        let page = reader
            .transcript("s", Some(1), 1, TranscriptView::Display)
            .unwrap();
        assert_eq!(page[0].message_id.as_deref(), Some("4"));
        let last = reader.last_messages(&["s".to_owned()], None).unwrap();
        assert_eq!(last.get("s").unwrap().text, "/work fix it");
        assert!(!last.get("s").unwrap().text.contains("internal"));
    }

    #[test]
    fn last_messages_falls_back_to_an_earlier_compressed_segment() {
        let mut root = StoredSession::new("root", "telegram", 1.0);
        at(
            &mut root,
            StoredMessage::text(1, "user", "earlier question"),
        );
        root.end_reason = Some("compression".to_owned());
        let mut tip = StoredSession::new("tip", "telegram", 2.0);
        tip.info.parent_session_id = Some("root".to_owned());
        tip.relation = SessionRelation::Compression;
        let mut summary = StoredMessage::text(2, "assistant", "compaction internals");
        summary.display_kind = MessageDisplayKind::CompactionSummary;
        at(&mut tip, summary);
        let reader = reader(vec![root, tip]);
        assert_eq!(
            reader
                .last_messages(&["tip".to_owned()], None)
                .unwrap()
                .get("tip")
                .unwrap()
                .text,
            "earlier question"
        );
    }

    #[test]
    fn last_messages_skips_notices_textless_assistant_and_preserves_cards() {
        let mut session = StoredSession::new("s", "telegram", 1.0);
        let mut notice = StoredMessage::text(1, "user", "[System: internal]");
        notice.display_kind = MessageDisplayKind::Notice;
        at(&mut session, notice);
        at(&mut session, StoredMessage::text(2, "assistant", ""));
        let mut generic = StoredMessage::text(3, "tool", "very long output");
        generic.tool_output_kind = ToolOutputKind::Generic;
        at(&mut session, generic);
        let mut card = StoredMessage::text(4, "tool", "whole patch");
        card.tool_output_kind = ToolOutputKind::Card;
        at(&mut session, card);
        let reader = reader(vec![session]);
        let ids = ["s".to_owned()];
        let user_only = BTreeSet::from(["user".to_owned()]);
        assert_eq!(
            reader.last_messages(&ids, Some(&user_only)).unwrap(),
            BTreeMap::new()
        );
        let no_tools = BTreeSet::from(["assistant".to_owned()]);
        assert_eq!(
            reader.last_messages(&ids, Some(&no_tools)).unwrap(),
            BTreeMap::new()
        );
        assert_eq!(
            reader
                .last_messages(&ids, None)
                .unwrap()
                .get("s")
                .unwrap()
                .text,
            "whole patch"
        );
        let roles = BTreeSet::from(["tool".to_owned()]);
        assert_eq!(
            reader
                .last_messages(&ids, Some(&roles))
                .unwrap()
                .get("s")
                .unwrap()
                .text,
            "whole patch"
        );
    }

    #[test]
    fn tool_rotation_lineage_is_one_oldest_first_chain() {
        let mut first = StoredSession::new("a", "tool", 1.0);
        first.end_reason = Some("compression".to_owned());
        let mut second = StoredSession::new("b", "tool", 2.0);
        second.info.parent_session_id = Some("a".to_owned());
        second.relation = SessionRelation::ToolCompression;
        second.end_reason = Some("compression".to_owned());
        let mut third = StoredSession::new("c", "tool", 3.0);
        third.info.parent_session_id = Some("b".to_owned());
        third.relation = SessionRelation::ToolCompression;
        let mut branch = StoredSession::new("branch", "tool", 4.0);
        branch.info.parent_session_id = Some("a".to_owned());
        branch.relation = SessionRelation::Branch;
        let reader = reader(vec![third, first, second, branch]);
        assert_eq!(reader.lineage("c").unwrap(), vec!["a", "b", "c"]);
        assert_eq!(reader.lineage("unknown").unwrap(), Vec::<String>::new());
    }

    #[test]
    fn store_errors_are_fail_closed_and_path_free() {
        let reader = SessionReader::new(Arc::new(InMemorySessionStore::unavailable(
            "/private/profile/state.db permission denied",
        )));
        let error = reader.list(&SessionListQuery::default()).unwrap_err();
        assert!(!error.to_string().contains("/private"));
        assert!(!error.to_string().contains("permission"));
        assert!(reader.last_messages(&["a".to_owned()], None).is_err());
    }

    #[test]
    fn turn_facts_inventory_prefix_and_sqlite_are_core_independent() {
        let facts = TurnFacts {
            delegated_subprocess: true,
            ..TurnFacts::default()
        };
        assert!(!facts.in_delegated_child(false));
        assert!(facts.in_delegated_child(true));
        let mut inventory = PlatformInventoryBuilder::default();
        inventory.pending("zeta");
        inventory.pending("alpha");
        inventory.deferred(&BTreeSet::from(["zeta".to_owned()]), "zeta", "kit");
        inventory.loaded("alpha", "core");
        inventory.deferred(&BTreeSet::new(), "ignored", "kit");
        assert_eq!(
            inventory
                .build()
                .iter()
                .map(|row| row.name.as_str())
                .collect::<Vec<_>>(),
            vec!["alpha", "zeta"]
        );
        assert_eq!(cli_prefix("default", "default").unwrap(), "hermes");
        assert_eq!(cli_prefix("default", "work").unwrap(), "hermes -p default");
        assert_eq!(cli_prefix("work", "default").unwrap(), "hermes -p work");
        let connection = rusqlite::Connection::open_in_memory().unwrap();
        assert_ne!(configure_sqlite(&connection, true).unwrap(), "");
        assert_eq!(CURATED_MEMORY_DELIMITER, "\n§\n");
    }

    #[test]
    fn withheld_and_skill_rows_never_leak_raw_text_in_any_role() {
        for role in ["user", "assistant", "system", "developer"] {
            let mut withheld = StoredMessage::text(1, role, "hidden model input");
            withheld.display_kind = MessageDisplayKind::WithheldPrompt;
            assert_eq!(withheld.shown(), None);
            withheld.withheld_text = Some("typed by the user".to_owned());
            assert_eq!(
                withheld.shown().map(|row| row.text),
                Some("typed by the user".to_owned())
            );

            let mut skill = StoredMessage::text(2, role, "expanded skill body");
            skill.display_kind = MessageDisplayKind::SkillInvocation;
            assert_eq!(skill.shown(), None);
            skill.skill_invocation = Some("/work fix it".to_owned());
            assert_eq!(
                skill.shown().map(|row| row.text),
                Some("/work fix it".to_owned())
            );

            let notice = StoredMessage::text(3, role, "[System: internal notice]");
            assert_eq!(notice.shown(), None);
            for suppressed in [
                "[system: quiet]",
                "  [SYSTEM: quiet]",
                "\t[sYsTeM: quiet]",
                "\n[system: quiet]",
            ] {
                let bypass = StoredMessage::text(4, role, suppressed);
                assert_eq!(bypass.shown(), None);
            }
        }
    }

    #[test]
    fn last_messages_hides_withheld_assistant_rows_without_fallback() {
        let mut session = StoredSession::new("s", "telegram", 1.0);
        at(&mut session, StoredMessage::text(1, "user", "question"));
        let mut withheld = StoredMessage::text(2, "assistant", "hidden model input");
        withheld.display_kind = MessageDisplayKind::WithheldPrompt;
        at(&mut session, withheld);
        let reader = reader(vec![session]);
        let last = reader.last_messages(&["s".to_owned()], None).unwrap();
        assert_eq!(last.get("s").unwrap().text, "question");
    }
}
