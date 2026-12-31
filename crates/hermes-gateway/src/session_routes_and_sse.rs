//! Local session listing, typed command admission, route reload, and proxy streaming.
//!
//! This module ports the behavioral contracts around local gateway sessions:
//! a stored picker lists open rows only when this gateway retired the chat from
//! memory, route-moving slash commands are refused where the turn resolves
//! them, destructive confirmations are answered only by the next submit,
//! edited profile routes apply without a restart, MCP refreshes preserve
//! built-in toolsets, proxy SSE streams decode UTF-8 incrementally, ACP Stop
//! reaches automation turns, local auth failures explain how to sign in, and
//! profile identity purges skip a tombstoned profile store.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

/// Maximum buffered characters in one proxy SSE line before failing closed.
pub const MAX_PROXY_SSE_BUFFER_CHARS: usize = 1_000_000;

/// Directory holding profile tombstones next to the `profiles` directory.
pub const DELETED_PROFILES_DIR: &str = ".deleted";

/// One actor reading the stored session listing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionActor {
    /// Profile the actor is authenticated against.
    pub profile_id: String,
    /// Principal subject of the actor.
    pub subject: String,
    /// Whether the actor holds the `session:read` capability.
    pub can_read: bool,
    /// Whether the actor holds the `session:operator` capability.
    pub is_operator: bool,
}

/// Restorable local session receipt read from durable storage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestorableReceipt {
    /// Principal that originally owned the local session.
    pub principal_id: String,
}

/// Stored row fields that decide whether the stored picker may offer a chat.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListingRow {
    /// End stamp; `None` means the row is still open.
    pub ended_at: Option<u64>,
    /// Whether the chat is hidden in the picker.
    pub hidden: bool,
    /// Whether the chat is archived.
    pub archived: bool,
    /// Whether the chat is an internal worker chat.
    pub internal: bool,
}

/// Durable reads used by one stored-listing decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredRead {
    /// Restorable receipt, when one exists.
    pub receipt: Option<RestorableReceipt>,
    /// Session id the receipt points at.
    pub receipt_session_id: Option<String>,
    /// Stored row, when present.
    pub row: Option<ListingRow>,
    /// Whether a live admission still holds the session.
    pub has_pending_admission: bool,
}

/// Live gateway authority state relevant to the stored listing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListingAuthority {
    /// Profile the authority serves.
    pub profile_id: String,
    /// Local chats this gateway retired from memory with a row that may stay open.
    pub retired_local: BTreeSet<String>,
}

/// Judge one stored read with an already captured retired-here flag.
pub fn evaluate_stored_listing(
    profile_id: &str,
    actor: &SessionActor,
    owner: &str,
    retired_here: bool,
    read: &StoredRead,
) -> bool {
    if actor.profile_id != profile_id || !actor.can_read {
        return false;
    }
    let Some(receipt) = &read.receipt else {
        return false;
    };
    let same_owner = receipt.principal_id == actor.subject;
    if !same_owner && !actor.is_operator {
        return false;
    }
    if read.row.is_none() || read.receipt_session_id.as_deref() != Some(owner) {
        return false;
    }
    let open_retired = read
        .row
        .as_ref()
        .is_some_and(|row| row.ended_at.is_some() || retired_here);
    open_retired && !read.has_pending_admission
}

/// Decide whether an open or ended local row belongs in the stored picker.
///
/// The retired-here flag is captured before `read` runs so a chat resumed by
/// another client during the durable read remains in this reply.
pub fn stored_closed(
    authority: &ListingAuthority,
    actor: &SessionActor,
    owner: &str,
    read: impl FnOnce() -> StoredRead,
) -> bool {
    let retired_here = authority.retired_local.contains(owner);
    let snapshot = read();
    evaluate_stored_listing(&authority.profile_id, actor, owner, retired_here, &snapshot)
}

/// Whether a stored chat is offered as a resumable local session.
///
/// Live sessions with a viewer never reach the stored feed, and hidden,
/// archived, or internal rows are excluded.
pub fn closed_local_session(
    authority: &ListingAuthority,
    actor: &SessionActor,
    owner: &str,
    has_live_viewer: bool,
    read: impl FnOnce() -> StoredRead,
) -> bool {
    if has_live_viewer {
        return false;
    }
    let retired_here = authority.retired_local.contains(owner);
    let snapshot = read();
    let visible = snapshot
        .row
        .as_ref()
        .is_some_and(|row| !row.hidden && !row.archived && !row.internal);
    visible && evaluate_stored_listing(&authority.profile_id, actor, owner, retired_here, &snapshot)
}

/// Source platform class for typed slash commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandPlatform {
    /// A local terminal or desktop session.
    Local,
    /// Any messaging platform.
    Messaging,
}

/// Canonical slash command names resolved from aliases and quick commands.
pub fn resolve_canonical_command(
    raw: &str,
    quick_aliases: &BTreeMap<String, String>,
) -> Option<String> {
    let mut current = raw.trim().to_owned();
    for _ in 0..8 {
        let command_line = current
            .lines()
            .find(|line| line.trim_start().starts_with('/'))?;
        let trimmed = command_line.trim_start();
        let body = trimmed.strip_prefix('/')?;
        let token = body.split_whitespace().next()?.trim();
        if token.is_empty() {
            return None;
        }
        let base = token
            .split('@')
            .next()
            .unwrap_or(token)
            .to_ascii_lowercase();
        if let Some(target) = quick_aliases.get(&base) {
            let target = target.trim();
            if target == trimmed {
                return None;
            }
            target.clone_into(&mut current);
            continue;
        }
        return match base.as_str() {
            "new" | "reset" => Some("new".to_owned()),
            "branch" | "fork" => Some("branch".to_owned()),
            other => Some(other.to_owned()),
        };
    }
    None
}

/// Refusal detail when a route-moving command runs inside a local admission.
pub fn local_admission_refusal(
    canonical: &str,
    platform: CommandPlatform,
    executing_admission: bool,
) -> Option<&'static str> {
    if !executing_admission || platform != CommandPlatform::Local {
        return None;
    }
    match canonical {
        "new" => Some("Start a new conversation with `session.mutate` (operation `reset`)."),
        "branch" => Some("Branch the conversation with `session.mutate` (operation `branch`)."),
        _ => None,
    }
}

/// The answer a local submit gave to a pending destructive confirmation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfirmAnswer {
    /// Approve this invocation once.
    Approve,
    /// Approve this command for the remainder of the session.
    Always,
    /// Cancel the pending command.
    Cancel,
}

/// Outcome of trying to answer a pending local destructive confirmation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalConfirmOutcome {
    /// No destructive confirmation was pending.
    NoPending,
    /// The submit answered the pending confirmation.
    Answered(ConfirmAnswer),
    /// The pending confirmation was dropped because this turn did not answer it.
    Dropped,
}

/// Parse an approval, always, or cancel reply with or without a leading slash.
pub fn parse_confirm_answer(text: &str) -> Option<ConfirmAnswer> {
    let normalized = text.trim().trim_start_matches('/').to_ascii_lowercase();
    match normalized.as_str() {
        "approve" => Some(ConfirmAnswer::Approve),
        "always" => Some(ConfirmAnswer::Always),
        "cancel" => Some(ConfirmAnswer::Cancel),
        _ => None,
    }
}

/// Answer a pending local slash-confirm only from the submit sent after it.
pub fn local_confirm_reply(
    pending_created_at_ms: Option<u64>,
    submitted_at_ms: u64,
    allow_gateway_control: bool,
    fifo_only: bool,
    text: &str,
) -> LocalConfirmOutcome {
    let Some(created_at) = pending_created_at_ms else {
        return LocalConfirmOutcome::NoPending;
    };
    if submitted_at_ms > created_at
        && allow_gateway_control
        && !fifo_only
        && let Some(answer) = parse_confirm_answer(text)
    {
        return LocalConfirmOutcome::Answered(answer);
    }
    LocalConfirmOutcome::Dropped
}

/// Whether an internal event must drop a local chat's pending confirmation.
pub fn internal_event_drops_local_confirm(
    platform: CommandPlatform,
    executing_admission: bool,
) -> bool {
    platform == CommandPlatform::Local && executing_admission
}

/// One gateway profile route parsed from `gateway.profile_routes`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileRoute {
    /// Human-readable route name.
    pub name: String,
    /// Platform name, such as `telegram` or `webhook`.
    pub platform: String,
    /// Profile that serves matching inbound traffic.
    pub profile: String,
    /// Whether the route is enabled.
    pub enabled: bool,
    /// Optional user id matcher.
    pub user_id: Option<String>,
    /// Optional chat id matcher.
    pub chat_id: Option<String>,
    /// Optional thread id matcher.
    pub thread_id: Option<String>,
    /// Optional guild id matcher.
    pub guild_id: Option<String>,
    /// Optional parent chat id matcher.
    pub parent_chat_id: Option<String>,
}

impl ProfileRoute {
    /// Whether this route accepts one inbound message context.
    ///
    /// Every discriminator the route declares is checked conjunctively: a
    /// declared `user_id`, `guild_id`, `thread_id`, or `parent_chat_id` must
    /// equal the inbound value, and a declared `chat_id` matches either the
    /// inbound chat or the inbound parent chat for thread and forum posts.
    /// Routes with guild, thread, or parent discriminators therefore fail
    /// closed when that context is missing instead of crossing profiles.
    pub fn matches(
        &self,
        platform: &str,
        user_id: Option<&str>,
        chat_id: Option<&str>,
        guild_id: Option<&str>,
        thread_id: Option<&str>,
        parent_chat_id: Option<&str>,
    ) -> bool {
        if !self.enabled || !self.platform.eq_ignore_ascii_case(platform) {
            return false;
        }
        if let Some(expected) = self.user_id.as_deref()
            && (expected.trim().is_empty() || user_id != Some(expected))
        {
            return false;
        }
        if let Some(expected) = self.thread_id.as_deref()
            && thread_id != Some(expected)
        {
            return false;
        }
        if let Some(expected) = self.chat_id.as_deref()
            && chat_id != Some(expected)
            && parent_chat_id != Some(expected)
        {
            return false;
        }
        if let Some(expected) = self.guild_id.as_deref()
            && guild_id != Some(expected)
        {
            return false;
        }
        if let Some(expected) = self.parent_chat_id.as_deref()
            && parent_chat_id != Some(expected)
        {
            return false;
        }
        true
    }

    /// Render the route as the set fields recorded in `gateway_state.json`.
    pub fn to_row(&self) -> Value {
        let mut row = Map::new();
        row.insert("name".to_owned(), Value::String(self.name.clone()));
        row.insert("platform".to_owned(), Value::String(self.platform.clone()));
        row.insert("profile".to_owned(), Value::String(self.profile.clone()));
        row.insert("enabled".to_owned(), Value::Bool(self.enabled));
        for (key, value) in [
            ("user_id", self.user_id.as_deref()),
            ("chat_id", self.chat_id.as_deref()),
            ("thread_id", self.thread_id.as_deref()),
            ("guild_id", self.guild_id.as_deref()),
            ("parent_chat_id", self.parent_chat_id.as_deref()),
        ] {
            if let Some(text) = value {
                row.insert(key.to_owned(), Value::String(text.to_owned()));
            }
        }
        Value::Object(row)
    }
}

/// Route rows recorded in `gateway_state.json`, only set fields per route.
pub fn profile_route_rows(routes: &[ProfileRoute]) -> Vec<Value> {
    routes.iter().map(ProfileRoute::to_row).collect()
}

/// Publish a fresh route table, keeping the last good table when unreadable.
///
/// Returns `true` only when the table actually changed. `None` represents a
/// `config.yaml` that could not be parsed and leaves the current table intact.
pub fn publish_profile_routes(
    current: &mut Vec<ProfileRoute>,
    fresh: Option<Vec<ProfileRoute>>,
) -> bool {
    let Some(new_routes) = fresh else {
        return false;
    };
    if *current == new_routes {
        return false;
    }
    *current = new_routes;
    true
}

/// Inbound identifiers available for matching one profile route.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RouteMatchContext<'a> {
    /// Inbound sender user id, when supplied by the platform.
    pub user_id: Option<&'a str>,
    /// Inbound chat id.
    pub chat_id: Option<&'a str>,
    /// Inbound guild or workspace id, when supplied by the platform.
    pub guild_id: Option<&'a str>,
    /// Inbound thread or topic id, when the message is in a thread.
    pub thread_id: Option<&'a str>,
    /// Inbound parent chat id for thread or forum-post messages.
    pub parent_chat_id: Option<&'a str>,
}

/// Resolve an inbound message context to a route's profile from the live table.
pub fn matched_profile_with_context<'a>(
    routes: &'a [ProfileRoute],
    platform: &str,
    context: &RouteMatchContext<'_>,
) -> Option<&'a str> {
    routes
        .iter()
        .find(|route| {
            route.matches(
                platform,
                context.user_id,
                context.chat_id,
                context.guild_id,
                context.thread_id,
                context.parent_chat_id,
            )
        })
        .map(|route| route.profile.as_str())
}

/// Resolve an inbound message to a route's profile from the live route table.
pub fn matched_profile<'a>(
    routes: &'a [ProfileRoute],
    platform: &str,
    user_id: Option<&str>,
    chat_id: Option<&str>,
) -> Option<&'a str> {
    let context = RouteMatchContext {
        user_id,
        chat_id,
        ..RouteMatchContext::default()
    };
    matched_profile_with_context(routes, platform, &context)
}

/// The server key a toolset name belongs to, mirroring `_server_name`.
pub fn mcp_server_name<'a>(servers: &BTreeSet<String>, name: &'a str) -> &'a str {
    if name.starts_with("mcp-") && !servers.contains(name) {
        &name[4..]
    } else {
        name
    }
}

/// Toolset names owned by the given MCP server keys and safe to drop.
///
/// Built-in or plugin toolsets that share a server key are protected: a
/// disabled `mcp_servers.memory` entry must not remove the built-in `memory`
/// toolset, while the server's own `mcp-memory` registration still leaves.
pub fn server_toolsets(
    names: &BTreeSet<String>,
    kept: &BTreeSet<String>,
    protected: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut owned = BTreeSet::new();
    for name in names {
        if !protected.contains(name) {
            owned.insert(name.clone());
        }
    }
    for name in names.intersection(protected) {
        if kept.contains(name) {
            continue;
        }
        let alias = format!("mcp-{name}");
        if mcp_server_name(names, &alias) == name.as_str() && !protected.contains(&alias) {
            owned.insert(alias);
        }
    }
    owned
}

/// Refresh a session's toolsets after reading the profile's MCP server map.
pub fn refresh_mcp_toolsets(
    toolsets: &BTreeSet<String>,
    server_names: &BTreeSet<String>,
    kept: &BTreeSet<String>,
    protected: &BTreeSet<String>,
) -> BTreeSet<String> {
    let drop = server_toolsets(server_names, kept, protected);
    let mut refreshed: BTreeSet<String> = toolsets
        .iter()
        .filter(|name| !drop.contains(*name))
        .cloned()
        .collect();
    refreshed.extend(kept.iter().cloned());
    refreshed
}

/// Incremental UTF-8 decoder that carries split multi-byte sequences across chunks.
#[derive(Debug, Default)]
pub struct IncrementalUtf8Decoder {
    pending: Vec<u8>,
}

impl IncrementalUtf8Decoder {
    /// Construct an empty decoder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Decode one network chunk, replacing invalid bytes with U+FFFD.
    ///
    /// The `final_chunk` flag flushes any incomplete sequence at EOF as a
    /// replacement character instead of dropping it.
    pub fn decode(&mut self, chunk: &[u8], final_chunk: bool) -> String {
        self.pending.extend_from_slice(chunk);
        let mut output = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    output.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(error) => {
                    let valid_up_to = error.valid_up_to();
                    if valid_up_to > 0
                        && let Ok(valid) = std::str::from_utf8(&self.pending[..valid_up_to])
                    {
                        output.push_str(valid);
                    }
                    if let Some(invalid_len) = error.error_len() {
                        output.push('\u{FFFD}');
                        let remove = valid_up_to.saturating_add(invalid_len);
                        if remove == 0 {
                            break;
                        }
                        let remove = remove.min(self.pending.len());
                        self.pending.drain(..remove);
                    } else {
                        if valid_up_to > 0 {
                            self.pending.drain(..valid_up_to);
                        }
                        if final_chunk {
                            let remaining = std::mem::take(&mut self.pending);
                            output.push_str(&String::from_utf8_lossy(&remaining));
                        }
                        break;
                    }
                }
            }
        }
        output
    }

    /// Flush the decoder at EOF.
    pub fn finish(&mut self) -> String {
        self.decode(&[], true)
    }
}

/// Error returned when a proxy SSE stream exceeds its line buffer bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SseBufferError {
    /// The unterminated line exceeded [`MAX_PROXY_SSE_BUFFER_CHARS`].
    BufferLimitExceeded,
}

/// Incremental SSE byte-stream decoder with line buffering and EOF flush.
#[derive(Debug, Default)]
pub struct ProxySseReader {
    decoder: IncrementalUtf8Decoder,
    buffer: String,
    buffer_chars: usize,
    scan_offset: usize,
}

impl ProxySseReader {
    /// Construct an empty proxy SSE reader.
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one network chunk and return every completed line.
    pub fn push_chunk(&mut self, chunk: &[u8]) -> Result<Vec<String>, SseBufferError> {
        let decoded = self.decoder.decode(chunk, false);
        self.buffer_chars = self.buffer_chars.saturating_add(decoded.chars().count());
        self.buffer.push_str(&decoded);
        let lines = self.drain_lines();
        if self.buffer_chars > MAX_PROXY_SSE_BUFFER_CHARS {
            return Err(SseBufferError::BufferLimitExceeded);
        }
        Ok(lines)
    }

    /// Flush held UTF-8 bytes and the residual unterminated frame at EOF.
    pub fn finish(mut self) -> Result<Vec<String>, SseBufferError> {
        let tail = self.decoder.finish();
        self.buffer_chars = self.buffer_chars.saturating_add(tail.chars().count());
        self.buffer.push_str(&tail);
        let mut lines = self.drain_lines();
        if !self.buffer.is_empty() {
            if self.buffer_chars > MAX_PROXY_SSE_BUFFER_CHARS {
                return Err(SseBufferError::BufferLimitExceeded);
            }
            self.buffer_chars = 0;
            self.scan_offset = 0;
            lines.push(std::mem::take(&mut self.buffer));
        }
        Ok(lines)
    }

    fn drain_lines(&mut self) -> Vec<String> {
        let mut lines = Vec::new();
        let mut consumed_bytes = 0_usize;
        let mut consumed_chars = 0_usize;
        let scan_start = self.scan_offset.min(self.buffer.len());
        if let Some(tail) = self.buffer.get(scan_start..) {
            for (relative_index, character) in tail.char_indices() {
                if character == '\n' {
                    let byte_index = scan_start + relative_index;
                    let line_start = consumed_bytes;
                    let line = self.buffer[line_start..byte_index]
                        .trim_end_matches('\r')
                        .to_owned();
                    lines.push(line);
                    consumed_bytes = byte_index + 1;
                    consumed_chars += self.buffer[line_start..consumed_bytes].chars().count();
                }
            }
        }
        self.scan_offset = self.buffer.len();
        if consumed_bytes > 0 {
            self.buffer.drain(..consumed_bytes);
            self.buffer_chars = self.buffer_chars.saturating_sub(consumed_chars);
            self.scan_offset = self.scan_offset.saturating_sub(consumed_bytes);
        }
        lines
    }
}

/// Status of one pending session admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmissionStatus {
    /// Waiting behind the running turn.
    Queued,
    /// Currently executing.
    Started,
}

/// One pending admission row from `session.info`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingAdmission {
    /// Admission identifier.
    pub admission_id: String,
    /// Current admission status.
    pub status: AdmissionStatus,
    /// Whether the gateway started this admission itself.
    pub automation: bool,
}

/// Running automation admissions that ACP Stop may cancel.
///
/// Returns the running admissions only when every started row is marked
/// automation; one person's input in the same execution makes the turn theirs.
pub fn automation_admissions(pending: &[PendingAdmission]) -> Vec<String> {
    let running: Vec<&PendingAdmission> = pending
        .iter()
        .filter(|row| row.status == AdmissionStatus::Started)
        .collect();
    if running.is_empty() || !running.iter().all(|row| row.automation) {
        return Vec::new();
    }
    running
        .into_iter()
        .map(|row| row.admission_id.clone())
        .collect()
}

/// Build the deduplicated admission cancel batch for an ACP session.
pub fn cancel_ids_for_session(
    owned: &[String],
    extra: Option<&str>,
    pending: &[PendingAdmission],
) -> Vec<String> {
    let mut ids: Vec<String> = owned.to_vec();
    if let Some(extra_id) = extra
        && !ids.iter().any(|id| id == extra_id)
    {
        ids.push(extra_id.to_owned());
    }
    for id in automation_admissions(pending) {
        if !ids.iter().any(|existing| existing == &id) {
            ids.push(id);
        }
    }
    ids
}

/// Platform class for a turn resolution failure reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolutionPlatform {
    /// Local terminal or `hermes -z` turn.
    Local,
    /// Messaging or remote platform reply.
    Messaging,
}

/// One link in a resolution error cause chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CauseLink {
    /// Whether this link is an authentication error.
    pub is_auth: bool,
    /// Whether the authentication error requires a fresh sign-in.
    pub relogin_required: bool,
    /// Human-readable error sentence.
    pub message: String,
}

/// Resolution failure reply text and retry classification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolutionReply {
    /// User-visible warning text.
    pub text: String,
    /// Stable failure reason code.
    pub reason: &'static str,
    /// Whether a retry can succeed without fixing the cause.
    pub retryable: bool,
}

/// Format a relogin auth error with the command that restores the sign-in.
pub fn format_auth_error(link: &CauseLink) -> String {
    let base = link.message.trim_end();
    if base.contains("hermes model") {
        base.to_owned()
    } else {
        format!("{base} Run `hermes model` to re-authenticate.")
    }
}

/// Build the failure reply for a session resolution error.
///
/// Local turns format the first relogin-required auth link in the cause chain
/// so a missing Nous login names the re-login command instead of only the bare
/// sentence. Messaging replies remain unchanged.
pub fn resolution_failure_reply(
    primary: &str,
    causes: &[CauseLink],
    platform: ResolutionPlatform,
) -> ResolutionReply {
    if platform == ResolutionPlatform::Local
        && let Some(link) = causes
            .iter()
            .find(|link| link.is_auth && link.relogin_required)
    {
        let formatted = format_auth_error(link);
        return ResolutionReply {
            text: format!("\u{26A0}\u{FE0F} {formatted}"),
            reason: "auth_permanent",
            retryable: false,
        };
    }
    ResolutionReply {
        text: format!("\u{26A0}\u{FE0F} {primary}"),
        reason: "auth_permanent",
        retryable: false,
    }
}

/// Whether a profile name is a safe single path component.
pub fn is_safe_profile_name(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_alphanumeric() {
        return false;
    }
    name.len() <= 64
        && chars
            .all(|character| character.is_ascii_alphanumeric() || matches!(character, '_' | '-'))
}

/// Whether `child` lies inside `root` by whole path-component boundary.
pub fn path_is_within(child: &Path, root: &Path) -> bool {
    child != root && child.starts_with(root)
}

/// Tombstone marker path for a safely named profile.
pub fn profile_tombstone_path(root_home: &Path, profile_name: &str) -> Option<PathBuf> {
    if !is_safe_profile_name(profile_name) {
        return None;
    }
    let marker = root_home
        .join("profiles")
        .join(DELETED_PROFILES_DIR)
        .join(profile_name);
    path_is_within(&marker, root_home).then_some(marker)
}

/// Durable stores a deleted profile's identity purge must settle.
///
/// The root store always participates. The profile's own store is skipped when
/// its home is tombstoned, because the delete removes that directory and the
/// resurrection guard refuses reopening it. Unsafe profile names fail closed to
/// the root store alone.
pub fn purge_identity_scopes(
    root_home: &Path,
    profile_name: &str,
    tombstone_present: bool,
) -> Vec<PathBuf> {
    let mut scopes = vec![root_home.to_path_buf()];
    if !is_safe_profile_name(profile_name) {
        return scopes;
    }
    let profile_home = root_home.join("profiles").join(profile_name);
    let tombstoned = tombstone_present
        && profile_tombstone_path(root_home, profile_name)
            .as_ref()
            .is_some_and(|marker| path_is_within(marker, root_home));
    if !tombstoned && path_is_within(&profile_home, root_home) {
        scopes.push(profile_home);
    }
    scopes
}

/// Most chats one profile keeps in its Library items cache.
pub const MAX_LIBRARY_ITEMS_ENTRIES: usize = 500;

/// Age a Library items `.tmp` leftover must reach before a prune sweeps it.
const LIBRARY_ITEMS_TMP_SWEEP_AGE: Duration = Duration::from_secs(60);

/// Most items one chat's Library entry may hold.
pub const MAX_LIBRARY_ITEMS: usize = 400;

/// Most Unicode scalar values accepted for one Library item value or label.
pub const MAX_LIBRARY_ITEM_VALUE_CHARS: usize = 2_048;

/// Most bytes accepted for one cached Library entry file.
pub const MAX_LIBRARY_ITEMS_ENTRY_BYTES: usize = 4 * 1024 * 1024;

/// Most Unicode scalar values accepted for a Library entry's transcript revision.
pub const MAX_LIBRARY_ITEMS_REVISION_CHARS: usize = 128;

/// Kind of one extracted Library item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LibraryItemKind {
    /// An image the agent produced or received.
    Image,
    /// A file the agent produced or received.
    File,
    /// A link the agent cited.
    Link,
}

/// One item a client extracted from a transcript.
///
/// The entry holds item metadata only, never message text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LibraryItem {
    /// Item kind.
    pub kind: LibraryItemKind,
    /// Stable item value (a path, URL, or media reference).
    pub value: String,
    /// Human-readable label.
    pub label: String,
    /// Transcript timestamp in Unix seconds.
    pub timestamp: f64,
    /// Whether the item lives on the user's own device.
    #[serde(default)]
    pub on_user_device: bool,
}

/// One chat's cached Library items.
///
/// The entry answers only for the transcript revision and extractor version it
/// was read at. A lost or unreadable entry costs one transcript read; it never
/// blocks serving the chat.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LibraryItemsEntry {
    /// Extractor version that produced the list.
    pub version: u32,
    /// Transcript revision the list was read at.
    pub revision: String,
    /// Extracted items in transcript order.
    #[serde(default)]
    pub items: Vec<LibraryItem>,
    /// Number of transcript rows the client indexed, when it reports one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub indexed_count: Option<u64>,
    /// Newest transcript row id the client indexed, when it reports one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_row_id: Option<u64>,
}

/// Why a Library entry failed its own field or item bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LibraryItemsError {
    /// The extractor version must be at least one.
    InvalidVersion,
    /// The transcript revision must not be empty.
    EmptyRevision,
    /// The transcript revision exceeded its byte-independent character bound.
    RevisionTooLong,
    /// The chat has more items than the Library files.
    TooManyItems,
    /// An item value or label is empty.
    EmptyValue,
    /// An item value or label exceeded [`MAX_LIBRARY_ITEM_VALUE_CHARS`].
    ValueTooLong,
    /// An item timestamp is negative or not finite.
    InvalidTimestamp,
}

/// Why a Library items write was refused before any file was touched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LibraryItemsWriteError {
    /// The chat changed since the client read it, so its list is not filed.
    RevisionConflict,
    /// The entry exceeded the Library's own bounds.
    Invalid(LibraryItemsError),
    /// The serialized entry exceeded [`MAX_LIBRARY_ITEMS_ENTRY_BYTES`].
    EntryTooLarge,
}

/// The directory holding one profile's Library item entries.
#[must_use]
pub fn library_items_dir(home: &Path) -> PathBuf {
    home.join("cache").join("library_items")
}

/// The file name of one chat's Library entry.
///
/// The session id is hashed so a chat id can never escape the cache directory
/// or become a platform-sensitive file name.
#[must_use]
pub fn library_items_entry_name(session_id: &str) -> String {
    let digest = session_id_digest(session_id);
    format!("{digest}.json")
}

fn session_id_digest(session_id: &str) -> String {
    hermes_security::Redactor::sha256_hex(session_id.as_bytes())
}

/// The path of one chat's Library entry.
#[must_use]
pub fn library_items_entry_path(home: &Path, session_id: &str) -> PathBuf {
    library_items_dir(home).join(library_items_entry_name(session_id))
}

fn validate_item_text(text: &str) -> Result<(), LibraryItemsError> {
    let characters = text.chars().count();
    if characters == 0 {
        return Err(LibraryItemsError::EmptyValue);
    }
    if characters > MAX_LIBRARY_ITEM_VALUE_CHARS {
        return Err(LibraryItemsError::ValueTooLong);
    }
    Ok(())
}

/// Validate one Library entry against the Library's own per-chat limits.
///
/// A chat past any bound is not filed; the client keeps working from its own
/// extracted list.
pub fn validate_library_items(entry: &LibraryItemsEntry) -> Result<(), LibraryItemsError> {
    if entry.version == 0 {
        return Err(LibraryItemsError::InvalidVersion);
    }
    let revision_characters = entry.revision.chars().count();
    if revision_characters == 0 {
        return Err(LibraryItemsError::EmptyRevision);
    }
    if revision_characters > MAX_LIBRARY_ITEMS_REVISION_CHARS {
        return Err(LibraryItemsError::RevisionTooLong);
    }
    if entry.items.len() > MAX_LIBRARY_ITEMS {
        return Err(LibraryItemsError::TooManyItems);
    }
    for item in &entry.items {
        validate_item_text(&item.value)?;
        validate_item_text(&item.label)?;
        if !item.timestamp.is_finite() || item.timestamp < 0.0 {
            return Err(LibraryItemsError::InvalidTimestamp);
        }
    }
    Ok(())
}

/// Read one chat's Library entry when the extractor version and transcript
/// revision both still match.
#[must_use]
pub fn read_library_items_entry(
    home: &Path,
    session_id: &str,
    version: u32,
    revision: &str,
) -> Option<LibraryItemsEntry> {
    let path = library_items_entry_path(home, session_id);
    let metadata = std::fs::metadata(&path).ok()?;
    if !metadata.is_file() {
        return None;
    }
    let size = usize::try_from(metadata.len()).ok()?;
    if size > MAX_LIBRARY_ITEMS_ENTRY_BYTES {
        return None;
    }
    let bytes = std::fs::read(&path).ok()?;
    if bytes.len() > MAX_LIBRARY_ITEMS_ENTRY_BYTES {
        return None;
    }
    let entry: LibraryItemsEntry = serde_json::from_slice(&bytes).ok()?;
    if entry.version != version || entry.revision != revision {
        return None;
    }
    validate_library_items(&entry).ok()?;
    Some(entry)
}

/// Replace one chat's Library entry atomically.
///
/// The file is written `0600` through a same-directory temporary and renamed,
/// so a concurrent reader sees the previous complete entry or the new one. Any
/// I/O error leaves the caller free to treat the loss as one transcript read.
pub fn write_library_items_entry(
    home: &Path,
    session_id: &str,
    entry: &LibraryItemsEntry,
) -> std::io::Result<()> {
    validate_library_items(entry).map_err(|error| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("invalid Library items entry: {error:?}"),
        )
    })?;
    let bytes = serde_json::to_vec(entry).map_err(std::io::Error::other)?;
    if bytes.len() > MAX_LIBRARY_ITEMS_ENTRY_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Library items entry exceeds 4 MiB",
        ));
    }
    let directory = library_items_dir(home);
    #[cfg(unix)]
    let created = !directory.exists();
    std::fs::create_dir_all(&directory)?;
    #[cfg(unix)]
    {
        // A fresh cache directory is private; an operator's mode on a
        // directory that already exists is never overwritten.
        if created {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&directory, std::fs::Permissions::from_mode(0o700))?;
        }
    }
    let name = library_items_entry_name(session_id);
    let temporary = directory.join(format!(".{name}.{}.tmp", uuid::Uuid::new_v4().simple()));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    let result = (|| -> std::io::Result<()> {
        let mut file = options.open(&temporary)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&temporary, directory.join(&name))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result?;
    prune_library_items(&directory, MAX_LIBRARY_ITEMS_ENTRIES);
    Ok(())
}

/// Keep at most `max_entries` Library entries, dropping the oldest first.
///
/// Stale same-directory `.tmp` leftovers of an interrupted write are swept
/// with the entries, so a crashed rename can never litter the cache forever.
/// A directory that cannot be read is left alone: pruning is a cache bound,
/// never a reason to fail a write that already committed.
pub fn prune_library_items(directory: &Path, max_entries: usize) {
    prune_library_items_with_tmp_age(directory, max_entries, LIBRARY_ITEMS_TMP_SWEEP_AGE);
}

/// [`prune_library_items`] with an explicit age a `.tmp` leftover must reach
/// before it is swept.
///
/// A younger `.tmp` may be a concurrent writer's in-flight temporary, so it is
/// left alone, as is one whose modification time cannot be read or lies ahead
/// of the clock.
pub fn prune_library_items_with_tmp_age(directory: &Path, max_entries: usize, tmp_age: Duration) {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    let now = SystemTime::now();
    let mut stale_tmp = Vec::new();
    let mut ages = Vec::new();
    for entry in entries.filter_map(Result::ok) {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with('.') && name.ends_with(".tmp") {
            let Ok(metadata) = entry.metadata() else {
                continue;
            };
            let Ok(modified) = metadata.modified() else {
                continue;
            };
            if now.duration_since(modified).is_ok_and(|age| age >= tmp_age) {
                stale_tmp.push(entry.path());
            }
            continue;
        }
        if !name.ends_with(".json") {
            continue;
        }
        let Ok(modified) = entry.metadata() else {
            continue;
        };
        let Ok(modified) = modified.modified() else {
            continue;
        };
        ages.push((modified, entry.path()));
    }
    for path in stale_tmp {
        let _ = std::fs::remove_file(path);
    }
    if ages.len() <= max_entries {
        return;
    }
    ages.sort_by_key(|(modified, _)| *modified);
    for (_modified, path) in ages.iter().take(ages.len() - max_entries) {
        let _ = std::fs::remove_file(path);
    }
}

/// Forget the Library entries of deleted chats.
///
/// Never raises: a file that will not go must not block the delete's other
/// clean-up, and a later refresh cannot resurrect the deleted chat's list.
pub fn remove_library_items_entries(home: &Path, session_ids: &[String]) {
    for session_id in session_ids {
        let _ = std::fs::remove_file(library_items_entry_path(home, session_id));
    }
}

/// The revision of a transcript a client extracted its Library items from.
///
/// Hashing the canonical JSON of the rows moves the revision with every
/// append, rewind, compaction, or in-place rewrite the client could have read.
#[must_use]
pub fn library_items_revision(rows: &[Value]) -> String {
    serde_json::to_vec(rows).map_or_else(
        |_| session_id_digest("invalid-transcript"),
        |bytes| hermes_security::Redactor::sha256_hex(&bytes),
    )
}

/// Build the `GET /api/sessions/{id}/library-items` payload.
///
/// `items: null` names the revision to file a fresh extraction under; a
/// matching entry answers its list and the indexed progress it recorded.
#[must_use]
pub fn library_items_get_payload(entry: Option<&LibraryItemsEntry>, revision: &str) -> Value {
    let items = entry.map_or(Value::Null, |entry| {
        serde_json::to_value(&entry.items).unwrap_or(Value::Null)
    });
    json!({
        "revision": revision,
        "items": items,
        "indexed_count": entry.and_then(|entry| entry.indexed_count),
        "last_row_id": entry.and_then(|entry| entry.last_row_id),
    })
}

/// Apply one `PUT /api/sessions/{id}/library-items` write.
///
/// A list read from a transcript that has since changed is refused with
/// [`LibraryItemsWriteError::RevisionConflict`] rather than served stale. An
/// I/O loss is reported as `stored: false`: the client's extraction stays
/// usable for this session, it simply is not shared with the next client.
pub fn store_library_items(
    home: &Path,
    session_id: &str,
    entry: &LibraryItemsEntry,
    current_revision: &str,
) -> Result<Value, LibraryItemsWriteError> {
    if entry.revision != current_revision {
        return Err(LibraryItemsWriteError::RevisionConflict);
    }
    validate_library_items(entry).map_err(LibraryItemsWriteError::Invalid)?;
    let serialized =
        serde_json::to_vec(entry).map_err(|_| LibraryItemsWriteError::EntryTooLarge)?;
    if serialized.len() > MAX_LIBRARY_ITEMS_ENTRY_BYTES {
        return Err(LibraryItemsWriteError::EntryTooLarge);
    }
    if write_library_items_entry(home, session_id, entry).is_err() {
        tracing::warn!("could not keep the Library items of a chat");
        return Ok(json!({"stored": false}));
    }
    Ok(json!({"stored": true}))
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::useless_vec,
    clippy::indexing_slicing,
    clippy::similar_names
)]
mod tests {
    use super::*;
    use serde_json::json;
    use tempfile::tempdir;

    fn actor(subject: &str) -> SessionActor {
        SessionActor {
            profile_id: "default".to_owned(),
            subject: subject.to_owned(),
            can_read: true,
            is_operator: false,
        }
    }

    fn receipt(principal: &str, session_id: &str) -> StoredRead {
        StoredRead {
            receipt: Some(RestorableReceipt {
                principal_id: principal.to_owned(),
            }),
            receipt_session_id: Some(session_id.to_owned()),
            row: Some(ListingRow {
                ended_at: None,
                hidden: false,
                archived: false,
                internal: false,
            }),
            has_pending_admission: false,
        }
    }

    fn authority(retired: &[&str]) -> ListingAuthority {
        ListingAuthority {
            profile_id: "default".to_owned(),
            retired_local: retired.iter().map(|id| (*id).to_owned()).collect(),
        }
    }

    #[test]
    fn ended_local_row_is_listed_for_its_owner() {
        let authority = authority(&[]);
        let actor = actor("owner");
        let listed = stored_closed(&authority, &actor, "chat", || {
            let mut read = receipt("owner", "chat");
            read.row.as_mut().unwrap().ended_at = Some(10);
            read
        });
        assert!(listed);
    }

    #[test]
    fn open_retired_row_without_live_viewer_is_resumable() {
        let authority = authority(&["lost"]);
        let actor = actor("owner");
        let read = receipt("owner", "lost");
        assert!(closed_local_session(
            &authority,
            &actor,
            "lost",
            false,
            || read.clone()
        ));
        assert!(!closed_local_session(
            &authority,
            &actor,
            "lost",
            true,
            || read
        ));
    }

    #[test]
    fn open_row_this_gateway_did_not_retire_stays_out() {
        let authority = authority(&["lost"]);
        let actor = actor("owner");
        assert!(!closed_local_session(
            &authority,
            &actor,
            "held",
            false,
            || receipt("owner", "held")
        ));
    }

    #[test]
    fn hidden_and_pending_rows_are_excluded() {
        let authority = authority(&["hidden", "busy"]);
        let actor = actor("owner");
        let hidden = closed_local_session(&authority, &actor, "hidden", false, || {
            let mut read = receipt("owner", "hidden");
            read.row.as_mut().unwrap().hidden = true;
            read
        });
        let busy = closed_local_session(&authority, &actor, "busy", false, || {
            let mut read = receipt("owner", "busy");
            read.has_pending_admission = true;
            read
        });
        assert!(!hidden);
        assert!(!busy);
    }

    #[test]
    fn operator_can_list_another_owners_retired_chat() {
        let authority = authority(&["lost"]);
        let mut operator = actor("operator");
        operator.is_operator = true;
        assert!(stored_closed(&authority, &operator, "lost", || receipt(
            "someone-else",
            "lost"
        )));
        assert!(!stored_closed(&authority, &actor("other"), "lost", || {
            receipt("someone-else", "lost")
        }));
    }

    #[test]
    fn resume_during_stored_read_keeps_the_chat_in_that_reply() {
        let mut retired = BTreeSet::from(["lost".to_owned()]);
        let retired_here = retired.contains("lost");
        let read = receipt("owner", "lost");
        retired.remove("lost");
        assert!(!retired.contains("lost"));
        assert!(evaluate_stored_listing(
            "default",
            &actor("owner"),
            "lost",
            retired_here,
            &read
        ));
    }

    #[test]
    fn route_moving_commands_resolve_aliases_suffixes_and_quick_commands() {
        let mut quick = BTreeMap::new();
        quick.insert("fresh".to_owned(), "/new".to_owned());
        assert_eq!(
            resolve_canonical_command("/new", &quick).as_deref(),
            Some("new")
        );
        assert_eq!(
            resolve_canonical_command("/reset", &quick).as_deref(),
            Some("new")
        );
        assert_eq!(
            resolve_canonical_command("/new@hermes", &quick).as_deref(),
            Some("new")
        );
        assert_eq!(
            resolve_canonical_command("/fresh", &quick).as_deref(),
            Some("new")
        );
        assert_eq!(
            resolve_canonical_command("/branch", &quick).as_deref(),
            Some("branch")
        );
        assert_eq!(
            resolve_canonical_command("/fork", &quick).as_deref(),
            Some("branch")
        );
        assert_eq!(
            resolve_canonical_command("/undo", &quick).as_deref(),
            Some("undo")
        );
    }

    #[test]
    fn route_moving_refusal_happens_inside_local_admission_only() {
        assert_eq!(
            local_admission_refusal("new", CommandPlatform::Local, true),
            Some("Start a new conversation with `session.mutate` (operation `reset`).")
        );
        assert_eq!(
            local_admission_refusal("branch", CommandPlatform::Local, true),
            Some("Branch the conversation with `session.mutate` (operation `branch`).")
        );
        assert_eq!(
            local_admission_refusal("new", CommandPlatform::Local, false),
            None
        );
        assert_eq!(
            local_admission_refusal("new", CommandPlatform::Messaging, true),
            None
        );
        assert_eq!(
            local_admission_refusal("undo", CommandPlatform::Local, true),
            None
        );
    }

    #[test]
    fn only_the_submit_after_a_local_confirm_prompt_answers_it() {
        assert_eq!(
            local_confirm_reply(Some(100), 200, true, false, "/approve"),
            LocalConfirmOutcome::Answered(ConfirmAnswer::Approve)
        );
        assert_eq!(
            local_confirm_reply(Some(100), 200, true, false, "always"),
            LocalConfirmOutcome::Answered(ConfirmAnswer::Always)
        );
        assert_eq!(
            local_confirm_reply(Some(100), 200, true, false, "/cancel"),
            LocalConfirmOutcome::Answered(ConfirmAnswer::Cancel)
        );
        assert_eq!(
            local_confirm_reply(Some(100), 200, false, false, "/approve"),
            LocalConfirmOutcome::Dropped
        );
        assert_eq!(
            local_confirm_reply(Some(100), 200, true, true, "/approve"),
            LocalConfirmOutcome::Dropped
        );
        assert_eq!(
            local_confirm_reply(None, 200, true, false, "/approve"),
            LocalConfirmOutcome::NoPending
        );
    }

    #[test]
    fn queued_or_later_yes_turns_drop_the_prompt_instead_of_confirming() {
        assert_eq!(
            local_confirm_reply(Some(100), 100, true, false, "yes"),
            LocalConfirmOutcome::Dropped
        );
        assert_eq!(
            local_confirm_reply(Some(100), 200, true, false, "yes"),
            LocalConfirmOutcome::Dropped
        );
        assert_eq!(
            local_confirm_reply(Some(100), 200, true, false, "tidy my notes"),
            LocalConfirmOutcome::Dropped
        );
        assert_eq!(
            local_confirm_reply(Some(100), 200, true, false, "/undo"),
            LocalConfirmOutcome::Dropped
        );
    }

    #[test]
    fn internal_local_event_drops_a_pending_confirm() {
        assert!(internal_event_drops_local_confirm(
            CommandPlatform::Local,
            true
        ));
        assert!(!internal_event_drops_local_confirm(
            CommandPlatform::Local,
            false
        ));
        assert!(!internal_event_drops_local_confirm(
            CommandPlatform::Messaging,
            true
        ));
    }

    fn profile_route(
        name: &str,
        platform: &str,
        user_id: Option<&str>,
        profile: &str,
    ) -> ProfileRoute {
        ProfileRoute {
            name: name.to_owned(),
            platform: platform.to_owned(),
            profile: profile.to_owned(),
            enabled: true,
            user_id: user_id.map(str::to_owned),
            chat_id: None,
            thread_id: None,
            guild_id: None,
            parent_chat_id: None,
        }
    }

    #[test]
    fn edited_profile_routes_apply_without_restart() {
        let mut current = Vec::new();
        let fresh = vec![profile_route(
            "ping",
            "webhook",
            Some("webhook:ping"),
            "acme",
        )];
        assert!(publish_profile_routes(&mut current, Some(fresh.clone())));
        assert_eq!(
            matched_profile(&current, "webhook", Some("webhook:ping"), None),
            Some("acme")
        );
        assert_eq!(
            profile_route_rows(&current),
            vec![json!({
                "name": "ping",
                "platform": "webhook",
                "profile": "acme",
                "enabled": true,
                "user_id": "webhook:ping"
            })]
        );
        assert!(!publish_profile_routes(&mut current, Some(fresh)));
        assert_eq!(
            matched_profile(&current, "webhook", Some("webhook:other"), None),
            None
        );
    }

    #[test]
    fn profile_route_discriminators_are_conjunctive_and_fail_closed() {
        let mut guild_route = profile_route("guild", "discord", None, "acme");
        guild_route.guild_id = Some("guild-1".to_owned());
        assert!(guild_route.matches("discord", None, Some("chat-1"), Some("guild-1"), None, None,));
        assert!(!guild_route.matches(
            "discord",
            None,
            Some("chat-1"),
            Some("guild-other"),
            None,
            None,
        ));
        assert!(!guild_route.matches("discord", None, Some("chat-1"), None, None, None,));

        let mut thread_route = profile_route("thread", "discord", None, "desk");
        thread_route.thread_id = Some("thread-1".to_owned());
        assert!(thread_route.matches(
            "discord",
            None,
            Some("thread-1"),
            None,
            Some("thread-1"),
            None,
        ));
        assert!(!thread_route.matches(
            "discord",
            None,
            Some("thread-2"),
            None,
            Some("thread-2"),
            None,
        ));
        assert!(!thread_route.matches("discord", None, Some("thread-1"), None, None, None,));

        let mut parent_route = profile_route("parent", "discord", None, "forum");
        parent_route.parent_chat_id = Some("forum-channel".to_owned());
        assert!(parent_route.matches(
            "discord",
            None,
            Some("post-thread"),
            None,
            None,
            Some("forum-channel"),
        ));
        assert!(!parent_route.matches(
            "discord",
            None,
            Some("post-thread"),
            None,
            None,
            Some("other-channel"),
        ));
        assert!(!parent_route.matches("discord", None, Some("post-thread"), None, None, None,));

        let mut full_route = profile_route("full", "discord", Some("user-1"), "owner");
        full_route.chat_id = Some("chat-1".to_owned());
        full_route.guild_id = Some("guild-1".to_owned());
        full_route.thread_id = Some("thread-1".to_owned());
        full_route.parent_chat_id = Some("parent-1".to_owned());
        assert!(full_route.matches(
            "discord",
            Some("user-1"),
            Some("chat-1"),
            Some("guild-1"),
            Some("thread-1"),
            Some("parent-1"),
        ));
        assert!(!full_route.matches(
            "discord",
            Some("user-other"),
            Some("chat-1"),
            Some("guild-1"),
            Some("thread-1"),
            Some("parent-1"),
        ));
        assert!(!full_route.matches(
            "discord",
            Some("user-1"),
            Some("chat-1"),
            Some("guild-1"),
            Some("thread-1"),
            Some("parent-other"),
        ));

        let mut channel_route = profile_route("channel", "discord", None, "shared");
        channel_route.chat_id = Some("forum-channel".to_owned());
        assert!(channel_route.matches(
            "discord",
            None,
            Some("post-thread"),
            None,
            None,
            Some("forum-channel"),
        ));
        assert!(!channel_route.matches(
            "discord",
            None,
            Some("post-thread"),
            None,
            None,
            Some("other-channel"),
        ));
    }

    #[test]
    fn guild_and_thread_routes_never_cross_profile_boundaries() {
        let mut acme = profile_route("acme", "discord", None, "acme");
        acme.guild_id = Some("guild-1".to_owned());
        acme.chat_id = Some("chat-1".to_owned());
        let mut beta = profile_route("beta", "discord", None, "beta");
        beta.guild_id = Some("guild-2".to_owned());
        beta.chat_id = Some("chat-1".to_owned());
        let routes = vec![acme, beta];

        let acme_context = RouteMatchContext {
            chat_id: Some("chat-1"),
            guild_id: Some("guild-1"),
            ..RouteMatchContext::default()
        };
        assert_eq!(
            matched_profile_with_context(&routes, "discord", &acme_context),
            Some("acme")
        );
        let beta_context = RouteMatchContext {
            chat_id: Some("chat-1"),
            guild_id: Some("guild-2"),
            ..RouteMatchContext::default()
        };
        assert_eq!(
            matched_profile_with_context(&routes, "discord", &beta_context),
            Some("beta")
        );
        let unknown_context = RouteMatchContext {
            chat_id: Some("chat-1"),
            guild_id: Some("guild-3"),
            ..RouteMatchContext::default()
        };
        assert_eq!(
            matched_profile_with_context(&routes, "discord", &unknown_context),
            None
        );
        assert_eq!(
            matched_profile(&routes, "discord", None, Some("chat-1")),
            None
        );
    }

    #[test]
    fn unreadable_config_keeps_last_good_route_table_until_removed() {
        let mut current = vec![profile_route("one", "telegram", None, "acme")];
        current[0].chat_id = Some("111".to_owned());
        assert!(!publish_profile_routes(&mut current, None));
        assert_eq!(
            matched_profile(&current, "telegram", None, Some("111")),
            Some("acme")
        );
        assert!(publish_profile_routes(&mut current, Some(Vec::new())));
        assert_eq!(
            matched_profile(&current, "telegram", None, Some("111")),
            None
        );
    }

    fn set(items: &[&str]) -> BTreeSet<String> {
        items.iter().map(|item| (*item).to_owned()).collect()
    }

    #[test]
    fn disabled_mcp_memory_keeps_builtin_memory_and_drops_mcp_memory() {
        let toolsets = set(&["memory", "mcp-memory", "scratch", "terminal"]);
        let server_names = set(&["memory", "scratch"]);
        let protected = set(&["memory", "terminal"]);
        let refreshed =
            refresh_mcp_toolsets(&toolsets, &server_names, &BTreeSet::new(), &protected);
        assert!(refreshed.contains("memory"));
        assert!(refreshed.contains("terminal"));
        assert!(!refreshed.contains("scratch"));
        assert!(!refreshed.contains("mcp-memory"));
    }

    #[test]
    fn kept_mcp_server_keeps_its_own_toolset() {
        let names = set(&["memory", "scratch"]);
        let kept = set(&["scratch"]);
        let protected = set(&["memory", "terminal"]);
        assert_eq!(
            server_toolsets(&names, &kept, &protected),
            set(&["mcp-memory", "scratch"])
        );
        assert_eq!(
            refresh_mcp_toolsets(
                &set(&["memory", "mcp-memory", "scratch", "terminal"]),
                &names,
                &kept,
                &protected
            ),
            set(&["memory", "scratch", "terminal"])
        );
        assert_eq!(mcp_server_name(&names, "mcp-memory"), "memory");
        assert_eq!(mcp_server_name(&names, "mcp-other"), "other");
        let literal = set(&["mcp-memory"]);
        assert_eq!(mcp_server_name(&literal, "mcp-memory"), "mcp-memory");
    }

    #[test]
    fn split_multibyte_characters_survive_incremental_sse_decoding() {
        let raw = "data: {\"text\":\"你好 \u{1F680}\"}\n\ndata: [DONE]\n\n";
        let bytes = raw.as_bytes();
        let ni = "你".as_bytes();
        let rocket = "\u{1F680}".as_bytes();
        let first = bytes
            .windows(ni.len())
            .position(|window| window == ni)
            .unwrap()
            + 1;
        let second = bytes
            .windows(rocket.len())
            .position(|window| window == rocket)
            .unwrap()
            + 2;
        let mut reader = ProxySseReader::new();
        let mut lines = Vec::new();
        lines.extend(reader.push_chunk(&bytes[..first]).unwrap());
        lines.extend(reader.push_chunk(&bytes[first..second]).unwrap());
        lines.extend(reader.push_chunk(&bytes[second..]).unwrap());
        assert_eq!(reader.finish().unwrap(), Vec::<String>::new());
        let joined = lines.join("\n");
        assert!(joined.contains("你好 \u{1F680}"), "{joined}");
        assert!(!joined.contains('\u{FFFD}'));
    }

    #[test]
    fn incremental_sse_buffer_bound_tracks_chars_without_rescanning() {
        let mut reader = ProxySseReader::new();
        let chunk = vec![b'a'; 64];
        let chunk_count = MAX_PROXY_SSE_BUFFER_CHARS / chunk.len();
        for index in 0..chunk_count {
            assert_eq!(reader.push_chunk(&chunk).unwrap(), Vec::<String>::new());
            assert_eq!(reader.buffer_chars, (index + 1) * chunk.len());
        }
        assert_eq!(
            reader.push_chunk(b"a"),
            Err(SseBufferError::BufferLimitExceeded)
        );

        let mut line_reader = ProxySseReader::new();
        let line = format!("{}\n", "b".repeat(999));
        for _ in 0..1_500 {
            let lines = line_reader.push_chunk(line.as_bytes()).unwrap();
            assert_eq!(lines.len(), 1);
            assert_eq!(line_reader.buffer_chars, 0);
        }

        let mut byte_reader = ProxySseReader::new();
        for _ in 0..100_000 {
            assert_eq!(byte_reader.push_chunk(b"x").unwrap(), Vec::<String>::new());
        }
        assert_eq!(byte_reader.buffer_chars, 100_000);
        assert_eq!(byte_reader.finish().unwrap(), vec!["x".repeat(100_000)]);
    }

    #[test]
    fn residual_sse_frame_flushes_at_eof_and_truncated_char_becomes_replacement() {
        let mut reader = ProxySseReader::new();
        let complete = reader.push_chunk(b"data: first\ndata: tail").unwrap();
        assert_eq!(complete, vec!["data: first".to_owned()]);
        assert_eq!(reader.finish().unwrap(), vec!["data: tail".to_owned()]);

        let mut decoder = IncrementalUtf8Decoder::new();
        let prefix = "é".as_bytes();
        assert_eq!(decoder.decode(&prefix[..1], false), "");
        assert_eq!(decoder.finish(), "\u{FFFD}");
    }

    #[test]
    fn invalid_utf8_bytes_are_replaced_without_stalling() {
        let mut decoder = IncrementalUtf8Decoder::new();
        let output = decoder.decode(&[0x61, 0xFF, 0x62], true);
        assert_eq!(output, "a\u{FFFD}b");
        assert_input_replacement();
    }

    fn assert_input_replacement() {
        let mut decoder = IncrementalUtf8Decoder::new();
        assert_eq!(decoder.decode(b"ok", false), "ok");
        assert_eq!(decoder.finish(), "");
    }

    fn admission(id: &str, status: AdmissionStatus, automation: bool) -> PendingAdmission {
        PendingAdmission {
            admission_id: id.to_owned(),
            status,
            automation,
        }
    }

    #[test]
    fn stop_cancels_a_gateway_started_automation_turn() {
        let pending = vec![
            admission("wake", AdmissionStatus::Started, true),
            admission("next-wake", AdmissionStatus::Queued, true),
            admission("theirs", AdmissionStatus::Queued, false),
        ];
        assert_eq!(automation_admissions(&pending), vec!["wake".to_owned()]);
        assert_eq!(
            cancel_ids_for_session(&["owned".to_owned()], Some("wake"), &pending),
            vec!["owned".to_owned(), "wake".to_owned()]
        );
    }

    #[test]
    fn stop_ignores_another_viewers_turn_and_a_joined_turn() {
        let other = vec![
            admission("theirs", AdmissionStatus::Started, false),
            admission("wake", AdmissionStatus::Queued, true),
        ];
        assert_eq!(automation_admissions(&other), Vec::<String>::new());
        let joined = vec![
            admission("wake", AdmissionStatus::Started, true),
            admission("theirs", AdmissionStatus::Started, false),
        ];
        assert_eq!(automation_admissions(&joined), Vec::<String>::new());
        assert_eq!(
            cancel_ids_for_session(&[], None, &joined),
            Vec::<String>::new()
        );
    }

    #[test]
    fn local_turn_without_nous_login_names_the_sign_in_command() {
        let causes = vec![
            CauseLink {
                is_auth: false,
                relogin_required: false,
                message: "routing wrapper".to_owned(),
            },
            CauseLink {
                is_auth: true,
                relogin_required: true,
                message: "Hermes is not logged into Nous Portal.".to_owned(),
            },
        ];
        let reply = resolution_failure_reply(
            "Hermes is not logged into Nous Portal.",
            &causes,
            ResolutionPlatform::Local,
        );
        assert!(
            reply
                .text
                .starts_with("\u{26A0}\u{FE0F} Hermes is not logged into Nous Portal.")
        );
        assert!(reply.text.contains("model` to re-authenticate"));
        assert_eq!(reply.reason, "auth_permanent");
        assert!(!reply.retryable);

        let messaging = resolution_failure_reply(
            "Hermes is not logged into Nous Portal.",
            &causes,
            ResolutionPlatform::Messaging,
        );
        assert_eq!(
            messaging.text,
            "\u{26A0}\u{FE0F} Hermes is not logged into Nous Portal."
        );
    }

    #[test]
    fn local_other_diagnosis_keeps_bare_sentence() {
        let causes = vec![CauseLink {
            is_auth: true,
            relogin_required: false,
            message: "Transient auth error".to_owned(),
        }];
        let reply = resolution_failure_reply(
            "provider 'custom' resolved without credentials",
            &causes,
            ResolutionPlatform::Local,
        );
        assert_eq!(
            reply.text,
            "\u{26A0}\u{FE0F} provider 'custom' resolved without credentials"
        );
        assert!(!reply.text.contains("hermes model"));
    }

    #[test]
    fn tombstoned_profile_store_is_skipped_and_unsafe_names_fail_closed() {
        let root = Path::new("/srv/hermes");
        assert_eq!(
            purge_identity_scopes(root, "gone", true),
            vec![root.to_path_buf()]
        );
        assert_eq!(
            purge_identity_scopes(root, "gone", false),
            vec![root.to_path_buf(), root.join("profiles").join("gone"),]
        );
        assert_eq!(
            purge_identity_scopes(root, "../evil", false),
            vec![root.to_path_buf()]
        );
        assert_eq!(
            purge_identity_scopes(root, "a/b", false),
            vec![root.to_path_buf()]
        );
        assert_eq!(
            purge_identity_scopes(root, "", false),
            vec![root.to_path_buf()]
        );
    }

    #[test]
    fn tombstone_paths_and_boundaries_are_component_safe() {
        let root = Path::new("/srv/hermes");
        assert_eq!(
            profile_tombstone_path(root, "gone"),
            Some(root.join("profiles").join(".deleted").join("gone"))
        );
        assert_eq!(profile_tombstone_path(root, "../gone"), None);
        assert!(path_is_within(Path::new("/srv/hermes/profiles/gone"), root));
        assert!(!path_is_within(
            Path::new("/srv/hermes-other/profiles/gone"),
            root
        ));
        assert!(!path_is_within(root, root));
        assert!(is_safe_profile_name("gone_2"));
        assert!(!is_safe_profile_name(".deleted"));
    }

    fn library_entry() -> LibraryItemsEntry {
        LibraryItemsEntry {
            version: 3,
            revision: "rev-1".to_owned(),
            items: vec![LibraryItem {
                kind: LibraryItemKind::Image,
                value: "media/a.png".to_owned(),
                label: "a.png".to_owned(),
                timestamp: 12.5,
                on_user_device: false,
            }],
            indexed_count: Some(7),
            last_row_id: Some(42),
        }
    }

    #[test]
    fn library_items_round_trip_only_for_the_same_revision() {
        let directory = tempdir().unwrap();
        let home = directory.path();
        let entry = library_entry();
        write_library_items_entry(home, "chat-1", &entry).unwrap();
        assert_eq!(
            read_library_items_entry(home, "chat-1", 3, "rev-1"),
            Some(entry.clone())
        );
        assert!(read_library_items_entry(home, "chat-1", 4, "rev-1").is_none());
        assert!(read_library_items_entry(home, "chat-1", 3, "rev-2").is_none());
        assert!(read_library_items_entry(home, "chat-2", 3, "rev-1").is_none());
    }

    #[cfg(unix)]
    #[test]
    fn library_items_files_and_directories_are_private() {
        use std::os::unix::fs::PermissionsExt as _;

        let directory = tempdir().unwrap();
        let home = directory.path();
        write_library_items_entry(home, "chat-1", &library_entry()).unwrap();
        let file_mode = std::fs::metadata(library_items_entry_path(home, "chat-1"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        let directory_mode = std::fs::metadata(library_items_dir(home))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(file_mode, 0o600);
        assert_eq!(directory_mode, 0o700);
    }

    #[test]
    fn library_items_entry_names_are_hashed_flat_files() {
        let name = library_items_entry_name("../../escape");
        assert_eq!(name.len(), 69);
        assert!(
            std::path::Path::new(&name)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        );
        assert!(!name.contains(".."));
        assert!(!name.contains('/'));
        assert_eq!(name, library_items_entry_name("../../escape"));
        assert_ne!(name, library_items_entry_name("../../escaped"));
    }

    #[test]
    fn library_items_are_bounded_before_any_file_is_written() {
        let mut entry = library_entry();
        entry.version = 0;
        assert_eq!(
            validate_library_items(&entry),
            Err(LibraryItemsError::InvalidVersion)
        );

        entry.version = 3;
        entry.revision.clear();
        assert_eq!(
            validate_library_items(&entry),
            Err(LibraryItemsError::EmptyRevision)
        );

        entry.revision = "r".repeat(MAX_LIBRARY_ITEMS_REVISION_CHARS + 1);
        assert_eq!(
            validate_library_items(&entry),
            Err(LibraryItemsError::RevisionTooLong)
        );

        entry.revision = "rev-1".to_owned();
        entry.items = vec![entry.items[0].clone(); MAX_LIBRARY_ITEMS + 1];
        assert_eq!(
            validate_library_items(&entry),
            Err(LibraryItemsError::TooManyItems)
        );

        let mut item = library_entry();
        item.items[0].value.clear();
        assert_eq!(
            validate_library_items(&item),
            Err(LibraryItemsError::EmptyValue)
        );

        let mut item = library_entry();
        item.items[0].label = "l".repeat(MAX_LIBRARY_ITEM_VALUE_CHARS + 1);
        assert_eq!(
            validate_library_items(&item),
            Err(LibraryItemsError::ValueTooLong)
        );

        let mut item = library_entry();
        item.items[0].timestamp = -1.0;
        assert_eq!(
            validate_library_items(&item),
            Err(LibraryItemsError::InvalidTimestamp)
        );

        let mut item = library_entry();
        item.items[0].timestamp = f64::NAN;
        assert_eq!(
            validate_library_items(&item),
            Err(LibraryItemsError::InvalidTimestamp)
        );
    }

    #[test]
    fn library_items_put_refuses_a_changed_transcript() {
        let directory = tempdir().unwrap();
        let home = directory.path();
        let entry = library_entry();
        assert_eq!(
            store_library_items(home, "chat-1", &entry, "other-revision"),
            Err(LibraryItemsWriteError::RevisionConflict)
        );
        assert!(!library_items_entry_path(home, "chat-1").exists());
        let stored = store_library_items(home, "chat-1", &entry, "rev-1").unwrap();
        assert_eq!(stored["stored"], true);
        assert!(library_items_entry_path(home, "chat-1").is_file());

        let mut invalid = library_entry();
        invalid.version = 0;
        assert_eq!(
            store_library_items(home, "chat-1", &invalid, "rev-1"),
            Err(LibraryItemsWriteError::Invalid(
                LibraryItemsError::InvalidVersion
            ))
        );
    }

    #[test]
    fn library_items_get_names_the_revision_when_nothing_was_filed() {
        let missing = library_items_get_payload(None, "rev-9");
        assert_eq!(missing["revision"], "rev-9");
        assert_eq!(missing["items"], Value::Null);
        assert!(missing["indexed_count"].is_null());
        assert!(missing["last_row_id"].is_null());

        let entry = library_entry();
        let present = library_items_get_payload(Some(&entry), "rev-1");
        assert_eq!(present["items"][0]["kind"], "image");
        assert_eq!(present["items"][0]["value"], "media/a.png");
        assert_eq!(present["indexed_count"], 7);
        assert_eq!(present["last_row_id"], 42);
    }

    #[test]
    fn transcript_revision_moves_with_the_rows_a_client_read() {
        let first = library_items_revision(&[json!({"role": "user", "content": "one"})]);
        let same = library_items_revision(&[json!({"role": "user", "content": "one"})]);
        let second = library_items_revision(&[json!({"role": "user", "content": "two"})]);
        assert_eq!(first, same);
        assert_ne!(first, second);
        assert_eq!(first.len(), 64);
    }

    #[test]
    fn library_items_prune_keeps_only_the_newest_bound() {
        let directory = tempdir().unwrap();
        for name in ["first", "second", "third"] {
            std::fs::write(directory.path().join(format!("{name}.json")), b"{}").unwrap();
        }
        prune_library_items(directory.path(), 2);
        let remaining = std::fs::read_dir(directory.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry.file_name().to_string_lossy().ends_with(".json"))
            .count();
        assert_eq!(remaining, 2);
    }

    #[test]
    fn library_items_prune_sweeps_stale_temporary_writes() {
        let directory = tempdir().unwrap();
        for name in ["first", "second"] {
            std::fs::write(directory.path().join(format!("{name}.json")), b"{}").unwrap();
        }
        std::fs::write(directory.path().join(".chat-1.abcdef.tmp"), b"{}").unwrap();
        std::fs::write(directory.path().join(".chat-2.ghijkl.tmp"), b"{}").unwrap();
        std::fs::write(directory.path().join("keep.notes.txt"), b"{}").unwrap();
        let remaining = || {
            let mut names: Vec<String> = std::fs::read_dir(directory.path())
                .unwrap()
                .filter_map(Result::ok)
                .map(|entry| entry.file_name().to_string_lossy().into_owned())
                .collect();
            names.sort();
            names
        };

        // A temporary inside the grace window may be a concurrent writer's
        // in-flight file, so the production sweep leaves it alone.
        prune_library_items(directory.path(), 2);
        assert_eq!(
            remaining(),
            vec![
                ".chat-1.abcdef.tmp",
                ".chat-2.ghijkl.tmp",
                "first.json",
                "keep.notes.txt",
                "second.json"
            ]
        );

        // Past the grace window the leftovers are swept with the bound.
        prune_library_items_with_tmp_age(directory.path(), 2, std::time::Duration::ZERO);
        assert_eq!(
            remaining(),
            vec!["first.json", "keep.notes.txt", "second.json"]
        );
    }

    #[test]
    fn deleted_chats_forget_their_library_entries_without_blocking() {
        let directory = tempdir().unwrap();
        let home = directory.path();
        write_library_items_entry(home, "chat-1", &library_entry()).unwrap();
        write_library_items_entry(home, "chat-2", &library_entry()).unwrap();
        remove_library_items_entries(home, &["chat-1".to_owned()]);
        assert!(!library_items_entry_path(home, "chat-1").exists());
        assert!(library_items_entry_path(home, "chat-2").is_file());
        remove_library_items_entries(home, &["../../escape".to_owned()]);
    }
}
