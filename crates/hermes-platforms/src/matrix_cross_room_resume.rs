//! Matrix `/resume --cross-room` ownership and membership guards.
//!
//! Rust port of upstream `gateway/slash_commands_session.py` Matrix resume rules,
//! `plugins/platforms/matrix/adapter.py` membership lookup, and
//! `plugins/platforms/matrix/rooms/membership.py`. `--cross-room` lifts the Matrix
//! room and thread boundary for the caller's own session, never the participant
//! boundary. The lane a session was last used on decides access, the opener of a
//! room-keyed session must still be joined to that room when it is reached from
//! another room, and a thread of a shared Matrix room is shared even when
//! `thread_sessions_per_user` is on.

#![forbid(unsafe_code)]

use std::future::Future;

/// Platform identifier for Matrix sessions.
pub const MATRIX_PLATFORM: &str = "matrix";

/// Prefix of automation senders that opened a handoff or cron thread and are no room member.
pub const SYSTEM_USER_PREFIX: &str = "system:";

/// Sharing settings that shape a Matrix session key and origin comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionConfig {
    /// Whether a non-threaded group room isolates each participant by default.
    pub group_sessions_per_user: bool,
    /// Whether a thread isolates each participant when the room itself is not shared.
    pub thread_sessions_per_user: bool,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            group_sessions_per_user: true,
            thread_sessions_per_user: false,
        }
    }
}

/// Normalized source of a gateway session.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SessionSource {
    /// Platform name such as `matrix` or `telegram`.
    pub platform: String,
    /// Room, chat, or channel identifier.
    pub chat_id: String,
    /// Chat type (`dm`, `group`, `thread`, or empty).
    pub chat_type: String,
    /// Primary sender identifier, empty when absent.
    pub user_id: String,
    /// Alternate sender identifier used for key isolation by some platforms.
    pub user_id_alt: Option<String>,
    /// Thread or topic identifier, empty when absent.
    pub thread_id: Option<String>,
    /// Human-readable room name, when known.
    pub chat_name: Option<String>,
    /// Whether the platform marked this source as an explicitly shared session.
    pub shared_session: bool,
}

impl SessionSource {
    /// Construct a Matrix source.
    #[must_use]
    pub fn matrix(
        chat_id: impl Into<String>,
        chat_type: impl Into<String>,
        user_id: impl Into<String>,
    ) -> Self {
        Self {
            platform: MATRIX_PLATFORM.to_owned(),
            chat_id: chat_id.into(),
            chat_type: chat_type.into(),
            user_id: user_id.into(),
            ..Self::default()
        }
    }

    /// Construct a non-Matrix source for cross-origin refusal checks.
    #[must_use]
    pub fn other_platform(
        platform: impl Into<String>,
        chat_id: impl Into<String>,
        chat_type: impl Into<String>,
        user_id: impl Into<String>,
    ) -> Self {
        Self {
            platform: platform.into(),
            chat_id: chat_id.into(),
            chat_type: chat_type.into(),
            user_id: user_id.into(),
            ..Self::default()
        }
    }

    /// Set the thread identifier on this source.
    #[must_use]
    pub fn with_thread(mut self, thread_id: impl Into<String>) -> Self {
        self.thread_id = Some(thread_id.into());
        self
    }

    /// Set the chat type on this source.
    #[must_use]
    pub fn with_chat_type(mut self, chat_type: impl Into<String>) -> Self {
        self.chat_type = chat_type.into();
        self
    }

    /// Set the room or chat display name.
    #[must_use]
    pub fn with_chat_name(mut self, chat_name: impl Into<String>) -> Self {
        self.chat_name = Some(chat_name.into());
        self
    }

    /// Set the alternate participant identifier.
    #[must_use]
    pub fn with_user_id_alt(mut self, user_id_alt: impl Into<String>) -> Self {
        self.user_id_alt = Some(user_id_alt.into());
        self
    }

    /// Set the explicit shared-session flag.
    #[must_use]
    pub const fn with_shared_session(mut self, shared_session: bool) -> Self {
        self.shared_session = shared_session;
        self
    }

    fn thread_text(&self) -> &str {
        self.thread_id.as_deref().unwrap_or("")
    }

    fn participant(&self) -> &str {
        self.user_id_alt
            .as_deref()
            .filter(|value| !value.is_empty())
            .unwrap_or(&self.user_id)
    }
}

/// Persisted gateway session row read by `/resume`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StoredSessionRow {
    /// Session identifier.
    pub id: String,
    /// Stored source platform name.
    pub source: String,
    /// Stored sender identifier.
    pub user_id: String,
    /// Stored room or chat identifier.
    pub chat_id: String,
    /// Stored chat type.
    pub chat_type: String,
    /// Stored thread identifier.
    pub thread_id: Option<String>,
    /// Session key the row was last written under.
    pub session_key: String,
    /// Persisted title, when named.
    pub title: Option<String>,
}

impl StoredSessionRow {
    /// Construct a stored row from its persisted fields.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        source: impl Into<String>,
        user_id: impl Into<String>,
        chat_id: impl Into<String>,
        chat_type: impl Into<String>,
        thread_id: Option<String>,
        session_key: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            source: source.into(),
            user_id: user_id.into(),
            chat_id: chat_id.into(),
            chat_type: chat_type.into(),
            thread_id,
            session_key: session_key.into(),
            title: None,
        }
    }
}

/// The Matrix lane a session was last used on, together with its session key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredMatrixLane {
    /// Reconstructed stored lane source.
    pub lane: SessionSource,
    /// Session key under which the row was written.
    pub key: String,
}

/// Whether `chat_type` names a direct/private chat.
#[must_use]
pub fn is_dm_chat_type(chat_type: &str) -> bool {
    matches!(
        chat_type.trim().to_ascii_lowercase().as_str(),
        "dm" | "direct" | "private"
    )
}

/// Build the session key for a source, mirroring upstream `build_session_key` for the
/// shapes Matrix sessions use.
#[must_use]
pub fn build_session_key(source: &SessionSource, config: &SessionConfig) -> String {
    let is_dm = source.chat_type == "dm";
    let thread_id = source
        .thread_id
        .as_deref()
        .filter(|value| !value.is_empty());
    let chat_type_slot = source.chat_type.as_str();
    let isolate_user = if is_dm {
        source.chat_id.is_empty()
    } else {
        config.group_sessions_per_user
            && (thread_id.is_none() || config.thread_sessions_per_user)
            && !source.shared_session
    };
    let participant = source.participant();
    let include_participant = isolate_user && !participant.is_empty();

    let mut parts = vec![
        "agent:main".to_owned(),
        source.platform.clone(),
        chat_type_slot.to_owned(),
    ];
    if !source.chat_id.is_empty() {
        parts.push(source.chat_id.clone());
    }
    let mut user_part = Vec::new();
    if include_participant {
        user_part.push(participant.to_owned());
    }
    let mut thread_part = Vec::new();
    if let Some(thread_id) = thread_id {
        thread_part.push(thread_id.to_owned());
    }
    if is_dm {
        parts.append(&mut user_part);
        parts.append(&mut thread_part);
    } else {
        parts.append(&mut thread_part);
        parts.append(&mut user_part);
    }
    parts.join(":")
}

/// Whether `key` is the lane of `lane`'s user alone: `...:<room>[:<thread>]:<user>`.
///
/// `system:*` opened a handoff or cron thread and is no member.
#[must_use]
pub fn is_per_user_matrix_key(key: &str, lane: &SessionSource) -> bool {
    let room = lane.chat_id.as_str();
    let thread = lane.thread_text();
    let user = lane.user_id.as_str();
    if room.is_empty() || user.is_empty() || user.starts_with(SYSTEM_USER_PREFIX) {
        return false;
    }
    let mut suffix = Vec::new();
    suffix.push(room);
    if !thread.is_empty() {
        suffix.push(thread);
    }
    suffix.push(user);
    key.ends_with(&format!(":{}", suffix.join(":")))
}

/// Whether a non-DM session is shared by every participant, mirroring `build_session_key`.
#[must_use]
pub fn is_shared_multi_user_session(source: &SessionSource, config: &SessionConfig) -> bool {
    if source.chat_type == "dm" {
        return false;
    }
    if source.shared_session {
        return true;
    }
    let isolated = if source
        .thread_id
        .as_deref()
        .is_some_and(|value| !value.is_empty())
    {
        config.thread_sessions_per_user
    } else {
        config.group_sessions_per_user
    };
    !isolated
}

fn same_dm_origin(current: &SessionSource, origin: &SessionSource) -> bool {
    if !current.chat_id.is_empty() {
        return true;
    }
    let current_participant = current.participant();
    let origin_participant = origin.participant();
    !current_participant.is_empty() && current_participant == origin_participant
}

fn same_non_dm_origin(
    current: &SessionSource,
    origin: &SessionSource,
    config: SessionConfig,
) -> bool {
    if is_shared_multi_user_session(origin, &config) {
        return true;
    }
    let current_participant = current.participant();
    let origin_participant = origin.participant();
    if origin_participant.is_empty() && current.shared_session {
        return true;
    }
    !current_participant.is_empty() && current_participant == origin_participant
}

fn telegram_private_chat_owner(
    platform: &str,
    chat_type: &str,
    chat_id: &str,
    user_id: &str,
) -> Option<(String, String)> {
    if platform != "telegram" || !chat_type.trim().eq_ignore_ascii_case("dm") {
        return None;
    }
    if chat_id.is_empty() || user_id.is_empty() {
        return None;
    }
    Some((chat_id.to_owned(), user_id.to_owned()))
}

fn private_topic_lanes_of_one_chat(current: &SessionSource, origin: &SessionSource) -> bool {
    let mine = telegram_private_chat_owner(
        &current.platform,
        &current.chat_type,
        &current.chat_id,
        &current.user_id,
    );
    let theirs = telegram_private_chat_owner(
        &origin.platform,
        &origin.chat_type,
        &origin.chat_id,
        &origin.user_id,
    );
    mine.is_some() && mine == theirs
}

/// Whether `origin` is the caller's own lane on every adapter, Matrix included.
///
/// Per-participant sessions remain participant-scoped; only an explicitly shared
/// group or thread is shared.
#[must_use]
pub fn same_origin_chat(
    current: Option<&SessionSource>,
    origin: Option<&SessionSource>,
    config: &SessionConfig,
) -> bool {
    let (Some(current), Some(origin)) = (current, origin) else {
        return false;
    };
    if current.platform != origin.platform || current.chat_id != origin.chat_id {
        return false;
    }
    if private_topic_lanes_of_one_chat(current, origin) {
        return true;
    }
    if current.thread_text() != origin.thread_text() {
        return false;
    }
    let chat_type = current.chat_type.to_ascii_lowercase();
    if is_dm_chat_type(&chat_type) {
        if current.platform == MATRIX_PLATFORM && !is_dm_chat_type(&origin.chat_type) {
            return same_non_dm_origin(current, origin, *config);
        }
        return same_dm_origin(current, origin);
    }
    same_non_dm_origin(current, origin, *config)
        && (!chat_type.trim().is_empty() || same_dm_origin(current, origin))
}

/// Whether the stored key of `row` isolates one participant.
///
/// `Some(true)` when the key carries a participant slot, `Some(false)` when the
/// key is keyed on the room or thread alone, and `None` when the key has a shape
/// this port does not recognize or was never recorded. A direct-message key
/// places the participant before the thread; every other key places it last.
fn stored_key_isolates_participant(row: &StoredSessionRow) -> Option<bool> {
    if row.session_key.is_empty() {
        return None;
    }
    let thread = row.thread_id.as_deref().filter(|value| !value.is_empty());
    let mut prefix = format!("agent:main:{}:{}", row.source, row.chat_type);
    if !row.chat_id.is_empty() {
        prefix.push(':');
        prefix.push_str(&row.chat_id);
    }
    let rest = row.session_key.strip_prefix(&prefix).map(str::to_owned)?;
    // A participant slot is a colon-prefixed, non-empty segment.
    let isolates = |segment: &str| segment.starts_with(':') && segment.len() > 1;
    if row.chat_type == "dm" {
        let segment = match thread {
            Some(thread) => rest.strip_suffix(thread).map(str::to_owned)?,
            None => rest,
        };
        return Some(isolates(&segment));
    }
    let segment = match thread {
        Some(thread) => rest
            .strip_prefix(':')
            .and_then(|after_colon| after_colon.strip_prefix(thread))
            .map(str::to_owned)?,
        None => rest,
    };
    if segment.is_empty() {
        return Some(false);
    }
    if isolates(&segment) {
        return Some(true);
    }
    None
}

/// Whether the stored lane is shared by every participant, judged from its key.
///
/// The key the row was last written under records how the lane was used, so a
/// room-keyed lane stays shared after the room moves to per-user sessions, and a
/// participant-keyed lane stays isolated after the room moves to shared sessions.
/// Without a recorded key the current setting decides.
fn stored_lane_is_shared(row: &StoredSessionRow, config: SessionConfig) -> bool {
    match stored_key_isolates_participant(row) {
        Some(isolated) => !isolated,
        None => !config.group_sessions_per_user,
    }
}

/// Reconstruct the Matrix lane a stored row was last used on.
///
/// Rows of another platform and missing rows return `None`.
#[must_use]
pub fn stored_matrix_lane(
    row: Option<&StoredSessionRow>,
    config: &SessionConfig,
) -> Option<StoredMatrixLane> {
    let row = row?;
    if row.source != MATRIX_PLATFORM {
        return None;
    }
    let lane = SessionSource {
        platform: MATRIX_PLATFORM.to_owned(),
        chat_id: row.chat_id.clone(),
        chat_type: row.chat_type.clone(),
        user_id: row.user_id.clone(),
        thread_id: row.thread_id.clone(),
        shared_session: stored_lane_is_shared(row, *config),
        ..SessionSource::default()
    };
    Some(StoredMatrixLane {
        lane,
        key: row.session_key.clone(),
    })
}

/// Whether a stored Matrix lane belongs to the caller's own lane.
///
/// Another member's per-user session stays theirs after the room was switched to
/// shared sessions.
#[must_use]
pub fn same_matrix_lane(
    source: &SessionSource,
    stored: Option<&StoredMatrixLane>,
    config: &SessionConfig,
) -> bool {
    let Some(stored) = stored else {
        return false;
    };
    if !same_origin_chat(Some(source), Some(&stored.lane), config) {
        return false;
    }
    stored.lane.user_id == source.user_id || !is_per_user_matrix_key(&stored.key, &stored.lane)
}

/// Outcome of the static part of the `--cross-room` ownership check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CrossRoomDecision {
    /// The caller may bring the session onto their lane without a membership query.
    Allowed,
    /// The caller may never bring the session onto their lane.
    Denied,
    /// The opener reached their session from another room; the homeserver must confirm
    /// the caller is still a member of `room_id`.
    RequiresMembership {
        /// Room whose membership must be confirmed.
        room_id: String,
        /// User whose membership is checked.
        user_id: String,
    },
}

/// Decide whether `--cross-room` may bring a session (its live `origin` and `stored`
/// lane) onto the caller's Matrix lane.
///
/// Allowed for a configured admin, the caller's own Matrix session in any room they
/// are still joined to, or a session of this room keyed on the room rather than on a
/// participant (a DM room, a shared room, or a shared thread).
#[must_use]
pub fn matrix_cross_room_decision(
    source: &SessionSource,
    origin: Option<&SessionSource>,
    stored: Option<&StoredMatrixLane>,
    config: &SessionConfig,
    is_admin: bool,
) -> CrossRoomDecision {
    if is_admin {
        return CrossRoomDecision::Allowed;
    }
    let caller = source.user_id.as_str();
    let Some(stored) = stored else {
        return CrossRoomDecision::Denied;
    };
    if caller.is_empty() {
        return CrossRoomDecision::Denied;
    }
    let lane = &stored.lane;
    let opened =
        caller == lane.user_id || origin.is_some_and(|origin| caller == origin.user_id.as_str());
    if is_per_user_matrix_key(&stored.key, lane) && lane.user_id != caller {
        return CrossRoomDecision::Denied;
    }
    if lane.chat_id.is_empty() || lane.chat_id != source.chat_id {
        if !opened || lane.chat_id.is_empty() {
            return CrossRoomDecision::Denied;
        }
        return CrossRoomDecision::RequiresMembership {
            room_id: lane.chat_id.clone(),
            user_id: caller.to_owned(),
        };
    }
    if opened {
        return CrossRoomDecision::Allowed;
    }
    if is_dm_chat_type(&lane.chat_type) {
        return if is_dm_chat_type(&source.chat_type) {
            CrossRoomDecision::Allowed
        } else {
            CrossRoomDecision::Denied
        };
    }
    if is_shared_multi_user_session(lane, config) {
        CrossRoomDecision::Allowed
    } else {
        CrossRoomDecision::Denied
    }
}

/// Resolve a [`CrossRoomDecision`], querying room membership when the decision needs it.
///
/// The membership callback represents the homeserver query; a missing adapter or a
/// failed query returns `false` from the callback and refuses the resume.
pub async fn matrix_cross_room_allowed<S, Fut>(decision: CrossRoomDecision, is_joined: S) -> bool
where
    S: FnOnce(String, String) -> Fut,
    Fut: Future<Output = bool>,
{
    match decision {
        CrossRoomDecision::Allowed => true,
        CrossRoomDecision::Denied => false,
        CrossRoomDecision::RequiresMembership { room_id, user_id } => {
            is_joined(room_id, user_id).await
        }
    }
}

/// Render the refusal for a session owned by another user or chat.
///
/// Names no room and never suggests `--cross-room`.
#[must_use]
pub fn blocked_not_owner_reply(name: &str) -> String {
    format!(
        "⚠️ /resume blocked: '**{name}**' belongs to a different user or chat. \
         You can only resume sessions from this chat."
    )
}

/// Render the reply for a session that does not exist.
#[must_use]
pub fn resume_not_found_reply(name: &str) -> String {
    format!("\u{26a0}\u{fe0f} /resume: No session found matching '**{name}**'.")
}

/// Render the reply for a session the caller may not resume.
///
/// The same words as for one that does not exist, or any caller could learn
/// which titles and ids other people's sessions have. A configured admin, who
/// can list every session with `/resume all`, is told the real reason.
#[must_use]
pub fn resume_refused_reply(name: &str, is_admin: bool) -> String {
    if is_admin {
        blocked_not_owner_reply(name)
    } else {
        resume_not_found_reply(name)
    }
}

/// Render the refusal for a Matrix session that needs `--cross-room` and lacks a room origin.
#[must_use]
pub fn matrix_blocked_no_origin_reply(name: &str) -> String {
    format!(
        "⚠️ Matrix /resume blocked: this named session has no recorded room origin, so Hermes will \
         not resume it inside the current room by default. Use `/resume --cross-room {name}` if \
         you intentionally want to cross room boundaries."
    )
}

/// Render the refusal for a Matrix session belonging to a different room.
#[must_use]
pub fn matrix_blocked_other_room_reply(name: &str, room: &str) -> String {
    format!(
        "⚠️ Matrix /resume blocked: that session belongs to a different Matrix room ({room}). \
         Use `/resume --cross-room {name}` if you intentionally want to resume it here."
    )
}

/// Inputs to one `/resume <name>` ownership decision.
#[derive(Debug, Clone)]
pub struct ResumeTarget<'a> {
    /// Caller's normalized source.
    pub source: &'a SessionSource,
    /// Requested session name or title, echoed only after ownership is proven or on a
    /// generic refusal.
    pub name: &'a str,
    /// Live origin of the target session, when the session is currently routed.
    pub live_origin: Option<&'a SessionSource>,
    /// Persisted row of the target session, when available.
    pub stored_row: Option<&'a StoredSessionRow>,
    /// Whether `--all` was requested.
    pub allow_all: bool,
    /// Whether `--cross-room` was requested.
    pub allow_cross_room: bool,
    /// Whether the caller is a configured admin.
    pub is_admin: bool,
    /// Sharing settings used to judge the stored lane.
    pub config: &'a SessionConfig,
}

fn persisted_row_proves_owner(
    source: &SessionSource,
    row: &StoredSessionRow,
    config: SessionConfig,
) -> bool {
    let caller_uid = source.user_id.as_str();
    if caller_uid.is_empty() {
        return false;
    }
    let row_thread = row.thread_id.as_deref().unwrap_or("");
    if row.source != source.platform
        || row_thread != source.thread_text()
        || row.chat_id != source.chat_id
    {
        return false;
    }
    let chat_type = source.chat_type.to_ascii_lowercase();
    if is_dm_chat_type(&chat_type) {
        return row.user_id == caller_uid;
    }
    let lane = SessionSource {
        platform: row.source.clone(),
        chat_id: row.chat_id.clone(),
        chat_type: row.chat_type.clone(),
        user_id: row.user_id.clone(),
        thread_id: row.thread_id.clone(),
        shared_session: stored_lane_is_shared(row, config),
        ..SessionSource::default()
    };
    if is_shared_multi_user_session(&lane, &config) {
        return true;
    }
    row.user_id == caller_uid
}

/// Whether a non-Matrix resume target belongs to the caller's own origin.
#[must_use]
pub fn non_matrix_target_allowed(
    source: &SessionSource,
    live_origin: Option<&SessionSource>,
    stored_row: Option<&StoredSessionRow>,
    config: &SessionConfig,
) -> bool {
    if let Some(origin) = live_origin {
        return same_origin_chat(Some(source), Some(origin), config);
    }
    stored_row.is_some_and(|row| persisted_row_proves_owner(source, row, *config))
}

/// Return the refusal reply for `/resume <name>`, or `None` when the caller may resume.
///
/// For Matrix callers the decision examines the live origin and the stored lane; every
/// refusal a non-admin receives reads like a missing session, so naming another
/// participant's session by title or id confirms nothing. A configured admin, who can
/// list every session, is told the real reason. For other platforms, an admin `--all` or
/// `--cross-room` override allows the target, otherwise ownership must be proven.
pub async fn resume_access_denied_reply<S, Fut>(
    target: &ResumeTarget<'_>,
    is_joined: S,
) -> Option<String>
where
    S: FnOnce(String, String) -> Fut,
    Fut: Future<Output = bool>,
{
    if target.source.platform == MATRIX_PLATFORM {
        let stored = stored_matrix_lane(target.stored_row, target.config);
        if target.live_origin.is_some()
            && same_matrix_lane(target.source, stored.as_ref(), target.config)
        {
            return None;
        }
        let decision = matrix_cross_room_decision(
            target.source,
            target.live_origin,
            stored.as_ref(),
            target.config,
            target.is_admin,
        );
        let allowed = matrix_cross_room_allowed(decision, is_joined).await;
        if !allowed {
            return Some(resume_refused_reply(target.name, target.is_admin));
        }
        if target.allow_cross_room {
            return None;
        }
        return match (target.live_origin, stored.as_ref()) {
            (Some(origin), Some(stored)) if stored.lane.chat_id == origin.chat_id => {
                let room = origin
                    .chat_name
                    .as_deref()
                    .filter(|name| !name.is_empty())
                    .unwrap_or(origin.chat_id.as_str());
                Some(matrix_blocked_other_room_reply(target.name, room))
            }
            _ => Some(matrix_blocked_no_origin_reply(target.name)),
        };
    }
    if (target.allow_all || target.allow_cross_room) && target.is_admin {
        return None;
    }
    if non_matrix_target_allowed(
        target.source,
        target.live_origin,
        target.stored_row,
        target.config,
    ) {
        return None;
    }
    Some(resume_refused_reply(target.name, target.is_admin))
}

/// Whether one listing row is visible to the caller.
///
/// Matrix rows require a live origin on the caller's lane, decided by the stored lane's
/// key, so another member's per-user session stays hidden after a room is shared.
#[must_use]
pub fn resume_row_visible(
    source: &SessionSource,
    live_origin: Option<&SessionSource>,
    stored_row: Option<&StoredSessionRow>,
    allow_all: bool,
    is_admin: bool,
    config: &SessionConfig,
) -> bool {
    if allow_all && is_admin {
        return true;
    }
    if source.platform == MATRIX_PLATFORM {
        if live_origin.is_none() {
            return false;
        }
        let stored = stored_matrix_lane(stored_row, config);
        return same_matrix_lane(source, stored.as_ref(), config);
    }
    non_matrix_target_allowed(source, live_origin, stored_row, config)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::pedantic)]
mod tests {
    use super::*;

    fn mx_user(name: &str, server: &str) -> String {
        [String::new(), format!("{name}:{server}")].join("@")
    }

    fn alice() -> String {
        mx_user("alice", "example.org")
    }

    fn bob() -> String {
        mx_user("bob", "example.org")
    }

    fn room_a() -> String {
        "!projectA:example.org".to_owned()
    }

    fn room_b() -> String {
        "!projectB:example.org".to_owned()
    }

    fn source_a() -> SessionSource {
        SessionSource::matrix(room_a(), "group", alice()).with_chat_name("Project A")
    }

    fn caller_b(user_id: String) -> SessionSource {
        SessionSource::matrix(room_b(), "group", user_id).with_chat_name("Project B")
    }

    fn row_for(entry_id: &str, source: &SessionSource, key: &str) -> StoredSessionRow {
        StoredSessionRow::new(
            entry_id,
            source.platform.clone(),
            source.user_id.clone(),
            source.chat_id.clone(),
            source.chat_type.clone(),
            source.thread_id.clone(),
            key,
        )
    }

    async fn denied_async(target: &ResumeTarget<'_>, joined: bool) -> Option<String> {
        resume_access_denied_reply(target, |_room, _user| async move { joined }).await
    }

    #[test]
    fn session_key_follows_room_and_participant_sharing() {
        let config = SessionConfig::default();
        let alice_source = source_a();
        let bob_source = SessionSource {
            user_id: bob(),
            ..source_a()
        };
        let alice_key = build_session_key(&alice_source, &config);
        let bob_key = build_session_key(&bob_source, &config);
        assert_ne!(alice_key, bob_key);
        assert!(alice_key.ends_with(&format!(":{}", alice())));
        assert_eq!(
            build_session_key(
                &alice_source,
                &SessionConfig {
                    group_sessions_per_user: false,
                    ..config
                }
            ),
            build_session_key(
                &bob_source,
                &SessionConfig {
                    group_sessions_per_user: false,
                    ..config
                }
            )
        );
    }

    #[test]
    fn same_room_resume_follows_the_room_session_key() {
        for per_user in [true, false] {
            let config = SessionConfig {
                group_sessions_per_user: per_user,
                thread_sessions_per_user: false,
            };
            let alice_source = source_a();
            let bob_source = SessionSource {
                user_id: bob(),
                ..source_a()
            };
            let key = build_session_key(&alice_source, &config);
            let stored_row = row_for("session-alice", &alice_source, &key);
            let stored = stored_matrix_lane(Some(&stored_row), &config);
            assert_eq!(
                same_matrix_lane(&bob_source, stored.as_ref(), &config),
                !per_user
            );
            assert_eq!(
                same_origin_chat(Some(&bob_source), Some(&alice_source), &config),
                !per_user
            );
            assert!(same_origin_chat(
                Some(&bob_source),
                Some(&bob_source),
                &config
            ));
        }
    }

    #[test]
    fn cross_thread_same_room_is_blocked_without_cross_room() {
        let config = SessionConfig::default();
        let caller = source_a().with_thread("thread-a");
        let victim = source_a().with_thread("thread-b");
        assert!(!same_origin_chat(Some(&caller), Some(&victim), &config));
    }

    #[tokio::test]
    async fn cross_room_resume_reaches_only_callers_own_session() {
        let config = SessionConfig::default();
        let owner_source = source_a();
        let key = build_session_key(&owner_source, &config);
        let stored_row = row_for("session-a", &owner_source, &key);
        for live in [true, false] {
            for (caller, allowed) in [(alice(), true), (bob(), false)] {
                let caller_b = caller_b(caller);
                let target = ResumeTarget {
                    source: &caller_b,
                    name: "Project A Plan",
                    live_origin: live.then_some(&owner_source),
                    stored_row: Some(&stored_row),
                    allow_all: false,
                    allow_cross_room: true,
                    is_admin: false,
                    config: &config,
                };
                let denied = denied_async(&target, true).await;
                assert_eq!(denied.is_none(), allowed);
                if let Some(reply) = denied {
                    assert!(!reply.contains("Cross-room resume"));
                }
            }
        }
    }

    #[tokio::test]
    async fn cross_room_resume_stays_on_matrix_sessions() {
        let config = SessionConfig::default();
        let caller = caller_b(alice());
        let telegram = SessionSource::other_platform("telegram", "4242", "dm", alice());
        let stored_row = StoredSessionRow::new(
            "session-t",
            "telegram",
            alice(),
            "4242",
            "dm",
            None,
            "agent:main:telegram:dm:4242",
        );
        let target = ResumeTarget {
            source: &caller,
            name: "Private notes",
            live_origin: Some(&telegram),
            stored_row: Some(&stored_row),
            allow_all: false,
            allow_cross_room: true,
            is_admin: false,
            config: &config,
        };
        let reply = denied_async(&target, true).await;
        assert!(reply.is_some_and(|text| text.contains("No session found")));
    }

    #[tokio::test]
    async fn other_users_session_takes_a_configured_admin() {
        let config = SessionConfig::default();
        let owner_source = source_a();
        let key = build_session_key(&owner_source, &config);
        let stored_row = row_for("session-a", &owner_source, &key);
        let caller = caller_b(bob());
        for (is_admin, allowed) in [(true, true), (false, false)] {
            let target = ResumeTarget {
                source: &caller,
                name: "Project A Plan",
                live_origin: Some(&owner_source),
                stored_row: Some(&stored_row),
                allow_all: false,
                allow_cross_room: true,
                is_admin,
                config: &config,
            };
            assert_eq!(denied_async(&target, true).await.is_none(), allowed);
        }
    }

    #[tokio::test]
    async fn earlier_session_of_a_shared_room_stays_reachable() {
        let config = SessionConfig {
            group_sessions_per_user: false,
            thread_sessions_per_user: false,
        };
        let alice_source = source_a();
        let bob_source = SessionSource {
            user_id: bob(),
            ..source_a()
        };
        let key = build_session_key(&alice_source, &config);
        let stored_row = row_for("session-old", &alice_source, &key);
        let target = ResumeTarget {
            source: &bob_source,
            name: "Old plan",
            live_origin: None,
            stored_row: Some(&stored_row),
            allow_all: false,
            allow_cross_room: true,
            is_admin: false,
            config: &config,
        };
        assert!(denied_async(&target, true).await.is_none());
    }

    #[tokio::test]
    async fn room_keyed_session_needs_the_same_room() {
        let config = SessionConfig::default();
        let alice_id = alice();
        let cases = [
            ("dm", Some("$handoff"), "system:handoff", true, true),
            ("dm", None, alice_id.as_str(), true, true),
            ("group", Some("$cron"), "system:cron", true, true),
            ("group", None, alice_id.as_str(), true, false),
            ("dm", Some("$handoff"), "system:handoff", false, false),
            ("group", Some("$cron"), "system:cron", false, false),
        ];
        for (chat_type, thread, opener, same_room, allowed) in cases {
            for live in [true, false] {
                let bob_source = SessionSource::matrix(room_a(), chat_type, bob());
                let target_chat = if same_room { room_a() } else { room_b() };
                let target_source = SessionSource {
                    platform: MATRIX_PLATFORM.to_owned(),
                    chat_id: target_chat,
                    chat_type: chat_type.to_owned(),
                    user_id: opener.to_owned(),
                    thread_id: thread.map(str::to_owned),
                    ..SessionSource::default()
                };
                let stored_row = StoredSessionRow::new(
                    "session-t",
                    MATRIX_PLATFORM,
                    opener,
                    target_source.chat_id.clone(),
                    chat_type,
                    thread.map(str::to_owned),
                    String::new(),
                );
                let target = ResumeTarget {
                    source: &bob_source,
                    name: "Plan",
                    live_origin: live.then_some(&target_source),
                    stored_row: Some(&stored_row),
                    allow_all: false,
                    allow_cross_room: true,
                    is_admin: false,
                    config: &config,
                };
                assert_eq!(
                    denied_async(&target, true).await.is_none(),
                    allowed,
                    "chat_type={chat_type} thread={thread:?} same_room={same_room}"
                );
            }
        }
    }

    #[tokio::test]
    async fn room_size_change_gives_no_member_another_members_sessions() {
        let config = SessionConfig::default();
        for live in [true, false] {
            for flag in [false, true] {
                for (then, now) in [("dm", "group"), ("group", "dm")] {
                    for (caller, allowed) in [(bob(), false), (alice(), true)] {
                        let alice_then = SessionSource::matrix(room_a(), then, alice());
                        let caller_now = SessionSource::matrix(room_a(), now, caller);
                        let alice_key = build_session_key(&alice_then, &config);
                        let stored_row = row_for("session-t", &alice_then, &alice_key);
                        let target = ResumeTarget {
                            source: &caller_now,
                            name: "Plan",
                            live_origin: live.then_some(&alice_then),
                            stored_row: Some(&stored_row),
                            allow_all: false,
                            allow_cross_room: flag,
                            is_admin: false,
                            config: &config,
                        };
                        let expected = allowed && (live || flag);
                        assert_eq!(denied_async(&target, true).await.is_none(), expected);
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn cross_room_resume_without_proof_is_refused() {
        let config = SessionConfig::default();
        for (user_id, unreadable) in [(None, false), (Some(alice()), true)] {
            let caller = caller_b(user_id.unwrap_or_default());
            let stored_row = if unreadable {
                None
            } else {
                Some(StoredSessionRow::new(
                    "session-a",
                    MATRIX_PLATFORM,
                    "",
                    room_a(),
                    "group",
                    None,
                    String::new(),
                ))
            };
            let target = ResumeTarget {
                source: &caller,
                name: "Project A Plan",
                live_origin: None,
                stored_row: stored_row.as_ref(),
                allow_all: false,
                allow_cross_room: true,
                is_admin: false,
                config: &config,
            };
            assert!(denied_async(&target, true).await.is_some());
        }
    }

    #[tokio::test]
    async fn refusal_for_another_users_session_names_no_room_and_no_flag() {
        let config = SessionConfig::default();
        let owner_source = source_a().with_chat_name("Project A");
        let key = build_session_key(&owner_source, &config);
        let stored_row = row_for("session-a", &owner_source, &key);
        let caller = caller_b(bob());
        let target = ResumeTarget {
            source: &caller,
            name: "sprint-plan",
            live_origin: Some(&owner_source),
            stored_row: Some(&stored_row),
            allow_all: false,
            allow_cross_room: false,
            is_admin: false,
            config: &config,
        };
        let reply = denied_async(&target, true).await.unwrap_or_default();
        assert!(reply.contains("No session found"), "{reply}");
        assert!(!reply.contains("Project A"));
        assert!(!reply.contains(&room_a()));
        assert!(!reply.contains("--cross-room"));
    }

    #[tokio::test]
    async fn cross_room_from_another_room_needs_membership() {
        let cases = [
            ("group", Some("$auto"), false),
            ("group", None, false),
            ("group", None, true),
            ("group", Some("$auto"), true),
            ("dm", None, false),
            ("", None, false),
        ];
        for (chat_type, thread, group_per_user) in cases {
            for live in [true, false] {
                for (joined, allowed) in [(true, true), (false, false)] {
                    let opened = SessionSource::matrix(room_a(), chat_type, alice());
                    let opened = match thread {
                        Some(thread) => opened.with_thread(thread),
                        None => opened,
                    };
                    let cfg = SessionConfig {
                        group_sessions_per_user: group_per_user,
                        thread_sessions_per_user: false,
                    };
                    let key = build_session_key(&opened, &cfg);
                    let stored_row = row_for("session-a", &opened, &key);
                    let caller = caller_b(alice());
                    let target = ResumeTarget {
                        source: &caller,
                        name: "Plan",
                        live_origin: live.then_some(&opened),
                        stored_row: Some(&stored_row),
                        allow_all: false,
                        allow_cross_room: true,
                        is_admin: false,
                        config: &cfg,
                    };
                    assert_eq!(
                        denied_async(&target, joined).await.is_none(),
                        allowed,
                        "chat_type={chat_type:?} thread={thread:?} group_per_user={group_per_user}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn cross_room_from_another_thread_of_same_room_asks_no_membership() {
        let config = SessionConfig::default();
        let opened = source_a().with_thread("$auto");
        let caller = source_a().with_thread("$other");
        let key = build_session_key(&opened, &config);
        let stored_row = row_for("session-a", &opened, &key);
        let target = ResumeTarget {
            source: &caller,
            name: "Plan",
            live_origin: Some(&opened),
            stored_row: Some(&stored_row),
            allow_all: false,
            allow_cross_room: true,
            is_admin: false,
            config: &config,
        };
        assert!(denied_async(&target, false).await.is_none());
    }

    #[tokio::test]
    async fn per_user_session_stays_private_after_room_is_shared() {
        for live in [true, false] {
            for flag in [false, true] {
                for now_type in ["group", "dm"] {
                    for thread in [None, Some("$t")] {
                        let alice_source = match thread {
                            Some(thread) => source_a().with_thread(thread),
                            None => source_a(),
                        };
                        let bob_source = SessionSource {
                            user_id: bob(),
                            chat_type: now_type.to_owned(),
                            ..alice_source.clone()
                        };
                        let private_config = SessionConfig {
                            group_sessions_per_user: true,
                            thread_sessions_per_user: true,
                        };
                        let key = build_session_key(&alice_source, &private_config);
                        let stored_row = row_for("session-alice", &alice_source, &key);
                        let shared_config = SessionConfig {
                            group_sessions_per_user: false,
                            thread_sessions_per_user: false,
                        };
                        let target = ResumeTarget {
                            source: &bob_source,
                            name: "Alice notes",
                            live_origin: live.then_some(&alice_source),
                            stored_row: Some(&stored_row),
                            allow_all: false,
                            allow_cross_room: flag,
                            is_admin: false,
                            config: &shared_config,
                        };
                        assert!(!resume_row_visible(
                            &bob_source,
                            live.then_some(&alice_source),
                            Some(&stored_row),
                            false,
                            false,
                            &shared_config
                        ));
                        assert!(denied_async(&target, true).await.is_some());
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn room_shared_session_stays_shared_after_the_room_becomes_per_user() {
        let shared_then = SessionConfig {
            group_sessions_per_user: false,
            thread_sessions_per_user: false,
        };
        let per_user_now = SessionConfig {
            group_sessions_per_user: true,
            thread_sessions_per_user: true,
        };
        for with_thread in [false, true] {
            let opener = match with_thread {
                true => source_a().with_thread("$t"),
                false => source_a(),
            };
            let shared_key = build_session_key(&opener, &shared_then);
            let stored_row = row_for("session-old", &opener, &shared_key);
            let lane = stored_matrix_lane(Some(&stored_row), &per_user_now).expect("lane");
            assert!(
                lane.lane.shared_session,
                "a key without a participant slot stays shared: thread={with_thread}"
            );
            for live in [true, false] {
                for member in [bob(), alice()] {
                    let caller = SessionSource {
                        user_id: member.clone(),
                        ..opener.clone()
                    };
                    let target = ResumeTarget {
                        source: &caller,
                        name: "Plan",
                        live_origin: live.then_some(&opener),
                        stored_row: Some(&stored_row),
                        allow_all: false,
                        allow_cross_room: true,
                        is_admin: false,
                        config: &per_user_now,
                    };
                    assert!(
                        denied_async(&target, true).await.is_none(),
                        "thread={with_thread} live={live} member={member}"
                    );
                    assert_eq!(
                        resume_row_visible(
                            &caller,
                            live.then_some(&opener),
                            Some(&stored_row),
                            false,
                            false,
                            &per_user_now
                        ),
                        live,
                        "thread={with_thread} live={live} member={member}"
                    );
                }
            }

            // The other direction keeps a participant-keyed lane isolated.
            let private_key = build_session_key(&opener, &per_user_now);
            let private_row = row_for("session-alice", &opener, &private_key);
            let private_lane = stored_matrix_lane(Some(&private_row), &shared_then).expect("lane");
            assert!(
                !private_lane.lane.shared_session,
                "a key with a participant slot stays isolated: thread={with_thread}"
            );
            assert_eq!(
                stored_key_isolates_participant(&private_row),
                Some(true),
                "thread={with_thread}"
            );
            assert_eq!(
                stored_key_isolates_participant(&stored_row),
                Some(false),
                "thread={with_thread}"
            );
        }
        // A row without a recorded key falls back to the current setting.
        let unkeyed = StoredSessionRow::new(
            "session-unkeyed",
            MATRIX_PLATFORM,
            alice(),
            room_a(),
            "group",
            None,
            String::new(),
        );
        assert_eq!(stored_key_isolates_participant(&unkeyed), None);
        assert!(
            !stored_matrix_lane(Some(&unkeyed), &per_user_now)
                .expect("lane")
                .lane
                .shared_session
        );
        assert!(
            stored_matrix_lane(Some(&unkeyed), &shared_then)
                .expect("lane")
                .lane
                .shared_session
        );
        // A key of an unrecognized shape falls back to the current setting too.
        let odd = StoredSessionRow::new(
            "session-odd",
            MATRIX_PLATFORM,
            alice(),
            room_a(),
            "group",
            None,
            "agent:other:shape".to_owned(),
        );
        assert_eq!(stored_key_isolates_participant(&odd), None);
        assert!(
            !stored_matrix_lane(Some(&odd), &per_user_now)
                .expect("lane")
                .lane
                .shared_session
        );
    }

    #[tokio::test]
    async fn thread_of_shared_room_is_shared_whatever_thread_setting() {
        for live in [true, false] {
            for was_per_user in [false, true] {
                let alice_source = source_a().with_thread("$t");
                let bob_source = SessionSource {
                    user_id: bob(),
                    ..alice_source.clone()
                };
                let old_cfg = SessionConfig {
                    group_sessions_per_user: was_per_user,
                    thread_sessions_per_user: true,
                };
                let new_cfg = SessionConfig {
                    group_sessions_per_user: false,
                    thread_sessions_per_user: true,
                };
                let key = build_session_key(&alice_source, &old_cfg);
                let stored_row = row_for("session-old", &alice_source, &key);
                let visible = resume_row_visible(
                    &bob_source,
                    live.then_some(&alice_source),
                    Some(&stored_row),
                    false,
                    false,
                    &new_cfg,
                );
                let target = ResumeTarget {
                    source: &bob_source,
                    name: "Plan",
                    live_origin: live.then_some(&alice_source),
                    stored_row: Some(&stored_row),
                    allow_all: false,
                    allow_cross_room: true,
                    is_admin: false,
                    config: &new_cfg,
                };
                assert_eq!(visible, live && !was_per_user);
                assert_eq!(denied_async(&target, true).await.is_none(), !was_per_user);
            }
        }
    }

    #[test]
    fn listing_shows_only_routed_sessions_of_callers_lane() {
        let config = SessionConfig::default();
        let alice_source = source_a();
        let key = build_session_key(&alice_source, &config);
        let stored_row = row_for("session-a", &alice_source, &key);
        assert!(resume_row_visible(
            &alice_source,
            Some(&alice_source),
            Some(&stored_row),
            false,
            false,
            &config
        ));
        assert!(!resume_row_visible(
            &alice_source,
            None,
            Some(&stored_row),
            false,
            false,
            &config
        ));
    }

    #[tokio::test]
    async fn shared_room_carried_session_stays_with_its_members() {
        let private_config = SessionConfig {
            group_sessions_per_user: true,
            thread_sessions_per_user: false,
        };
        let shared_config = SessionConfig {
            group_sessions_per_user: false,
            thread_sessions_per_user: false,
        };
        let alice_source = source_a();
        let bob_source = SessionSource {
            user_id: bob(),
            ..source_a()
        };
        let alice_private_key = build_session_key(&alice_source, &private_config);
        let shared_key = build_session_key(&alice_source, &shared_config);
        assert_ne!(alice_private_key, shared_key);
        let carried_row = row_for("session-plan", &alice_source, &shared_key);
        assert_eq!(
            stored_matrix_lane(Some(&carried_row), &shared_config)
                .expect("lane")
                .key,
            shared_key
        );
        let target = ResumeTarget {
            source: &bob_source,
            name: "Plan",
            live_origin: Some(&alice_source),
            stored_row: Some(&carried_row),
            allow_all: false,
            allow_cross_room: false,
            is_admin: false,
            config: &shared_config,
        };
        assert!(denied_async(&target, false).await.is_none());
        let elsewhere = caller_b(bob());
        let cross_room = ResumeTarget {
            source: &elsewhere,
            name: "Plan",
            live_origin: Some(&alice_source),
            stored_row: Some(&carried_row),
            allow_all: false,
            allow_cross_room: true,
            is_admin: false,
            config: &shared_config,
        };
        assert!(
            denied_async(&cross_room, false)
                .await
                .is_some_and(|reply| reply.contains("No session found"))
        );
        let owner_source = caller_b(alice());
        let owner_elsewhere = ResumeTarget {
            source: &owner_source,
            name: "Plan",
            live_origin: Some(&alice_source),
            stored_row: Some(&carried_row),
            allow_all: false,
            allow_cross_room: true,
            is_admin: false,
            config: &shared_config,
        };
        assert!(
            denied_async(&owner_elsewhere, false)
                .await
                .is_some_and(|reply| reply.contains("No session found"))
        );
        assert!(denied_async(&owner_elsewhere, true).await.is_none());
        let shared_lane = stored_matrix_lane(Some(&carried_row), &shared_config).expect("lane");
        assert!(same_matrix_lane(
            &bob_source,
            Some(&shared_lane),
            &shared_config
        ));
    }
}
