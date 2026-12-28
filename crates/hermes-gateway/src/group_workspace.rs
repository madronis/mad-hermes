//! A folder picked in a Group Chat belongs to that Group Chat's own member sessions.
//!
//! Upstream keeps a room's working directory as one `room.workspace_set` event in
//! the room's own log (`groups.workspace.set`; commits `592bee29c4a`, `c4ffb4bd742`,
//! and `e03d78e5167`), so the choice never reaches a profile's private Bot Chat or
//! its shared notes. The folder is read as of the message that opened a discussion
//! and applied to each member's frozen policy before its turn is admitted: a move
//! that fails refuses the turn, which never runs against the previous project.
//!
//! This module is the pure part of that contract. It reads no store and owns no
//! session: the caller hands it the room state it read and receives the event to
//! append or the mutation to run. Everything here fails closed: a room without
//! its runtime service, a path that cannot be resolved, a producer that never
//! proved it can apply the folder, or a frozen policy that cannot be read all
//! refuse the change instead of guessing.

#![forbid(unsafe_code)]

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use thiserror::Error;
use uuid::Uuid;

/// The JSON-RPC method that forwards a room folder to the gateway owning the room.
pub const GROUPS_WORKSPACE_SET_METHOD: &str = "groups.workspace.set";

/// The kind of the room event that stores a room's working directory.
pub const ROOM_WORKSPACE_SET_EVENT_KIND: &str = "room.workspace_set";

/// The reply field by which a member session's producer proves it applies a room folder.
pub const SUPPORTS_ROOM_WORKSPACE: &str = "supports_room_workspace";

const TERMINAL_CWD: &str = "TERMINAL_CWD";
const TERMINAL_ENV: &str = "TERMINAL_ENV";
const TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE: &str = "TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE";
const MOVE_REQUEST_ID_PREFIX: &str = "room-workspace:";
/// One attempt plus a single retry, planned again from fresh state.
const PREPARE_ATTEMPTS: usize = 2;

/// Why a Group Chat workspace change was refused.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RoomWorkspaceError {
    /// The room's runtime service is missing, or a member's producer never proved it
    /// applies a room folder, so nothing can prove the change is safe.
    #[error("the room's runtime service is unavailable; runtime coordination is required")]
    RuntimeCoordinationRequired,
    /// A request field is unusable.
    #[error("invalid params: `{field}`")]
    InvalidParams {
        /// The refused field.
        field: &'static str,
    },
    /// The event id was already used for a different room change.
    #[error("event ID already used for a different room change")]
    EventConflict,
    /// A member turn is running, blocked, or waiting on a person.
    #[error("a member turn is running or waiting; the change is refused")]
    SessionBusy,
    /// Only a Group Chat member session may take the room's folder.
    #[error("this session is not a Group Chat member")]
    PermissionDenied,
    /// The member could not enter the room's folder and never submitted its turn.
    #[error("the member could not enter the room's folder; the turn was not submitted")]
    WorkspaceUnavailable,
    /// The stored room workspace cannot be read as a working directory.
    #[error("the stored Group Chat workspace is invalid")]
    InvalidStoredWorkspace,
    /// Another gateway owns this room.
    #[error("this Group Chat is managed by another gateway")]
    NotLocalAuthority,
}

impl RoomWorkspaceError {
    /// The bounded wire code of the refusal, named as upstream names its reasons.
    #[must_use]
    pub const fn reason(&self) -> &'static str {
        match self {
            Self::RuntimeCoordinationRequired => "runtime_coordination_required",
            Self::InvalidParams { .. } => "invalid_params",
            Self::EventConflict => "event_conflict",
            Self::SessionBusy => "session_busy",
            Self::PermissionDenied => "permission_denied",
            Self::WorkspaceUnavailable => "workspace_unavailable",
            Self::InvalidStoredWorkspace => "invalid_stored_workspace",
            Self::NotLocalAuthority => "authority_conflict",
        }
    }
}

/// Whether a stored working directory is absolute in the spelling its writer used.
///
/// A stored cwd records where a session was created, not where this host may run
/// it, so the check never asks this host's `Path`: a Unix path starts with `/`,
/// and a Windows path is `C:\` or `C:/` below an ASCII drive letter, or a UNC
/// share `\\server\share` or deeper. A relative, drive-relative (`C:hermes`),
/// drive-less rooted (`\Users\x`), empty, or NUL-containing path is refused, so a
/// migrated room stays readable and its owner can replace a foreign path.
#[must_use]
pub fn is_stored_cwd_absolute(cwd: &str) -> bool {
    if cwd.is_empty() || cwd.contains('\0') {
        return false;
    }
    if cwd.starts_with('/') {
        return true;
    }
    let bytes = cwd.as_bytes();
    let drive_rooted = bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && matches!(bytes[2], b'\\' | b'/');
    drive_rooted || unc_share(bytes)
}

/// Whether `bytes` is `\\server\share` or deeper: a server and a share after two
/// leading backslashes, with either separator between the server and the share.
fn unc_share(bytes: &[u8]) -> bool {
    let Some(rest) = bytes.strip_prefix(b"\\\\") else {
        return false;
    };
    let Some(sep) = rest.iter().position(|byte| matches!(*byte, b'\\' | b'/')) else {
        return false;
    };
    let server = &rest[..sep];
    let share = &rest[sep + 1..];
    !server.is_empty() && !share.is_empty()
}

/// The room's working directory as one stored `room.workspace_set` payload names it.
///
/// An absent event yields `None`, which leaves existing member sessions untouched.
/// An empty string is the explicit reset to each member's own default. Any other
/// value must be an absolute path spelled as [`is_stored_cwd_absolute`] accepts.
///
/// # Errors
///
/// [`RoomWorkspaceError::InvalidStoredWorkspace`] when the payload is not an
/// object, lacks a string `cwd`, or stores a NUL-containing or relative path.
pub fn read_room_workspace(
    latest_payload: Option<&Value>,
) -> Result<Option<String>, RoomWorkspaceError> {
    let Some(payload) = latest_payload else {
        return Ok(None);
    };
    let Some(cwd) = payload.get("cwd").and_then(Value::as_str) else {
        return Err(RoomWorkspaceError::InvalidStoredWorkspace);
    };
    if cwd.is_empty() || is_stored_cwd_absolute(cwd) {
        Ok(Some(cwd.to_owned()))
    } else {
        Err(RoomWorkspaceError::InvalidStoredWorkspace)
    }
}

/// One stored room event as far as a workspace change reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoredRoomEvent<'a> {
    /// The event's kind.
    pub kind: &'a str,
    /// The event's payload.
    pub payload: &'a Value,
}

/// The room driver's status for one room.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RoomDriverStatus {
    /// A member turn is running.
    pub working: bool,
    /// A member waits on a person's decision.
    pub blocked: bool,
    /// Approvals or questions waiting for a person.
    pub pending_actions: usize,
}

impl RoomDriverStatus {
    /// Whether a member turn is running, blocked, or waiting on a person.
    #[must_use]
    pub const fn is_busy(self) -> bool {
        self.working || self.blocked || self.pending_actions > 0
    }
}

/// The room state one workspace change is validated against.
#[derive(Debug)]
pub struct RoomWorkspaceState<'a> {
    /// Whether the room's live runtime service answered; without it nothing can
    /// prove the room idle.
    pub service_available: bool,
    /// Whether this gateway owns the room.
    pub local_authority: bool,
    /// The room's member records, each with an optional `target` of kind `peer`.
    pub members: &'a [Value],
    /// The event already stored under the request's event id, if any.
    pub previous_event: Option<StoredRoomEvent<'a>>,
    /// The room driver's status.
    pub driver_status: RoomDriverStatus,
}

/// Whether a member's session runs on another machine.
fn is_peer_target(member: &Value) -> bool {
    member
        .get("target")
        .and_then(|target| target.get("kind"))
        .and_then(Value::as_str)
        == Some("peer")
}

/// Validate a room folder change and give the `room.workspace_set` payload to append.
///
/// `cwd` is the requested folder; the empty string resets every member to its own
/// default. A non-empty folder must be absolute on this host and is stored in its
/// canonical spelling.
///
/// When `previous_event` is `Some`, an `Ok` means the change is already stored and
/// the caller appends nothing. A retry therefore still succeeds after the folder
/// vanished or a turn started, but only for the very same change. No profile's
/// private chat or shared notes is touched.
///
/// # Errors
///
/// [`RoomWorkspaceError::RuntimeCoordinationRequired`] without a runtime service,
/// [`RoomWorkspaceError::NotLocalAuthority`] when another gateway owns the room,
/// [`RoomWorkspaceError::InvalidParams`] with field `cwd` when every member is a
/// peer target or the folder is unusable, [`RoomWorkspaceError::EventConflict`]
/// when the event id names another change, and [`RoomWorkspaceError::SessionBusy`]
/// for a new change while a member turn runs.
pub fn validate_and_apply_room_workspace(
    room: &RoomWorkspaceState<'_>,
    cwd: &str,
) -> Result<Value, RoomWorkspaceError> {
    if !room.service_available {
        return Err(RoomWorkspaceError::RuntimeCoordinationRequired);
    }
    if !room.local_authority {
        return Err(RoomWorkspaceError::NotLocalAuthority);
    }
    // Members on this machine work in the folder; one on another machine keeps its own.
    if room.members.iter().all(is_peer_target) {
        return Err(RoomWorkspaceError::InvalidParams { field: "cwd" });
    }
    if cwd.contains('\0') {
        return Err(RoomWorkspaceError::InvalidParams { field: "cwd" });
    }
    let normalized = if cwd.is_empty() {
        String::new()
    } else {
        normalize_cwd(cwd)?
    };
    let payload = json!({ "cwd": normalized });
    if let Some(previous) = room.previous_event {
        if previous.kind != ROOM_WORKSPACE_SET_EVENT_KIND || previous.payload != &payload {
            return Err(RoomWorkspaceError::EventConflict);
        }
        return Ok(payload);
    }
    // A first-time change must still be able to take effect.
    if !normalized.is_empty() && !Path::new(&normalized).is_dir() {
        return Err(RoomWorkspaceError::InvalidParams { field: "cwd" });
    }
    if room.driver_status.is_busy() {
        return Err(RoomWorkspaceError::SessionBusy);
    }
    Ok(payload)
}

/// The canonical spelling of an absolute, non-empty `cwd`.
fn normalize_cwd(cwd: &str) -> Result<String, RoomWorkspaceError> {
    let invalid = || RoomWorkspaceError::InvalidParams { field: "cwd" };
    if !Path::new(cwd).is_absolute() {
        return Err(invalid());
    }
    canonical_spelling(Path::new(cwd))
        .and_then(|path| path.into_os_string().into_string().ok())
        .ok_or_else(invalid)
}

/// The canonical spelling of the longest existing prefix of `path`, with the
/// remaining components appended as written.
///
/// Upstream resolves without requiring the leaf to exist, so a folder that
/// vanished after a lost response still compares equal to the change that stored
/// it. `None` when not even the root resolves.
fn canonical_spelling(path: &Path) -> Option<PathBuf> {
    let mut ancestor = path;
    let mut tail: Vec<&OsStr> = Vec::new();
    loop {
        if let Ok(canonical) = fs::canonicalize(ancestor) {
            let mut resolved = hermes_security::strip_windows_verbatim_drive(&canonical);
            for component in tail.iter().rev() {
                resolved.push(component);
            }
            return Some(resolved);
        }
        tail.push(ancestor.file_name()?);
        ancestor = ancestor.parent()?;
    }
}

/// Whether a terminal works in the session's host cwd: the local backend, or docker
/// mounting it at `/workspace`. `ssh`, `modal`, and the other sandboxes resolve
/// their own cwd.
#[must_use]
pub fn terminal_uses_host_cwd(terminal: &Value) -> bool {
    let named_backend = setting_text(terminal, TERMINAL_ENV);
    let backend = named_backend.as_deref().unwrap_or("local");
    let mounts = matches!(
        setting_text(terminal, TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE).as_deref(),
        Some("1" | "true" | "yes" | "on")
    );
    backend == "local" || (backend == "docker" && mounts)
}

/// The comparable text of one terminal setting, read as upstream reads
/// `str(value or "")`: an absent, null, false, zero, or empty value is unset, and a
/// container reads as text that names no backend and no flag.
fn setting_text(terminal: &Value, key: &str) -> Option<String> {
    let value = terminal.get(key)?;
    let text = match value {
        Value::Null | Value::Bool(false) => String::new(),
        Value::String(text) => text.clone(),
        Value::Bool(true) => "True".to_owned(),
        Value::Number(number) if number.as_f64() == Some(0.0) => String::new(),
        Value::Number(number) => number.to_string(),
        Value::Array(values) if values.is_empty() => String::new(),
        Value::Object(fields) if fields.is_empty() => String::new(),
        Value::Array(_) | Value::Object(_) => value.to_string(),
    };
    (!text.is_empty()).then(|| text.trim().to_lowercase())
}

/// The terminal scope a member session holds after moving to `new_cwd`.
///
/// An ordinary chat, or a terminal that works in the session's host cwd, follows
/// the move: `TERMINAL_CWD` becomes `new_cwd`. An isolated sandboxed terminal of a
/// Group Chat member (`policy_source == "bot_room"`) keeps its own `TERMINAL_CWD`.
///
/// One repair is made for it: when an older move copied the host path
/// (`policy_cwd`) into the sandbox, that path is stripped, and the profile default
/// `TERMINAL_CWD` is restored only when the default names the same `TERMINAL_ENV`,
/// is not a host-cwd terminal, and holds a non-empty path. Every other field,
/// credentials and backend included, is left untouched.
///
/// `None` when the frozen `terminal` is not a JSON object: a scope that cannot be
/// read is never guessed.
#[must_use]
pub fn workspace_terminal_scope(
    policy_source: &str,
    policy_cwd: &str,
    new_cwd: &str,
    terminal: &Value,
    profile_defaults: &Value,
) -> Option<Value> {
    let mut scope = terminal.as_object()?.clone();
    if policy_source != "bot_room" || terminal_uses_host_cwd(terminal) {
        scope.insert(TERMINAL_CWD.to_owned(), Value::String(new_cwd.to_owned()));
        return Some(Value::Object(scope));
    }
    if terminal.get(TERMINAL_CWD) != Some(&Value::String(policy_cwd.to_owned())) {
        return Some(Value::Object(scope));
    }
    scope.remove(TERMINAL_CWD);
    if let Some(cwd) = restorable_default_cwd(terminal, profile_defaults) {
        scope.insert(TERMINAL_CWD.to_owned(), cwd);
    }
    Some(Value::Object(scope))
}

/// The profile default `TERMINAL_CWD` to restore into an isolated terminal: the
/// default must name the same `TERMINAL_ENV`, not be a host-cwd terminal, and
/// hold a non-empty path.
fn restorable_default_cwd(terminal: &Value, profile_defaults: &Value) -> Option<Value> {
    let same_env = profile_defaults.get(TERMINAL_ENV) == terminal.get(TERMINAL_ENV);
    let isolated = !terminal_uses_host_cwd(profile_defaults);
    let cwd = profile_defaults.get(TERMINAL_CWD)?;
    (same_env && isolated && cwd.as_str().is_some_and(|text| !text.is_empty())).then(|| cwd.clone())
}

/// A member session as one workspace move plans against it.
#[derive(Debug)]
pub struct MemberSession<'a> {
    /// The member's session id.
    pub session_id: &'a str,
    /// The runtime revision a workspace mutation must expect.
    pub runtime_revision: u64,
    /// The runtime generation a workspace mutation must expect.
    pub runtime_generation: u64,
    /// The session's source; `bot_room` marks a Group Chat member.
    pub source: &'a str,
    /// The session's current working directory.
    pub cwd: &'a str,
    /// The session's frozen terminal scope.
    pub terminal: &'a Value,
}

/// The change a member session must commit to work in the room's folder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceMove {
    /// The member's session id.
    pub session_id: String,
    /// A fresh request id for this one attempt.
    pub request_id: String,
    /// The runtime revision the mutation must still find.
    pub expected_revision: u64,
    /// The runtime generation the mutation must still find.
    pub expected_generation: u64,
    /// The directory the session moves to.
    pub cwd: String,
}

/// Plan the move that puts `member` in the room's folder.
///
/// `room_workspace` is the room's folder as of the opening message. `None` means
/// the room never selected one, so nothing moves. An empty string resets the
/// member to `profile_default_cwd`. Nothing moves when the member already works in
/// the folder with the terminal scope the move would produce.
///
/// # Errors
///
/// [`RoomWorkspaceError::WorkspaceUnavailable`] when the target is not an existing
/// absolute directory or the frozen terminal cannot be read, and
/// [`RoomWorkspaceError::PermissionDenied`] when the session is not a Group Chat
/// member (`bot_room`).
pub fn plan_member_workspace_move(
    room_workspace: Option<&str>,
    member: &MemberSession<'_>,
    profile_default_cwd: &str,
    profile_defaults: &Value,
) -> Result<Option<WorkspaceMove>, RoomWorkspaceError> {
    let Some(room_workspace) = room_workspace else {
        return Ok(None);
    };
    // An explicit reset uses the same profile-scoped default as session creation.
    let target = if room_workspace.is_empty() {
        profile_default_cwd
    } else {
        room_workspace
    };
    let path = Path::new(target);
    if !path.is_absolute() || !path.is_dir() {
        return Err(RoomWorkspaceError::WorkspaceUnavailable);
    }
    if member.source != "bot_room" {
        return Err(RoomWorkspaceError::PermissionDenied);
    }
    let scope = workspace_terminal_scope(
        member.source,
        member.cwd,
        target,
        member.terminal,
        profile_defaults,
    )
    .ok_or(RoomWorkspaceError::WorkspaceUnavailable)?;
    if member.cwd == target && *member.terminal == scope {
        return Ok(None);
    }
    Ok(Some(WorkspaceMove {
        session_id: member.session_id.to_owned(),
        request_id: format!("{MOVE_REQUEST_ID_PREFIX}{}", Uuid::new_v4().simple()),
        expected_revision: member.runtime_revision,
        expected_generation: member.runtime_generation,
        cwd: target.to_owned(),
    }))
}

/// Why the mutation that commits a workspace move did not apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MutationRefusal {
    /// The session's runtime revision moved on: a competing write landed first.
    RevisionConflict,
    /// The session's runtime generation was replaced, so the plan is stale.
    StaleGeneration,
    /// The mutation guard refused the write, such as a lost turn lease.
    GuardRefusal,
    /// A competing write owns the session.
    SessionBusy,
    /// The mutation's payload names no usable directory.
    InvalidParams,
    /// The session could not enter the directory.
    WorkspaceUnavailable,
    /// The caller may not mutate this session.
    PermissionDenied,
}

impl MutationRefusal {
    /// Whether the plan went stale, which one fresh plan may heal.
    const fn went_stale(self) -> bool {
        matches!(self, Self::RevisionConflict | Self::StaleGeneration)
    }

    /// What the refusal means for the turn, which is never submitted.
    const fn into_room_error(self) -> RoomWorkspaceError {
        match self {
            Self::RevisionConflict
            | Self::StaleGeneration
            | Self::GuardRefusal
            | Self::SessionBusy => RoomWorkspaceError::SessionBusy,
            Self::InvalidParams | Self::WorkspaceUnavailable => {
                RoomWorkspaceError::WorkspaceUnavailable
            }
            Self::PermissionDenied => RoomWorkspaceError::PermissionDenied,
        }
    }
}

/// The member session a room folder is committed to, read fresh for every attempt.
pub trait WorkspaceCommit {
    /// Plan the move from the session's current state; `None` when nothing needs
    /// to move.
    ///
    /// # Errors
    ///
    /// A refusal of the plan itself, carried to the caller unchanged.
    fn plan(&mut self) -> Result<Option<WorkspaceMove>, RoomWorkspaceError>;

    /// Commit one planned move.
    ///
    /// # Errors
    ///
    /// Why the mutation did not apply; it is never retried unless the plan went
    /// stale.
    fn apply(&mut self, mv: &WorkspaceMove) -> Result<(), MutationRefusal>;
}

/// Commit a member's room folder before its turn is admitted, retrying once.
///
/// Each attempt plans from the session's fresh state. A revision or generation
/// conflict is retried once; a later conflict, a session-busy refusal, or a
/// mutation-guard refusal means a competing write won before admission, so the
/// turn is refused as [`RoomWorkspaceError::SessionBusy`] and the driver may
/// requeue. An unusable folder refuses it as
/// [`RoomWorkspaceError::WorkspaceUnavailable`]. In every case the turn is never
/// left to run against the previous project.
///
/// # Errors
///
/// [`RoomWorkspaceError`] describing the refusal that stopped preparation.
pub fn run_prepare_workspace_with_single_retry(
    commit: &mut impl WorkspaceCommit,
) -> Result<(), RoomWorkspaceError> {
    for attempt in 0..PREPARE_ATTEMPTS {
        let Some(mv) = commit.plan()? else {
            return Ok(());
        };
        let refusal = match commit.apply(&mv) {
            Ok(()) => return Ok(()),
            Err(refusal) => refusal,
        };
        // Only a stale plan is retried, once, from the session's fresh state.
        if !refusal.went_stale() || attempt + 1 >= PREPARE_ATTEMPTS {
            return Err(refusal.into_room_error());
        }
    }
    Err(RoomWorkspaceError::SessionBusy)
}

/// Whether the producer on the other end of a member session can apply the room's
/// folder.
///
/// A producer proves it only by answering `create`, `resume`, or `resolve_exact`
/// with `supports_room_workspace: true`. The proof travels over the private
/// socket, never in the producer's own envelope, so an older daemon is never asked
/// to apply a folder it cannot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OwnerProducerCapability {
    /// Whether the producer answered `supports_room_workspace: true`.
    supports_room_workspace: bool,
}

impl OwnerProducerCapability {
    /// A producer that has proved nothing.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether the producer proved it applies a room folder.
    #[must_use]
    pub const fn supports_room_workspace(self) -> bool {
        self.supports_room_workspace
    }

    /// Record the producer's answer to `create`, `resume`, or `resolve_exact` and
    /// give the reply back without the capability field.
    ///
    /// A missing reply changes nothing. Only an explicit `true` proves support; a
    /// reply that is not an object proves nothing and clears a proof given earlier.
    pub fn record_session_reply(&mut self, reply: Option<Value>) -> Option<Value> {
        match reply {
            None => None,
            Some(Value::Object(mut fields)) => {
                self.supports_room_workspace =
                    fields.remove(SUPPORTS_ROOM_WORKSPACE) == Some(Value::Bool(true));
                Some(Value::Object(fields))
            }
            Some(other) => {
                self.supports_room_workspace = false;
                Some(other)
            }
        }
    }

    /// Refuse a `submit` for a room that has a folder when the producer never
    /// proved it can apply one.
    ///
    /// # Errors
    ///
    /// [`RoomWorkspaceError::RuntimeCoordinationRequired`] when the room has a
    /// folder and the producer is unsupported.
    pub const fn check_submit(
        self,
        room_workspace: Option<&str>,
    ) -> Result<(), RoomWorkspaceError> {
        if self.supports_room_workspace || room_workspace.is_none() {
            Ok(())
        } else {
            Err(RoomWorkspaceError::RuntimeCoordinationRequired)
        }
    }
}

/// Give the producer's reply to `submit` to the driver, or the refusal it carries.
///
/// The private socket carries proof of a refusal that happened before admission as
/// an exact reply object; any other reply, including a missing one, stays
/// ambiguous.
///
/// # Errors
///
/// [`RoomWorkspaceError::WorkspaceUnavailable`] when the producer answered
/// `{"refused_before_submit": "workspace_unavailable"}`, and
/// [`RoomWorkspaceError::SessionBusy`] when it answered
/// `{"not_admitted": "session_busy"}`.
pub fn producer_submit_reply(reply: Value) -> Result<Value, RoomWorkspaceError> {
    if reply == json!({ "refused_before_submit": "workspace_unavailable" }) {
        return Err(RoomWorkspaceError::WorkspaceUnavailable);
    }
    if reply == json!({ "not_admitted": "session_busy" }) {
        return Err(RoomWorkspaceError::SessionBusy);
    }
    Ok(reply)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::collections::VecDeque;
    use std::fs;
    use std::path::Path;

    use serde_json::json;
    use tempfile::tempdir;

    use super::*;

    fn canonical(path: &Path) -> String {
        hermes_security::strip_windows_verbatim_drive(&fs::canonicalize(path).unwrap())
            .to_str()
            .unwrap()
            .to_owned()
    }

    fn local_member(name: &str) -> Value {
        json!({ "member_id": name, "target": { "kind": "local", "profile": name } })
    }

    fn peer_member(name: &str) -> Value {
        json!({ "member_id": name, "target": { "kind": "peer", "peer_id": name } })
    }

    fn room<'a>(
        members: &'a [Value],
        previous_event: Option<(&'a str, &'a Value)>,
        driver_status: RoomDriverStatus,
    ) -> RoomWorkspaceState<'a> {
        RoomWorkspaceState {
            service_available: true,
            local_authority: true,
            members,
            previous_event: previous_event.map(|(kind, payload)| StoredRoomEvent { kind, payload }),
            driver_status,
        }
    }

    fn busy_status() -> RoomDriverStatus {
        RoomDriverStatus {
            working: true,
            blocked: true,
            pending_actions: 2,
        }
    }

    fn member<'a>(source: &'a str, cwd: &'a str, terminal: &'a Value) -> MemberSession<'a> {
        MemberSession {
            session_id: "member-session",
            runtime_revision: 7,
            runtime_generation: 3,
            source,
            cwd,
            terminal,
        }
    }

    fn assert_planned_move(actual: Option<WorkspaceMove>, cwd: &str) -> WorkspaceMove {
        let planned = actual.expect("expected workspace move");
        let expected = planned_move(cwd);
        assert_eq!(planned.session_id, expected.session_id);
        assert_eq!(planned.expected_revision, expected.expected_revision);
        assert_eq!(planned.expected_generation, expected.expected_generation);
        assert_eq!(planned.cwd, expected.cwd);
        assert!(planned.request_id.starts_with(MOVE_REQUEST_ID_PREFIX));
        planned
    }

    fn planned_move(cwd: &str) -> WorkspaceMove {
        WorkspaceMove {
            session_id: "member-session".to_owned(),
            request_id: format!("{MOVE_REQUEST_ID_PREFIX}{}", Uuid::new_v4().simple()),
            expected_revision: 7,
            expected_generation: 3,
            cwd: cwd.to_owned(),
        }
    }

    /// A member session whose planned moves and refusals are scripted in order.
    struct ScriptedCommit {
        plans: VecDeque<Option<WorkspaceMove>>,
        refusals: VecDeque<MutationRefusal>,
        attempts: Vec<String>,
    }

    impl WorkspaceCommit for ScriptedCommit {
        fn plan(&mut self) -> Result<Option<WorkspaceMove>, RoomWorkspaceError> {
            Ok(self.plans.pop_front().flatten())
        }

        fn apply(&mut self, mv: &WorkspaceMove) -> Result<(), MutationRefusal> {
            self.attempts.push(mv.request_id.clone());
            match self.refusals.pop_front() {
                Some(refusal) => Err(refusal),
                None => Ok(()),
            }
        }
    }

    fn scripted(plans: &[Option<WorkspaceMove>], refusals: &[MutationRefusal]) -> ScriptedCommit {
        ScriptedCommit {
            plans: plans.iter().cloned().collect(),
            refusals: refusals.to_vec().into(),
            attempts: Vec::new(),
        }
    }

    #[test]
    fn the_method_event_kind_and_capability_field_keep_their_wire_names() {
        assert_eq!(GROUPS_WORKSPACE_SET_METHOD, "groups.workspace.set");
        assert_eq!(ROOM_WORKSPACE_SET_EVENT_KIND, "room.workspace_set");
        assert_eq!(SUPPORTS_ROOM_WORKSPACE, "supports_room_workspace");
    }

    #[test]
    fn reasons_are_bounded_wire_codes() {
        let reasons = [
            (
                RoomWorkspaceError::RuntimeCoordinationRequired,
                "runtime_coordination_required",
            ),
            (
                RoomWorkspaceError::InvalidParams { field: "cwd" },
                "invalid_params",
            ),
            (RoomWorkspaceError::EventConflict, "event_conflict"),
            (RoomWorkspaceError::SessionBusy, "session_busy"),
            (RoomWorkspaceError::PermissionDenied, "permission_denied"),
            (
                RoomWorkspaceError::WorkspaceUnavailable,
                "workspace_unavailable",
            ),
            (
                RoomWorkspaceError::InvalidStoredWorkspace,
                "invalid_stored_workspace",
            ),
            (RoomWorkspaceError::NotLocalAuthority, "authority_conflict"),
        ];
        for (error, reason) in reasons {
            assert_eq!(error.reason(), reason, "{error}");
            assert!(!error.to_string().is_empty(), "{error}");
        }
    }

    #[test]
    fn a_stored_cwd_is_absolute_in_either_spelling() {
        for absolute in [
            "/",
            "/home/user",
            "//server/share/posix",
            "C:\\Users\\user",
            "C:/Users/user",
            "c:\\",
            "Z:/q",
            "\\\\server\\share",
            "\\\\server\\share\\dir",
            "\\\\server\\share\\",
            "\\\\server/share",
            "\\\\server/share/dir",
            "//server\\share",
        ] {
            assert!(is_stored_cwd_absolute(absolute), "{absolute:?}");
        }
        for refused in [
            "",
            "relative",
            "./relative",
            "../relative",
            "C:hermes",
            "C:",
            "\\Users\\user",
            "\\\\",
            "\\\\server",
            "\\\\server\\",
            "\\\\server/",
            "\\\\/share",
            "1:\\hermes",
            "é:/hermes",
            "/home/\0",
            "C:\\\0",
        ] {
            assert!(!is_stored_cwd_absolute(refused), "{refused:?}");
        }
    }

    #[test]
    fn the_room_workspace_reads_an_absent_event_a_reset_and_a_path() {
        assert_eq!(read_room_workspace(None), Ok(None));
        assert_eq!(
            read_room_workspace(Some(&json!({ "cwd": "" }))),
            Ok(Some(String::new()))
        );
        assert_eq!(
            read_room_workspace(Some(&json!({ "cwd": "/home/user", "extra": 1 }))),
            Ok(Some("/home/user".to_owned()))
        );
        assert_eq!(
            read_room_workspace(Some(&json!({ "cwd": "C:\\Users\\user" }))),
            Ok(Some("C:\\Users\\user".to_owned()))
        );
    }

    #[test]
    fn a_stored_workspace_that_is_not_an_absolute_path_fails_closed() {
        for invalid in [
            Value::Null,
            json!([]),
            json!("{}"),
            json!({ "project": "/home/user" }),
            json!({ "cwd": null }),
            json!({ "cwd": 7 }),
            json!({ "cwd": "relative" }),
            json!({ "cwd": "C:hermes" }),
            json!({ "cwd": "/home/\0" }),
        ] {
            assert_eq!(
                read_room_workspace(Some(&invalid)),
                Err(RoomWorkspaceError::InvalidStoredWorkspace),
                "{invalid}"
            );
        }
    }

    #[test]
    fn a_change_fails_closed_without_a_service_or_the_local_authority() {
        let members = [local_member("alice")];
        let target = tempdir().unwrap();
        let cwd = canonical(target.path());

        let mut state = room(&members, None, RoomDriverStatus::default());
        state.service_available = false;
        assert_eq!(
            validate_and_apply_room_workspace(&state, &cwd),
            Err(RoomWorkspaceError::RuntimeCoordinationRequired)
        );
        state.service_available = true;
        state.local_authority = false;
        assert_eq!(
            validate_and_apply_room_workspace(&state, &cwd),
            Err(RoomWorkspaceError::NotLocalAuthority)
        );
    }

    #[test]
    fn a_folder_needs_a_member_on_this_machine() {
        let target = tempdir().unwrap();
        let cwd = canonical(target.path());
        let refused = RoomWorkspaceError::InvalidParams { field: "cwd" };

        let peers = [peer_member("bob"), peer_member("carol")];
        assert_eq!(
            validate_and_apply_room_workspace(
                &room(&peers, None, RoomDriverStatus::default()),
                &cwd
            ),
            Err(refused.clone())
        );
        // A room with no member at all has nobody to work in the folder either.
        assert_eq!(
            validate_and_apply_room_workspace(&room(&[], None, RoomDriverStatus::default()), &cwd),
            Err(refused)
        );
        let mixed = [peer_member("bob"), local_member("alice")];
        assert_eq!(
            validate_and_apply_room_workspace(
                &room(&mixed, None, RoomDriverStatus::default()),
                &cwd
            ),
            Ok(json!({ "cwd": cwd }))
        );
        // A member without a target record is on this machine.
        let untethered = [json!({ "member_id": "alice" })];
        assert!(
            validate_and_apply_room_workspace(
                &room(&untethered, None, RoomDriverStatus::default()),
                &cwd
            )
            .is_ok()
        );
    }

    #[test]
    fn nul_relative_missing_and_file_paths_are_refused() {
        let base = tempdir().unwrap();
        fs::write(base.path().join("notes.txt"), "not a folder").unwrap();
        let file = canonical(&base.path().join("notes.txt"));
        let refused = RoomWorkspaceError::InvalidParams { field: "cwd" };

        let members = [local_member("alice")];
        for cwd in [
            format!("{}\0", canonical(base.path())),
            "relative/project".to_owned(),
            format!("{}/missing", canonical(base.path())),
            file,
        ] {
            let state = room(&members, None, RoomDriverStatus::default());
            assert_eq!(
                validate_and_apply_room_workspace(&state, &cwd),
                Err(refused.clone()),
                "{cwd:?}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_folder_is_stored_in_its_canonical_spelling() {
        use std::os::unix::fs::symlink;

        let real = tempdir().unwrap();
        let links = tempdir().unwrap();
        let link = links.path().join("link");
        symlink(real.path(), &link).unwrap();

        let members = [local_member("alice")];
        let state = room(&members, None, RoomDriverStatus::default());
        let stored = validate_and_apply_room_workspace(&state, link.to_str().unwrap()).unwrap();
        assert_eq!(stored, json!({ "cwd": canonical(real.path()) }));
        assert_ne!(stored["cwd"], link.to_str().unwrap());
    }

    #[test]
    fn a_new_change_is_refused_while_a_member_turn_runs_or_waits() {
        let target = tempdir().unwrap();
        let cwd = canonical(target.path());
        let members = [local_member("alice")];
        for status in [
            RoomDriverStatus {
                working: true,
                ..RoomDriverStatus::default()
            },
            RoomDriverStatus {
                blocked: true,
                ..RoomDriverStatus::default()
            },
            RoomDriverStatus {
                pending_actions: 1,
                ..RoomDriverStatus::default()
            },
        ] {
            let state = room(&members, None, status);
            assert_eq!(
                validate_and_apply_room_workspace(&state, &cwd),
                Err(RoomWorkspaceError::SessionBusy),
                "{status:?}"
            );
        }
    }

    #[test]
    fn an_empty_cwd_resets_members_without_a_directory_check() {
        let members = [local_member("alice")];
        let reset = json!({ "cwd": "" });

        let idle = room(&members, None, RoomDriverStatus::default());
        assert_eq!(
            validate_and_apply_room_workspace(&idle, ""),
            Ok(reset.clone())
        );
        // The reset is a new change while a turn runs, and it needs no folder.
        let busy = room(&members, None, busy_status());
        assert_eq!(
            validate_and_apply_room_workspace(&busy, ""),
            Err(RoomWorkspaceError::SessionBusy)
        );
        let stored = room(
            &members,
            Some((ROOM_WORKSPACE_SET_EVENT_KIND, &reset)),
            busy_status(),
        );
        assert_eq!(validate_and_apply_room_workspace(&stored, ""), Ok(reset));
    }

    #[test]
    fn a_retry_of_the_same_change_succeeds_after_the_folder_vanished_or_a_turn_started() {
        let target = tempdir().unwrap();
        let cwd = canonical(target.path());
        let members = [local_member("alice")];
        let idle = room(&members, None, RoomDriverStatus::default());
        let stored = validate_and_apply_room_workspace(&idle, &cwd).unwrap();
        assert_eq!(stored, json!({ "cwd": cwd }));

        fs::remove_dir(target.path()).unwrap();
        let retried = room(
            &members,
            Some((ROOM_WORKSPACE_SET_EVENT_KIND, &stored)),
            busy_status(),
        );
        assert_eq!(
            validate_and_apply_room_workspace(&retried, &cwd),
            Ok(stored.clone())
        );
        // A change that was never stored still cannot take a vanished folder.
        let fresh = room(&members, None, busy_status());
        assert_eq!(
            validate_and_apply_room_workspace(&fresh, &cwd),
            Err(RoomWorkspaceError::InvalidParams { field: "cwd" })
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_retry_spelled_through_a_linked_ancestor_still_matches_the_stored_change() {
        use std::os::unix::fs::symlink;

        let real = tempdir().unwrap();
        let inner = real.path().join("project");
        fs::create_dir(&inner).unwrap();
        let links = tempdir().unwrap();
        let link = links.path().join("link");
        symlink(real.path(), &link).unwrap();
        let members = [local_member("alice")];
        let spelled = link.join("project").to_str().unwrap().to_owned();

        let idle = room(&members, None, RoomDriverStatus::default());
        let stored = validate_and_apply_room_workspace(&idle, &spelled).unwrap();
        assert_eq!(stored, json!({ "cwd": canonical(&inner) }));
        fs::remove_dir(&inner).unwrap();

        let retried = room(
            &members,
            Some((ROOM_WORKSPACE_SET_EVENT_KIND, &stored)),
            busy_status(),
        );
        assert_eq!(
            validate_and_apply_room_workspace(&retried, &spelled),
            Ok(stored)
        );
    }

    #[test]
    fn an_event_id_reused_for_another_change_conflicts() {
        let target = tempdir().unwrap();
        let cwd = canonical(target.path());
        let members = [local_member("alice")];
        for previous in [
            json!({ "cwd": "/somewhere/else" }),
            json!({ "cwd": cwd, "extra": true }),
            json!({ "cwd": "" }),
        ] {
            let state = room(
                &members,
                Some((ROOM_WORKSPACE_SET_EVENT_KIND, &previous)),
                busy_status(),
            );
            assert_eq!(
                validate_and_apply_room_workspace(&state, &cwd),
                Err(RoomWorkspaceError::EventConflict),
                "{previous}"
            );
        }
        let renamed = json!({ "cwd": cwd });
        let state = room(&members, Some(("room.renamed", &renamed)), busy_status());
        assert_eq!(
            validate_and_apply_room_workspace(&state, &cwd),
            Err(RoomWorkspaceError::EventConflict)
        );
    }

    #[test]
    fn a_terminal_uses_the_host_cwd_only_when_local_or_mounting_docker() {
        for host in [
            json!({}),
            json!({ "TERMINAL_ENV": null }),
            json!({ "TERMINAL_ENV": false }),
            json!({ "TERMINAL_ENV": [] }),
            json!({ "TERMINAL_ENV": " Local " }),
            json!({ "TERMINAL_ENV": "docker", "TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE": "YES" }),
            json!({ "TERMINAL_ENV": "docker", "TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE": true }),
            json!({ "TERMINAL_ENV": "docker", "TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE": 1 }),
        ] {
            assert!(terminal_uses_host_cwd(&host), "{host}");
        }
        for isolated in [
            json!({ "TERMINAL_ENV": "ssh" }),
            json!({ "TERMINAL_ENV": "modal" }),
            json!({ "TERMINAL_ENV": "DOCKER" }),
            json!({ "TERMINAL_ENV": "docker", "TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE": "0" }),
            json!({ "TERMINAL_ENV": "docker", "TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE": false }),
            json!({ "TERMINAL_ENV": ["ssh"] }),
        ] {
            assert!(!terminal_uses_host_cwd(&isolated), "{isolated}");
        }
    }

    #[test]
    fn an_ordinary_chat_or_a_host_cwd_terminal_follows_the_move() {
        let local = json!({ "TERMINAL_ENV": "local", "TERMINAL_CWD": "/old" });
        assert_eq!(
            workspace_terminal_scope("gui", "/old", "/new", &local, &json!({})),
            Some(json!({ "TERMINAL_ENV": "local", "TERMINAL_CWD": "/new" }))
        );
        let ssh = json!({ "TERMINAL_ENV": "ssh", "TERMINAL_CWD": "/srv/isolated" });
        // An ordinary chat moves its isolated terminal's cwd with its own.
        assert_eq!(
            workspace_terminal_scope("gui", "/old", "/new", &ssh, &json!({})),
            Some(json!({ "TERMINAL_ENV": "ssh", "TERMINAL_CWD": "/new" }))
        );
        let mounted = json!({ "TERMINAL_ENV": "docker", "TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE": "true", "TERMINAL_CWD": "/workspace" });
        assert_eq!(
            workspace_terminal_scope("bot_room", "/old", "/new", &mounted, &json!({})),
            Some(
                json!({ "TERMINAL_ENV": "docker", "TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE": "true", "TERMINAL_CWD": "/new" })
            )
        );
    }

    #[test]
    fn an_isolated_member_terminal_keeps_its_own_cwd_and_is_repaired() {
        let defaults = json!({ "TERMINAL_ENV": "ssh", "TERMINAL_CWD": "/srv/default" });
        let isolated = json!({ "TERMINAL_ENV": "ssh", "TERMINAL_CWD": "/srv/isolated", "TERMINAL_SSH_HOST": "frozen" });
        assert_eq!(
            workspace_terminal_scope("bot_room", "/old", "/new", &isolated, &defaults),
            Some(isolated.clone())
        );

        // An older move copied the host path into the sandbox: only its directory
        // is restored, and the frozen backend and its credentials stay as they are.
        let legacy =
            json!({ "TERMINAL_ENV": "ssh", "TERMINAL_CWD": "/old", "TERMINAL_SSH_HOST": "frozen" });
        assert_eq!(
            workspace_terminal_scope("bot_room", "/old", "/new", &legacy, &defaults),
            Some(
                json!({ "TERMINAL_ENV": "ssh", "TERMINAL_CWD": "/srv/default", "TERMINAL_SSH_HOST": "frozen" })
            )
        );
        let stripped = json!({ "TERMINAL_ENV": "ssh", "TERMINAL_SSH_HOST": "frozen" });
        assert_eq!(
            workspace_terminal_scope(
                "bot_room",
                "/old",
                "/new",
                &legacy,
                &json!({ "TERMINAL_ENV": "ssh" })
            ),
            Some(stripped.clone())
        );
        for unmatched in [
            json!({ "TERMINAL_ENV": "local", "TERMINAL_CWD": "/srv" }),
            json!({ "TERMINAL_ENV": "docker", "TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE": true, "TERMINAL_CWD": "/srv" }),
            json!({ "TERMINAL_ENV": "ssh", "TERMINAL_CWD": "" }),
            json!({ "TERMINAL_ENV": "ssh", "TERMINAL_CWD": 7 }),
            json!(["not", "a", "scope"]),
        ] {
            assert_eq!(
                workspace_terminal_scope("bot_room", "/old", "/new", &legacy, &unmatched),
                Some(stripped.clone()),
                "{unmatched}"
            );
        }
    }

    #[test]
    fn a_terminal_that_is_not_an_object_is_never_guessed() {
        for frozen in [Value::Null, json!([]), json!("ssh")] {
            assert_eq!(
                workspace_terminal_scope("bot_room", "/old", "/new", &frozen, &json!({})),
                None,
                "{frozen}"
            );
        }
    }

    #[test]
    fn a_room_without_a_folder_never_moves_a_member() {
        let terminal = json!({ "TERMINAL_CWD": "/old" });
        let alice = member("gui", "/old", &terminal);
        assert_eq!(
            plan_member_workspace_move(None, &alice, "/default", &json!({})),
            Ok(None)
        );
    }

    #[test]
    fn an_explicit_reset_moves_the_member_to_the_profile_default() {
        let terminal = json!({ "TERMINAL_ENV": "local", "TERMINAL_CWD": "/old" });
        let alice = member("bot_room", "/old/project", &terminal);
        let base = tempdir().unwrap();
        let default = canonical(base.path());

        let reset = assert_planned_move(
            plan_member_workspace_move(Some(""), &alice, &default, &json!({})).unwrap(),
            &default,
        );
        let explicit = assert_planned_move(
            plan_member_workspace_move(Some(&default), &alice, "/unused", &json!({})).unwrap(),
            &default,
        );
        assert_eq!(explicit.cwd, reset.cwd);
        assert_ne!(explicit.request_id, reset.request_id);
    }

    #[test]
    fn a_folder_that_cannot_be_entered_refuses_the_turn() {
        let terminal = json!({ "TERMINAL_CWD": "/old" });
        let alice = member("bot_room", "/old/project", &terminal);
        let base = tempdir().unwrap();
        fs::write(base.path().join("notes.txt"), "not a folder").unwrap();

        for target in [
            "/missing/room/project".to_owned(),
            "relative/project".to_owned(),
            canonical(&base.path().join("notes.txt")),
            format!("{}\0", canonical(base.path())),
        ] {
            assert_eq!(
                plan_member_workspace_move(Some(&target), &alice, "/default", &json!({})),
                Err(RoomWorkspaceError::WorkspaceUnavailable),
                "{target:?}"
            );
        }
    }

    #[test]
    fn only_a_group_chat_member_takes_the_room_folder() {
        let terminal = json!({ "TERMINAL_CWD": "/old" });
        let target = tempdir().unwrap();
        let cwd = canonical(target.path());
        for source in ["gui", "cron", "bot_room "] {
            let session = member(source, "/old/project", &terminal);
            assert_eq!(
                plan_member_workspace_move(Some(&cwd), &session, "/default", &json!({})),
                Err(RoomWorkspaceError::PermissionDenied),
                "{source}"
            );
        }
    }

    #[test]
    fn a_member_already_in_the_folder_does_not_move() {
        let target = tempdir().unwrap();
        let cwd = canonical(target.path());
        let placed = json!({ "TERMINAL_ENV": "local", "TERMINAL_CWD": cwd });
        let alice = member("bot_room", &cwd, &placed);
        assert_eq!(
            plan_member_workspace_move(Some(&cwd), &alice, "/default", &json!({})),
            Ok(None)
        );

        // The session works in the folder but its terminal does not: it still moves.
        let lagging = json!({ "TERMINAL_ENV": "local", "TERMINAL_CWD": "/old" });
        let bob = member("bot_room", &cwd, &lagging);
        let moved = plan_member_workspace_move(Some(&cwd), &bob, "/default", &json!({})).unwrap();
        assert_planned_move(moved, &cwd);
    }

    #[test]
    fn a_terminal_that_cannot_be_read_refuses_the_move() {
        let target = tempdir().unwrap();
        let cwd = canonical(target.path());
        let alice = member("bot_room", "/old/project", &Value::Null);
        assert_eq!(
            plan_member_workspace_move(Some(&cwd), &alice, "/default", &json!({})),
            Err(RoomWorkspaceError::WorkspaceUnavailable)
        );
    }

    #[test]
    fn a_committed_move_needs_one_attempt_and_no_move_needs_none() {
        let mut commit = scripted(&[Some(planned_move("/room/project"))], &[]);
        assert_eq!(run_prepare_workspace_with_single_retry(&mut commit), Ok(()));
        assert_eq!(commit.attempts.len(), 1);

        let mut idle = scripted(&[None], &[MutationRefusal::GuardRefusal]);
        assert_eq!(run_prepare_workspace_with_single_retry(&mut idle), Ok(()));
        assert!(idle.attempts.is_empty());
    }

    #[test]
    fn a_stale_plan_is_retried_once_from_fresh_state() {
        for stale in [
            MutationRefusal::RevisionConflict,
            MutationRefusal::StaleGeneration,
        ] {
            let mut commit = scripted(
                &[
                    Some(planned_move("/room/first")),
                    Some(planned_move("/room/second")),
                ],
                &[stale],
            );
            assert_eq!(
                run_prepare_workspace_with_single_retry(&mut commit),
                Ok(()),
                "{stale:?}"
            );
            assert_eq!(commit.attempts.len(), 2, "{stale:?}");
            assert_ne!(
                commit.attempts[0], commit.attempts[1],
                "each attempt is its own request"
            );
        }
    }

    #[test]
    fn a_persistent_conflict_or_guard_refusal_is_busy() {
        let plan = [
            Some(planned_move("/room/project")),
            Some(planned_move("/room/project")),
        ];
        for (refusals, attempts) in [
            (
                vec![
                    MutationRefusal::RevisionConflict,
                    MutationRefusal::RevisionConflict,
                ],
                2,
            ),
            (
                vec![
                    MutationRefusal::StaleGeneration,
                    MutationRefusal::RevisionConflict,
                ],
                2,
            ),
            (vec![MutationRefusal::GuardRefusal], 1),
            (vec![MutationRefusal::SessionBusy], 1),
        ] {
            let mut commit = scripted(&plan, &refusals);
            assert_eq!(
                run_prepare_workspace_with_single_retry(&mut commit),
                Err(RoomWorkspaceError::SessionBusy),
                "{refusals:?}"
            );
            assert_eq!(commit.attempts.len(), attempts, "{refusals:?}");
        }
    }

    #[test]
    fn an_unusable_folder_is_refused_before_submit_without_a_retry() {
        let plan = [Some(planned_move("/room/project"))];
        for refused in [
            MutationRefusal::InvalidParams,
            MutationRefusal::WorkspaceUnavailable,
        ] {
            let mut commit = scripted(&plan, &[refused]);
            assert_eq!(
                run_prepare_workspace_with_single_retry(&mut commit),
                Err(RoomWorkspaceError::WorkspaceUnavailable),
                "{refused:?}"
            );
            assert_eq!(commit.attempts.len(), 1);
        }
        let mut denied = scripted(&plan, &[MutationRefusal::PermissionDenied]);
        assert_eq!(
            run_prepare_workspace_with_single_retry(&mut denied),
            Err(RoomWorkspaceError::PermissionDenied)
        );
    }

    #[test]
    fn a_refused_plan_stops_before_any_attempt() {
        struct RefusedPlan;

        impl WorkspaceCommit for RefusedPlan {
            fn plan(&mut self) -> Result<Option<WorkspaceMove>, RoomWorkspaceError> {
                Err(RoomWorkspaceError::PermissionDenied)
            }

            fn apply(&mut self, _mv: &WorkspaceMove) -> Result<(), MutationRefusal> {
                Ok(())
            }
        }

        assert_eq!(
            run_prepare_workspace_with_single_retry(&mut RefusedPlan),
            Err(RoomWorkspaceError::PermissionDenied)
        );
    }

    #[test]
    fn an_unproven_producer_never_receives_a_workspace_turn() {
        let mut capability = OwnerProducerCapability::new();
        assert!(!capability.supports_room_workspace());
        let refusal = capability.check_submit(Some("/room/project")).unwrap_err();
        assert_eq!(refusal, RoomWorkspaceError::RuntimeCoordinationRequired);
        assert_eq!(refusal.reason(), "runtime_coordination_required");
        // A room that never selected a folder asks nothing of the producer, but an
        // explicit reset is still a folder the producer must be able to apply.
        assert_eq!(capability.check_submit(None), Ok(()));
        assert_eq!(
            capability.check_submit(Some("")),
            Err(RoomWorkspaceError::RuntimeCoordinationRequired)
        );

        let reply = capability
            .record_session_reply(Some(
                json!({ "session_id": "member-session", "supports_room_workspace": true }),
            ))
            .unwrap();
        assert_eq!(reply, json!({ "session_id": "member-session" }));
        assert!(capability.supports_room_workspace());
        assert_eq!(capability.check_submit(Some("/room/project")), Ok(()));
    }

    #[test]
    fn a_producer_proves_support_only_with_an_explicit_true() {
        for reply in [
            json!({ "session_id": "member-session" }),
            json!({ "session_id": "member-session", "supports_room_workspace": "true" }),
            json!({ "session_id": "member-session", "supports_room_workspace": 1 }),
            json!({ "session_id": "member-session", "supports_room_workspace": false }),
        ] {
            let mut capability = OwnerProducerCapability::new();
            let kept = capability
                .record_session_reply(Some(reply.clone()))
                .unwrap();
            assert_eq!(kept, json!({ "session_id": "member-session" }), "{reply}");
            assert!(!capability.supports_room_workspace(), "{reply}");
            assert_eq!(
                capability.check_submit(Some("/room/project")),
                Err(RoomWorkspaceError::RuntimeCoordinationRequired)
            );
        }
        let mut capability = OwnerProducerCapability::new();
        capability.record_session_reply(Some(json!({ "supports_room_workspace": true })));
        // A missing reply changes nothing; one that is not an object proves nothing.
        assert_eq!(capability.record_session_reply(None), None);
        assert!(capability.supports_room_workspace());
        assert_eq!(
            capability.record_session_reply(Some(json!("member-session"))),
            Some(json!("member-session"))
        );
        assert!(!capability.supports_room_workspace());
    }

    #[test]
    fn submit_replies_carry_known_refusals_and_pass_the_rest_through() {
        assert_eq!(
            producer_submit_reply(json!({ "refused_before_submit": "workspace_unavailable" })),
            Err(RoomWorkspaceError::WorkspaceUnavailable)
        );
        assert_eq!(
            producer_submit_reply(json!({ "not_admitted": "session_busy" })),
            Err(RoomWorkspaceError::SessionBusy)
        );
        for reply in [
            json!({ "admission_id": "admission-1" }),
            json!({ "refused_before_submit": "session_busy" }),
            json!({ "not_admitted": "workspace_unavailable", "extra": true }),
            Value::Null,
        ] {
            assert_eq!(
                producer_submit_reply(reply.clone()),
                Ok(reply.clone()),
                "{reply}"
            );
        }
    }

    #[test]
    fn a_room_folder_moves_the_member_without_touching_private_chats_or_notes() {
        let target = tempdir().unwrap();
        let cwd = canonical(target.path());
        let terminal = json!({ "TERMINAL_ENV": "local", "TERMINAL_CWD": "/old/project" });
        let alice = member("bot_room", "/old/project", &terminal);
        let defaults = json!({ "TERMINAL_ENV": "local", "TERMINAL_CWD": "/default" });

        let stored = validate_and_apply_room_workspace(
            &room(&[local_member("alice")], None, RoomDriverStatus::default()),
            &cwd,
        )
        .unwrap();
        let room_workspace = read_room_workspace(Some(&stored)).unwrap();
        let moved =
            plan_member_workspace_move(room_workspace.as_deref(), &alice, "/default", &defaults)
                .unwrap();
        assert_planned_move(moved, &cwd);
        assert_eq!(
            *alice.terminal, terminal,
            "planning never mutates the frozen policy"
        );
        assert_eq!(alice.cwd, "/old/project");
    }
}
