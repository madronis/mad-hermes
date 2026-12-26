//! Local-first multi-session workspace rooms.
//!
//! A room is a small, user-named group of session IDs. It lets the dashboard
//! gather related sessions into one workspace without a hosted service: the
//! store is a single JSON file, `local_rooms.json`, inside the Hermes home,
//! and nothing in it leaves the machine. The file holds identifiers only,
//! never transcript content, and no account, billing, or telemetry surface
//! reads it.
//!
//! Every bound is enforced when a request changes the store and again when the
//! file is loaded, so a hand-edited or damaged file can never widen the
//! surface. A file that fails validation is refused rather than repaired.
//!
//! The file is read and validated again before each change, so a file that was
//! replaced, damaged, or updated while the gateway runs either refuses the
//! change or becomes the base of it. It is never overwritten from memory.
//!
//! The file is opened without following symbolic links and each change is
//! published by renaming a synced owner-only (`0600`) temporary file over it,
//! so a reader sees either the previous or the next complete state and a
//! planted symbolic link is never followed or written through.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs::File;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use hermes_core::{HermesError, SessionId};
use hermes_security::PathPolicy;
use hermes_security::schedule_card::sanitize_one_line_ui;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use thiserror::Error;
use uuid::Uuid;

use crate::server::{
    RuntimeState, ensure_ws_session_access, run_blocking_storage, valid_session_id,
};
use crate::ws_rpc::{
    INTERNAL_ERROR, INVALID_PARAMS, METHOD_NOT_FOUND, NOT_FOUND, RpcResult, internal_error,
    invalid, required_session, stored_session,
};

/// Name of the room store inside the Hermes home.
pub const LOCAL_ROOMS_FILENAME: &str = "local_rooms.json";

/// Maximum number of rooms the store keeps.
pub const MAX_LOCAL_ROOMS: usize = 64;

/// Maximum number of member session IDs in one room.
pub const MAX_ROOM_MEMBERS: usize = 32;

/// Maximum characters in a sanitized room title or description.
pub const MAX_ROOM_TEXT_CHARS: usize = 128;

/// Maximum bytes of a room ID.
pub const MAX_ROOM_ID_BYTES: usize = 64;

/// Upper bound for the serialized store; a larger file is refused.
pub const MAX_LOCAL_ROOMS_FILE_BYTES: usize = 512 * 1024;

/// Layout version of the stored file.
const LOCAL_ROOMS_FORMAT_VERSION: u32 = 1;

/// Name of the advisory lock file inside the Hermes home.
const LOCAL_ROOMS_LOCK_FILENAME: &str = "local_rooms.lock";

/// Upper bound for one raw title or description before sanitization.
const MAX_ROOM_TEXT_INPUT_BYTES: usize = 1_024;

/// One persisted room: a sanitized label and the session IDs it groups.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalRoom {
    /// Identifier unique within the store that satisfies [`is_valid_room_id`].
    pub id: String,
    /// Sanitized single-line title.
    pub title: String,
    /// Sanitized single-line description, possibly empty.
    pub description: String,
    /// Member session IDs, distinct, in join order.
    pub session_ids: Vec<String>,
}

/// Layout of the whole `local_rooms.json` file.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct StoredRooms {
    version: u32,
    rooms: Vec<LocalRoom>,
}

/// Why a room request was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum RoomError {
    /// The title is empty or too long once sanitized.
    #[error("room title must be 1 to 128 characters once sanitized")]
    InvalidTitle,
    /// The description is too long once sanitized.
    #[error("room description must be at most 128 characters once sanitized")]
    InvalidDescription,
    /// The room ID is not a bounded slug.
    #[error("room_id must be 1 to 64 letters, digits, '-' or '_'")]
    InvalidRoomId,
    /// A session ID is not a valid session identifier.
    #[error("session_id is invalid")]
    InvalidSessionId,
    /// The store already keeps its maximum number of rooms.
    #[error("the limit of 64 local rooms has been reached")]
    RoomLimit,
    /// The room already keeps its maximum number of members.
    #[error("the limit of 32 session IDs per room has been reached")]
    MemberLimit,
    /// No room has the requested ID.
    #[error("Room not found")]
    NotFound,
    /// The store file is a symbolic link or not a regular file.
    #[error("the local rooms file is not a regular file")]
    UnsafeFile,
    /// The store file failed validation and was left untouched.
    #[error("the local rooms file failed validation")]
    Corrupt,
    /// The store cannot be read or written.
    #[error("local rooms are unavailable")]
    Unavailable,
}

impl RoomError {
    /// The JSON-RPC error code and message reported for this refusal.
    pub(crate) fn ws_error(self) -> (i64, String) {
        let code = match self {
            Self::InvalidTitle
            | Self::InvalidDescription
            | Self::InvalidRoomId
            | Self::InvalidSessionId
            | Self::RoomLimit
            | Self::MemberLimit => INVALID_PARAMS,
            Self::NotFound => NOT_FOUND,
            Self::UnsafeFile | Self::Corrupt | Self::Unavailable => INTERNAL_ERROR,
        };
        (code, self.to_string())
    }
}

/// Path of the room store inside a Hermes home.
pub fn local_rooms_path(home: &Path) -> PathBuf {
    home.join(LOCAL_ROOMS_FILENAME)
}

/// Whether `id` is a room ID slug: 1 to 64 ASCII letters, digits, `-`, or `_`.
pub fn is_valid_room_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_ROOM_ID_BYTES
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
}

/// Collapse user text to one sanitized line of at most [`MAX_ROOM_TEXT_CHARS`].
///
/// ANSI escape sequences, bidi and zero-width marks, and stray control
/// characters are dropped, and every line break collapses to one space.
pub fn sanitize_room_text(raw: &str) -> String {
    sanitize_one_line_ui(raw, MAX_ROOM_TEXT_CHARS)
}

/// Whether stored text is already in sanitized form.
fn is_sanitized_room_text(text: &str) -> bool {
    text.chars().count() <= MAX_ROOM_TEXT_CHARS && sanitize_room_text(text) == text
}

fn sanitize_title(raw: &str) -> Result<String, RoomError> {
    if raw.len() > MAX_ROOM_TEXT_INPUT_BYTES {
        return Err(RoomError::InvalidTitle);
    }
    let title = sanitize_room_text(raw);
    if title.is_empty() {
        Err(RoomError::InvalidTitle)
    } else {
        Ok(title)
    }
}

fn sanitize_description(raw: &str) -> Result<String, RoomError> {
    if raw.len() > MAX_ROOM_TEXT_INPUT_BYTES {
        return Err(RoomError::InvalidDescription);
    }
    Ok(sanitize_room_text(raw))
}

/// Validate at most [`MAX_ROOM_MEMBERS`] session IDs and drop duplicates,
/// keeping request order.
fn sanitize_members(session_ids: &[impl AsRef<str>]) -> Result<Vec<String>, RoomError> {
    if session_ids.len() > MAX_ROOM_MEMBERS {
        return Err(RoomError::MemberLimit);
    }
    let mut members = Vec::with_capacity(session_ids.len());
    for session_id in session_ids {
        let session_id = session_id.as_ref();
        if !valid_session_id(session_id) {
            return Err(RoomError::InvalidSessionId);
        }
        if !members.iter().any(|member| member == session_id) {
            members.push(session_id.to_owned());
        }
    }
    Ok(members)
}

/// Whether a stored member list is bounded, valid, and free of duplicates.
fn is_valid_member_list(session_ids: &[String]) -> bool {
    session_ids.len() <= MAX_ROOM_MEMBERS
        && session_ids
            .iter()
            .all(|session_id| valid_session_id(session_id))
        && session_ids.iter().collect::<BTreeSet<_>>().len() == session_ids.len()
}

/// Classify a path-policy failure: a refused entry is unsafe, the rest
/// unavailable.
fn classify_hermes(error: &HermesError) -> RoomError {
    if matches!(error, HermesError::Security(_)) {
        RoomError::UnsafeFile
    } else {
        RoomError::Unavailable
    }
}

/// Classify a descriptor-relative failure: a refused entry is unsafe.
fn classify_io(error: &std::io::Error) -> RoomError {
    if error.kind() == std::io::ErrorKind::InvalidData {
        RoomError::UnsafeFile
    } else {
        RoomError::Unavailable
    }
}

/// Open the store below a pinned home directory without following a symbolic
/// link. Returns `None` when the store does not exist yet.
#[cfg(unix)]
fn open_store_file(home: &Path) -> Result<Option<File>, RoomError> {
    let directory = match PathPolicy::open_existing_dir_nofollow(home) {
        Ok(directory) => directory,
        Err(HermesError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(None);
        }
        Err(error) => return Err(classify_hermes(&error)),
    };
    PathPolicy::open_regular_read_in_dir(&directory, LOCAL_ROOMS_FILENAME)
        .map_err(|error| classify_io(&error))
}

/// FILE_ATTRIBUTE_REPARSE_POINT: carried by every Windows symlink, junction,
/// mount point, and other reparse point.
#[cfg(windows)]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;

/// Whether a Windows entry is a symlink or any other reparse point.
#[cfg(windows)]
fn windows_is_reparse_point(metadata: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt as _;

    metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
        || metadata.file_type().is_symlink()
}

/// Refuse every component from the root down to `path` that is a symlink,
/// junction, or other reparse point.
///
/// The walk judges each existing entry by its own metadata, so an ordinary
/// directory below a junctioned ancestor is refused too, not only a linked
/// final component. A missing entry means nothing below it exists yet; the
/// caller's own open decides whether the store is absent.
#[cfg(windows)]
fn ensure_unlinked_components(path: &Path) -> Result<(), RoomError> {
    let mut ancestry: Vec<&Path> = path.ancestors().collect();
    ancestry.reverse();
    for ancestor in ancestry {
        let metadata = match std::fs::symlink_metadata(ancestor) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(classify_io(&error)),
        };
        if windows_is_reparse_point(&metadata) {
            return Err(RoomError::UnsafeFile);
        }
    }
    Ok(())
}

/// Refuse a non-Windows, non-Unix home that is a symbolic link.
#[cfg(all(not(unix), not(windows)))]
fn ensure_unlinked_home(home: &Path) -> Result<(), RoomError> {
    let metadata = match std::fs::symlink_metadata(home) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(classify_io(&error)),
    };
    if metadata.file_type().is_symlink() {
        return Err(RoomError::UnsafeFile);
    }
    Ok(())
}

/// Open the store without following a symbolic link. Returns `None` when the
/// store does not exist yet.
#[cfg(not(unix))]
fn open_store_file(home: &Path) -> Result<Option<File>, RoomError> {
    use hermes_core::open_regular_nofollow;

    let path = local_rooms_path(home);
    // Walk every component from the root down to the store file first. The
    // open then uses FILE_FLAG_OPEN_REPARSE_POINT and judges the opened
    // handle, so neither a junction above the home nor a link swapped in
    // after the walk can be followed.
    #[cfg(windows)]
    ensure_unlinked_components(&path)?;
    #[cfg(not(windows))]
    ensure_unlinked_home(home)?;
    let opened = open_regular_nofollow(&path, "local rooms file", false)
        .map_err(|error| classify_hermes(&error))?;
    Ok(opened.map(|(file, _metadata)| file))
}

/// Read the stored rooms, bounded by [`MAX_LOCAL_ROOMS_FILE_BYTES`].
fn read_store_file(home: &Path) -> Result<Option<Vec<u8>>, RoomError> {
    let Some(file) = open_store_file(home)? else {
        return Ok(None);
    };
    let limit = u64::try_from(MAX_LOCAL_ROOMS_FILE_BYTES).unwrap_or(u64::MAX);
    let mut bytes = Vec::new();
    file.take(limit.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| classify_io(&error))?;
    if bytes.len() > MAX_LOCAL_ROOMS_FILE_BYTES {
        return Err(RoomError::Corrupt);
    }
    Ok(Some(bytes))
}

/// Publish the stored rooms as a synced owner-only file renamed over the
/// previous one.
#[cfg(unix)]
fn write_store_file(home: &Path, bytes: &[u8]) -> Result<(), RoomError> {
    let directory =
        PathPolicy::open_or_create_private_dir(home).map_err(|error| classify_hermes(&error))?;
    PathPolicy::write_atomic_in_dir(&directory, LOCAL_ROOMS_FILENAME, bytes)
        .map_err(|error| classify_io(&error))
}

/// Publish the stored rooms as a synced file renamed over the previous one.
#[cfg(not(unix))]
fn write_store_file(home: &Path, bytes: &[u8]) -> Result<(), RoomError> {
    hermes_core::ensure_private_dir(home).map_err(|error| classify_hermes(&error))?;
    // The walk happens as late as possible, right before the atomic write:
    // on Windows every component from the root down is re-checked, and the
    // write itself refuses symlinked targets, so a junction planted above
    // the home cannot redirect the store.
    #[cfg(windows)]
    ensure_unlinked_components(&local_rooms_path(home))?;
    #[cfg(not(windows))]
    ensure_unlinked_home(home)?;
    let policy = PathPolicy::new(home).map_err(|error| classify_hermes(&error))?;
    policy
        .write_atomic(Path::new(LOCAL_ROOMS_FILENAME), bytes, false)
        .map_err(|error| classify_hermes(&error))
}

/// Serialize in-process room mutations before taking the cross-process lock.
fn room_process_lock() -> Result<MutexGuard<'static, ()>, RoomError> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .map_err(|_| RoomError::Unavailable)
}

/// Open the advisory room lock entry inside `home` without following links.
#[cfg(unix)]
fn open_room_lock_file(home: &Path) -> Result<File, RoomError> {
    let directory =
        PathPolicy::open_or_create_private_dir(home).map_err(|error| classify_hermes(&error))?;
    PathPolicy::open_lock_file_in_dir(&directory, LOCAL_ROOMS_LOCK_FILENAME)
        .map_err(|error| classify_io(&error))
}

/// Open the advisory room lock entry inside `home` without following links.
#[cfg(not(unix))]
fn open_room_lock_file(home: &Path) -> Result<File, RoomError> {
    hermes_core::ensure_private_dir(home).map_err(|error| classify_hermes(&error))?;
    let path = home.join(LOCAL_ROOMS_LOCK_FILENAME);
    // Walk every component from the root down to the lock entry first, so a
    // junction above the home cannot redirect it.
    #[cfg(windows)]
    ensure_unlinked_components(&path)?;
    #[cfg(not(windows))]
    ensure_unlinked_home(home)?;
    let mut options = std::fs::OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt as _;

        // FILE_FLAG_OPEN_REPARSE_POINT: never follow a planted reparse point.
        options.custom_flags(0x0020_0000);
    }
    let file = options.open(&path).map_err(|error| classify_io(&error))?;
    let metadata = std::fs::symlink_metadata(&path).map_err(|error| classify_io(&error))?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(RoomError::UnsafeFile);
    }
    #[cfg(windows)]
    {
        // The opened handle is pinned to the entry that was opened, so its
        // own attributes settle whether a reparse point was followed even
        // when the path was swapped right after the open.
        let opened = file.metadata().map_err(|error| classify_io(&error))?;
        if windows_is_reparse_point(&opened) {
            return Err(RoomError::UnsafeFile);
        }
    }
    Ok(file)
}

/// Advisory lock held across one read-modify-write of the room store.
///
/// The process guard serializes threads and the OS file lock serializes other
/// Hermes processes sharing the same home, so `current_rooms()` and the
/// subsequent atomic write cannot interleave with another writer's change.
struct RoomWriteLock {
    _process: MutexGuard<'static, ()>,
    _file: File,
}

impl RoomWriteLock {
    fn acquire(home: &Path) -> Result<Self, RoomError> {
        let process = room_process_lock()?;
        let file = open_room_lock_file(home)?;
        file.lock().map_err(|error| classify_io(&error))?;
        Ok(Self {
            _process: process,
            _file: file,
        })
    }
}

/// Serialize the store with a trailing newline so the file stays readable.
fn serialize_store(rooms: &[LocalRoom]) -> Result<Vec<u8>, RoomError> {
    let stored = StoredRooms {
        version: LOCAL_ROOMS_FORMAT_VERSION,
        rooms: rooms.to_vec(),
    };
    let mut bytes = serde_json::to_vec_pretty(&stored).map_err(|_| RoomError::Unavailable)?;
    bytes.push(b'\n');
    Ok(bytes)
}

/// Parse and validate the store; any deviation is [`RoomError::Corrupt`].
fn parse_store(bytes: &[u8]) -> Result<Vec<LocalRoom>, RoomError> {
    let stored: StoredRooms = serde_json::from_slice(bytes).map_err(|_| RoomError::Corrupt)?;
    validate_store(&stored)?;
    Ok(stored.rooms)
}

fn validate_store(stored: &StoredRooms) -> Result<(), RoomError> {
    if stored.version != LOCAL_ROOMS_FORMAT_VERSION || stored.rooms.len() > MAX_LOCAL_ROOMS {
        return Err(RoomError::Corrupt);
    }
    let mut ids = BTreeSet::new();
    for room in &stored.rooms {
        if !is_valid_room_id(&room.id) || !ids.insert(room.id.as_str()) {
            return Err(RoomError::Corrupt);
        }
        if room.title.is_empty()
            || !is_sanitized_room_text(&room.title)
            || !is_sanitized_room_text(&room.description)
            || !is_valid_member_list(&room.session_ids)
        {
            return Err(RoomError::Corrupt);
        }
    }
    Ok(())
}

/// The rooms the store below `home` holds, read and validated once more.
///
/// A missing file yields an empty store. A file that is a symbolic link, is
/// not a regular file, is oversized, or fails validation is refused with
/// [`RoomError::UnsafeFile`], [`RoomError::Corrupt`], or
/// [`RoomError::Unavailable`] and left untouched.
fn load_rooms(home: &Path) -> Result<Vec<LocalRoom>, RoomError> {
    match read_store_file(home)? {
        Some(bytes) => parse_store(&bytes),
        None => Ok(Vec::new()),
    }
}

/// A slug no stored room uses.
fn fresh_room_id(rooms: &[LocalRoom]) -> String {
    loop {
        let id = format!("room-{}", Uuid::new_v4().simple());
        if !rooms.iter().any(|room| room.id == id) {
            return id;
        }
    }
}

/// Lock the store. A lock poisoned by a panic still guards whole state,
/// because every change is adopted only after its file write succeeded.
fn lock_store(store: &Mutex<LocalRoomStore>) -> MutexGuard<'_, LocalRoomStore> {
    match store.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// The rooms of one Hermes home, kept in memory and mirrored to disk.
///
/// Every change starts from what the file holds when the change is made and
/// is written to disk before it becomes visible, so the in-memory state never
/// runs ahead of the file. When a write fails the store keeps whatever the
/// file holds from then on. When the file cannot be read back, the store
/// drops its state and loads the file again before its next use.
#[derive(Debug)]
pub struct LocalRoomStore {
    home: PathBuf,
    /// The rooms the file last held, or `None` while a failed write left a
    /// file the store could not read back.
    rooms: Option<Vec<LocalRoom>>,
}

impl LocalRoomStore {
    /// Load the store below `home`.
    ///
    /// A missing file yields an empty store. A file that is a symbolic link,
    /// is not a regular file, is oversized, or fails validation is refused
    /// with [`RoomError::UnsafeFile`] or [`RoomError::Corrupt`] and left
    /// untouched.
    pub fn open(home: &Path) -> Result<Self, RoomError> {
        Ok(Self {
            home: home.to_owned(),
            rooms: Some(load_rooms(home)?),
        })
    }

    /// Path of the backing file.
    pub fn path(&self) -> PathBuf {
        local_rooms_path(&self.home)
    }

    /// Every room in creation order.
    ///
    /// The file is read again when a failed write left the store without a
    /// state it can trust.
    pub fn list(&mut self) -> Result<Vec<LocalRoom>, RoomError> {
        if let Some(rooms) = self.rooms.clone() {
            Ok(rooms)
        } else {
            let rooms = load_rooms(&self.home)?;
            self.rooms = Some(rooms.clone());
            Ok(rooms)
        }
    }

    /// The rooms the file holds now, which every change starts from.
    ///
    /// The file is validated again before it is replaced, so one that was
    /// swapped for a symbolic link, oversized, or damaged after the store was
    /// loaded refuses the change instead of being overwritten, and rooms
    /// written by another writer are adopted rather than lost.
    fn current_rooms(&mut self) -> Result<Vec<LocalRoom>, RoomError> {
        let rooms = load_rooms(&self.home)?;
        self.rooms = Some(rooms.clone());
        Ok(rooms)
    }

    /// Create a room and persist it.
    ///
    /// The title and description are sanitized on one line, duplicates are
    /// dropped from `initial_session_ids`, and the room receives a generated
    /// ID.
    pub fn create(
        &mut self,
        title: &str,
        description: Option<&str>,
        initial_session_ids: &[impl AsRef<str>],
    ) -> Result<LocalRoom, RoomError> {
        let title = sanitize_title(title)?;
        let description = match description {
            Some(raw) if !raw.is_empty() => sanitize_description(raw)?,
            _ => String::new(),
        };
        let session_ids = sanitize_members(initial_session_ids)?;
        let _lock = RoomWriteLock::acquire(&self.home)?;
        let mut rooms = self.current_rooms()?;
        if rooms.len() >= MAX_LOCAL_ROOMS {
            return Err(RoomError::RoomLimit);
        }
        let room = LocalRoom {
            id: fresh_room_id(&rooms),
            title,
            description,
            session_ids,
        };
        rooms.push(room.clone());
        self.commit(rooms)?;
        Ok(room)
    }

    /// Add `session_id` to the room `room_id` and persist the change.
    ///
    /// The second item reports whether the room changed; joining a session
    /// that is already a member changes nothing.
    pub fn join(
        &mut self,
        room_id: &str,
        session_id: &str,
    ) -> Result<(LocalRoom, bool), RoomError> {
        self.change_membership(room_id, session_id, true)
    }

    /// Remove `session_id` from the room `room_id` and persist the change.
    ///
    /// The second item reports whether the room changed; leaving a session
    /// that is not a member changes nothing.
    pub fn leave(
        &mut self,
        room_id: &str,
        session_id: &str,
    ) -> Result<(LocalRoom, bool), RoomError> {
        self.change_membership(room_id, session_id, false)
    }

    /// The member session IDs the file holds for `room_id` now.
    ///
    /// Read before a delete so the caller can refuse a room that still holds
    /// a session owned by another connection. An absent room has no members.
    pub fn members(&mut self, room_id: &str) -> Result<Vec<String>, RoomError> {
        if !is_valid_room_id(room_id) {
            return Err(RoomError::InvalidRoomId);
        }
        let rooms = self.current_rooms()?;
        Ok(rooms
            .iter()
            .find(|room| room.id == room_id)
            .map_or_default(|room| room.session_ids.clone()))
    }

    /// Remove the room `room_id` and persist the change.
    ///
    /// Reports whether a room was removed, so deleting an absent room is not
    /// an error.
    pub fn delete(&mut self, room_id: &str) -> Result<bool, RoomError> {
        if !is_valid_room_id(room_id) {
            return Err(RoomError::InvalidRoomId);
        }
        let _lock = RoomWriteLock::acquire(&self.home)?;
        let mut rooms = self.current_rooms()?;
        let Some(index) = rooms.iter().position(|room| room.id == room_id) else {
            return Ok(false);
        };
        rooms.remove(index);
        self.commit(rooms)?;
        Ok(true)
    }

    fn change_membership(
        &mut self,
        room_id: &str,
        session_id: &str,
        join: bool,
    ) -> Result<(LocalRoom, bool), RoomError> {
        if !is_valid_room_id(room_id) {
            return Err(RoomError::InvalidRoomId);
        }
        if !valid_session_id(session_id) {
            return Err(RoomError::InvalidSessionId);
        }
        let _lock = RoomWriteLock::acquire(&self.home)?;
        let mut rooms = self.current_rooms()?;
        let (updated, changed) = {
            let room = rooms
                .iter_mut()
                .find(|room| room.id == room_id)
                .ok_or(RoomError::NotFound)?;
            let before = room.session_ids.len();
            if join {
                let is_member = room.session_ids.iter().any(|member| member == session_id);
                // A session that already belongs to a full room stays a
                // member; the cap only refuses a new member.
                if !is_member {
                    if before >= MAX_ROOM_MEMBERS {
                        return Err(RoomError::MemberLimit);
                    }
                    room.session_ids.push(session_id.to_owned());
                }
            } else {
                room.session_ids.retain(|member| member != session_id);
            }
            (room.clone(), room.session_ids.len() != before)
        };
        if changed {
            self.commit(rooms)?;
        }
        Ok((updated, changed))
    }

    /// Publish `rooms`, then adopt them.
    fn commit(&mut self, rooms: Vec<LocalRoom>) -> Result<(), RoomError> {
        self.publish(rooms, write_store_file)
    }

    /// Publish `rooms` with `write`, then adopt them.
    ///
    /// A failed write leaves the store with whatever the file holds, because
    /// the rename may already have published the new rooms when a later step
    /// of the write failed. When the file cannot be read back, the store
    /// drops its state and loads the file again before its next use.
    fn publish(
        &mut self,
        rooms: Vec<LocalRoom>,
        write: impl FnOnce(&Path, &[u8]) -> Result<(), RoomError>,
    ) -> Result<(), RoomError> {
        match write(&self.home, &serialize_store(&rooms)?) {
            Ok(()) => {
                self.rooms = Some(rooms);
                Ok(())
            }
            Err(error) => {
                self.rooms = load_rooms(&self.home).ok();
                Err(error)
            }
        }
    }
}

/// Gateway-side access to one Hermes home's room store.
///
/// The store is loaded on first use and then kept, so a home without a rooms
/// file costs no start-up I/O and a file that could not be loaded is retried
/// on the next request instead of disabling rooms until a restart.
#[derive(Debug)]
pub struct LocalRooms {
    home: Option<PathBuf>,
    store: OnceLock<Arc<Mutex<LocalRoomStore>>>,
}

impl LocalRooms {
    /// Access to the store of `home`; without a home rooms stay unavailable.
    pub fn for_home(home: Option<PathBuf>) -> Self {
        Self {
            home,
            store: OnceLock::new(),
        }
    }

    /// The loaded store, opening it on first use.
    pub fn store(&self) -> Result<Arc<Mutex<LocalRoomStore>>, RoomError> {
        if let Some(store) = self.store.get() {
            return Ok(Arc::clone(store));
        }
        let Some(home) = self.home.as_deref() else {
            return Err(RoomError::Unavailable);
        };
        let opened = LocalRoomStore::open(home);
        if let Err(error) = &opened {
            tracing::warn!(error = %error, "refusing to load the local rooms file");
        }
        let candidate = Arc::new(Mutex::new(opened?));
        Ok(Arc::clone(self.store.get_or_init(|| candidate)))
    }
}

/// A validated mutating `room.*` request.
enum RoomWrite {
    Create {
        title: String,
        description: String,
        session_ids: Vec<String>,
    },
    Membership {
        join: bool,
        room_id: String,
        session_id: String,
    },
    Delete {
        room_id: String,
    },
}

/// One bounded text parameter, sanitized to a single line.
fn room_text_param(object: &Map<String, Value>, key: &str) -> Result<String, (i64, String)> {
    let raw = match object.get(key) {
        None | Some(Value::Null) => return Ok(String::new()),
        Some(Value::String(raw)) => raw,
        Some(_) => return Err(invalid(format!("{key} must be a string"))),
    };
    if raw.len() > MAX_ROOM_TEXT_INPUT_BYTES {
        return Err(invalid(format!(
            "{key} must be at most {MAX_ROOM_TEXT_INPUT_BYTES} bytes"
        )));
    }
    Ok(sanitize_room_text(raw))
}

fn room_id_param(object: &Map<String, Value>) -> Result<String, (i64, String)> {
    let raw = object
        .get("room_id")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("room_id must be a string"))?;
    if !is_valid_room_id(raw) {
        return Err(invalid("room_id is invalid"));
    }
    Ok(raw.to_owned())
}

fn session_ids_param(object: &Map<String, Value>) -> Result<Vec<String>, (i64, String)> {
    let items = match object.get("session_ids") {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(items)) => items,
        Some(_) => return Err(invalid("session_ids must be an array")),
    };
    if items.len() > MAX_ROOM_MEMBERS {
        return Err(invalid("session_ids accepts at most 32 entries"));
    }
    items
        .iter()
        .map(|item| {
            item.as_str()
                .map(str::to_owned)
                .ok_or_else(|| invalid("session_ids entries must be strings"))
        })
        .collect()
}

/// Admit one session ID for membership.
///
/// The calling connection must be allowed to address the session and the
/// session must exist, so a room never holds an identifier invented by a
/// client or one that belongs to another live connection.
fn admit_session(
    state: &RuntimeState,
    conn_id: u64,
    session_id: &str,
) -> Result<(), (i64, String)> {
    admit_known_session(state, conn_id, session_id)?;
    stored_session(state, &SessionId(session_id.to_owned())).map(|_| ())
}

/// Admit a session ID the caller may address without requiring the row.
///
/// `room.leave` must keep working after a session was deleted, so it checks
/// the identifier and connection ownership only.
fn admit_known_session(
    state: &RuntimeState,
    conn_id: u64,
    session_id: &str,
) -> Result<(), (i64, String)> {
    if !valid_session_id(session_id) {
        return Err(invalid("session_id is invalid"));
    }
    ensure_ws_session_access(state, conn_id, session_id)
}

/// Admit each requested session ID once, keeping request order.
fn admissible_sessions(
    state: &RuntimeState,
    conn_id: u64,
    requested: &[String],
) -> Result<Vec<String>, (i64, String)> {
    let mut members = Vec::with_capacity(requested.len());
    for session_id in requested {
        if members.contains(session_id) {
            continue;
        }
        admit_session(state, conn_id, session_id)?;
        members.push(session_id.clone());
    }
    Ok(members)
}

/// The wire form of a room as one connection may see it.
fn visible_room(state: &RuntimeState, conn_id: u64, room: &LocalRoom) -> Value {
    let session_ids = room
        .session_ids
        .iter()
        .map(String::as_str)
        .filter(|session_id| ensure_ws_session_access(state, conn_id, session_id).is_ok())
        .collect::<Vec<_>>();
    json!({
        "id": room.id,
        "title": room.title,
        "description": room.description,
        "session_ids": session_ids,
        "member_count": room.session_ids.len(),
    })
}

/// Answer `room.list` for one connection.
///
/// Member session IDs owned by another live connection are withheld, exactly
/// as `session.list` withholds their sessions, while `member_count` still
/// reports how many members the room keeps.
pub(crate) fn room_list(state: &RuntimeState, conn_id: u64) -> RpcResult {
    let store = state.local_rooms.store().map_err(RoomError::ws_error)?;
    let rooms = lock_store(&store).list().map_err(RoomError::ws_error)?;
    let listed = rooms
        .iter()
        .map(|room| visible_room(state, conn_id, room))
        .collect::<Vec<_>>();
    let count = rooms.len();
    Ok(json!({ "rooms": listed, "count": count }))
}

fn execute_room_write(state: &RuntimeState, conn_id: u64, request: RoomWrite) -> RpcResult {
    let store = state.local_rooms.store().map_err(RoomError::ws_error)?;
    let mut store = lock_store(&store);
    match request {
        RoomWrite::Create {
            title,
            description,
            session_ids,
        } => {
            let members = admissible_sessions(state, conn_id, &session_ids)?;
            let description = (!description.is_empty()).then_some(description.as_str());
            let room = store
                .create(&title, description, &members)
                .map_err(RoomError::ws_error)?;
            let room = visible_room(state, conn_id, &room);
            Ok(json!({ "room": room, "created": true }))
        }
        RoomWrite::Membership {
            join,
            room_id,
            session_id,
        } => {
            if join {
                admit_session(state, conn_id, &session_id)?;
                let (room, joined) = store
                    .join(&room_id, &session_id)
                    .map_err(RoomError::ws_error)?;
                let room = visible_room(state, conn_id, &room);
                Ok(json!({ "room": room, "joined": joined }))
            } else {
                admit_known_session(state, conn_id, &session_id)?;
                let (room, left) = store
                    .leave(&room_id, &session_id)
                    .map_err(RoomError::ws_error)?;
                let room = visible_room(state, conn_id, &room);
                Ok(json!({ "room": room, "left": left }))
            }
        }
        RoomWrite::Delete { room_id } => {
            for session_id in store.members(&room_id).map_err(RoomError::ws_error)? {
                ensure_ws_session_access(state, conn_id, &session_id)?;
            }
            let deleted = store.delete(&room_id).map_err(RoomError::ws_error)?;
            Ok(json!({ "room_id": room_id, "deleted": deleted }))
        }
    }
}

/// Dispatch one mutating `room.*` method for one connection.
///
/// The change runs on the blocking storage pool because it reads sessions
/// and syncs the store file.
pub(crate) async fn handle_room_write(
    method: &str,
    state: &Arc<RuntimeState>,
    conn_id: u64,
    object: &Map<String, Value>,
) -> RpcResult {
    let request = match method {
        "room.create" => RoomWrite::Create {
            title: room_text_param(object, "title")?,
            description: room_text_param(object, "description")?,
            session_ids: session_ids_param(object)?,
        },
        "room.join" | "room.leave" => RoomWrite::Membership {
            join: method == "room.join",
            room_id: room_id_param(object)?,
            session_id: required_session(object)?.as_str().to_owned(),
        },
        "room.delete" => RoomWrite::Delete {
            room_id: room_id_param(object)?,
        },
        _ => return Err((METHOD_NOT_FOUND, "Method not found".to_owned())),
    };
    let state = Arc::clone(state);
    let permits = Arc::clone(&state.storage_permits);
    run_blocking_storage(&permits, move || {
        Ok(execute_room_write(&state, conn_id, request))
    })
    .await
    .map_err(|error| internal_error(&error))?
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use hermes_core::{SessionMetadata, TokenUsage};
    use hermes_security::PairingGate;
    use hermes_storage::StateStore;
    use tempfile::tempdir;
    use time::OffsetDateTime;
    use tokio::sync::watch;

    use super::*;
    use crate::server::{
        EventSender, GatewayAgent, TestRouterOptions, TurnOutput, WsConnectionState,
        build_runtime_for_test_with_options,
    };

    const NO_SESSIONS: [&str; 0] = [];

    struct RoomsTestAgent;

    #[async_trait::async_trait]
    impl GatewayAgent for RoomsTestAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> Result<TurnOutput, HermesError> {
            Err(HermesError::Validation(
                "rooms test agent does not execute turns".to_owned(),
            ))
        }
    }

    fn test_runtime(home: Option<&Path>) -> Result<Arc<RuntimeState>, (i64, String)> {
        let pairing = PairingGate::new(b"rooms-test-pairing".to_vec())
            .map_err(|error| internal_error(&error))?;
        build_runtime_for_test_with_options(
            Arc::new(RoomsTestAgent),
            Arc::new(Mutex::new(pairing)),
            TestRouterOptions {
                hermes_home: home.map(Path::to_owned),
                ..TestRouterOptions::default()
            },
        )
        .map_err(|error| internal_error(&error))
    }

    fn seed_session(store: &StateStore, id: &str) {
        store
            .create_session(&SessionMetadata {
                id: SessionId(id.to_owned()),
                title: format!("session {id}"),
                platform: "fixture".to_owned(),
                provider: "fixture".to_owned(),
                model: "fixture".to_owned(),
                cwd: "/".to_owned(),
                parent_session_id: None,
                usage: TokenUsage::default(),
                message_count: 0,
                created_at: OffsetDateTime::UNIX_EPOCH,
                updated_at: OffsetDateTime::UNIX_EPOCH,
                turn_started_at: None,
            })
            .unwrap();
    }

    fn object(entries: &[(&str, Value)]) -> Map<String, Value> {
        entries
            .iter()
            .map(|(key, value)| ((*key).to_owned(), value.clone()))
            .collect()
    }

    async fn write(
        state: &Arc<RuntimeState>,
        conn_id: u64,
        method: &str,
        params: Map<String, Value>,
    ) -> RpcResult {
        handle_room_write(method, state, conn_id, &params).await
    }

    fn read_store(path: &Path) -> Value {
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    }

    fn write_store(path: &Path, value: &Value) {
        std::fs::write(path, serde_json::to_vec_pretty(value).unwrap()).unwrap();
    }

    #[cfg(unix)]
    fn mode(path: &Path) -> u32 {
        use std::os::unix::fs::PermissionsExt as _;

        std::fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    #[test]
    fn create_persists_an_owner_only_file_that_reopens_identically() {
        let home = tempdir().unwrap();
        let path = local_rooms_path(home.path());
        let mut store = LocalRoomStore::open(home.path()).unwrap();
        assert_eq!(store.list().unwrap().len(), 0);
        assert!(!path.exists(), "no file is written before the first change");

        let room = store
            .create(
                "Deploy review",
                Some("Nightly"),
                &["alpha", "beta", "alpha"],
            )
            .unwrap();

        assert!(is_valid_room_id(&room.id));
        assert_eq!(room.session_ids, vec!["alpha", "beta"]);
        assert_eq!(room.description, "Nightly");
        assert!(path.is_file());
        assert_eq!(store.path(), path);
        #[cfg(unix)]
        assert_eq!(mode(&path), 0o600);
        let persisted = read_store(&path);
        assert_eq!(persisted["version"], 1);
        assert_eq!(persisted["rooms"][0]["id"], room.id);
        assert_eq!(
            LocalRoomStore::open(home.path()).unwrap().list().unwrap(),
            vec![room]
        );
    }

    #[cfg(unix)]
    #[test]
    fn symbolic_links_are_never_followed_or_replaced() {
        let home = tempdir().unwrap();
        let outside = tempdir().unwrap();
        let target = outside.path().join("outside.json");
        let target_body = br#"{"version":1,"rooms":[]}"#;
        std::fs::write(&target, target_body).unwrap();
        std::os::unix::fs::symlink(&target, local_rooms_path(home.path())).unwrap();
        assert_eq!(
            LocalRoomStore::open(home.path()).err(),
            Some(RoomError::UnsafeFile)
        );
        assert_eq!(std::fs::read(&target).unwrap(), target_body);

        // A store loaded before the link appeared refuses to publish through
        // it and keeps the state it already committed.
        std::fs::remove_file(local_rooms_path(home.path())).unwrap();
        let mut store = LocalRoomStore::open(home.path()).unwrap();
        let room = store.create("Deploy", None, &["alpha"]).unwrap();
        let committed = std::fs::read(local_rooms_path(home.path())).unwrap();
        std::fs::remove_file(local_rooms_path(home.path())).unwrap();
        std::os::unix::fs::symlink(&target, local_rooms_path(home.path())).unwrap();
        assert_eq!(
            store.create("Second", None, &NO_SESSIONS),
            Err(RoomError::UnsafeFile)
        );
        assert_eq!(store.list().unwrap(), vec![room]);
        assert_eq!(std::fs::read(&target).unwrap(), target_body);
        assert!(
            std::fs::symlink_metadata(local_rooms_path(home.path()))
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_ne!(committed.len(), 0);

        // A home reached through a symbolic link is refused as well.
        let linked_home = outside.path().join("linked-home");
        std::os::unix::fs::symlink(home.path(), &linked_home).unwrap();
        assert_eq!(
            LocalRoomStore::open(&linked_home).err(),
            Some(RoomError::UnsafeFile)
        );
    }

    #[test]
    fn a_missing_home_reads_empty_until_the_first_change() {
        let parent = tempdir().unwrap();
        let home = parent.path().join("not-created-yet");
        let mut store = LocalRoomStore::open(&home).unwrap();
        assert_eq!(store.list().unwrap(), Vec::<LocalRoom>::new());
        let room = store.create("Deploy", None, &NO_SESSIONS).unwrap();
        assert!(local_rooms_path(&home).is_file());
        assert_eq!(room.title, "Deploy");
    }

    #[test]
    fn stored_files_are_validated_and_never_repaired() {
        let home = tempdir().unwrap();
        let path = local_rooms_path(home.path());
        let mut store = LocalRoomStore::open(home.path()).unwrap();
        let _room = store.create("Release", None, &["alpha"]).unwrap();
        let valid = read_store(&path);

        for body in [
            Vec::new(),
            b"not json".to_vec(),
            br#"{"rooms":[]}"#.to_vec(),
        ] {
            std::fs::write(&path, &body).unwrap();
            assert_eq!(
                LocalRoomStore::open(home.path()).err(),
                Some(RoomError::Corrupt)
            );
            assert_eq!(std::fs::read(&path).unwrap(), body);
        }

        let mut damaged = valid.clone();
        damaged["version"] = json!(2);
        write_store(&path, &damaged);
        assert_eq!(
            LocalRoomStore::open(home.path()).err(),
            Some(RoomError::Corrupt)
        );

        let mut damaged = valid.clone();
        damaged["extra"] = json!(true);
        write_store(&path, &damaged);
        assert_eq!(
            LocalRoomStore::open(home.path()).err(),
            Some(RoomError::Corrupt)
        );

        let mut damaged = valid.clone();
        damaged["rooms"][0]["id"] = json!("../escape");
        write_store(&path, &damaged);
        assert_eq!(
            LocalRoomStore::open(home.path()).err(),
            Some(RoomError::Corrupt)
        );

        let mut damaged = valid.clone();
        damaged["rooms"][0]["title"] = json!("line one\nline two");
        write_store(&path, &damaged);
        assert_eq!(
            LocalRoomStore::open(home.path()).err(),
            Some(RoomError::Corrupt)
        );

        let mut damaged = valid;
        damaged["rooms"][0]["session_ids"] = json!(
            (0..=MAX_ROOM_MEMBERS)
                .map(|index| format!("session-{index}"))
                .collect::<Vec<_>>()
        );
        write_store(&path, &damaged);
        assert_eq!(
            LocalRoomStore::open(home.path()).err(),
            Some(RoomError::Corrupt)
        );

        let too_many = json!({
            "version": 1,
            "rooms": (0..=MAX_LOCAL_ROOMS)
                .map(|index| json!({"id": format!("room-{index}"), "title": "Title", "description": "", "session_ids": []}))
                .collect::<Vec<_>>(),
        });
        write_store(&path, &too_many);
        assert_eq!(
            LocalRoomStore::open(home.path()).err(),
            Some(RoomError::Corrupt)
        );

        let oversized = u64::try_from(MAX_LOCAL_ROOMS_FILE_BYTES).unwrap() + 1;
        std::fs::File::create(&path)
            .unwrap()
            .set_len(oversized)
            .unwrap();
        assert_eq!(
            LocalRoomStore::open(home.path()).err(),
            Some(RoomError::Corrupt)
        );
        assert_eq!(std::fs::metadata(&path).unwrap().len(), oversized);

        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
        assert_eq!(
            LocalRoomStore::open(home.path()).err(),
            Some(RoomError::UnsafeFile)
        );

        std::fs::remove_dir(&path).unwrap();
        assert_eq!(
            LocalRoomStore::open(home.path())
                .unwrap()
                .list()
                .unwrap()
                .len(),
            0
        );
    }

    #[test]
    fn room_and_member_capacity_are_bounded() {
        let home = tempdir().unwrap();
        let mut store = LocalRoomStore::open(home.path()).unwrap();
        for index in 0..MAX_LOCAL_ROOMS {
            store
                .create(&format!("room {index}"), None, &NO_SESSIONS)
                .unwrap();
        }
        assert_eq!(
            store.create("one too many", None, &NO_SESSIONS),
            Err(RoomError::RoomLimit)
        );
        assert_eq!(store.list().unwrap().len(), MAX_LOCAL_ROOMS);
        assert_eq!(
            LocalRoomStore::open(home.path())
                .unwrap()
                .list()
                .unwrap()
                .len(),
            MAX_LOCAL_ROOMS
        );
        let first = store.list().unwrap()[0].id.clone();
        assert_eq!(store.delete(&first), Ok(true));
        assert_eq!(
            store.create("room 65", None, &NO_SESSIONS).unwrap().title,
            "room 65"
        );

        let member_home = tempdir().unwrap();
        let mut member_store = LocalRoomStore::open(member_home.path()).unwrap();
        let members: Vec<String> = (0..MAX_ROOM_MEMBERS)
            .map(|index| format!("session-{index}"))
            .collect();
        let room = member_store.create("full", None, &members).unwrap();
        assert_eq!(room.session_ids.len(), MAX_ROOM_MEMBERS);
        assert_eq!(
            member_store.join(&room.id, "session-extra"),
            Err(RoomError::MemberLimit)
        );
        // Joining a member again is idempotent, even in a full room.
        let (unchanged, changed) = member_store.join(&room.id, "session-0").unwrap();
        assert!(!changed);
        assert_eq!(unchanged, room);
        let (_, left) = member_store.leave(&room.id, "session-0").unwrap();
        assert!(left);
        let (grown, joined) = member_store.join(&room.id, "session-extra").unwrap();
        assert!(joined);
        assert_eq!(grown.session_ids.len(), MAX_ROOM_MEMBERS);
        let mut too_many = members;
        too_many.push("session-extra".to_owned());
        assert_eq!(
            member_store.create("too many", None, &too_many),
            Err(RoomError::MemberLimit)
        );
    }

    #[test]
    fn room_text_is_one_sanitized_bounded_line() {
        assert_eq!(
            sanitize_room_text("red \u{1b}[31malarm\u{1b}[0m"),
            "red alarm"
        );
        assert_eq!(
            sanitize_room_text("line one\nline two\r\nthree"),
            "line one line two three"
        );
        assert_eq!(sanitize_room_text("ev\u{202e}il"), "evil");
        assert_eq!(sanitize_room_text("a\u{200b}b\u{feff}c"), "abc");
        assert_eq!(sanitize_room_text("a\u{0}b"), "ab");
        let long = sanitize_room_text(&"x".repeat(300));
        assert_eq!(long.chars().count(), MAX_ROOM_TEXT_CHARS);
        assert_eq!(sanitize_room_text(&long), long);
        assert!(is_sanitized_room_text(&long));

        let home = tempdir().unwrap();
        let mut store = LocalRoomStore::open(home.path()).unwrap();
        let room = store
            .create(
                "  Red \u{1b}[31m\u{202e}alert\u{1b}[0m  ",
                Some("two\nlines"),
                &NO_SESSIONS,
            )
            .unwrap();
        assert_eq!(room.title, "Red alert");
        assert_eq!(room.description, "two lines");
        assert!(is_sanitized_room_text(&room.title));
        assert_eq!(room.session_ids.len(), 0);

        for empty in ["", "   ", "\u{1b}[31m\u{1b}[0m", "\u{202e}"] {
            assert_eq!(
                store.create(empty, None, &NO_SESSIONS),
                Err(RoomError::InvalidTitle),
                "{empty:?}"
            );
        }
        assert_eq!(
            store.create(
                &"y".repeat(MAX_ROOM_TEXT_INPUT_BYTES + 1),
                None,
                &NO_SESSIONS
            ),
            Err(RoomError::InvalidTitle)
        );
        assert_eq!(
            store.create(
                "valid",
                Some(&"y".repeat(MAX_ROOM_TEXT_INPUT_BYTES + 1)),
                &NO_SESSIONS
            ),
            Err(RoomError::InvalidDescription)
        );
        assert_eq!(store.list().unwrap(), vec![room]);
    }

    #[test]
    fn identifiers_are_validated_before_any_change() {
        assert!(is_valid_room_id("room-1_A"));
        for invalid in [
            "",
            "has space",
            "../escape",
            "slash/x",
            "é",
            "x".repeat(MAX_ROOM_ID_BYTES + 1).as_str(),
        ] {
            assert!(!is_valid_room_id(invalid), "{invalid:?}");
        }

        let home = tempdir().unwrap();
        let mut store = LocalRoomStore::open(home.path()).unwrap();
        let room = store.create("Deploy", None, &NO_SESSIONS).unwrap();
        for invalid in ["", "has space", "../escape", "room/.."] {
            assert_eq!(store.join(invalid, "alpha"), Err(RoomError::InvalidRoomId));
            assert_eq!(store.leave(invalid, "alpha"), Err(RoomError::InvalidRoomId));
            assert_eq!(store.delete(invalid), Err(RoomError::InvalidRoomId));
        }
        for invalid in ["", "has space", "current", "é", "CURRENT"] {
            assert_eq!(
                store.join(&room.id, invalid),
                Err(RoomError::InvalidSessionId)
            );
            assert_eq!(
                store.create("bad", None, &[invalid]),
                Err(RoomError::InvalidSessionId)
            );
        }
        assert_eq!(
            store.join("room-missing", "alpha"),
            Err(RoomError::NotFound)
        );
        assert_eq!(
            store.leave("room-missing", "alpha"),
            Err(RoomError::NotFound)
        );
        assert_eq!(store.delete("room-missing"), Ok(false));
        assert_eq!(store.list().unwrap(), vec![room]);
    }

    #[test]
    fn membership_and_deletion_are_idempotent_and_persisted() {
        let home = tempdir().unwrap();
        let mut store = LocalRoomStore::open(home.path()).unwrap();
        let room = store.create("Deploy", None, &["alpha"]).unwrap();
        assert_eq!(
            store.join(&room.id, "beta").map(|(_, changed)| changed),
            Ok(true)
        );
        assert_eq!(
            store.join(&room.id, "beta").map(|(_, changed)| changed),
            Ok(false)
        );
        assert_eq!(
            LocalRoomStore::open(home.path()).unwrap().list().unwrap()[0].session_ids,
            vec!["alpha", "beta"]
        );
        assert_eq!(
            store.leave(&room.id, "alpha").map(|(_, changed)| changed),
            Ok(true)
        );
        assert_eq!(
            store.leave(&room.id, "alpha").map(|(_, changed)| changed),
            Ok(false)
        );
        let mut reopened = LocalRoomStore::open(home.path()).unwrap();
        assert_eq!(reopened.list().unwrap()[0].session_ids, vec!["beta"]);
        assert_eq!(store.delete(&room.id), Ok(true));
        assert_eq!(store.delete(&room.id), Ok(false));
        assert_eq!(
            LocalRoomStore::open(home.path())
                .unwrap()
                .list()
                .unwrap()
                .len(),
            0
        );
        let stored = read_store(&local_rooms_path(home.path()));
        assert_eq!(stored["rooms"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn local_rooms_load_once_and_retry_after_the_file_is_repaired() {
        let homeless = LocalRooms::for_home(None);
        assert_eq!(homeless.store().map(|_| ()), Err(RoomError::Unavailable));

        let home = tempdir().unwrap();
        let path = local_rooms_path(home.path());
        std::fs::write(&path, b"broken").unwrap();
        let rooms = LocalRooms::for_home(Some(home.path().to_owned()));
        assert_eq!(rooms.store().map(|_| ()), Err(RoomError::Corrupt));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "broken");

        std::fs::remove_file(&path).unwrap();
        let store = rooms.store().unwrap();
        assert!(Arc::ptr_eq(&store, &rooms.store().unwrap()));
        lock_store(&store)
            .create("Deploy", None, &["alpha"])
            .unwrap();
        assert_eq!(lock_store(&store).list().unwrap().len(), 1);
    }

    fn stored_room(id: &str, title: &str, session_ids: &[&str]) -> LocalRoom {
        LocalRoom {
            id: id.to_owned(),
            title: title.to_owned(),
            description: String::new(),
            session_ids: session_ids.iter().map(ToString::to_string).collect(),
        }
    }

    fn assert_every_change_refused(store: &mut LocalRoomStore, room_id: &str, error: RoomError) {
        assert_eq!(
            store.create("Refused", None, &NO_SESSIONS).err(),
            Some(error)
        );
        assert_eq!(store.join(room_id, "beta").err(), Some(error));
        assert_eq!(store.leave(room_id, "alpha").err(), Some(error));
        assert_eq!(store.delete(room_id).err(), Some(error));
    }

    #[test]
    fn a_file_damaged_after_loading_refuses_every_change_and_is_left_as_it_is() {
        let home = tempdir().unwrap();
        let path = local_rooms_path(home.path());
        let mut store = LocalRoomStore::open(home.path()).unwrap();
        let room = store.create("Deploy", None, &["alpha"]).unwrap();

        std::fs::write(&path, b"not json").unwrap();
        assert_every_change_refused(&mut store, &room.id, RoomError::Corrupt);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "not json");

        let oversized = u64::try_from(MAX_LOCAL_ROOMS_FILE_BYTES).unwrap() + 1;
        std::fs::File::create(&path)
            .unwrap()
            .set_len(oversized)
            .unwrap();
        assert_every_change_refused(&mut store, &room.id, RoomError::Corrupt);
        assert_eq!(std::fs::metadata(&path).unwrap().len(), oversized);

        // The store follows the file once it can be read again.
        std::fs::remove_file(&path).unwrap();
        let second = store.create("Second", None, &["beta"]).unwrap();
        assert_eq!(store.list().unwrap(), vec![second.clone()]);
        assert_eq!(
            LocalRoomStore::open(home.path()).unwrap().list().unwrap(),
            vec![second]
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_link_planted_after_loading_refuses_every_change_and_its_target() {
        let home = tempdir().unwrap();
        let outside = tempdir().unwrap();
        let path = local_rooms_path(home.path());
        let target = outside.path().join("outside.json");
        let target_body = br#"{"version":1,"rooms":[]}"#;
        let mut store = LocalRoomStore::open(home.path()).unwrap();
        let room = store.create("Deploy", None, &["alpha"]).unwrap();
        std::fs::write(&target, target_body).unwrap();
        std::fs::remove_file(&path).unwrap();
        std::os::unix::fs::symlink(&target, &path).unwrap();

        assert_every_change_refused(&mut store, &room.id, RoomError::UnsafeFile);
        assert_eq!(std::fs::read(&target).unwrap(), target_body);
        assert!(
            std::fs::symlink_metadata(&path)
                .unwrap()
                .file_type()
                .is_symlink()
        );

        // Without the link the store starts from what the file holds.
        std::fs::remove_file(&path).unwrap();
        let second = store.create("Second", None, &NO_SESSIONS).unwrap();
        assert_eq!(store.list().unwrap(), vec![second.clone()]);
        assert_eq!(
            LocalRoomStore::open(home.path()).unwrap().list().unwrap(),
            vec![second]
        );
    }

    #[test]
    fn changes_start_from_the_rooms_the_file_holds_now() {
        let home = tempdir().unwrap();
        let mut store = LocalRoomStore::open(home.path()).unwrap();
        let room = store.create("Deploy", None, &["alpha"]).unwrap();

        // Another writer adds a room and changes one while the store is
        // loaded; the store keeps both instead of overwriting them.
        let mut other = LocalRoomStore::open(home.path()).unwrap();
        let external = other.create("External", None, &["beta"]).unwrap();
        let (grown, _) = other.join(&room.id, "gamma").unwrap();
        let second = store.create("Second", None, &NO_SESSIONS).unwrap();
        let kept = vec![grown.clone(), external.clone(), second.clone()];
        assert_eq!(store.list().unwrap(), kept);
        assert_eq!(
            LocalRoomStore::open(home.path()).unwrap().list().unwrap(),
            kept
        );

        // A room another writer removed is absent for this store as well.
        let (joined, changed) = store.join(&external.id, "delta").unwrap();
        assert!(changed);
        assert_eq!(joined.session_ids, vec!["beta", "delta"]);
        assert_eq!(other.delete(&room.id), Ok(true));
        assert_eq!(store.delete(&room.id), Ok(false));
        assert_eq!(store.leave(&room.id, "gamma"), Err(RoomError::NotFound));
        assert_eq!(store.list().unwrap(), vec![joined, second]);
    }

    #[test]
    fn a_failed_write_leaves_the_store_with_what_the_file_holds() {
        let home = tempdir().unwrap();
        let path = local_rooms_path(home.path());
        let mut store = LocalRoomStore::open(home.path()).unwrap();
        let first = store.create("Deploy", None, &["alpha"]).unwrap();

        // The rename published the new rooms before a later step failed: the
        // change is reported as failed while the store agrees with the file.
        let published = vec![first.clone(), stored_room("room-later", "Later", &["beta"])];
        assert_eq!(
            store
                .publish(published.clone(), |home, bytes| -> Result<(), RoomError> {
                    write_store_file(home, bytes)?;
                    Err(RoomError::Unavailable)
                })
                .unwrap_err(),
            RoomError::Unavailable
        );
        assert_eq!(store.list().unwrap(), published);
        assert_eq!(
            LocalRoomStore::open(home.path()).unwrap().list().unwrap(),
            published
        );

        // A write that fails before the rename leaves both unchanged.
        let kept = store.list().unwrap();
        assert_eq!(
            store.publish(Vec::new(), |_, _| -> Result<(), RoomError> {
                Err(RoomError::Unavailable)
            }),
            Err(RoomError::Unavailable)
        );
        assert_eq!(store.list().unwrap(), kept);

        // When the file cannot be read back, the store drops its state and
        // serves nothing until the file can be loaded again.
        assert_eq!(
            store
                .publish(Vec::new(), |home, _| -> Result<(), RoomError> {
                    std::fs::write(local_rooms_path(home), b"broken")
                        .map_err(|error| classify_io(&error))?;
                    Err(RoomError::Unavailable)
                })
                .unwrap_err(),
            RoomError::Unavailable
        );
        assert_eq!(store.list(), Err(RoomError::Corrupt));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "broken");

        let repaired = stored_room("room-repaired", "Repaired", &[]);
        write_store(&path, &json!({ "version": 1, "rooms": [repaired.clone()] }));
        assert_eq!(store.list().unwrap(), vec![repaired.clone()]);
        let added = store.create("Added", None, &NO_SESSIONS).unwrap();
        assert_eq!(store.list().unwrap(), vec![repaired, added]);
    }

    #[tokio::test]
    async fn room_rpc_methods_validate_persist_and_report_the_wire_shape() {
        let home = tempdir().unwrap();
        let state = test_runtime(Some(home.path())).unwrap();
        for id in ["alpha", "beta", "gamma"] {
            seed_session(&state.store, id);
        }
        assert_eq!(
            room_list(&state, 7).unwrap(),
            json!({"rooms": [], "count": 0})
        );

        let created = write(
            &state,
            7,
            "room.create",
            object(&[
                ("title", json!("Launch \u{1b}[31mred\u{1b}[0m")),
                ("description", json!("two\nlines")),
                ("session_ids", json!(["alpha", "beta", "alpha"])),
            ]),
        )
        .await
        .unwrap();
        assert_eq!(created["created"], json!(true));
        let room = created["room"].clone();
        let room_id = room["id"].as_str().unwrap().to_owned();
        assert_eq!(room["title"], json!("Launch red"));
        assert_eq!(room["description"], json!("two lines"));
        assert_eq!(room["session_ids"], json!(["alpha", "beta"]));
        assert_eq!(room["member_count"], json!(2));

        let listed = room_list(&state, 7).unwrap();
        assert_eq!(listed["count"], json!(1));
        assert_eq!(listed["rooms"][0], room);

        let joined = write(
            &state,
            7,
            "room.join",
            object(&[("room_id", json!(room_id)), ("sessionId", json!("gamma"))]),
        )
        .await
        .unwrap();
        assert_eq!(joined["joined"], json!(true));
        assert_eq!(
            joined["room"]["session_ids"],
            json!(["alpha", "beta", "gamma"])
        );
        let again = write(
            &state,
            7,
            "room.join",
            object(&[("room_id", json!(room_id)), ("session_id", json!("gamma"))]),
        )
        .await
        .unwrap();
        assert_eq!(again["joined"], json!(false));

        let left = write(
            &state,
            7,
            "room.leave",
            object(&[("room_id", json!(room_id)), ("session_id", json!("alpha"))]),
        )
        .await
        .unwrap();
        assert_eq!(left["left"], json!(true));
        assert_eq!(left["room"]["session_ids"], json!(["beta", "gamma"]));
        assert_eq!(
            room_list(&state, 7).unwrap()["rooms"][0]["session_ids"],
            json!(["beta", "gamma"])
        );

        let path = local_rooms_path(home.path());
        assert!(path.is_file());
        #[cfg(unix)]
        assert_eq!(mode(&path), 0o600);
        assert_eq!(
            LocalRoomStore::open(home.path()).unwrap().list().unwrap()[0].session_ids,
            vec!["beta", "gamma"]
        );

        let deleted = write(
            &state,
            7,
            "room.delete",
            object(&[("room_id", json!(room_id))]),
        )
        .await
        .unwrap();
        assert_eq!(deleted, json!({"room_id": room_id, "deleted": true}));
        let repeated = write(
            &state,
            7,
            "room.delete",
            object(&[("room_id", json!(room_id))]),
        )
        .await
        .unwrap();
        assert_eq!(repeated["deleted"], json!(false));
        assert_eq!(
            room_list(&state, 7).unwrap(),
            json!({"rooms": [], "count": 0})
        );
    }

    #[tokio::test]
    async fn room_rpc_methods_reject_invalid_requests_without_changing_the_store() {
        let home = tempdir().unwrap();
        let state = test_runtime(Some(home.path())).unwrap();
        seed_session(&state.store, "alpha");
        let created = write(
            &state,
            7,
            "room.create",
            object(&[
                ("title", json!("Deploy")),
                ("session_ids", json!(["alpha"])),
            ]),
        )
        .await
        .unwrap();
        let room_id = created["room"]["id"].as_str().unwrap().to_owned();
        let path = local_rooms_path(home.path());
        let before = std::fs::read(&path).unwrap();
        let too_many: Vec<String> = (0..=MAX_ROOM_MEMBERS)
            .map(|index| format!("session-{index}"))
            .collect();

        for (method, params, code) in [
            ("room.create", object(&[]), INVALID_PARAMS),
            (
                "room.create",
                object(&[("title", json!(7))]),
                INVALID_PARAMS,
            ),
            (
                "room.create",
                object(&[("title", json!("   "))]),
                INVALID_PARAMS,
            ),
            (
                "room.create",
                object(&[("title", json!("Deploy")), ("description", json!(4))]),
                INVALID_PARAMS,
            ),
            (
                "room.create",
                object(&[("title", json!("Deploy")), ("session_ids", json!("alpha"))]),
                INVALID_PARAMS,
            ),
            (
                "room.create",
                object(&[
                    ("title", json!("Deploy")),
                    ("session_ids", json!(["alpha", 4])),
                ]),
                INVALID_PARAMS,
            ),
            (
                "room.create",
                object(&[("title", json!("Deploy")), ("session_ids", json!(too_many))]),
                INVALID_PARAMS,
            ),
            (
                "room.create",
                object(&[
                    ("title", json!("Deploy")),
                    ("session_ids", json!(["not a session id"])),
                ]),
                INVALID_PARAMS,
            ),
            (
                "room.create",
                object(&[
                    ("title", json!("Deploy")),
                    ("session_ids", json!(["missing-session"])),
                ]),
                NOT_FOUND,
            ),
            (
                "room.join",
                object(&[
                    ("room_id", json!("../escape")),
                    ("session_id", json!("alpha")),
                ]),
                INVALID_PARAMS,
            ),
            (
                "room.join",
                object(&[("room_id", json!(room_id)), ("session_id", json!(4))]),
                INVALID_PARAMS,
            ),
            (
                "room.join",
                object(&[
                    ("room_id", json!(room_id)),
                    ("session_id", json!("missing-session")),
                ]),
                NOT_FOUND,
            ),
            (
                "room.join",
                object(&[
                    ("room_id", json!("room-missing")),
                    ("session_id", json!("alpha")),
                ]),
                NOT_FOUND,
            ),
            (
                "room.leave",
                object(&[("room_id", json!(room_id))]),
                INVALID_PARAMS,
            ),
            ("room.delete", object(&[]), INVALID_PARAMS),
        ] {
            let (actual, message) = write(&state, 7, method, params).await.unwrap_err();
            assert_eq!(actual, code, "{method}: {message}");
            assert_eq!(
                std::fs::read(&path).unwrap(),
                before,
                "{method} changed the store"
            );
        }
        assert_eq!(
            write(&state, 7, "room.unknown", object(&[]))
                .await
                .unwrap_err()
                .0,
            METHOD_NOT_FOUND
        );
        assert_eq!(room_list(&state, 7).unwrap()["count"], json!(1));
    }

    #[tokio::test]
    async fn room_rpc_methods_fail_closed_without_a_usable_store() {
        let homeless = test_runtime(None).unwrap();
        assert_eq!(room_list(&homeless, 7).unwrap_err().0, INTERNAL_ERROR);
        let refused = write(
            &homeless,
            7,
            "room.create",
            object(&[("title", json!("Deploy"))]),
        )
        .await
        .unwrap_err();
        assert_eq!(refused.0, INTERNAL_ERROR);
        assert_eq!(refused.1, "local rooms are unavailable");

        let home = tempdir().unwrap();
        let path = local_rooms_path(home.path());
        std::fs::write(&path, b"broken").unwrap();
        let state = test_runtime(Some(home.path())).unwrap();
        assert_eq!(room_list(&state, 7).unwrap_err().0, INTERNAL_ERROR);
        assert_eq!(
            write(
                &state,
                7,
                "room.create",
                object(&[("title", json!("Deploy"))]),
            )
            .await
            .unwrap_err()
            .0,
            INTERNAL_ERROR
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "broken");
    }

    #[tokio::test]
    async fn room_rpc_methods_fail_closed_when_the_file_changes_after_it_was_loaded() {
        let home = tempdir().unwrap();
        let path = local_rooms_path(home.path());
        let state = test_runtime(Some(home.path())).unwrap();
        seed_session(&state.store, "alpha");
        let created = write(
            &state,
            7,
            "room.create",
            object(&[
                ("title", json!("Deploy")),
                ("session_ids", json!(["alpha"])),
            ]),
        )
        .await
        .unwrap();
        let room_id = created["room"]["id"].as_str().unwrap().to_owned();

        std::fs::write(&path, b"not json").unwrap();
        for (method, params) in [
            ("room.create", object(&[("title", json!("Refused"))])),
            (
                "room.join",
                object(&[("room_id", json!(room_id)), ("session_id", json!("alpha"))]),
            ),
            (
                "room.leave",
                object(&[("room_id", json!(room_id)), ("session_id", json!("alpha"))]),
            ),
            ("room.delete", object(&[("room_id", json!(room_id))])),
        ] {
            let (code, message) = write(&state, 7, method, params).await.unwrap_err();
            assert_eq!(code, INTERNAL_ERROR, "{method}: {message}");
            assert_eq!(message, "the local rooms file failed validation");
        }
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "not json");
        assert_eq!(room_list(&state, 7).unwrap()["count"], json!(1));

        // The file decides once it can be read again.
        std::fs::remove_file(&path).unwrap();
        let created = write(
            &state,
            7,
            "room.create",
            object(&[("title", json!("After repair"))]),
        )
        .await
        .unwrap();
        assert_eq!(created["created"], json!(true));
        assert_eq!(created["room"]["title"], json!("After repair"));
        assert_eq!(room_list(&state, 7).unwrap()["count"], json!(1));
        assert_eq!(
            LocalRoomStore::open(home.path())
                .unwrap()
                .list()
                .unwrap()
                .len(),
            1
        );
    }

    #[tokio::test]
    async fn leaving_a_room_works_after_the_session_row_was_deleted() {
        let home = tempdir().unwrap();
        let state = test_runtime(Some(home.path())).unwrap();
        seed_session(&state.store, "alpha");
        let created = write(
            &state,
            7,
            "room.create",
            object(&[
                ("title", json!("Deploy")),
                ("session_ids", json!(["alpha"])),
            ]),
        )
        .await
        .unwrap();
        let room_id = created["room"]["id"].as_str().unwrap().to_owned();

        assert!(
            state
                .store
                .delete_session(&SessionId("alpha".to_owned()))
                .unwrap(),
            "fixture session was not deleted"
        );

        let left = write(
            &state,
            7,
            "room.leave",
            object(&[("room_id", json!(room_id)), ("session_id", json!("alpha"))]),
        )
        .await
        .unwrap();
        assert_eq!(left["left"], json!(true));
        assert_eq!(left["room"]["session_ids"], json!([]));
        assert_eq!(
            LocalRoomStore::open(home.path()).unwrap().list().unwrap()[0].session_ids,
            Vec::<String>::new()
        );
    }

    #[tokio::test]
    async fn another_connection_cannot_delete_a_room_holding_its_sessions() {
        let home = tempdir().unwrap();
        let state = test_runtime(Some(home.path())).unwrap();
        seed_session(&state.store, "alpha");
        let mut owner = WsConnectionState::new(&state);
        assert!(owner.claim(&SessionId("alpha".to_owned())).unwrap());

        let created = write(
            &state,
            owner.conn_id,
            "room.create",
            object(&[("title", json!("Owned")), ("session_ids", json!(["alpha"]))]),
        )
        .await
        .unwrap();
        let room_id = created["room"]["id"].as_str().unwrap().to_owned();

        let outsider = WsConnectionState::new(&state);
        let refusal = write(
            &state,
            outsider.conn_id,
            "room.delete",
            object(&[("room_id", json!(room_id))]),
        )
        .await
        .unwrap_err();
        assert_eq!(refusal.0, -32001, "{}", refusal.1);
        assert_eq!(
            room_list(&state, owner.conn_id).unwrap()["count"],
            json!(1),
            "the refused delete removed the room"
        );

        let deleted = write(
            &state,
            owner.conn_id,
            "room.delete",
            object(&[("room_id", json!(room_id))]),
        )
        .await
        .unwrap();
        assert_eq!(deleted["deleted"], json!(true));
    }
}
