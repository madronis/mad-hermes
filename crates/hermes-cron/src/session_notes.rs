//! One-shot notes about a chat's scheduled jobs for its next turn.
//!
//! The notes cover what happened after the model last spoke: a turn-end card's
//! answer, a job removed with Undo, or an interrupted/unsaved outcome. They are
//! keyed by session id because the process that answers a card is not
//! necessarily the process that serves the chat. Reading drains the queue, so
//! a note is delivered once and the cached conversation prefix never changes.
//! A note reaches the prompt whole up to the tool-result limit; a longer one
//! keeps both ends around a counted, visible notice naming what was cut.
//!
//! Persistence is deliberately conservative: notes live beside the cron store,
//! are capped within and across sessions, are sanitized before they reach a
//! terminal, and are written through a same-directory temporary file followed
//! by an atomic rename.
//! Every transaction holds both an in-process mutex and an advisory file lock,
//! and symlink targets are never followed for a read, write, unlink, or lock.

use std::collections::HashSet;
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};

#[cfg(unix)]
use std::os::fd::OwnedFd;

use hermes_core::paths::HermesHome;
use hermes_security::PathPolicy;
use serde::de::{MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

/// Maximum queued notes retained for one session (newest kept).
pub const MAX_NOTES_PER_SESSION: usize = 20;
/// Maximum distinct sessions retained in least-recently-updated order.
pub const MAX_NOTE_SESSIONS: usize = 500;
/// Maximum Undo-to-session mappings retained (newest kept).
pub const MAX_UNDO_ENTRIES: usize = 200;

const NOTES_FILE_NAME: &str = "session_notes.json";
const UNDO_FILE_NAME: &str = "session_undo.json";
const LOCK_FILE_NAME: &str = ".session_notes.lock";
/// Whole-text ceiling for one queued job note, the tool-result limit.
///
/// A note reaches a chat's next turn whole up to this limit; a longer one
/// keeps both ends around a counted, visible notice naming what was cut.
const MAX_NOTE_CHARS: usize = hermes_core::DEFAULT_RESULT_SIZE_CHARS;
const MAX_SESSION_ID_BYTES: usize = 1024;
const MAX_STORE_BYTES: usize = 8 * 1024 * 1024;
const MAX_STORE_BYTES_U64: u64 = 8 * 1024 * 1024;

#[cfg(windows)]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
#[cfg(windows)]
const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

/// A cron session-note persistence failure.
#[derive(Debug, thiserror::Error)]
pub enum SessionNoteError {
    /// The cron directory could not be resolved or accessed.
    #[error("cron session note I/O failed: {0}")]
    Io(#[from] io::Error),
    /// The active Hermes home could not be resolved.
    #[error("cannot resolve the Hermes home for cron session notes: {0}")]
    Home(#[from] hermes_core::HermesError),
}

/// Result type for cron session-note operations.
pub type SessionNoteResult<T> = Result<T, SessionNoteError>;

/// A profile-scoped queue of notes about scheduled jobs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionNoteStore {
    cron_dir: PathBuf,
}

/// A pinned cron directory that confines every store-file operation.
#[cfg(unix)]
struct NoteDirectory {
    dir_fd: OwnedFd,
}

/// A canonical, confined cron directory for platforms without directory fds.
#[cfg(not(unix))]
struct NoteDirectory {
    policy: PathPolicy,
}

/// The process and operating-system locks held for one store transaction.
struct SessionNoteTransaction {
    // Field order releases the OS lock, then the pinned directory, then the
    // process mutex, so intra-process callers never overtake a live OS lock.
    _lock_file: File,
    directory: NoteDirectory,
    _process_guard: MutexGuard<'static, ()>,
}

impl NoteDirectory {
    #[cfg(unix)]
    fn open(cron_dir: &Path) -> SessionNoteResult<Self> {
        // This PathPolicy helper creates and opens every ancestor and the leaf
        // with O_NOFOLLOW, returning the pinned descriptor used by all in-dir
        // helpers below.
        let dir_fd =
            PathPolicy::open_or_create_private_dir(cron_dir).map_err(hermes_error_to_io)?;
        Ok(Self { dir_fd })
    }

    #[cfg(not(unix))]
    fn open(cron_dir: &Path) -> SessionNoteResult<Self> {
        ensure_note_directory(cron_dir)?;
        let policy = PathPolicy::new(cron_dir).map_err(hermes_error_to_io)?;
        Ok(Self { policy })
    }

    #[cfg(unix)]
    fn open_lock_file(&self) -> io::Result<File> {
        PathPolicy::open_lock_file_in_dir(&self.dir_fd, LOCK_FILE_NAME)
    }

    #[cfg(not(unix))]
    fn open_lock_file(&self) -> io::Result<File> {
        let path = self.path_for(LOCK_FILE_NAME);
        self.policy
            .check_write(Path::new(LOCK_FILE_NAME))
            .map_err(hermes_error_to_io)?;
        reject_symlinked_confined_path(&self.policy, &path)?;

        let mut options = std::fs::OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
        }
        let file = options.open(&path)?;
        let metadata = std::fs::symlink_metadata(&path)?;
        if metadata_is_link(&metadata) || !metadata.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "cron session-note lock entry is not a regular file",
            ));
        }
        Ok(file)
    }

    #[cfg(unix)]
    fn open_read(&self, file_name: &str) -> io::Result<Option<File>> {
        PathPolicy::open_regular_read_in_dir(&self.dir_fd, file_name)
    }

    #[cfg(not(unix))]
    fn open_read(&self, file_name: &str) -> io::Result<Option<File>> {
        let path = self.path_for(file_name);
        reject_symlinked_confined_path(&self.policy, &path)?;
        match self.policy.open_read(Path::new(file_name)) {
            Ok(file) => Ok(Some(file)),
            Err(error) => {
                let error = hermes_error_to_io(error);
                if error.kind() == io::ErrorKind::NotFound {
                    Ok(None)
                } else {
                    Err(error)
                }
            }
        }
    }

    #[cfg(unix)]
    fn write_atomic(&self, file_name: &str, bytes: &[u8]) -> io::Result<()> {
        PathPolicy::write_atomic_in_dir(&self.dir_fd, file_name, bytes)
    }

    #[cfg(not(unix))]
    fn write_atomic(&self, file_name: &str, bytes: &[u8]) -> io::Result<()> {
        let path = self.path_for(file_name);
        reject_symlinked_confined_path(&self.policy, &path)?;
        self.policy
            .write_atomic(Path::new(file_name), bytes, false)
            .map_err(hermes_error_to_io)
    }

    #[cfg(unix)]
    fn remove_regular(&self, file_name: &str) -> io::Result<()> {
        let _removed = PathPolicy::unlink_regular_in_dir(&self.dir_fd, file_name)?;
        Ok(())
    }

    #[cfg(not(unix))]
    fn remove_regular(&self, file_name: &str) -> io::Result<()> {
        let path = self.path_for(file_name);
        self.policy
            .check_write(Path::new(file_name))
            .map_err(hermes_error_to_io)?;
        reject_symlinked_confined_path(&self.policy, &path)?;
        match std::fs::symlink_metadata(&path) {
            Ok(metadata) if metadata_is_link(&metadata) || !metadata.is_file() => {
                Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "cron session-note removal target is not a regular file",
                ))
            }
            Ok(_) => std::fs::remove_file(path),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error),
        }
    }

    #[cfg(not(unix))]
    fn path_for(&self, file_name: &str) -> PathBuf {
        self.policy.root().join(file_name)
    }
}

impl SessionNoteStore {
    /// Construct a note store rooted at a cron directory.
    pub fn new(cron_dir: impl AsRef<Path>) -> Self {
        Self {
            cron_dir: cron_dir.as_ref().to_path_buf(),
        }
    }

    /// Resolve the active profile's `<HERMES_HOME>/cron` directory.
    pub fn from_home() -> SessionNoteResult<Self> {
        let home = HermesHome::resolve(None, None)?;
        Ok(Self::new(home.root().join("cron")))
    }

    /// The cron directory backing this store.
    pub fn cron_dir(&self) -> &Path {
        &self.cron_dir
    }

    /// Path to the bounded session-note queues.
    pub fn notes_path(&self) -> PathBuf {
        self.cron_dir.join(NOTES_FILE_NAME)
    }

    /// Path to the bounded Undo-to-session mappings.
    pub fn undo_path(&self) -> PathBuf {
        self.cron_dir.join(UNDO_FILE_NAME)
    }

    fn transaction(&self) -> SessionNoteResult<SessionNoteTransaction> {
        let process_guard = note_lock()?;
        let directory = NoteDirectory::open(&self.cron_dir)?;
        let lock_file = directory.open_lock_file()?;
        lock_file.lock()?;
        Ok(SessionNoteTransaction {
            _lock_file: lock_file,
            directory,
            _process_guard: process_guard,
        })
    }

    /// Queue `note` for `session_id`'s next turn.
    ///
    /// Empty ids and notes are no-ops. The newest [`MAX_NOTES_PER_SESSION`]
    /// notes are retained, oldest-first. Updated sessions become newest in the
    /// session order, bounded by [`MAX_NOTE_SESSIONS`] and the store byte limit.
    pub fn add_session_note(&self, session_id: &str, note: &str) -> SessionNoteResult<()> {
        if session_id.is_empty() || note.is_empty() {
            return Ok(());
        }
        validate_session_id(session_id)?;
        let note = prepare_note(note);
        if note.is_empty() {
            return Ok(());
        }

        let transaction = self.transaction()?;
        Self::queue_note(&transaction, session_id, note)
    }

    fn queue_note(
        transaction: &SessionNoteTransaction,
        session_id: &str,
        note: String,
    ) -> SessionNoteResult<()> {
        let mut entries = read_notes(&transaction.directory, NOTES_FILE_NAME)?;
        let position = entries
            .iter()
            .position(|(existing, _)| existing == session_id);
        if let Some(position) = position {
            let (existing, mut notes) = entries.remove(position);
            notes.push(note);
            if notes.len() > MAX_NOTES_PER_SESSION {
                let excess = notes.len() - MAX_NOTES_PER_SESSION;
                drop(notes.drain(..excess));
            }
            entries.push((existing, notes));
        } else {
            entries.push((session_id.to_owned(), vec![note]));
        }
        if entries.len() > MAX_NOTE_SESSIONS {
            let excess = entries.len() - MAX_NOTE_SESSIONS;
            drop(entries.drain(..excess));
        }

        let mut encoded = encode_ordered(&entries)?;
        while encoded.len() > MAX_STORE_BYTES && entries.len() > 1 {
            drop(entries.drain(..1));
            encoded = encode_ordered(&entries)?;
        }
        write_encoded_ordered(&transaction.directory, NOTES_FILE_NAME, &entries, &encoded)?;
        Ok(())
    }

    /// The session ids that have an entry in the queued-note map.
    pub fn sessions_with_notes(&self) -> SessionNoteResult<HashSet<String>> {
        let transaction = self.transaction()?;
        Ok(read_notes(&transaction.directory, NOTES_FILE_NAME)?
            .into_iter()
            .map(|(session_id, _)| session_id)
            .collect())
    }

    /// Remove and return every queued note for `session_id`, oldest first.
    ///
    /// A failed rewrite leaves the notes in place for a later retry.
    pub fn pop_session_notes(&self, session_id: &str) -> SessionNoteResult<String> {
        if session_id.is_empty() {
            return Ok(String::new());
        }
        validate_session_id(session_id)?;

        let transaction = self.transaction()?;
        Self::pop_session_notes_locked(&transaction, session_id)
    }

    fn pop_session_notes_locked(
        transaction: &SessionNoteTransaction,
        session_id: &str,
    ) -> SessionNoteResult<String> {
        let mut entries = read_notes(&transaction.directory, NOTES_FILE_NAME)?;
        let position = entries
            .iter()
            .position(|(existing, _)| existing == session_id);
        let Some(position) = position else {
            return Ok(String::new());
        };
        let (_, notes) = entries.remove(position);
        if notes.is_empty() {
            return Ok(String::new());
        }
        write_notes(&transaction.directory, NOTES_FILE_NAME, &entries)?;
        Ok(notes.join("\n"))
    }

    /// Drain notes for the current session id and every earlier id a
    /// compression pass rotated away, preserving order and dropping duplicates.
    pub fn drain_session_notes<I, S>(&self, session_ids: I) -> SessionNoteResult<String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut seen = HashSet::new();
        let mut drained = Vec::new();
        let transaction = self.transaction()?;
        for session_id in session_ids {
            let session_id = session_id.as_ref();
            if session_id.is_empty() || !seen.insert(session_id.to_owned()) {
                continue;
            }
            validate_session_id(session_id)?;
            let note = Self::pop_session_notes_locked(&transaction, session_id)?;
            if !note.is_empty() {
                drained.push(note);
            }
        }
        Ok(drained.join("\n"))
    }

    /// Remember which chat offered `Undo: /cron remove <job_id>`.
    pub fn remember_undo(&self, job_id: &str, session_id: &str) -> SessionNoteResult<()> {
        if job_id.is_empty() || session_id.is_empty() {
            return Ok(());
        }
        validate_session_id(session_id)?;

        let transaction = self.transaction()?;
        let mut entries = read_undo(&transaction.directory, UNDO_FILE_NAME)?;
        entries.retain(|(_, owner)| !owner.is_empty());
        let position = entries.iter().position(|(existing, _)| existing == job_id);
        if let Some(position) = position {
            entries.remove(position);
        }
        entries.push((job_id.to_owned(), session_id.to_owned()));
        if entries.len() > MAX_UNDO_ENTRIES {
            let excess = entries.len() - MAX_UNDO_ENTRIES;
            drop(entries.drain(..excess));
        }
        write_undo(&transaction.directory, UNDO_FILE_NAME, &entries)?;
        Ok(())
    }

    /// Turn a text Undo into a note for the chat that saved the job.
    ///
    /// The Undo mapping is consumed even when no note can be queued, matching
    /// the one-shot nature of `/cron remove <job_id>`.
    pub fn note_undo_removal(&self, job_id: &str, name: &str) -> SessionNoteResult<()> {
        if job_id.is_empty() {
            return Ok(());
        }

        let transaction = self.transaction()?;
        let mut entries = read_undo(&transaction.directory, UNDO_FILE_NAME)?;
        let position = entries.iter().position(|(existing, _)| existing == job_id);
        let owner = if let Some(position) = position {
            entries.remove(position).1
        } else {
            String::new()
        };
        write_undo(&transaction.directory, UNDO_FILE_NAME, &entries)?;

        if owner.is_empty() {
            return Ok(());
        }
        validate_session_id(&owner)?;
        let note = prepare_note(&undo_removal_note(name, job_id));
        if note.is_empty() {
            return Ok(());
        }
        Self::queue_note(&transaction, &owner, note)
    }
}

/// The active profile's cron session-note store.
pub fn default_session_note_store() -> SessionNoteResult<SessionNoteStore> {
    SessionNoteStore::from_home()
}

/// The active profile's `session_notes.json` path.
pub fn default_session_notes_path() -> SessionNoteResult<PathBuf> {
    Ok(default_session_note_store()?.notes_path())
}

/// The active profile's `session_undo.json` path.
pub fn default_session_undo_path() -> SessionNoteResult<PathBuf> {
    Ok(default_session_note_store()?.undo_path())
}

/// The active profile's queued-note path.
pub fn session_notes_path() -> SessionNoteResult<PathBuf> {
    default_session_notes_path()
}

/// The active profile's Undo-mapping path.
pub fn session_undo_path() -> SessionNoteResult<PathBuf> {
    default_session_undo_path()
}

/// Queue a note for a session's next turn using the active profile store.
pub fn add_session_note(session_id: &str, note: &str) -> SessionNoteResult<()> {
    if session_id.is_empty() || note.is_empty() {
        return Ok(());
    }
    default_session_note_store()?.add_session_note(session_id, note)
}

/// The session ids with queued notes in the active profile store.
pub fn sessions_with_notes() -> SessionNoteResult<HashSet<String>> {
    default_session_note_store()?.sessions_with_notes()
}

/// Drain one session's queued notes from the active profile store.
pub fn pop_session_notes(session_id: &str) -> SessionNoteResult<String> {
    if session_id.is_empty() {
        return Ok(String::new());
    }
    default_session_note_store()?.pop_session_notes(session_id)
}

/// Drain rotated session ids from the active profile store.
pub fn drain_session_notes<I, S>(session_ids: I) -> SessionNoteResult<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    default_session_note_store()?.drain_session_notes(session_ids)
}

/// Remember the chat that offered Undo for a job in the active profile store.
pub fn remember_undo(job_id: &str, session_id: &str) -> SessionNoteResult<()> {
    if job_id.is_empty() || session_id.is_empty() {
        return Ok(());
    }
    default_session_note_store()?.remember_undo(job_id, session_id)
}

/// Record a text Undo removal for the chat that saved the job.
pub fn note_undo_removal(job_id: &str, name: &str) -> SessionNoteResult<()> {
    default_session_note_store()?.note_undo_removal(job_id, name)
}

/// Build the exact note queued when a job is removed through its text Undo.
pub fn undo_removal_note(name: &str, job_id: &str) -> String {
    let sanitized_name = sanitize_session_note(name);
    let display_name = if sanitized_name.is_empty() {
        sanitize_session_note(job_id)
    } else {
        sanitized_name
    };
    format!("[Schedule] The user removed \"{display_name}\" with Undo; it is no longer scheduled.")
}

/// Strip terminal control, ANSI escape, bidi, and invisible format characters
/// from a note while preserving line breaks.
pub fn sanitize_session_note(note: &str) -> String {
    let mut output = String::with_capacity(note.len());
    let mut chars = note.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\u{1B}' => skip_escape(&mut chars),
            '\u{009B}' => skip_csi(&mut chars),
            '\u{009D}' => skip_control_string(&mut chars),
            '\u{0090}' | '\u{0098}' | '\u{009E}' | '\u{009F}' => {
                skip_control_string(&mut chars);
            }
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                output.push('\n');
            }
            '\n' => output.push('\n'),
            '\t' => output.push_str("    "),
            _ if ch.is_control() || is_format_char(ch) => {}
            _ => output.push(ch),
        }
    }
    output
}

fn prepare_note(note: &str) -> String {
    let sanitized = sanitize_session_note(note);
    // Job context reaches the prompt whole up to the tool-result limit;
    // beyond it both ends survive around a counted, visible notice, so the
    // prompt always names how much of the full text was cut instead of
    // silently losing the middle.
    hermes_core::elide_long_text(&sanitized, MAX_NOTE_CHARS, "CRON CONTEXT")
}

fn validate_session_id(session_id: &str) -> SessionNoteResult<()> {
    if session_id.len() > MAX_SESSION_ID_BYTES {
        return Err(
            io::Error::new(io::ErrorKind::InvalidInput, "cron session id is too long").into(),
        );
    }
    if session_id
        .chars()
        .any(|ch| ch.is_control() || is_format_char(ch))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "cron session id contains control or bidi formatting characters",
        )
        .into());
    }
    Ok(())
}

fn note_lock() -> io::Result<MutexGuard<'static, ()>> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .map_err(|_| io::Error::other("cron session note lock is poisoned"))
}

fn hermes_error_to_io(error: hermes_core::HermesError) -> io::Error {
    match error {
        hermes_core::HermesError::Io(error) => error,
        other => io::Error::other(other.to_string()),
    }
}

fn read_notes(
    directory: &NoteDirectory,
    file_name: &str,
) -> SessionNoteResult<Vec<(String, Vec<String>)>> {
    Ok(read_ordered(directory, file_name)?
        .into_iter()
        .filter_map(|(session_id, value)| {
            let notes = value.as_array()?;
            Some((
                session_id,
                notes
                    .iter()
                    .map(json_value_to_text)
                    .map(|note| prepare_note(&note))
                    .collect::<Vec<_>>(),
            ))
        })
        .collect())
}

fn read_undo(
    directory: &NoteDirectory,
    file_name: &str,
) -> SessionNoteResult<Vec<(String, String)>> {
    Ok(read_ordered(directory, file_name)?
        .into_iter()
        .filter_map(|(job_id, value)| {
            let values = value.as_array()?;
            let owner = values.first().map_or_default(json_value_to_text);
            Some((job_id, owner))
        })
        .collect())
}

fn json_value_to_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        other => other.to_string(),
    }
}

fn write_notes(
    directory: &NoteDirectory,
    file_name: &str,
    entries: &[(String, Vec<String>)],
) -> SessionNoteResult<()> {
    write_ordered(directory, file_name, entries)
}

fn write_undo(
    directory: &NoteDirectory,
    file_name: &str,
    entries: &[(String, String)],
) -> SessionNoteResult<()> {
    let serialized: Vec<(String, Vec<String>)> = entries
        .iter()
        .map(|(job_id, session_id)| (job_id.clone(), vec![session_id.clone()]))
        .collect();
    write_ordered(directory, file_name, &serialized)
}

fn encode_ordered(entries: &[(String, Vec<String>)]) -> SessionNoteResult<Vec<u8>> {
    Ok(serde_json::to_vec(&OrderedJsonMap { entries })
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?)
}

fn write_ordered(
    directory: &NoteDirectory,
    file_name: &str,
    entries: &[(String, Vec<String>)],
) -> SessionNoteResult<()> {
    let encoded = encode_ordered(entries)?;
    write_encoded_ordered(directory, file_name, entries, &encoded)
}

fn write_encoded_ordered(
    directory: &NoteDirectory,
    file_name: &str,
    entries: &[(String, Vec<String>)],
    encoded: &[u8],
) -> SessionNoteResult<()> {
    if encoded.len() > MAX_STORE_BYTES {
        return Err(store_too_large(file_name).into());
    }
    if entries.is_empty() {
        directory.remove_regular(file_name)?;
        return Ok(());
    }
    directory.write_atomic(file_name, encoded)?;
    Ok(())
}

fn read_ordered(
    directory: &NoteDirectory,
    file_name: &str,
) -> SessionNoteResult<Vec<(String, Value)>> {
    let Some(bytes) = read_bounded(directory, file_name)? else {
        return Ok(Vec::new());
    };
    let bytes = bytes
        .strip_prefix(&[0xEF, 0xBB, 0xBF])
        .map_or(bytes.as_slice(), |stripped| stripped);
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    let entries = OrderedEntries::deserialize(&mut deserializer).map_err(|error| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("cron session-note store '{file_name}' is not valid JSON: {error}"),
        )
    })?;
    deserializer.end().map_err(|error| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("cron session-note store '{file_name}' has trailing data: {error}"),
        )
    })?;
    Ok(entries.0)
}

fn read_bounded(directory: &NoteDirectory, file_name: &str) -> SessionNoteResult<Option<Vec<u8>>> {
    let Some(file) = directory.open_read(file_name)? else {
        return Ok(None);
    };
    let metadata = file.metadata()?;
    if metadata.len() > MAX_STORE_BYTES_U64 {
        return Err(store_too_large(file_name).into());
    }
    let mut limited = file.take(MAX_STORE_BYTES_U64.saturating_add(1));
    let mut bytes = Vec::new();
    limited.read_to_end(&mut bytes)?;
    if bytes.len() > MAX_STORE_BYTES {
        return Err(store_too_large(file_name).into());
    }
    Ok(Some(bytes))
}

fn store_too_large(file_name: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("cron session-note store '{file_name}' exceeds {MAX_STORE_BYTES} bytes"),
    )
}

#[cfg(not(unix))]
fn ensure_note_directory(path: &Path) -> io::Result<()> {
    use std::path::Component;

    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    if absolute.as_os_str().is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "cron session-note directory path is empty",
        ));
    }
    if absolute
        .components()
        .any(|component| component == Component::ParentDir)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "cron session-note directory path must not contain '..'",
        ));
    }

    let mut ancestors = absolute.ancestors().collect::<Vec<_>>();
    ancestors.reverse();
    for probe in ancestors {
        if probe.as_os_str().is_empty() {
            continue;
        }
        match std::fs::symlink_metadata(probe) {
            Ok(metadata) => ensure_plain_directory(probe, &metadata)?,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                match std::fs::create_dir(probe) {
                    Ok(()) => {}
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                    Err(error) => return Err(error),
                }
                let metadata = std::fs::symlink_metadata(probe)?;
                ensure_plain_directory(probe, &metadata)?;
            }
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

#[cfg(not(unix))]
fn ensure_plain_directory(path: &Path, metadata: &std::fs::Metadata) -> io::Result<()> {
    if metadata_is_link(metadata) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "cron session-note directory '{}' traverses a symbolic link",
                path.display()
            ),
        ));
    }
    if !metadata.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::NotADirectory,
            format!(
                "cron session-note directory component '{}' is not a directory",
                path.display()
            ),
        ));
    }
    Ok(())
}

#[cfg(not(unix))]
fn reject_symlinked_confined_path(policy: &PathPolicy, path: &Path) -> io::Result<()> {
    use std::path::Component;

    let tail = path.strip_prefix(policy.root()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "cron session-note path '{}' escapes '{}'",
                path.display(),
                policy.root().display()
            ),
        )
    })?;
    let mut probe = policy.root().to_path_buf();
    for component in tail.components() {
        let Component::Normal(name) = component else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cron session-note path has a non-normal component",
            ));
        };
        probe.push(name);
        match std::fs::symlink_metadata(&probe) {
            Ok(metadata) if metadata_is_link(&metadata) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "cron session-note path '{}' traverses a symbolic link",
                        probe.display()
                    ),
                ));
            }
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

#[cfg(windows)]
fn metadata_is_link(metadata: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;

    metadata.file_type().is_symlink()
        || metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
}

#[cfg(all(not(unix), not(windows)))]
fn metadata_is_link(metadata: &std::fs::Metadata) -> bool {
    metadata.file_type().is_symlink()
}

struct OrderedJsonMap<'a> {
    entries: &'a [(String, Vec<String>)],
}

impl Serialize for OrderedJsonMap<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut map = serializer.serialize_map(Some(self.entries.len()))?;
        for (key, value) in self.entries {
            map.serialize_entry(key, value)?;
        }
        map.end()
    }
}

struct OrderedEntries(Vec<(String, Value)>);

impl<'de> Deserialize<'de> for OrderedEntries {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_map(OrderedEntriesVisitor)
    }
}

struct OrderedEntriesVisitor;

impl<'de> Visitor<'de> for OrderedEntriesVisitor {
    type Value = OrderedEntries;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("an object of cron session-note lists")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut entries = Vec::new();
        while let Some((key, value)) = map.next_entry::<String, Value>()? {
            entries.push((key, value));
        }
        Ok(OrderedEntries(entries))
    }
}

fn skip_escape<I>(chars: &mut std::iter::Peekable<I>)
where
    I: Iterator<Item = char>,
{
    let Some(next) = chars.next() else {
        return;
    };
    match next {
        '[' => skip_csi(chars),
        ']' | 'P' | 'X' | '^' | '_' => skip_control_string(chars),
        _ => {}
    }
}

fn skip_csi<I>(chars: &mut std::iter::Peekable<I>)
where
    I: Iterator<Item = char>,
{
    for next in chars.by_ref() {
        let code = u32::from(next);
        if (0x40..=0x7E).contains(&code) {
            break;
        }
        if next == '\u{1B}' || next == '\u{009B}' {
            break;
        }
    }
}

fn skip_control_string<I>(chars: &mut std::iter::Peekable<I>)
where
    I: Iterator<Item = char>,
{
    while let Some(next) = chars.next() {
        if next == '\u{0007}' || next == '\u{009C}' {
            break;
        }
        if next == '\u{1B}' {
            if chars.peek() == Some(&'\\') {
                chars.next();
            }
            break;
        }
    }
}

fn is_format_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{061C}'
            | '\u{00AD}'
            | '\u{034F}'
            | '\u{0600}'..='\u{0605}'
            | '\u{06DD}'
            | '\u{070F}'
            | '\u{0890}'..='\u{0891}'
            | '\u{08E2}'
            | '\u{115F}'..='\u{1160}'
            | '\u{17B4}'..='\u{17B5}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200F}'
            | '\u{2028}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}'
            | '\u{3164}'
            | '\u{FEFF}'
            | '\u{FFA0}'
            | '\u{FFF9}'..='\u{FFFB}'
            | '\u{110BD}'
            | '\u{110CD}'
            | '\u{13430}'..='\u{1343F}'
            | '\u{1BCA0}'..='\u{1BCA3}'
            | '\u{1D173}'..='\u{1D17A}'
            | '\u{E0000}'..='\u{E007F}'
    )
}

#[cfg(test)]
mod tests {
    use std::fs::{self, OpenOptions};
    use std::time::Duration;

    use serde_json::json;
    use tempfile::TempDir;

    use super::*;

    fn must<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
        match result {
            Ok(value) => value,
            Err(error) => panic!("test operation failed: {error:?}"),
        }
    }

    fn test_store() -> (TempDir, SessionNoteStore) {
        let directory = must(tempfile::tempdir());
        let store = SessionNoteStore::new(directory.path().join("cron"));
        (directory, store)
    }

    #[test]
    fn notes_are_oldest_first_and_bounded_per_session() {
        let (_directory, store) = test_store();
        for index in 0..25 {
            must(store.add_session_note("session-a", &format!("note-{index}")));
        }
        must(store.add_session_note("session-b", "other"));
        assert_eq!(
            must(store.sessions_with_notes()),
            HashSet::from(["session-a".to_owned(), "session-b".to_owned()])
        );

        let drained = must(store.pop_session_notes("session-a"));
        let lines: Vec<&str> = drained.lines().collect();
        assert_eq!(lines.len(), MAX_NOTES_PER_SESSION);
        assert_eq!(lines.first().copied(), Some("note-5"));
        assert_eq!(lines.last().copied(), Some("note-24"));
        assert_eq!(must(store.pop_session_notes("session-a")), "");
        assert_eq!(must(store.pop_session_notes("session-b")), "other");
        assert!(!store.notes_path().exists());
    }

    #[test]
    fn session_updates_promote_lru_and_cap_evicts_oldest() {
        let (_directory, store) = test_store();
        for index in 0..MAX_NOTE_SESSIONS {
            must(store.add_session_note(&format!("session-{index}"), "first"));
        }
        must(store.add_session_note("session-0", "promoted"));
        let newest = format!("session-{MAX_NOTE_SESSIONS}");
        must(store.add_session_note(&newest, "newest"));

        let transaction = must(store.transaction());
        let entries = must(read_notes(&transaction.directory, NOTES_FILE_NAME));
        assert_eq!(entries.len(), MAX_NOTE_SESSIONS);
        assert_eq!(
            entries.first().map(|(session_id, _)| session_id.as_str()),
            Some("session-2")
        );
        assert_eq!(
            entries
                .iter()
                .position(|(session_id, _)| session_id == "session-0"),
            Some(MAX_NOTE_SESSIONS - 2)
        );
        assert_eq!(
            entries.last().map(|(session_id, _)| session_id.as_str()),
            Some(newest.as_str())
        );
        assert_eq!(
            entries
                .get(MAX_NOTE_SESSIONS - 2)
                .map(|(_, notes)| notes.as_slice()),
            Some(["first".to_owned(), "promoted".to_owned()].as_slice())
        );
    }

    #[test]
    fn byte_pressure_evicts_oldest_sessions_and_preserves_the_new_write() {
        let (_directory, store) = test_store();
        let full_note = "x".repeat(MAX_NOTE_CHARS);
        let mut seed = Vec::new();
        for index in 0..4 {
            seed.push((
                format!("old-{index}"),
                vec![full_note.clone(); MAX_NOTES_PER_SESSION],
            ));
        }
        seed.push((
            "old-4".to_owned(),
            vec![
                full_note.clone(),
                full_note.clone(),
                full_note.clone(),
                "y".repeat(80_000),
            ],
        ));
        {
            let transaction = must(store.transaction());
            must(write_notes(&transaction.directory, NOTES_FILE_NAME, &seed));
        }

        let new_note = "n".repeat(MAX_NOTE_CHARS);
        must(store.add_session_note("new-session", &new_note));

        let entries = {
            let transaction = must(store.transaction());
            must(read_notes(&transaction.directory, NOTES_FILE_NAME))
        };
        let ids: Vec<&str> = entries
            .iter()
            .map(|(session_id, _)| session_id.as_str())
            .collect();
        assert_eq!(ids, vec!["old-1", "old-2", "old-3", "old-4", "new-session"]);
        assert_eq!(
            entries
                .last()
                .and_then(|(_, notes)| notes.first())
                .map(String::as_str),
            Some(new_note.as_str())
        );
        assert!(must(fs::metadata(store.notes_path())).len() <= MAX_STORE_BYTES_U64);
    }

    #[test]
    fn empty_additions_are_noops_and_do_not_create_a_store() {
        let (_directory, store) = test_store();
        must(store.add_session_note("", "note"));
        must(store.add_session_note("session", ""));
        assert!(!store.cron_dir().exists());
    }

    #[test]
    fn the_file_lock_is_held_across_a_transaction_and_serializes_mutations() {
        let (_directory, store) = test_store();
        let transaction = must(store.transaction());
        let lock_path = store.cron_dir().join(LOCK_FILE_NAME);
        let probe = must(OpenOptions::new().read(true).write(true).open(&lock_path));
        assert!(probe.try_lock().is_err());

        let worker_store = store.clone();
        let worker =
            std::thread::spawn(move || worker_store.add_session_note("session", "serialized"));
        std::thread::sleep(Duration::from_millis(50));
        assert!(!worker.is_finished());
        assert!(!store.notes_path().exists());

        drop(probe);
        drop(transaction);
        match worker.join() {
            Ok(result) => must(result),
            Err(payload) => panic!("session-note worker panicked: {payload:?}"),
        }
        assert_eq!(must(store.pop_session_notes("session")), "serialized");
    }

    #[test]
    fn an_oversized_snapshot_is_refused_before_the_existing_store_changes() {
        let (_directory, store) = test_store();
        must(store.add_session_note("session", "keep"));
        let before = must(fs::read(store.notes_path()));

        let transaction = must(store.transaction());
        let entries = vec![("session".to_owned(), vec!["x".repeat(MAX_STORE_BYTES)])];
        assert!(write_notes(&transaction.directory, NOTES_FILE_NAME, &entries).is_err());
        drop(transaction);

        assert_eq!(must(fs::read(store.notes_path())), before);
        assert_eq!(must(store.pop_session_notes("session")), "keep");
    }

    #[test]
    fn notes_are_sanitized_before_they_are_persisted() {
        let (_directory, store) = test_store();
        let dirty =
            "hello \u{1B}[31mred\u{1B}[0m\u{202E}\r\nthere\tindented\u{200B}\u{1B}]title\u{0007}";
        must(store.add_session_note("session", dirty));
        assert_eq!(
            must(store.pop_session_notes("session")),
            "hello red\nthere    indented"
        );
    }

    #[test]
    fn job_context_reaches_the_prompt_whole_up_to_the_tool_result_limit() {
        let (_directory, store) = test_store();

        // A note the old 16 KiB head-only cut silently shortened now reaches
        // the chat's next turn whole.
        let mid = "n".repeat(20_000);
        must(store.add_session_note("session", &mid));
        assert_eq!(must(store.pop_session_notes("session")), mid);

        // Past the tool-result limit the note keeps both ends around a
        // counted, visible notice naming what was cut.
        let total = MAX_NOTE_CHARS + 2_000;
        let long = format!("BEGIN{}END", "x".repeat(total - 10));
        must(store.add_session_note("session", &long));
        let popped = must(store.pop_session_notes("session"));
        assert!(
            popped.chars().count() <= MAX_NOTE_CHARS,
            "{}",
            popped.chars().count()
        );
        assert!(popped.starts_with("BEGIN"), "{popped}");
        assert!(popped.ends_with("END"), "{popped}");
        assert!(
            popped.contains("[CRON CONTEXT TRUNCATED - ")
                && popped.contains(" chars omitted out of "),
            "{popped}"
        );

        // Sanitization still applies before the whole-text rule.
        let dirty = format!("start{}\u{1B}[31mred\u{1B}[0mend", "y".repeat(50));
        must(store.add_session_note("session", &dirty));
        assert_eq!(
            must(store.pop_session_notes("session")),
            format!("start{}redend", "y".repeat(50))
        );
    }

    #[test]
    fn non_list_entries_are_ignored_but_corrupt_json_is_an_error() {
        let (_directory, store) = test_store();
        must(fs::create_dir_all(store.cron_dir()));
        must(fs::write(
            store.notes_path(),
            br#"{"good":["a",42],"bad":"not-a-list","empty":[]}"#,
        ));
        assert_eq!(
            must(store.sessions_with_notes()),
            HashSet::from(["good".to_owned(), "empty".to_owned()])
        );
        assert_eq!(must(store.pop_session_notes("good")), "a\n42");
        assert_eq!(must(store.pop_session_notes("bad")), "");

        must(fs::write(store.notes_path(), b"not json"));
        let corrupt = must(fs::read(store.notes_path()));
        assert!(store.pop_session_notes("good").is_err());
        assert_eq!(must(fs::read(store.notes_path())), corrupt);
    }

    #[test]
    fn corrupt_and_oversized_stores_are_never_replaced_or_deleted() {
        let (_directory, store) = test_store();
        must(fs::create_dir_all(store.cron_dir()));

        let corrupted = b"not json".to_vec();
        let oversized = vec![b'{'; MAX_STORE_BYTES.saturating_add(1)];
        for contents in [corrupted, oversized] {
            must(fs::write(store.notes_path(), &contents));
            assert!(store.add_session_note("session", "attack").is_err());
            assert_eq!(must(fs::read(store.notes_path())), contents);
            assert!(store.pop_session_notes("session").is_err());
            assert_eq!(must(fs::read(store.notes_path())), contents);
            assert!(store.sessions_with_notes().is_err());
            assert_eq!(must(fs::read(store.notes_path())), contents);
        }

        must(fs::write(store.undo_path(), b"not json"));
        let corrupt_undo = must(fs::read(store.undo_path()));
        assert!(store.remember_undo("job", "session").is_err());
        assert_eq!(must(fs::read(store.undo_path())), corrupt_undo);
        assert!(store.note_undo_removal("job", "Job").is_err());
        assert_eq!(must(fs::read(store.undo_path())), corrupt_undo);
    }

    #[test]
    fn a_utf8_bom_is_accepted() {
        let (_directory, store) = test_store();
        must(fs::create_dir_all(store.cron_dir()));
        must(fs::write(
            store.notes_path(),
            b"\xEF\xBB\xBF{\"session\":[\"hello\"]}",
        ));
        assert_eq!(must(store.pop_session_notes("session")), "hello");
    }

    #[test]
    fn rotated_session_ids_drain_in_order_without_duplicates() {
        let (_directory, store) = test_store();
        must(store.add_session_note("old", "first"));
        must(store.add_session_note("current", "second"));
        assert_eq!(
            must(store.drain_session_notes(["old", "current", "old"])),
            "first\nsecond"
        );
        assert_eq!(
            must(store.drain_session_notes(["old", "current"])),
            String::new()
        );
    }

    #[test]
    fn undo_removal_reaches_the_chat_that_saved_the_job() {
        let (_directory, store) = test_store();
        must(store.remember_undo("job-1", "session-a"));
        must(store.note_undo_removal("job-1", "Call the bank"));
        assert_eq!(
            must(store.pop_session_notes("session-a")),
            "[Schedule] The user removed \"Call the bank\" with Undo; it is no longer scheduled."
        );
        assert_eq!(must(store.pop_session_notes("session-a")), "");
        must(store.note_undo_removal("job-1", "Call the bank"));
        assert_eq!(must(store.pop_session_notes("session-a")), "");
    }

    #[test]
    fn undo_mapping_is_replaced_and_newest_two_hundred_are_kept() {
        let (_directory, store) = test_store();
        must(store.remember_undo("job", "old-session"));
        must(store.remember_undo("job", "new-session"));
        must(store.note_undo_removal("job", "Job"));
        assert_eq!(
            must(store.pop_session_notes("new-session")),
            undo_removal_note("Job", "job")
        );
        assert_eq!(must(store.pop_session_notes("old-session")), "");

        for index in 0..205 {
            must(store.remember_undo(&format!("job-{index}"), "session"));
        }
        let transaction = must(store.transaction());
        let entries = must(read_undo(&transaction.directory, UNDO_FILE_NAME));
        assert_eq!(entries.len(), MAX_UNDO_ENTRIES);
        assert_eq!(
            entries.first().map(|(job_id, _)| job_id.as_str()),
            Some("job-5")
        );
        assert_eq!(
            entries.last().map(|(job_id, _)| job_id.as_str()),
            Some("job-204")
        );
    }

    #[test]
    fn undo_removal_note_uses_the_job_id_when_the_name_is_empty() {
        assert_eq!(
            undo_removal_note("", "abc123"),
            "[Schedule] The user removed \"abc123\" with Undo; it is no longer scheduled."
        );
    }

    #[test]
    fn serialized_shape_is_an_object_of_lists() {
        let (_directory, store) = test_store();
        must(store.add_session_note("session", "line one\nline two"));
        let raw = must(fs::read_to_string(store.notes_path()));
        let value: Value = must(serde_json::from_str(&raw));
        assert_eq!(value, json!({"session": ["line one\nline two"]}));
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_store_file_is_never_followed() {
        use std::os::unix::fs::symlink;

        let (_directory, store) = test_store();
        must(fs::create_dir_all(store.cron_dir()));
        let victim = store.cron_dir().join("victim.txt");
        must(fs::write(&victim, b"safe"));
        must(symlink(&victim, store.notes_path()));

        assert!(store.add_session_note("session", "attack").is_err());
        assert_eq!(must(fs::read(&victim)), b"safe".to_vec());
        assert!(store.pop_session_notes("session").is_err());
        assert_eq!(must(fs::read(&victim)), b"safe".to_vec());
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_cron_directory_is_never_followed() {
        use std::os::unix::fs::symlink;

        let directory = must(tempfile::tempdir());
        let victim = directory.path().join("outside");
        must(fs::create_dir(&victim));
        let linked = directory.path().join("cron");
        must(symlink(&victim, &linked));
        let store = SessionNoteStore::new(linked.clone());

        assert!(store.add_session_note("session", "attack").is_err());
        assert_eq!(must(fs::read_dir(&victim)).count(), 0);
        assert!(store.pop_session_notes("session").is_err());
        assert_eq!(must(fs::read_dir(&victim)).count(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_ancestor_is_never_followed() {
        use std::os::unix::fs::symlink;

        let directory = must(tempfile::tempdir());
        let victim = directory.path().join("outside");
        must(fs::create_dir(&victim));
        let linked_parent = directory.path().join("linked-parent");
        must(symlink(&victim, &linked_parent));
        let store = SessionNoteStore::new(linked_parent.join("cron"));

        assert!(store.add_session_note("session", "attack").is_err());
        assert_eq!(must(fs::read_dir(&victim)).count(), 0);
        assert!(store.pop_session_notes("session").is_err());
        assert_eq!(must(fs::read_dir(&victim)).count(), 0);
    }
}
