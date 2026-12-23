//! Redacted JSONL trajectory persistence.
//!
//! A session is stored under [`TrajectoryWriter::path_for`], a name derived from
//! the SHA-256 digest of the complete session identifier so no secret-bearing id
//! reaches the filesystem. An earlier release stored the sanitized identifier
//! instead (`trajectory-<sanitized-session-id>.json`); those files are still read
//! and are migrated onto the digest name the first time a session is written, so
//! an upgrade loses no historical turn and leaves no secret-bearing name behind.

#![forbid(unsafe_code)]

use std::fs::OpenOptions;
use std::io::{BufRead as _, Read as _, Write as _};
use std::path::{Component, Path, PathBuf};

use hermes_core::{
    HermesError, HermesResult, Message, Role, SecretScope, SessionId, TokenUsage,
    ensure_private_dir,
};
use hermes_security::Redactor;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Default maximum number of bytes read from one trajectory file (16 MiB).
pub const DEFAULT_MAX_TRAJECTORY_READ_BYTES: usize = 16 * 1024 * 1024;

/// Default maximum number of turns read from one trajectory file.
pub const DEFAULT_MAX_TRAJECTORY_TURNS: usize = 10_000;

/// Maximum byte length of one JSONL trajectory line (4 MiB).
pub const MAX_TRAJECTORY_LINE_BYTES: usize = 4 * 1024 * 1024;

/// ATIF schema version emitted by [`export_atif`].
pub const ATIF_SCHEMA_VERSION: &str = "1.0";

/// Maximum serialized byte size of one trajectory JSON record (4 MiB).
const MAX_TRAJECTORY_BYTES: usize = MAX_TRAJECTORY_LINE_BYTES;

/// Maximum byte length of a HEAD-era sanitized session-ID filename component.
///
/// The legacy naming scheme capped this at 128 bytes and appended a digest
/// suffix when truncating, so the exact value is required to find old files.
const LEGACY_MAX_COMPONENT_BYTES: usize = 128;

/// One redacted trajectory turn ready for persistence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryTurn {
    /// Session that produced the turn.
    pub session_id: SessionId,
    /// One-based turn number within the session.
    pub turn: usize,
    /// Whether context compression ran during the turn.
    pub compressed: bool,
    /// Turn token accounting.
    pub usage: TokenUsage,
    /// Final assistant response text.
    pub final_response: String,
    /// Snapshot of the transcript after the turn.
    pub messages: Vec<Message>,
}

impl TrajectoryTurn {
    /// Construct a trajectory turn record.
    pub fn new(
        session_id: SessionId,
        turn: usize,
        compressed: bool,
        usage: TokenUsage,
        final_response: String,
        messages: Vec<Message>,
    ) -> Self {
        Self {
            session_id,
            turn,
            compressed,
            usage,
            final_response,
            messages,
        }
    }
}

/// Stateless, size-bounded reader for redacted trajectory JSONL files.
#[derive(Debug, Clone, Copy, Default)]
#[must_use]
pub struct TrajectoryReader;

impl TrajectoryReader {
    /// Read every turn from `path` using the default size and turn limits.
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::Validation`] when the file exceeds
    /// [`DEFAULT_MAX_TRAJECTORY_READ_BYTES`] or [`DEFAULT_MAX_TRAJECTORY_TURNS`],
    /// [`HermesError::Security`] for symlinks or non-regular files,
    /// [`HermesError::NotFound`] when `path` does not exist, and
    /// [`HermesError::Serialization`] for invalid UTF-8 or malformed JSON.
    pub fn read_file(path: &Path) -> HermesResult<Vec<TrajectoryTurn>> {
        Self::read_file_bounded(
            path,
            DEFAULT_MAX_TRAJECTORY_READ_BYTES,
            DEFAULT_MAX_TRAJECTORY_TURNS,
        )
    }

    /// Read at most `max_turns` turns without consuming more than `max_bytes`.
    ///
    /// Individual lines are capped at [`MAX_TRAJECTORY_LINE_BYTES`], so neither a
    /// single oversized line nor a file that grows while being read can exhaust
    /// memory beyond the configured budget.
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::Validation`] when either limit is zero, when the
    /// file or one line exceeds its limit, or when the record count exceeds
    /// `max_turns`; [`HermesError::Security`] for symlinks or non-regular files;
    /// [`HermesError::NotFound`] when `path` does not exist; and
    /// [`HermesError::Serialization`] for invalid UTF-8 or malformed JSON.
    pub fn read_file_bounded(
        path: &Path,
        max_bytes: usize,
        max_turns: usize,
    ) -> HermesResult<Vec<TrajectoryTurn>> {
        if max_bytes == 0 {
            return Err(HermesError::Validation(
                "max_bytes must be greater than zero".to_owned(),
            ));
        }
        if max_turns == 0 {
            return Err(HermesError::Validation(
                "max_turns must be greater than zero".to_owned(),
            ));
        }
        let Some((file, metadata)) =
            hermes_core::open_regular_nofollow(path, "trajectory file", false)?
        else {
            return Err(HermesError::NotFound(format!(
                "trajectory file not found: {}",
                path.display()
            )));
        };
        let max_bytes_u64 = u64::try_from(max_bytes).unwrap_or(u64::MAX);
        if metadata.len() > max_bytes_u64 {
            return Err(HermesError::Validation(
                "trajectory file exceeds maximum size".to_owned(),
            ));
        }

        let mut reader = std::io::BufReader::new(file);
        let mut buf = Vec::new();
        let mut turns = Vec::new();
        let mut total_read: usize = 0;
        let mut line_no: usize = 0;
        // A complete line is at most the content limit plus a `\r\n` terminator.
        // Reading that window (never more) keeps the reused buffer bounded; a
        // full window without a newline is either overlong or budget-limited,
        // which the checks below distinguish.
        let max_line_window = MAX_TRAJECTORY_LINE_BYTES.saturating_add(2);
        loop {
            let remaining = max_bytes.saturating_sub(total_read);
            if remaining == 0 {
                let mut probe = [0_u8; 1];
                match reader.read(&mut probe) {
                    Ok(0) => break,
                    Ok(_) => {
                        return Err(HermesError::Validation(format!(
                            "trajectory file exceeds maximum size of {max_bytes} bytes"
                        )));
                    }
                    Err(error) => {
                        return Err(sanitize_io_error("read trajectory file", error.kind()));
                    }
                }
            }
            let line_cap = remaining.min(max_line_window);
            let take_limit = u64::try_from(line_cap).unwrap_or(u64::MAX);
            buf.clear();
            let read = reader
                .by_ref()
                .take(take_limit)
                .read_until(b'\n', &mut buf)
                .map_err(|error| sanitize_io_error("read trajectory file", error.kind()))?;
            if read == 0 {
                break;
            }
            total_read = total_read.saturating_add(read);
            line_no = line_no.saturating_add(1);
            if total_read > max_bytes {
                return Err(HermesError::Validation(format!(
                    "trajectory file exceeds maximum size of {max_bytes} bytes"
                )));
            }
            let terminated = buf.last() == Some(&b'\n');
            let content = strip_line_terminator(&buf);
            // The terminator is framing, not payload: a maximum-size record is
            // accepted with either `\n` or `\r\n`.
            if content.len() > MAX_TRAJECTORY_LINE_BYTES {
                return Err(HermesError::Validation(format!(
                    "trajectory line {line_no} exceeds maximum size of \
                     {MAX_TRAJECTORY_LINE_BYTES} bytes"
                )));
            }
            if !terminated && read == line_cap {
                // The window was budget-limited (an overlong line is rejected
                // by the content check above). Probe for one byte so a file that
                // grew past the budget is refused instead of silently truncated.
                let mut probe = [0_u8; 1];
                match reader.read(&mut probe) {
                    Ok(0) => {}
                    Ok(_) => {
                        return Err(HermesError::Validation(format!(
                            "trajectory file exceeds maximum size of {max_bytes} bytes"
                        )));
                    }
                    Err(error) => {
                        return Err(sanitize_io_error("read trajectory file", error.kind()));
                    }
                }
            }
            let Ok(line) = std::str::from_utf8(content) else {
                return Err(HermesError::Serialization(format!(
                    "trajectory line {line_no} is not valid UTF-8"
                )));
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if turns.len() >= max_turns {
                return Err(HermesError::Validation(format!(
                    "trajectory exceeds maximum of {max_turns} turns"
                )));
            }
            let turn = serde_json::from_str::<TrajectoryTurn>(trimmed).map_err(|error| {
                let column = error.column();
                let category = error.classify();
                HermesError::Serialization(format!(
                    "invalid trajectory record on line {line_no}: {category:?} at column {column}"
                ))
            })?;
            turns.push(turn);
        }
        Ok(turns)
    }

    /// Read every recorded turn for `session_id` beneath `base_dir`.
    ///
    /// The path is derived with [`TrajectoryWriter::path_for`], so the session
    /// identifier is hashed into a single path component and never appears in
    /// the filesystem path. When no digest-named file exists yet, the HEAD-era
    /// `trajectory-<sanitized-session-id>.json` file is read instead, so turns
    /// recorded before an upgrade stay visible.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`TrajectoryReader::read_file`]. The error
    /// names the digest-named path when neither file exists.
    pub fn read_session(base_dir: &Path, session_id: &str) -> HermesResult<Vec<TrajectoryTurn>> {
        let writer = TrajectoryWriter::new(base_dir);
        let session = SessionId(session_id.to_owned());
        let path = writer.path_for(&session);
        match Self::read_file(&path) {
            Ok(turns) => Ok(turns),
            Err(HermesError::NotFound(_)) => match writer.confined_legacy_path(&session) {
                Some(legacy) => match Self::read_file(&legacy) {
                    Ok(turns) => Ok(turns),
                    // A legacy file that vanished under us is reported against
                    // the digest-named path, never against the legacy name.
                    Err(HermesError::NotFound(_)) => Err(trajectory_not_found(&path)),
                    Err(error) => Err(error),
                },
                None => Err(trajectory_not_found(&path)),
            },
            Err(error) => Err(error),
        }
    }
}

/// Missing-file error for one trajectory path.
fn trajectory_not_found(path: &Path) -> HermesError {
    HermesError::NotFound(format!("trajectory file not found: {}", path.display()))
}

/// Map a transcript role to its standard ShareGPT conversation role.
const fn sharegpt_role(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "human",
        Role::Assistant => "gpt",
        Role::Tool => "tool",
    }
}

/// Convert one transcript message into a redacted ShareGPT conversation entry.
fn sharegpt_message(message: &Message, secrets: Option<&SecretScope>) -> HermesResult<Value> {
    let mut entry = serde_json::Map::with_capacity(4);
    entry.insert(
        "from".to_owned(),
        Value::String(sharegpt_role(message.role).to_owned()),
    );
    entry.insert(
        "value".to_owned(),
        Value::String(Redactor::redact_text(&message.content, secrets)),
    );
    if matches!(message.role, Role::Assistant) && !message.tool_calls.is_empty() {
        let mut calls = serde_json::to_value(&message.tool_calls).map_err(|error| {
            HermesError::Serialization(format!(
                "failed to serialize trajectory tool calls: {error}"
            ))
        })?;
        crate::engine::redact_json_value(&mut calls, secrets);
        entry.insert("tool_calls".to_owned(), calls);
    }
    if matches!(message.role, Role::Tool)
        && let Some(name) = &message.name
    {
        entry.insert(
            "name".to_owned(),
            Value::String(Redactor::redact_text(name, secrets)),
        );
    }
    if matches!(message.role, Role::Tool)
        && let Some(tool_call_id) = &message.tool_call_id
    {
        entry.insert(
            "tool_call_id".to_owned(),
            Value::String(Redactor::redact_text(tool_call_id, secrets)),
        );
    }
    Ok(Value::Object(entry))
}

/// Export trajectory turns as a ShareGPT conversation dataset.
///
/// The result is a JSON array of `{"id", "conversations"}` objects using the
/// standard ShareGPT roles `system`, `human`, `gpt`, and `tool`. Assistant tool
/// calls, tool names, and tool-call identifiers are included when present.
/// Every emitted string is redacted with `secrets`, and the completed document
/// is redacted again before it is returned.
///
/// # Errors
///
/// Returns [`HermesError::Serialization`] when an assistant tool call cannot be
/// encoded as JSON.
pub fn export_sharegpt(
    turns: &[TrajectoryTurn],
    secrets: Option<&SecretScope>,
) -> HermesResult<Value> {
    let mut datasets = Vec::with_capacity(turns.len());
    for turn in turns {
        let session_id = Redactor::redact_text(turn.session_id.as_str(), secrets);
        let mut conversations = Vec::with_capacity(turn.messages.len());
        for message in &turn.messages {
            conversations.push(sharegpt_message(message, secrets)?);
        }
        datasets.push(json!({
            "id": format!("{session_id}:{}", turn.turn),
            "conversations": conversations,
        }));
    }
    let mut out = Value::Array(datasets);
    crate::engine::redact_json_value(&mut out, secrets);
    Ok(out)
}

/// Export trajectory turns inside an ATIF document envelope.
///
/// The result carries [`ATIF_SCHEMA_VERSION`], the turn count, and the turns
/// serialized under `steps`; every string is redacted with `secrets`.
///
/// # Errors
///
/// Returns [`HermesError::Serialization`] when a turn cannot be encoded as JSON.
pub fn export_atif(turns: &[TrajectoryTurn], secrets: Option<&SecretScope>) -> HermesResult<Value> {
    let steps = serde_json::to_value(turns).map_err(|error| {
        HermesError::Serialization(format!("failed to serialize ATIF steps: {error}"))
    })?;
    let mut out = json!({
        "schema_version": ATIF_SCHEMA_VERSION,
        "format": "atif",
        "turn_count": turns.len(),
        "steps": steps,
    });
    crate::engine::redact_json_value(&mut out, secrets);
    Ok(out)
}

/// Writes redacted trajectory snapshots beneath a profile directory.
#[derive(Debug, Clone)]
pub struct TrajectoryWriter {
    /// Root directory receiving one append-only JSONL file per session.
    root: PathBuf,
}

impl TrajectoryWriter {
    /// Construct a writer rooted at `root`.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// Borrow the trajectory root directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Return the deterministic file path for a session.
    ///
    /// The session identifier never reaches the filesystem: the filename is the
    /// SHA-256 digest of the complete identifier, so a secret-bearing session id
    /// cannot leak through a path, directory listing, or backup name.
    pub fn path_for(&self, session_id: &SessionId) -> PathBuf {
        self.root.join(trajectory_file_name(session_id.as_str()))
    }

    /// Path an earlier release used for a session, when it is safe to consult.
    ///
    /// The legacy component can never contain a path separator, but it is
    /// re-validated here so a future change to the legacy sanitizer cannot turn
    /// a compatibility lookup into a path escape.
    fn legacy_path_for(&self, session_id: &SessionId) -> Option<PathBuf> {
        let name = legacy_trajectory_file_name(session_id.as_str());
        let mut components = Path::new(&name).components();
        match (components.next(), components.next()) {
            (Some(Component::Normal(_)), None) => Some(self.root.join(name)),
            _ => None,
        }
    }

    /// A HEAD-era file for this session, when one exists and is safe to read.
    fn confined_legacy_path(&self, session_id: &SessionId) -> Option<PathBuf> {
        let path = self.legacy_path_for(session_id)?;
        match std::fs::symlink_metadata(&path) {
            Ok(metadata) if metadata.is_file() && !metadata.file_type().is_symlink() => Some(path),
            _ => None,
        }
    }

    /// Persist one turn with every known secret redacted.
    pub fn write_turn(
        &self,
        session_id: &SessionId,
        turn: usize,
        messages: &[Message],
        usage: TokenUsage,
        final_response: &str,
        compressed: bool,
        secrets: &SecretScope,
    ) -> HermesResult<PathBuf> {
        let record = TrajectoryTurn::new(
            session_id.clone(),
            turn,
            compressed,
            usage,
            final_response.to_owned(),
            messages.to_vec(),
        );
        self.write(&record, secrets)
    }

    /// Persist a fully formed trajectory turn atomically.
    pub fn write(&self, turn: &TrajectoryTurn, secrets: &SecretScope) -> HermesResult<PathBuf> {
        self.write_bounded(turn, secrets, MAX_TRAJECTORY_BYTES)
    }

    fn write_bounded(
        &self,
        turn: &TrajectoryTurn,
        secrets: &SecretScope,
        max_bytes: usize,
    ) -> HermesResult<PathBuf> {
        if max_bytes == 0 {
            return Err(HermesError::Validation(
                "max_bytes must be greater than zero".to_owned(),
            ));
        }
        // Bound and encode before touching the filesystem: an oversized turn
        // must not create a directory, lock, or partial file.
        let encoded = encode_turn_bounded(turn, secrets, max_bytes)?;
        // Check the directory itself before ensure_private_dir may create any
        // component through a planted symlink.
        reject_unsafe_directory(&self.root)?;
        ensure_private_dir(&self.root)?;
        reject_unsafe_directory(&self.root)?;
        let path = self.path_for(&turn.session_id);
        reject_unsafe_target(&path)?;
        // A HEAD-era file is only inherited while the digest-named file does not
        // exist yet, so the lock name stays the digest one and no secret-bearing
        // legacy name is created for a session that already migrated.
        let legacy = self.confined_legacy_path(&turn.session_id);
        let lock_path = trajectory_lock_path(&path)?;
        let _lock = acquire_trajectory_lock(&lock_path)?;
        // Re-check under the lock: the root or target may have changed while
        // waiting for another writer.
        reject_unsafe_directory(&self.root)?;
        reject_unsafe_target(&path)?;
        let (existing, retire_legacy) = prepare_existing(&path, legacy.as_deref(), max_bytes)?;
        let separator = usize::from(!(existing.is_empty() || existing.ends_with(b"\n")));
        let content_len = existing
            .len()
            .saturating_add(separator)
            .saturating_add(encoded.len());
        if content_len > max_bytes {
            return Err(HermesError::Validation(format!(
                "trajectory file would exceed the {max_bytes}-byte size limit"
            )));
        }
        // A trailing newline is framing, not required for the final record: a
        // record that exactly fills the budget is accepted, and the next append
        // inserts the delimiter before its own bytes.
        let trailing_newline = usize::from(content_len < max_bytes);
        let total = content_len.saturating_add(trailing_newline);
        let mut bytes = Vec::with_capacity(total);
        bytes.extend_from_slice(&existing);
        if separator == 1 {
            bytes.push(b'\n');
        }
        bytes.extend_from_slice(&encoded);
        if trailing_newline == 1 {
            bytes.push(b'\n');
        }
        let temporary = path.with_extension(format!("json.tmp.{}", uuid::Uuid::new_v4()));
        write_atomic_private(&temporary, &path, &bytes)?;
        if let Some(legacy) = retire_legacy {
            retire_legacy_file(&legacy);
        }
        Ok(path)
    }
}

/// Bytes already stored for a session, inheriting a HEAD-era file once.
///
/// Only a session with no digest-named file is migrated: a legacy file that
/// still exists afterwards is stale proof of an interrupted writer, never a
/// second source of turns. The returned legacy path must be retired only after
/// the digest-named file is durable, so an interruption can neither lose a
/// historical turn nor leave a secret-bearing filename in place.
fn prepare_existing(
    path: &Path,
    legacy: Option<&Path>,
    max_bytes: usize,
) -> HermesResult<(Vec<u8>, Option<PathBuf>)> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => return Ok((read_existing_bounded(path, max_bytes)?, None)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(sanitize_io_error("inspect trajectory target", error.kind())),
    }
    let Some(legacy) = legacy else {
        return Ok((Vec::new(), None));
    };
    match TrajectoryReader::read_file_bounded(legacy, max_bytes, DEFAULT_MAX_TRAJECTORY_TURNS) {
        Ok(turns) => Ok((encode_turns_jsonl(&turns)?, Some(legacy.to_path_buf()))),
        Err(HermesError::NotFound(_)) => Ok((Vec::new(), None)),
        Err(error) => Err(error),
    }
}

/// Deterministic SHA-256-based trajectory filename.
fn trajectory_file_name(session_id: &str) -> String {
    format!(
        "trajectory-{}.json",
        Redactor::sha256_hex(session_id.as_bytes())
    )
}

/// Filename an earlier release derived from the sanitized session identifier.
fn legacy_trajectory_file_name(session_id: &str) -> String {
    format!("trajectory-{}.json", sanitize_legacy_component(session_id))
}

/// Sanitize a session identifier exactly as the HEAD-era naming scheme did.
///
/// The algorithm is reproduced verbatim - including the 128-byte cap and the
/// digest suffix for a truncated component - because a different result would
/// orphan an existing file rather than migrate it.
fn sanitize_legacy_component(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || matches!(trimmed, "." | "..") {
        return "unknown".to_owned();
    }
    let mut output = String::with_capacity(raw.len().clamp(1, LEGACY_MAX_COMPONENT_BYTES));
    let mut truncated = false;
    for character in raw.chars() {
        if output.len() >= LEGACY_MAX_COMPONENT_BYTES {
            truncated = true;
            break;
        }
        if character.is_ascii_alphanumeric() || matches!(character, '-' | '_') {
            output.push(character);
        } else {
            output.push('_');
        }
    }
    if truncated {
        const HASH_HEX_LEN: usize = 16;
        let prefix_len = LEGACY_MAX_COMPONENT_BYTES.saturating_sub(HASH_HEX_LEN + 1);
        output.truncate(prefix_len);
        output.push('-');
        let digest = Redactor::sha256_hex(raw.as_bytes());
        let suffix = digest.get(..HASH_HEX_LEN).unwrap_or(digest.as_str());
        output.push_str(suffix);
    }
    if output.is_empty() || matches!(output.as_str(), "." | "..") {
        "unknown".to_owned()
    } else {
        output
    }
}

/// Encode inherited turns as JSONL so they can be appended verbatim.
fn encode_turns_jsonl(turns: &[TrajectoryTurn]) -> HermesResult<Vec<u8>> {
    let mut bytes = Vec::new();
    for turn in turns {
        let encoded = serde_json::to_vec(turn).map_err(|error| {
            HermesError::Serialization(format!(
                "failed to migrate a legacy trajectory turn: {error}"
            ))
        })?;
        bytes.extend_from_slice(&encoded);
        bytes.push(b'\n');
    }
    Ok(bytes)
}

/// Remove a HEAD-era file whose turns are now durable under the digest name.
///
/// Best effort by design: the digest-named file is already published, so a
/// removal failure must not make the caller retry and append a duplicate turn.
fn retire_legacy_file(path: &Path) {
    let removable = std::fs::symlink_metadata(path)
        .is_ok_and(|metadata| metadata.is_file() && !metadata.file_type().is_symlink());
    if removable {
        let _ = std::fs::remove_file(path);
    }
    let _ = sync_parent_directory(path);
}

/// Build the complete bounded JSON record, redacting every persisted string.
fn encode_turn_bounded(
    turn: &TrajectoryTurn,
    secrets: &SecretScope,
    max_bytes: usize,
) -> HermesResult<Vec<u8>> {
    precheck_turn_size(turn, max_bytes)?;
    let mut messages = Vec::new();
    for message in &turn.messages {
        messages.push(serde_json::to_value(message)?);
    }
    let mut record = json!({
        "session_id": turn.session_id.as_str(),
        "turn": turn.turn,
        "compressed": turn.compressed,
        "usage": turn.usage,
        "final_response": turn.final_response,
        "messages": messages,
    });
    // The complete record is redacted after assembly so every persisted
    // string - including the session identifier, final response, message
    // contents, and values under sensitive keys such as nested tool-call
    // arguments - is scrubbed in one pass.
    crate::engine::redact_json_value(&mut record, Some(secrets));
    serialize_bounded(&record, max_bytes)
}

/// Reject a turn whose compact serialization is already over budget before the
/// redaction tree duplicates every message.
fn precheck_turn_size(turn: &TrajectoryTurn, max_bytes: usize) -> HermesResult<()> {
    let mut lower_bound = turn
        .session_id
        .as_str()
        .len()
        .saturating_add(turn.final_response.len())
        .saturating_add(64);
    if lower_bound > max_bytes {
        return Err(trajectory_size_error(max_bytes));
    }
    for message in &turn.messages {
        lower_bound = lower_bound
            .saturating_add(serialized_len(message)?)
            .saturating_add(1);
        if lower_bound > max_bytes {
            return Err(trajectory_size_error(max_bytes));
        }
    }
    Ok(())
}

fn trajectory_size_error(max_bytes: usize) -> HermesError {
    HermesError::Validation(format!(
        "trajectory record exceeds the {max_bytes}-byte size limit"
    ))
}

fn serialized_len<T: Serialize>(value: &T) -> HermesResult<usize> {
    let mut counter = ByteCounter::default();
    serde_json::to_writer(&mut counter, value).map_err(|error| {
        HermesError::Serialization(format!("failed to size trajectory record: {error}"))
    })?;
    Ok(counter.len)
}

/// Counts serialized bytes without allocating a serialized copy.
#[derive(Debug, Default)]
struct ByteCounter {
    len: usize,
}

impl std::io::Write for ByteCounter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.len = self.len.saturating_add(data.len());
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Resolve the advisory lock guarding one trajectory file.
fn trajectory_lock_path(path: &Path) -> HermesResult<PathBuf> {
    let parent = path
        .parent()
        .ok_or_else(|| HermesError::Validation("trajectory path has no parent".to_owned()))?;
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| HermesError::Validation("trajectory path has no filename".to_owned()))?;
    Ok(parent.join(format!(".{name}.lock")))
}

/// Exclusive advisory lock on one trajectory file.
///
/// On Unix the lock file exists only while a writer is active, so directory scans
/// that expect trajectory files do not see coordination artifacts. Unlinking
/// before the descriptor is closed is safe there because
/// [`acquire_trajectory_lock`] retries whenever the path no longer names the
/// inode it locked. On platforms without a file-identity check the lock file is
/// persistent instead: unlinking it would let a waiter keep a lock on the removed
/// object while a new writer creates and locks a fresh file at the same path, so
/// two writers could enter one critical section.
struct TrajectoryLock {
    file: std::fs::File,
    path: PathBuf,
}

impl Drop for TrajectoryLock {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            if trajectory_path_names_file(&self.path, &self.file).unwrap_or(false) {
                let _ = std::fs::remove_file(&self.path);
            }
        }
        #[cfg(not(unix))]
        {
            // The lock file stays in place; every waiter re-locks this same file
            // object, so there is no unlink/recreate race to retry against.
            let _still_named = trajectory_path_names_file(&self.path, &self.file).unwrap_or(false);
        }
    }
}

/// Take the exclusive advisory lock for one trajectory file.
///
/// The lock file is opened without following symlinks and verified to be a
/// regular file. After the lock is acquired the path is re-checked so a
/// replaced or unlinked lock file forces a retry instead of splitting the lock.
fn acquire_trajectory_lock(path: &Path) -> HermesResult<TrajectoryLock> {
    for _ in 0..64_u8 {
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options
                .mode(0o600)
                .custom_flags(crate::checkpoints::unix_o_nofollow());
        }
        let file = options
            .open(path)
            .map_err(|error| sanitize_io_error("open trajectory lock", error.kind()))?;
        if !file
            .metadata()
            .map_err(|error| sanitize_io_error("inspect trajectory lock", error.kind()))?
            .is_file()
        {
            return Err(HermesError::Security(
                "trajectory lock path must be a regular file".to_owned(),
            ));
        }
        file.lock()
            .map_err(|error| sanitize_io_error("lock trajectory file", error.kind()))?;
        if trajectory_path_names_file(path, &file)? {
            return Ok(TrajectoryLock {
                file,
                path: path.to_path_buf(),
            });
        }
    }
    Err(HermesError::Conflict(
        "trajectory lock is contended; retry later".to_owned(),
    ))
}

/// Whether `path` still names the exact regular file opened as `file`.
///
/// Only Unix can compare `(device, inode)`. Elsewhere this degrades to "the path
/// is still a regular file", which is exactly why lock files are never unlinked
/// on those platforms (see [`TrajectoryLock`]).
fn trajectory_path_names_file(path: &Path, file: &std::fs::File) -> HermesResult<bool> {
    let named = match std::fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(sanitize_io_error("inspect trajectory lock", error.kind())),
    };
    let opened = file
        .metadata()
        .map_err(|error| sanitize_io_error("inspect trajectory lock", error.kind()))?;
    if named.file_type().is_symlink() || !named.is_file() || !opened.is_file() {
        return Ok(false);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;

        if (named.dev(), named.ino()) != (opened.dev(), opened.ino()) {
            return Ok(false);
        }
    }
    #[cfg(not(unix))]
    let _ = &opened;
    Ok(true)
}

/// Read the existing trajectory file under the caller's lock, never more than
/// `max_bytes`.
fn read_existing_bounded(path: &Path, max_bytes: usize) -> HermesResult<Vec<u8>> {
    let Some((file, metadata)) =
        hermes_core::open_regular_nofollow(path, "trajectory file", false)?
    else {
        return Ok(Vec::new());
    };
    let max_bytes_u64 = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    if metadata.len() > max_bytes_u64 {
        return Err(HermesError::Validation(format!(
            "trajectory file exceeds the {max_bytes}-byte size limit"
        )));
    }
    let mut bytes = Vec::new();
    file.take(max_bytes_u64.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| sanitize_io_error("read trajectory file", error.kind()))?;
    if bytes.len() > max_bytes {
        return Err(HermesError::Validation(format!(
            "trajectory file exceeds the {max_bytes}-byte size limit"
        )));
    }
    Ok(bytes)
}

fn reject_unsafe_directory(path: &Path) -> HermesResult<()> {
    match std::fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => Err(HermesError::Security(
            "refusing symlinked trajectory directory".to_owned(),
        )),
        Ok(metadata) if !metadata.is_dir() => Err(HermesError::Validation(
            "trajectory root path is not a directory".to_owned(),
        )),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(sanitize_io_error(
            "inspect trajectory directory",
            error.kind(),
        )),
    }
}

/// Strip one `\n` or `\r\n` framing terminator without touching payload bytes.
///
/// A bare `\r` that is not followed by `\n` is payload/whitespace, not a
/// terminator, so it still counts against the line budget.
fn strip_line_terminator(bytes: &[u8]) -> &[u8] {
    if bytes.last() != Some(&b'\n') {
        return bytes;
    }
    let end = bytes.len().saturating_sub(1);
    if end > 0 && bytes.get(end - 1) == Some(&b'\r') {
        return bytes.get(..end.saturating_sub(1)).unwrap_or(bytes);
    }
    bytes.get(..end).unwrap_or(bytes)
}

/// `io::Write` sink that aborts once the encoded output would exceed `limit` bytes.
struct BoundedVecWriter {
    buf: Vec<u8>,
    limit: usize,
    exceeded: bool,
}

impl BoundedVecWriter {
    const fn new(limit: usize) -> Self {
        Self {
            buf: Vec::new(),
            limit,
            exceeded: false,
        }
    }
}

impl std::io::Write for BoundedVecWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if self.buf.len().saturating_add(data.len()) > self.limit {
            self.exceeded = true;
            return Err(std::io::Error::new(
                std::io::ErrorKind::FileTooLarge,
                "serialized trajectory exceeds size limit",
            ));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Serialize one trajectory record as a single bounded JSONL line.
fn serialize_bounded(value: &Value, max_bytes: usize) -> HermesResult<Vec<u8>> {
    let mut writer = BoundedVecWriter::new(max_bytes);
    if serde_json::to_writer(&mut writer, value).is_err() {
        if writer.exceeded {
            return Err(HermesError::Validation(format!(
                "trajectory record exceeds the {max_bytes}-byte size limit"
            )));
        }
        return Err(HermesError::Serialization(
            "failed to serialize trajectory record".to_owned(),
        ));
    }
    Ok(writer.buf)
}

/// Removes a freshly created temporary trajectory file unless disarmed after rename.
struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    const fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn sanitize_io_error(action: &str, kind: std::io::ErrorKind) -> HermesError {
    HermesError::Io(std::io::Error::new(kind, format!("{action}: {kind}")))
}

fn reject_unsafe_target(path: &Path) -> HermesResult<()> {
    match std::fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => Err(HermesError::Security(
            "refusing to overwrite symlinked trajectory file".to_owned(),
        )),
        Ok(metadata) if metadata.is_dir() => Err(HermesError::Validation(
            "trajectory target path is a directory".to_owned(),
        )),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(sanitize_io_error("inspect trajectory target", error.kind())),
    }
}

/// Write `bytes` to a newly created `0600` temporary file and rename it to `path`,
/// removing the temporary file if any step fails before rename succeeds.
///
/// After the rename, the parent directory is fsynced so the renamed file is
/// durable across a crash; the file contents were already fsynced before the
/// rename.
fn write_atomic_private(temporary: &Path, path: &Path, bytes: &[u8]) -> HermesResult<()> {
    let mut guard = write_private_file(temporary, bytes)?;
    std::fs::rename(temporary, path)
        .map_err(|error| sanitize_io_error("rename trajectory file", error.kind()))?;
    guard.disarm();
    sync_parent_directory(path)?;
    Ok(())
}

/// POSIX `EBADF`, reported by some filesystems that reject directory fsyncs.
#[cfg(unix)]
const EBADF: i32 = 9;

/// Fsync the parent directory of a just-renamed trajectory file.
///
/// Without this, a crash can lose the rename even though the file bytes were
/// synced. Filesystems that reject directory fsyncs (`EINVAL`) or report
/// stale descriptors (`EBADF`) are tolerated because the rename itself has
/// already succeeded.
fn sync_parent_directory(path: &Path) -> HermesResult<()> {
    #[cfg(unix)]
    {
        let Some(parent) = path.parent() else {
            return Ok(());
        };
        reject_unsafe_directory(parent)?;
        let mut options = OpenOptions::new();
        options.read(true);
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(crate::checkpoints::unix_o_nofollow());
        }
        let directory = options
            .open(parent)
            .map_err(|error| sanitize_io_error("open trajectory directory", error.kind()))?;
        if !directory
            .metadata()
            .map_err(|error| sanitize_io_error("inspect trajectory directory", error.kind()))?
            .is_dir()
        {
            return Err(HermesError::Security(
                "refusing non-directory trajectory parent".to_owned(),
            ));
        }
        if let Err(error) = directory.sync_all() {
            let benign = matches!(
                error.kind(),
                std::io::ErrorKind::InvalidInput | std::io::ErrorKind::Unsupported
            ) || error.raw_os_error() == Some(EBADF);
            if !benign {
                return Err(sanitize_io_error("sync trajectory directory", error.kind()));
            }
        }
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

/// Create a new file with owner-only permissions before writing any bytes.
fn write_private_file(path: &Path, bytes: &[u8]) -> HermesResult<TempFileGuard> {
    #[cfg(unix)]
    let file = {
        use std::os::unix::fs::OpenOptionsExt;
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(crate::checkpoints::unix_o_nofollow())
            .open(path)
            .map_err(|error| sanitize_io_error("create trajectory temp file", error.kind()))?
    };
    #[cfg(not(unix))]
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| sanitize_io_error("create trajectory temp file", error.kind()))?;
    let guard = TempFileGuard::new(path.to_path_buf());
    {
        let mut file = file;
        file.write_all(bytes)
            .map_err(|error| sanitize_io_error("write trajectory temp file", error.kind()))?;
        file.sync_all()
            .map_err(|error| sanitize_io_error("sync trajectory temp file", error.kind()))?;
    }
    Ok(guard)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use hermes_core::ToolCall;
    use serde_json::json;

    use super::*;

    fn sample_turn(session_id: &str, final_response: &str) -> TrajectoryTurn {
        TrajectoryTurn::new(
            SessionId(session_id.to_owned()),
            1,
            false,
            TokenUsage::default(),
            final_response.to_owned(),
            vec![Message::user("hello")],
        )
    }

    fn write_turns(path: &Path, turns: &[TrajectoryTurn]) {
        let mut encoded = String::new();
        for turn in turns {
            encoded.push_str(&serde_json::to_string(turn).unwrap());
            encoded.push('\n');
        }
        std::fs::write(path, encoded).unwrap();
    }

    #[test]
    fn reader_round_trips_writer_output_and_skips_blank_lines() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("trajectories");
        let writer = TrajectoryWriter::new(&root);
        let secrets = SecretScope::in_memory();
        let original = TrajectoryTurn::new(
            SessionId("round-trip".to_owned()),
            3,
            true,
            TokenUsage {
                input_tokens: 11,
                output_tokens: 7,
                ..TokenUsage::default()
            },
            "final response".to_owned(),
            vec![
                Message::system("system prompt"),
                Message::user("hello"),
                Message::assistant("hi", None, Vec::new()),
                Message::tool_result("call-1", "terminal", "output"),
            ],
        );
        let path = writer.write(&original, &secrets).unwrap();
        let encoded = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, format!("{encoded}\n\n")).unwrap();

        let loaded = TrajectoryReader::read_file(&path).unwrap();
        assert_eq!(loaded.len(), 1);
        let turn = &loaded[0];
        assert_eq!(turn.session_id, original.session_id);
        assert_eq!(turn.turn, 3);
        assert!(turn.compressed);
        assert_eq!(turn.usage, original.usage);
        assert_eq!(turn.final_response, original.final_response);
        assert_eq!(turn.messages, original.messages);

        let session = TrajectoryReader::read_session(&root, "round-trip").unwrap();
        assert_eq!(session.len(), 1);
        assert_eq!(session[0].messages, original.messages);
    }

    #[cfg(unix)]
    #[test]
    fn read_file_bounded_rejects_symlinked_trajectory() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("trajectory-real.json");
        write_turns(&target, &[sample_turn("real", "ok")]);
        let link = dir.path().join("trajectory-link.json");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let error = TrajectoryReader::read_file_bounded(&link, 64 * 1024, 10).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error:?}");
    }

    #[test]
    fn read_file_bounded_rejects_oversized_files_and_zero_limits() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trajectory-big.json");
        write_turns(&path, &[sample_turn("big", "payload")]);
        let encoded_len = std::fs::metadata(&path).unwrap().len();
        assert!(encoded_len > 1);

        let too_small = usize::try_from(encoded_len - 1).unwrap();
        let oversized = TrajectoryReader::read_file_bounded(&path, too_small, 10).unwrap_err();
        assert!(
            matches!(oversized, HermesError::Validation(_)),
            "{oversized:?}"
        );

        let zero_bytes = TrajectoryReader::read_file_bounded(&path, 0, 10).unwrap_err();
        assert!(
            matches!(zero_bytes, HermesError::Validation(_)),
            "{zero_bytes:?}"
        );
        let zero_turns = TrajectoryReader::read_file_bounded(&path, 64 * 1024, 0).unwrap_err();
        assert!(
            matches!(zero_turns, HermesError::Validation(_)),
            "{zero_turns:?}"
        );
    }

    #[test]
    fn read_file_bounded_rejects_excess_turns() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trajectory-many.json");
        write_turns(
            &path,
            &[sample_turn("many", "one"), sample_turn("many", "two")],
        );

        let error = TrajectoryReader::read_file_bounded(&path, 64 * 1024, 1).unwrap_err();
        assert!(
            matches!(&error, HermesError::Validation(message) if message.contains("maximum of 1 turns")),
            "{error:?}"
        );
    }

    #[test]
    fn read_file_bounded_rejects_malformed_json_without_echoing_content() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trajectory-bad.json");
        let secret = "sk-live-trajectory-secret";
        std::fs::write(&path, format!("{{\"session_id\":\"{secret}\",\"turn\":1\n")).unwrap();

        let syntax_error = TrajectoryReader::read_file_bounded(&path, 64 * 1024, 10).unwrap_err();
        assert!(
            matches!(syntax_error, HermesError::Serialization(_)),
            "{syntax_error:?}"
        );
        assert!(
            !syntax_error.to_string().contains(secret),
            "error must not echo record contents: {syntax_error}"
        );

        let typed = format!(
            "{{\"session_id\":\"ok\",\"turn\":1,\"compressed\":\"{secret}\",\
             \"usage\":{{\"input_tokens\":0,\"output_tokens\":0}},\
             \"final_response\":\"\",\"messages\":[]}}"
        );
        std::fs::write(&path, typed).unwrap();
        let type_error = TrajectoryReader::read_file_bounded(&path, 64 * 1024, 10).unwrap_err();
        assert!(
            matches!(type_error, HermesError::Serialization(_)),
            "{type_error:?}"
        );
        assert!(
            !type_error.to_string().contains(secret),
            "serde type errors must not echo the offending value: {type_error}"
        );
    }

    #[test]
    fn export_helpers_map_roles_and_redact_all_strings() {
        let secret = "hunter2-trajectory-secret";
        let mut secrets = SecretScope::in_memory();
        secrets.set("TRAJECTORY_TOKEN", secret).unwrap();
        let call = ToolCall {
            id: "call-1".to_owned(),
            name: "terminal".to_owned(),
            arguments: json!({
                "command": format!("echo {secret}"),
                "metadata": {"note": format!("note {secret}")},
            }),
        };
        let turn = TrajectoryTurn::new(
            SessionId(format!("session-{secret}")),
            2,
            false,
            TokenUsage::default(),
            format!("final {secret}"),
            vec![
                Message::system(format!("system {secret}")),
                Message::user(format!("human {secret}")),
                Message::assistant(format!("assistant {secret}"), None, vec![call]),
                Message::tool_result("call-1", "terminal", format!("tool {secret}")),
            ],
        );

        let sharegpt = export_sharegpt(std::slice::from_ref(&turn), Some(&secrets)).unwrap();
        let datasets = sharegpt.as_array().unwrap();
        assert_eq!(datasets.len(), 1);
        let id = datasets[0]["id"].as_str().unwrap();
        assert!(id.starts_with("session-"));
        assert!(!id.contains(secret));
        let conversation = datasets[0]["conversations"].as_array().unwrap();
        assert_eq!(conversation.len(), 4);
        assert_eq!(conversation[0]["from"], "system");
        assert_eq!(conversation[1]["from"], "human");
        assert_eq!(conversation[2]["from"], "gpt");
        assert_eq!(conversation[3]["from"], "tool");
        for message in conversation {
            assert!(!message["value"].as_str().unwrap().contains(secret));
        }
        let tool_calls = conversation[2]["tool_calls"].as_array().unwrap();
        assert_eq!(tool_calls.len(), 1);
        assert!(!tool_calls[0]["arguments"].to_string().contains(secret));
        assert!(
            tool_calls[0]["arguments"]["metadata"]["note"]
                .as_str()
                .unwrap()
                .contains("[REDACTED]")
        );
        assert_eq!(conversation[3]["name"], "terminal");
        assert_eq!(conversation[3]["tool_call_id"], "call-1");
        assert!(!sharegpt.to_string().contains(secret));

        let atif = export_atif(std::slice::from_ref(&turn), Some(&secrets)).unwrap();
        assert_eq!(atif["schema_version"], "1.0");
        assert_eq!(atif["format"], "atif");
        assert_eq!(atif["turn_count"], 1);
        let steps = atif["steps"].as_array().unwrap();
        assert_eq!(steps.len(), 1);
        let messages = steps[0]["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[0]["role"], "system");
        assert_eq!(messages[1]["role"], "user");
        assert_eq!(messages[2]["role"], "assistant");
        assert_eq!(messages[3]["role"], "tool");
        assert!(!atif.to_string().contains(secret));
    }

    #[test]
    fn trajectory_filename_is_a_deterministic_digest_without_the_session_id() {
        let dir = tempfile::tempdir().unwrap();
        let writer = TrajectoryWriter::new(dir.path());
        let session = SessionId("secret/session\nwith:punctuation".to_owned());
        let path = writer.path_for(&session);
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .expect("hashed filename");
        let digest = name
            .strip_prefix("trajectory-")
            .and_then(|rest| rest.strip_suffix(".json"))
            .expect("trajectory filename shape");
        assert_eq!(digest.len(), 64);
        assert!(
            digest
                .chars()
                .all(|character| character.is_ascii_hexdigit())
        );
        assert!(!name.contains("secret"));
        assert!(!name.contains("punctuation"));
        assert_eq!(name, trajectory_file_name(session.as_str()));
        assert_eq!(path, writer.path_for(&session));
        assert_ne!(path, writer.path_for(&SessionId("another".to_owned())));
    }

    #[test]
    fn bounded_writer_aborts_before_creating_files_and_guard_cleans_up_on_rename_failure() {
        let mut bounded = BoundedVecWriter::new(16);
        assert!(bounded.write_all(b"1234567890").is_ok());
        assert!(bounded.write_all(b"1234567").is_err());
        assert!(bounded.exceeded);
        assert_eq!(bounded.buf.len(), 10);

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("trajectories");
        let writer = TrajectoryWriter::new(&root);
        let secrets = SecretScope::in_memory();
        let oversized = sample_turn("big", &"x".repeat(512));
        let err = writer.write_bounded(&oversized, &secrets, 128).unwrap_err();
        assert!(matches!(err, HermesError::Validation(_)), "{err:?}");
        assert!(!root.exists(), "oversized record must not create directory");

        // Force `rename` failure by pointing target at an existing directory; temp file is removed.
        std::fs::create_dir_all(&root).unwrap();
        let target_dir = writer.path_for(&SessionId("dir".to_owned()));
        std::fs::create_dir(&target_dir).unwrap();
        let temp = root.join("trajectory-dir.json.tmp.test");
        let rename_err = write_atomic_private(&temp, &target_dir, b"{}").unwrap_err();
        assert!(matches!(rename_err, HermesError::Io(_)), "{rename_err:?}");
        assert!(
            !temp.exists(),
            "TempFileGuard must remove orphaned temp file"
        );

        // `write` rejects symlinked target files and directory targets.
        let dir_err = writer
            .write(&sample_turn("dir", "ok"), &secrets)
            .unwrap_err();
        assert!(matches!(dir_err, HermesError::Validation(_)), "{dir_err:?}");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let outside = dir.path().join("outside.txt");
            std::fs::write(&outside, "keep").unwrap();
            let link = writer.path_for(&SessionId("linked".to_owned()));
            std::os::unix::fs::symlink(&outside, &link).unwrap();
            let link_err = writer
                .write(&sample_turn("linked", "ok"), &secrets)
                .unwrap_err();
            assert!(matches!(link_err, HermesError::Security(_)), "{link_err:?}");
            assert_eq!(std::fs::read_to_string(&outside).unwrap(), "keep");

            let written = writer.write(&sample_turn("ok", "hello"), &secrets).unwrap();
            let mode = std::fs::metadata(&written).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
    }

    #[test]
    fn write_bounded_redacts_sensitive_keys_and_session_id_across_record() {
        let fixture = ["scoped-", "trajectory-", "31337"].concat();
        let mut secrets = SecretScope::in_memory();
        secrets.set("TRAJECTORY_SCOPED_SECRET", &fixture).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let writer = TrajectoryWriter::new(dir.path().join("trajectories"));

        let call = ToolCall {
            id: "call-1".to_owned(),
            name: "terminal".to_owned(),
            arguments: json!({
                "command": "echo keep-me",
                "password": "hunter2-plain-value",
                "api_key": "ak-plain-value",
                "metadata": {"token": "tok-plain-value", "note": "kept"},
            }),
        };
        let turn = TrajectoryTurn::new(
            SessionId(fixture.clone()),
            1,
            false,
            TokenUsage::default(),
            format!("final response mentioning {fixture}"),
            vec![
                Message::user(format!("user text with {fixture}")),
                Message::assistant("running tool", None, vec![call]),
            ],
        );

        let path = writer.write(&turn, &secrets).unwrap();
        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(
            !raw.contains(&fixture),
            "record must not contain scoped secret"
        );
        assert!(!raw.contains("hunter2-plain-value"));
        assert!(!raw.contains("ak-plain-value"));
        assert!(!raw.contains("tok-plain-value"));

        let parsed: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed["session_id"], "[REDACTED]");
        assert_eq!(
            parsed["final_response"],
            "final response mentioning [REDACTED]"
        );
        let messages = parsed["messages"].as_array().unwrap();
        assert_eq!(messages[0]["content"], "user text with [REDACTED]");
        let arguments = &messages[1]["tool_calls"][0]["arguments"];
        assert_eq!(arguments["command"], "echo keep-me");
        assert_eq!(arguments["password"], "[REDACTED]");
        assert_eq!(arguments["api_key"], "[REDACTED]");
        assert_eq!(arguments["metadata"]["token"], "[REDACTED]");
        assert_eq!(arguments["metadata"]["note"], "kept");
    }

    #[test]
    fn sync_parent_directory_accepts_real_dirs_and_reports_missing_parents() {
        let dir = tempfile::tempdir().unwrap();
        let existing = dir.path().join("nested");
        std::fs::create_dir(&existing).unwrap();
        assert!(sync_parent_directory(&existing.join("trajectory-x.json")).is_ok());

        #[cfg(unix)]
        {
            let missing = dir.path().join("missing");
            let error = sync_parent_directory(&missing.join("trajectory-x.json")).unwrap_err();
            assert!(matches!(error, HermesError::Io(_)), "{error:?}");
        }
    }

    #[test]
    fn writer_appends_every_turn_as_jsonl_and_reader_preserves_order() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("trajectories");
        let writer = TrajectoryWriter::new(&root);
        let secrets = SecretScope::in_memory();
        let session = SessionId("multi-turn".to_owned());
        for number in 1..=3 {
            let turn = TrajectoryTurn::new(
                session.clone(),
                number,
                false,
                TokenUsage::default(),
                format!("response {number}"),
                vec![Message::user(format!("request {number}"))],
            );
            writer.write(&turn, &secrets).unwrap();
        }

        let path = writer.path_for(&session);
        let raw = std::fs::read_to_string(&path).unwrap();
        assert_eq!(raw.lines().count(), 3, "{raw}");
        let loaded = TrajectoryReader::read_session(&root, "multi-turn").unwrap();
        assert_eq!(loaded.len(), 3);
        let numbers: Vec<usize> = loaded.iter().map(|turn| turn.turn).collect();
        assert_eq!(numbers, vec![1, 2, 3]);
        assert_eq!(loaded[0].final_response, "response 1");
        assert_eq!(loaded[1].final_response, "response 2");
        assert_eq!(loaded[2].final_response, "response 3");
    }

    #[test]
    fn writer_appends_to_a_legacy_single_object_file_without_losing_it() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("trajectories");
        let writer = TrajectoryWriter::new(&root);
        let secrets = SecretScope::in_memory();
        let session = SessionId("legacy".to_owned());
        let first = sample_turn("legacy", "first");
        std::fs::create_dir_all(&root).unwrap();
        let path = writer.path_for(&session);
        std::fs::write(&path, serde_json::to_vec(&first).unwrap()).unwrap();

        let second = TrajectoryTurn::new(
            session.clone(),
            2,
            false,
            TokenUsage::default(),
            "second".to_owned(),
            vec![Message::user("second")],
        );
        writer.write(&second, &secrets).unwrap();

        let loaded = TrajectoryReader::read_session(&root, "legacy").unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].final_response, "first");
        assert_eq!(loaded[1].final_response, "second");
    }

    #[test]
    fn legacy_component_sanitizer_matches_the_head_era_naming() {
        assert_eq!(sanitize_legacy_component(""), "unknown");
        assert_eq!(sanitize_legacy_component("   "), "unknown");
        assert_eq!(sanitize_legacy_component("."), "unknown");
        assert_eq!(sanitize_legacy_component(".."), "unknown");
        assert_eq!(sanitize_legacy_component("a/b\\c..d"), "a_b_c__d");
        assert_eq!(sanitize_legacy_component("éé"), "__");

        let exact = "a".repeat(LEGACY_MAX_COMPONENT_BYTES);
        assert_eq!(sanitize_legacy_component(&exact), exact);

        let long_a = "a".repeat(LEGACY_MAX_COMPONENT_BYTES + 8);
        let long_b = format!("{}b", "a".repeat(LEGACY_MAX_COMPONENT_BYTES + 8));
        let short_a = sanitize_legacy_component(&long_a);
        let short_b = sanitize_legacy_component(&long_b);
        assert_eq!(short_a.len(), LEGACY_MAX_COMPONENT_BYTES);
        assert_ne!(short_a, short_b);
        let digest = Redactor::sha256_hex(long_a.as_bytes());
        let suffix = digest.get(..16).unwrap_or(digest.as_str());
        assert_eq!(
            short_a,
            "a".repeat(LEGACY_MAX_COMPONENT_BYTES - 17) + "-" + suffix
        );
        assert_eq!(
            legacy_trajectory_file_name("legacy-session"),
            "trajectory-legacy-session.json"
        );
    }

    #[test]
    fn writer_inherits_a_head_era_file_once_and_retires_its_name() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("trajectories");
        let writer = TrajectoryWriter::new(&root);
        let secrets = SecretScope::in_memory();
        std::fs::create_dir_all(&root).unwrap();

        let session = SessionId("head-era-session".to_owned());
        let legacy = writer
            .legacy_path_for(&session)
            .expect("a confined legacy path");
        assert_eq!(legacy, root.join("trajectory-head-era-session.json"));
        std::fs::write(
            &legacy,
            serde_json::to_vec(&sample_turn("head-era-session", "first")).unwrap(),
        )
        .unwrap();

        // The reader sees the HEAD-era turns before anything is migrated.
        let before = TrajectoryReader::read_session(&root, "head-era-session").unwrap();
        assert_eq!(before.len(), 1);
        assert_eq!(before[0].final_response, "first");

        let second = TrajectoryTurn::new(
            session.clone(),
            2,
            false,
            TokenUsage::default(),
            "second".to_owned(),
            vec![Message::user("second")],
        );
        let path = writer.write(&second, &secrets).unwrap();

        assert!(!legacy.exists(), "the legacy filename must not remain");
        assert_eq!(std::fs::read_to_string(&path).unwrap().lines().count(), 2);
        let loaded = TrajectoryReader::read_session(&root, "head-era-session").unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].final_response, "first");
        assert_eq!(loaded[1].final_response, "second");

        // A later append reads the digest-named file only.
        let third = TrajectoryTurn::new(
            session,
            3,
            false,
            TokenUsage::default(),
            "third".to_owned(),
            vec![Message::user("third")],
        );
        writer.write(&third, &secrets).unwrap();
        let loaded = TrajectoryReader::read_session(&root, "head-era-session").unwrap();
        assert_eq!(loaded.len(), 3);
    }

    #[test]
    fn append_over_budget_is_refused_without_destroying_earlier_turns() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("trajectories");
        let writer = TrajectoryWriter::new(&root);
        let secrets = SecretScope::in_memory();
        let session = SessionId("bounded".to_owned());
        let first = TrajectoryTurn::new(
            session.clone(),
            1,
            false,
            TokenUsage::default(),
            "first".to_owned(),
            vec![Message::user("first")],
        );
        writer.write_bounded(&first, &secrets, 1_024).unwrap();
        let path = writer.path_for(&session);
        let before = std::fs::read(&path).unwrap();

        let second = TrajectoryTurn::new(
            session,
            2,
            false,
            TokenUsage::default(),
            "x".repeat(2_048),
            vec![Message::user("second")],
        );
        let error = writer.write_bounded(&second, &secrets, 1_024).unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error:?}");
        assert_eq!(std::fs::read(&path).unwrap(), before);
        assert_eq!(TrajectoryReader::read_file(&path).unwrap().len(), 1);
    }

    #[test]
    fn reader_accepts_maximum_length_lines_with_lf_and_crlf_terminators() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("boundary.json");
        let base = serde_json::to_string(&sample_turn("boundary", "ok")).unwrap();
        assert!(base.len() < MAX_TRAJECTORY_LINE_BYTES);
        let mut content = base;
        content.push_str(&" ".repeat(MAX_TRAJECTORY_LINE_BYTES - content.len()));
        assert_eq!(content.len(), MAX_TRAJECTORY_LINE_BYTES);

        let mut crlf = content.clone().into_bytes();
        crlf.extend_from_slice(b"\r\n");
        std::fs::write(&path, &crlf).unwrap();
        assert_eq!(
            TrajectoryReader::read_file_bounded(&path, crlf.len(), 10)
                .unwrap()
                .len(),
            1
        );

        let mut lf = content.into_bytes();
        lf.push(b'\n');
        std::fs::write(&path, &lf).unwrap();
        assert_eq!(
            TrajectoryReader::read_file_bounded(&path, lf.len(), 10)
                .unwrap()
                .len(),
            1
        );
    }

    #[cfg(unix)]
    #[test]
    fn writer_refuses_a_symlinked_root_before_creating_through_it() {
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("real");
        std::fs::create_dir(&real).unwrap();
        let link = dir.path().join("link");
        std::os::unix::fs::symlink(&real, &link).unwrap();

        let writer = TrajectoryWriter::new(&link);
        let error = writer
            .write(&sample_turn("linked-root", "ok"), &SecretScope::in_memory())
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error:?}");
        assert_eq!(std::fs::read_dir(&real).unwrap().count(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn sync_parent_directory_refuses_a_symlinked_parent() {
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("real");
        std::fs::create_dir(&real).unwrap();
        let link = dir.path().join("link");
        std::os::unix::fs::symlink(&real, &link).unwrap();

        let error = sync_parent_directory(&link.join("trajectory-x.json")).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error:?}");
    }
}
