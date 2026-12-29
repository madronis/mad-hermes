#![forbid(unsafe_code)]

//! Self-contained Rust parity contract module for upstream commits
//! `311fc5ca3c3..0ed9bc2211f`.
//!
//! The contracts cover scoped-lock publication and takeover, expanded Telegram
//! table estimates, chunked UTF-8 output, terminal text, SQLite search failures,
//! packaged update telemetry, preview language selection, pinned activity,
//! AppImage terminal environments, diagram persistence, and per-owner skins.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static SCOPED_LOCK_SIDECAR_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Durable identity published in one scoped-lock record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScopedLockRecord {
    owner_id: u64,
    started_at: u64,
}

impl ScopedLockRecord {
    /// Construct an opaque owner record.
    #[must_use]
    pub const fn new(owner_id: u64, started_at: u64) -> Self {
        Self {
            owner_id,
            started_at,
        }
    }

    /// Opaque owner identifier supplied to the liveness probe.
    #[must_use]
    pub const fn owner_id(self) -> u64 {
        self.owner_id
    }

    /// Process-start fingerprint that distinguishes reused identifiers.
    #[must_use]
    pub const fn started_at(self) -> u64 {
        self.started_at
    }

    fn encode(self) -> String {
        format!("{}\n{}\n", self.owner_id, self.started_at)
    }

    fn parse(text: &str) -> Option<Self> {
        let mut lines = text.lines();
        let owner_id = lines.next()?.parse().ok()?;
        let started_at = lines.next()?.parse().ok()?;
        if lines.next().is_some() {
            return None;
        }
        Some(Self {
            owner_id,
            started_at,
        })
    }
}

/// Outcome of one scoped-lock acquisition attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScopedLockAcquisition {
    /// This caller published the only current record.
    Acquired,
    /// A live owner record prevented acquisition.
    Occupied(ScopedLockRecord),
    /// Another starter changed the lock before this caller could publish.
    Contended,
}

#[derive(Debug)]
struct ScopedLockSnapshot {
    bytes: Vec<u8>,
    record: Option<ScopedLockRecord>,
}

#[derive(Debug)]
struct RemoveOnDrop {
    path: PathBuf,
}

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let _ignored = fs::remove_file(&self.path);
    }
}

fn scoped_parent(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

fn scoped_file_name(path: &Path) -> io::Result<String> {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "a scoped lock needs a file name",
            )
        })
}

fn unique_scoped_sidecar(path: &Path, purpose: &str) -> io::Result<PathBuf> {
    let name = scoped_file_name(path)?;
    let serial = SCOPED_LOCK_SIDECAR_COUNTER.fetch_add(1, Ordering::Relaxed);
    Ok(scoped_parent(path).join(format!(".{name}.{purpose}.{}.{serial}", std::process::id())))
}

#[cfg(windows)]
fn is_windows_lock_contention(error: &io::Error) -> bool {
    matches!(error.raw_os_error(), Some(32 | 33))
}

#[cfg(not(windows))]
const fn is_windows_lock_contention(_error: &io::Error) -> bool {
    false
}

#[cfg(windows)]
fn is_windows_rename_race(error: &io::Error) -> bool {
    is_windows_lock_contention(error) || error.kind() == io::ErrorKind::PermissionDenied
}

#[cfg(not(windows))]
const fn is_windows_rename_race(_error: &io::Error) -> bool {
    false
}

/// Open `path` as its only writer.
///
/// The handle requests write access but shares only read and delete, so a
/// second writer is refused with a sharing violation for as long as the first
/// one is held. Readers keep their default sharing and never conflict, and
/// sharing delete lets the tombstone rename proceed while the handle is open.
#[cfg(windows)]
fn open_windows_lock_writer(path: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;

    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_DELETE: u32 = 0x0000_0004;

    OpenOptions::new()
        .read(true)
        .write(true)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_DELETE)
        .open(path)
}

/// Decide whether `path` still names the file covered by the caller's
/// exclusive writer handle.
///
/// Only that handle can refuse a second writer with a sharing violation. A
/// missing path means the entry was removed, and a path that opens belongs to
/// a different file placed under the same name.
#[cfg(windows)]
fn windows_lock_path_still_names_held_file(path: &Path) -> io::Result<bool> {
    match open_windows_lock_writer(path) {
        Err(error) if is_windows_lock_contention(&error) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Ok(_other) => Ok(false),
        Err(error) => Err(error),
    }
}

#[derive(Debug)]
enum ScopedLockRead {
    Absent,
    Contended,
    Present(ScopedLockSnapshot),
}

fn read_scoped_lock(path: &Path) -> io::Result<ScopedLockRead> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Ok(ScopedLockRead::Absent);
        }
        Err(error) if is_windows_lock_contention(&error) => {
            return Ok(ScopedLockRead::Contended);
        }
        Err(error) => return Err(error),
    };
    let record = std::str::from_utf8(&bytes)
        .ok()
        .and_then(ScopedLockRecord::parse);
    Ok(ScopedLockRead::Present(ScopedLockSnapshot {
        bytes,
        record,
    }))
}

fn occupied_or_contended(
    path: &Path,
    is_owner_alive: &mut impl FnMut(&ScopedLockRecord) -> bool,
) -> io::Result<ScopedLockAcquisition> {
    let ScopedLockRead::Present(snapshot) = read_scoped_lock(path)? else {
        return Ok(ScopedLockAcquisition::Contended);
    };
    Ok(match snapshot.record {
        Some(record) if is_owner_alive(&record) => ScopedLockAcquisition::Occupied(record),
        Some(_) | None => ScopedLockAcquisition::Contended,
    })
}

fn create_scoped_temp(path: &Path) -> io::Result<(RemoveOnDrop, File)> {
    for _attempt in 0..16 {
        let temporary = unique_scoped_sidecar(path, "publish")?;
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
        {
            Ok(file) => return Ok((RemoveOnDrop { path: temporary }, file)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "could not allocate a scoped-lock staging file",
    ))
}

fn sync_scoped_lock_file(file: &File) -> io::Result<()> {
    if let Err(error) = file.sync_all()
        && !matches!(
            error.kind(),
            io::ErrorKind::Unsupported | io::ErrorKind::InvalidInput
        )
    {
        return Err(error);
    }
    Ok(())
}

fn publish_scoped_lock_direct(path: &Path, bytes: &[u8]) -> io::Result<bool> {
    let mut file = match OpenOptions::new().write(true).create_new(true).open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => return Ok(false),
        Err(error) => return Err(error),
    };
    file.write_all(bytes)?;
    file.flush()?;
    sync_scoped_lock_file(&file)?;
    Ok(true)
}

fn publish_scoped_lock_whole(path: &Path, bytes: &[u8]) -> io::Result<bool> {
    let (temporary, mut file) = create_scoped_temp(path)?;
    file.write_all(bytes)?;
    file.flush()?;
    sync_scoped_lock_file(&file)?;
    drop(file);
    match fs::hard_link(&temporary.path, path) {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => Ok(false),
        Err(_) => {
            drop(temporary);
            publish_scoped_lock_direct(path, bytes)
        }
    }
}

fn remove_dead_scoped_lock(
    path: &Path,
    expected: &[u8],
    is_owner_alive: &mut impl FnMut(&ScopedLockRecord) -> bool,
) -> io::Result<bool> {
    #[cfg(not(windows))]
    let opened = OpenOptions::new().read(true).open(path);
    #[cfg(windows)]
    let opened = open_windows_lock_writer(path);
    let lock_file = match opened {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) if is_windows_lock_contention(&error) => return Ok(false),
        Err(error) => return Err(error),
    };
    match lock_file.try_lock() {
        Ok(()) => {}
        Err(fs::TryLockError::WouldBlock) => return Ok(false),
        Err(fs::TryLockError::Error(error)) if is_windows_lock_contention(&error) => {
            return Ok(false);
        }
        Err(fs::TryLockError::Error(error)) => return Err(error),
    }

    #[cfg(not(windows))]
    let current = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error),
    };
    #[cfg(windows)]
    let current = {
        use std::io::Read as _;

        let mut reader = &lock_file;
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes)?;
        bytes
    };

    if current != expected {
        return Ok(false);
    }
    if let Some(record) = std::str::from_utf8(&current)
        .ok()
        .and_then(ScopedLockRecord::parse)
        && is_owner_alive(&record)
    {
        return Ok(false);
    }

    #[cfg(windows)]
    if !windows_lock_path_still_names_held_file(path)? {
        return Ok(false);
    }

    let tombstone = unique_scoped_sidecar(path, "stale")?;
    match fs::rename(path, &tombstone) {
        Ok(()) => {
            drop(lock_file);
            let _ignored = fs::remove_file(&tombstone);
            Ok(true)
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound || is_windows_rename_race(&error) => {
            Ok(false)
        }
        Err(error) => Err(error),
    }
}

fn acquire_scoped_lock_with_hook(
    path: &Path,
    candidate: ScopedLockRecord,
    mut is_owner_alive: impl FnMut(&ScopedLockRecord) -> bool,
    mut after_read: impl FnMut(&Path),
) -> io::Result<ScopedLockAcquisition> {
    let parent = scoped_parent(path);
    if parent != Path::new(".") {
        fs::create_dir_all(parent)?;
    }

    let snapshot = read_scoped_lock(path)?;
    after_read(path);
    match snapshot {
        ScopedLockRead::Contended => return Ok(ScopedLockAcquisition::Contended),
        ScopedLockRead::Present(snapshot) => {
            if let Some(record) = snapshot.record
                && is_owner_alive(&record)
            {
                return Ok(ScopedLockAcquisition::Occupied(record));
            }
            if !remove_dead_scoped_lock(path, &snapshot.bytes, &mut is_owner_alive)? {
                return occupied_or_contended(path, &mut is_owner_alive);
            }
        }
        ScopedLockRead::Absent => {}
    }

    if publish_scoped_lock_whole(path, candidate.encode().as_bytes())? {
        Ok(ScopedLockAcquisition::Acquired)
    } else {
        occupied_or_contended(path, &mut is_owner_alive)
    }
}

/// Acquire a scoped lock without waiting on another starter.
///
/// A complete private staging file is hard-linked into place with no-replace
/// semantics, falling back to an exclusive direct create where hard links are
/// unavailable. Dead-owner cleanup is serialized by a non-blocking kernel lock
/// on the existing lock file, and the old bytes and owner are revalidated before
/// their atomic rename. On Windows the cleaner also holds the file's only
/// writer handle and leaves the path untouched once it names a different file.
/// A lock observed as absent is never removed.
pub fn acquire_scoped_lock(
    path: &Path,
    candidate: ScopedLockRecord,
    is_owner_alive: impl FnMut(&ScopedLockRecord) -> bool,
) -> io::Result<ScopedLockAcquisition> {
    acquire_scoped_lock_with_hook(path, candidate, is_owner_alive, |_path| {})
}

/// Count Telegram's UTF-16 code units rather than Rust bytes or scalar values.
#[must_use]
pub fn telegram_utf16_len(text: &str) -> usize {
    text.encode_utf16().count()
}

fn telegram_display_text(formatted: &str) -> String {
    let mut displayed = String::with_capacity(formatted.len());
    let mut chars = formatted.chars().peekable();
    let mut in_fence = false;
    let mut in_inline_code = false;
    while let Some(character) = chars.next() {
        let in_code = in_fence || in_inline_code;
        match character {
            '\\' => {
                if let Some(escaped) = chars.next() {
                    if in_code && !matches!(escaped, '`' | '\\') {
                        displayed.push('\\');
                    }
                    displayed.push(escaped);
                }
            }
            '`' => {
                let mut count = 1;
                while chars.peek() == Some(&'`') {
                    let _consumed = chars.next();
                    count += 1;
                }
                if count >= 3 && !in_inline_code {
                    if in_fence {
                        in_fence = false;
                    } else {
                        in_fence = true;
                        for trailing in chars.by_ref() {
                            if trailing == '\n' {
                                break;
                            }
                        }
                    }
                } else if count == 1 && !in_fence {
                    in_inline_code = !in_inline_code;
                } else {
                    for _backtick in 0..count {
                        displayed.push('`');
                    }
                }
            }
            ']' if !in_code && chars.peek() == Some(&'(') => {
                let _consumed = chars.next();
                let mut escaped = false;
                for target in chars.by_ref() {
                    if escaped {
                        escaped = false;
                    } else if target == '\\' {
                        escaped = true;
                    } else if target == ')' {
                        break;
                    }
                }
            }
            '[' | '*' | '_' | '~' | '|' | '>' if !in_code => {}
            _ => displayed.push(character),
        }
    }
    displayed
}

fn expandable_markdown_table(content: &str) -> bool {
    let mut lines = content.lines();
    let Some(mut row) = lines.next() else {
        return false;
    };
    for delimiter in lines {
        let cells = delimiter.trim().trim_matches('|');
        let is_delimiter = delimiter.contains('-')
            && cells.split('|').all(|cell| {
                let cell = cell.trim();
                !cell.is_empty() && cell.chars().all(|character| matches!(character, '-' | ':'))
            });
        if row.contains('|') && is_delimiter {
            return true;
        }
        row = delimiter;
    }
    false
}

/// Keep table estimates visible when expanded Telegram formatting crosses a
/// display limit only because frame expansion or escaping enlarged the wire.
#[must_use]
pub fn fit_telegram_table_frame(
    content: &str,
    expanded: &str,
    unexpanded: &str,
    limit: usize,
) -> String {
    let could_be_table = content.contains('|') && content.contains('-');
    if !could_be_table || telegram_utf16_len(expanded) <= limit {
        return expanded.to_owned();
    }
    let displayed_fits = telegram_utf16_len(&telegram_display_text(expanded)) <= limit;
    if displayed_fits || !expandable_markdown_table(content) {
        expanded.to_owned()
    } else {
        unexpanded.to_owned()
    }
}

/// Incremental UTF-8 decoder for arbitrary child-process chunk boundaries.
#[derive(Debug, Default)]
pub struct Utf8ChunkDecoder {
    pending: Vec<u8>,
}

impl Utf8ChunkDecoder {
    /// Construct an empty decoder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Decode one chunk, retaining only an incomplete trailing sequence.
    pub fn push(&mut self, chunk: &[u8]) -> String {
        self.pending.extend_from_slice(chunk);
        self.decode(false)
    }

    /// Decode the end of the stream, replacing a genuinely incomplete tail.
    pub fn finish(&mut self) -> String {
        self.decode(true)
    }

    fn decode(&mut self, eof: bool) -> String {
        let mut output = String::new();
        let mut cursor = 0;
        while cursor < self.pending.len() {
            match std::str::from_utf8(&self.pending[cursor..]) {
                Ok(text) => {
                    output.push_str(text);
                    cursor = self.pending.len();
                }
                Err(error) => {
                    let valid = cursor + error.valid_up_to();
                    if valid > cursor {
                        output.push_str(&String::from_utf8_lossy(&self.pending[cursor..valid]));
                        cursor = valid;
                    }
                    if let Some(invalid_length) = error.error_len() {
                        output.push('\u{fffd}');
                        cursor += invalid_length;
                        continue;
                    }
                    if eof {
                        output.push_str(&String::from_utf8_lossy(&self.pending[cursor..]));
                        cursor = self.pending.len();
                    }
                    break;
                }
            }
        }
        self.pending.drain(..cursor);
        output
    }
}

fn consume_csi(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    for control in chars.by_ref() {
        if ('@'..='~').contains(&control) {
            break;
        }
    }
}

fn consume_terminal_string(
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
    bel_terminated: bool,
) {
    let mut previous = '\0';
    for control in chars.by_ref() {
        if (bel_terminated && control == '\u{7}')
            || control == '\u{9c}'
            || (previous == '\u{1b}' && control == '\\')
        {
            break;
        }
        previous = control;
    }
}

fn strip_terminal_escapes(title: &str) -> String {
    let mut stripped = String::with_capacity(title.len());
    let mut chars = title.chars().peekable();
    while let Some(character) = chars.next() {
        match character {
            '\u{1b}' => match chars.next() {
                Some('[') => consume_csi(&mut chars),
                Some(']') => consume_terminal_string(&mut chars, true),
                Some('P' | 'X' | '^' | '_') => consume_terminal_string(&mut chars, false),
                Some(_) | None => {}
            },
            '\u{9b}' => consume_csi(&mut chars),
            control if control.is_control() => {}
            _ => stripped.push(character),
        }
    }
    stripped
}

/// Render a terminal title safely for GNU Screen, detected by `TERM=screen*`
/// or a non-empty `STY`. Every Screen title byte is printable ASCII.
#[must_use]
pub fn terminal_title_text(title: &str, term: Option<&str>, sty: Option<&str>) -> String {
    let clean = strip_terminal_escapes(title);
    let in_screen = sty.is_some_and(|value| !value.is_empty())
        || term.is_some_and(|value| value.starts_with("screen"));
    if !in_screen {
        return clean;
    }
    clean
        .chars()
        .map(|character| match character {
            '\u{23f3}' => "*".to_owned(),
            '\u{26a0}' => "!".to_owned(),
            '\u{2713}' => "+".to_owned(),
            '\u{00b7}' => "-".to_owned(),
            '\u{2026}' => "...".to_owned(),
            ' '..='~' => character.to_string(),
            _ => "?".to_owned(),
        })
        .collect()
}

/// Abbreviate a status path only at a home path-component boundary, then clip
/// its left side on a UTF-8 character boundary.
#[must_use]
pub fn short_status_path(cwd: &str, home: Option<&str>, max_chars: usize) -> String {
    let trimmed_home = home.map(|value| value.trim_end_matches(['/', '\\']));
    let shortened = trimmed_home.map_or_else(
        || cwd.to_owned(),
        |home| {
            if !home.is_empty()
                && (cwd == home
                    || cwd
                        .strip_prefix(home)
                        .is_some_and(|rest| rest.starts_with(['/', '\\'])))
            {
                format!("~{}", &cwd[home.len()..])
            } else {
                cwd.to_owned()
            }
        },
    );
    let length = shortened.chars().count();
    if length <= max_chars {
        return shortened;
    }
    if max_chars == 0 {
        return String::new();
    }
    let keep = max_chars - 1;
    let start = length - keep;
    let tail = shortened.chars().skip(start).collect::<String>();
    format!("\u{2026}{tail}")
}

/// SQLite's ordinary query-error result code.
pub const SQLITE_ERROR: i32 = 1;
/// SQLite's busy result code.
pub const SQLITE_BUSY: i32 = 5;
/// SQLite's locked result code.
pub const SQLITE_LOCKED: i32 = 6;
/// SQLite's I/O-error result code.
pub const SQLITE_IOERR: i32 = 10;
/// SQLite's corrupt-store result code.
pub const SQLITE_CORRUPT: i32 = 11;
/// SQLite's full-store result code.
pub const SQLITE_FULL: i32 = 13;

/// One SQLite failure whose numeric code, not its text, controls search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionSearchError {
    result_code: i32,
}

impl SessionSearchError {
    /// Construct an error from SQLite's primary or extended result code.
    #[must_use]
    pub const fn new(result_code: i32) -> Self {
        Self { result_code }
    }

    /// Original result code, including any extended bits.
    #[must_use]
    pub const fn result_code(self) -> i32 {
        self.result_code
    }

    /// Whether the store could not be read, as opposed to a rejected query.
    #[must_use]
    pub const fn store_unreadable(self) -> bool {
        self.result_code & 0xff != SQLITE_ERROR
    }
}

impl std::fmt::Display for SessionSearchError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "session store search failed with SQLite code {}",
            self.result_code
        )
    }
}

impl std::error::Error for SessionSearchError {}

/// Successful outcome of a session-index read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionSearchOutcome<T> {
    /// The read produced its actual matches, possibly an empty collection.
    Matches(T),
    /// SQLite rejected the query itself with plain `SQLITE_ERROR`.
    QueryRejected,
}

/// Propagate every unreadable-store result instead of translating it into an
/// empty match list. Only plain `SQLITE_ERROR` is a query rejection.
pub fn propagate_session_search<T>(
    result: Result<T, SessionSearchError>,
) -> Result<SessionSearchOutcome<T>, SessionSearchError> {
    match result {
        Ok(matches) => Ok(SessionSearchOutcome::Matches(matches)),
        Err(error) if error.store_unreadable() => Err(error),
        Err(_) => Ok(SessionSearchOutcome::QueryRejected),
    }
}

/// Closed, telemetry-safe reason for a packaged update failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpdateFailureClass {
    /// Work that confirmed its pause is still finishing.
    BackgroundWorkRunning,
    /// The user or store canceled the operation.
    Canceled,
    /// The previous process ended before installer handoff.
    ClosedBeforeInstall,
    /// The filesystem had no room for the update.
    DiskFull,
    /// A still-running gateway did not confirm its pause.
    GatewayPauseFailed,
    /// Handoff occurred, but the next process was still the old version.
    InstallNotApplied,
    /// The operating system denied an update operation.
    PermissionDenied,
    /// A replace-on-exit strategy cannot replace its current location.
    ReadOnlyLocation,
    /// The package store ended the request unsuccessfully.
    StoreRefused,
    /// No structured reason was available.
    Unknown,
}

impl UpdateFailureClass {
    /// Stable wire token accepted by shared telemetry.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BackgroundWorkRunning => "background_work_running",
            Self::Canceled => "canceled",
            Self::ClosedBeforeInstall => "closed_before_install",
            Self::DiskFull => "disk_full",
            Self::GatewayPauseFailed => "gateway_pause_failed",
            Self::InstallNotApplied => "install_not_applied",
            Self::PermissionDenied => "permission_denied",
            Self::ReadOnlyLocation => "read_only_location",
            Self::StoreRefused => "store_refused",
            Self::Unknown => "unknown",
        }
    }
}

/// Prefer a structured failure class, then an errno token; never inspect error
/// prose for telemetry.
#[must_use]
pub fn classify_update_failure(
    explicit: Option<UpdateFailureClass>,
    errno: Option<&str>,
) -> UpdateFailureClass {
    if let Some(class) = explicit {
        return class;
    }
    match errno {
        Some("EACCES" | "EPERM") => UpdateFailureClass::PermissionDenied,
        Some("ENOSPC") => UpdateFailureClass::DiskFull,
        _ => UpdateFailureClass::Unknown,
    }
}

/// Classify a terminal package-store state without preserving its message.
#[must_use]
pub fn classify_store_update_failure(state: Option<&str>) -> UpdateFailureClass {
    match state {
        Some("CANCELED") => UpdateFailureClass::Canceled,
        Some(_) => UpdateFailureClass::StoreRefused,
        None => UpdateFailureClass::Unknown,
    }
}

/// Pause confirmation associated with one gateway process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatewayPause {
    /// Operating-system process identifier.
    pub process_id: u32,
    /// Whether this process confirmed the update pause.
    pub paused: bool,
}

/// Presence and value of the package field in a pause helper response.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PackagePauseField {
    /// The helper omitted the package key.
    #[default]
    Missing,
    /// The helper explicitly returned a null package.
    ExplicitNull,
    /// The helper identified which package's processes to inspect.
    Identified,
}

/// Parsed subset of the package pause helper's response.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PackagePauseReport {
    /// Presence and value of the package key.
    pub package: PackagePauseField,
    /// Whether every relevant process exited.
    pub all_exited: Option<bool>,
    /// Whether the helper could not establish its update marker.
    pub marker_unavailable: bool,
    /// Gateway pause confirmations.
    pub gateways: Vec<GatewayPause>,
    /// Process identifiers still running.
    pub remaining_process_ids: Vec<u32>,
}

/// Classify a package pause. A process still running without its own confirmed
/// pause is `gateway_pause_failed`, not ordinary background work.
#[must_use]
pub fn classify_package_pause(report: &PackagePauseReport) -> Option<UpdateFailureClass> {
    if report.marker_unavailable {
        return Some(UpdateFailureClass::GatewayPauseFailed);
    }
    if report.all_exited == Some(true) {
        return None;
    }
    if report.package == PackagePauseField::ExplicitNull {
        return Some(UpdateFailureClass::GatewayPauseFailed);
    }
    if report.all_exited == Some(false) {
        let unconfirmed = report.remaining_process_ids.iter().any(|remaining| {
            report
                .gateways
                .iter()
                .any(|gateway| gateway.process_id == *remaining && !gateway.paused)
        });
        return Some(if unconfirmed {
            UpdateFailureClass::GatewayPauseFailed
        } else {
            UpdateFailureClass::BackgroundWorkRunning
        });
    }
    Some(UpdateFailureClass::GatewayPauseFailed)
}

/// Observable packaged-update progress.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UpdateProgress {
    /// No operation has been observed yet.
    #[default]
    Start,
    /// A feed, descriptor, or package download is in progress.
    Fetch,
    /// Downloaded bytes are being verified or unpacked.
    Prepare,
    /// The installer owns the update or the application has stopped for it.
    Install,
    /// The installer is restarting the application.
    Restart,
}

/// Coarse failed stage sent beside the structured failure class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpdateFailedStage {
    /// Preparation had not reached its first named stage.
    Other,
    /// Feed acquisition or download.
    Download,
    /// Verification or unpacking.
    Prepare,
    /// Installer handoff or restart.
    Apply,
}

/// Next-launch update outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpdateRunOutcome {
    /// The application version changed after handoff.
    Success,
    /// The application did not complete or apply the update.
    Failed,
}

/// Sanitized next-launch update telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UpdateRunReport {
    /// Whether the version changed.
    pub outcome: UpdateRunOutcome,
    /// Last reached stage on failure.
    pub failed_stage: Option<UpdateFailedStage>,
    /// Structured reason on failure, absent on success.
    pub failure_class: Option<UpdateFailureClass>,
}

/// Step of a background update that an apply call may join.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackgroundUpdateStep {
    /// Feed or package acquisition is still running.
    Fetch,
    /// Bytes are downloaded and preparation is running.
    Prepare,
}

impl BackgroundUpdateStep {
    const fn progress(self) -> UpdateProgress {
        match self {
            Self::Fetch => UpdateProgress::Fetch,
            Self::Prepare => UpdateProgress::Prepare,
        }
    }
}

/// In-memory contract for packaged-update step recording.
#[derive(Debug, Default)]
pub struct PackagedUpdateTelemetry {
    background: Option<BackgroundUpdateStep>,
    stage: UpdateProgress,
    listening: bool,
    events: Vec<UpdateProgress>,
    failure: Option<UpdateFailureClass>,
}

impl PackagedUpdateTelemetry {
    /// Construct a recorder before any preparation starts.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Start or replace a background preparation at its initial step.
    pub fn begin_background_preparation(&mut self) {
        self.background = Some(BackgroundUpdateStep::Fetch);
    }

    /// Attach failure telemetry to an apply, immediately recording the current
    /// step when this apply joins a background preparation.
    pub fn begin_apply(&mut self) {
        self.stage = UpdateProgress::Start;
        self.events.clear();
        self.failure = None;
        self.listening = true;
        if let Some(step) = self.background {
            self.note(step.progress());
        }
    }

    /// Stop delivering later background steps to a completed apply.
    pub fn end_apply(&mut self) {
        self.listening = false;
    }

    /// Follow a background preparation through download and preparation.
    pub fn background_step(&mut self, step: BackgroundUpdateStep) {
        self.background = Some(step);
        if self.listening {
            self.note(step.progress());
        }
    }

    /// Mark a Windows download before its registered feed is read.
    pub fn windows_feed_or_download_started(&mut self) {
        self.note(UpdateProgress::Fetch);
    }

    /// Mark an ordinary download before the download operation starts.
    pub fn download_started(&mut self) {
        self.background_step(BackgroundUpdateStep::Fetch);
    }

    /// Mark downloaded bytes before verification or unpacking.
    pub fn download_finished(&mut self) {
        self.background_step(BackgroundUpdateStep::Prepare);
    }

    /// Mark an armed automatic staged Windows package as handed over.
    pub fn staged_windows_update_armed(&mut self, automatic: bool) {
        if automatic {
            self.note(UpdateProgress::Install);
        }
    }

    /// Mark a prepared replace-on-exit update as armed before teardown.
    pub fn prepared_update_armed(&mut self) {
        self.note(UpdateProgress::Install);
    }

    /// Record the installer step once teardown has stopped the application.
    pub fn application_stopped_for_installer(&mut self) {
        self.note(UpdateProgress::Install);
    }

    /// Record restart progress unless the installer handoff already occurred.
    pub fn restart_started(&mut self) {
        self.note(UpdateProgress::Restart);
    }

    /// Finish an active run with a closed failure class.
    pub fn fail(&mut self, class: UpdateFailureClass) {
        self.failure = Some(class);
        self.listening = false;
    }

    /// Steps emitted to the current apply, useful for an ordered metric sink.
    #[must_use]
    pub fn events(&self) -> &[UpdateProgress] {
        &self.events
    }

    /// Most recent durable stage.
    #[must_use]
    pub const fn stage(&self) -> UpdateProgress {
        self.stage
    }

    /// Report an unfinished run on the next launch. `recorded_stage` is false
    /// only for a legacy record created before durable stages existed.
    #[must_use]
    pub fn next_launch_report(
        &self,
        version_changed: bool,
        recorded_stage: bool,
    ) -> UpdateRunReport {
        if version_changed {
            return UpdateRunReport {
                outcome: UpdateRunOutcome::Success,
                failed_stage: None,
                failure_class: None,
            };
        }
        let failed_stage = if recorded_stage {
            failed_stage_for_progress(self.stage)
        } else {
            UpdateFailedStage::Apply
        };
        let failure_class = self.failure.unwrap_or(if !recorded_stage {
            UpdateFailureClass::Unknown
        } else if self.stage == UpdateProgress::Install {
            UpdateFailureClass::InstallNotApplied
        } else {
            UpdateFailureClass::ClosedBeforeInstall
        });
        UpdateRunReport {
            outcome: UpdateRunOutcome::Failed,
            failed_stage: Some(failed_stage),
            failure_class: Some(failure_class),
        }
    }

    fn note(&mut self, stage: UpdateProgress) {
        if !self.listening || self.stage == stage || self.stage == UpdateProgress::Install {
            return;
        }
        self.stage = stage;
        self.events.push(stage);
    }
}

fn failed_stage_for_progress(stage: UpdateProgress) -> UpdateFailedStage {
    match stage {
        UpdateProgress::Start => UpdateFailedStage::Other,
        UpdateProgress::Fetch => UpdateFailedStage::Download,
        UpdateProgress::Prepare => UpdateFailedStage::Prepare,
        UpdateProgress::Install | UpdateProgress::Restart => UpdateFailedStage::Apply,
    }
}

/// Resolve a preview or edit-diff grammar from a file name.
#[must_use]
pub fn preview_language(path: &str) -> &'static str {
    let base = path.rsplit(['/', '\\']).next().unwrap_or(path);
    if let Some((_, extension)) = base.rsplit_once('.')
        && let Some(language) = known_preview_extension(extension)
    {
        return language;
    }
    let env_prefix = base
        .get(..4)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(".env"));
    let env_boundary = base
        .get(4..)
        .and_then(|rest| rest.chars().next())
        .is_none_or(|character| !character.is_ascii_alphanumeric());
    if env_prefix && env_boundary {
        return "dotenv";
    }
    ""
}

fn known_preview_extension(extension: &str) -> Option<&'static str> {
    const EXTENSIONS: &[(&str, &str)] = &[
        ("env", "dotenv"),
        ("envrc", "bash"),
        ("json", "json"),
        ("markdown", "markdown"),
        ("md", "markdown"),
        ("mdx", "mdx"),
        ("py", "python"),
        ("rs", "rust"),
        ("text", "text"),
        ("ts", "typescript"),
        ("txt", "text"),
    ];
    EXTENSIONS.iter().find_map(|(candidate, language)| {
        extension
            .eq_ignore_ascii_case(candidate)
            .then_some(*language)
    })
}

/// Whether a preview soft-wraps long lines instead of scrolling sideways.
#[must_use]
pub fn preview_wraps_long_lines(language: &str) -> bool {
    matches!(language, "" | "dotenv" | "markdown" | "mdx" | "text")
}

/// Persisted display mode for the Pinned section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PinnedOrder {
    /// Keep the user's saved drag order.
    Manual,
    /// Temporarily follow recent conversation activity.
    RecentActivity,
}

/// Activity and owner information used to rank one pinned row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedActivityRow<'a> {
    /// Connection namespace, needed because session ids are not global.
    pub connection_id: &'a str,
    /// Session identifier inside the connection.
    pub session_id: &'a str,
    /// Parent session when this row is a branch.
    pub parent_session_id: Option<&'a str>,
    /// Last activity rank, including any current turn update.
    pub last_activity: u64,
}

/// Return pinned input indices in their display order. Manual mode preserves
/// the saved sequence; activity mode raises a conversation when any branch is
/// newest, without merging same-named sessions on different connections.
#[must_use]
pub fn order_pinned_activity(rows: &[PinnedActivityRow<'_>], order: PinnedOrder) -> Vec<usize> {
    let mut indices = (0..rows.len()).collect::<Vec<_>>();
    if order == PinnedOrder::Manual {
        return indices;
    }
    let mut activity = BTreeMap::<(&str, &str), u64>::new();
    for row in rows {
        activity
            .entry((row.connection_id, row.session_id))
            .and_modify(|current| *current = (*current).max(row.last_activity))
            .or_insert(row.last_activity);
        if let Some(parent) = row.parent_session_id {
            activity
                .entry((row.connection_id, parent))
                .and_modify(|current| *current = (*current).max(row.last_activity))
                .or_insert(row.last_activity);
        }
    }
    let rank = |index: usize| {
        rows.get(index).map_or(0, |row| {
            activity
                .get(&(row.connection_id, row.session_id))
                .copied()
                .unwrap_or(row.last_activity)
        })
    };
    indices.sort_by(|left, right| rank(*right).cmp(&rank(*left)).then_with(|| left.cmp(right)));
    indices
}

/// Remove inherited AppImage variables that otherwise force every terminal
/// command to run under the application's original argument zero.
#[must_use]
pub fn appimage_terminal_environment(
    environment: &BTreeMap<String, String>,
) -> BTreeMap<String, String> {
    let mut cleaned = environment.clone();
    if environment.contains_key("APPIMAGE") || environment.contains_key("APPDIR") {
        cleaned.remove("ARGV0");
        cleaned.remove("OWD");
    }
    cleaned
}

/// Scroll and drawing position retained for a diagram.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DiagramViewport {
    /// Horizontal drawing position.
    pub x: i64,
    /// Vertical drawing position.
    pub y: i64,
}

impl DiagramViewport {
    /// Construct an exact drawing position.
    #[must_use]
    pub const fn new(x: i64, y: i64) -> Self {
        Self { x, y }
    }
}

/// One completed drawing kept available synchronously on a later frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagramDrawing {
    code: String,
    theme: String,
    svg: String,
    viewport: DiagramViewport,
    sequence: u64,
}

impl DiagramDrawing {
    /// Source identity shared by every theme rendering.
    #[must_use]
    pub fn code(&self) -> &str {
        &self.code
    }

    /// Theme used for this completed rendering.
    #[must_use]
    pub fn theme(&self) -> &str {
        &self.theme
    }

    /// Finished drawing shown instead of temporarily returning to source.
    #[must_use]
    pub fn svg(&self) -> &str {
        &self.svg
    }

    /// Position saved with this diagram.
    #[must_use]
    pub const fn viewport(&self) -> DiagramViewport {
        self.viewport
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct DiagramKey {
    code: String,
    theme: String,
}

/// Error returned for a zero-capacity diagram cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiagramCacheCapacityError;

impl std::fmt::Display for DiagramCacheCapacityError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("diagram cache capacity must be at least one")
    }
}

impl std::error::Error for DiagramCacheCapacityError {}

/// Bounded completed-render cache with same-theme and latest-theme fallback.
#[derive(Debug)]
pub struct DiagramRenderCache {
    capacity: usize,
    entries: BTreeMap<DiagramKey, DiagramDrawing>,
    recency: VecDeque<DiagramKey>,
    next_sequence: u64,
}

impl DiagramRenderCache {
    /// Construct a bounded completed-drawing cache.
    pub fn new(capacity: usize) -> Result<Self, DiagramCacheCapacityError> {
        if capacity == 0 {
            return Err(DiagramCacheCapacityError);
        }
        Ok(Self {
            capacity,
            entries: BTreeMap::new(),
            recency: VecDeque::new(),
            next_sequence: 0,
        })
    }

    /// Find the exact theme drawing, or the newest completed drawing of the
    /// same source in another theme. Both avoid a source-frame height jump.
    #[must_use]
    pub fn peek(&self, code: &str, theme: &str) -> Option<&DiagramDrawing> {
        let exact = self.entries.get(&DiagramKey {
            code: code.to_owned(),
            theme: theme.to_owned(),
        });
        exact.or_else(|| {
            self.entries
                .values()
                .filter(|drawing| drawing.code == code)
                .max_by_key(|drawing| drawing.sequence)
        })
    }

    /// Complete one rendering, retaining its previous position by default.
    pub fn complete(&mut self, code: &str, theme: &str, svg: &str) {
        let key = DiagramKey {
            code: code.to_owned(),
            theme: theme.to_owned(),
        };
        let viewport = self
            .peek(code, theme)
            .map_or_else(DiagramViewport::default, DiagramDrawing::viewport);
        self.next_sequence = self.next_sequence.saturating_add(1);
        let drawing = DiagramDrawing {
            code: code.to_owned(),
            theme: theme.to_owned(),
            svg: svg.to_owned(),
            viewport,
            sequence: self.next_sequence,
        };
        self.entries.retain(|existing, _| existing.code != code);
        self.recency.retain(|current| current.code != code);
        self.recency.push_back(key.clone());
        self.entries.insert(key, drawing);
        while self.entries.len() > self.capacity {
            if let Some(oldest) = self.recency.pop_front() {
                self.entries.remove(&oldest);
            } else {
                break;
            }
        }
    }

    /// Save a changed drawing position across reopen and every later theme.
    pub fn save_viewport(&mut self, code: &str, viewport: DiagramViewport) {
        for drawing in self.entries.values_mut() {
            if drawing.code == code {
                drawing.viewport = viewport;
            }
        }
    }
}

/// Connection-and-profile owner of one backend skin.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct SkinOwner {
    connection_id: String,
    profile: String,
}

impl SkinOwner {
    /// Construct an owner key, retaining same-named profiles separately.
    #[must_use]
    pub fn new(connection_id: impl Into<String>, profile: impl Into<String>) -> Self {
        Self {
            connection_id: connection_id.into(),
            profile: profile.into(),
        }
    }

    /// Connection namespace.
    #[must_use]
    pub fn connection_id(&self) -> &str {
        &self.connection_id
    }

    /// Profile inside the connection.
    #[must_use]
    pub fn profile(&self) -> &str {
        &self.profile
    }
}

/// One genuine skin change targeted at its owner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkinChange {
    /// Profile and connection that changed.
    pub owner: SkinOwner,
    /// New skin name.
    pub name: String,
}

/// Launch-home baseline seeded from the same ready payload carried to clients.
#[derive(Debug)]
pub struct LaunchSkinBaseline {
    launch_owner: SkinOwner,
    launch_skin: Option<String>,
    profile_baselines: BTreeMap<SkinOwner, String>,
}

impl LaunchSkinBaseline {
    /// Construct a watcher baseline for one launch owner.
    #[must_use]
    pub fn new(launch_owner: SkinOwner) -> Self {
        Self {
            launch_owner,
            launch_skin: None,
            profile_baselines: BTreeMap::new(),
        }
    }

    /// Seed from a ready payload without broadcasting a first connection.
    pub fn observe_ready(&mut self, launch_skin: &str, profiles: &[(SkinOwner, String)]) {
        if self.launch_skin.is_none() {
            self.launch_skin = Some(launch_skin.to_owned());
        }
        for (owner, skin) in profiles {
            self.profile_baselines
                .entry(owner.clone())
                .or_insert_with(|| skin.clone());
        }
    }

    /// Start watching. An unchanged first tab is silent; a genuine switch
    /// between ready and watcher startup is emitted immediately.
    pub fn start_watcher(&mut self, current_launch_skin: &str) -> Option<SkinChange> {
        let changed = self
            .launch_skin
            .as_deref()
            .is_some_and(|previous| previous != current_launch_skin);
        self.launch_skin = Some(current_launch_skin.to_owned());
        changed.then(|| SkinChange {
            owner: self.launch_owner.clone(),
            name: current_launch_skin.to_owned(),
        })
    }

    /// Poll only genuine owner-qualified changes; first sightings seed quietly.
    pub fn poll(
        &mut self,
        current_launch_skin: &str,
        profiles: &[(SkinOwner, String)],
    ) -> Vec<SkinChange> {
        let mut changes = Vec::new();
        if let Some(change) = self.start_watcher(current_launch_skin) {
            changes.push(change);
        }
        for (owner, skin) in profiles {
            match self.profile_baselines.get_mut(owner) {
                Some(previous) if previous != skin => {
                    skin.clone_into(previous);
                    changes.push(SkinChange {
                        owner: owner.clone(),
                        name: skin.clone(),
                    });
                }
                Some(_) => {}
                None => {
                    self.profile_baselines.insert(owner.clone(), skin.clone());
                }
            }
        }
        changes
    }
}

/// Themes available in one interface, including its own stock choice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InterfaceThemeCatalog {
    /// Stock skin name for this interface.
    pub stock: String,
    /// Skin names this interface can paint.
    pub available: BTreeSet<String>,
}

impl InterfaceThemeCatalog {
    /// Construct an interface catalog, including the stock name automatically.
    #[must_use]
    pub fn new(stock: impl Into<String>, available: impl IntoIterator<Item = String>) -> Self {
        let stock = stock.into();
        let mut available = available.into_iter().collect::<BTreeSet<_>>();
        available.insert(stock.clone());
        Self { stock, available }
    }

    fn normalize<'a>(&'a self, candidate: &'a str) -> &'a str {
        if self.available.contains(candidate) {
            candidate
        } else {
            &self.stock
        }
    }
}

/// Desktop skin state keyed by connection and profile, with saved picks kept
/// separate from backend fallbacks.
#[derive(Debug)]
pub struct DesktopSkinParity {
    active_connection: String,
    focused_profile: String,
    backend: BTreeMap<SkinOwner, String>,
    global_pick: Option<String>,
    profile_picks: BTreeMap<String, String>,
}

impl DesktopSkinParity {
    /// Construct state for one focused connection and profile.
    #[must_use]
    pub fn new(active_connection: impl Into<String>, focused_profile: impl Into<String>) -> Self {
        Self {
            active_connection: active_connection.into(),
            focused_profile: focused_profile.into(),
            backend: BTreeMap::new(),
            global_pick: None,
            profile_picks: BTreeMap::new(),
        }
    }

    /// Record a ready baseline without painting or creating a user pick.
    pub fn seed_ready(&mut self, owner: SkinOwner, skin: &str) {
        self.backend.insert(owner, skin.to_owned());
    }

    /// Change focus without merging same-named profiles across connections.
    pub fn focus(&mut self, connection_id: &str, profile: &str) {
        connection_id.clone_into(&mut self.active_connection);
        profile.clone_into(&mut self.focused_profile);
    }

    /// Record a user choice and its ordinary global inheritance behavior.
    pub fn user_pick(&mut self, profile: &str, skin: &str, mirror: bool) {
        if profile != "default" {
            self.profile_picks
                .insert(profile.to_owned(), skin.to_owned());
        }
        if profile == "default" || mirror {
            self.profile_picks.remove("default");
            self.global_pick = Some(skin.to_owned());
        }
    }

    /// Apply a genuine gateway change only to its owner. Background changes
    /// never alter saved themes; a focused change replaces at most that
    /// profile's explicit pick and returns its repaint.
    pub fn gateway_skin_changed(
        &mut self,
        owner: SkinOwner,
        skin: &str,
        catalog: &InterfaceThemeCatalog,
    ) -> Option<SkinChange> {
        self.backend.insert(owner.clone(), skin.to_owned());
        let focused =
            owner.connection_id == self.active_connection && owner.profile == self.focused_profile;
        if !focused {
            return None;
        }
        if self.pick_over(&owner.profile, catalog).is_some() {
            self.profile_picks
                .insert(owner.profile.clone(), catalog.normalize(skin).to_owned());
        }
        Some(SkinChange {
            owner,
            name: skin.to_owned(),
        })
    }

    /// Resolve the effective skin for any owner without mutating preferences.
    #[must_use]
    pub fn effective_skin(&self, owner: &SkinOwner, catalog: &InterfaceThemeCatalog) -> String {
        if let Some(pick) = self.pick_over(&owner.profile, catalog) {
            return catalog.normalize(pick).to_owned();
        }
        if let Some(backend) = self.backend.get(owner) {
            return backend.clone();
        }
        self.saved_pick(&owner.profile).map_or_else(
            || catalog.stock.clone(),
            |saved| catalog.normalize(saved).to_owned(),
        )
    }

    /// Saved value for verification of background preference isolation.
    #[must_use]
    pub fn saved_theme(&self, profile: &str) -> Option<&str> {
        self.saved_pick(profile)
    }

    fn saved_pick(&self, profile: &str) -> Option<&str> {
        self.profile_picks
            .get(profile)
            .or(self.global_pick.as_ref())
            .map(String::as_str)
    }

    fn owns_pick(&self, profile: &str) -> bool {
        self.profile_picks.contains_key(profile)
            || (profile == "default" && self.global_pick.is_some())
    }

    fn pick_over<'a>(
        &'a self,
        profile: &str,
        catalog: &'a InterfaceThemeCatalog,
    ) -> Option<&'a str> {
        let saved = self.saved_pick(profile)?;
        if !catalog.available.contains(saved)
            || (saved == catalog.stock && !self.owns_pick(profile))
        {
            None
        } else {
            Some(saved)
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::assert_is_empty
)]
mod tests {
    use std::io::{Read, Seek, SeekFrom};
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Barrier, mpsc};
    use std::thread;

    use tempfile::{TempDir, tempdir};

    use super::*;

    fn canonical_tempdir() -> (TempDir, PathBuf) {
        let directory = tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap();
        (directory, root)
    }

    fn sorted_entry_names(root: &Path) -> Vec<String> {
        let mut names = fs::read_dir(root)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect::<Vec<_>>();
        names.sort_unstable();
        names
    }

    #[test]
    fn scoped_creation_has_one_owner_with_a_complete_record() {
        let (_directory, root) = canonical_tempdir();
        let lock = Arc::new(root.join("scope.lock"));
        let starters = 12;
        let barrier = Arc::new(Barrier::new(starters));
        let (sender, receiver) = mpsc::channel();
        let mut handles = Vec::new();
        for index in 0..starters {
            let lock = Arc::clone(&lock);
            let barrier = Arc::clone(&barrier);
            let sender = sender.clone();
            handles.push(thread::spawn(move || {
                barrier.wait();
                let record = ScopedLockRecord::new((index + 1) as u64, 100 + index as u64);
                sender
                    .send(acquire_scoped_lock(&lock, record, |_| true))
                    .unwrap();
            }));
        }
        drop(sender);
        for handle in handles {
            handle.join().unwrap();
        }
        let outcomes = receiver.iter().collect::<Vec<_>>();
        assert_eq!(
            outcomes
                .iter()
                .filter(|outcome| matches!(outcome, Ok(ScopedLockAcquisition::Acquired)))
                .count(),
            1
        );
        let bytes = fs::read(lock.as_path()).unwrap();
        let text = std::str::from_utf8(&bytes).unwrap();
        let record = ScopedLockRecord::parse(text).unwrap();
        assert!((1..=starters as u64).contains(&record.owner_id()));
        assert_eq!(record.started_at(), 99 + record.owner_id());
        assert_eq!(text, record.encode());
    }

    #[test]
    fn dead_owner_n_starters_leave_one_owner_without_sleeps() {
        let (_directory, root) = canonical_tempdir();
        let lock = Arc::new(root.join("token.lock"));
        fs::write(lock.as_path(), ScopedLockRecord::new(0, 1).encode()).unwrap();
        let starters = 16;
        let barrier = Arc::new(Barrier::new(starters));
        let (sender, receiver) = mpsc::channel();
        let mut handles = Vec::new();
        for index in 0..starters {
            let lock = Arc::clone(&lock);
            let barrier = Arc::clone(&barrier);
            let sender = sender.clone();
            handles.push(thread::spawn(move || {
                barrier.wait();
                let candidate = ScopedLockRecord::new((index + 1) as u64, 200 + index as u64);
                sender
                    .send(acquire_scoped_lock(&lock, candidate, |owner| {
                        owner.owner_id() != 0
                    }))
                    .unwrap();
            }));
        }
        drop(sender);
        for handle in handles {
            handle.join().unwrap();
        }
        let outcomes = receiver.iter().collect::<Vec<_>>();
        assert_eq!(outcomes.len(), starters);
        assert_eq!(
            outcomes
                .iter()
                .filter(|outcome| matches!(outcome, Ok(ScopedLockAcquisition::Acquired)))
                .count(),
            1
        );
        let winner = ScopedLockRecord::parse(&fs::read_to_string(lock.as_path()).unwrap()).unwrap();
        assert_ne!(winner.owner_id(), 0);
        assert_eq!(winner.started_at(), 199 + winner.owner_id());
    }

    #[test]
    fn kernel_takeover_contention_recovers_without_stale_guard_files() {
        let (_directory, root) = canonical_tempdir();
        let lock = root.join("guard.lock");
        let dead = ScopedLockRecord::new(0, 1);
        let candidate = ScopedLockRecord::new(7, 70);
        let stale_guard = root.join(".guard.lock.takeover");
        fs::write(&lock, dead.encode()).unwrap();
        let mut held_lock = OpenOptions::new().read(true).open(&lock).unwrap();
        held_lock.try_lock().unwrap();

        let outcome = acquire_scoped_lock(&lock, candidate, |owner| owner.owner_id() != 0).unwrap();
        assert_eq!(outcome, ScopedLockAcquisition::Contended);
        held_lock.seek(SeekFrom::Start(0)).unwrap();
        let mut held = String::new();
        held_lock.read_to_string(&mut held).unwrap();
        assert_eq!(held, dead.encode());
        assert!(!stale_guard.exists());
        assert_eq!(sorted_entry_names(&root), ["guard.lock"]);

        drop(held_lock);
        let recovered =
            acquire_scoped_lock(&lock, candidate, |owner| owner.owner_id() != 0).unwrap();
        assert_eq!(recovered, ScopedLockAcquisition::Acquired);
        assert_eq!(fs::read_to_string(&lock).unwrap(), candidate.encode());
        assert!(!stale_guard.exists());
        assert_eq!(sorted_entry_names(&root), ["guard.lock"]);
    }

    #[test]
    fn lock_contention_classification_is_platform_specific() {
        let sharing_violation = io::Error::from_raw_os_error(32);
        let lock_violation = io::Error::from_raw_os_error(33);
        let access_denied = io::Error::from_raw_os_error(5);
        let custom = io::Error::from(io::ErrorKind::InvalidData);

        #[cfg(windows)]
        {
            assert!(is_windows_lock_contention(&sharing_violation));
            assert!(is_windows_lock_contention(&lock_violation));
        }
        #[cfg(not(windows))]
        {
            assert!(!is_windows_lock_contention(&sharing_violation));
            assert!(!is_windows_lock_contention(&lock_violation));
        }
        assert!(!is_windows_lock_contention(&access_denied));
        assert!(!is_windows_lock_contention(&custom));
    }

    #[cfg(windows)]
    #[test]
    fn a_held_windows_lock_is_reported_as_contention() {
        let (_directory, root) = canonical_tempdir();
        let lock = root.join("held-windows.lock");
        fs::write(&lock, ScopedLockRecord::new(0, 1).encode()).unwrap();
        let held = OpenOptions::new().read(true).open(&lock).unwrap();
        held.try_lock().unwrap();

        assert!(matches!(
            read_scoped_lock(&lock).unwrap(),
            ScopedLockRead::Contended
        ));

        drop(held);
        assert!(matches!(
            read_scoped_lock(&lock).unwrap(),
            ScopedLockRead::Present(_)
        ));
    }

    #[cfg(windows)]
    #[test]
    fn a_second_windows_lock_writer_is_refused_until_the_first_is_released() {
        let (_directory, root) = canonical_tempdir();
        let lock = root.join("exclusive.lock");
        fs::write(&lock, ScopedLockRecord::new(0, 1).encode()).unwrap();
        let writer = open_windows_lock_writer(&lock).unwrap();

        assert!(is_windows_lock_contention(
            &open_windows_lock_writer(&lock).unwrap_err()
        ));
        assert!(windows_lock_path_still_names_held_file(&lock).unwrap());
        assert!(matches!(
            read_scoped_lock(&lock).unwrap(),
            ScopedLockRead::Present(_)
        ));

        drop(writer);
        assert!(!windows_lock_path_still_names_held_file(&lock).unwrap());
    }

    #[test]
    fn reused_owner_id_with_a_different_start_time_allows_takeover() {
        let (_directory, root) = canonical_tempdir();
        let lock = root.join("pid-reuse.lock");
        let stale = ScopedLockRecord::new(42, 100);
        let candidate = ScopedLockRecord::new(43, 200);
        fs::write(&lock, stale.encode()).unwrap();

        let outcome = acquire_scoped_lock(&lock, candidate, |record| {
            record.owner_id() == 42 && record.started_at() == 999
        })
        .unwrap();
        assert_eq!(outcome, ScopedLockAcquisition::Acquired);
        assert_eq!(fs::read_to_string(&lock).unwrap(), candidate.encode());
    }

    #[test]
    fn a_lock_read_as_absent_is_never_deleted() {
        let (_directory, root) = canonical_tempdir();
        let lock = root.join("rival.lock");
        let rival = ScopedLockRecord::new(77, 700);
        let first_read = AtomicBool::new(true);
        let outcome = acquire_scoped_lock_with_hook(
            &lock,
            ScopedLockRecord::new(8, 80),
            |owner| owner.owner_id() == 77,
            |path| {
                if first_read.swap(false, Ordering::Relaxed) {
                    fs::write(path, rival.encode()).unwrap();
                }
            },
        )
        .unwrap();
        assert_eq!(outcome, ScopedLockAcquisition::Occupied(rival));
        assert_eq!(fs::read_to_string(&lock).unwrap(), rival.encode());
    }

    #[test]
    fn takeover_revalidates_bytes_before_removing_the_old_record() {
        let (_directory, root) = canonical_tempdir();
        let lock = root.join("revalidated.lock");
        let dead = ScopedLockRecord::new(0, 1);
        let rival = ScopedLockRecord::new(9, 90);
        fs::write(&lock, dead.encode()).unwrap();
        let first_read = AtomicBool::new(true);
        let outcome = acquire_scoped_lock_with_hook(
            &lock,
            ScopedLockRecord::new(10, 100),
            |owner| owner.owner_id() != 0,
            |path| {
                if first_read.swap(false, Ordering::Relaxed) {
                    fs::write(path, rival.encode()).unwrap();
                }
            },
        )
        .unwrap();
        assert_eq!(outcome, ScopedLockAcquisition::Occupied(rival));
        assert_eq!(fs::read_to_string(&lock).unwrap(), rival.encode());
    }

    #[test]
    fn takeover_revalidates_liveness_before_removing_the_old_record() {
        let (_directory, root) = canonical_tempdir();
        let lock = root.join("revalidated-liveness.lock");
        let revived = ScopedLockRecord::new(5, 50);
        fs::write(&lock, revived.encode()).unwrap();
        let mut probes = 0;
        let outcome = acquire_scoped_lock(&lock, ScopedLockRecord::new(6, 60), |record| {
            if record.owner_id() == revived.owner_id() {
                probes += 1;
                probes > 1
            } else {
                false
            }
        })
        .unwrap();
        assert_eq!(outcome, ScopedLockAcquisition::Occupied(revived));
        assert_eq!(probes, 3);
        assert_eq!(fs::read_to_string(&lock).unwrap(), revived.encode());
    }

    #[test]
    fn telegram_estimates_survive_expansion_at_the_display_boundary() {
        let rows = (0..45)
            .map(|index| format!("| Route {index} | ~25 | ~40 | ~55 |"))
            .collect::<Vec<_>>()
            .join("\n");
        let content = format!(
            "| Route | Morning minutes | Midday minutes | Evening minutes |\n|---|---|---|---|\n{rows}"
        );
        let unexpanded = content
            .replace('|', "\\|")
            .replace('-', "\\-")
            .replace('~', "\\~");
        let display_units = telegram_utf16_len(&telegram_display_text(&unexpanded));

        let exact = fit_telegram_table_frame(&content, &unexpanded, "plain", display_units);
        assert_eq!(exact, unexpanded);
        assert!(telegram_utf16_len(&exact) > display_units);

        let expanded = format!("{unexpanded}\n{unexpanded}");
        let limited = fit_telegram_table_frame(&content, &expanded, &unexpanded, display_units);
        assert_eq!(limited, unexpanded);
        assert_eq!(limited.matches('~').count(), 3 * 45);
    }

    #[test]
    fn telegram_does_not_compact_non_tables_or_fits_code_and_link_estimates() {
        let expanded = "\\- item with a [link](https://example.invalid/a-long-target)";
        assert_eq!(
            fit_telegram_table_frame("- item", expanded, "compact", 1),
            expanded
        );
        let content = "| A | B |\n|---|---|\n| `x` | [link](https://example.invalid) |";
        let formatted = "| A | B |\n| `x` | [link](https://example.invalid) |";
        assert_eq!(
            telegram_display_text("`~_* |[name](target)`"),
            "~_* |[name](target)"
        );
        let estimate = telegram_utf16_len(&telegram_display_text(formatted));
        assert!(telegram_utf16_len(formatted) > estimate);
        assert_eq!(
            fit_telegram_table_frame(content, formatted, "compact", estimate),
            formatted
        );
    }

    #[test]
    fn chunked_utf8_matches_whole_decode_at_every_one_two_three_split() {
        let expected = "ASCII 仓库 🦀 café Ελληνικά";
        let bytes = expected.as_bytes();
        for first in 0..=bytes.len() {
            for second in first..=bytes.len() {
                let mut decoder = Utf8ChunkDecoder::new();
                let mut actual = decoder.push(&bytes[..first]);
                actual.push_str(&decoder.push(&bytes[first..second]));
                actual.push_str(&decoder.push(&bytes[second..]));
                actual.push_str(&decoder.finish());
                assert_eq!(actual, expected, "splits {first} and {second}");
            }
        }
        for width in 1..=3 {
            let mut decoder = Utf8ChunkDecoder::new();
            let mut actual = String::new();
            for chunk in bytes.chunks(width) {
                actual.push_str(&decoder.push(chunk));
            }
            actual.push_str(&decoder.finish());
            assert_eq!(actual, expected);
            assert!(!actual.contains('\u{fffd}'));
        }
    }

    #[test]
    fn chunked_utf8_replaces_only_invalid_bytes_or_an_incomplete_eof_tail() {
        let cases: &[(&[u8], &str)] = &[
            (b"valid \xf0\x9f", "valid \u{fffd}"),
            (b"\xf0(\x8c(", "\u{fffd}(\u{fffd}("),
            (b"\xe2\x82\xac\xff", "€\u{fffd}"),
            (b"\x80", "\u{fffd}"),
        ];
        for (bytes, expected) in cases {
            let mut decoder = Utf8ChunkDecoder::new();
            let mut actual = String::new();
            for byte in *bytes {
                actual.push_str(&decoder.push(std::slice::from_ref(byte)));
            }
            assert_eq!(actual + &decoder.finish(), *expected);
        }
    }

    #[test]
    fn chunked_utf8_decodes_64_kib_of_invalid_bytes_in_one_pass() {
        let invalid = vec![0xff; 64 * 1024];
        let expected = "\u{fffd}".repeat(invalid.len());
        let mut decoder = Utf8ChunkDecoder::new();
        assert_eq!(decoder.push(&invalid), expected);
        assert!(decoder.pending.is_empty());
        assert!(decoder.finish().is_empty());
    }

    #[test]
    fn screen_titles_are_printable_ascii_and_other_titles_keep_unicode() {
        let title = "✓ résumé · done";
        assert_eq!(
            terminal_title_text(title, Some("xterm-256color"), None),
            title
        );
        for (term, sty) in [(Some("screen-256color"), None), (None, Some("42.pts"))] {
            let rendered = terminal_title_text("⏳ ⚠ \u{1b}[1mwait\u{1b}[0m ✓ …", term, sty);
            assert_eq!(rendered, "* ! wait + ...");
            assert!(rendered.bytes().all(|byte| (0x20..=0x7e).contains(&byte)));
        }
    }

    #[test]
    fn ordinary_titles_strip_dcs_c1_csi_and_embedded_controls() {
        let title = "before\u{1b}P1;2|untrusted\u{1b}\\middle\u{9b}31mred\u{9b}0m\u{7}after";
        assert_eq!(
            terminal_title_text(title, Some("xterm-256color"), None),
            "beforemiddleredafter"
        );
        let strings = "\u{1b}Xhidden\u{1b}\\\u{1b}^hidden\u{1b}\\\u{1b}_hidden\u{1b}\\ok";
        assert_eq!(terminal_title_text(strings, None, None), "ok");
    }

    #[test]
    fn home_shortening_requires_a_component_boundary() {
        assert_eq!(
            short_status_path("/home/alice-work", Some("/home/alice"), 80),
            "/home/alice-work"
        );
        assert_eq!(
            short_status_path("/home/alice", Some("/home/alice/"), 80),
            "~"
        );
        assert_eq!(
            short_status_path("/home/alice/project", Some("/home/alice"), 80),
            "~/project"
        );
        assert_eq!(
            short_status_path("C:\\Users\\alice-work", Some("C:\\Users\\alice"), 80),
            "C:\\Users\\alice-work"
        );
        assert_eq!(short_status_path("abcdef", None, 4), "\u{2026}def");
        assert_eq!(short_status_path("abc", None, 0), "");
    }

    #[test]
    fn sqlite_primary_result_codes_control_search_propagation() {
        assert_eq!(
            propagate_session_search(Ok(Vec::<String>::new())).unwrap(),
            SessionSearchOutcome::Matches(Vec::<String>::new())
        );
        assert_eq!(
            propagate_session_search::<Vec<String>>(Err(SessionSearchError::new(SQLITE_ERROR)))
                .unwrap(),
            SessionSearchOutcome::QueryRejected
        );
        for code in [
            SQLITE_BUSY,
            SQLITE_BUSY | (17 << 8),
            SQLITE_LOCKED,
            SQLITE_CORRUPT,
            SQLITE_IOERR,
            SQLITE_FULL,
        ] {
            let error = propagate_session_search::<Vec<String>>(Err(SessionSearchError::new(code)))
                .unwrap_err();
            assert_eq!(error.result_code(), code);
            assert!(error.store_unreadable());
        }
        let query_that_mentions_busy = SessionSearchError::new(SQLITE_ERROR);
        assert!(!query_that_mentions_busy.store_unreadable());
    }

    #[test]
    fn update_failures_use_structure_not_error_prose() {
        assert_eq!(
            classify_update_failure(Some(UpdateFailureClass::ReadOnlyLocation), Some("ENOSPC")),
            UpdateFailureClass::ReadOnlyLocation
        );
        assert_eq!(
            classify_update_failure(None, Some("ENOSPC")).as_str(),
            "disk_full"
        );
        assert_eq!(
            classify_update_failure(None, Some("EACCES")).as_str(),
            "permission_denied"
        );
        assert_eq!(
            classify_update_failure(None, None),
            UpdateFailureClass::Unknown
        );
        assert_eq!(
            classify_store_update_failure(Some("CANCELED")),
            UpdateFailureClass::Canceled
        );
        assert_eq!(
            classify_store_update_failure(Some("OTHER_ERROR")),
            UpdateFailureClass::StoreRefused
        );
    }

    #[test]
    fn package_pause_distinguishes_null_missing_and_unpaused_gateways() {
        let running = |package, gateways, remaining| PackagePauseReport {
            package,
            all_exited: Some(false),
            marker_unavailable: false,
            gateways,
            remaining_process_ids: remaining,
        };
        assert_eq!(
            classify_package_pause(&running(PackagePauseField::Identified, vec![], vec![41])),
            Some(UpdateFailureClass::BackgroundWorkRunning)
        );
        assert_eq!(
            classify_package_pause(&running(PackagePauseField::ExplicitNull, vec![], vec![])),
            Some(UpdateFailureClass::GatewayPauseFailed)
        );
        assert_eq!(
            classify_package_pause(&running(PackagePauseField::Missing, vec![], vec![])),
            Some(UpdateFailureClass::BackgroundWorkRunning)
        );
        assert_eq!(
            classify_package_pause(&running(
                PackagePauseField::Identified,
                vec![GatewayPause {
                    process_id: 7,
                    paused: false,
                }],
                vec![7],
            )),
            Some(UpdateFailureClass::GatewayPauseFailed)
        );
        assert_eq!(
            classify_package_pause(&running(
                PackagePauseField::Identified,
                vec![
                    GatewayPause {
                        process_id: 7,
                        paused: true,
                    },
                    GatewayPause {
                        process_id: 8,
                        paused: false,
                    },
                ],
                vec![7],
            )),
            Some(UpdateFailureClass::BackgroundWorkRunning)
        );
        assert_eq!(
            classify_package_pause(&PackagePauseReport {
                package: PackagePauseField::Identified,
                marker_unavailable: true,
                ..PackagePauseReport::default()
            }),
            Some(UpdateFailureClass::GatewayPauseFailed)
        );
        assert_eq!(
            classify_package_pause(&PackagePauseReport {
                package: PackagePauseField::Identified,
                all_exited: Some(true),
                ..PackagePauseReport::default()
            }),
            None
        );
    }

    #[test]
    fn windows_marks_fetch_before_feed_and_staged_handoff_once_armed() {
        let mut telemetry = PackagedUpdateTelemetry::new();
        telemetry.begin_apply();
        telemetry.windows_feed_or_download_started();
        assert_eq!(telemetry.events(), &[UpdateProgress::Fetch]);
        telemetry.staged_windows_update_armed(false);
        assert_eq!(telemetry.events(), &[UpdateProgress::Fetch]);
        telemetry.staged_windows_update_armed(true);
        telemetry.application_stopped_for_installer();
        telemetry.restart_started();
        assert_eq!(
            telemetry.events(),
            &[UpdateProgress::Fetch, UpdateProgress::Install]
        );
        assert_eq!(
            telemetry.next_launch_report(false, true),
            UpdateRunReport {
                outcome: UpdateRunOutcome::Failed,
                failed_stage: Some(UpdateFailedStage::Apply),
                failure_class: Some(UpdateFailureClass::InstallNotApplied),
            }
        );
        assert_eq!(
            telemetry.next_launch_report(true, true).outcome,
            UpdateRunOutcome::Success
        );
        assert_eq!(telemetry.next_launch_report(true, true).failure_class, None);
    }

    #[test]
    fn apply_follows_joined_download_and_prepare_but_not_after_it_ends() {
        let mut telemetry = PackagedUpdateTelemetry::new();
        telemetry.begin_background_preparation();
        telemetry.download_started();
        telemetry.begin_apply();
        assert_eq!(telemetry.events(), &[UpdateProgress::Fetch]);
        telemetry.download_finished();
        assert_eq!(
            telemetry.events(),
            &[UpdateProgress::Fetch, UpdateProgress::Prepare]
        );
        telemetry.application_stopped_for_installer();
        telemetry.end_apply();
        telemetry.begin_background_preparation();
        telemetry.download_finished();
        assert_eq!(
            telemetry.events(),
            &[
                UpdateProgress::Fetch,
                UpdateProgress::Prepare,
                UpdateProgress::Install
            ]
        );
        assert_eq!(
            telemetry.next_launch_report(false, true).failure_class,
            Some(UpdateFailureClass::InstallNotApplied)
        );

        let mut joined_unpack = PackagedUpdateTelemetry::new();
        joined_unpack.begin_background_preparation();
        joined_unpack.download_finished();
        joined_unpack.begin_apply();
        assert_eq!(joined_unpack.events(), &[UpdateProgress::Prepare]);
        joined_unpack.prepared_update_armed();
        joined_unpack.application_stopped_for_installer();
        assert_eq!(
            joined_unpack.events(),
            &[UpdateProgress::Prepare, UpdateProgress::Install]
        );
    }

    #[test]
    fn installer_step_requires_stopping_and_legacy_records_keep_unknown() {
        let mut telemetry = PackagedUpdateTelemetry::new();
        telemetry.begin_apply();
        telemetry.download_started();
        telemetry.download_finished();
        telemetry.restart_started();
        assert_eq!(
            telemetry.next_launch_report(false, true),
            UpdateRunReport {
                outcome: UpdateRunOutcome::Failed,
                failed_stage: Some(UpdateFailedStage::Apply),
                failure_class: Some(UpdateFailureClass::ClosedBeforeInstall),
            }
        );
        telemetry.application_stopped_for_installer();
        telemetry.restart_started();
        assert_eq!(telemetry.stage(), UpdateProgress::Install);
        assert_eq!(
            telemetry.next_launch_report(false, true).failure_class,
            Some(UpdateFailureClass::InstallNotApplied)
        );
        assert_eq!(
            telemetry.next_launch_report(false, false),
            UpdateRunReport {
                outcome: UpdateRunOutcome::Failed,
                failed_stage: Some(UpdateFailedStage::Apply),
                failure_class: Some(UpdateFailureClass::Unknown),
            }
        );
        telemetry.fail(UpdateFailureClass::GatewayPauseFailed);
        assert_eq!(
            telemetry.next_launch_report(false, true).failure_class,
            Some(UpdateFailureClass::GatewayPauseFailed)
        );
        assert_eq!(
            UpdateFailureClass::GatewayPauseFailed.as_str(),
            "gateway_pause_failed"
        );
        assert_ne!(
            UpdateFailureClass::GatewayPauseFailed.as_str(),
            UpdateFailureClass::BackgroundWorkRunning.as_str()
        );
    }

    #[test]
    fn preview_dotenv_and_csh_names_match_and_wrap_correctly() {
        let cases = [
            (".env", "dotenv"),
            ("/repo/.env.local", "dotenv"),
            ("C:\\app\\.env.production", "dotenv"),
            (".env-sample", "dotenv"),
            ("config/production.env", "dotenv"),
            (".envrc", "bash"),
            (".env.json", "json"),
            (".environment", ""),
            (".envoy", ""),
            ("notes.local", ""),
            ("bin/csh", ""),
            ("script.CSH", ""),
            ("src/app.ts", "typescript"),
        ];
        for (path, expected) in cases {
            assert_eq!(preview_language(path), expected, "{path}");
        }
        assert!(preview_wraps_long_lines(preview_language(".env.example")));
        assert!(preview_wraps_long_lines(preview_language("notes.txt")));
        assert!(!preview_wraps_long_lines(preview_language("app.ts")));
    }

    #[test]
    fn pinned_activity_is_owner_qualified_and_manual_order_is_preserved() {
        let rows = [
            PinnedActivityRow {
                connection_id: "local",
                session_id: "parent",
                parent_session_id: None,
                last_activity: 100,
            },
            PinnedActivityRow {
                connection_id: "local",
                session_id: "other",
                parent_session_id: None,
                last_activity: 200,
            },
            PinnedActivityRow {
                connection_id: "local",
                session_id: "branch",
                parent_session_id: Some("parent"),
                last_activity: 300,
            },
            PinnedActivityRow {
                connection_id: "remote",
                session_id: "parent",
                parent_session_id: None,
                last_activity: 50,
            },
        ];
        assert_eq!(
            order_pinned_activity(&rows, PinnedOrder::Manual),
            Vec::<usize>::from_iter(0..rows.len())
        );
        let ordered = order_pinned_activity(&rows, PinnedOrder::RecentActivity);
        assert_eq!(ordered, vec![0, 2, 1, 3]);
        assert_eq!(rows[ordered[3]].connection_id, "remote");
        assert_eq!(rows[ordered[3]].last_activity, 50);
    }

    #[test]
    fn appimage_terminals_do_not_inherit_argument_zero_or_old_working_directory() {
        let environment = BTreeMap::from([
            ("APPIMAGE".to_owned(), "/opt/suite.AppImage".to_owned()),
            ("ARGV0".to_owned(), "./suite.AppImage".to_owned()),
            ("OWD".to_owned(), "/home/person".to_owned()),
            ("EDITOR".to_owned(), "editor".to_owned()),
        ]);
        let cleaned = appimage_terminal_environment(&environment);
        assert!(!cleaned.contains_key("ARGV0"));
        assert!(!cleaned.contains_key("OWD"));
        assert_eq!(cleaned.get("EDITOR").map(String::as_str), Some("editor"));
        let outside = BTreeMap::from([("ARGV0".to_owned(), "ordinary".to_owned())]);
        assert_eq!(appimage_terminal_environment(&outside), outside);
    }

    #[test]
    fn diagrams_reopen_immediately_and_hold_position_through_theme_changes() {
        let mut cache = DiagramRenderCache::new(4).unwrap();
        cache.complete("flowchart", "light", "light-svg");
        cache.save_viewport("flowchart", DiagramViewport::new(12, 40));
        let reopened = cache.peek("flowchart", "light").unwrap();
        assert_eq!(reopened.svg(), "light-svg");
        assert_eq!(reopened.viewport(), DiagramViewport::new(12, 40));

        let during_closed_theme_change = cache.peek("flowchart", "dark").unwrap();
        assert_eq!(during_closed_theme_change.svg(), "light-svg");
        cache.complete("flowchart", "dark", "dark-svg");
        let repainted = cache.peek("flowchart", "dark").unwrap();
        assert_eq!(repainted.svg(), "dark-svg");
        assert_eq!(repainted.viewport(), DiagramViewport::new(12, 40));
        cache.save_viewport("flowchart", DiagramViewport::new(22, 60));
        cache.complete("flowchart", "light", "light-new");
        assert_eq!(
            cache.peek("flowchart", "light").unwrap().viewport(),
            DiagramViewport::new(22, 60)
        );
        assert_eq!(cache.peek("flowchart", "dark").unwrap().svg(), "light-new");
        assert!(DiagramRenderCache::new(0).is_err());
    }

    #[test]
    fn diagram_cache_is_bounded_and_does_not_guess_another_sources_drawing() {
        let mut cache = DiagramRenderCache::new(1).unwrap();
        cache.complete("first", "light", "one");
        cache.complete("second", "light", "two");
        assert!(cache.peek("first", "light").is_none());
        assert!(cache.peek("first", "dark").is_none());
        assert_eq!(cache.peek("second", "dark").unwrap().svg(), "two");
    }

    #[test]
    fn launch_skin_baseline_comes_from_ready_and_first_tabs_are_silent() {
        let launch = SkinOwner::new("local", "default");
        let work = SkinOwner::new("local", "work");
        let mut baseline = LaunchSkinBaseline::new(launch.clone());
        baseline.observe_ready("classic", &[(work.clone(), "forest".to_owned())]);
        assert_eq!(baseline.start_watcher("classic"), None);
        assert!(
            baseline
                .poll("classic", &[(work.clone(), "forest".to_owned())])
                .is_empty()
        );

        baseline.observe_ready("portal", &[]);
        let change = baseline.start_watcher("slate").unwrap();
        assert_eq!(change.owner, launch);
        assert_eq!(change.name, "slate");
        let changes = baseline.poll("slate", &[(work.clone(), "midnight".to_owned())]);
        assert_eq!(changes.len(), 1);
        assert_eq!(changes[0].owner, work);
        assert_eq!(changes[0].name, "midnight");
    }

    #[test]
    fn ready_to_watcher_switch_is_not_lost_and_first_profile_scope_cannot_hide_it() {
        let launch = SkinOwner::new("local", "default");
        let mut baseline = LaunchSkinBaseline::new(launch.clone());
        baseline.observe_ready("classic", &[]);
        let change = baseline.start_watcher("slate").unwrap();
        assert_eq!(
            change,
            SkinChange {
                owner: launch,
                name: "slate".to_owned(),
            }
        );
    }

    #[test]
    fn gateway_changes_stay_with_their_profile_across_tabs_and_connections() {
        let catalog = InterfaceThemeCatalog::new(
            "classic-stock",
            ["forest", "slate", "classic-stock"].map(str::to_owned),
        );
        let default = SkinOwner::new("local", "default");
        let work = SkinOwner::new("local", "work");
        let namesake = SkinOwner::new("remote", "work");
        let mut state = DesktopSkinParity::new("local", "default");
        state.user_pick("default", "classic-stock", true);
        state.seed_ready(default.clone(), "classic-stock");
        state.seed_ready(work.clone(), "forest");
        state.seed_ready(namesake.clone(), "slate");

        assert_eq!(
            state.gateway_skin_changed(namesake, "midnight", &catalog),
            None
        );
        assert_eq!(state.saved_theme("work"), Some("classic-stock"));
        assert_eq!(state.effective_skin(&work, &catalog), "forest");
        assert!(
            state
                .gateway_skin_changed(work.clone(), "slate", &catalog)
                .is_none()
        );
        assert_eq!(state.saved_theme("work"), Some("classic-stock"));
        state.focus("local", "work");
        assert_eq!(state.effective_skin(&work, &catalog), "slate");
        state.focus("local", "default");
        assert_eq!(state.effective_skin(&default, &catalog), "classic-stock");
    }

    #[test]
    fn focused_skin_change_replaces_only_that_profiles_saved_pick() {
        let catalog = InterfaceThemeCatalog::new(
            "classic-stock",
            ["evergreen", "slate", "classic-stock"].map(str::to_owned),
        );
        let default = SkinOwner::new("local", "default");
        let work = SkinOwner::new("local", "work");
        let mut state = DesktopSkinParity::new("local", "default");
        state.user_pick("default", "evergreen", true);
        let repaint = state
            .gateway_skin_changed(default.clone(), "slate", &catalog)
            .unwrap();
        assert_eq!(repaint.name, "slate");
        assert_eq!(state.effective_skin(&default, &catalog), "slate");
        assert_eq!(state.effective_skin(&work, &catalog), "evergreen");
        assert_eq!(state.saved_theme("work"), Some("evergreen"));
    }

    #[test]
    fn global_user_pick_clears_a_focused_default_gateway_skin() {
        let catalog = InterfaceThemeCatalog::new(
            "classic-stock",
            ["evergreen", "forest", "slate", "classic-stock"].map(str::to_owned),
        );
        let default = SkinOwner::new("local", "default");
        let mut state = DesktopSkinParity::new("local", "default");
        state.user_pick("default", "evergreen", true);
        state
            .gateway_skin_changed(default.clone(), "slate", &catalog)
            .unwrap();
        assert_eq!(state.effective_skin(&default, &catalog), "slate");

        state.user_pick("default", "forest", true);
        assert_eq!(state.saved_theme("default"), Some("forest"));
        assert_eq!(state.effective_skin(&default, &catalog), "forest");
    }

    #[test]
    fn inherited_stock_from_either_interface_does_not_hide_a_profile_skin() {
        let classic = InterfaceThemeCatalog::new(
            "classic-stock",
            ["forest", "classic-stock"].map(str::to_owned),
        );
        let default = SkinOwner::new("local", "default");
        let work = SkinOwner::new("local", "work");
        let mut state = DesktopSkinParity::new("local", "default");
        state.user_pick("default", "other-interface-stock", true);
        state.seed_ready(work.clone(), "forest");
        assert_eq!(state.effective_skin(&default, &classic), "classic-stock");
        assert_eq!(state.effective_skin(&work, &classic), "forest");

        state.user_pick("work", "other-interface-stock", true);
        state.focus("local", "work");
        assert_eq!(state.effective_skin(&work, &classic), "forest");
    }
}
