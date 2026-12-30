//! Security parity for MCP sign-in bindings, session-derived file names, spilled tool
//! results, and bounded media caching.
//!
//! The helpers in this module keep untrusted identifiers from escaping the directory
//! chosen by their caller, bind saved OAuth metadata to the MCP server URL it was
//! discovered from, write exports, rescued transcripts, and OAuth private state
//! without following planted symbolic links, make spill files private without
//! breaking container readers, and refuse oversized media before allocating its
//! decoded copy.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use url::{Host, Url};
use uuid::Uuid;

/// Maximum number of characters copied into a readable generated file-name stem.
pub const MAX_SAFE_SESSION_COMPONENT_CHARS: usize = 96;

/// Maximum number of UTF-8 bytes copied into a generated file-name stem.
pub const MAX_GENERATED_READABLE_BYTES: usize = 177;

/// Maximum number of UTF-8 bytes an identifier may use verbatim as a file name.
///
/// With the longest derived ending (`.jsonl`, a `~` plus a 12-character digest,
/// or a 60-character export title) the composed name stays within the 255-byte
/// `NAME_MAX` of Linux and macOS.
pub const MAX_PLAIN_SESSION_ID_BYTES: usize = 200;

/// Maximum length in bytes of a composed export file name.
pub const MAX_EXPORT_FILE_NAME_BYTES: usize = 255;

/// Number of hexadecimal digest characters appended to a generated name.
pub const GENERATED_NAME_HASH_CHARS: usize = 12;

/// Maximum number of characters copied into a readable spill-file stem.
pub const MAX_SPILL_FILENAME_STEM_CHARS: usize = 120;

/// Owner-only mode used for host-visible spill files on Unix.
pub const OWNER_ONLY_SPILL_MODE: u32 = 0o600;

/// Mode requested when a Docker spill file is created; the process umask stays
/// authoritative, so a `077` umask still yields an owner-only file.
pub const CONTAINER_READABLE_SPILL_MODE: u32 = 0o666;

/// Maximum decoded size of an inline generated image.
pub const MAX_INLINE_IMAGE_BYTES: usize = 100 * 1024 * 1024;

/// Maximum decoded size of an inline or downloaded generated video.
pub const MAX_VIDEO_BYTES: usize = 200 * 1024 * 1024;

/// The base64 engine matching Python's default `base64.b64decode`: padding is
/// optional, noncanonical trailing bits are accepted, and non-alphabet input
/// characters are removed before decoding.
fn lenient_base64_engine() -> &'static GeneralPurpose {
    static ENGINE: OnceLock<GeneralPurpose> = OnceLock::new();
    ENGINE.get_or_init(|| {
        GeneralPurpose::new(
            &base64::alphabet::STANDARD,
            GeneralPurposeConfig::new()
                .with_decode_allow_trailing_bits(true)
                .with_decode_padding_mode(DecodePaddingMode::Indifferent),
        )
    })
}

/// Keep only the standard base64 alphabet and padding, as Python's
/// `binascii.a2b_base64` discards every other character (whitespace included).
fn lenient_base64_payload(b64_data: &str) -> String {
    b64_data
        .chars()
        .filter(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '+' | '/' | '=')
        })
        .collect()
}

fn is_python_word_character(character: char) -> bool {
    // Python's `\w` is `str.isalnum()` plus the underscore: no combining marks
    // and no join controls, unlike a Unicode-aware regex `\w`.
    character.is_alphanumeric() || character == '_'
}

/// Whether an identifier is case-stable on a case-insensitive file system.
fn is_case_stable_identifier(session_id: &str) -> bool {
    session_id.to_lowercase() == session_id
}

/// Whether an identifier already contains a generated-name marker (`~` plus a
/// hex digest), matched without letter case.
fn generated_marker(session_id: &str) -> bool {
    session_id
        .as_bytes()
        .windows(GENERATED_NAME_HASH_CHARS + 1)
        .any(|window| window[0] == b'~' && window[1..].iter().all(u8::is_ascii_hexdigit))
}

fn short_digest(input: &[u8]) -> String {
    hex::encode(Sha256::digest(input))
        .chars()
        .take(GENERATED_NAME_HASH_CHARS)
        .collect()
}

fn generated_name(session_id: &str) -> String {
    let sanitized: String = session_id
        .chars()
        .map(|character| {
            if is_python_word_character(character) || character == '-' {
                character
            } else {
                '_'
            }
        })
        .collect();
    let mut readable: String = sanitized
        .trim_matches(|character| matches!(character, '.' | '_'))
        .chars()
        .take(MAX_SAFE_SESSION_COMPONENT_CHARS)
        .collect();
    if readable.len() > MAX_GENERATED_READABLE_BYTES {
        let mut end = MAX_GENERATED_READABLE_BYTES;
        while end > 0 && !readable.is_char_boundary(end) {
            end = end.saturating_sub(1);
        }
        readable.truncate(end);
    }
    if readable.is_empty() {
        readable.push_str("session");
    }
    format!("{readable}~{}", short_digest(session_id.as_bytes()))
}

fn is_plain_session_component(session_id: &str) -> bool {
    !session_id.is_empty()
        && session_id.is_ascii()
        && session_id.chars().count() <= MAX_SAFE_SESSION_COMPONENT_CHARS
        && session_id.len() <= MAX_PLAIN_SESSION_ID_BYTES
        && session_id
            .chars()
            .all(|character| is_python_word_character(character) || character == '-')
        // `A` and `a` name one file on case-insensitive hosts, so only a
        // case-stable ASCII identifier is used verbatim.
        && is_case_stable_identifier(session_id)
}

/// Return a path-safe component for a possibly untrusted session identifier.
///
/// A component that consists only of ASCII word characters or `-`, with at
/// most 96 characters and 200 bytes, and that keeps its spelling under
/// case folding, is returned unchanged. Everything else (including any
/// non-ASCII identifier that could normalize or case-fold together on macOS
/// or Windows) gets a readable sanitized prefix, a `~`, and a SHA-256 prefix
/// so distinct identifiers cannot collide.
#[must_use]
pub fn safe_session_filename_component(session_id: &str) -> String {
    if is_plain_session_component(session_id) {
        session_id.to_owned()
    } else {
        generated_name(session_id)
    }
}

/// Return a session file stem for the host platform.
#[must_use]
pub fn session_file_stem(session_id: &str) -> String {
    session_file_stem_for(session_id, cfg!(windows))
}

/// Return a session file stem for an explicitly selected path platform.
///
/// On Windows a colon starts an alternate data stream, and both slash kinds are
/// separators. On Unix only `/` is a separator. A value that already contains a
/// generated marker is never used verbatim, so a generated name cannot be the
/// identifier of another session. A verbatim stem must also be ASCII, bounded
/// to [`MAX_PLAIN_SESSION_ID_BYTES`] UTF-8 bytes, and keep its spelling under
/// case folding, so no derived file name can exceed `NAME_MAX`, let `A` and `a`
/// share one file on a case-insensitive host, or let two identifiers that a
/// file system normalizes or case-folds together (one accented letter written
/// precomposed versus decomposed, or the two spellings of Greek sigma) share
/// one transcript, trace, or export file.
#[must_use]
pub fn session_file_stem_for(session_id: &str, windows: bool) -> String {
    let has_separator = if windows {
        session_id
            .chars()
            .any(|character| matches!(character, '/' | '\\' | ':'))
    } else {
        session_id.contains('/')
    };
    // Only ASCII is used verbatim: macOS normalization-insensitive volumes fold
    // precomposed and decomposed accents together, and Windows and macOS
    // case-insensitive lookups fold sigma and other Unicode case pairs
    // together, so any non-ASCII spelling gets the hashed stem.
    let plain = !has_separator
        && session_id.is_ascii()
        && !session_id.contains('\0')
        && session_id.len() <= MAX_PLAIN_SESSION_ID_BYTES
        && !generated_marker(session_id)
        && is_case_stable_identifier(session_id);
    if plain {
        session_id.to_owned()
    } else {
        generated_name(session_id)
    }
}

/// Whether an identifier already contains a generated-name marker.
#[must_use]
pub fn is_generated_session_name(session_id: &str) -> bool {
    generated_marker(session_id)
}

/// Error raised while deriving, validating, or writing a session file.
#[derive(Debug)]
pub enum SessionFileError {
    /// Filesystem operation failed.
    Io(io::Error),
    /// Export format was not one of `md` or `qmd`.
    InvalidFormat(String),
    /// A name did not remain a single file-name component.
    InvalidFileName,
}

impl fmt::Display for SessionFileError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "session file I/O failed: {error}"),
            Self::InvalidFormat(format) => {
                write!(formatter, "unsupported session export format: {format}")
            }
            Self::InvalidFileName => {
                formatter.write_str("session file name is not one safe path component")
            }
        }
    }
}

impl std::error::Error for SessionFileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::InvalidFormat(_) | Self::InvalidFileName => None,
        }
    }
}

impl From<io::Error> for SessionFileError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

fn validate_export_format(format: &str) -> Result<(), SessionFileError> {
    if matches!(format, "md" | "qmd") {
        Ok(())
    } else {
        Err(SessionFileError::InvalidFormat(format.to_owned()))
    }
}

fn title_slug(title: &str) -> String {
    let mut slug = String::new();
    let mut separator_pending = false;
    for character in title.chars() {
        if character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '-') {
            if separator_pending && !slug.is_empty() {
                slug.push('-');
            }
            separator_pending = false;
            slug.push(character.to_ascii_lowercase());
        } else {
            separator_pending = true;
        }
    }
    let slug = slug
        .trim_matches(|character| matches!(character, '.' | '-' | '_'))
        .chars()
        .take(60)
        .collect::<String>();
    if slug.is_empty() {
        "session".to_owned()
    } else {
        slug
    }
}

fn checked_output_path(output_dir: &Path, file_name: &str) -> Result<PathBuf, SessionFileError> {
    if file_name.is_empty() || Path::new(file_name).file_name() != Some(OsStr::new(file_name)) {
        return Err(SessionFileError::InvalidFileName);
    }
    Ok(output_dir.join(file_name))
}

/// Return a Markdown or QMD export file name for the host platform.
pub fn safe_session_filename(
    session_id: &str,
    title: &str,
    format: &str,
) -> Result<String, SessionFileError> {
    safe_session_filename_for(session_id, title, format, cfg!(windows))
}

/// Return a Markdown or QMD export file name for an explicitly selected platform.
///
/// A very long identifier composed with a long title can exceed the 255-byte
/// `NAME_MAX`; such a name falls back to the identifier's generated stem, which
/// is byte-bounded, so the composed name always fits one file-system entry.
pub fn safe_session_filename_for(
    session_id: &str,
    title: &str,
    format: &str,
    windows: bool,
) -> Result<String, SessionFileError> {
    validate_export_format(format)?;
    let slug = title_slug(title);
    let composed = format!(
        "{}-{}.{format}",
        session_file_stem_for(session_id, windows),
        slug
    );
    if composed.len() <= MAX_EXPORT_FILE_NAME_BYTES {
        return Ok(composed);
    }
    Ok(format!("{}-{}.{format}", generated_name(session_id), slug))
}

/// Return the path an export writes inside the caller's chosen output directory.
pub fn session_export_path(
    output_dir: &Path,
    session_id: &str,
    title: &str,
    format: &str,
) -> Result<PathBuf, SessionFileError> {
    session_export_path_for(output_dir, session_id, title, format, cfg!(windows))
}

/// Return an export path for an explicitly selected platform.
pub fn session_export_path_for(
    output_dir: &Path,
    session_id: &str,
    title: &str,
    format: &str,
    windows: bool,
) -> Result<PathBuf, SessionFileError> {
    let file_name = safe_session_filename_for(session_id, title, format, windows)?;
    checked_output_path(output_dir, &file_name)
}

/// Match only Apple's verified SIP-sealed root aliases.
///
/// This is the pure, cross-platform half of the exemption in
/// [`ensure_directory_walk`] so the exact-match policy can be unit tested on
/// every host OS. Only the exact root names qualify: a symlink nested under
/// those roots is still a real symlink component.
#[cfg(unix)]
#[must_use]
fn macos_sip_root_alias_is_verified(ancestor: &Path, target: Option<&Path>) -> bool {
    let Some(target) = target.and_then(Path::to_str) else {
        return false;
    };
    matches!(
        (ancestor.to_str(), target),
        (Some("/var"), "private/var" | "/private/var")
            | (Some("/tmp"), "private/tmp" | "/private/tmp")
            | (Some("/etc"), "private/etc" | "/private/etc")
    )
}

/// Walk a directory's components, refusing symlinked or parent-directory
/// components (the verified macOS SIP root aliases excepted) and creating
/// missing components owner-only when `private` is set.
///
/// This replaces a plain `create_dir_all`, which follows symlinked directories
/// and would let a planted symlink redirect writes made into the directory.
#[cfg(unix)]
fn ensure_directory_walk(directory: &Path, private: bool) -> io::Result<()> {
    use std::os::unix::fs::DirBuilderExt;
    use std::path::Component;

    let mut checked = PathBuf::new();
    for component in directory.components() {
        if matches!(component, Component::ParentDir) {
            return Err(io::Error::other(
                "directory must not contain a parent-directory component",
            ));
        }
        checked.push(component.as_os_str());
        match fs::symlink_metadata(&checked) {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                let target = fs::read_link(&checked).ok();
                if !macos_sip_root_alias_is_verified(&checked, target.as_deref()) {
                    return Err(io::Error::other(format!(
                        "refusing to use symlinked directory component {}",
                        checked.display()
                    )));
                }
            }
            Ok(metadata) if metadata.is_dir() => {}
            Ok(_) => {
                return Err(io::Error::other(format!(
                    "directory component {} is not a directory",
                    checked.display()
                )));
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                let mut builder = fs::DirBuilder::new();
                builder.recursive(false);
                if private {
                    builder.mode(0o700);
                }
                builder.create(&checked)?;
            }
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

/// Prepare an export directory the caller chose: created like `create_dir_all`
/// when missing, but never reached through a symlinked component.
#[cfg(unix)]
fn ensure_export_directory(directory: &Path) -> io::Result<()> {
    ensure_directory_walk(directory, false)
}

/// Prepare an export directory on a platform without the Unix walk.
#[cfg(not(unix))]
fn ensure_export_directory(directory: &Path) -> io::Result<()> {
    fs::create_dir_all(directory)
}

/// Prepare a directory that receives rescued transcripts or OAuth private
/// state: missing components are created owner-only and symlinked components
/// are refused.
#[cfg(unix)]
fn ensure_private_directory(directory: &Path) -> io::Result<()> {
    ensure_directory_walk(directory, true)
}

/// Prepare a private directory on a platform without the Unix walk.
#[cfg(not(unix))]
fn ensure_private_directory(directory: &Path) -> io::Result<()> {
    fs::create_dir_all(directory)
}

/// Create or truncate an export file without following a symbolic link at the
/// final component; a planted symlink is refused instead of followed.
#[cfg(unix)]
fn open_export_file(path: &Path, body: &str) -> io::Result<()> {
    use rustix::fs::{Mode, OFlags};

    let mut file = match rustix::fs::open(
        path,
        OFlags::WRONLY | OFlags::CREATE | OFlags::TRUNC | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::from_raw_mode(0o666),
    ) {
        Ok(descriptor) => File::from(descriptor),
        Err(error) => return Err(io::Error::from(error)),
    };
    file.write_all(body.as_bytes())
}

/// Create or truncate an export file on a platform without `O_NOFOLLOW`.
#[cfg(not(unix))]
fn open_export_file(path: &Path, body: &str) -> io::Result<()> {
    fs::write(path, body)
}

/// Write a Markdown or QMD export inside the caller's chosen output directory.
pub fn write_session_export(
    output_dir: &Path,
    session_id: &str,
    title: &str,
    format: &str,
    body: &str,
) -> Result<PathBuf, SessionFileError> {
    let path = session_export_path(output_dir, session_id, title, format)?;
    ensure_export_directory(output_dir)?;
    open_export_file(&path, body)?;
    Ok(path)
}

/// Return the trace export file name for the host platform.
#[must_use]
pub fn trace_export_filename(session_id: &str) -> String {
    trace_export_filename_for(session_id, cfg!(windows))
}

/// Return the trace export file name for an explicitly selected platform.
#[must_use]
pub fn trace_export_filename_for(session_id: &str, windows: bool) -> String {
    format!("{}.trace.jsonl", session_file_stem_for(session_id, windows))
}

/// Return a trace export path confined to the caller's chosen output directory.
pub fn trace_export_path(output_dir: &Path, session_id: &str) -> Result<PathBuf, SessionFileError> {
    trace_export_path_for(output_dir, session_id, cfg!(windows))
}

/// Return a trace export path for an explicitly selected platform.
pub fn trace_export_path_for(
    output_dir: &Path,
    session_id: &str,
    windows: bool,
) -> Result<PathBuf, SessionFileError> {
    checked_output_path(output_dir, &trace_export_filename_for(session_id, windows))
}

/// Write a trace export inside the caller's chosen output directory.
pub fn write_trace_export(
    output_dir: &Path,
    session_id: &str,
    body: &str,
) -> Result<PathBuf, SessionFileError> {
    let path = trace_export_path(output_dir, session_id)?;
    ensure_export_directory(output_dir)?;
    open_export_file(&path, body)?;
    Ok(path)
}

/// Return the repository-relative path used for a trace upload.
#[must_use]
pub fn trace_upload_path(session_id: &str) -> String {
    trace_upload_path_for(session_id, cfg!(windows))
}

/// Return a repository-relative trace upload path for an explicitly selected platform.
///
/// The result always has exactly the `sessions/` folder followed by one file name.
#[must_use]
pub fn trace_upload_path_for(session_id: &str, windows: bool) -> String {
    format!(
        "sessions/{}.jsonl",
        session_file_stem_for(session_id, windows)
    )
}

/// Return the rescued transcript path for the host platform, or `None` for an empty ID.
#[must_use]
pub fn rescued_transcript_path(directory: &Path, session_id: &str) -> Option<PathBuf> {
    rescued_transcript_path_for(directory, session_id, cfg!(windows))
}

/// Return a rescued transcript path for an explicitly selected platform.
#[must_use]
pub fn rescued_transcript_path_for(
    directory: &Path,
    session_id: &str,
    windows: bool,
) -> Option<PathBuf> {
    let session_id = session_id.trim();
    if session_id.is_empty() {
        return None;
    }
    Some(directory.join(format!(
        "{}.jsonl",
        session_file_stem_for(session_id, windows)
    )))
}

/// Append rescued messages to a JSONL file inside the caller's sessions directory.
///
/// The returned path always has the caller's directory as its parent. `None`
/// means the identifier or message list was empty.
pub fn divert_session_transcript_jsonl(
    session_id: &str,
    messages: &[Value],
    directory: &Path,
) -> io::Result<Option<PathBuf>> {
    divert_session_transcript_jsonl_for(session_id, messages, directory, cfg!(windows))
}

/// Append rescued messages for an explicitly selected platform.
///
/// The sessions directory is created owner-only when missing and is never
/// reached through a symlinked component; the transcript itself is opened
/// without following a symbolic link at its final component.
pub fn divert_session_transcript_jsonl_for(
    session_id: &str,
    messages: &[Value],
    directory: &Path,
    windows: bool,
) -> io::Result<Option<PathBuf>> {
    let Some(path) = rescued_transcript_path_for(directory, session_id, windows) else {
        return Ok(None);
    };
    if messages.is_empty() {
        return Ok(None);
    }
    ensure_private_directory(directory)?;
    let mut file = open_rescue_append(&path)?;
    for message in messages.iter().filter(|message| !message.is_null()) {
        let line = serde_json::to_string(message).map_err(io::Error::other)?;
        file.write_all(line.as_bytes())?;
        file.write_all(b"\n")?;
    }
    Ok(Some(path))
}

/// Open (or create) a rescued transcript for appending without following a
/// symbolic link at the final component.
#[cfg(unix)]
fn open_rescue_append(path: &Path) -> io::Result<File> {
    use rustix::fs::{Mode, OFlags};

    match rustix::fs::open(
        path,
        OFlags::WRONLY | OFlags::CREATE | OFlags::APPEND | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::from_raw_mode(0o600),
    ) {
        Ok(descriptor) => Ok(File::from(descriptor)),
        Err(error) => Err(io::Error::from(error)),
    }
}

/// Open (or create) a rescued transcript for appending on a platform without
/// `O_NOFOLLOW`.
#[cfg(not(unix))]
fn open_rescue_append(path: &Path) -> io::Result<File> {
    OpenOptions::new().create(true).append(true).open(path)
}

/// Return every artifact name a session can own for an explicitly selected platform.
#[must_use]
pub fn session_artifact_names_for(session_id: &str, windows: bool) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    names.insert(session_file_stem_for(session_id, windows));
    names.insert(safe_session_filename_component(session_id));
    names
}

/// Return every artifact name a session can own for the host platform.
#[must_use]
pub fn session_artifact_names(session_id: &str) -> BTreeSet<String> {
    session_artifact_names_for(session_id, cfg!(windows))
}

fn fixed_artifact_name(file_name: &str, names: &BTreeSet<String>) -> bool {
    names.iter().any(|owned| {
        file_name == format!("{owned}.json")
            || file_name == format!("{owned}.jsonl")
            || file_name == format!("session_{owned}.json")
    })
}

fn digit_run(group: &str) -> bool {
    !group.is_empty() && group.bytes().all(|byte| byte.is_ascii_digit())
}

/// Whether a trailing dump suffix has exactly a shape the request-dump writer
/// produces: its `%Y%m%d_%H%M%S` timestamp with an optional microsecond group,
/// or the single numeric index of its fallback name.
///
/// Any other all-digit tail belongs to the identifier of a different session:
/// session `a_0` writes `request_dump_a_0_20261230_120000_123456.json`, which
/// leaves `0_20261230_120000_123456` after the `a_` prefix of session `a`, and
/// two numeric groups are neither a timestamp nor a fallback index.
fn writer_dump_suffix(suffix: &str) -> bool {
    let groups = suffix.split('_').collect::<Vec<&str>>();
    match groups.as_slice() {
        [index] => digit_run(index),
        [date, clock] => date.len() == 8 && digit_run(date) && clock.len() == 6 && digit_run(clock),
        [date, clock, micros] => {
            date.len() == 8
                && digit_run(date)
                && clock.len() == 6
                && digit_run(clock)
                && micros.len() == 6
                && digit_run(micros)
        }
        _ => false,
    }
}

fn request_dump_artifact_name(file_name: &str, names: &BTreeSet<String>) -> bool {
    let Some(body) = file_name
        .strip_prefix("request_dump_")
        .and_then(|name| name.strip_suffix(".json"))
    else {
        return false;
    };
    // The stem must be the complete identifier, so removing session `a` never
    // matches `request_dump_a_b_0.json` or session `a_0`'s
    // `request_dump_a_0_20261230_120000_123456.json`: safe identifiers
    // themselves contain underscores, and what follows the identifier must be
    // exactly the writer's timestamp or fallback index.
    names.iter().any(|owned| {
        body.strip_prefix(owned.as_str())
            .and_then(|rest| rest.strip_prefix('_'))
            .is_some_and(writer_dump_suffix)
    })
}

/// Remove every known artifact of the given sessions, returning the number removed.
///
/// The directory is listed once for the whole batch. Request dumps are matched by
/// complete identifier plus exactly one writer suffix (its timestamp or its
/// numeric fallback index), never by glob syntax.
pub fn remove_session_files<I, S>(directory: &Path, session_ids: I) -> usize
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let ids = session_ids
        .into_iter()
        .map(|id| id.as_ref().to_owned())
        .collect::<Vec<String>>();
    remove_session_files_for(directory, &ids, cfg!(windows))
}

/// Remove every known artifact for an explicitly selected platform.
pub fn remove_session_files_for(directory: &Path, ids: &[String], windows: bool) -> usize {
    let names = ids
        .iter()
        .flat_map(|id| session_artifact_names_for(id, windows))
        .collect::<BTreeSet<String>>();
    if names.is_empty() {
        return 0;
    }
    let Ok(listing) = fs::read_dir(directory) else {
        return 0;
    };
    let mut removed = 0;
    for entry in listing.flatten() {
        let Ok(file_name) = entry.file_name().into_string() else {
            continue;
        };
        if !fixed_artifact_name(&file_name, &names)
            && !request_dump_artifact_name(&file_name, &names)
        {
            continue;
        }
        if fs::remove_file(entry.path()).is_ok() {
            removed += 1;
        }
    }
    removed
}

/// Cached authorization-server metadata, including Hermes binding records.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CachedOAuthMetadata {
    /// Authorization-server issuer.
    #[serde(default)]
    pub issuer: String,
    /// Authorization endpoint published by the server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authorization_endpoint: Option<String>,
    /// Token endpoint published by the server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_endpoint: Option<String>,
    /// Dynamic client-registration endpoint published by the server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registration_endpoint: Option<String>,
    /// Protected-resource metadata server that selected this document.
    ///
    /// `None` means the document does not record whether a server selected it
    /// (saved with `known=false`, the key is omitted). `Some(None)` records a
    /// known sign-in whose server selected nothing (`hermes_server: null`).
    // The nested option is the `known` distinction itself: outer absent versus
    // inner absent is exactly what upstream persists differently.
    #[allow(clippy::option_option)]
    // Serialization is the derived one. `skip_serializing_if` omits the key when
    // the knowledge is unknown, and a known sign-in without a server serializes
    // the inner `None` as JSON `null`, which is what the custom serializer wrote.
    #[serde(
        default,
        rename = "hermes_server",
        deserialize_with = "deserialize_recorded_server",
        skip_serializing_if = "Option::is_none"
    )]
    pub metadata_server: Option<Option<String>>,
    /// MCP server URL this document was discovered from.
    #[serde(
        default,
        rename = "hermes_resource",
        skip_serializing_if = "Option::is_none"
    )]
    pub resource: Option<String>,
    /// Additional authorization-server metadata fields kept verbatim.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl CachedOAuthMetadata {
    /// Build metadata with an issuer and no optional endpoints.
    #[must_use]
    pub fn new(issuer: impl Into<String>) -> Self {
        Self {
            issuer: issuer.into(),
            ..Self::default()
        }
    }
}

/// Deserialize `hermes_server`: an absent key stays absent via `default`, a
/// present key yields `Some(...)` even when its value is JSON `null`.
// The nested option is the `known` distinction the saved document expresses, so
// the field can only be filled by a deserializer that produces all three states.
#[allow(clippy::option_option)]
fn deserialize_recorded_server<'de, D>(deserializer: D) -> Result<Option<Option<String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Option::<String>::deserialize(deserializer).map(Some)
}

/// Saved OAuth sign-in security metadata.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredOAuthSignIn {
    /// Scopes the authorization server reported for the saved grant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    /// Authorization-server issuer that granted the sign-in.
    #[serde(
        default,
        rename = "hermes_issuer",
        skip_serializing_if = "Option::is_none"
    )]
    pub issuer: Option<String>,
    /// MCP server URL the sign-in was granted for.
    #[serde(
        default,
        rename = "hermes_resource",
        skip_serializing_if = "Option::is_none"
    )]
    pub resource: Option<String>,
    /// Other saved sign-in fields, preserved verbatim when a URL is adopted.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl StoredOAuthSignIn {
    /// Build a saved sign-in with a reported scope.
    #[must_use]
    pub fn new(scope: impl Into<String>) -> Self {
        Self {
            scope: Some(scope.into()),
            ..Self::default()
        }
    }
}

/// Normalize an MCP server URL for binding comparisons.
///
/// Scheme and host are lowercased, default ports are omitted, and trailing path
/// slashes are removed. Query strings and fragments remain significant. Malformed
/// values and non-HTTP schemes are returned trimmed, matching the fail-closed
/// treatment of legacy records.
#[must_use]
pub fn server_resource_key(raw: Option<&str>) -> Option<String> {
    let raw = raw?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let Ok(parsed) = Url::parse(trimmed) else {
        return Some(trimmed.to_owned());
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return Some(trimmed.to_owned());
    }
    let Some(host) = parsed.host() else {
        return Some(trimmed.to_owned());
    };
    let mut authority = String::new();
    if !parsed.username().is_empty() || parsed.password().is_some() {
        authority.push_str(parsed.username());
        if let Some(password) = parsed.password() {
            authority.push(':');
            authority.push_str(password);
        }
        authority.push('@');
    }
    match host {
        Host::Ipv6(address) => {
            authority.push('[');
            authority.push_str(&address.to_string());
            authority.push(']');
        }
        Host::Ipv4(address) => authority.push_str(&address.to_string()),
        Host::Domain(domain) => authority.push_str(domain),
    }
    let default_port = if parsed.scheme() == "http" { 80 } else { 443 };
    if let Some(port) = parsed.port().filter(|port| *port != default_port) {
        authority.push(':');
        authority.push_str(&port.to_string());
    }
    let mut normalized = format!("{}://{authority}", parsed.scheme());
    normalized.push_str(parsed.path().trim_end_matches('/'));
    if let Some(query) = parsed.query() {
        normalized.push('?');
        normalized.push_str(query);
    }
    if let Some(fragment) = parsed.fragment() {
        normalized.push('#');
        normalized.push_str(fragment);
    }
    Some(normalized)
}

/// Whether a recorded MCP server URL is usable for the requested URL.
///
/// A missing record is a legacy value that adopts the first URL it is used with.
#[must_use]
pub fn bound_to_server_url(stored: Option<&str>, current: Option<&str>) -> bool {
    let Some(current) = server_resource_key(current) else {
        return true;
    };
    server_resource_key(stored).is_none_or(|stored| stored == current)
}

/// Return the resource that owns a metadata document.
///
/// A document saved before metadata records existed belongs to the saved sign-in
/// beside it, so the sign-in record is the fallback.
#[must_use]
pub fn metadata_resource(recorded: Option<&str>, fallback: Option<&str>) -> Option<String> {
    server_resource_key(recorded).or_else(|| server_resource_key(fallback))
}

fn safe_storage_component(raw: &str) -> String {
    let sanitized = raw
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.') {
                character
            } else {
                '_'
            }
        })
        .take(MAX_SAFE_SESSION_COMPONENT_CHARS)
        .collect::<String>();
    let readable = sanitized.trim_matches(|character| matches!(character, '.' | '_'));
    let changed = readable != raw
        || raw.is_empty()
        || matches!(raw, "." | "..")
        || raw.chars().count() > MAX_SAFE_SESSION_COMPONENT_CHARS;
    if changed {
        let mut stem = if readable.is_empty() {
            "server".to_owned()
        } else {
            readable.to_owned()
        };
        stem.push('~');
        stem.push_str(&short_digest(raw.as_bytes()));
        stem
    } else {
        raw.to_owned()
    }
}

#[cfg(unix)]
fn open_private_file(path: &Path) -> io::Result<File> {
    use rustix::fs::{Mode, OFlags};

    match rustix::fs::open(
        path,
        OFlags::WRONLY | OFlags::CREATE | OFlags::TRUNC | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::from_raw_mode(0o600),
    ) {
        Ok(descriptor) => Ok(File::from(descriptor)),
        Err(error) => Err(io::Error::from(error)),
    }
}

#[cfg(not(unix))]
fn open_private_file(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
}

fn write_private_json<T>(path: &Path, value: &T) -> io::Result<()>
where
    T: Serialize + ?Sized,
{
    if let Some(parent) = path.parent() {
        ensure_private_directory(parent)?;
    }
    let bytes = serde_json::to_vec_pretty(value).map_err(io::Error::other)?;
    let mut file = open_private_file(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        // Tighten through the pinned handle: re-resolving the path could chmod
        // a file a planted symlink points at instead.
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    file.write_all(&bytes)?;
    file.flush()
}

fn read_json<T>(path: &Path) -> io::Result<Option<T>>
where
    T: DeserializeOwned,
{
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    match serde_json::from_slice(&bytes) {
        Ok(value) => Ok(Some(value)),
        Err(_) => Ok(None),
    }
}

/// On-disk OAuth security state for one MCP server name.
///
/// The sign-in file and cached metadata are keyed by server name, which survives a
/// URL edit. Both carry the normalized server URL that owns them so a name moved
/// to another URL cannot reuse the previous server's metadata.
#[derive(Debug, Clone)]
pub struct OAuthSignInStorage {
    token_path: PathBuf,
    metadata_path: PathBuf,
    requested_resource: Option<String>,
}

impl OAuthSignInStorage {
    /// Build storage under `home/mcp-tokens` for a server name and optional URL.
    #[must_use]
    pub fn new(home: &Path, server_name: &str, server_url: Option<&str>) -> Self {
        let component = safe_storage_component(server_name);
        let directory = home.join("mcp-tokens");
        Self {
            token_path: directory.join(format!("{component}.json")),
            metadata_path: directory.join(format!("{component}.meta.json")),
            requested_resource: server_resource_key(server_url),
        }
    }

    /// Path of the saved sign-in record.
    #[must_use]
    pub fn token_path(&self) -> &Path {
        &self.token_path
    }

    /// Path of the cached authorization-server metadata.
    #[must_use]
    pub fn metadata_path(&self) -> &Path {
        &self.metadata_path
    }

    /// Normalized MCP server URL requested for this storage handle.
    #[must_use]
    pub fn requested_resource(&self) -> Option<&str> {
        self.requested_resource.as_deref()
    }

    fn read_sign_in(&self) -> io::Result<Option<StoredOAuthSignIn>> {
        read_json(&self.token_path)
    }

    fn read_metadata(&self) -> io::Result<Option<CachedOAuthMetadata>> {
        read_json(&self.metadata_path)
    }

    /// The saved sign-in, treating an unreadable token file as absent.
    // The `io::Result` shape keeps the callers' error path: a strict read can
    // replace this one without touching them, and today every failure is absent.
    #[allow(clippy::unnecessary_wraps)]
    fn read_sign_in_lossy(&self) -> io::Result<Option<StoredOAuthSignIn>> {
        Ok(self.read_sign_in().ok().flatten())
    }

    /// The cached metadata, treating an unreadable cache as absent: it is
    /// replaceable by re-discovery, so it must not block a valid stored grant.
    // Kept fallible for the same reason as the sign-in reader above.
    #[allow(clippy::unnecessary_wraps)]
    fn read_metadata_lossy(&self) -> io::Result<Option<CachedOAuthMetadata>> {
        Ok(self.read_metadata().ok().flatten())
    }

    /// The server URL a metadata document belongs to, reading the token file's
    /// record only when the document lacks its own.
    fn metadata_owning_resource(
        &self,
        metadata: &CachedOAuthMetadata,
    ) -> io::Result<Option<String>> {
        if let Some(recorded) = server_resource_key(metadata.resource.as_deref()) {
            return Ok(Some(recorded));
        }
        let sign_in = self.read_sign_in_lossy()?;
        Ok(metadata_resource(
            None,
            sign_in.as_ref().and_then(|saved| saved.resource.as_deref()),
        ))
    }

    /// Save a sign-in, stamping it with the requested server URL.
    pub fn save_sign_in(&self, sign_in: &StoredOAuthSignIn) -> io::Result<()> {
        let mut saved = sign_in.clone();
        if let Some(resource) = &self.requested_resource {
            saved.resource = Some(resource.clone());
        }
        write_private_json(&self.token_path, &saved)
    }

    /// Load a sign-in only when it belongs to this storage handle's server URL.
    ///
    /// A legacy record without a URL adopts the first URL it is used with.
    pub fn load_sign_in(&self) -> io::Result<Option<StoredOAuthSignIn>> {
        let Some(mut sign_in) = self.read_sign_in()? else {
            return Ok(None);
        };
        let Some(requested) = self.requested_resource.as_deref() else {
            return Ok(Some(sign_in));
        };
        if !bound_to_server_url(sign_in.resource.as_deref(), Some(requested)) {
            return Ok(None);
        }
        if sign_in.resource.is_none() {
            sign_in.resource = Some(requested.to_owned());
            self.save_sign_in(&sign_in)?;
        }
        Ok(Some(sign_in))
    }

    /// Save discovered metadata, stamping its owning server URL and optional PRM server.
    ///
    /// `known=true` keeps the knowledge even without a server (`hermes_server`
    /// persists as `null`); `known=false` leaves the record out entirely.
    pub fn save_metadata(
        &self,
        metadata: &CachedOAuthMetadata,
        prm_server: Option<&str>,
        known: bool,
    ) -> io::Result<()> {
        let mut saved = metadata.clone();
        saved.metadata_server = if known {
            Some(
                prm_server
                    .map(str::trim)
                    .filter(|server| !server.is_empty())
                    .map(ToOwned::to_owned),
            )
        } else {
            None
        };
        if let Some(resource) = &self.requested_resource {
            saved.resource = Some(resource.clone());
        }
        write_private_json(&self.metadata_path, &saved)
    }

    /// Load cached metadata only when it was discovered for this server URL.
    ///
    /// Metadata lacking its own record falls back to the saved sign-in's record,
    /// and the token file is read only for that fallback. An unreadable metadata
    /// cache reads as absent.
    pub fn load_metadata(&self) -> io::Result<Option<CachedOAuthMetadata>> {
        let Some(mut metadata) = self.read_metadata_lossy()? else {
            return Ok(None);
        };
        let effective = self.metadata_owning_resource(&metadata)?;
        if !bound_to_server_url(effective.as_deref(), self.requested_resource.as_deref()) {
            return Ok(None);
        }
        metadata.resource = effective;
        Ok(Some(metadata))
    }

    /// Read metadata that a staged sign-in may inherit from the previous sign-in.
    ///
    /// The metadata keeps, or is stamped with, the server URL it truly belongs
    /// to; the token file is read only when the metadata lacks its own record,
    /// so no token file is seeded that could speak for it. A staged storage
    /// handle pointed at a new URL will then reject it. An unreadable metadata
    /// cache reads as absent.
    pub fn seed_metadata_from_previous_sign_in(&self) -> io::Result<Option<CachedOAuthMetadata>> {
        let Some(mut metadata) = self.read_metadata_lossy()? else {
            return Ok(None);
        };
        if let Some(resource) = self.metadata_owning_resource(&metadata)? {
            metadata.resource = Some(resource);
        }
        Ok(Some(metadata))
    }

    /// Copy the previous metadata document, with its original URL record, into `staged`.
    ///
    /// The staged storage still applies its own URL check when reading the document.
    pub fn seed_staged_metadata(&self, staged: &Self) -> io::Result<()> {
        if let Some(metadata) = self.seed_metadata_from_previous_sign_in()? {
            write_private_json(staged.metadata_path(), &metadata)?;
        }
        Ok(())
    }

    /// Return evidence of the authorization server a configured client used.
    ///
    /// The saved issuer is preferred. A device sign-in from before issuer stamping
    /// leaves metadata as the fallback, and that metadata is read without a URL
    /// filter because it is evidence of the old binding, not a document usable for
    /// a new sign-in. Without a saved sign-in there is no evidence to keep.
    pub fn configured_client_evidence(&self) -> io::Result<Option<String>> {
        let Some(sign_in) = self.read_sign_in()? else {
            return Ok(None);
        };
        if sign_in
            .issuer
            .as_deref()
            .is_some_and(|issuer| !issuer.is_empty())
        {
            return Ok(sign_in.issuer);
        }
        let metadata = self.read_metadata()?;
        Ok(metadata
            .map(|saved| saved.issuer)
            .filter(|issuer| !issuer.is_empty()))
    }
}

/// Parse OAuth scopes separated by whitespace or commas.
#[must_use]
pub fn parse_oauth_scopes(scope: &str) -> BTreeSet<String> {
    scope
        .replace(',', " ")
        .split_whitespace()
        .map(ToOwned::to_owned)
        .collect()
}

/// Return granted scopes that are beyond the configured `oauth.scope`.
///
/// `offline_access` is excluded because the client library requests it itself.
/// Commas are treated as scope separators, as OAuth Apps commonly report them.
#[must_use]
pub fn extra_granted_scopes(granted: Option<&str>, configured: Option<&str>) -> Vec<String> {
    let Some(granted) = granted.filter(|scope| !scope.trim().is_empty()) else {
        return Vec::new();
    };
    let Some(configured) = configured.filter(|scope| !scope.trim().is_empty()) else {
        return Vec::new();
    };
    let mut scopes = parse_oauth_scopes(granted);
    let asked = parse_oauth_scopes(configured);
    scopes.remove("offline_access");
    scopes.retain(|scope| !asked.contains(scope));
    scopes.into_iter().collect()
}

/// Return the POSIX shell form of a CLI selector for a profile.
///
/// A named profile gets `-p NAME `. The root profile gets `-p default ` only while
/// another profile is sticky. An unknown or outside-tree profile gets no selector.
#[must_use]
pub fn profile_cli_selector(profile: Option<&str>, sticky_profile: Option<&str>) -> String {
    if let Some(name) = profile {
        if !name.is_empty() && name != "default" {
            return format!("-p {name} ");
        }
        if name == "default" {
            let sticky = sticky_profile
                .map(str::trim)
                .filter(|name| !name.is_empty());
            return if sticky.is_some_and(|name| name != "default") {
                "-p default ".to_owned()
            } else {
                String::new()
            };
        }
    }
    String::new()
}

/// Return the profile name represented by a home path under a root home.
#[must_use]
pub fn profile_name_for_home(home: &Path, root: &Path) -> Option<String> {
    if home == root {
        return Some("default".to_owned());
    }
    let relative = home.strip_prefix(root).ok()?;
    let mut components = relative.components();
    if components.next()?.as_os_str() != OsStr::new("profiles") {
        return None;
    }
    let name = components.next()?.as_os_str().to_str()?.to_owned();
    components.next().is_none().then_some(name)
}

/// Return a profile selector for a home path, reading the root's sticky profile.
#[must_use]
pub fn profile_cli_selector_for_home(home: &Path, root: &Path) -> String {
    let profile = profile_name_for_home(home, root);
    let sticky = fs::read_to_string(root.join("active_profile"))
        .ok()
        .map(|value| value.trim_start_matches('\u{feff}').trim().to_owned())
        .filter(|value| !value.is_empty());
    profile_cli_selector(profile.as_deref(), sticky.as_deref())
}

/// Quote one argument for a POSIX shell.
#[must_use]
pub fn shell_quote(value: &str) -> String {
    if !value.is_empty()
        && value.chars().all(|character| {
            character.is_ascii_alphanumeric()
                || matches!(
                    character,
                    '_' | '@' | '%' | '+' | '=' | ':' | ',' | '.' | '/' | '-'
                )
        })
    {
        return value.to_owned();
    }
    let mut quoted = String::from("'");
    for character in value.chars() {
        if character == '\'' {
            quoted.push_str("'\"'\"'");
        } else {
            quoted.push(character);
        }
    }
    quoted.push('\'');
    quoted
}

/// Return the copy-pasteable login command for a server and profile.
#[must_use]
pub fn login_command(
    server_name: &str,
    profile: Option<&str>,
    sticky_profile: Option<&str>,
) -> String {
    format!(
        "hermes {}mcp login {}",
        profile_cli_selector(profile, sticky_profile),
        shell_quote(server_name)
    )
}

/// Build a warning when a stored sign-in carries broader scopes than configured.
///
/// A scope filled in by Hermes is not a user setting and is not compared. The
/// warning names every extra scope and the exact profile-qualified login command.
#[must_use]
pub fn stored_scope_warning(
    server_name: &str,
    granted: Option<&str>,
    configured: Option<&str>,
    scope_filled_in: bool,
    profile: Option<&str>,
    sticky_profile: Option<&str>,
) -> Option<String> {
    if scope_filled_in {
        return None;
    }
    let extra = extra_granted_scopes(granted, configured);
    if extra.is_empty() {
        return None;
    }
    let configured = configured?;
    Some(format!(
        "MCP OAuth '{server_name}': the stored sign-in also carries ({}), beyond the oauth.scope requested for this server ({configured}), and stays in use. To sign in again with only the requested scopes, run: {}",
        extra.join(" "),
        login_command(server_name, profile, sticky_profile)
    ))
}

/// Which terminal backend publishes a spilled tool result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolArchiveBackend {
    /// The local host filesystem.
    #[default]
    Local,
    /// A synced or mounted SSH backend.
    Ssh,
    /// A Docker backend whose container user must be able to open the mounted file.
    Docker,
}

/// Alias for a tool archive backend.
pub type ArchiveBackend = ToolArchiveBackend;

/// Alias for a tool archive backend.
pub type SpillBackend = ToolArchiveBackend;

impl ToolArchiveBackend {
    /// Parse a backend name, accepting the names used by terminal configuration.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "local" | "host" => Some(Self::Local),
            "ssh" => Some(Self::Ssh),
            "docker" => Some(Self::Docker),
            _ => None,
        }
    }

    /// Mode requested when a newly created archive file is opened; the process
    /// umask stays authoritative, exactly like the upstream `open(..., "xb")`.
    #[must_use]
    pub const fn creation_mode(self) -> u32 {
        match self {
            Self::Local | Self::Ssh => OWNER_ONLY_SPILL_MODE,
            Self::Docker => CONTAINER_READABLE_SPILL_MODE,
        }
    }

    /// Whether another user inside a Docker container must be able to read the file.
    #[must_use]
    pub const fn is_container_readable(self) -> bool {
        matches!(self, Self::Docker)
    }
}

/// Error raised while writing a spill file.
#[derive(Debug)]
pub enum SpillError {
    /// Filesystem operation failed.
    Io(io::Error),
    /// The candidate path is a symbolic link and was refused.
    SymlinkRefused(PathBuf),
    /// The candidate path exists but is not a regular file.
    NotRegularFile(PathBuf),
    /// Exclusive creation found an existing path.
    AlreadyExists(PathBuf),
    /// The bytes read back did not match the bytes written.
    ContentMismatch(PathBuf),
}

impl fmt::Display for SpillError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "spill file I/O failed: {error}"),
            Self::SymlinkRefused(path) => {
                write!(
                    formatter,
                    "refusing to spill through symlink {}",
                    path.display()
                )
            }
            Self::NotRegularFile(path) => {
                write!(
                    formatter,
                    "spill path is not a regular file: {}",
                    path.display()
                )
            }
            Self::AlreadyExists(path) => {
                write!(formatter, "spill path already exists: {}", path.display())
            }
            Self::ContentMismatch(path) => {
                write!(formatter, "spill read-back mismatch: {}", path.display())
            }
        }
    }
}

impl std::error::Error for SpillError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::SymlinkRefused(_)
            | Self::NotRegularFile(_)
            | Self::AlreadyExists(_)
            | Self::ContentMismatch(_) => None,
        }
    }
}

impl From<io::Error> for SpillError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// A directory and backend policy for spilling tool output.
#[derive(Debug, Clone)]
pub struct SpillWriter {
    directory: PathBuf,
    backend: ToolArchiveBackend,
}

impl SpillWriter {
    /// Build a writer for a spill directory and backend.
    #[must_use]
    pub fn new(directory: impl AsRef<Path>, backend: ToolArchiveBackend) -> Self {
        Self {
            directory: directory.as_ref().to_path_buf(),
            backend,
        }
    }

    /// Directory receiving spill files.
    #[must_use]
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// Backend policy applied to file modes.
    #[must_use]
    pub const fn backend(&self) -> ToolArchiveBackend {
        self.backend
    }

    fn ensure_directory(&self) -> Result<(), SpillError> {
        fs::create_dir_all(&self.directory)?;
        match fs::symlink_metadata(&self.directory) {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                Err(SpillError::SymlinkRefused(self.directory.clone()))
            }
            Ok(metadata) if !metadata.is_dir() => {
                Err(SpillError::NotRegularFile(self.directory.clone()))
            }
            Ok(_) => Ok(()),
            Err(error) => Err(SpillError::Io(error)),
        }
    }

    /// Create the spill file exclusively and verify it through the pinned
    /// handle: neither the mode nor the read-back re-resolves the path, so a
    /// swap cannot make the writer chmod or verify a different file.
    fn create_at(&self, path: &Path, data: &[u8]) -> Result<(), SpillError> {
        let mode = self.backend.creation_mode();
        let mut file = open_new_spill_file(path, mode)?;
        if let Err(error) = file.write_all(data).and_then(|()| file.flush()) {
            drop(file);
            let _ = fs::remove_file(path);
            return Err(SpillError::Io(error));
        }
        let persisted = match read_through(&file) {
            Ok(persisted) => persisted,
            Err(error) => {
                drop(file);
                let _ = fs::remove_file(path);
                return Err(SpillError::Io(error));
            }
        };
        drop(file);
        if persisted != data {
            let _ = fs::remove_file(path);
            return Err(SpillError::ContentMismatch(path.to_path_buf()));
        }
        Ok(())
    }

    /// Write a spill result and return its path.
    ///
    /// Existing identical regular files are reused and, for host backends, only
    /// ever tightened; the reuse check and the tightening act on a no-follow
    /// handle, so a symbolic link is refused rather than followed and a swap
    /// cannot redirect the read or the chmod. When the name belongs to
    /// different content, a deterministic content-hash suffix is tried and then
    /// a fresh unique suffix. A creation race with another writer re-inspects
    /// the winner's file instead of failing the write.
    pub fn write(
        &self,
        content: &str,
        filename: &str,
        exclusive: bool,
    ) -> Result<PathBuf, SpillError> {
        self.ensure_directory()?;
        let data = content.as_bytes();
        let safe_name = safe_result_filename(filename);
        let mut candidate = self.directory.join(&safe_name);
        let mut attempt = 0_u8;
        loop {
            match open_existing_spill(&candidate)? {
                ExistingSpill::Handle(file) => {
                    let metadata = file.metadata().map_err(SpillError::Io)?;
                    if !metadata.is_file() {
                        return Err(SpillError::NotRegularFile(candidate));
                    }
                    let same = metadata.len() == u64::try_from(data.len()).unwrap_or(u64::MAX)
                        && read_through(&file).is_ok_and(|persisted| persisted == data);
                    if same && !exclusive {
                        #[cfg(unix)]
                        tighten_reused_spill_file_with(&file, self.backend, |handle, mode| {
                            use std::os::unix::fs::PermissionsExt;

                            handle.set_permissions(fs::Permissions::from_mode(mode))
                        });
                        return Ok(candidate);
                    }
                    if exclusive {
                        return Err(SpillError::AlreadyExists(candidate));
                    }
                    attempt = attempt.saturating_add(1);
                    candidate = self.directory.join(if attempt == 1 {
                        suffixed_name(&safe_name, &short_content_digest(data, 16))
                    } else {
                        suffixed_name(&safe_name, &Uuid::new_v4().simple().to_string())
                    });
                }
                ExistingSpill::Symlink => return Err(SpillError::SymlinkRefused(candidate)),
                ExistingSpill::Missing => match self.create_at(&candidate, data) {
                    Ok(()) => return Ok(candidate),
                    Err(SpillError::Io(error)) if error.kind() == io::ErrorKind::AlreadyExists => {
                        if exclusive {
                            return Err(SpillError::AlreadyExists(candidate));
                        }
                        // Another writer created the file first: inspect it on
                        // the next pass and reuse it or pick a fresh suffix.
                    }
                    Err(error) => return Err(error),
                },
            }
        }
    }

    /// Write a spill result that must not reuse an existing path.
    pub fn write_exclusive(&self, content: &str, filename: &str) -> Result<PathBuf, SpillError> {
        self.write(content, filename, true)
    }

    /// Write a proactive-prune original under `cache/pruned` naming rules.
    pub fn write_pruned_original(
        &self,
        content: &str,
        session_id: &str,
        tool_name: &str,
        tool_call_id: &str,
    ) -> Result<PathBuf, SpillError> {
        let filename = pruned_original_name(content, session_id, tool_name, tool_call_id);
        self.write(content, &filename, false)
    }
}

#[cfg(unix)]
fn open_new_spill_file(path: &Path, mode: u32) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;

    // Readable as well as writable, so the read-back verifies the same pinned
    // file the write went to. The mode is requested at creation and the process
    // umask stays authoritative.
    OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .mode(mode)
        .open(path)
}

#[cfg(not(unix))]
fn open_new_spill_file(path: &Path, _mode: u32) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(path)
}

/// What a candidate spill path resolved to when opened without following a
/// symbolic link.
enum ExistingSpill {
    /// An opened handle to the existing entry.
    Handle(File),
    /// The entry is a symbolic link (Unix only; refused, never followed).
    Symlink,
    /// No entry at the path.
    Missing,
}

/// Open a candidate spill path read-only without following a symbolic link at
/// its final component. `O_NONBLOCK` keeps a planted FIFO from blocking the
/// open; the regular-file check rejects it right after.
#[cfg(unix)]
fn open_existing_spill(path: &Path) -> Result<ExistingSpill, SpillError> {
    use rustix::fs::{Mode, OFlags};

    match rustix::fs::open(
        path,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    ) {
        Ok(descriptor) => Ok(ExistingSpill::Handle(File::from(descriptor))),
        Err(rustix::io::Errno::NOENT) => Ok(ExistingSpill::Missing),
        Err(rustix::io::Errno::LOOP) => Ok(ExistingSpill::Symlink),
        Err(error) => Err(SpillError::Io(io::Error::from(error))),
    }
}

/// Open a candidate spill path on a platform without `O_NOFOLLOW`; the symlink
/// check keeps the historical inspection there.
#[cfg(not(unix))]
fn open_existing_spill(path: &Path) -> Result<ExistingSpill, SpillError> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => Ok(ExistingSpill::Symlink),
        Ok(metadata) if !metadata.is_file() => Err(SpillError::NotRegularFile(path.to_path_buf())),
        Ok(_) => match File::open(path) {
            Ok(file) => Ok(ExistingSpill::Handle(file)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(ExistingSpill::Missing),
            Err(error) => Err(SpillError::Io(error)),
        },
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(ExistingSpill::Missing),
        Err(error) => Err(SpillError::Io(error)),
    }
}

/// Read a pinned handle's whole content from its start, so the verification
/// never re-resolves the path the handle was opened from.
fn read_through(handle: &File) -> io::Result<Vec<u8>> {
    let mut reader = handle.try_clone()?;
    reader.seek(io::SeekFrom::Start(0))?;
    let mut persisted = Vec::new();
    reader.read_to_end(&mut persisted)?;
    Ok(persisted)
}

#[cfg(unix)]
fn tighten_reused_spill_file_with(
    handle: &File,
    backend: ToolArchiveBackend,
    set_mode: impl FnOnce(&File, u32) -> io::Result<()>,
) {
    use std::os::unix::fs::PermissionsExt;

    if backend.is_container_readable() {
        return;
    }
    let Ok(metadata) = handle.metadata() else {
        return;
    };
    let current = metadata.permissions().mode() & 0o777;
    if current.trailing_zeros() >= 6 {
        return;
    }
    // Only ever tightened, and always through the pinned handle.
    let _ = set_mode(handle, current & OWNER_ONLY_SPILL_MODE);
}

fn short_content_digest(content: &[u8], characters: usize) -> String {
    hex::encode(Sha256::digest(content))
        .chars()
        .take(characters)
        .collect()
}

fn split_name(name: &str) -> (&str, &str) {
    let Some((stem, extension)) = name.rsplit_once('.') else {
        return (name, "");
    };
    if !stem.is_empty() && !extension.is_empty() {
        return (stem, extension);
    }
    (name, "")
}

fn suffixed_name(name: &str, suffix: &str) -> String {
    let (stem, extension) = split_name(name);
    if extension.is_empty() {
        format!("{stem}_{suffix}")
    } else {
        format!("{stem}_{suffix}.{extension}")
    }
}

fn safe_piece(raw: &str) -> String {
    let sanitized = raw
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '_' | '-' | '.') {
                character
            } else {
                '_'
            }
        })
        .take(MAX_SPILL_FILENAME_STEM_CHARS)
        .collect::<String>();
    let readable = sanitized.trim_matches(|character| matches!(character, '_' | '-' | '.'));
    if readable.is_empty() {
        return "tool_result".to_owned();
    }
    if readable == raw {
        readable.to_owned()
    } else {
        format!("{readable}_{}", short_content_digest(raw.as_bytes(), 12))
    }
}

fn pruned_original_name(
    content: &str,
    session_id: &str,
    tool_name: &str,
    tool_call_id: &str,
) -> String {
    format!(
        "{}_{}_{}_{}.txt",
        safe_piece(session_id),
        safe_piece(tool_name),
        safe_piece(tool_call_id),
        short_content_digest(content.as_bytes(), 16)
    )
}

/// Sanitize a requested spill file name into one path component.
///
/// The basename is kept, unsafe characters are replaced, and a changed or long
/// stem receives a content-independent SHA-256 suffix so distinct inputs do not
/// silently share one name.
#[must_use]
pub fn safe_result_filename(raw_name: &str) -> String {
    let base = Path::new(raw_name)
        .file_name()
        .and_then(OsStr::to_str)
        .unwrap_or("tool_result.txt");
    let (raw_stem, extension) = split_name(base);
    let sanitized = raw_stem
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '_' | '-' | '.') {
                character
            } else {
                '_'
            }
        })
        .take(MAX_SPILL_FILENAME_STEM_CHARS)
        .collect::<String>();
    let mut stem = sanitized
        .trim_matches(|character| matches!(character, '_' | '-' | '.'))
        .to_owned();
    let changed = stem != raw_stem;
    if stem.is_empty() {
        stem.push_str("tool_result");
    }
    if changed || raw_stem.chars().count() > MAX_SPILL_FILENAME_STEM_CHARS {
        stem = format!("{stem}_{}", short_content_digest(raw_stem.as_bytes(), 12));
    }
    let safe_extension = extension
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .take(16)
        .collect::<String>();
    if safe_extension.is_empty() {
        stem
    } else {
        format!("{stem}.{safe_extension}")
    }
}

/// Write one spilled tool result with the backend's file-mode policy.
pub fn write_spilled_tool_result(
    spill_dir: &Path,
    backend: ToolArchiveBackend,
    content: &str,
    filename: &str,
) -> Result<PathBuf, SpillError> {
    SpillWriter::new(spill_dir, backend).write(content, filename, false)
}

/// Write one proactive-prune original with the backend's file-mode policy.
pub fn write_pruned_original(
    spill_dir: &Path,
    backend: ToolArchiveBackend,
    content: &str,
    session_id: &str,
    tool_name: &str,
    tool_call_id: &str,
) -> Result<PathBuf, SpillError> {
    SpillWriter::new(spill_dir, backend).write_pruned_original(
        content,
        session_id,
        tool_name,
        tool_call_id,
    )
}

/// Error raised while validating or caching generated media.
#[derive(Debug)]
pub enum MediaCacheError {
    /// The media body was empty.
    Empty {
        /// Human-readable media kind.
        label: String,
    },
    /// The encoded or decoded body exceeded its cap.
    TooLarge {
        /// Human-readable media kind.
        label: String,
        /// Maximum decoded byte count.
        max_bytes: usize,
    },
    /// A base64 body was not valid standard base64.
    InvalidBase64,
    /// A filesystem operation failed.
    Io(io::Error),
}

impl fmt::Display for MediaCacheError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty { label } => {
                write!(formatter, "{label} was empty (0 bytes); refusing to cache.")
            }
            Self::TooLarge { label, max_bytes } => write!(
                formatter,
                "{label} exceeds {}MB cap; refusing to cache.",
                max_bytes / (1024 * 1024)
            ),
            Self::InvalidBase64 => formatter.write_str("media body is not valid base64"),
            Self::Io(error) => write!(formatter, "media cache I/O failed: {error}"),
        }
    }
}

impl std::error::Error for MediaCacheError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Empty { .. } | Self::TooLarge { .. } | Self::InvalidBase64 => None,
        }
    }
}

impl From<io::Error> for MediaCacheError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// Refuse an empty media body or one beyond its decoded byte cap.
pub fn enforce_media_size(
    label: &str,
    byte_len: usize,
    max_bytes: usize,
) -> Result<(), MediaCacheError> {
    if byte_len == 0 {
        return Err(MediaCacheError::Empty {
            label: label.to_owned(),
        });
    }
    if byte_len > max_bytes {
        return Err(MediaCacheError::TooLarge {
            label: label.to_owned(),
            max_bytes,
        });
    }
    Ok(())
}

fn cache_component(raw: &str, fallback: &str, max_chars: usize) -> String {
    let component = raw
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '_' | '-') {
                character
            } else {
                '_'
            }
        })
        .take(max_chars)
        .collect::<String>();
    let component = component.trim_matches(|character| matches!(character, '_' | '-'));
    if component.is_empty() {
        fallback.to_owned()
    } else {
        component.to_owned()
    }
}

/// A directory that receives generated media files.
#[derive(Debug, Clone)]
pub struct MediaCache {
    directory: PathBuf,
}

impl MediaCache {
    /// Build a cache around one destination directory.
    #[must_use]
    pub fn new(directory: impl AsRef<Path>) -> Self {
        Self {
            directory: directory.as_ref().to_path_buf(),
        }
    }

    /// Destination directory.
    #[must_use]
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    fn persist(
        &self,
        raw: &[u8],
        prefix: &str,
        extension: &str,
    ) -> Result<PathBuf, MediaCacheError> {
        fs::create_dir_all(&self.directory)?;
        let prefix = cache_component(prefix, "media", 48);
        let extension = cache_component(extension, "bin", 16);
        for _ in 0..32 {
            let timestamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis();
            let unique = Uuid::new_v4().simple().to_string();
            let short = unique.chars().take(8).collect::<String>();
            let path = self
                .directory
                .join(format!("{prefix}_{timestamp}_{short}.{extension}"));
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(mut file) => {
                    if let Err(error) = file.write_all(raw).and_then(|()| file.flush()) {
                        drop(file);
                        let _ = fs::remove_file(path);
                        return Err(MediaCacheError::Io(error));
                    }
                    return Ok(path);
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(MediaCacheError::Io(error)),
            }
        }
        Err(MediaCacheError::Io(io::Error::other(
            "could not allocate a unique media cache file name",
        )))
    }

    /// Decode and cache one bounded base64 body.
    pub fn save_b64(
        &self,
        b64_data: &str,
        prefix: &str,
        extension: &str,
        max_bytes: usize,
        label: &str,
    ) -> Result<PathBuf, MediaCacheError> {
        save_inline_b64(
            &self.directory,
            b64_data,
            prefix,
            extension,
            max_bytes,
            label,
        )
    }

    /// Cache one bounded raw media body.
    pub fn save_raw(
        &self,
        raw: &[u8],
        prefix: &str,
        extension: &str,
        max_bytes: usize,
        label: &str,
    ) -> Result<PathBuf, MediaCacheError> {
        save_inline_raw(&self.directory, raw, prefix, extension, max_bytes, label)
    }
}

/// Return the generated-image cache directory under a Hermes home.
#[must_use]
pub fn image_cache_dir(home: &Path) -> PathBuf {
    home.join("cache").join("generated").join("images")
}

/// Return the generated-video cache directory under a Hermes home.
#[must_use]
pub fn video_cache_dir(home: &Path) -> PathBuf {
    home.join("cache").join("generated").join("videos")
}

/// The decoded size a base64 payload will produce, without decoding it.
///
/// `None` marks a shape that cannot decode (empty, or a one-character trailing
/// quantum); the strict decode reports it instead.
fn decoded_base64_len(payload: &str) -> Option<usize> {
    let bytes = payload.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let padding = bytes.iter().rev().take_while(|byte| **byte == b'=').count();
    if padding > 2 {
        return None;
    }
    let data_len = bytes.len().checked_sub(padding)?;
    let decoded = (data_len / 4).checked_mul(3)?;
    decoded.checked_add(match data_len % 4 {
        0 => 0,
        2 => 1,
        3 => 2,
        _ => return None,
    })
}

/// Decode a bounded base64 body, then cache it.
///
/// The encoded length is checked before anything is filtered or decoded, so an
/// oversized value is refused before its decoded allocation exists. The decode
/// matches Python's default `base64.b64decode`: ASCII whitespace and other
/// non-alphabet characters are ignored, padding is optional, and noncanonical
/// trailing bits are accepted.
pub fn save_inline_b64(
    directory: &Path,
    b64_data: &str,
    prefix: &str,
    extension: &str,
    max_bytes: usize,
    label: &str,
) -> Result<PathBuf, MediaCacheError> {
    if b64_data.is_empty() {
        return Err(MediaCacheError::Empty {
            label: label.to_owned(),
        });
    }
    let max_encoded_bytes = max_bytes.div_ceil(3).saturating_mul(4);
    if b64_data.len() > max_encoded_bytes {
        return Err(MediaCacheError::TooLarge {
            label: label.to_owned(),
            max_bytes,
        });
    }
    let payload = lenient_base64_payload(b64_data);
    if decoded_base64_len(&payload).is_some_and(|decoded| decoded > max_bytes) {
        return Err(MediaCacheError::TooLarge {
            label: label.to_owned(),
            max_bytes,
        });
    }
    let raw = lenient_base64_engine()
        .decode(&payload)
        .map_err(|_| MediaCacheError::InvalidBase64)?;
    enforce_media_size(label, raw.len(), max_bytes)?;
    MediaCache::new(directory).persist(&raw, prefix, extension)
}

/// Cache one bounded raw media body without making a decoded copy.
pub fn save_inline_raw(
    directory: &Path,
    raw: &[u8],
    prefix: &str,
    extension: &str,
    max_bytes: usize,
    label: &str,
) -> Result<PathBuf, MediaCacheError> {
    enforce_media_size(label, raw.len(), max_bytes)?;
    MediaCache::new(directory).persist(raw, prefix, extension)
}

/// Decode and cache a bounded inline generated image.
pub fn save_b64_image(home: &Path, b64_data: &str) -> Result<PathBuf, MediaCacheError> {
    save_inline_b64(
        &image_cache_dir(home),
        b64_data,
        "image",
        "png",
        MAX_INLINE_IMAGE_BYTES,
        "Image",
    )
}

/// Decode and cache a bounded inline generated video.
pub fn save_b64_video(home: &Path, b64_data: &str) -> Result<PathBuf, MediaCacheError> {
    save_inline_b64(
        &video_cache_dir(home),
        b64_data,
        "video",
        "mp4",
        MAX_VIDEO_BYTES,
        "Video",
    )
}

/// Cache a bounded raw generated video body.
pub fn save_bytes_video(home: &Path, raw: &[u8]) -> Result<PathBuf, MediaCacheError> {
    save_inline_raw(
        &video_cache_dir(home),
        raw,
        "video",
        "mp4",
        MAX_VIDEO_BYTES,
        "Video",
    )
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::similar_names,
    clippy::needless_borrow,
    clippy::needless_borrows_for_generic_args,
    clippy::redundant_closure_for_method_calls,
    clippy::items_after_statements,
    clippy::manual_let_else
)]
mod tests {
    use std::fs;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;
    #[cfg(unix)]
    use std::os::unix::fs::symlink;

    use serde_json::json;
    use tempfile::TempDir;

    use super::*;

    fn tempdir() -> TempDir {
        TempDir::new().unwrap()
    }

    #[cfg(unix)]
    fn chmod(path: &Path, mode: u32) {
        let mut permissions = fs::metadata(path).unwrap().permissions();
        permissions.set_mode(mode);
        fs::set_permissions(path, permissions).unwrap();
    }

    #[cfg(unix)]
    fn unix_mode(path: &Path) -> u32 {
        fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    #[test]
    fn metadata_is_bound_to_the_saved_server_url() {
        let directory = tempdir();
        let first = OAuthSignInStorage::new(
            directory.path(),
            "mail",
            Some("https://MCP.example.invalid:443/mcp/?team=1"),
        );
        let mut metadata = CachedOAuthMetadata::new("https://auth.example.invalid");
        metadata.token_endpoint = Some("https://auth.example.invalid/token".to_owned());
        first.save_metadata(&metadata, None, false).unwrap();

        let same = OAuthSignInStorage::new(
            directory.path(),
            "mail",
            Some("https://mcp.example.invalid/mcp?team=1"),
        );
        let loaded = same.load_metadata().unwrap().unwrap();
        assert_eq!(
            loaded.resource.as_deref(),
            Some("https://mcp.example.invalid/mcp?team=1")
        );

        let moved = OAuthSignInStorage::new(
            directory.path(),
            "mail",
            Some("https://mcp.example.invalid/mcp?team=2"),
        );
        assert_eq!(moved.load_metadata().unwrap(), None);
    }

    #[test]
    fn legacy_metadata_borrows_the_saved_sign_ins_record() {
        let directory = tempdir();
        let url = "https://mcp.example.invalid/mcp";
        let storage = OAuthSignInStorage::new(directory.path(), "mail", Some(url));
        storage
            .save_sign_in(&StoredOAuthSignIn::new("mail.read"))
            .unwrap();
        storage
            .save_metadata(
                &CachedOAuthMetadata::new("https://auth.example.invalid"),
                None,
                false,
            )
            .unwrap();
        let mut value: Value =
            serde_json::from_slice(&fs::read(storage.metadata_path()).unwrap()).unwrap();
        value.as_object_mut().unwrap().remove("hermes_resource");
        fs::write(storage.metadata_path(), serde_json::to_vec(&value).unwrap()).unwrap();

        assert_eq!(
            storage.load_metadata().unwrap().unwrap().issuer,
            "https://auth.example.invalid"
        );
        let moved = OAuthSignInStorage::new(
            directory.path(),
            "mail",
            Some("https://mcp.example.invalid/other"),
        );
        assert_eq!(moved.load_metadata().unwrap(), None);
    }

    #[test]
    fn metadata_own_record_wins_over_the_sign_in_record() {
        let directory = tempdir();
        let storage = OAuthSignInStorage::new(
            directory.path(),
            "mail",
            Some("https://mcp.example.invalid/mcp"),
        );
        storage
            .save_sign_in(&StoredOAuthSignIn::new("mail.read"))
            .unwrap();
        storage
            .save_metadata(
                &CachedOAuthMetadata::new("https://auth.example.invalid"),
                None,
                false,
            )
            .unwrap();
        let mut value: Value =
            serde_json::from_slice(&fs::read(storage.metadata_path()).unwrap()).unwrap();
        value["hermes_resource"] = Value::String("https://other.example.invalid/mcp".to_owned());
        fs::write(storage.metadata_path(), serde_json::to_vec(&value).unwrap()).unwrap();

        assert_eq!(storage.load_metadata().unwrap(), None);
    }

    #[test]
    fn the_known_distinction_survives_a_round_trip() {
        let directory = tempdir();
        let storage = OAuthSignInStorage::new(
            directory.path(),
            "mail",
            Some("https://mcp.example.invalid/mcp"),
        );
        storage
            .save_metadata(
                &CachedOAuthMetadata::new("https://auth.example.invalid"),
                None,
                true,
            )
            .unwrap();
        let saved_null: Value =
            serde_json::from_slice(&fs::read(storage.metadata_path()).unwrap()).unwrap();
        assert_eq!(saved_null.get("hermes_server"), Some(&Value::Null));
        assert_eq!(
            storage.load_metadata().unwrap().unwrap().metadata_server,
            Some(None)
        );

        storage
            .save_metadata(
                &CachedOAuthMetadata::new("https://auth.example.invalid"),
                None,
                false,
            )
            .unwrap();
        let saved_absent: Value =
            serde_json::from_slice(&fs::read(storage.metadata_path()).unwrap()).unwrap();
        assert!(saved_absent.get("hermes_server").is_none());
        assert_eq!(
            storage.load_metadata().unwrap().unwrap().metadata_server,
            None
        );

        storage
            .save_metadata(
                &CachedOAuthMetadata::new("https://auth.example.invalid"),
                Some("https://prm.example.invalid"),
                true,
            )
            .unwrap();
        assert_eq!(
            storage.load_metadata().unwrap().unwrap().metadata_server,
            Some(Some("https://prm.example.invalid".to_owned()))
        );
    }

    #[test]
    fn an_unreadable_metadata_cache_reads_as_absent() {
        let directory = tempdir();
        let storage = OAuthSignInStorage::new(
            directory.path(),
            "mail",
            Some("https://mcp.example.invalid/mcp"),
        );
        fs::create_dir_all(storage.metadata_path().parent().unwrap()).unwrap();
        // A directory in the cache file's place is unreadable as JSON and as a
        // file, and must read as absent instead of failing the load.
        fs::create_dir_all(storage.metadata_path()).unwrap();
        assert_eq!(storage.load_metadata().unwrap(), None);
        assert_eq!(storage.seed_metadata_from_previous_sign_in().unwrap(), None);
    }

    #[cfg(unix)]
    #[test]
    fn a_valid_metadata_file_does_not_need_a_readable_token_file() {
        let directory = tempdir();
        let storage = OAuthSignInStorage::new(
            directory.path(),
            "mail",
            Some("https://mcp.example.invalid/mcp"),
        );
        storage
            .save_metadata(
                &CachedOAuthMetadata::new("https://auth.example.invalid"),
                None,
                false,
            )
            .unwrap();
        fs::write(storage.token_path(), b"{}").unwrap();
        chmod(storage.token_path(), 0o000);

        let loaded = storage.load_metadata().unwrap().unwrap();
        assert_eq!(loaded.issuer, "https://auth.example.invalid");
        chmod(storage.token_path(), 0o600);
    }

    #[test]
    fn configured_client_evidence_survives_a_url_change() {
        let directory = tempdir();
        let old = OAuthSignInStorage::new(
            directory.path(),
            "mail",
            Some("https://old.example.invalid/mcp"),
        );
        old.save_metadata(
            &CachedOAuthMetadata::new("https://auth.example.invalid"),
            None,
            false,
        )
        .unwrap();
        assert_eq!(old.configured_client_evidence().unwrap(), None);
        old.save_sign_in(&StoredOAuthSignIn::default()).unwrap();
        let moved = OAuthSignInStorage::new(
            directory.path(),
            "mail",
            Some("https://new.example.invalid/mcp"),
        );
        assert_eq!(moved.load_metadata().unwrap(), None);
        assert_eq!(
            moved.configured_client_evidence().unwrap().as_deref(),
            Some("https://auth.example.invalid")
        );
    }

    #[test]
    fn legacy_sign_in_adopts_only_its_first_url() {
        let directory = tempdir();
        let storage = OAuthSignInStorage::new(
            directory.path(),
            "mail",
            Some("https://first.example.invalid/mcp"),
        );
        fs::create_dir_all(storage.token_path().parent().unwrap()).unwrap();
        fs::write(
            storage.token_path(),
            b"{\"scope\":\"mail.read\",\"retained_field\":\"opaque-value\"}",
        )
        .unwrap();

        let loaded = storage.load_sign_in().unwrap().unwrap();
        assert_eq!(
            loaded.resource.as_deref(),
            Some("https://first.example.invalid/mcp")
        );
        assert_eq!(
            loaded.extra.get("retained_field").and_then(Value::as_str),
            Some("opaque-value")
        );
        let value: Value =
            serde_json::from_slice(&fs::read(storage.token_path()).unwrap()).unwrap();
        assert_eq!(
            value["hermes_resource"].as_str(),
            Some("https://first.example.invalid/mcp")
        );
        assert_eq!(value["retained_field"].as_str(), Some("opaque-value"));
        let moved = OAuthSignInStorage::new(
            directory.path(),
            "mail",
            Some("https://second.example.invalid/mcp"),
        );
        assert_eq!(moved.load_sign_in().unwrap(), None);
    }

    #[test]
    fn staging_stamps_metadata_from_the_old_sign_in() {
        let directory = tempdir();
        let url = "https://mcp.example.invalid/mcp";
        let old_home = directory.path().join("old");
        let staged_home = directory.path().join("staged");
        let old = OAuthSignInStorage::new(&old_home, "mail", Some(url));
        old.save_sign_in(&StoredOAuthSignIn::new("mail.read"))
            .unwrap();
        old.save_metadata(
            &CachedOAuthMetadata::new("https://auth.example.invalid"),
            None,
            false,
        )
        .unwrap();
        let mut value: Value =
            serde_json::from_slice(&fs::read(old.metadata_path()).unwrap()).unwrap();
        value.as_object_mut().unwrap().remove("hermes_resource");
        fs::write(old.metadata_path(), serde_json::to_vec(&value).unwrap()).unwrap();

        let staged = OAuthSignInStorage::new(
            &staged_home,
            "mail",
            Some("https://new.example.invalid/mcp"),
        );
        old.seed_staged_metadata(&staged).unwrap();
        let seeded = old.seed_metadata_from_previous_sign_in().unwrap().unwrap();
        assert_eq!(seeded.resource.as_deref(), Some(url));
        assert_eq!(staged.load_metadata().unwrap(), None);
        assert_eq!(
            old.load_metadata().unwrap().unwrap().resource.as_deref(),
            Some(url)
        );
    }

    #[test]
    fn stored_scope_warning_splits_commas_and_names_extra_scopes() {
        let cases: &[(Option<&str>, Option<&str>, &[&str])] = &[
            (
                Some("mail.read"),
                Some("mail.read mail.send"),
                &["mail.send"],
            ),
            (Some("mail.read"), Some("mail.read offline_access"), &[]),
            (Some("mail.read mail.send"), Some("mail.read"), &[]),
            (Some("mail.read"), None, &[]),
            (None, Some("mail.read mail.send"), &[]),
            (Some("repo read:org"), Some("repo,read:org"), &[]),
            (Some("repo"), Some("repo,read:org"), &["read:org"]),
        ];
        for (configured, granted, expected) in cases.iter().copied() {
            let extra = extra_granted_scopes(granted, configured);
            assert_eq!(
                extra,
                expected
                    .iter()
                    .copied()
                    .map(ToOwned::to_owned)
                    .collect::<Vec<String>>()
            );
            let warning =
                stored_scope_warning("mail", granted, configured, false, Some("work"), None);
            if expected.is_empty() {
                assert_eq!(warning, None);
            } else {
                let warning = warning.unwrap();
                assert!(warning.contains(&format!("({})", expected.join(" "))));
                assert!(warning.ends_with("run: hermes -p work mcp login mail"));
            }
        }
    }

    #[test]
    fn scope_filled_in_by_hermes_is_not_the_users_setting() {
        assert!(
            stored_scope_warning(
                "figma",
                Some("mcp:connect file:read"),
                None,
                true,
                None,
                None,
            )
            .is_none()
        );
        let warning = stored_scope_warning(
            "figma",
            Some("mcp:connect file:read"),
            Some("mcp:connect"),
            false,
            None,
            None,
        )
        .unwrap();
        assert!(warning.contains("(file:read)"));
    }

    #[test]
    fn login_command_names_the_profile_that_owns_the_sign_in() {
        let cases: &[(Option<&str>, Option<&str>, &str)] = &[
            (Some("work"), None, "hermes -p work mcp login 'my mail'"),
            (
                Some("default"),
                Some("work"),
                "hermes -p default mcp login 'my mail'",
            ),
            (Some("default"), None, "hermes mcp login 'my mail'"),
        ];
        for (profile, sticky, expected) in cases.iter().copied() {
            assert_eq!(login_command("my mail", profile, sticky), expected);
            let warning = stored_scope_warning(
                "my mail",
                Some("mail.read mail.send"),
                Some("mail.read"),
                false,
                profile,
                sticky,
            )
            .unwrap();
            assert!(warning.ends_with(&format!("run: {expected}")));
        }
        assert_eq!(shell_quote("safe.value-1"), "safe.value-1");
        assert_eq!(shell_quote("has space"), "'has space'");
    }

    #[test]
    fn profile_home_selector_reads_the_sticky_profile() {
        let directory = tempdir();
        let root = directory.path();
        let named = root.join("profiles").join("work");
        fs::create_dir_all(&named).unwrap();
        assert_eq!(profile_name_for_home(&named, root).as_deref(), Some("work"));
        assert_eq!(
            profile_cli_selector_for_home(&named, root),
            "-p work ".to_owned()
        );
        assert_eq!(profile_cli_selector_for_home(root, root), String::new());
        fs::write(root.join("active_profile"), "work\n").unwrap();
        assert_eq!(
            profile_cli_selector_for_home(root, root),
            "-p default ".to_owned()
        );
    }

    #[test]
    fn safe_components_leave_plain_ids_and_confine_everything_else() {
        let plain = "agent-main_42";
        assert_eq!(safe_session_filename_component(plain), plain);
        assert_eq!(
            safe_session_filename_component("../outside"),
            generated_name("../outside")
        );
        for raw in [
            "../../etc/passwd",
            "/absolute/path",
            "..\\windows\\traversal",
            "a/b/c",
            "a:b",
        ] {
            let rendered = safe_session_filename_component(raw);
            assert!(!rendered.contains('/'));
            assert!(!rendered.contains('\\'));
            assert!(!rendered.contains(".."));
            assert!(rendered.chars().count() <= MAX_SAFE_SESSION_COMPONENT_CHARS + 13);
        }
    }

    #[test]
    fn case_mark_and_byte_budget_variants_get_safe_names() {
        // `A` and `a` name one file on case-insensitive hosts: only the
        // case-stable spelling stays verbatim.
        assert_eq!(session_file_stem_for("a", false), "a");
        assert_eq!(session_file_stem_for("A", false), generated_name("A"));
        assert_eq!(safe_session_filename_component("A"), generated_name("A"));
        assert_ne!(
            session_file_stem_for("A", false).to_lowercase(),
            session_file_stem_for("a", false).to_lowercase()
        );
        // A combining mark is not a Python word character: the identifier is
        // generated instead of used verbatim for request dumps and retention.
        assert_eq!(
            safe_session_filename_component("e\u{301}"),
            generated_name("e\u{301}")
        );
        // A 96-character CJK identifier is 288 UTF-8 bytes, past the plain
        // budget: it is generated, and every derived name stays within
        // NAME_MAX.
        let cjk = "漢".repeat(96);
        assert_eq!(cjk.len(), 288);
        assert_eq!(safe_session_filename_component(&cjk), generated_name(&cjk));
        assert_eq!(session_file_stem_for(&cjk, false), generated_name(&cjk));
        assert!(trace_export_filename_for(&cjk, false).len() <= 255);
        let export = safe_session_filename_for(&cjk, &"標".repeat(60), "md", false).unwrap();
        assert!(export.len() <= 255);
        // A plain identifier near the byte budget composed with a long title
        // falls back to the generated stem instead of exceeding NAME_MAX.
        let long_plain = "a".repeat(195);
        assert_eq!(session_file_stem_for(&long_plain, false), long_plain);
        let composed =
            safe_session_filename_for(&long_plain, &"a".repeat(60), "md", false).unwrap();
        assert!(composed.len() <= 255);
        assert!(composed.starts_with(&generated_name(&long_plain)));
    }

    #[test]
    fn unicode_spellings_that_normalize_or_case_fold_together_get_hashed_stems() {
        // macOS normalization-insensitive volumes map a precomposed accent and
        // the same letter followed by a combining mark to one file, so a stem
        // is never taken verbatim from a non-ASCII identifier.
        let precomposed = "é";
        let decomposed = "e\u{301}";
        assert_ne!(precomposed, decomposed);
        assert_eq!(
            session_file_stem_for(precomposed, false),
            generated_name(precomposed)
        );
        assert_eq!(
            session_file_stem_for(decomposed, false),
            generated_name(decomposed)
        );
        assert_ne!(
            session_file_stem_for(precomposed, false),
            session_file_stem_for(decomposed, false),
            "a normalized name must not be shared with another identifier"
        );
        assert_ne!(
            safe_session_filename_component(precomposed),
            safe_session_filename_component(decomposed),
            "safe_session_filename_component must not collide across normalization"
        );
        assert_ne!(
            safe_session_filename_component("σ"),
            safe_session_filename_component("ς"),
            "safe_session_filename_component must not collide across case folding"
        );
        // Windows and macOS also fold the two Greek sigma spellings together.
        for windows in [false, true] {
            assert_ne!(
                session_file_stem_for("σ", windows),
                session_file_stem_for("ς", windows),
                "a case-folded name must not be shared with another identifier"
            );
            assert_ne!(
                trace_export_filename_for("σ", windows),
                trace_export_filename_for("ς", windows)
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn only_the_exact_macos_sip_root_aliases_are_exempt_in_directory_walks() {
        assert!(macos_sip_root_alias_is_verified(
            Path::new("/var"),
            Some(Path::new("private/var"))
        ));
        assert!(macos_sip_root_alias_is_verified(
            Path::new("/tmp"),
            Some(Path::new("/private/tmp"))
        ));
        assert!(macos_sip_root_alias_is_verified(
            Path::new("/etc"),
            Some(Path::new("private/etc"))
        ));
        assert!(!macos_sip_root_alias_is_verified(
            Path::new("/var"),
            Some(Path::new("private/etc"))
        ));
        assert!(!macos_sip_root_alias_is_verified(
            Path::new("/var/folders"),
            Some(Path::new("private/var/folders"))
        ));
        assert!(!macos_sip_root_alias_is_verified(Path::new("/var"), None));
        assert!(!macos_sip_root_alias_is_verified(
            Path::new("/home"),
            Some(Path::new("private/home"))
        ));
    }

    #[test]
    fn generated_session_names_are_disjoint_from_identifier_spelling() {
        let first = "outside~abcdef123456";
        let generated = session_file_stem_for(first, false);
        assert_ne!(generated, first);
        assert!(generated.contains('~'));
        assert_ne!(
            session_file_stem_for(&generated, false),
            generated,
            "a generated name must not be reusable as another session's id"
        );
        assert_ne!(
            session_file_stem_for(&generated.to_uppercase(), false),
            generated.to_uppercase()
        );
    }

    #[test]
    fn windows_colon_ids_are_single_components() {
        let rendered = session_file_stem_for("a:b:c", true);
        assert!(!rendered.contains(':'));
        assert!(!rendered.contains('/'));
        assert!(!rendered.contains('\\'));
        assert!(rendered.contains('~'));
        assert_eq!(session_file_stem_for("a:b:c", false), "a:b:c");

        let directory = tempdir();
        let sessions = directory.path().join("sessions");
        let path = rescued_transcript_path_for(&sessions, "a:b:c", true).unwrap();
        assert_eq!(path.parent(), Some(sessions.as_path()));
        assert!(!path.file_name().unwrap().to_string_lossy().contains(':'));
        let written = divert_session_transcript_jsonl_for(
            "a:b:c",
            &[json!({"role": "user", "content": "kept"})],
            &sessions,
            true,
        )
        .unwrap()
        .unwrap();
        assert_eq!(written, path);
        assert!(written.is_file());
        assert_eq!(fs::read_dir(sessions).unwrap().count(), 1);
    }

    #[test]
    fn rescued_transcripts_of_path_shaped_ids_stay_in_sessions() {
        let directory = tempdir();
        let sessions = directory.path().join("sessions");
        fs::create_dir_all(&sessions).unwrap();
        fs::write(sessions.join("s1.jsonl"), b"kept\n").unwrap();
        let long_id = format!("./{}", "漢".repeat(96));
        let mut ids = vec![
            "../outside",
            "/outside",
            "./s1",
            "agent:main:legacy/session id",
        ];
        if !cfg!(windows) {
            ids.push(long_id.as_str());
        }
        for session_id in ids {
            let path = divert_session_transcript_jsonl(
                session_id,
                &[Value::Null, json!({"role": "user", "content": "kept"})],
                &sessions,
            )
            .unwrap()
            .unwrap();
            assert_eq!(path.parent(), Some(sessions.as_path()));
            let transcript = fs::read_to_string(&path).unwrap();
            assert_eq!(transcript.lines().count(), 1);
            assert!(transcript.contains("kept"));
            assert!(!transcript.contains("null"));
            assert_eq!(remove_session_files(&sessions, [session_id]), 1);
            assert!(!path.exists());
        }
        assert_eq!(fs::read(sessions.join("s1.jsonl")).unwrap(), b"kept\n");
        assert_eq!(fs::read_dir(sessions).unwrap().count(), 1);
    }

    #[test]
    fn exports_stay_inside_the_chosen_output_directory() {
        let directory = tempdir();
        let output = directory.path().join("parent").join("saved");
        fs::create_dir_all(&output).unwrap();
        for format in ["md", "qmd"] {
            for session_id in ["../outside", "/outside", "a/b", "plain.id"] {
                let path =
                    session_export_path_for(&output, session_id, "Report title", format, false)
                        .unwrap();
                assert_eq!(path.parent(), Some(output.as_path()));
                assert!(!path.file_name().unwrap().to_string_lossy().contains('/'));
            }
        }
        let written =
            write_session_export(&output, "../outside", "Report title", "md", "body").unwrap();
        assert_eq!(written.parent(), Some(output.as_path()));
        assert_eq!(fs::read_to_string(written).unwrap(), "body");
    }

    #[test]
    fn every_similar_session_gets_its_own_export_file_name() {
        let long_id = format!("./{}", "漢".repeat(81));
        let ids = [
            "../outside".to_owned(),
            session_file_stem_for("../outside", false),
            "a/b".to_owned(),
            "a/b ".to_owned(),
            long_id,
        ];
        for format in ["md", "qmd"] {
            let names = ids
                .iter()
                .map(|session_id| {
                    safe_session_filename_for(session_id, "Report", format, false)
                        .unwrap()
                        .to_lowercase()
                })
                .collect::<BTreeSet<String>>();
            assert_eq!(names.len(), ids.len());
            assert!(names.iter().all(|name| name.len() <= 255));
            assert!(
                names
                    .iter()
                    .all(|name| !name.contains('/') && !name.contains('\\'))
            );
        }
    }

    #[test]
    fn trace_exports_stay_inside_the_chosen_output_directory() {
        let directory = tempdir();
        let output = directory.path().join("parent").join("saved");
        fs::create_dir_all(&output).unwrap();
        for session_id in ["../outside", "/outside", "a/b", "plain.id"] {
            let path = write_trace_export(&output, session_id, "{}\n").unwrap();
            assert_eq!(path.parent(), Some(output.as_path()));
            assert!(path.to_string_lossy().contains(".trace."));
            assert_eq!(fs::read_to_string(path).unwrap(), "{}\n");
        }
        assert_eq!(fs::read_dir(&output).unwrap().count(), 4);
        assert_eq!(fs::read_dir(output.parent().unwrap()).unwrap().count(), 1);
    }

    #[test]
    fn unsupported_export_formats_are_refused() {
        let directory = tempdir();
        let error = session_export_path_for(directory.path(), "session", "Title", "html", false)
            .unwrap_err();
        assert!(matches!(error, SessionFileError::InvalidFormat(_)));
    }

    #[test]
    fn trace_uploads_are_one_file_in_the_sessions_folder() {
        for session_id in ["../outside", "/outside", "a/b", "plain.id"] {
            for windows in [false, true] {
                let path = trace_upload_path_for(session_id, windows);
                let mut parts = path.split('/');
                assert_eq!(parts.next(), Some("sessions"));
                let name = parts.next().unwrap();
                assert_eq!(
                    name,
                    format!("{}.jsonl", session_file_stem_for(session_id, windows))
                );
                assert_eq!(parts.next(), None);
                assert!(!path.contains(".."));
            }
        }
        assert!(!trace_upload_path_for("a:b:c", true).contains(':'));
    }

    #[test]
    fn deleting_an_id_with_other_characters_finds_its_request_dump_only() {
        let directory = tempdir();
        let long_id = "agent:main:team.chat";
        let short_id = "agent:main:team";
        let long_dump = directory.path().join(format!(
            "request_dump_{}_0.json",
            safe_session_filename_component(long_id)
        ));
        let short_dump = directory.path().join(format!(
            "request_dump_{}_0.json",
            safe_session_filename_component(short_id)
        ));
        fs::write(&long_dump, b"{}").unwrap();
        fs::write(&short_dump, b"{}").unwrap();

        assert_eq!(remove_session_files(directory.path(), [short_id]), 1);
        assert!(long_dump.exists());
        assert!(!short_dump.exists());
        assert_eq!(remove_session_files(directory.path(), [long_id]), 1);
        assert!(!long_dump.exists());
    }

    #[test]
    fn removing_session_a_never_deletes_session_a_bs_request_dump() {
        let directory = tempdir();
        let a_dump = directory.path().join("request_dump_a_0.json");
        let a_stamped = directory
            .path()
            .join("request_dump_a_20260101_120000_123456.json");
        let a_b_dump = directory.path().join("request_dump_a_b_0.json");
        for dump in [&a_dump, &a_stamped, &a_b_dump] {
            fs::write(dump, b"{}").unwrap();
        }

        assert_eq!(remove_session_files(directory.path(), ["a"]), 2);
        assert!(!a_dump.exists());
        assert!(!a_stamped.exists());
        assert!(a_b_dump.exists(), "the longer identifier's dump stays");

        assert_eq!(remove_session_files(directory.path(), ["a_b"]), 1);
        assert!(!a_b_dump.exists());
    }

    #[test]
    fn removing_session_a_never_deletes_session_a_0s_request_dump() {
        let directory = tempdir();
        let a_dump = directory.path().join("request_dump_a_0.json");
        let a_stamped = directory
            .path()
            .join("request_dump_a_20260101_120000_123456.json");
        let a_0_dump = directory
            .path()
            .join("request_dump_a_0_20261230_120000_123456.json");
        let a_0_index_dump = directory.path().join("request_dump_a_0_0.json");
        let a_ts_session_dump = directory
            .path()
            .join("request_dump_a_20261230_120000_0.json");
        for dump in [
            &a_dump,
            &a_stamped,
            &a_0_dump,
            &a_0_index_dump,
            &a_ts_session_dump,
        ] {
            fs::write(dump, b"{}").unwrap();
        }

        // Session `a` owns only the single-index and exact 6-digit microsecond
        // timestamped dumps. The `a_0` and `a_20261230_120000` dumps belong to
        // different sessions and must survive.
        assert_eq!(remove_session_files(directory.path(), ["a"]), 2);
        assert!(!a_dump.exists());
        assert!(!a_stamped.exists());
        assert!(
            a_0_dump.exists(),
            "the longer identifier's stamped dump stays"
        );
        assert!(
            a_0_index_dump.exists(),
            "the longer identifier's indexed dump stays"
        );
        assert!(
            a_ts_session_dump.exists(),
            "a timestamp-suffixed session's fallback dump stays"
        );

        assert_eq!(
            remove_session_files(directory.path(), ["a_20261230_120000"]),
            1
        );
        assert!(!a_ts_session_dump.exists());

        assert_eq!(remove_session_files(directory.path(), ["a_0"]), 2);
        assert!(!a_0_dump.exists());
        assert!(!a_0_index_dump.exists());
    }

    #[test]
    fn removing_padded_ids_keeps_the_bare_sessions_files() {
        let directory = tempdir();
        let names = [
            "s1.jsonl",
            "session_s1.json",
            "request_dump_s1_0.json",
            "s1.json",
        ];
        for name in names {
            fs::write(directory.path().join(name), b"{}").unwrap();
        }

        remove_session_files(directory.path(), ["s1 ", " s1"]);

        let remaining = fs::read_dir(directory.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect::<BTreeSet<String>>();
        assert_eq!(
            remaining,
            names
                .iter()
                .copied()
                .map(ToOwned::to_owned)
                .collect::<BTreeSet<String>>()
        );
    }

    #[cfg(unix)]
    #[test]
    fn deleting_glob_metacharacter_ids_does_not_sweep_neighbouring_files() {
        let directory = tempdir();
        let session_id = "glob*?[x]";
        let exact = directory.path().join(format!("session_{session_id}.json"));
        let unrelated = directory.path().join("glob-neighbour.jsonl");
        fs::write(&exact, b"{}").unwrap();
        fs::write(&unrelated, b"{}").unwrap();

        assert_eq!(remove_session_files(directory.path(), [session_id]), 1);
        assert!(!exact.exists());
        assert!(unrelated.exists());
    }

    #[test]
    fn deleting_a_generated_or_uppercase_similar_id_keeps_the_other_session() {
        for other in ["generated", "generated-uppercase", "padded"] {
            let first = "../outside";
            let second = match other {
                "generated" => session_file_stem_for(first, false),
                "generated-uppercase" => session_file_stem_for(first, false).to_uppercase(),
                _ => format!("{first} "),
            };
            for (gone, kept) in [(first, second.as_str()), (second.as_str(), first)] {
                let directory = tempdir();
                let mut paths = Vec::new();
                for session_id in [gone, kept] {
                    let dump = directory.path().join(format!(
                        "request_dump_{}_0.json",
                        safe_session_filename_component(session_id)
                    ));
                    fs::write(&dump, b"{}").unwrap();
                    paths.push(dump);
                    if other != "padded" {
                        let rescued = divert_session_transcript_jsonl(
                            session_id,
                            &[json!({"role": "user"})],
                            directory.path(),
                        )
                        .unwrap()
                        .unwrap();
                        paths.push(rescued);
                    }
                }
                let split = if other == "padded" { 1 } else { 2 };
                let (gone_paths, kept_paths) = paths.split_at(split);
                assert_eq!(
                    paths
                        .iter()
                        .map(|path| path.file_name().unwrap().to_string_lossy().to_lowercase())
                        .collect::<BTreeSet<String>>()
                        .len(),
                    paths.len()
                );
                remove_session_files(directory.path(), [gone]);
                assert!(gone_paths.iter().all(|path| !path.exists()));
                assert!(kept_paths.iter().all(|path| path.exists()));
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn spill_files_are_owner_only_under_every_fallback_name() {
        let directory = tempdir();
        let spill_dir = directory.path().join("spillover");
        fs::create_dir_all(&spill_dir).unwrap();
        let directory_mode = unix_mode(&spill_dir);
        let writer = SpillWriter::new(&spill_dir, ToolArchiveBackend::Local);
        let content = "payload=opaque-value\n".repeat(20_000);
        let mut names = BTreeSet::new();
        for _ in 0..3 {
            let path = writer.write(&content, "call_mode.txt", false).unwrap();
            names.insert(path.clone());
            assert_eq!(unix_mode(&path), OWNER_ONLY_SPILL_MODE);
            assert_eq!(fs::read_to_string(&path).unwrap(), content);
            fs::write(path, "another result").unwrap();
        }
        assert_eq!(names.len(), 3);
        assert_eq!(unix_mode(&spill_dir), directory_mode);
    }

    #[cfg(unix)]
    #[test]
    fn spill_modes_keep_docker_files_container_readable() {
        let directory = tempdir();
        for (backend, owner_only) in [
            (ToolArchiveBackend::Local, true),
            (ToolArchiveBackend::Ssh, true),
            (ToolArchiveBackend::Docker, false),
        ] {
            let spill_dir = directory.path().join(format!("{backend:?}"));
            let path = SpillWriter::new(&spill_dir, backend)
                .write(&"x".repeat(5_000), "call_b.txt", false)
                .unwrap();
            if owner_only {
                assert_eq!(unix_mode(&path), OWNER_ONLY_SPILL_MODE);
            } else {
                // The Docker backend opens with 0o666 and lets the process
                // umask decide, so the created mode must equal a reference
                // file created the same way instead of one fixed value.
                let reference = spill_dir.join("reference.txt");
                {
                    use std::os::unix::fs::OpenOptionsExt;

                    fs::OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .mode(CONTAINER_READABLE_SPILL_MODE)
                        .open(&reference)
                        .unwrap();
                }
                assert_eq!(unix_mode(&path), unix_mode(&reference));
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn reused_spill_modes_are_tightened_but_never_widened() {
        let cases = [
            (ToolArchiveBackend::Local, 0o644, 0o600),
            (ToolArchiveBackend::Ssh, 0o644, 0o600),
            (ToolArchiveBackend::Local, 0o444, 0o400),
            (ToolArchiveBackend::Docker, 0o644, 0o644),
            (ToolArchiveBackend::Docker, 0o600, 0o600),
        ];
        let directory = tempdir();
        for (index, (backend, before, after)) in cases.into_iter().enumerate() {
            let spill_dir = directory.path().join(format!("case-{index}"));
            let writer = SpillWriter::new(spill_dir, backend);
            let first = writer
                .write(&"x".repeat(5_000), "call_r.txt", false)
                .unwrap();
            chmod(&first, before);
            let second = writer
                .write(&"x".repeat(5_000), "call_r.txt", false)
                .unwrap();
            assert_eq!(first, second);
            assert_eq!(unix_mode(&first), after);
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_failed_tightening_keeps_the_reused_link() {
        let directory = tempdir();
        let writer = SpillWriter::new(directory.path(), ToolArchiveBackend::Local);
        let path = writer
            .write(&"x".repeat(5_000), "call_f.txt", false)
            .unwrap();
        chmod(&path, 0o644);
        let handle = OpenOptions::new().read(true).open(&path).unwrap();
        tighten_reused_spill_file_with(&handle, ToolArchiveBackend::Local, |_handle, _mode| {
            Err(io::Error::other("modes unavailable"))
        });
        drop(handle);
        assert_eq!(unix_mode(&path), 0o644);
        assert_eq!(
            writer
                .write(&"x".repeat(5_000), "call_f.txt", false)
                .unwrap(),
            path
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_spill_candidate_is_refused() {
        let directory = tempdir();
        let spill_dir = directory.path().join("spillover");
        fs::create_dir_all(&spill_dir).unwrap();
        let outside = directory.path().join("outside.txt");
        fs::write(&outside, b"outside").unwrap();
        let candidate = spill_dir.join("call_symlink.txt");
        symlink(&outside, &candidate).unwrap();

        let error = SpillWriter::new(spill_dir, ToolArchiveBackend::Local)
            .write("replacement", "call_symlink.txt", false)
            .unwrap_err();
        assert!(matches!(error, SpillError::SymlinkRefused(_)));
        assert_eq!(fs::read(outside).unwrap(), b"outside");
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_export_target_is_refused() {
        let directory = tempdir();
        let output = directory.path().join("exports");
        fs::create_dir_all(&output).unwrap();
        let outside = directory.path().join("outside.md");
        fs::write(&outside, b"outside").unwrap();
        let file_name = safe_session_filename("session", "Title", "md").unwrap();
        symlink(&outside, &output.join(&file_name)).unwrap();

        let error = write_session_export(&output, "session", "Title", "md", "body").unwrap_err();
        assert!(
            matches!(
                &error,
                SessionFileError::Io(cause)
                    if cause.raw_os_error().is_some()
                        && cause.kind() != io::ErrorKind::NotFound
            ),
            "expected the planted symlink to be refused, got {error}"
        );
        assert_eq!(fs::read(&outside).unwrap(), b"outside");

        fs::remove_file(output.join(&file_name)).unwrap();
        let written = write_session_export(&output, "session", "Title", "md", "body").unwrap();
        assert_eq!(fs::read_to_string(written).unwrap(), "body");
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_rescue_target_is_refused() {
        let directory = tempdir();
        let sessions = directory.path().join("sessions");
        fs::create_dir_all(&sessions).unwrap();
        let outside = directory.path().join("outside.jsonl");
        fs::write(&outside, b"outside\n").unwrap();
        symlink(&outside, &sessions.join("s1.jsonl")).unwrap();

        let error = divert_session_transcript_jsonl("s1", &[json!({"role": "user"})], &sessions)
            .unwrap_err();
        assert!(
            error.raw_os_error().is_some() && error.kind() != io::ErrorKind::NotFound,
            "expected symlink refusal OS error, got {error}"
        );
        assert_eq!(fs::read(&outside).unwrap(), b"outside\n");

        fs::remove_file(sessions.join("s1.jsonl")).unwrap();
        let written = divert_session_transcript_jsonl("s1", &[json!({"role": "user"})], &sessions)
            .unwrap()
            .unwrap();
        assert_eq!(written.parent(), Some(sessions.as_path()));
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_token_file_and_directory_are_refused() {
        let directory = tempdir();
        let home = directory.path().join("home");
        let storage = OAuthSignInStorage::new(&home, "mail", None);
        fs::create_dir_all(storage.token_path().parent().unwrap()).unwrap();
        let outside = directory.path().join("outside.json");
        fs::write(&outside, b"outside").unwrap();
        symlink(&outside, storage.token_path()).unwrap();

        assert!(
            storage
                .save_sign_in(&StoredOAuthSignIn::new("mail.read"))
                .is_err()
        );
        assert_eq!(fs::read(&outside).unwrap(), b"outside");

        // A symlinked token directory is refused by the walk, and nothing is
        // written through it.
        let linked_home = directory.path().join("linked-home");
        let real = directory.path().join("real");
        fs::create_dir_all(&real).unwrap();
        fs::create_dir_all(&linked_home).unwrap();
        symlink(&real, &linked_home.join("mcp-tokens")).unwrap();
        let linked = OAuthSignInStorage::new(&linked_home, "mail", None);
        assert!(
            linked
                .save_sign_in(&StoredOAuthSignIn::new("mail.read"))
                .is_err()
        );
        assert_eq!(fs::read_dir(&real).unwrap().count(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn rescued_and_oauth_directories_are_owner_only() {
        let directory = tempdir();
        let sessions = directory.path().join("home").join("sessions");
        divert_session_transcript_jsonl("s1", &[json!({"role": "user"})], &sessions)
            .unwrap()
            .unwrap();
        assert_eq!(unix_mode(&sessions), 0o700);

        let home = directory.path().join("other-home");
        let storage = OAuthSignInStorage::new(&home, "mail", None);
        storage
            .save_sign_in(&StoredOAuthSignIn::new("mail.read"))
            .unwrap();
        assert_eq!(unix_mode(&home.join("mcp-tokens")), 0o700);
    }

    #[cfg(unix)]
    #[test]
    fn prune_originals_follow_the_backend_mode_policy() {
        let directory = tempdir();
        for (backend, owner_only) in [
            (ToolArchiveBackend::Local, true),
            (ToolArchiveBackend::Ssh, true),
            (ToolArchiveBackend::Docker, false),
        ] {
            let spill_dir = directory.path().join(format!("pruned-{backend:?}"));
            let path = write_pruned_original(
                &spill_dir,
                backend,
                &"x".repeat(5_000),
                "session id",
                "terminal",
                "call_1",
            )
            .unwrap();
            if owner_only {
                assert_eq!(unix_mode(&path), OWNER_ONLY_SPILL_MODE);
            } else {
                // The Docker backend opens with 0o666 and lets the process
                // umask decide, so compare against a reference file created
                // the same way instead of one fixed value.
                let reference = spill_dir.join("reference.txt");
                {
                    use std::os::unix::fs::OpenOptionsExt;

                    fs::OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .mode(CONTAINER_READABLE_SPILL_MODE)
                        .open(&reference)
                        .unwrap();
                }
                assert_eq!(unix_mode(&path), unix_mode(&reference));
            }
        }
    }

    #[test]
    fn inline_media_is_bounded_and_never_empty() {
        let directory = tempdir();
        let raw = [1_u8; 1024];
        for encoded in [false, true] {
            let case_dir = directory.path().join(if encoded { "b64" } else { "raw" });
            let kept = if encoded {
                let body = base64::engine::general_purpose::STANDARD.encode(raw);
                save_inline_b64(&case_dir, &body, "image", "png", 1024, "Image").unwrap()
            } else {
                save_inline_raw(&case_dir, &raw, "video", "mp4", 1024, "Video").unwrap()
            };
            assert_eq!(fs::metadata(kept).unwrap().len(), 1024);
            for size in [1025, 4096] {
                let error = if encoded {
                    let body = base64::engine::general_purpose::STANDARD.encode(vec![1_u8; size]);
                    save_inline_b64(&case_dir, &body, "image", "png", 1024, "Image").unwrap_err()
                } else {
                    save_inline_raw(&case_dir, &vec![1_u8; size], "video", "mp4", 1024, "Video")
                        .unwrap_err()
                };
                assert!(matches!(error, MediaCacheError::TooLarge { .. }));
            }
            let empty = if encoded {
                save_inline_b64(&case_dir, "", "image", "png", 1024, "Image").unwrap_err()
            } else {
                save_inline_raw(&case_dir, &[], "video", "mp4", 1024, "Video").unwrap_err()
            };
            assert!(matches!(empty, MediaCacheError::Empty { .. }));
            assert_eq!(fs::read_dir(case_dir).unwrap().count(), 1);
        }
    }

    #[test]
    fn oversized_base64_is_refused_before_decoding() {
        let directory = tempdir();
        let cache_dir = directory.path().join("oversize");
        let max_bytes: usize = 1024;
        let max_encoded = max_bytes.div_ceil(3) * 4;
        for body in [
            "!".repeat(max_encoded + 1),
            base64::engine::general_purpose::STANDARD.encode(vec![1_u8; max_bytes + 1]),
        ] {
            let error =
                save_inline_b64(&cache_dir, &body, "image", "png", max_bytes, "Image").unwrap_err();
            assert!(matches!(error, MediaCacheError::TooLarge { .. }));
            assert!(!cache_dir.exists());
        }
        // A body of only non-alphabet characters decodes to nothing, exactly
        // like Python's b64decode, and is refused as empty.
        let error = save_inline_b64(
            &cache_dir,
            &"!".repeat(max_encoded),
            "image",
            "png",
            max_bytes,
            "Image",
        )
        .unwrap_err();
        assert!(matches!(error, MediaCacheError::Empty { .. }));
        assert!(!cache_dir.exists());
    }

    #[test]
    fn base64_leniency_matches_python_b64decode() {
        let directory = tempdir();
        // Whitespace and non-alphabet characters are discarded, padding is
        // optional, and noncanonical trailing bits are accepted.
        let cases: &[(&str, &[u8])] = &[
            ("AQ==\n", &[1_u8]),
            (" AQI=\n! ", &[1_u8, 2]),
            ("AR==", &[1_u8]),
            ("AQE", &[1_u8, 1]),
        ];
        for (index, (body, expected)) in cases.iter().enumerate() {
            let case_dir = directory.path().join(format!("lenient-{index}"));
            let kept = save_inline_b64(&case_dir, body, "image", "png", 1024, "Image").unwrap();
            assert_eq!(fs::read(kept).unwrap(), expected.to_vec());
        }
        let error = save_inline_b64(
            &directory.path().join("invalid"),
            "A",
            "image",
            "png",
            1024,
            "Image",
        )
        .unwrap_err();
        assert!(matches!(error, MediaCacheError::InvalidBase64));
    }

    #[test]
    fn a_large_inline_image_gets_the_inline_cache_cap() {
        let directory = tempdir();
        let size = 30 * 1024 * 1024;
        let raw = vec![0_u8; size];
        let encoded = base64::engine::general_purpose::STANDARD.encode(raw);
        let path = save_b64_image(directory.path(), &encoded).unwrap();
        assert_eq!(
            fs::metadata(&path).unwrap().len(),
            u64::try_from(size).unwrap()
        );
        assert_eq!(
            path.parent(),
            Some(image_cache_dir(directory.path()).as_path())
        );
    }

    #[test]
    fn default_media_wrappers_use_the_kind_directories() {
        let directory = tempdir();
        let image = base64::engine::general_purpose::STANDARD.encode([1_u8, 2, 3]);
        let image_path = save_b64_image(directory.path(), &image).unwrap();
        assert_eq!(
            image_path.parent(),
            Some(image_cache_dir(directory.path()).as_path())
        );
        let video_path = save_bytes_video(directory.path(), &[4_u8, 5, 6]).unwrap();
        assert_eq!(
            video_path.parent(),
            Some(video_cache_dir(directory.path()).as_path())
        );
        let encoded_video = base64::engine::general_purpose::STANDARD.encode([7_u8, 8]);
        let video_path = save_b64_video(directory.path(), &encoded_video).unwrap();
        assert_eq!(
            video_path.parent(),
            Some(video_cache_dir(directory.path()).as_path())
        );
    }
}
