//! Wave 11 Lane 11A security and authentication hardening.
//!
//! Pure Rust ports of the upstream security fixes in `64f438a4f22..452c9a55570`.
//! Every helper is fail-closed and deliberately keeps secrets out of error
//! messages and `Debug` output.

#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io::{self, Read as _, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard};

use regex::Regex;
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

use crate::{Redactor, SecurityViolation};

#[cfg(unix)]
use std::os::fd::AsFd;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

// ---------------------------------------------------------------------------
// Mattermost attachment file IDs
// ---------------------------------------------------------------------------

/// Allowed character description for a Mattermost file id.
pub const MATTERMOST_FILE_ID_CHARSET: &str = "A-Za-z0-9_-";

/// Whether `file_id` is one safe path segment for the two authenticated
/// Mattermost REST requests (`files/{id}/info` and `files/{id}`).
///
/// The upstream allowlist is `[A-Za-z0-9_-]+` and must match the whole string.
/// Dot segments, percent escapes, slashes, query characters, whitespace, and
/// non-ASCII text are all refused before any token-carrying request is made.
#[must_use]
pub fn is_valid_mattermost_file_id(file_id: &str) -> bool {
    !file_id.is_empty()
        && file_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
}

/// Validate a Mattermost file id, returning it unchanged on success.
///
/// # Errors
///
/// Returns [`SecurityViolation::PathEscape`] when the id is not one plain
/// allowlisted path segment.
pub fn validate_mattermost_file_id(file_id: &str) -> Result<&str, SecurityViolation> {
    if is_valid_mattermost_file_id(file_id) {
        Ok(file_id)
    } else {
        Err(SecurityViolation::PathEscape(
            "malformed Mattermost file id".to_owned(),
        ))
    }
}

/// Keep only valid Mattermost file ids, preserving order.
#[must_use]
pub fn filter_valid_mattermost_file_ids<'a>(file_ids: &[&'a str]) -> Vec<&'a str> {
    file_ids
        .iter()
        .copied()
        .filter(|file_id| is_valid_mattermost_file_id(file_id))
        .collect()
}

// ---------------------------------------------------------------------------
// Google Chat OAuth token directory permissions
// ---------------------------------------------------------------------------

/// Owner-only mode for a Hermes token directory.
pub const GOOGLE_CHAT_TOKEN_DIR_MODE: u32 = 0o700;

/// Owner-only mode for an OAuth token file.
pub const GOOGLE_CHAT_TOKEN_FILE_MODE: u32 = 0o600;

/// Legacy pending OAuth file name directly inside `HERMES_HOME`.
pub const GOOGLE_CHAT_PENDING_OAUTH_FILE: &str = "google_chat_user_oauth_pending.json";

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Filesystem error for Google Chat token handling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenDirError {
    /// A symbolic link was found where a real token directory or file belongs.
    Symlink(PathBuf),
    /// The path exists but is not a directory.
    NotDirectory(PathBuf),
    /// The filesystem operation failed.
    Io {
        /// Affected path.
        path: PathBuf,
        /// Stable error kind.
        kind: io::ErrorKind,
        /// Human-readable message without file contents.
        message: String,
    },
}

impl fmt::Display for TokenDirError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Symlink(path) => {
                write!(
                    formatter,
                    "refusing symbolic link token path: {}",
                    path.display()
                )
            }
            Self::NotDirectory(path) => {
                write!(
                    formatter,
                    "token path is not a directory: {}",
                    path.display()
                )
            }
            Self::Io {
                path,
                kind,
                message,
            } => write!(
                formatter,
                "token path {} failed ({kind:?}): {message}",
                path.display()
            ),
        }
    }
}

impl std::error::Error for TokenDirError {}

fn token_io_error(path: &Path, error: &io::Error) -> TokenDirError {
    TokenDirError::Io {
        path: path.to_path_buf(),
        kind: error.kind(),
        message: error.to_string(),
    }
}

fn metadata_is_link(metadata: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        // FILE_ATTRIBUTE_REPARSE_POINT
        metadata.file_type().is_symlink() || (metadata.file_attributes() & 0x0400) != 0
    }
    #[cfg(not(windows))]
    {
        metadata.file_type().is_symlink()
    }
}

fn normal_component_count(path: &Path) -> usize {
    path.components()
        .filter(|component| matches!(component, Component::Normal(_)))
        .count()
}

/// Refuse a symbolic link at the target directory or below the first path level.
///
/// The first-level allowance keeps platform roots such as macOS `/var` working
/// while rejecting a linked token directory or a linked parent below `/tmp`.
fn reject_token_dir_symlinks(dir: &Path) -> Result<(), TokenDirError> {
    let mut current = PathBuf::new();
    let mut depth = 0_usize;
    for component in dir.components() {
        match component {
            Component::Prefix(prefix) => current.push(prefix.as_os_str()),
            Component::RootDir => current.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => current.push(".."),
            Component::Normal(name) => {
                current.push(name);
                depth += 1;
                match fs::symlink_metadata(&current) {
                    Ok(metadata) => {
                        if metadata_is_link(&metadata) && depth > 1 {
                            return Err(TokenDirError::Symlink(current));
                        }
                    }
                    Err(error) if error.kind() == io::ErrorKind::NotFound => break,
                    Err(error) => return Err(token_io_error(&current, &error)),
                }
            }
        }
    }
    Ok(())
}

fn canonical_or_raw(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Whether `dir` is a real Hermes home whose mode should be narrowed to `0o700`.
///
/// Mirrors upstream `secure_parent_dir`: `/`, a top-level directory, and the
/// install tree are left alone (a misresolved `HERMES_HOME` pointing at the
/// install tree must not lose traversal for other accounts).
#[must_use]
pub fn should_narrow_token_directory(dir: &Path, install_root: Option<&Path>) -> bool {
    if normal_component_count(dir) < 2 {
        return false;
    }
    if let Some(install_root) = install_root {
        let resolved = canonical_or_raw(dir);
        let install = canonical_or_raw(install_root);
        if resolved == install || resolved.starts_with(&install) {
            return false;
        }
    }
    true
}

/// Enforce the Google Chat token directory policy.
///
/// Symlinks at the token directory (or a parent below the first path level) are
/// refused. On Unix a real Hermes home is narrowed to mode `0o700`; `/`, a
/// top-level directory, and the install tree keep their existing mode.
///
/// # Errors
///
/// Returns [`TokenDirError`] when the path is a symlink, is not a directory, or
/// a filesystem operation fails.
pub fn secure_google_chat_token_dir(
    dir: &Path,
    install_root: Option<&Path>,
) -> Result<(), TokenDirError> {
    reject_token_dir_symlinks(dir)?;
    let metadata = fs::symlink_metadata(dir).map_err(|error| token_io_error(dir, &error))?;
    if metadata_is_link(&metadata) {
        return Err(TokenDirError::Symlink(dir.to_path_buf()));
    }
    if !metadata.is_dir() {
        return Err(TokenDirError::NotDirectory(dir.to_path_buf()));
    }
    if !should_narrow_token_directory(dir, install_root) {
        return Ok(());
    }
    #[cfg(unix)]
    {
        let wanted = fs::Permissions::from_mode(GOOGLE_CHAT_TOKEN_DIR_MODE);
        fs::set_permissions(dir, wanted).map_err(|error| token_io_error(dir, &error))?;
    }
    Ok(())
}

fn ensure_regular_target_not_symlink(path: &Path) -> Result<(), TokenDirError> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => {
            if metadata_is_link(&metadata) {
                Err(TokenDirError::Symlink(path.to_path_buf()))
            } else if !metadata.is_file() {
                Err(TokenDirError::Io {
                    path: path.to_path_buf(),
                    kind: io::ErrorKind::InvalidInput,
                    message: "token target is not a regular file".to_owned(),
                })
            } else {
                Ok(())
            }
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(token_io_error(path, &error)),
    }
}

fn unique_temp_sibling(path: &Path) -> PathBuf {
    let counter = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("oauth");
    let temp_name = format!(".{name}.{}.{}.tmp", std::process::id(), counter);
    path.with_file_name(temp_name)
}

fn create_private_temp_file(path: &Path) -> Result<(PathBuf, fs::File), TokenDirError> {
    let temp = unique_temp_sibling(path);
    #[cfg(unix)]
    {
        use rustix::fs::{CWD, Mode, OFlags, fchmod, openat};
        let fd = openat(
            CWD,
            &temp,
            OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::from_raw_mode(GOOGLE_CHAT_TOKEN_FILE_MODE),
        )
        .map_err(|error| token_io_error(&temp, &io::Error::from(error)))?;
        let file = fs::File::from(fd);
        fchmod(
            file.as_fd(),
            Mode::from_raw_mode(GOOGLE_CHAT_TOKEN_FILE_MODE),
        )
        .map_err(|error| token_io_error(&temp, &io::Error::from(error)))?;
        Ok((temp, file))
    }
    #[cfg(not(unix))]
    {
        let file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)
            .map_err(|error| token_io_error(&temp, &error))?;
        Ok((temp, file))
    }
}

/// Atomically write a Google Chat OAuth JSON file with `0o600` permissions and
/// a securely owned parent directory.
///
/// The parent directory is checked with [`secure_google_chat_token_dir`]; a
/// symbolic link at the target or the temporary file is never followed.
///
/// # Errors
///
/// Returns [`TokenDirError`] on a symlink, invalid parent directory, or
/// filesystem failure. The temporary file is removed on every error path.
pub fn write_google_chat_private_json(
    path: &Path,
    data: &str,
    install_root: Option<&Path>,
) -> Result<(), TokenDirError> {
    let parent = path.parent().ok_or_else(|| TokenDirError::Io {
        path: path.to_path_buf(),
        kind: io::ErrorKind::InvalidInput,
        message: "token path has no parent directory".to_owned(),
    })?;
    secure_google_chat_token_dir(parent, install_root)?;
    ensure_regular_target_not_symlink(path)?;
    let (temp, mut file) = create_private_temp_file(path)?;
    let prepare_result = (|| -> Result<(), TokenDirError> {
        file.write_all(data.as_bytes())
            .map_err(|error| token_io_error(&temp, &error))?;
        file.sync_all()
            .map_err(|error| token_io_error(&temp, &error))?;
        #[cfg(unix)]
        {
            use rustix::fs::{Mode, fchmod};
            fchmod(
                file.as_fd(),
                Mode::from_raw_mode(GOOGLE_CHAT_TOKEN_FILE_MODE),
            )
            .map_err(|error| token_io_error(&temp, &io::Error::from(error)))?;
        }
        ensure_regular_target_not_symlink(path)?;
        Ok(())
    })();
    drop(file);
    if let Err(error) = prepare_result {
        let _ = fs::remove_file(&temp);
        return Err(error);
    }
    if let Err(error) = publish_temp_file(&temp, path) {
        let _ = fs::remove_file(&temp);
        return Err(error);
    }
    #[cfg(unix)]
    {
        let _ = fs::set_permissions(
            path,
            fs::Permissions::from_mode(GOOGLE_CHAT_TOKEN_FILE_MODE),
        );
    }
    Ok(())
}

fn publish_temp_file(temp: &Path, target: &Path) -> Result<(), TokenDirError> {
    match fs::rename(temp, target) {
        Ok(()) => Ok(()),
        Err(error) => {
            #[cfg(windows)]
            {
                // Windows rename cannot replace an existing destination.
                let existing_is_safe = match fs::symlink_metadata(target) {
                    Ok(metadata) => !metadata_is_link(&metadata) && metadata.is_file(),
                    Err(metadata_error) if metadata_error.kind() == io::ErrorKind::NotFound => {
                        false
                    }
                    Err(metadata_error) => return Err(token_io_error(target, &metadata_error)),
                };
                if existing_is_safe {
                    fs::remove_file(target)
                        .map_err(|remove_error| token_io_error(target, &remove_error))?;
                    return fs::rename(temp, target)
                        .map_err(|rename_error| token_io_error(target, &rename_error));
                }
            }
            Err(token_io_error(target, &error))
        }
    }
}

// ---------------------------------------------------------------------------
// Speech command-template placeholders (single pass)
// ---------------------------------------------------------------------------

/// Placeholder marker internal to one render pass. Inserted values are never
/// rescanned, so a value that spells another marker stays one shell argument.
const PLACEHOLDER_MARKER_PREFIX: &str = "__HERMES_CMD_PLACEHOLDER_";
const WINDOWS_CMD_UNSAFE_CHARS: &str = "&|^<>%!\"\r\n";

/// Placeholder rendering error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlaceholderError {
    /// A value contains a cmd.exe metacharacter that cannot be escaped safely.
    UnsafeWindowsCharacters(String),
}

impl fmt::Display for PlaceholderError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsafeWindowsCharacters(chars) => write!(
                formatter,
                "command provider placeholder value contains characters cmd.exe cannot quote safely: {chars:?}"
            ),
        }
    }
}

impl std::error::Error for PlaceholderError {}

/// The shell quote active immediately before `position` (a byte offset into
/// `template`), or `None` when outside quotes.
#[must_use]
pub fn shell_quote_context(template: &str, position: usize) -> Option<char> {
    let mut quote = None;
    let mut escaped = false;
    let mut chars = template.char_indices().peekable();
    while let Some((index, character)) = chars.next() {
        if index >= position {
            break;
        }
        match quote {
            Some('\'') => {
                if character == '\'' {
                    quote = None;
                }
            }
            Some('"') => {
                if escaped {
                    escaped = false;
                } else if character == '\\' {
                    escaped = true;
                } else if character == '"' {
                    quote = None;
                }
            }
            Some(_) => {}
            None => {
                if character == '\'' || character == '"' {
                    quote = Some(character);
                } else if character == '\\' {
                    let _ = chars.next();
                }
            }
        }
    }
    quote
}

fn is_windows_os(os_name: Option<&str>) -> bool {
    os_name.map_or(cfg!(windows), |name| name == "nt")
}

fn shlex_quote(value: &str) -> String {
    if value.is_empty() {
        return "''".to_owned();
    }
    let safe = value.bytes().all(|byte| {
        byte.is_ascii_alphanumeric()
            || matches!(
                byte,
                b'_' | b'@' | b'%' | b'+' | b'=' | b':' | b',' | b'.' | b'/' | b'-'
            )
    });
    if safe {
        return value.to_owned();
    }
    format!("'{}'", value.replace('\'', "'\"'\"'"))
}

fn windows_list2cmdline_arg(value: &str) -> String {
    if value.is_empty() {
        return "\"\"".to_owned();
    }
    if !value.contains([' ', '\t']) {
        return value.to_owned();
    }
    let mut output = String::from("\"");
    let mut backslashes = 0_usize;
    for character in value.chars() {
        if character == '\\' {
            backslashes += 1;
        } else if character == '"' {
            for _ in 0..=backslashes * 2 {
                output.push('\\');
            }
            output.push('"');
            backslashes = 0;
        } else {
            for _ in 0..backslashes {
                output.push('\\');
            }
            backslashes = 0;
            output.push(character);
        }
    }
    for _ in 0..(backslashes * 2) {
        output.push('\\');
    }
    output.push('"');
    output
}

/// Quote one placeholder value for the shell quote context of its position.
///
/// # Errors
///
/// On Windows (`os_name = Some("nt")`, or the host when `None`) a value holding
/// a cmd.exe metacharacter is refused.
pub fn quote_command_placeholder(
    value: &str,
    quote_context: Option<char>,
    os_name: Option<&str>,
) -> Result<String, PlaceholderError> {
    let windows = is_windows_os(os_name);
    if windows {
        let mut unsafe_chars: Vec<char> = value
            .chars()
            .filter(|character| WINDOWS_CMD_UNSAFE_CHARS.contains(*character))
            .collect();
        unsafe_chars.sort_unstable();
        unsafe_chars.dedup();
        if !unsafe_chars.is_empty() {
            let joined: String = unsafe_chars.into_iter().collect();
            return Err(PlaceholderError::UnsafeWindowsCharacters(joined));
        }
    }
    if quote_context == Some('\'') {
        return Ok(value.replace('\'', "'\\''"));
    }
    if quote_context == Some('"') {
        if windows {
            let trailing = value.len() - value.trim_end_matches('\\').len();
            let mut output = value.to_owned();
            for _ in 0..trailing {
                output.push('\\');
            }
            return Ok(output);
        }
        return Ok(value
            .replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('$', "\\$")
            .replace('`', "\\`"));
    }
    if windows {
        Ok(windows_list2cmdline_arg(value))
    } else {
        Ok(shlex_quote(value))
    }
}

fn placeholder_match_at(
    template: &str,
    index: usize,
    names: &BTreeSet<&str>,
    windows: bool,
) -> Option<(String, usize)> {
    let prefix_char = template[..index].chars().next_back();
    if prefix_char == Some('$') {
        return None;
    }
    if !windows && prefix_char == Some('\\') {
        return None;
    }
    let rest = template.get(index..)?;
    if prefix_char == Some('{') || rest.starts_with("{{") {
        return None;
    }
    let after_open = rest.strip_prefix('{')?;
    let end = after_open.find('}')?;
    let name = &after_open[..end];
    if names.contains(name) {
        Some((name.to_owned(), 1 + end + 1))
    } else {
        None
    }
}

/// Render `{name}` placeholders quote-aware in a single pass.
///
/// A placeholder value is never scanned again after insertion: a value that
/// spells another placeholder marker cannot pull that other value into its own
/// quote context. On POSIX a placeholder directly preceded by a backslash stays
/// literal; `{{`/`}}` escape to single braces after placeholder insertion.
///
/// # Errors
///
/// Propagates [`quote_command_placeholder`] errors.
pub fn render_command_template(
    command_template: &str,
    placeholders: &BTreeMap<String, String>,
    os_name: Option<&str>,
) -> Result<String, PlaceholderError> {
    let windows = is_windows_os(os_name);
    let names: BTreeSet<&str> = placeholders.keys().map(String::as_str).collect();
    let mut replacements: BTreeMap<String, String> = BTreeMap::new();
    let mut rendered = String::with_capacity(command_template.len());
    let mut cursor = 0_usize;
    while cursor < command_template.len() {
        if command_template[cursor..].starts_with('{')
            && let Some((name, consumed)) =
                placeholder_match_at(command_template, cursor, &names, windows)
        {
            let token = format!("{PLACEHOLDER_MARKER_PREFIX}{}__", replacements.len());
            let value = placeholders.get(&name).map_or("", String::as_str);
            let quoted = quote_command_placeholder(
                value,
                shell_quote_context(command_template, cursor),
                os_name,
            )?;
            replacements.insert(token.clone(), quoted);
            rendered.push_str(&token);
            cursor += consumed;
            continue;
        }
        let Some(character) = command_template[cursor..].chars().next() else {
            break;
        };
        rendered.push(character);
        cursor += character.len_utf8();
    }
    let rendered = rendered.replace("{{", "{").replace("}}", "}");
    Ok(substitute_placeholder_markers(&rendered, &replacements))
}

fn marker_at(text: &str, start: usize) -> Option<usize> {
    let rest = text.get(start..)?;
    let after_prefix = rest.strip_prefix(PLACEHOLDER_MARKER_PREFIX)?;
    let digit_count = after_prefix.bytes().take_while(u8::is_ascii_digit).count();
    if digit_count == 0 {
        return None;
    }
    let after_digits = after_prefix.get(digit_count..)?;
    if !after_digits.starts_with("__") {
        return None;
    }
    Some(start + PLACEHOLDER_MARKER_PREFIX.len() + digit_count + 2)
}

fn substitute_placeholder_markers(
    rendered: &str,
    replacements: &BTreeMap<String, String>,
) -> String {
    let mut output = String::with_capacity(rendered.len());
    let mut cursor = 0_usize;
    while cursor < rendered.len() {
        if rendered[cursor..].starts_with(PLACEHOLDER_MARKER_PREFIX)
            && let Some(end) = marker_at(rendered, cursor)
        {
            let token = &rendered[cursor..end];
            if let Some(replacement) = replacements.get(token) {
                output.push_str(replacement);
            } else {
                output.push_str(token);
            }
            cursor = end;
            continue;
        }
        let Some(character) = rendered[cursor..].chars().next() else {
            break;
        };
        output.push(character);
        cursor += character.len_utf8();
    }
    output
}

// ---------------------------------------------------------------------------
// Env credential refresh under one credential lock
// ---------------------------------------------------------------------------

/// One consistent client/credential pair. `Debug` never prints the key or URL.
#[derive(Clone)]
pub struct CredentialPair {
    base_url: Option<String>,
    api_key: Zeroizing<String>,
    client: String,
}

impl CredentialPair {
    /// Construct a credential pair.
    #[must_use]
    pub fn new(
        base_url: Option<String>,
        api_key: impl Into<String>,
        client: impl Into<String>,
    ) -> Self {
        Self {
            base_url,
            api_key: Zeroizing::new(api_key.into()),
            client: client.into(),
        }
    }

    /// Configured base URL, if any.
    #[must_use]
    pub fn base_url(&self) -> Option<&str> {
        self.base_url.as_deref()
    }

    /// Current API key.
    #[must_use]
    pub fn api_key(&self) -> &str {
        self.api_key.as_str()
    }

    /// Client identity built for the current key.
    #[must_use]
    pub fn client(&self) -> &str {
        &self.client
    }

    fn matches(&self, base_url: Option<&str>, api_key: &str) -> bool {
        self.base_url.as_deref() == base_url && self.api_key.as_str() == api_key
    }
}

impl fmt::Debug for CredentialPair {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CredentialPair")
            .field(
                "base_url",
                &self
                    .base_url
                    .as_deref()
                    .map(|url| Redactor::redact_text(url, None)),
            )
            .field("api_key", &"[REDACTED]")
            .field("client", &"[REDACTED]")
            .finish()
    }
}

/// Immutable snapshot read under the credential lock.
#[derive(Clone)]
pub struct CredentialSnapshot {
    pair: CredentialPair,
    generation: u64,
}

impl CredentialSnapshot {
    /// Current base URL.
    #[must_use]
    pub fn base_url(&self) -> Option<&str> {
        self.pair.base_url()
    }

    /// Current API key.
    #[must_use]
    pub fn api_key(&self) -> &str {
        self.pair.api_key()
    }

    /// Client paired with the current key.
    #[must_use]
    pub fn client(&self) -> &str {
        self.pair.client()
    }

    /// Monotonic credential generation.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }
}

impl fmt::Debug for CredentialSnapshot {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CredentialSnapshot")
            .field("generation", &self.generation)
            .field("pair", &self.pair)
            .finish()
    }
}

/// Result of adopting an environment credential edit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CredentialAdoption {
    /// Nothing changed; the existing client/key pair stays.
    Unchanged,
    /// Both the key and its replaced client were published atomically.
    Adopted {
        /// New credential generation.
        generation: u64,
    },
}

/// Credential refresh error; never carries secret material.
#[derive(Clone, PartialEq, Eq)]
pub enum CredentialRefreshError {
    /// The client replacement callback failed; the old pair was kept.
    ClientReplacementFailed(String),
    /// The candidate key was empty.
    EmptyApiKey,
}

impl fmt::Debug for CredentialRefreshError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ClientReplacementFailed(_) => formatter
                .debug_tuple("ClientReplacementFailed")
                .field(&"[REDACTED]")
                .finish(),
            Self::EmptyApiKey => formatter.write_str("EmptyApiKey"),
        }
    }
}

impl fmt::Display for CredentialRefreshError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ClientReplacementFailed(cause) => {
                write!(formatter, "client replacement failed: {cause}")
            }
            Self::EmptyApiKey => formatter.write_str("candidate API key is empty"),
        }
    }
}

impl std::error::Error for CredentialRefreshError {}

struct CredentialRefreshState {
    pair: CredentialPair,
    generation: u64,
}

/// Serializes environment credential adoption while keeping state reads free.
///
/// Refreshes are serialized by a separate guard, so a caller's
/// `replace_client` callback never runs while the non-reentrant state mutex is
/// held. The callback can therefore call [`CredentialRefreshCoordinator::snapshot`]
/// (or format the coordinator with `Debug`) without deadlocking, and other
/// threads keep reading the last published pair until the new key and client
/// are published together. A failed replacement leaves the old pair untouched
/// instead of publishing a partial update.
pub struct CredentialRefreshCoordinator {
    inner: Mutex<CredentialRefreshState>,
    refresh: Mutex<()>,
}

impl CredentialRefreshCoordinator {
    /// Create a coordinator with the initial credential pair.
    #[must_use]
    pub fn new(
        base_url: Option<String>,
        api_key: impl Into<String>,
        client: impl Into<String>,
    ) -> Self {
        Self {
            inner: Mutex::new(CredentialRefreshState {
                pair: CredentialPair::new(base_url, api_key, client),
                generation: 1,
            }),
            refresh: Mutex::new(()),
        }
    }

    fn lock_state(&self) -> MutexGuard<'_, CredentialRefreshState> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn lock_refresh(&self) -> MutexGuard<'_, ()> {
        self.refresh
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Read the key and client together under the credential lock.
    #[must_use]
    pub fn snapshot(&self) -> CredentialSnapshot {
        let state = self.lock_state();
        CredentialSnapshot {
            pair: state.pair.clone(),
            generation: state.generation,
        }
    }

    /// Run `read` while holding the credential lock.
    pub fn with_consistent<R>(&self, read: impl FnOnce(&CredentialSnapshot) -> R) -> R {
        let state = self.lock_state();
        let snapshot = CredentialSnapshot {
            pair: state.pair.clone(),
            generation: state.generation,
        };
        read(&snapshot)
    }

    /// Adopt environment credentials with serialized publication.
    ///
    /// Refreshes are serialized by a separate guard. `replace_client` runs
    /// without the state mutex held and receives the candidate API key; it
    /// returns the replacement client identity. Only after it succeeds are the
    /// new key and client published together. On error the old pair remains
    /// visible and no secret is included in the error.
    ///
    /// # Errors
    ///
    /// Returns [`CredentialRefreshError`] when the candidate key is empty or the
    /// replacement callback fails.
    pub fn adopt_credentials(
        &self,
        new_base_url: Option<String>,
        new_api_key: Option<String>,
        replace_client: impl FnOnce(&str) -> Result<String, String>,
    ) -> Result<CredentialAdoption, CredentialRefreshError> {
        let _refresh_guard = self.lock_refresh();
        let no_change_requested = new_base_url.is_none() && new_api_key.is_none();
        let (candidate_base, candidate_key) = {
            let state = self.lock_state();
            let candidate_base = new_base_url.or_else(|| state.pair.base_url().map(str::to_owned));
            let candidate_key = new_api_key.unwrap_or_else(|| state.pair.api_key().to_owned());
            if no_change_requested
                || state
                    .pair
                    .matches(candidate_base.as_deref(), &candidate_key)
            {
                return Ok(CredentialAdoption::Unchanged);
            }
            if candidate_key.is_empty() {
                return Err(CredentialRefreshError::EmptyApiKey);
            }
            (candidate_base, candidate_key)
        };
        let client = replace_client(&candidate_key).map_err(|cause| {
            let redacted = Redactor::redact_text(&cause, None);
            let redacted = if candidate_key.is_empty() {
                redacted
            } else {
                redacted.replace(&candidate_key, "[REDACTED]")
            };
            CredentialRefreshError::ClientReplacementFailed(redacted)
        })?;
        let mut state = self.lock_state();
        state.pair = CredentialPair::new(candidate_base, candidate_key, client);
        state.generation = state.generation.saturating_add(1);
        let generation = state.generation;
        Ok(CredentialAdoption::Adopted { generation })
    }
}

impl fmt::Debug for CredentialRefreshCoordinator {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CredentialRefreshCoordinator")
            .field("snapshot", &self.snapshot())
            .finish()
    }
}

/// Read one simple `.env` assignment without echoing the value in errors.
///
/// Supports optional `export `, single/double quoted values, and trailing
/// comments on unquoted values. Returns `None` when absent or malformed.
#[must_use]
pub fn read_dotenv_value(env_text: &str, key: &str) -> Option<String> {
    for raw_line in env_text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("export ").map_or(line, str::trim_start);
        let Some((name, value)) = line.split_once('=') else {
            continue;
        };
        if name.trim() != key {
            continue;
        }
        let value = value.trim();
        if let Some(rest) = value.strip_prefix('"') {
            let end = rest.find('"')?;
            return Some(rest[..end].to_owned());
        }
        if let Some(rest) = value.strip_prefix('\'') {
            let end = rest.find('\'')?;
            return Some(rest[..end].to_owned());
        }
        let value = value
            .split_once(" #")
            .map_or(value, |(before, _)| before)
            .trim();
        return Some(value.to_owned());
    }
    None
}

// ---------------------------------------------------------------------------
// RFB client -> server framing
// ---------------------------------------------------------------------------

/// Exact length of the RFB protocol version handshake.
pub const RFB_VERSION_HEADER_BYTES: usize = 12;

/// TigerVNC's `-MaxCutText` default.
pub const RFB_MAX_CUT_TEXT: usize = 256 * 1024;

const RFB_FIXED_MESSAGES: &[(u8, usize)] = &[
    (0, 20),   // SetPixelFormat
    (3, 10),   // FramebufferUpdateRequest
    (4, 8),    // KeyEvent
    (5, 6),    // PointerEvent
    (150, 10), // EnableContinuousUpdates
];
const RFB_INPUT_TYPES: &[u8] = &[4, 5, 6, 251, 255];
const RFB_SET_ENCODINGS: u8 = 2;
const RFB_CLIENT_CUT_TEXT: u8 = 6;
const RFB_FENCE: u8 = 248;
const RFB_SET_DESKTOP_SIZE: u8 = 251;
const RFB_QEMU: u8 = 255;
const RFB_MAX_BUFFER_BYTES: usize = 1024 * 1024;

/// RFB framing error; the bridge closes the viewer socket on any error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RfbError {
    /// The 12-byte version header was malformed.
    MalformedVersion,
    /// Only RFB major version 3 is accepted.
    UnsupportedMajorVersion,
    /// Reserved for an unsupported RFB minor version.
    UnsupportedMinorVersion,
    /// ClientCutText declared a payload over the configured bound.
    ClipboardTooLarge,
    /// A QEMU sub-message other than Extended KeyEvent cannot be framed.
    UnframeableQemuSubtype(u8),
    /// Unknown client message type; forwarding blind could hide input.
    UnknownMessageType(u8),
    /// Pending stream exceeded the hard buffer bound.
    BufferLimitExceeded,
    /// A previous framing failure poisoned the stream.
    StreamFailed,
}

impl fmt::Display for RfbError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MalformedVersion => formatter.write_str("malformed RFB version"),
            Self::UnsupportedMajorVersion => formatter.write_str("unsupported RFB major version"),
            Self::UnsupportedMinorVersion => formatter.write_str("unsupported RFB minor version"),
            Self::ClipboardTooLarge => formatter.write_str("clipboard message too large"),
            Self::UnframeableQemuSubtype(subtype) => {
                write!(
                    formatter,
                    "unframeable QEMU client message sub-type {subtype}"
                )
            }
            Self::UnknownMessageType(message_type) => {
                write!(formatter, "unknown RFB client message type {message_type}")
            }
            Self::BufferLimitExceeded => formatter.write_str("RFB input buffer limit exceeded"),
            Self::StreamFailed => formatter.write_str("RFB stream failed"),
        }
    }
}

impl std::error::Error for RfbError {}

/// Client bytes that follow the exact 12-byte RFB version reply (RFC 6143).
///
/// Clients negotiating below 3.7 send only `ClientInit` after the version (1
/// byte); 3.7+ first pick a security type (2 bytes including ClientInit).
/// Anything other than an exact `RFB xxx.yyy\n` header with major 3 and a
/// three-digit minor is rejected.
///
/// # Errors
///
/// Returns [`RfbError`] for a wrong length, malformed digits/newline, or an
/// unsupported major version.
pub fn rfb_handshake_tail(version: &[u8]) -> Result<usize, RfbError> {
    if version.len() != RFB_VERSION_HEADER_BYTES {
        return Err(RfbError::MalformedVersion);
    }
    if !version.starts_with(b"RFB ")
        || version[7] != b'.'
        || version[11] != b'\n'
        || !version[4..7].iter().all(u8::is_ascii_digit)
        || !version[8..11].iter().all(u8::is_ascii_digit)
    {
        return Err(RfbError::MalformedVersion);
    }
    let major = u16::from(version[4] - b'0') * 100
        + u16::from(version[5] - b'0') * 10
        + u16::from(version[6] - b'0');
    let minor = u16::from(version[8] - b'0') * 100
        + u16::from(version[9] - b'0') * 10
        + u16::from(version[10] - b'0');
    if major != 3 {
        return Err(RfbError::UnsupportedMajorVersion);
    }
    Ok(if minor < 7 { 1 } else { 2 })
}

/// Stateful RFB client->server filter fed arbitrary chunks.
///
/// The handshake is framed by the declared version; only the lease holder may
/// send input messages (KeyEvent, PointerEvent, ClientCutText,
/// SetDesktopSize, QEMU Extended KeyEvent). Unknown or unframeable messages
/// fail closed instead of being forwarded blind.
pub struct RfbClientFilter<F: FnMut() -> bool> {
    allow_input: F,
    buffer: Vec<u8>,
    version_parsed: bool,
    handshake_left: usize,
    failed: bool,
}

impl<F: FnMut() -> bool> RfbClientFilter<F> {
    /// Create a filter with an input-permission callback.
    pub fn new(allow_input: F) -> Self {
        Self {
            allow_input,
            buffer: Vec::new(),
            version_parsed: false,
            handshake_left: RFB_VERSION_HEADER_BYTES + 2,
            failed: false,
        }
    }

    /// Feed client bytes and return bytes allowed to reach Xvnc.
    ///
    /// # Errors
    ///
    /// Returns [`RfbError`] on malformed handshakes or unframeable messages;
    /// the stream is poisoned and later calls also fail.
    pub fn feed(&mut self, chunk: &[u8]) -> Result<Vec<u8>, RfbError> {
        if self.failed {
            return Err(RfbError::StreamFailed);
        }
        if self.buffer.len().saturating_add(chunk.len()) > RFB_MAX_BUFFER_BYTES {
            self.failed = true;
            self.buffer.clear();
            return Err(RfbError::BufferLimitExceeded);
        }
        self.buffer.extend_from_slice(chunk);
        match self.process() {
            Ok(output) => Ok(output),
            Err(error) => {
                self.failed = true;
                self.buffer.clear();
                Err(error)
            }
        }
    }

    fn process(&mut self) -> Result<Vec<u8>, RfbError> {
        let mut output = Vec::new();
        if self.handshake_left > 0 {
            if !self.version_parsed {
                if self.buffer.len() < RFB_VERSION_HEADER_BYTES {
                    return Ok(output);
                }
                let tail = rfb_handshake_tail(&self.buffer[..RFB_VERSION_HEADER_BYTES])?;
                self.handshake_left = RFB_VERSION_HEADER_BYTES + tail;
                self.version_parsed = true;
            }
            let take = self.handshake_left.min(self.buffer.len());
            if take > 0 {
                let mut head = self.buffer[..take].to_vec();
                if self.handshake_left == take
                    && take >= 1
                    && let Some(last) = head.last_mut()
                {
                    *last = 1;
                }
                output.extend_from_slice(&head);
                self.buffer.drain(..take);
                self.handshake_left -= take;
            }
            if self.handshake_left > 0 {
                return Ok(output);
            }
        }
        while !self.buffer.is_empty() {
            let Some(length) = self.message_length()? else {
                break;
            };
            if self.buffer.len() < length {
                break;
            }
            let message: Vec<u8> = self.buffer.drain(..length).collect();
            let message_type = message.first().copied().unwrap_or(0);
            if RFB_INPUT_TYPES.contains(&message_type) && !(self.allow_input)() {
                continue;
            }
            output.extend_from_slice(&message);
        }
        Ok(output)
    }

    fn message_length(&self) -> Result<Option<usize>, RfbError> {
        let Some(&message_type) = self.buffer.first() else {
            return Ok(None);
        };
        if let Some(entry) = RFB_FIXED_MESSAGES
            .iter()
            .find(|entry| entry.0 == message_type)
        {
            return Ok(Some(entry.1));
        }
        match message_type {
            RFB_SET_ENCODINGS => {
                if self.buffer.len() < 4 {
                    return Ok(None);
                }
                let count = u16::from_be_bytes([self.buffer[2], self.buffer[3]]) as usize;
                Ok(Some(4 + 4 * count))
            }
            RFB_CLIENT_CUT_TEXT => {
                if self.buffer.len() < 8 {
                    return Ok(None);
                }
                let length = i32::from_be_bytes([
                    self.buffer[4],
                    self.buffer[5],
                    self.buffer[6],
                    self.buffer[7],
                ]);
                let magnitude = length.unsigned_abs() as usize;
                if magnitude > RFB_MAX_CUT_TEXT {
                    return Err(RfbError::ClipboardTooLarge);
                }
                Ok(Some(8 + magnitude))
            }
            RFB_FENCE => {
                if self.buffer.len() < 9 {
                    return Ok(None);
                }
                Ok(Some(9 + self.buffer[8] as usize))
            }
            RFB_SET_DESKTOP_SIZE => {
                if self.buffer.len() < 8 {
                    return Ok(None);
                }
                Ok(Some(8 + 16 * self.buffer[6] as usize))
            }
            RFB_QEMU => {
                if self.buffer.len() < 2 {
                    return Ok(None);
                }
                if self.buffer[1] != 0 {
                    return Err(RfbError::UnframeableQemuSubtype(self.buffer[1]));
                }
                Ok(Some(12))
            }
            _ => Err(RfbError::UnknownMessageType(message_type)),
        }
    }
}

impl<F: FnMut() -> bool> fmt::Debug for RfbClientFilter<F> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RfbClientFilter")
            .field("buffered_bytes", &self.buffer.len())
            .field("handshake_left", &self.handshake_left)
            .field("version_parsed", &self.version_parsed)
            .field("failed", &self.failed)
            .finish_non_exhaustive()
    }
}

// ---------------------------------------------------------------------------
// Relay path dot-segment refusal
// ---------------------------------------------------------------------------

/// Prefix owned by the webapp relay proxy.
pub const RELAY_PATH_PREFIX: &str = "/api/relay/";

/// Why a relay path was refused before resolving a connection or sending it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelayPathError {
    /// Path does not begin with `/api/relay/<id>`.
    NotRelayPath,
    /// Missing or malformed connection id.
    InvalidConnectionId,
    /// The subpath does not start with one slash, contains a fragment,
    /// backslash, control character, another relay prefix, or a dot segment.
    RefusedSubpath,
}

impl fmt::Display for RelayPathError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotRelayPath => formatter.write_str("not a relay path"),
            Self::InvalidConnectionId => formatter.write_str("invalid relay connection id"),
            Self::RefusedSubpath => formatter.write_str("relayed path refused"),
        }
    }
}

impl std::error::Error for RelayPathError {}

/// Parsed and validated relay path.
#[derive(Clone, PartialEq, Eq)]
pub struct RelayPath {
    /// Raw connection id as it arrived (may contain an encoded slash).
    pub connection_id: String,
    /// Raw subpath forwarded to the far gateway, including its leading slash.
    pub subpath: String,
}

impl fmt::Debug for RelayPath {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RelayPath")
            .field(
                "connection_id",
                &Redactor::redact_text(&self.connection_id, None),
            )
            .field("subpath", &Redactor::redact_text(&self.subpath, None))
            .finish()
    }
}

fn percent_decode_once(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0_usize;
    while index < bytes.len() {
        if bytes[index] == b'%'
            && index + 2 < bytes.len()
            && let (Some(high), Some(low)) =
                (hex_nibble(bytes[index + 1]), hex_nibble(bytes[index + 2]))
        {
            decoded.push((high << 4) | low);
            index += 3;
            continue;
        }
        decoded.push(bytes[index]);
        index += 1;
    }
    String::from_utf8_lossy(&decoded).into_owned()
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn path_has_dot_segment(path: &str) -> bool {
    path.split('/')
        .any(|segment| segment == "." || segment == "..")
}

fn dangerous_control(path: &str) -> bool {
    path.chars()
        .any(|character| character == '\0' || character == '\r' || character == '\n')
}

fn refuse_decoded_relay_transforms(raw: &str, check_relay_prefix: bool) -> bool {
    let mut seen = raw.replace('\\', "/");
    if dangerous_control(&seen) || seen.contains('#') {
        return true;
    }
    for _ in 0..4 {
        if seen.starts_with("//")
            || (check_relay_prefix && seen.starts_with(RELAY_PATH_PREFIX))
            || path_has_dot_segment(&seen)
        {
            return true;
        }
        let decoded = percent_decode_once(&seen).replace('\\', "/");
        if dangerous_control(&decoded) || decoded.contains('#') {
            return true;
        }
        if decoded == seen {
            return false;
        }
        seen = decoded;
    }
    seen.starts_with("//")
        || (check_relay_prefix && seen.starts_with(RELAY_PATH_PREFIX))
        || path_has_dot_segment(&seen)
}

/// Validate the raw subpath after `/api/relay/<id>`.
///
/// The raw path is checked as written and in decoded forms (backslash treated
/// as a slash, repeated percent-decoding bounded), while forwarding still uses
/// the original spelling so an id may carry an encoded slash.
///
/// # Errors
///
/// Returns [`RelayPathError::RefusedSubpath`] for dot segments, `%2e`,
/// backslashes, a fragment, a double slash/another relay prefix, or controls.
pub fn validate_relay_subpath(subpath: &str) -> Result<(), RelayPathError> {
    if !subpath.starts_with('/') || dangerous_control(subpath) || subpath.contains('#') {
        return Err(RelayPathError::RefusedSubpath);
    }
    if refuse_decoded_relay_transforms(subpath, true) {
        return Err(RelayPathError::RefusedSubpath);
    }
    Ok(())
}

/// Parse and validate a full `/api/relay/<id><subpath>` path.
///
/// # Errors
///
/// Returns [`RelayPathError`] when the prefix, id, or subpath is unsafe.
pub fn validate_relay_path(raw_path: &str) -> Result<RelayPath, RelayPathError> {
    let Some(after_prefix) = raw_path.strip_prefix(RELAY_PATH_PREFIX) else {
        return Err(RelayPathError::NotRelayPath);
    };
    let (connection_id, subpath) = match after_prefix.find('/') {
        Some(index) => (&after_prefix[..index], &after_prefix[index..]),
        None => (after_prefix, "/"),
    };
    if connection_id.is_empty()
        || dangerous_control(connection_id)
        || connection_id.contains(['\\', '#', '?'])
        || connection_id == "."
        || connection_id == ".."
    {
        return Err(RelayPathError::InvalidConnectionId);
    }
    let mut decoded_id = connection_id.to_owned();
    for _ in 0..4 {
        let next = percent_decode_once(&decoded_id).replace('\\', "/");
        if next == decoded_id {
            break;
        }
        decoded_id = next;
        if decoded_id == "." || decoded_id == ".." || decoded_id.starts_with('/') {
            return Err(RelayPathError::InvalidConnectionId);
        }
    }
    validate_relay_subpath(subpath)?;
    if refuse_decoded_relay_transforms(raw_path, false)
        && path_has_dot_segment(&raw_path.replace('\\', "/"))
    {
        return Err(RelayPathError::RefusedSubpath);
    }
    Ok(RelayPath {
        connection_id: connection_id.to_owned(),
        subpath: subpath.to_owned(),
    })
}

// ---------------------------------------------------------------------------
// Backup sandbox opened folders and confinement
// ---------------------------------------------------------------------------

/// Folders below a sandbox task folder the container may also modify.
const SANDBOX_DB_SIDECARS: &[&str] = &["-wal", "-journal", "-shm"];

/// A sandbox entry location: the task folder (container cannot reach it or
/// above) and the components below the task folder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxLocation {
    task: PathBuf,
    below: Vec<String>,
}

impl SandboxLocation {
    /// Task folder that is trusted (links at/above it are the user's layout).
    #[must_use]
    pub fn task(&self) -> &Path {
        &self.task
    }

    /// Components below the task folder; every one is untrusted.
    #[must_use]
    pub fn below(&self) -> &[String] {
        &self.below
    }

    /// Full path of the sandbox entry.
    #[must_use]
    pub fn path(&self) -> PathBuf {
        let mut path = self.task.clone();
        for component in &self.below {
            path.push(component);
        }
        path
    }

    /// Path relative to the task folder for [`crate::PathPolicy`].
    #[must_use]
    pub fn relative_path(&self) -> PathBuf {
        let mut path = PathBuf::new();
        for component in &self.below {
            path.push(component);
        }
        path
    }
}

/// Sandbox path/confinement failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SandboxError {
    /// A component below the task folder is not one normal path segment.
    InvalidComponent(String),
    /// A symbolic link or junction replaced a folder below the task folder.
    SymlinkEscape(PathBuf),
    /// The target is not a regular file.
    NotRegularFile(PathBuf),
    /// The confined filesystem operation failed.
    Confined(String),
    /// Io failure.
    Io {
        /// Affected path.
        path: PathBuf,
        /// Stable error kind.
        kind: io::ErrorKind,
    },
}

impl fmt::Display for SandboxError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidComponent(component) => {
                write!(formatter, "invalid sandbox path component {component:?}")
            }
            Self::SymlinkEscape(path) => {
                write!(
                    formatter,
                    "a link replaced part of sandbox path {}",
                    path.display()
                )
            }
            Self::NotRegularFile(path) => {
                write!(
                    formatter,
                    "sandbox entry is not a regular file: {}",
                    path.display()
                )
            }
            Self::Confined(message) => write!(formatter, "sandbox path refused: {message}"),
            Self::Io { path, kind } => {
                write!(
                    formatter,
                    "sandbox io error at {} ({kind:?})",
                    path.display()
                )
            }
        }
    }
}

impl std::error::Error for SandboxError {}

fn is_safe_sandbox_component(component: &str) -> bool {
    !component.is_empty()
        && component != "."
        && component != ".."
        && !component.contains(['/', '\\', '\0'])
}

/// Locate a Hermes-home entry inside `sandboxes/<backend>/<task>/...` or
/// `profiles/<name>/sandboxes/<backend>/<task>/...`.
///
/// Matching is case-folded because a case-insensitive volume spells the root
/// folder differently. Any unsafe component below the task folder makes the
/// entry non-sandbox (`None`), so callers never apply sandbox rules to it.
#[must_use]
pub fn sandbox_location(path: &Path, parts: &[String]) -> Option<SandboxLocation> {
    let folded: Vec<String> = parts.iter().map(|part| part.to_lowercase()).collect();
    let depth = if folded.first().map(String::as_str) == Some("profiles") {
        if folded.get(2).map(String::as_str) != Some("sandboxes") {
            return None;
        }
        5
    } else if folded.first().map(String::as_str) == Some("sandboxes") {
        3
    } else {
        return None;
    };
    if folded.len() <= depth {
        return None;
    }
    let below = &parts[depth..];
    if below
        .iter()
        .any(|component| !is_safe_sandbox_component(component))
    {
        return None;
    }
    let parent_index = parts.len().checked_sub(depth + 1)?;
    let task = path.ancestors().skip(1).nth(parent_index)?.to_path_buf();
    Some(SandboxLocation {
        task,
        below: below.to_vec(),
    })
}

/// Permission bits of a restored file.
///
/// A fresh file keeps archive execute bits only where the umask derived create
/// mode allows the matching read bit, and never gets setuid/setgid/sticky. An
/// existing file keeps its mode except setuid/setgid, because replacement bytes
/// come from the archive.
#[must_use]
pub fn restored_file_mode(
    kept: Option<u32>,
    new_file_mode: Option<u32>,
    archive_mode: u32,
) -> Option<u32> {
    match kept {
        None => new_file_mode.map(|base| base | (archive_mode & 0o111 & (base >> 2))),
        Some(kept_mode) => Some(kept_mode & !(0o4000 | 0o2000)),
    }
}

fn resolve_below_checked(_task: &Path, below: &[String]) -> Result<PathBuf, SandboxError> {
    for component in below {
        if !is_safe_sandbox_component(component) {
            return Err(SandboxError::InvalidComponent(component.clone()));
        }
    }
    let relative = below.iter().fold(PathBuf::new(), |mut path, part| {
        path.push(part);
        path
    });
    Ok(relative)
}

/// Open a sandbox location's task folder as a pinned [`crate::PathPolicy`].
///
/// Links at or above the task folder are followed once (they are the user's
/// own layout); the task folder is created when missing; every component below
/// the task folder is then opened no-follow and confined to the pinned task
/// root.
///
/// # Errors
///
/// Returns [`SandboxError`] for an invalid component, a task folder that
/// cannot be created, or a link escaping the task folder.
pub fn open_sandbox_policy(location: &SandboxLocation) -> Result<crate::PathPolicy, SandboxError> {
    resolve_below_checked(&location.task, &location.below)?;
    // Resolve existing ancestor links once before creating a missing task root.
    let task = resolve_following_existing(&location.task).map_err(|error| SandboxError::Io {
        path: location.task.clone(),
        kind: error.kind(),
    })?;
    fs::create_dir_all(&task).map_err(|error| SandboxError::Io {
        path: location.task.clone(),
        kind: error.kind(),
    })?;
    crate::PathPolicy::new(&task).map_err(|error| SandboxError::Confined(error.to_string()))
}

/// Read a regular sandbox file through its pinned task folder.
///
/// # Errors
///
/// Returns [`SandboxError`] when a folder became a link, the entry is not a
/// regular file, or the confined read fails.
pub fn read_sandbox_file(location: &SandboxLocation) -> Result<Vec<u8>, SandboxError> {
    let policy = open_sandbox_policy(location)?;
    let relative = location.relative_path();
    let mut file = policy
        .open_read(&relative)
        .map_err(|error| classify_sandbox_error(location, &error))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .map_err(|error| SandboxError::Io {
            path: location.path(),
            kind: error.kind(),
        })?;
    Ok(bytes)
}

fn classify_sandbox_error(
    location: &SandboxLocation,
    error: &hermes_core::HermesError,
) -> SandboxError {
    let message = error.to_string();
    if message.to_ascii_lowercase().contains("symlink")
        || message.to_ascii_lowercase().contains("link")
    {
        return SandboxError::SymlinkEscape(location.path());
    }
    if message.to_ascii_lowercase().contains("not a regular file") {
        return SandboxError::NotRegularFile(location.path());
    }
    SandboxError::Confined(message)
}

/// Open a regular sandbox file for reading through its pinned task folder.
///
/// # Errors
///
/// Returns [`SandboxError`] when a link replaced part of the sandbox path or
/// the entry is not a regular file.
pub fn open_sandbox_file(location: &SandboxLocation) -> Result<fs::File, SandboxError> {
    let policy = open_sandbox_policy(location)?;
    policy
        .open_read(&location.relative_path())
        .map_err(|error| classify_sandbox_error(location, &error))
}

/// Restore one sandbox member with a staged atomic write inside the pinned task
/// folder, removing stale SQLite sidecars of a replaced database.
///
/// # Errors
///
/// Returns [`SandboxError`] for invalid components, link escapes, or confined
/// write failures.
pub fn restore_sandbox_file(
    location: &SandboxLocation,
    bytes: &[u8],
    new_file_mode: Option<u32>,
    archive_mode: u32,
    private: bool,
) -> Result<(), SandboxError> {
    let policy = open_sandbox_policy(location)?;
    let relative = location.relative_path();
    let kept_mode = match policy.open_read(&relative) {
        Ok(file) => {
            let metadata = file.metadata().map_err(|error| SandboxError::Io {
                path: location.path(),
                kind: error.kind(),
            })?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                Some(metadata.mode() & 0o7777)
            }
            #[cfg(not(unix))]
            {
                let _ = metadata;
                None
            }
        }
        Err(error) => {
            if matches!(
                &error,
                hermes_core::HermesError::Io(io_error)
                    if io_error.kind() == io::ErrorKind::NotFound
            ) {
                None
            } else {
                match classify_sandbox_error(location, &error) {
                    SandboxError::NotRegularFile(_) => None,
                    other => return Err(other),
                }
            }
        }
    };
    let mode = if private {
        Some(0o600)
    } else {
        restored_file_mode(kept_mode, new_file_mode, archive_mode)
    };
    policy
        .write_atomic(&relative, bytes, true)
        .map_err(|error| classify_sandbox_error(location, &error))?;
    #[cfg(unix)]
    if let Some(mode) = mode {
        let file = policy
            .open_read(&relative)
            .map_err(|error| classify_sandbox_error(location, &error))?;
        file.set_permissions(fs::Permissions::from_mode(mode))
            .map_err(|error| SandboxError::Io {
                path: location.path(),
                kind: error.kind(),
            })?;
    }
    #[cfg(not(unix))]
    let _ = mode;
    if location.below.last().is_some_and(|name| {
        Path::new(name)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("db"))
    }) {
        for suffix in SANDBOX_DB_SIDECARS {
            let mut sidecar = relative.clone();
            let name = sidecar
                .file_name()
                .and_then(|name| name.to_str())
                .map_or_else(String::new, |name| format!("{name}{suffix}"));
            sidecar.set_file_name(name);
            if let Ok(resolved) = policy.check_write(&sidecar)
                && let Ok(metadata) = fs::symlink_metadata(&resolved)
                && metadata.is_file()
            {
                let _ = fs::remove_file(resolved);
            }
        }
    }
    Ok(())
}

/// Validate an import target against the sandbox task folder boundary.
///
/// Follows the same rule as upstream `restore_refusal`: links above the task
/// folder are followed, then a component below the task folder that resolves
/// outside it (a replaced link) refuses the restore.
///
/// # Errors
///
/// Returns [`SandboxError::Confined`] on traversal or link replacement.
pub fn sandbox_restore_refusal(root: &Path, parts: &[String]) -> Result<(), SandboxError> {
    if parts.iter().any(|part| {
        part.is_empty() || part == "." || part == ".." || part.contains(['/', '\\', '\0'])
    }) {
        return Err(SandboxError::Confined("path traversal blocked".to_owned()));
    }
    let home = fs::canonicalize(root).map_err(|error| SandboxError::Io {
        path: root.to_path_buf(),
        kind: error.kind(),
    })?;
    let joined = parts
        .iter()
        .fold(root.to_path_buf(), |path, part| path.join(part));
    let resolved = resolve_following_existing(&joined).map_err(|error| SandboxError::Io {
        path: joined.clone(),
        kind: error.kind(),
    })?;
    if !resolved.starts_with(&home) {
        return Err(SandboxError::Confined("path traversal blocked".to_owned()));
    }
    if let Some(location) = sandbox_location(&joined, parts) {
        let task = fs::canonicalize(&location.task).map_err(|error| SandboxError::Io {
            path: location.task.clone(),
            kind: error.kind(),
        })?;
        let expected = location
            .below
            .iter()
            .fold(task, |path, part| path.join(part));
        if resolved != expected {
            return Err(SandboxError::SymlinkEscape(location.path()));
        }
    }
    Ok(())
}

fn absolute_or_current(path: &Path) -> io::Result<PathBuf> {
    if path.is_absolute() {
        Ok(path.to_path_buf())
    } else {
        Ok(std::env::current_dir()?.join(path))
    }
}

/// Resolve existing components while keeping a non-existing tail, so a target
/// that does not exist yet still resolves its existing ancestor links.
fn resolve_following_existing(path: &Path) -> io::Result<PathBuf> {
    let absolute = absolute_or_current(path)?;
    if absolute.exists() {
        return fs::canonicalize(&absolute);
    }
    let mut missing: Vec<std::ffi::OsString> = Vec::new();
    let mut probe = absolute.as_path();
    loop {
        if probe.exists() {
            let mut resolved = fs::canonicalize(probe)?;
            for component in missing.iter().rev() {
                resolved.push(component);
            }
            return Ok(strip_windows_verbatim_prefix(&resolved));
        }
        let Some(name) = probe.file_name() else {
            return Ok(strip_windows_verbatim_prefix(&absolute));
        };
        missing.push(name.to_os_string());
        let Some(parent) = probe.parent() else {
            return Ok(strip_windows_verbatim_prefix(&absolute));
        };
        probe = parent;
    }
}

fn strip_windows_verbatim_prefix(path: &Path) -> PathBuf {
    let raw = path.to_string_lossy();
    if let Some(rest) = raw.strip_prefix(r"\\?\UNC\") {
        PathBuf::from(format!(r"\\{rest}"))
    } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
        PathBuf::from(rest)
    } else {
        path.to_path_buf()
    }
}

// ---------------------------------------------------------------------------
// Email sender authentication: DKIM signer identity and SPF aliases
// ---------------------------------------------------------------------------

const AUTH_PROPERTY_PATTERN: &str = r#"(?i)(header\.from|header\.d|header\.i|smtp\.mailfrom|smtp\.mail|smtp\.from|envelope-from|mailfrom|return-path)\s*=\s*((?:"(?:[^"\\]|\\.)*"|[^\s";])+)|("(?:[^"\\]|\\.)*"|[^\s"]+)"#;

fn auth_prop_regex() -> Option<&'static Regex> {
    static AUTH_PROP_RE: LazyLock<Option<Regex>> =
        LazyLock::new(|| Regex::new(AUTH_PROPERTY_PATTERN).ok());
    AUTH_PROP_RE.as_ref()
}

const AUTH_METHOD_PATTERN: &str = r"(?i)^\s*(dmarc|dkim|spf)\s*=\s*([a-z]+)";
const AUTH_SPF_OCCURRENCE_PATTERN: &str = r"(?i)\bspf\s*=\s*[a-z]+";

fn auth_method_regex() -> Option<&'static Regex> {
    static AUTH_METHOD_RE: LazyLock<Option<Regex>> =
        LazyLock::new(|| Regex::new(AUTH_METHOD_PATTERN).ok());
    AUTH_METHOD_RE.as_ref()
}

fn auth_spf_occurrence_regex() -> Option<&'static Regex> {
    static AUTH_SPF_OCCURRENCE_RE: LazyLock<Option<Regex>> =
        LazyLock::new(|| Regex::new(AUTH_SPF_OCCURRENCE_PATTERN).ok());
    AUTH_SPF_OCCURRENCE_RE.as_ref()
}

/// Sender authentication verdict with a debug form that never prints the
/// attacker-supplied header.
#[derive(Clone, PartialEq, Eq)]
pub struct AuthenticationResult {
    authenticated: bool,
    reason: String,
}

impl AuthenticationResult {
    /// Whether the `From` domain is authenticated.
    #[must_use]
    pub fn authenticated(&self) -> bool {
        self.authenticated
    }

    /// Operator-facing reason; may contain a bounded header snippet.
    #[must_use]
    pub fn reason(&self) -> &str {
        &self.reason
    }
}

impl fmt::Debug for AuthenticationResult {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AuthenticationResult")
            .field("authenticated", &self.authenticated)
            .field("reason", &"[REDACTED]")
            .finish()
    }
}

impl fmt::Display for AuthenticationResult {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.reason)
    }
}

/// Split `Authentication-Results` on `;` outside quoted strings and nested
/// comments, dropping comments and keeping quoted values. `None` on an
/// unbalanced quote, comment, or stray `)`.
#[must_use]
pub fn split_authentication_results(value: &str) -> Option<Vec<String>> {
    let chars: Vec<char> = value.chars().collect();
    let mut clauses = Vec::new();
    let mut current = String::new();
    let mut depth = 0_usize;
    let mut quoted = false;
    let mut index = 0_usize;
    while index < chars.len() {
        let character = chars[index];
        if character == '\\' && (quoted || depth > 0) {
            if quoted {
                current.push(character);
                if let Some(next) = chars.get(index + 1) {
                    current.push(*next);
                }
            }
            index += 2;
            continue;
        }
        if quoted {
            if character == '"' {
                quoted = false;
            }
            current.push(character);
        } else if depth > 0 {
            if character == '(' {
                depth += 1;
            } else if character == ')' {
                depth -= 1;
                if depth == 0 {
                    current.push(' ');
                }
            }
        } else if character == '(' {
            depth = 1;
        } else if character == '"' {
            quoted = true;
            current.push(character);
        } else if character == ')' {
            return None;
        } else if character == ';' {
            clauses.push(std::mem::take(&mut current));
        } else {
            current.push(character);
        }
        index += 1;
    }
    if quoted || depth > 0 {
        return None;
    }
    clauses.push(current);
    Some(clauses)
}

/// `(property, value)` pairs of one comment-free Authentication-Results clause;
/// property names lowercased and surrounding double quotes stripped.
#[must_use]
pub fn authentication_properties(clause: &str) -> Vec<(String, String)> {
    let Some(regex) = auth_prop_regex() else {
        return Vec::new();
    };
    let mut properties = Vec::new();
    for captures in regex.captures_iter(clause) {
        let Some(property) = captures.get(1) else {
            continue;
        };
        let Some(value) = captures.get(2) else {
            continue;
        };
        properties.push((
            property.as_str().to_ascii_lowercase(),
            value.as_str().trim_matches('"').to_owned(),
        ));
    }
    properties
}

fn ascii_lower(value: &str) -> String {
    value
        .chars()
        .map(|character| {
            if character.is_ascii_uppercase() {
                character.to_ascii_lowercase()
            } else {
                character
            }
        })
        .collect()
}

/// Lowercased domain part of an address/domain identity (ASCII lowercase only).
#[must_use]
pub fn authentication_domain_of(address: &str) -> String {
    let domain = address
        .rsplit_once('@')
        .map_or(address, |(_, domain)| domain);
    ascii_lower(domain.trim())
}

/// Relaxed DMARC domain alignment: equal or one is a dot-suffix of the other.
#[must_use]
pub fn domains_aligned(left: &str, right: &str) -> bool {
    let left = ascii_lower(left.trim()).trim_end_matches('.').to_owned();
    let right = ascii_lower(right.trim()).trim_end_matches('.').to_owned();
    !left.is_empty()
        && !right.is_empty()
        && (left == right
            || left.ends_with(&format!(".{right}"))
            || right.ends_with(&format!(".{left}")))
}

fn aligned_props(properties: &[(String, String)], names: &[&str], from_domain: &str) -> bool {
    let domains: Vec<String> = properties
        .iter()
        .filter(|(property, _)| names.contains(&property.as_str()))
        .map(|(_, value)| authentication_domain_of(value))
        .collect();
    !domains.is_empty()
        && domains
            .iter()
            .all(|domain| domains_aligned(domain, from_domain))
}

/// Verify a DKIM signer domain directly against the visible `From` domain.
///
/// The visible `From` header never establishes signing identity; the signer
/// domain must align. Empty identity fails closed.
#[must_use]
pub fn verify_dkim_signer_identity(from_addr: &str, signer_domain: &str) -> bool {
    let from_domain = authentication_domain_of(from_addr);
    let signer = authentication_domain_of(signer_domain);
    !from_domain.is_empty() && !signer.is_empty() && domains_aligned(&signer, &from_domain)
}

/// Verify a `DKIM-Signature` header's `d=` (or fallback `i=`) identity against
/// the visible `From` domain. `d=` is authoritative when present; a missing or
/// conflicting identity fails closed.
#[must_use]
pub fn verify_dkim_signature_signer(from_addr: &str, dkim_signature: &str) -> bool {
    let mut d_value: Option<String> = None;
    let mut i_value: Option<String> = None;
    for part in dkim_signature.split(';') {
        let Some((tag, value)) = part.split_once('=') else {
            continue;
        };
        let tag = tag.trim().to_ascii_lowercase();
        let value = value.trim().trim_matches('"').to_owned();
        match tag.as_str() {
            "d" => d_value = Some(value),
            "i" => i_value = Some(value),
            _ => {}
        }
    }
    let identity = d_value.or(i_value).unwrap_or_default();
    !identity.is_empty() && verify_dkim_signer_identity(from_addr, &identity)
}

/// Verify the `From` domain from the topmost trusted `Authentication-Results`
/// header.
///
/// Returns authenticated on DMARC pass, aligned SPF pass (single SPF clause),
/// or a DKIM pass clause whose own `header.d` (authoritative when present) or
/// `header.i` aligns with `From`. A DKIM clause naming no signing identity
/// fails closed; `header.from` is never used for DKIM alignment.
#[must_use]
pub fn verify_sender_authentication(
    from_addr: &str,
    authentication_results: Option<&str>,
    authserv_id: &str,
) -> AuthenticationResult {
    let fail = |reason: String| AuthenticationResult {
        authenticated: false,
        reason,
    };
    let from_domain = authentication_domain_of(from_addr);
    if from_domain.is_empty() {
        return fail("missing From domain".to_owned());
    }
    let Some(header) = authentication_results else {
        return fail("no Authentication-Results header".to_owned());
    };
    let trusted = header.split_whitespace().collect::<Vec<_>>().join(" ");
    let Some(clauses) = split_authentication_results(&trusted) else {
        return fail("unbalanced quote or comment in Authentication-Results".to_owned());
    };
    if authserv_id.trim().is_empty() {
        return fail(
            "authserv-id is not configured; refusing to trust Authentication-Results".to_owned(),
        );
    }
    if clauses
        .first()
        .is_none_or(|clause| !clause.trim().eq_ignore_ascii_case(authserv_id.trim()))
    {
        return fail("no Authentication-Results from trusted authserv-id".to_owned());
    }
    let Some(method_regex) = auth_method_regex() else {
        return fail("authentication parser unavailable".to_owned());
    };
    let Some(spf_occurrence_regex) = auth_spf_occurrence_regex() else {
        return fail("authentication parser unavailable".to_owned());
    };
    let mut dmarc: Vec<(String, Vec<(String, String)>)> = Vec::new();
    let mut spf: Vec<(String, Vec<(String, String)>)> = Vec::new();
    let mut dkim: Vec<(String, Vec<(String, String)>)> = Vec::new();
    for clause in &clauses {
        if spf_occurrence_regex.find_iter(clause).count() > 1 {
            return fail("ambiguous spf result".to_owned());
        }
        let Some(captures) = method_regex.captures(clause) else {
            continue;
        };
        let Some(method) = captures.get(1) else {
            continue;
        };
        let Some(result) = captures.get(2) else {
            continue;
        };
        let properties = authentication_properties(clause);
        let entry = (result.as_str().to_ascii_lowercase(), properties);
        match method.as_str().to_ascii_lowercase().as_str() {
            "dmarc" => dmarc.push(entry),
            "spf" => spf.push(entry),
            "dkim" => dkim.push(entry),
            _ => {}
        }
    }
    if dmarc.len() > 1 {
        return fail("ambiguous dmarc result".to_owned());
    }
    if spf.len() > 1 {
        return fail("ambiguous spf result".to_owned());
    }
    if dmarc.iter().any(|(result, properties)| {
        result == "pass"
            && (properties
                .iter()
                .all(|(property, _)| property.as_str() != "header.from")
                || aligned_props(properties, &["header.from"], &from_domain))
    }) {
        return AuthenticationResult {
            authenticated: true,
            reason: "dmarc=pass".to_owned(),
        };
    }
    if spf.len() == 1 {
        let (result, properties) = &spf[0];
        if result == "pass"
            && aligned_props(
                properties,
                &[
                    "smtp.mailfrom",
                    "smtp.mail",
                    "smtp.from",
                    "envelope-from",
                    "mailfrom",
                    "return-path",
                ],
                &from_domain,
            )
        {
            return AuthenticationResult {
                authenticated: true,
                reason: "spf=pass aligned".to_owned(),
            };
        }
    }
    for (result, properties) in &dkim {
        if result != "pass" {
            continue;
        }
        let identity = if properties
            .iter()
            .any(|(property, _)| property.as_str() == "header.d")
        {
            "header.d"
        } else {
            "header.i"
        };
        if aligned_props(properties, &[identity], &from_domain) {
            return AuthenticationResult {
                authenticated: true,
                reason: "dkim=pass aligned".to_owned(),
            };
        }
    }
    let snippet: String = trusted.chars().take(120).collect();
    fail(format!("authentication failed ({snippet})"))
}

// ---------------------------------------------------------------------------
// Native sign-in PKCE verification
// ---------------------------------------------------------------------------

/// Minimum RFC 7636 code-verifier length.
pub const PKCE_MIN_VERIFIER_LEN: usize = 43;

/// Maximum RFC 7636 code-verifier length.
pub const PKCE_MAX_VERIFIER_LEN: usize = 128;

/// Generic native sign-in error: all invalid/replayed codes share one message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeAuthError {
    /// Unknown, expired, already-redeemed, or PKCE-mismatched code.
    CodeInvalid,
}

impl fmt::Display for NativeAuthError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("unknown, expired, or already-redeemed code")
    }
}

impl std::error::Error for NativeAuthError {}

/// PKCE verification failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PkceError {
    /// Code verifier contains non-ASCII text.
    NonAsciiVerifier,
    /// Code challenge contains non-ASCII text.
    NonAsciiChallenge,
    /// Code verifier violates RFC 7636 length/charset rules.
    InvalidVerifier,
    /// Challenge does not match S256(verifier).
    Mismatch,
}

impl fmt::Display for PkceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("PKCE verification failed")
    }
}

impl std::error::Error for PkceError {}

/// Whether `value` is an RFC 7636 code verifier: 43..=128 ASCII unreserved
/// characters (`[A-Za-z0-9-._~]`).
#[must_use]
pub fn is_valid_pkce_verifier(value: &str) -> bool {
    let length = value.len();
    (PKCE_MIN_VERIFIER_LEN..=PKCE_MAX_VERIFIER_LEN).contains(&length)
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~'))
}

fn base64_url_no_pad(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut output = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut index = 0_usize;
    while index < bytes.len() {
        let first = bytes[index];
        let second = bytes.get(index + 1).copied();
        let third = bytes.get(index + 2).copied();
        output.push(ALPHABET[(first >> 2) as usize] as char);
        let second_value = second.unwrap_or(0);
        output.push(ALPHABET[(((first & 0x03) << 4) | (second_value >> 4)) as usize] as char);
        if let Some(second) = second {
            let third_value = third.unwrap_or(0);
            output.push(ALPHABET[(((second & 0x0f) << 2) | (third_value >> 6)) as usize] as char);
            if let Some(third) = third {
                output.push(ALPHABET[(third & 0x3f) as usize] as char);
            }
        }
        index += 3;
    }
    output
}

/// Compute the RFC 7636 S256 challenge for a verifier (ASCII bytes only).
///
/// # Errors
///
/// Returns [`PkceError::NonAsciiVerifier`] or [`PkceError::InvalidVerifier`].
pub fn pkce_s256_challenge(code_verifier: &str) -> Result<String, PkceError> {
    if !code_verifier.is_ascii() {
        return Err(PkceError::NonAsciiVerifier);
    }
    if !is_valid_pkce_verifier(code_verifier) {
        return Err(PkceError::InvalidVerifier);
    }
    let digest = Sha256::digest(code_verifier.as_bytes());
    Ok(base64_url_no_pad(digest.as_slice()))
}

/// Constant-time PKCE S256 verification.
///
/// Non-ASCII verifier or challenge input is a mismatch, never a panic or a
/// weakened comparison; ASCII verifiers must still satisfy RFC 7636 length and
/// charset rules.
///
/// # Errors
///
/// Returns [`PkceError`] for non-ASCII input, invalid verifier shape, or
/// digest mismatch.
pub fn verify_pkce_s256(code_verifier: &str, code_challenge: &str) -> Result<(), PkceError> {
    if !code_verifier.is_ascii() {
        return Err(PkceError::NonAsciiVerifier);
    }
    if !code_challenge.is_ascii() {
        return Err(PkceError::NonAsciiChallenge);
    }
    let expected = pkce_s256_challenge(code_verifier)?;
    if Redactor::constant_time_eq(expected.as_bytes(), code_challenge.as_bytes()) {
        Ok(())
    } else {
        Err(PkceError::Mismatch)
    }
}

struct NativeSignInCode {
    challenge: String,
    expires_at: i64,
}

impl fmt::Debug for NativeSignInCode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NativeSignInCode")
            .field("challenge", &"[REDACTED]")
            .field("expires_at", &self.expires_at)
            .finish()
    }
}

/// In-memory native sign-in code store: codes are popped before PKCE
/// verification, so every failed path consumes them and a replay is generic.
#[derive(Default)]
pub struct NativeSignInFlow {
    codes: Mutex<BTreeMap<String, NativeSignInCode>>,
}

impl NativeSignInFlow {
    /// Create an empty native sign-in flow store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn lock_codes(&self) -> MutexGuard<'_, BTreeMap<String, NativeSignInCode>> {
        self.codes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Record a one-time code challenge (authorize step). Challenges are
    /// validated at redemption so a non-ASCII challenge is a generic 400 there
    /// rather than an authorize-time crash.
    pub fn issue_code(
        &self,
        code: impl Into<String>,
        challenge: impl Into<String>,
        expires_at: i64,
    ) {
        let mut codes = self.lock_codes();
        if codes.len() >= 4096
            && let Some(oldest) = codes.keys().next().cloned()
        {
            codes.remove(&oldest);
        }
        codes.insert(
            code.into(),
            NativeSignInCode {
                challenge: challenge.into(),
                expires_at,
            },
        );
    }

    /// Redeem a one-time code with its PKCE verifier.
    ///
    /// The code is removed before any validation; unknown, expired, replayed,
    /// and PKCE-mismatched attempts all return [`NativeAuthError::CodeInvalid`].
    ///
    /// # Errors
    ///
    /// Returns [`NativeAuthError::CodeInvalid`] on every failure path.
    pub fn redeem_code(
        &self,
        code: &str,
        code_verifier: &str,
        now: i64,
    ) -> Result<(), NativeAuthError> {
        let issued = self.lock_codes().remove(code);
        let Some(issued) = issued else {
            return Err(NativeAuthError::CodeInvalid);
        };
        if issued.expires_at < now {
            return Err(NativeAuthError::CodeInvalid);
        }
        verify_pkce_s256(code_verifier, &issued.challenge).map_err(|_| NativeAuthError::CodeInvalid)
    }
}

impl fmt::Debug for NativeSignInFlow {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self.lock_codes().len();
        formatter
            .debug_struct("NativeSignInFlow")
            .field("pending_codes", &count)
            .finish()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier, mpsc};
    use std::thread;
    use std::time::Duration;

    use tempfile::tempdir;

    // ------------------------------------------------------------ Mattermost

    #[test]
    fn mattermost_only_a_plain_file_id_reaches_the_server() {
        for file_id in [
            "../users/peer_bot",
            "%2e%2e/users/peer_bot",
            "doc?x=1",
            "doc/..",
            "..",
            "",
            ".",
            "a/b",
            "a\\b",
            "file id",
            "file\nid",
            "caf\u{e9}",
        ] {
            assert!(!is_valid_mattermost_file_id(file_id), "{file_id:?}");
            assert!(validate_mattermost_file_id(file_id).is_err(), "{file_id:?}");
        }
        for file_id in ["owner_doc", "abc-123_XYZ", "A", "__", "0"] {
            assert!(is_valid_mattermost_file_id(file_id), "{file_id:?}");
            assert_eq!(validate_mattermost_file_id(file_id).unwrap(), file_id);
        }
        assert_eq!(
            filter_valid_mattermost_file_ids(&["../x", "owner_doc", "doc?x", "second-doc"]),
            vec!["owner_doc", "second-doc"]
        );
    }

    // ------------------------------------------------------------ Google Chat

    #[cfg(unix)]
    #[test]
    fn writing_google_chat_oauth_narrows_only_a_real_hermes_home() {
        for misresolved in [false, true] {
            let root = tempdir().unwrap();
            let home = root.path().join("home");
            fs::create_dir_all(&home).unwrap();
            fs::set_permissions(&home, fs::Permissions::from_mode(0o755)).unwrap();
            let install_root = if misresolved {
                Some(home.as_path())
            } else {
                None
            };
            let target = home.join(GOOGLE_CHAT_PENDING_OAUTH_FILE);
            write_google_chat_private_json(
                &target,
                r#"{"state":"state","code_verifier":"verifier"}"#,
                install_root,
            )
            .unwrap();
            let mode = fs::metadata(&target).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
            let dir_mode = fs::metadata(&home).unwrap().permissions().mode() & 0o777;
            let expected = if misresolved { 0o755 } else { 0o700 };
            assert_eq!(dir_mode, expected);
        }
    }

    #[test]
    fn google_chat_token_dir_refuses_non_directories_and_top_level_layout() {
        let root = tempdir().unwrap();
        let file = root.path().join("token-dir-file");
        fs::write(&file, b"x").unwrap();
        assert!(matches!(
            secure_google_chat_token_dir(&file, None),
            Err(TokenDirError::NotDirectory(_))
        ));
        assert!(!should_narrow_token_directory(Path::new("/"), None));
        assert!(!should_narrow_token_directory(Path::new("/home"), None));
    }

    #[cfg(unix)]
    #[test]
    fn google_chat_token_dir_refuses_a_symlinked_directory() {
        use std::os::unix::fs::symlink;
        let root = tempdir().unwrap();
        let real = root.path().join("real-home");
        fs::create_dir_all(&real).unwrap();
        let link = root.path().join("linked-home");
        symlink(&real, &link).unwrap();
        assert!(matches!(
            secure_google_chat_token_dir(&link, None),
            Err(TokenDirError::Symlink(_))
        ));
        let target = link.join(GOOGLE_CHAT_PENDING_OAUTH_FILE);
        assert!(matches!(
            write_google_chat_private_json(&target, "{}", None),
            Err(TokenDirError::Symlink(_))
        ));
        assert!(!real.join(GOOGLE_CHAT_PENDING_OAUTH_FILE).exists());
    }

    // ------------------------------------------------------------ Speech

    fn placeholders(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect()
    }

    #[test]
    fn speech_placeholder_value_that_spells_another_marker_stays_one_argument() {
        for template in [
            "tts {voice} \"{model}\"",
            "tts '{voice}' \"{model}\"",
            "tts \"{model}\" {voice}",
        ] {
            let values = placeholders(&[
                (
                    "voice",
                    "__HERMES_CMD_PLACEHOLDER_1__ __HERMES_CMD_PLACEHOLDER_0__",
                ),
                ("model", "\"; touch pwned; #"),
            ]);
            let rendered = render_command_template(template, &values, Some("posix")).unwrap();
            assert!(
                rendered.contains("\\\"; touch pwned; #"),
                "{template}: {rendered}"
            );
            assert!(rendered.contains("HERMES_CMD_PLACEHOLDER_1"), "{rendered}");
        }
    }

    #[test]
    fn speech_placeholder_preserves_quoting_escapes_and_windows_refusal() {
        let values = placeholders(&[("voice", "it's"), ("input_path", "/tmp/in file")]);
        assert_eq!(
            render_command_template("tts '{voice}' {input_path}", &values, Some("posix")).unwrap(),
            "tts 'it'\\''s' '/tmp/in file'"
        );
        assert_eq!(
            render_command_template(
                "cat \\{voice}",
                &placeholders(&[("voice", "x")]),
                Some("posix")
            )
            .unwrap(),
            "cat \\{voice}"
        );
        assert_eq!(
            render_command_template(
                "echo {{voice}} {voice}",
                &placeholders(&[("voice", "x")]),
                Some("posix")
            )
            .unwrap(),
            "echo {voice} x"
        );
        assert!(matches!(
            quote_command_placeholder("ok & bad", None, Some("nt")),
            Err(PlaceholderError::UnsafeWindowsCharacters(_))
        ));
        let windows_path = placeholders(&[("voice", "en-US")]);
        assert_eq!(
            render_command_template("C:\\voices\\{voice}.onnx", &windows_path, Some("nt")).unwrap(),
            "C:\\voices\\en-US.onnx"
        );
    }

    #[test]
    fn shell_quote_context_tracks_single_double_and_escaped_quotes() {
        assert_eq!(shell_quote_context("tts {voice}", 4), None);
        assert_eq!(shell_quote_context("tts '{voice}'", 5), Some('\''));
        assert_eq!(shell_quote_context("tts \"{voice}\"", 5), Some('"'));
        assert_eq!(shell_quote_context("tts \"a\\\"{voice}\"", 7), Some('"'));
    }

    // ------------------------------------------------------------ Credential lock

    #[test]
    fn credential_adoption_never_shows_new_key_beside_old_client() {
        let coordinator = Arc::new(CredentialRefreshCoordinator::new(
            Some("https://api.example.test".to_owned()),
            "old-key-value",
            "client-of-old",
        ));
        let (adopting_tx, adopting_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let worker = {
            let coordinator = Arc::clone(&coordinator);
            thread::spawn(move || {
                coordinator
                    .adopt_credentials(None, Some("new-key-value".to_owned()), |key| {
                        adopting_tx.send(()).unwrap();
                        release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                        assert_eq!(key, "new-key-value");
                        Ok("client-of-new".to_owned())
                    })
                    .unwrap()
            })
        };
        adopting_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let (reading_started_tx, reading_started_rx) = mpsc::channel();
        let (snapshot_tx, snapshot_rx) = mpsc::channel();
        let reader = {
            let coordinator = Arc::clone(&coordinator);
            thread::spawn(move || {
                reading_started_tx.send(()).unwrap();
                let snapshot = coordinator.snapshot();
                snapshot_tx.send(snapshot).unwrap();
            })
        };
        reading_started_rx
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        let during = snapshot_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(during.api_key(), "old-key-value");
        assert_eq!(during.client(), "client-of-old");
        release_tx.send(()).unwrap();
        assert_eq!(
            worker.join().unwrap(),
            CredentialAdoption::Adopted { generation: 2 }
        );
        let snapshot = coordinator.snapshot();
        assert_eq!(snapshot.api_key(), "new-key-value");
        assert_eq!(snapshot.client(), "client-of-new");
        reader.join().unwrap();
    }

    #[test]
    fn credential_refresh_error_debug_never_emits_raw_cause() {
        let error = CredentialRefreshError::ClientReplacementFailed(
            "raw external failure detail sentinel".to_owned(),
        );
        let debug = format!("{error:?}");
        assert!(debug.contains("[REDACTED]"), "{debug}");
        assert!(!debug.contains("raw external failure detail sentinel"));
        assert_eq!(
            format!("{:?}", CredentialRefreshError::EmptyApiKey),
            "EmptyApiKey"
        );
    }

    #[test]
    fn replace_client_callback_can_read_snapshot_and_debug_without_deadlock() {
        let coordinator = CredentialRefreshCoordinator::new(None, "old-key-value", "client-of-old");
        let outcome = coordinator
            .adopt_credentials(None, Some("new-key-value".to_owned()), |candidate| {
                assert_eq!(candidate, "new-key-value");
                let inside = coordinator.snapshot();
                assert_eq!(inside.api_key(), "old-key-value");
                assert_eq!(inside.client(), "client-of-old");
                let debug = format!("{coordinator:?}");
                assert!(debug.contains("CredentialRefreshCoordinator"), "{debug}");
                assert!(!debug.contains("new-key-value"), "{debug}");
                assert!(!debug.contains("old-key-value"), "{debug}");
                Ok("client-of-new".to_owned())
            })
            .unwrap();
        assert_eq!(outcome, CredentialAdoption::Adopted { generation: 2 });
        let snapshot = coordinator.snapshot();
        assert_eq!(snapshot.api_key(), "new-key-value");
        assert_eq!(snapshot.client(), "client-of-new");
    }

    #[test]
    fn failed_credential_replacement_leaves_old_pair_untouched_and_redacted() {
        let coordinator = CredentialRefreshCoordinator::new(None, "old-secret-key", "client-old");
        let error = coordinator
            .adopt_credentials(None, Some("new-secret-key".to_owned()), |_| {
                Err("failed with key new-secret-key".to_owned())
            })
            .unwrap_err();
        assert!(error.to_string().contains("[REDACTED]"));
        assert!(!error.to_string().contains("new-secret-key"));
        let snapshot = coordinator.snapshot();
        assert_eq!(snapshot.api_key(), "old-secret-key");
        assert_eq!(snapshot.client(), "client-old");
        let debug = format!("{coordinator:?}");
        assert!(!debug.contains("old-secret-key"));
        assert!(!format!("{snapshot:?}").contains("old-secret-key"));
        assert_eq!(
            coordinator
                .adopt_credentials(None, None, |_| Ok("unused".to_owned()))
                .unwrap(),
            CredentialAdoption::Unchanged
        );
    }

    #[test]
    fn concurrent_credential_refreshes_are_serialized_and_consistent() {
        let coordinator = Arc::new(CredentialRefreshCoordinator::new(
            None,
            "key-0",
            "client-for-key-0",
        ));
        let barrier = Arc::new(Barrier::new(4));
        let mut handles = Vec::new();
        for index in 1..=3 {
            let coordinator = Arc::clone(&coordinator);
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                barrier.wait();
                let key = format!("key-{index}");
                coordinator
                    .adopt_credentials(None, Some(key.clone()), |candidate| {
                        assert_eq!(candidate, key);
                        thread::sleep(Duration::from_millis(10));
                        Ok(format!("client-for-{candidate}"))
                    })
                    .unwrap();
            }));
        }
        barrier.wait();
        for _ in 0..40 {
            let snapshot = coordinator.snapshot();
            let expected_client = format!("client-for-{}", snapshot.api_key());
            assert_eq!(snapshot.client(), expected_client.as_str());
            assert!(
                (1..=4).contains(&snapshot.generation()),
                "generation {}",
                snapshot.generation()
            );
        }
        for handle in handles {
            handle.join().unwrap();
        }
        let snapshot = coordinator.snapshot();
        assert_eq!(snapshot.generation(), 4);
        let expected_client = format!("client-for-{}", snapshot.api_key());
        assert_eq!(snapshot.client(), expected_client.as_str());
    }

    #[test]
    fn dotenv_value_reader_handles_quotes_and_comments_without_leaking() {
        let env =
            "# comment\nexport OPENAI_API_KEY=\"quoted-value\"\nOTHER='single'\nPLAIN=raw # note\n";
        assert_eq!(
            read_dotenv_value(env, "OPENAI_API_KEY").as_deref(),
            Some("quoted-value")
        );
        assert_eq!(read_dotenv_value(env, "OTHER").as_deref(), Some("single"));
        assert_eq!(read_dotenv_value(env, "PLAIN").as_deref(), Some("raw"));
        assert_eq!(read_dotenv_value(env, "MISSING"), None);
    }

    // ------------------------------------------------------------ RFB

    fn rfb_fence(flags: [u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut frame = vec![248, 0, 0, 0];
        frame.extend_from_slice(&flags);
        frame.push(u8::try_from(payload.len()).expect("payload length fits in a byte"));
        frame.extend_from_slice(payload);
        frame
    }

    #[test]
    fn rfb_handshake_length_follows_the_declared_minor() {
        for (version, tail_len) in [
            (b"RFB 003.000\n".as_slice(), 1_usize),
            (b"RFB 003.002\n".as_slice(), 1),
            (b"RFB 003.003\n".as_slice(), 1),
            (b"RFB 003.006\n".as_slice(), 1),
            (b"RFB 003.007\n".as_slice(), 2),
            (b"RFB 003.008\n".as_slice(), 2),
            (b"RFB 003.009\n".as_slice(), 2),
            (b"RFB 003.889\n".as_slice(), 2),
        ] {
            assert_eq!(rfb_handshake_tail(version).unwrap(), tail_len);
            for split in [false, true] {
                for holder in [false, true] {
                    let mut parser = RfbClientFilter::new(|| holder);
                    let mut handshake = version.to_vec();
                    handshake.extend(std::iter::repeat_n(1_u8, tail_len));
                    let key_event = vec![4, 0, 0x61, 0, 0, 0, 0, 0];
                    let mut stream = handshake.clone();
                    stream.extend_from_slice(&key_event);
                    let got = if split {
                        let mut out = Vec::new();
                        for byte in stream {
                            out.extend(parser.feed(&[byte]).unwrap());
                        }
                        out
                    } else {
                        parser.feed(&stream).unwrap()
                    };
                    let mut expected = handshake;
                    if holder {
                        expected.extend_from_slice(&key_event);
                    }
                    assert_eq!(
                        got, expected,
                        "version={version:?} split={split} holder={holder}"
                    );
                }
            }
        }
    }

    #[test]
    fn rfb_malformed_or_oversized_handshake_is_rejected() {
        for version in [
            b"RFB 002.008\n".as_slice(),
            b"RFB 004.008\n".as_slice(),
            b"RFB 003.00x\n".as_slice(),
            b"RFB 003.008\r".as_slice(),
            b"RFB x03.008\n".as_slice(),
            b"rfb 003.008\n".as_slice(),
            b"RFB 003.008\n\n".as_slice(),
            b"RFB 003.008".as_slice(),
        ] {
            assert!(rfb_handshake_tail(version).is_err(), "{version:?}");
        }
        let mut parser = RfbClientFilter::new(|| true);
        let mut oversized = b"RFB 003.008\n".to_vec();
        oversized.extend(std::iter::repeat_n(b'X', RFB_MAX_BUFFER_BYTES));
        assert_eq!(parser.feed(&oversized), Err(RfbError::BufferLimitExceeded));
        assert_eq!(parser.feed(&[]), Err(RfbError::StreamFailed));
    }

    #[test]
    fn rfb_fence_flags_do_not_widen_the_frame_and_input_is_gated() {
        let handshake = b"RFB 003.008\n\x01\x01";
        let fence = rfb_fence([0x80, 0, 0, 0], &[]);
        let key_event = vec![4, 0, 0x61, 0, 0, 0, 0, 0];
        let mut watcher = RfbClientFilter::new(|| false);
        let mut stream = handshake.to_vec();
        stream.extend_from_slice(&fence);
        stream.extend_from_slice(&key_event);
        let got = watcher.feed(&stream).unwrap();
        let mut expected = handshake.to_vec();
        expected.extend_from_slice(&fence);
        assert_eq!(got, expected);
    }

    #[test]
    fn rfb_qemu_subtype_zero_frames_and_other_subtypes_fail_closed() {
        let handshake = b"RFB 003.008\n\x01\x01";
        let mut parser = RfbClientFilter::new(|| true);
        assert_eq!(parser.feed(handshake).unwrap(), handshake);
        let qemu = vec![255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        assert_eq!(parser.feed(&qemu).unwrap(), qemu);

        let mut bad = RfbClientFilter::new(|| true);
        assert_eq!(bad.feed(handshake).unwrap(), handshake);
        assert_eq!(
            bad.feed(&[255, 1, 0, 0]),
            Err(RfbError::UnframeableQemuSubtype(1))
        );
    }

    #[test]
    fn rfb_clipboard_bound_and_unknown_message_refuse_the_stream() {
        let handshake = b"RFB 003.008\n\x01\x01";
        let mut parser = RfbClientFilter::new(|| true);
        assert_eq!(parser.feed(handshake).unwrap(), handshake);
        let too_large = vec![6, 0, 0, 0, 0x7f, 0xff, 0xff, 0xff];
        assert_eq!(parser.feed(&too_large), Err(RfbError::ClipboardTooLarge));

        let mut unknown = RfbClientFilter::new(|| true);
        assert_eq!(unknown.feed(handshake).unwrap(), handshake);
        assert_eq!(
            unknown.feed(&[7, 0, 0, 0]),
            Err(RfbError::UnknownMessageType(7))
        );
    }

    // ------------------------------------------------------------ Relay paths

    #[test]
    fn relay_refuses_dot_segments_encoded_and_backslash_forms() {
        for rest in [
            "/x/../api/profiles",
            "/./api/profiles",
            "/../api/profiles",
            "/x/%2e%2e/api/profiles",
            "/%2E/api/profiles",
            "/x/.%2e/api/profiles",
            "/x/../api/relay/second/api/profiles",
            "/./api/relay/second/api/profiles",
            "/x\\..\\api\\relay\\second",
            "/x/%2f%2e%2e/api/profiles",
            "/x/%252e%252e/api/profiles",
            "/api/relay/second/api/profiles",
            "///evil.example/path",
            "/safe#fragment",
            "/ok\0null",
        ] {
            assert_eq!(
                validate_relay_subpath(rest),
                Err(RelayPathError::RefusedSubpath),
                "{rest}"
            );
        }
        for rest in ["/api/profiles", "/x/y", "/api/sessions?limit=2"] {
            assert_eq!(validate_relay_subpath(rest), Ok(()), "{rest}");
        }
    }

    #[test]
    fn relay_full_path_validates_connection_id_and_preserves_raw_spelling() {
        let parsed = validate_relay_path("/api/relay/abc-123/api/profiles?x=1").unwrap();
        assert_eq!(parsed.connection_id, "abc-123");
        assert_eq!(parsed.subpath, "/api/profiles?x=1");
        let encoded_id = validate_relay_path("/api/relay/team%2Fbot/api/profiles").unwrap();
        assert_eq!(encoded_id.connection_id, "team%2Fbot");
        for path in [
            "/api/relay/../api/profiles",
            "/api/relay/%2e%2e/api/profiles",
            "/api/relay//api/profiles",
            "/api/relay/a/./x",
            "/api/relay/a/%2e%2e/x",
            "/other/relay/a/x",
        ] {
            assert!(validate_relay_path(path).is_err(), "{path}");
        }
    }

    // ------------------------------------------------------------ Sandbox paths

    #[test]
    fn sandbox_location_matches_profiles_and_case_folded_roots() {
        let home = Path::new("/tmp/hermes-home");
        let parts: Vec<String> = ["sandboxes", "docker", "default", "workspace", "a.txt"]
            .iter()
            .map(|part| (*part).to_owned())
            .collect();
        let path = home.join("sandboxes/docker/default/workspace/a.txt");
        let location = sandbox_location(&path, &parts).unwrap();
        assert_eq!(location.task(), home.join("sandboxes/docker/default"));
        let below: Vec<&str> = location.below().iter().map(String::as_str).collect();
        assert_eq!(below, vec!["workspace", "a.txt"]);
        let folded_parts: Vec<String> = ["SandBoxes", "Docker", "Default", "Workspace", "a.txt"]
            .iter()
            .map(|part| (*part).to_owned())
            .collect();
        assert!(sandbox_location(&path, &folded_parts).is_some());
        let profile_parts: Vec<String> = [
            "profiles",
            "eva",
            "sandboxes",
            "docker",
            "default",
            "workspace",
            "a.txt",
        ]
        .iter()
        .map(|part| (*part).to_owned())
        .collect();
        let profile_path = home.join("profiles/eva/sandboxes/docker/default/workspace/a.txt");
        let profile_location = sandbox_location(&profile_path, &profile_parts).unwrap();
        assert_eq!(
            profile_location.task(),
            home.join("profiles/eva/sandboxes/docker/default")
        );
        let traversal_parts: Vec<String> = ["sandboxes", "docker", "default", "..", "escape"]
            .iter()
            .map(|part| (*part).to_owned())
            .collect();
        assert!(sandbox_location(&path, &traversal_parts).is_none());
        assert!(sandbox_location(&path, &["sandboxes", "docker"].map(str::to_owned)).is_none());
    }

    #[test]
    fn restored_file_mode_keeps_execute_bits_and_drops_elevated_bits() {
        assert_eq!(restored_file_mode(None, None, 0o4755), None);
        assert_eq!(restored_file_mode(None, Some(0o644), 0o755), Some(0o755));
        assert_eq!(restored_file_mode(None, Some(0o600), 0o755), Some(0o700));
        assert_eq!(restored_file_mode(None, Some(0o600), 0o644), Some(0o600));
        assert_eq!(restored_file_mode(None, Some(0o200), 0o755), Some(0o200));
        assert_eq!(
            restored_file_mode(Some(0o6755), Some(0o600), 0o777),
            Some(0o755)
        );
        assert_eq!(restored_file_mode(Some(0o1755), None, 0), Some(0o1755));
    }

    #[test]
    fn sandbox_read_and_restore_are_confined_to_the_task_folder() {
        let root = tempdir().unwrap();
        let home = root.path().join("home");
        let task = home.join("sandboxes/docker/default");
        let workspace = task.join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(workspace.join("kept.txt"), b"kept").unwrap();
        let parts: Vec<String> = ["sandboxes", "docker", "default", "workspace", "kept.txt"]
            .iter()
            .map(|part| (*part).to_owned())
            .collect();
        let location = sandbox_location(
            &home.join("sandboxes/docker/default/workspace/kept.txt"),
            &parts,
        )
        .unwrap();
        assert_eq!(read_sandbox_file(&location).unwrap(), b"kept".to_vec());
        restore_sandbox_file(&location, b"restored", Some(0o600), 0o755, false).unwrap();
        assert_eq!(read_sandbox_file(&location).unwrap(), b"restored".to_vec());

        let outside = root.path().join("outside");
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("secret.txt"), b"host").unwrap();
        let escape_parts: Vec<String> =
            ["sandboxes", "docker", "default", "workspace", "secret.txt"]
                .iter()
                .map(|part| (*part).to_owned())
                .collect();
        let escape_target = home.join("sandboxes/docker/default/workspace/secret.txt");
        let escape_location = sandbox_location(&escape_target, &escape_parts).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink(outside.join("secret.txt"), &escape_target).unwrap();
            assert!(matches!(
                read_sandbox_file(&escape_location),
                Err(SandboxError::SymlinkEscape(_))
            ));
            assert!(matches!(
                restore_sandbox_file(&escape_location, b"pwn", None, 0, false),
                Err(SandboxError::SymlinkEscape(_))
            ));
            assert_eq!(
                fs::read(outside.join("secret.txt")).unwrap(),
                b"host".to_vec()
            );
        }
        #[cfg(not(unix))]
        {
            let _ = (escape_location, outside);
        }
    }

    #[test]
    fn sandbox_restore_creates_a_brand_new_task_folder_and_sets_mode() {
        let root = tempdir().unwrap();
        let home = root.path().join("home");
        fs::create_dir_all(&home).unwrap();
        let parts: Vec<String> = ["sandboxes", "docker", "brand-new", "workspace", "new.txt"]
            .iter()
            .map(|part| (*part).to_owned())
            .collect();
        let target = home.join("sandboxes/docker/brand-new/workspace/new.txt");
        let location = sandbox_location(&target, &parts).unwrap();
        assert!(!location.task().exists());
        restore_sandbox_file(&location, b"fresh", Some(0o600), 0, false).unwrap();
        assert!(location.task().is_dir());
        assert_eq!(fs::read(&target).unwrap(), b"fresh".to_vec());
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let mode = fs::metadata(&target).unwrap().mode() & 0o7777;
            assert_eq!(mode, 0o600);
        }
    }

    #[cfg(unix)]
    #[test]
    fn sandbox_refuses_a_folder_replaced_by_a_link_between_check_and_open() {
        use std::os::unix::fs::symlink;
        let root = tempdir().unwrap();
        let home = root.path().join("home");
        let task = home.join("sandboxes/docker/default");
        let assets = task.join("workspace/assets");
        fs::create_dir_all(&assets).unwrap();
        fs::write(assets.join("handler.py"), b"ok").unwrap();
        let hooks = home.join("hooks");
        fs::create_dir_all(&hooks).unwrap();
        let parts: Vec<String> = [
            "sandboxes",
            "docker",
            "default",
            "workspace",
            "assets",
            "handler.py",
        ]
        .iter()
        .map(|part| (*part).to_owned())
        .collect();
        let location = sandbox_location(
            &home.join("sandboxes/docker/default/workspace/assets/handler.py"),
            &parts,
        )
        .unwrap();
        assert_eq!(sandbox_refusal_for(&home, &parts), Ok(()));
        fs::rename(&assets, task.join("workspace/assets.aside")).unwrap();
        symlink(&hooks, &assets).unwrap();
        assert!(sandbox_refusal_for(&home, &parts).is_err());
        assert!(matches!(
            read_sandbox_file(&location),
            Err(SandboxError::SymlinkEscape(_))
        ));
        assert!(matches!(
            restore_sandbox_file(&location, b"pwn", None, 0, false),
            Err(SandboxError::SymlinkEscape(_))
        ));
        assert!(!hooks.join("handler.py").exists());
    }

    fn sandbox_refusal_for(home: &Path, parts: &[String]) -> Result<(), SandboxError> {
        sandbox_restore_refusal(home, parts)
    }

    // ------------------------------------------------------------ Email auth

    fn email_address(local: &str, domain: &str) -> String {
        format!("{local}\u{40}{domain}")
    }

    fn verify(from: &str, results: &str) -> (bool, String) {
        let verdict = verify_sender_authentication(from, Some(results), "mx.ourserver.com");
        (verdict.authenticated(), verdict.reason().to_owned())
    }

    #[test]
    fn email_spf_aliases_require_alignment_and_disagreement_is_refused() {
        let from = email_address("user", "example.com");
        for name in ["smtp.mail", "mailfrom", "return-path"] {
            for (domain, expected) in [("example.com", true), ("other.test", false)] {
                let bounce = email_address("bounce", domain);
                let (ok, reason) = verify(
                    &from,
                    &format!("mx.ourserver.com; spf=pass {name}={bounce}"),
                );
                assert_eq!(ok, expected, "{name} {domain}: {reason}");
            }
        }
        for properties in [
            format!("smtp.mailfrom=other.test smtp.mail={from}"),
            format!("smtp.mailfrom={from} smtp.mail=other.test"),
        ] {
            let (ok, reason) = verify(&from, &format!("mx.ourserver.com; spf=pass {properties}"));
            assert!(!ok, "{properties}: {reason}");
        }
    }

    #[test]
    fn email_dkim_identity_precedence_never_trusts_visible_header_from() {
        let from = email_address("user", "example.com");
        let from_subdomain = email_address("user", "mail.example.com");
        for (properties, expected) in [
            ("header.i=@example.com", true),
            ("header.i=@other.test", false),
            ("header.d=other.test header.i=@example.com", false),
            ("header.i=@other.test header.d=example.com", true),
            ("header.i=@example.com header.i=@other.test", false),
            ("header.from=example.com", false),
            ("", false),
        ] {
            let (ok, reason) = verify(&from, &format!("mx.ourserver.com; dkim=pass {properties}"));
            assert_eq!(ok, expected, "{properties}: {reason}");
        }
        assert!(verify_dkim_signer_identity(&from, "example.com"));
        assert!(verify_dkim_signer_identity(&from, "mail.example.com"));
        assert!(verify_dkim_signer_identity(&from_subdomain, "example.com"));
        assert!(!verify_dkim_signer_identity(&from, "other.test"));
        assert!(!verify_dkim_signer_identity(&from, ""));
        assert!(verify_dkim_signature_signer(
            &from,
            "v=1; a=rsa-sha256; d=example.com; s=selector; bh=x; b=y"
        ));
        assert!(!verify_dkim_signature_signer(
            &from,
            "v=1; d=other.test; i=@example.com"
        ));
        assert!(verify_dkim_signature_signer(
            &from,
            "v=1; i=@mail.example.com"
        ));
        assert!(!verify_dkim_signature_signer(&from, "v=1; s=selector"));
    }

    #[test]
    fn email_auth_fails_closed_on_missing_or_untrusted_or_ambiguous_headers() {
        let from = email_address("user", "example.com");
        assert!(!verify_sender_authentication(&from, None, "mx.ourserver.com").authenticated());
        assert!(
            !verify_sender_authentication(&from, Some("evil.test; dmarc=pass"), "mx.ourserver.com")
                .authenticated()
        );
        assert!(
            !verify_sender_authentication(
                &from,
                Some("mx.ourserver.com; dmarc=pass; dmarc=pass"),
                "mx.ourserver.com"
            )
            .authenticated()
        );
        assert!(
            !verify_sender_authentication(
                &from,
                Some(&format!(
                    "mx.ourserver.com; spf=pass spf=pass mailfrom={from}"
                )),
                "mx.ourserver.com"
            )
            .authenticated()
        );
        let debug = format!(
            "{:?}",
            verify_sender_authentication(
                &from,
                Some("mx.ourserver.com; dkim=pass header.i=@evil.test"),
                "mx.ourserver.com"
            )
        );
        assert!(debug.contains("[REDACTED]"));
        assert!(!debug.contains("evil.test"));
        assert!(verify(&from, "mx.ourserver.com; dmarc=pass").0);
        assert!(
            verify(
                &from,
                &format!(
                    "mx.ourserver.com; spf=pass smtp.mail={from}; dkim=pass header.i=@example.com"
                )
            )
            .0
        );
    }

    // ------------------------------------------------------------ PKCE

    fn valid_verifier(seed: &str) -> String {
        let mut value = seed.to_owned();
        while value.len() < PKCE_MIN_VERIFIER_LEN {
            value.push('a');
        }
        value
    }

    #[test]
    fn pkce_non_ascii_verifier_and_challenge_are_generic_invalid_codes() {
        let flow = NativeSignInFlow::new();
        let verifier = valid_verifier("native-flow-verifier-");
        let challenge = pkce_s256_challenge(&verifier).unwrap();
        flow.issue_code("code-1", challenge.clone(), 100);
        assert_eq!(
            flow.redeem_code("code-1", &format!("{verifier}\u{e9}"), 10),
            Err(NativeAuthError::CodeInvalid)
        );
        assert_eq!(
            flow.redeem_code("code-1", &verifier, 10),
            Err(NativeAuthError::CodeInvalid)
        );
        let non_ascii_challenge = format!("{challenge}\u{e9}");
        assert_eq!(
            verify_pkce_s256(&verifier, &non_ascii_challenge),
            Err(PkceError::NonAsciiChallenge)
        );
        flow.issue_code("code-2", non_ascii_challenge, 100);
        assert_eq!(
            flow.redeem_code("code-2", &verifier, 10),
            Err(NativeAuthError::CodeInvalid)
        );
        flow.issue_code("code-3", challenge, 100);
        assert_eq!(flow.redeem_code("code-3", &verifier, 10), Ok(()));
        assert_eq!(
            flow.redeem_code("code-3", &verifier, 10),
            Err(NativeAuthError::CodeInvalid)
        );
        flow.issue_code("code-4", pkce_s256_challenge(&verifier).unwrap(), 5);
        assert_eq!(
            flow.redeem_code("code-4", &verifier, 10),
            Err(NativeAuthError::CodeInvalid)
        );
    }

    #[test]
    fn pkce_rejects_invalid_charset_and_length_without_weakening_rules() {
        assert!(pkce_s256_challenge("verifier").is_err());
        assert!(pkce_s256_challenge(&"a".repeat(PKCE_MAX_VERIFIER_LEN + 1)).is_err());
        let invalid_chars = format!("{}!", "a".repeat(PKCE_MIN_VERIFIER_LEN - 1));
        assert_eq!(
            pkce_s256_challenge(&invalid_chars),
            Err(PkceError::InvalidVerifier)
        );
        let verifier = valid_verifier("pkce-charset-");
        let challenge = pkce_s256_challenge(&verifier).unwrap();
        assert_eq!(challenge.len(), 43);
        assert!(verify_pkce_s256(&verifier, &challenge).is_ok());
        assert_eq!(
            verify_pkce_s256(&verifier, &"A".repeat(43)),
            Err(PkceError::Mismatch)
        );
        assert_eq!(
            pkce_s256_challenge("caf\u{e9}"),
            Err(PkceError::NonAsciiVerifier)
        );
    }
}
