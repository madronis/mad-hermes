//! Self-contained Rust parity contracts for commits `58f2ba64abb..637fd8d9d4e`,
//! covering pairing, installation, gateway formatting, held inbound events,
//! compaction persistence, room-key retries, and file reads.
//!
//! I/O is either supplied by the caller or confined to an explicitly named
//! operation. State transitions accept timestamps and outcomes as values, which
//! keeps every race and retry deterministic to exercise.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use time::OffsetDateTime;
use zeroize::Zeroizing;

// Pairing, vault input, installation, and update safety.

/// A user approval produced from exactly one successful allowlist read.
#[derive(Debug, Clone, PartialEq)]
pub struct PairingApproval {
    /// Approved user identifier.
    pub user_id: String,
    /// Display name, possibly empty.
    pub user_name: String,
    /// Complete JSON document the caller must persist.
    pub updated_document: String,
}

/// Why a pairing update was refused or could not finish.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PairingApprovalError {
    /// The existing allowlist could not be read. It must remain untouched.
    Unreadable(String),
    /// The updated JSON could not be encoded.
    Encode(String),
    /// The single replacement write failed.
    Write(String),
}

impl fmt::Display for PairingApprovalError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unreadable(message) => write!(
                formatter,
                "refusing to rewrite an approved-users file that could not be read: {message}"
            ),
            Self::Encode(message) => {
                write!(formatter, "could not encode approved users: {message}")
            }
            Self::Write(message) => write!(formatter, "could not write approved users: {message}"),
        }
    }
}

impl std::error::Error for PairingApprovalError {}

impl PairingApprovalError {
    /// Refusal status used by the command-line approval operation.
    #[must_use]
    pub const fn exit_status(&self) -> i32 {
        1
    }
}

/// Approve one user with exactly one read and at most one replacement write.
///
/// `read` returns `Ok(None)` only when the allowlist is absent. Any read error,
/// malformed JSON, or non-object root stops before `write` is called. The parsed
/// object is carried directly into the update, avoiding a second read whose
/// contents could disagree with the safety check.
///
/// # Errors
///
/// Returns [`PairingApprovalError`] without writing when the original document
/// cannot safely be read, and returns write failures to the caller as nonzero
/// command failures.
pub fn approve_users_from_single_read<R, W>(
    mut read: R,
    mut write: W,
    user_id: &str,
    user_name: &str,
    approved_at: i64,
) -> Result<PairingApproval, PairingApprovalError>
where
    R: FnMut() -> io::Result<Option<String>>,
    W: FnMut(&str) -> io::Result<()>,
{
    let existing = read().map_err(|error| PairingApprovalError::Unreadable(error.to_string()))?;
    let mut document = match existing {
        None => serde_json::Map::new(),
        Some(source) => match serde_json::from_str::<serde_json::Value>(&source) {
            Ok(serde_json::Value::Object(document)) => document,
            Ok(_) => {
                return Err(PairingApprovalError::Unreadable(
                    "the JSON root is not an object".to_owned(),
                ));
            }
            Err(error) => return Err(PairingApprovalError::Unreadable(error.to_string())),
        },
    };
    let mut entry = serde_json::Map::new();
    entry.insert(
        "user_name".to_owned(),
        serde_json::Value::String(user_name.to_owned()),
    );
    entry.insert(
        "approved_at".to_owned(),
        serde_json::Value::Number(approved_at.into()),
    );
    document.insert(user_id.to_owned(), serde_json::Value::Object(entry));
    let updated_document = serde_json::to_string_pretty(&serde_json::Value::Object(document))
        .map_err(|error| PairingApprovalError::Encode(error.to_string()))?;
    write(&updated_document).map_err(|error| PairingApprovalError::Write(error.to_string()))?;
    Ok(PairingApproval {
        user_id: user_id.to_owned(),
        user_name: user_name.to_owned(),
        updated_document,
    })
}

/// Command exit status for a pairing result: success is zero, refusal is one.
#[must_use]
pub const fn pairing_exit_status(result: &Result<PairingApproval, PairingApprovalError>) -> i32 {
    match result {
        Ok(_) => 0,
        Err(error) => error.exit_status(),
    }
}

/// Fully collected login fields. Secret buffers are zeroized on drop, and the
/// debug representation never includes their contents.
pub struct VaultLogin {
    /// Visible item label.
    pub label: String,
    /// Origin on which the item may be filled.
    pub origin: String,
    /// Identifier kind, such as `email`.
    pub identifier_type: String,
    /// Visible login identifier.
    pub identifier: String,
    password: Zeroizing<String>,
    otp_secret: Zeroizing<String>,
}

impl fmt::Debug for VaultLogin {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VaultLogin")
            .field("label", &self.label)
            .field("origin", &self.origin)
            .field("identifier_type", &self.identifier_type)
            .field("identifier", &self.identifier)
            .field("password", &"[redacted]")
            .field("otp_secret", &"[redacted]")
            .finish()
    }
}

impl VaultLogin {
    /// Consume the item and return its secret fields in zeroizing buffers.
    #[must_use]
    pub fn into_secrets(self) -> (Zeroizing<String>, Zeroizing<String>) {
        (self.password, self.otp_secret)
    }
}

/// A vault add operation that ended before every field was available.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VaultAddError {
    /// Input ended at the named field, before storage was called.
    EarlyEof(&'static str),
    /// Only the login form is represented by this parity helper.
    UnsupportedKind(String),
}

impl VaultAddError {
    /// Early input termination is a clean command failure, never success.
    #[must_use]
    pub const fn exit_status(&self) -> i32 {
        1
    }
}

impl fmt::Display for VaultAddError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EarlyEof(field) => write!(
                formatter,
                "input ended before {field}; nothing was stored; exit status 1"
            ),
            Self::UnsupportedKind(kind) => {
                write!(
                    formatter,
                    "unsupported vault kind {kind:?}; nothing was stored"
                )
            }
        }
    }
}

impl std::error::Error for VaultAddError {}

fn next_vault_answer<I>(answers: &mut I, field: &'static str) -> Result<String, VaultAddError>
where
    I: Iterator<Item = String>,
{
    answers.next().ok_or(VaultAddError::EarlyEof(field))
}

fn required_vault_answer<I>(answers: &mut I, field: &'static str) -> Result<String, VaultAddError>
where
    I: Iterator<Item = String>,
{
    loop {
        let answer = next_vault_answer(answers, field)?;
        if !answer.trim().is_empty() {
            return Ok(answer);
        }
    }
}

/// Collect every login field before invoking `store`.
///
/// The answer sequence is kind, label, origin, identifier type, identifier,
/// password, and optional authenticator key. Blank kind and identifier type use
/// their defaults. EOF at any position, including the optional final field,
/// returns status 1 through the error and does not invoke `store`.
///
/// # Errors
///
/// Returns [`VaultAddError::EarlyEof`] for exhausted input or
/// [`VaultAddError::UnsupportedKind`] for a non-login form.
pub fn vault_add_login_from_answers<I, F>(answers: I, store: F) -> Result<(), VaultAddError>
where
    I: IntoIterator<Item = String>,
    F: FnOnce(VaultLogin),
{
    let mut answers = answers.into_iter();
    let kind = next_vault_answer(&mut answers, "kind")?;
    let kind = kind.trim().to_ascii_lowercase();
    let kind = if kind.is_empty() { "login" } else { &kind };
    if kind != "login" {
        return Err(VaultAddError::UnsupportedKind(kind.to_owned()));
    }
    let label = required_vault_answer(&mut answers, "label")?
        .trim()
        .to_owned();
    let origin = required_vault_answer(&mut answers, "origin")?
        .trim()
        .to_owned();
    let identifier_type = next_vault_answer(&mut answers, "identifier type")?;
    let identifier_type = identifier_type.trim().to_ascii_lowercase();
    let identifier_type = if identifier_type.is_empty() {
        "email".to_owned()
    } else {
        identifier_type
    };
    let identifier = required_vault_answer(&mut answers, "identifier")?
        .trim()
        .to_owned();
    let password = required_vault_answer(&mut answers, "password")?;
    let otp_secret = next_vault_answer(&mut answers, "authenticator key")?;
    store(VaultLogin {
        label,
        origin,
        identifier_type,
        identifier,
        password: Zeroizing::new(password),
        otp_secret: Zeroizing::new(otp_secret),
    });
    Ok(())
}

/// Strip the optional GNU checksum escaping marker and return a valid digest.
///
/// The first whitespace-delimited field is inspected. A single leading
/// backslash is ignored only when a full 64-digit hexadecimal SHA-256 follows.
#[must_use]
pub fn sha256sum_digest(checksum_line: &str) -> Option<&str> {
    let field = checksum_line.split_whitespace().next()?;
    let digest = field.strip_prefix('\\').unwrap_or(field);
    (digest.len() == 64 && digest.bytes().all(|byte| byte.is_ascii_hexdigit())).then_some(digest)
}

/// Whether a checksum utility line proves the expected SHA-256 digest.
#[must_use]
pub fn uv_digest_matches(checksum_line: &str, expected_hex: &str) -> bool {
    sha256sum_digest(checksum_line).is_some_and(|actual| actual.eq_ignore_ascii_case(expected_hex))
}

/// Invocation plan that lets `tar` see only a simple archive name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UvUnpackPlan {
    /// Fresh temporary directory in which extraction runs.
    pub working_directory: PathBuf,
    /// Archive path relative to `working_directory`.
    pub archive_name: &'static str,
    /// Arguments that avoid restoring archive ownership.
    pub tar_arguments: [&'static str; 3],
}

/// Plan extraction from inside the temporary directory, not through an escaped path.
#[must_use]
pub fn uv_unpack_plan(temp_dir: &Path) -> UvUnpackPlan {
    UvUnpackPlan {
        working_directory: temp_dir.to_path_buf(),
        archive_name: "uv.tar.gz",
        tar_arguments: ["-o", "-xzf", "uv.tar.gz"],
    }
}

/// Private files belonging to one desktop update run.
#[derive(Debug)]
pub struct DesktopRunPaths {
    run_dir: PathBuf,
    status_file: PathBuf,
    custody_file: PathBuf,
}

impl DesktopRunPaths {
    /// Newly created private run directory.
    #[must_use]
    pub fn run_dir(&self) -> &Path {
        &self.run_dir
    }

    /// Status JSON inside the private run directory.
    #[must_use]
    pub fn status_file(&self) -> &Path {
        &self.status_file
    }

    /// Custody file beside the update marker in the installation home.
    #[must_use]
    pub fn custody_file(&self) -> &Path {
        &self.custody_file
    }

    /// Remove this run's private directory and its custody file. Already-absent
    /// paths are ignored, and both removals are attempted before an error returns.
    ///
    /// # Errors
    ///
    /// Propagates a filesystem removal failure. The paths were created by
    /// [`create_private_update_run`] and are not caller-replaceable.
    pub fn finish(self) -> io::Result<()> {
        fn ignore_not_found(result: io::Result<()>) -> io::Result<()> {
            match result {
                Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
                other => other,
            }
        }

        let run_result = ignore_not_found(fs::remove_dir_all(&self.run_dir));
        let custody_result = ignore_not_found(fs::remove_file(&self.custody_file));
        run_result.and(custody_result)
    }
}

static UPDATE_RUN_NONCE: AtomicU64 = AtomicU64::new(0);

#[cfg(unix)]
fn private_update_dir_builder() -> fs::DirBuilder {
    use std::os::unix::fs::DirBuilderExt;

    let mut builder = fs::DirBuilder::new();
    builder.mode(0o700);
    builder
}

#[cfg(not(unix))]
fn private_update_dir_builder() -> fs::DirBuilder {
    fs::DirBuilder::new()
}

/// Create a unique update run directory and its private file paths.
///
/// Atomic directory creation rejects pre-existing links and directories. Owner-only
/// mode `0700` enforcement is Unix-only; other platforms use their user profile
/// ACLs. No status or custody file uses a fixed shared temporary pathname.
///
/// # Errors
///
/// Propagates temporary-directory and clock failures. Already-used candidate
/// names are retried without sleeping.
pub fn create_private_update_run(temp_root: &Path, home: &Path) -> io::Result<DesktopRunPaths> {
    let pid = std::process::id();
    let clock = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| io::Error::other(error.to_string()))?
        .as_nanos();
    for attempt in 0..1024_u32 {
        let sequence = UPDATE_RUN_NONCE.fetch_add(1, Ordering::Relaxed);
        let run_dir = temp_root.join(format!(
            "update-run-{pid}-{clock:x}-{sequence:x}-{attempt:x}"
        ));
        match private_update_dir_builder().create(&run_dir) {
            Ok(()) => {
                return Ok(DesktopRunPaths {
                    status_file: run_dir.join("status.json"),
                    custody_file: home.join(format!(
                        ".update-go.{pid}-{clock:x}-{sequence:x}-{attempt:x}"
                    )),
                    run_dir,
                });
            }
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "could not allocate a unique private update run directory",
    ))
}

/// Bash 3.2-compatible relaunch body. There are no comments inside `$(...)`.
pub const POSIX_RELAUNCH_SCRIPT: &str = r#"local lp
lp="$(cd "${RELAUNCH_CWD:-/}" 2>/dev/null || cd /
restore_user_proxy_env
env -u UPDATE_STATUS_FILE -u UPDATE_STARTED_AT -u UPDATE_HANDOFF_PID setsid "$RELAUNCH_TARGET" ${RELAUNCH_ARGS[@]+"${RELAUNCH_ARGS[@]}"} >/dev/null 2>&1 &
printf '%s\n' "$!")"
[ -n "$lp" ] || return 1
kill -0 "$lp" 2>/dev/null
"#;

/// Arguments for the unsigned custom-branch recovery tag.
#[must_use]
pub fn unsigned_recovery_tag_arguments(tag_name: &str) -> Vec<String> {
    ["-c", "tag.gpgSign=false", "tag", "--no-sign", tag_name]
        .into_iter()
        .map(str::to_owned)
        .collect()
}

// Gateway splitting, typed mentions, cell source, and version output.

fn leading_fence_run(line: &str) -> Option<&str> {
    let trimmed = line.trim_start_matches([' ', '\t']);
    let rest = trimmed.trim_start_matches('`');
    let run_len = trimmed.len() - rest.len();
    (run_len >= 3).then(|| &trimmed[..run_len])
}

fn fence_run(opener: &str) -> &str {
    &opener[..opener.len() - opener.trim_start_matches('`').len()]
}

fn is_fence_delimiter(line: &str) -> bool {
    leading_fence_run(line).is_some() && !line.trim_start_matches([' ', '\t', '`']).contains('`')
}

fn fence_step(line: &str, opener: Option<&str>) -> Option<String> {
    let trimmed = line.trim();
    let Some(run) = leading_fence_run(trimmed) else {
        return opener.map(str::to_owned);
    };
    match opener {
        None => is_fence_delimiter(trimmed).then(|| {
            let tag = trimmed[run.len()..]
                .split_whitespace()
                .next()
                .unwrap_or_default();
            format!("{run}{tag}")
        }),
        Some(open) => (run.len() < fence_run(open).len() || !is_fence_delimiter(trimmed))
            .then(|| open.to_owned()),
    }
}

fn fence_opener_after(text: &str, opener: Option<&str>) -> Option<String> {
    let mut current = opener.map(str::to_owned);
    for line in text.split('\n') {
        current = fence_step(line, current.as_deref());
    }
    current
}

fn fence_balance_headroom(text: &str) -> usize {
    text.split('\n')
        .filter_map(|line| fence_step(line, None))
        .map(|opener| {
            opener
                .chars()
                .count()
                .saturating_add(fence_run(&opener).len())
                .saturating_add(2)
        })
        .max()
        .unwrap_or(0)
}

fn char_budget(text: &str, budget: usize) -> usize {
    text.char_indices()
        .nth(budget)
        .map_or(text.len(), |(offset, _)| offset)
}

fn before_trailing_fence_open(text: &str, carry: Option<&str>) -> Option<usize> {
    let trimmed = text.trim_end();
    let (head, last) = trimmed.rsplit_once('\n').unwrap_or(("", trimmed));
    let inside_fence = if head.is_empty() {
        carry.is_some()
    } else {
        fence_opener_after(head, carry).is_some()
    };
    if fence_step(last.trim(), None).is_none() || inside_fence {
        return None;
    }
    Some(head.trim_end_matches('\n').len())
}

fn after_carried_fence_close<'a>(text: &'a str, carry: &str) -> Option<&'a str> {
    let text = text.trim_start_matches('\n');
    let (first, rest) = text.split_once('\n').unwrap_or((text, ""));
    let trimmed = first.trim();
    let closes = trimmed.starts_with('`')
        && trimmed.trim_matches('`').is_empty()
        && fence_step(trimmed, Some(carry)).is_none();
    closes.then(|| rest.trim_start_matches('\n'))
}

/// Split a long reply while balancing code fences at every message boundary.
///
/// A fence opener at the end of a nonempty chunk moves wholesale to the next
/// chunk. At the start of a chunk, the split advances into its code body instead.
/// Fence info strings and trailing text survive, and a source closer immediately
/// after a split is consumed rather than reopened into an empty code block.
/// Backticks following a mid-line cut remain code, not a false closing fence.
#[must_use]
pub fn split_gateway_reply(text: &str, max_chars: usize) -> Vec<String> {
    if text.is_empty() || max_chars == 0 {
        return Vec::new();
    }
    if text.chars().count() <= max_chars {
        return vec![text.to_owned()];
    }
    let headroom = fence_balance_headroom(text);
    let content_limit = max_chars.saturating_sub(headroom).max(1);
    let mut remaining = text;
    let mut carry: Option<String> = None;
    let mut chunks = Vec::new();

    while !remaining.is_empty() {
        if remaining.chars().count() <= content_limit
            && carry.is_none()
            && fence_opener_after(remaining, None).is_none()
        {
            chunks.push(remaining.to_owned());
            break;
        }
        let budget_split = char_budget(remaining, content_limit);
        let mut split_at = budget_split;
        if split_at == remaining.len() && carry.is_some() {
            split_at = remaining.len();
        } else if let Some(newline) = remaining[..split_at].rfind('\n')
            && newline > 0
            && newline >= split_at / 2
        {
            split_at = newline;
        }
        if let Some(before) = before_trailing_fence_open(&remaining[..split_at], carry.as_deref()) {
            split_at = if before == 0 { budget_split } else { before };
        }
        if split_at == 0 {
            split_at = char_budget(remaining, 1);
        }
        let mid_line = remaining.as_bytes().get(split_at) != Some(&b'\n');
        let body = &remaining[..split_at];
        let rest = remaining[split_at..].trim_start_matches('\n');
        let outgoing = fence_opener_after(body, carry.as_deref());
        let mut full = String::new();
        if let Some(open) = &carry {
            full.push_str(open);
            full.push('\n');
        }
        full.push_str(body);
        if let Some(open) = &outgoing {
            full.push('\n');
            full.push_str(fence_run(open));
        }
        if !full.is_empty() {
            chunks.push(full);
        }
        remaining = rest;
        carry = outgoing;
        if let Some(open) = carry.clone()
            && !mid_line
            && let Some(after) = after_carried_fence_close(remaining, &open)
        {
            remaining = after;
            carry = None;
        }
        if remaining.is_empty() {
            break;
        }
        if split_at == remaining.len() && carry.is_none() {
            chunks.push(remaining.to_owned());
            break;
        }
    }
    chunks
}

/// Whether text contains a standalone typed `@number` for exactly `bot_id`.
///
/// Only ASCII letters and digits block the token boundaries. This admits
/// punctuation, emphasis, and adjacent non-ASCII scripts while rejecting
/// emails, longer numbers, and longer handles.
#[must_use]
pub fn whatsapp_exact_number_mention(body: &str, bot_id: &str) -> bool {
    let bot_number = bot_id.split('@').next().unwrap_or(bot_id);
    if bot_number.is_empty() || !bot_number.bytes().all(|byte| byte.is_ascii_digit()) {
        return false;
    }
    let bytes = body.as_bytes();
    let mut index = 0_usize;
    while index < bytes.len() {
        if bytes[index] != b'@'
            || index
                .checked_sub(1)
                .is_some_and(|before| bytes[before].is_ascii_alphanumeric())
        {
            index += 1;
            continue;
        }
        let mut cursor = index + 1;
        if bytes.get(cursor) == Some(&b'+') {
            cursor += 1;
        }
        let digits_start = cursor;
        while bytes.get(cursor).is_some_and(u8::is_ascii_digit) {
            cursor += 1;
        }
        let valid_end = !bytes.get(cursor).is_some_and(u8::is_ascii_alphanumeric);
        if cursor > digits_start && valid_end && body.get(digits_start..cursor) == Some(bot_number)
        {
            return true;
        }
        index = cursor.max(index + 1);
    }
    false
}

/// One cached execution cell with source lines compatible with the parser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedCellSource {
    /// Stable per-cell filename used in stack frames.
    pub filename: String,
    source: String,
    lines: Vec<String>,
}

impl CachedCellSource {
    /// Original readable cell source.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// One-based cached source line, without shifting on Unicode separators.
    #[must_use]
    pub fn line(&self, number: usize) -> Option<&str> {
        number
            .checked_sub(1)
            .and_then(|index| self.lines.get(index))
            .map(String::as_str)
    }

    /// Number of source lines seen by compilation and diagnostics.
    #[must_use]
    pub fn line_count(&self) -> usize {
        self.lines.len()
    }
}

/// Cache of source for earlier execution cells.
#[derive(Debug, Default)]
pub struct CellSourceCache {
    cells: BTreeMap<usize, CachedCellSource>,
}

impl CellSourceCache {
    /// Create an empty source cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Cache one cell under a unique filename, preserving earlier cells.
    pub fn insert(&mut self, execution_count: usize, source: &str) -> &CachedCellSource {
        let mut lines = Vec::new();
        let mut start = 0_usize;
        let bytes = source.as_bytes();
        let mut index = 0_usize;
        while index < bytes.len() {
            match bytes[index] {
                b'\n' => {
                    lines.push(source[start..=index].to_owned());
                    index += 1;
                    start = index;
                }
                b'\r' => {
                    let next = index + 1;
                    let end = if bytes.get(next) == Some(&b'\n') {
                        next
                    } else {
                        index
                    };
                    let mut line = source[start..end].to_owned();
                    line.push('\n');
                    lines.push(line);
                    index = end + 1;
                    start = index;
                }
                _ => index += 1,
            }
        }
        if start < source.len() {
            lines.push(source[start..].to_owned());
        }
        self.cells
            .entry(execution_count)
            .insert_entry(CachedCellSource {
                filename: format!("<cell-{execution_count}>"),
                source: source.to_owned(),
                lines,
            })
            .into_mut()
    }

    /// Source of an earlier cell, if it was cached.
    #[must_use]
    pub fn get(&self, execution_count: usize) -> Option<&CachedCellSource> {
        self.cells.get(&execution_count)
    }
}

/// Resolved version provenance used by both the banner and version flag.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleaseIdentity {
    /// Running version, without a leading `v`.
    pub version: String,
    /// Running commit's Unix timestamp, when known.
    pub commit_epoch: Option<i64>,
    /// Frozen package date used only when provenance is absent or invalid.
    pub fallback_date: String,
}

/// Render a compact `YYYY.M.D` date from a commit epoch in UTC.
#[must_use]
pub fn release_date_utc(commit_epoch: Option<i64>, fallback_date: &str) -> String {
    commit_epoch
        .filter(|epoch| *epoch != 0)
        .and_then(|epoch| OffsetDateTime::from_unix_timestamp(epoch).ok())
        .map_or_else(
            || fallback_date.to_owned(),
            |date| format!("{}.{}.{}", date.year(), u8::from(date.month()), date.day()),
        )
}

/// Output stream selected for an early command-line response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CliStream {
    /// Normal version information.
    Stdout,
}

/// Early command-line response and successful exit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliEarlyResponse {
    /// Text with one trailing newline.
    pub text: String,
    /// Version output belongs on stdout.
    pub stream: CliStream,
    /// Early information responses succeed.
    pub exit_status: i32,
}

/// Render help without resolving version provenance, or version on stdout.
///
/// `resolve` is lazy and is never called for `--help`. Other arguments return
/// `None` so normal command dispatch can continue.
#[must_use]
pub fn legacy_cli_early_response<F>(argument: &str, resolve: F) -> Option<CliEarlyResponse>
where
    F: FnOnce() -> ReleaseIdentity,
{
    match argument {
        "--help" | "-h" => Some(CliEarlyResponse {
            text: "usage: hermes [options] [query]\n".to_owned(),
            stream: CliStream::Stdout,
            exit_status: 0,
        }),
        "--version" => {
            let identity = resolve();
            let date = release_date_utc(identity.commit_epoch, &identity.fallback_date);
            Some(CliEarlyResponse {
                text: format!("Hermes v{} ({date})\n", identity.version),
                stream: CliStream::Stdout,
                exit_status: 0,
            })
        }
        _ => None,
    }
}

// Telegram hand-offs, atomic topic publication, and rich text conversion.

/// Result of handing one inbound Telegram event to the gateway.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TelegramHandoffOutcome {
    /// The gateway accepted and completed the event.
    Accepted,
    /// Dispatch failed before gateway acceptance.
    FailedBeforeAccept,
    /// Dispatch failed after gateway acceptance.
    FailedAfterAccept,
    /// Cancellation arrived before gateway acceptance.
    CancelledBeforeAccept,
    /// Cancellation arrived after gateway acceptance.
    CancelledAfterAccept,
}

impl TelegramHandoffOutcome {
    fn accepted(self) -> bool {
        matches!(
            self,
            Self::Accepted | Self::FailedAfterAccept | Self::CancelledAfterAccept
        )
    }

    fn completed(self) -> bool {
        self == Self::Accepted
    }
}

/// State of buffered Telegram events and delayed redelivery.
#[derive(Debug, Default)]
pub struct TelegramHeldEvents {
    held: VecDeque<String>,
    redispatch_requested: bool,
}

impl TelegramHeldEvents {
    /// Create an empty held-event state machine.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Complete a normal event hand-off. Only pre-accept failure or cancellation
    /// re-holds it; every accepted event is consumed exactly once.
    pub fn finish_handoff(&mut self, event_id: &str, outcome: TelegramHandoffOutcome) {
        if !outcome.accepted() {
            self.held.push_back(event_id.to_owned());
        }
        if outcome.completed() && !self.held.is_empty() {
            self.redispatch_requested = true;
        }
    }

    /// Replay the oldest held event. A pre-accept failure returns it to the
    /// front, and an accepted or post-accept failure consumes it. Every successful
    /// replay requests another drain while additional held events remain.
    pub fn replay_one(&mut self, outcome: TelegramHandoffOutcome) -> Option<String> {
        let event_id = self.held.pop_front()?;
        if !outcome.accepted() {
            self.held.push_front(event_id.clone());
        }
        self.redispatch_requested = outcome.completed() && !self.held.is_empty();
        Some(event_id)
    }

    /// Observe and clear a request to flush held events after a good hand-off.
    pub fn take_redispatch_request(&mut self) -> bool {
        std::mem::take(&mut self.redispatch_requested)
    }

    /// Held event ids in replay order.
    #[must_use]
    pub fn held_ids(&self) -> Vec<&str> {
        self.held.iter().map(String::as_str).collect()
    }
}

/// Route and binding published as one Telegram topic state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopicBinding {
    /// Session named by incoming message routing.
    pub route_session_id: String,
    /// Session durably bound to the Telegram topic.
    pub topic_session_id: String,
    /// Monotonic publication revision.
    pub revision: u64,
}

/// A hand-off token whose route check may become stale before its bind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopicHandoff {
    session_id: String,
    revision: u64,
}

/// Serialized Telegram topic route and binding publication.
#[derive(Debug)]
pub struct TelegramTopicState {
    route_session_id: String,
    topic_session_id: String,
    revision: u64,
}

impl TelegramTopicState {
    /// Start with one session both routed and bound.
    #[must_use]
    pub fn new(session_id: &str) -> Self {
        Self {
            route_session_id: session_id.to_owned(),
            topic_session_id: session_id.to_owned(),
            revision: 0,
        }
    }

    /// Atomically implement `/new`: route and topic move before another
    /// publication can observe either one.
    pub fn reset(&mut self, fresh_session_id: &str) {
        self.revision = self.revision.saturating_add(1);
        fresh_session_id.clone_into(&mut self.route_session_id);
        fresh_session_id.clone_into(&mut self.topic_session_id);
    }

    /// Publish a hand-off's route switch and return its guarded bind token.
    pub fn begin_handoff(&mut self, target_session_id: &str) -> TopicHandoff {
        self.revision = self.revision.saturating_add(1);
        target_session_id.clone_into(&mut self.route_session_id);
        TopicHandoff {
            session_id: target_session_id.to_owned(),
            revision: self.revision,
        }
    }

    /// Bind a hand-off only if neither `/new` nor a newer switch changed its route.
    pub fn finish_handoff(&mut self, handoff: &TopicHandoff) -> bool {
        if self.revision != handoff.revision || self.route_session_id != handoff.session_id {
            return false;
        }
        self.topic_session_id.clone_from(&handoff.session_id);
        true
    }

    /// Perform any guarded bind, including a delayed reset bind. It cannot
    /// overwrite a topic already taken by a newer route switch.
    pub fn bind_if_route_holds(&mut self, expected_session_id: &str) -> bool {
        if self.route_session_id != expected_session_id {
            return false;
        }
        expected_session_id.clone_into(&mut self.topic_session_id);
        true
    }

    /// Consistent snapshot of the route, binding, and publication revision.
    #[must_use]
    pub fn snapshot(&self) -> TopicBinding {
        TopicBinding {
            route_session_id: self.route_session_id.clone(),
            topic_session_id: self.topic_session_id.clone(),
            revision: self.revision,
        }
    }
}

/// Explicit Google Chat markup dialect attached to every text message.
pub const GOOGLE_CHAT_MARKUP_SYNTAX: &str = "MARKUP_SYNTAX_CHAT";

/// One Google Chat text message with an explicit dialect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoogleChatTextMessage {
    /// Text converted from standard Markdown to Chat markup.
    pub text: String,
    /// Always [`GOOGLE_CHAT_MARKUP_SYNTAX`].
    pub markup_syntax: &'static str,
}

impl GoogleChatTextMessage {
    /// Format Markdown and declare the dialect of the resulting text.
    #[must_use]
    pub fn new(markdown: &str) -> Self {
        Self {
            text: google_chat_markup(markdown),
            markup_syntax: GOOGLE_CHAT_MARKUP_SYNTAX,
        }
    }
}

fn stash_markup(value: String, placeholders: &mut Vec<String>) -> String {
    let index = placeholders.len();
    placeholders.push(value);
    format!("\u{e000}{index}\u{e001}")
}

fn convert_headings(text: &str, placeholders: &mut Vec<String>) -> String {
    text.split('\n')
        .map(|line| {
            let heading_marks = line.bytes().take_while(|byte| *byte == b'#').count();
            if (1..=6).contains(&heading_marks) && line.as_bytes().get(heading_marks) == Some(&b' ')
            {
                let body = line[heading_marks + 1..].trim();
                stash_markup(format!("*{body}*"), placeholders)
            } else {
                line.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn convert_emphasis_runs(text: &str, width: usize, placeholders: &mut Vec<String>) -> String {
    let delimiter = "*".repeat(width);
    let mut output = String::with_capacity(text.len());
    let mut cursor = 0_usize;
    while let Some(relative) = text[cursor..].find(&delimiter) {
        let start = cursor + relative;
        output.push_str(&text[cursor..start]);
        let previous = text[..start].chars().next_back();
        let literal_left = previous.is_some_and(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '/' | ')' | ']')
        });
        let content_start = start + width;
        if literal_left
            || text[content_start..]
                .chars()
                .next()
                .is_none_or(char::is_whitespace)
        {
            output.push_str(&delimiter);
            cursor = content_start;
            continue;
        }
        let Some(relative_end) = text[content_start..].find(&delimiter) else {
            output.push_str(&delimiter);
            cursor = content_start;
            continue;
        };
        let end = content_start + relative_end;
        if text[..end]
            .chars()
            .next_back()
            .is_none_or(char::is_whitespace)
        {
            output.push_str(&delimiter);
            cursor = content_start;
            continue;
        }
        let content = &text[content_start..end];
        let replacement = if width == 3 {
            format!("*_{content}_*")
        } else {
            format!("*{content}*")
        };
        output.push_str(&stash_markup(replacement, placeholders));
        cursor = end + width;
    }
    output.push_str(&text[cursor..]);
    output
}

fn convert_chat_links(text: &str, placeholders: &mut Vec<String>) -> String {
    let mut output = String::with_capacity(text.len());
    let mut cursor = 0_usize;
    while let Some(relative) = text[cursor..].find('[') {
        let start = cursor + relative;
        output.push_str(&text[cursor..start]);
        let Some(label_end_relative) = text[start + 1..].find("](") else {
            output.push_str(&text[start..]);
            return output;
        };
        let label_end = start + 1 + label_end_relative;
        let Some(url_end_relative) = text[label_end + 2..].find(')') else {
            output.push_str(&text[start..]);
            return output;
        };
        let url_end = label_end + 2 + url_end_relative;
        let label = &text[start + 1..label_end];
        let url = &text[label_end + 2..url_end];
        let replacement = stash_markup(format!("<{url}|{label}>"), placeholders);
        output.push_str(&replacement);
        cursor = url_end + 1;
    }
    output.push_str(&text[cursor..]);
    output
}

fn collapse_nonindent_spaces(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut spaces = 0_usize;
    for character in text.chars() {
        if character == ' ' {
            spaces += 1;
            continue;
        }
        if spaces > 0 {
            let previous_nonspace = output
                .chars()
                .next_back()
                .is_some_and(|last| !last.is_whitespace());
            let kept = if spaces > 1 && !previous_nonspace {
                spaces
            } else {
                1
            };
            output.extend(std::iter::repeat_n(' ', kept));
            spaces = 0;
        }
        output.push(character);
    }
    if spaces > 0 {
        output.extend(std::iter::repeat_n(' ', spaces));
    }
    output
}

fn restore_markup_placeholders(mut text: String, placeholders: &[String]) -> String {
    for (index, value) in placeholders.iter().enumerate().rev() {
        text = text.replace(&format!("\u{e000}{index}\u{e001}"), value);
    }
    text
}

fn stash_fenced_code(markdown: &str, placeholders: &mut Vec<String>) -> String {
    let mut text = String::with_capacity(markdown.len());
    let mut cursor = 0_usize;
    while let Some(relative) = markdown[cursor..].find("```") {
        let start = cursor + relative;
        text.push_str(&markdown[cursor..start]);
        let after_opener = start + 3;
        let newline = markdown[after_opener..]
            .find('\n')
            .map(|at| after_opener + at);
        let same_line_close = markdown[after_opener..]
            .find("```")
            .map(|at| after_opener + at);
        let content_start = match (newline, same_line_close) {
            (Some(line_end), Some(close)) if close < line_end => after_opener,
            (Some(line_end), _) => line_end + 1,
            _ => after_opener,
        };
        let Some(close_relative) = markdown[content_start..].find("```") else {
            text.push_str(&markdown[start..]);
            cursor = markdown.len();
            break;
        };
        let close = content_start + close_relative;
        text.push_str(&stash_markup(
            markdown[start..close + 3].to_owned(),
            placeholders,
        ));
        cursor = close + 3;
    }
    if cursor < markdown.len() {
        text.push_str(&markdown[cursor..]);
    }
    text
}

fn strip_invisible_formatting(text: &mut String) {
    text.retain(|character| {
        !matches!(
            character,
            '\u{200b}'
                | '\u{200c}'
                | '\u{200d}'
                | '\u{200e}'
                | '\u{200f}'
                | '\u{2060}'
                | '\u{feff}'
        ) && !('\u{fe00}'..='\u{fe0f}').contains(&character)
            && !('\u{e0100}'..='\u{e01ef}').contains(&character)
    });
}

/// Convert the supported standard Markdown forms to Google Chat markup.
///
/// Fenced code is stashed before inline code, then bold, heading, and link
/// conversion runs. Placeholders are restored in nesting order. Invisible
/// formatting characters are stripped outside protected code, indentation stays
/// intact, and literal runs such as `x**2` and `src/**/*.rs` remain unchanged.
#[must_use]
pub fn google_chat_markup(markdown: &str) -> String {
    let mut placeholders = Vec::new();
    let markdown = stash_fenced_code(markdown, &mut placeholders);
    let mut text = String::with_capacity(markdown.len());
    let mut cursor = 0_usize;
    while let Some(relative) = markdown[cursor..].find('`') {
        let start = cursor + relative;
        text.push_str(&markdown[cursor..start]);
        let Some(end_relative) = markdown[start + 1..].find('`') else {
            text.push_str(&markdown[start..]);
            cursor = markdown.len();
            break;
        };
        let end = start + 1 + end_relative;
        text.push_str(&stash_markup(
            markdown[start..=end].to_owned(),
            &mut placeholders,
        ));
        cursor = end + 1;
    }
    if cursor < markdown.len() {
        text.push_str(&markdown[cursor..]);
    }
    text = convert_headings(&text, &mut placeholders);
    text = convert_emphasis_runs(&text, 3, &mut placeholders);
    text = convert_emphasis_runs(&text, 2, &mut placeholders);
    text = convert_chat_links(&text, &mut placeholders);
    strip_invisible_formatting(&mut text);
    text = collapse_nonindent_spaces(&text);
    restore_markup_placeholders(text, &placeholders)
}

fn table_header_body(piece: &str) -> Option<&str> {
    let mut lines = piece.splitn(3, '\n');
    let header = lines.next()?;
    let separator = lines.next()?;
    let body = lines.next()?;
    let valid_header = header.trim().starts_with('|') && header.trim().ends_with('|');
    let valid_separator = separator.trim().starts_with('|')
        && separator.trim().ends_with('|')
        && separator.contains('-')
        && separator
            .chars()
            .all(|character| matches!(character, '|' | '-' | ':' | ' ' | '\t'));
    (valid_header && valid_separator).then_some(body)
}

enum EmphasisToken {
    Marker {
        start: usize,
        mark: String,
        opens: bool,
        closes: bool,
    },
    Newline {
        start: usize,
        paragraph: bool,
    },
}

enum EmphasisOperation {
    Open(String, usize),
    Close,
    Cut,
}

fn push_code_newlines(text: &str, start: usize, end: usize, tokens: &mut Vec<EmphasisToken>) {
    for index in start..end {
        if text.as_bytes()[index] == b'\n' {
            tokens.push(EmphasisToken::Newline {
                start: index,
                paragraph: text.as_bytes().get(index + 1) == Some(&b'\n'),
            });
        }
    }
}

fn raw_emphasis_tokens(text: &str) -> Vec<EmphasisToken> {
    let bytes = text.as_bytes();
    let mut tokens = Vec::new();
    let mut index = 0_usize;
    while index < bytes.len() {
        if text[index..].starts_with("```") {
            let content = index + 3;
            let end = text[content..]
                .find("```")
                .map_or(text.len(), |relative| content + relative + 3);
            push_code_newlines(text, index, end, &mut tokens);
            index = end;
            continue;
        }
        if bytes[index] == b'`' {
            let mut end = index + 1;
            while end < bytes.len() && !matches!(bytes[end], b'`' | b'\n') {
                end += 1;
            }
            if bytes.get(end) == Some(&b'`') {
                index = end + 1;
                continue;
            }
        }
        if bytes[index] == b'\\' {
            index += 1;
            if index < bytes.len() {
                index += text[index..].chars().next().map_or(0, char::len_utf8);
            }
            continue;
        }
        if bytes[index] == b'\n' {
            tokens.push(EmphasisToken::Newline {
                start: index,
                paragraph: bytes.get(index + 1) == Some(&b'\n'),
            });
            index += 1;
            continue;
        }
        if bytes[index] == b'*' {
            let start = index;
            while bytes.get(index) == Some(&b'*') {
                index += 1;
            }
            tokens.push(EmphasisToken::Marker {
                start,
                mark: text[start..index].to_owned(),
                opens: text[index..]
                    .chars()
                    .next()
                    .is_some_and(|next| !next.is_whitespace()),
                closes: text[..start]
                    .chars()
                    .next_back()
                    .is_some_and(|previous| !previous.is_whitespace()),
            });
            continue;
        }
        if text[index..].starts_with("~~") || text[index..].starts_with("||") {
            tokens.push(EmphasisToken::Marker {
                start: index,
                mark: text[index..index + 2].to_owned(),
                opens: true,
                closes: true,
            });
            index += 2;
            continue;
        }
        if bytes[index].is_ascii() {
            index += 1;
        } else {
            index += text[index..].chars().next().map_or(0, char::len_utf8);
        }
    }
    tokens
}

fn telegram_emphasis_plan(bodies: &[&str]) -> Vec<Vec<String>> {
    let mut text = String::new();
    let mut cuts = VecDeque::new();
    for (index, body) in bodies.iter().enumerate() {
        text.push_str(body);
        if index + 1 < bodies.len() {
            cuts.push_back(text.len());
        }
    }

    let mut operations = Vec::new();
    let mut stack: Vec<(String, usize, usize, usize)> = Vec::new();
    let mut closed = BTreeSet::new();
    let mut line = 0_usize;
    let mut paragraph = 0_usize;
    for token in raw_emphasis_tokens(&text) {
        let start = match &token {
            EmphasisToken::Marker { start, .. } | EmphasisToken::Newline { start, .. } => *start,
        };
        while cuts.front().is_some_and(|cut| *cut <= start) {
            let _removed = cuts.pop_front();
            operations.push(EmphasisOperation::Cut);
        }
        match token {
            EmphasisToken::Newline {
                paragraph: blank, ..
            } => {
                line += 1;
                paragraph += usize::from(blank);
            }
            EmphasisToken::Marker {
                mark,
                opens,
                closes,
                ..
            } => {
                while stack
                    .last()
                    .is_some_and(|(mark, _, open_line, open_paragraph)| {
                        if mark == "**" {
                            *open_paragraph != paragraph
                        } else {
                            *open_line != line
                        }
                    })
                {
                    let _popped = stack.pop();
                }
                let mut left = mark.as_str();
                if closes {
                    while let Some((top, entry, _, _)) = stack.last() {
                        if !left.starts_with(top) {
                            break;
                        }
                        closed.insert(*entry);
                        left = &left[top.len()..];
                        operations.push(EmphasisOperation::Close);
                        let _popped = stack.pop();
                    }
                }
                if left == mark && opens {
                    if mark.bytes().all(|byte| byte == b'*') {
                        while !left.is_empty() {
                            let width = if left.len() >= 2 { 2 } else { 1 };
                            let part = &left[..width];
                            let entry = operations.len();
                            operations.push(EmphasisOperation::Open(part.to_owned(), entry));
                            stack.push((part.to_owned(), entry, line, paragraph));
                            left = &left[width..];
                        }
                    } else {
                        let entry = operations.len();
                        operations.push(EmphasisOperation::Open(mark.clone(), entry));
                        stack.push((mark, entry, line, paragraph));
                    }
                }
            }
        }
    }
    while cuts.pop_front().is_some() {
        operations.push(EmphasisOperation::Cut);
    }

    let mut plan = Vec::new();
    let mut open_marks = Vec::new();
    for operation in operations {
        match operation {
            EmphasisOperation::Cut => plan.push(open_marks.clone()),
            EmphasisOperation::Close => {
                let _popped = open_marks.pop();
            }
            EmphasisOperation::Open(mark, entry) => {
                if closed.contains(&entry) {
                    open_marks.push(mark);
                }
            }
        }
    }
    plan
}

/// Carry raw Telegram emphasis across already split chunks.
///
/// Fenced and inline code are masked before scanning, underscores stay literal,
/// and only delimiters paired with a real later close are carried. A repeated
/// pipe-table header is presentation text, so incoming markers follow its body.
#[must_use]
pub fn carry_telegram_emphasis(raw_chunks: &[String]) -> Vec<String> {
    if raw_chunks.len() <= 1 {
        return raw_chunks.to_vec();
    }
    let bodies: Vec<&str> = raw_chunks
        .iter()
        .map(|chunk| table_header_body(chunk).unwrap_or(chunk))
        .collect();
    let plan = telegram_emphasis_plan(&bodies);
    let mut current: Vec<String> = Vec::new();
    let mut output = Vec::with_capacity(raw_chunks.len());
    for (index, chunk) in raw_chunks.iter().enumerate() {
        let header_body = table_header_body(chunk);
        let body = header_body.unwrap_or(chunk);
        let mut rebuilt = String::new();
        if let Some(body) = header_body {
            let prefix_len = chunk.len() - body.len();
            rebuilt.push_str(&chunk[..prefix_len]);
        }
        for marker in &current {
            rebuilt.push_str(marker);
        }
        rebuilt.push_str(body);
        if let Some(next) = plan.get(index) {
            current.clone_from(next);
            for marker in current.iter().rev() {
                rebuilt.push_str(marker);
            }
        }
        output.push(rebuilt);
    }
    output
}

// Durable compaction and narrow optional host roles.

/// Narrow storage role that reads committed compaction counts.
pub trait CompressionCountReader {
    /// Stored count, or `None` when the bound row or read capability is absent.
    fn compression_count(&self, session_id: &str) -> Option<u64>;
}

/// Narrow storage role that writes committed compaction counts.
pub trait CompressionCountWriter {
    /// Store a count, returning whether the owner accepted and committed it.
    fn set_compression_count(&mut self, session_id: &str, count: u64) -> bool;
}

/// Commit paths that share the same durable count implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionCommitPath {
    /// Transcript rewritten in place.
    InPlace,
    /// Rotated transcript committed through a new boundary.
    Rotated,
    /// Externally owned transcript reported as compacted without a local write.
    External,
}

/// In-memory compaction count with a durable bound-session mirror.
#[derive(Debug)]
pub struct DurableCompactionCounter<S> {
    store: S,
    session_id: String,
    compression_count: u64,
    unsaved_committed_compactions: u64,
}

impl<S> DurableCompactionCounter<S>
where
    S: CompressionCountReader + CompressionCountWriter,
{
    /// Bind to a session and restore its committed count.
    #[must_use]
    pub fn bind(store: S, session_id: &str) -> Self {
        let mut counter = Self {
            store,
            session_id: session_id.to_owned(),
            compression_count: 0,
            unsaved_committed_compactions: 0,
        };
        counter.restore(false);
        counter
    }

    /// Rebind another session, dropping unsaved counts belonging to the old row.
    pub fn rebind_session(&mut self, session_id: &str) {
        let same = self.session_id == session_id;
        session_id.clone_into(&mut self.session_id);
        self.restore(same);
    }

    /// Merge memory and the same row after a boundary. A successful write of a
    /// higher memory count also persists every previously unsaved commit.
    pub fn sync_same_session(&mut self) {
        self.restore(true);
    }

    fn restore(&mut self, carry: bool) {
        if !carry {
            self.unsaved_committed_compactions = 0;
        }
        let Some(stored) = self.store.compression_count(&self.session_id) else {
            return;
        };
        if !carry || stored > self.compression_count {
            self.compression_count = stored;
        } else if self.compression_count > stored
            && self
                .store
                .set_compression_count(&self.session_id, self.compression_count)
        {
            self.unsaved_committed_compactions = 0;
        }
    }

    /// Mirror a summary attempt that has not committed yet.
    pub fn note_summarized_attempt(&mut self) {
        self.compression_count = self.compression_count.saturating_add(1);
    }

    /// Restore the count snapshot when a summary attempt is refused or rolled back.
    pub fn rollback_attempt(&mut self, count_before_attempt: u64) {
        self.compression_count = count_before_attempt;
    }

    /// Count one committed compaction through any transcript commit path.
    pub fn commit(&mut self, _path: CompactionCommitPath) {
        let Some(stored) = self.store.compression_count(&self.session_id) else {
            self.unsaved_committed_compactions =
                self.unsaved_committed_compactions.saturating_add(1);
            return;
        };
        let count = stored
            .saturating_add(1)
            .saturating_add(self.unsaved_committed_compactions);
        if self.store.set_compression_count(&self.session_id, count) {
            self.compression_count = count;
            self.unsaved_committed_compactions = 0;
        } else {
            self.unsaved_committed_compactions =
                self.unsaved_committed_compactions.saturating_add(1);
        }
    }

    /// Carry a parent count into a rotated child without lowering either count.
    pub fn carry_from_parent(&mut self, parent_count: u64) {
        self.compression_count = self.compression_count.max(parent_count);
        self.sync_same_session();
    }

    /// Current in-memory count.
    #[must_use]
    pub const fn count(&self) -> u64 {
        self.compression_count
    }

    /// Commits still waiting for a successful durable write.
    #[must_use]
    pub const fn unsaved_count(&self) -> u64 {
        self.unsaved_committed_compactions
    }

    /// Access the store for assertions or composition with other persistence.
    #[must_use]
    pub const fn store(&self) -> &S {
        &self.store
    }

    /// Mutably access the store, for owner capability updates or transaction scope.
    pub const fn store_mut(&mut self) -> &mut S {
        &mut self.store
    }
}

/// Receipt of a canonical compression operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalCompressionReceipt {
    /// Transcript actually committed, which can differ from the logical id's tip.
    pub target_session_id: String,
    /// Whether the mutation committed rather than being exact-retried or refused.
    pub committed: bool,
}

/// Apply a canonical compression receipt to the transcript it names.
///
/// When a restart left the live count cold, the stored target-row count is the
/// base. The live count is never lowered and the logical source id is not used.
pub fn note_canonical_compression<S>(
    store: &mut S,
    live_count: &mut u64,
    receipt: &CanonicalCompressionReceipt,
) where
    S: CompressionCountReader + CompressionCountWriter,
{
    if !receipt.committed {
        return;
    }
    let stored = store
        .compression_count(&receipt.target_session_id)
        .unwrap_or(0);
    *live_count = (*live_count).max(stored.saturating_add(1));
    if *live_count > stored {
        let _accepted = store.set_compression_count(&receipt.target_session_id, *live_count);
    }
}

/// Record a committed gateway-owned compaction without a canonical target.
pub fn note_gateway_compression<S>(
    store: &mut S,
    live_count: &mut u64,
    carried_count: u64,
    target_session_id: &str,
) where
    S: CompressionCountReader + CompressionCountWriter,
{
    *live_count = (*live_count).max(carried_count).saturating_add(1);
    let stored = store.compression_count(target_session_id).unwrap_or(0);
    if *live_count > stored {
        let _accepted = store.set_compression_count(target_session_id, *live_count);
    }
}

/// State left by a summary call and carried by a prepared compaction.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SummaryCallState {
    /// Selected summary route after fallback.
    pub summary_model: Option<String>,
    /// Most recent summary failure text.
    pub aux_model_failure_error: Option<String>,
    /// Route associated with the failure.
    pub aux_model_failure_model: Option<String>,
    /// Last fully resolved summary route.
    pub aux_resolved_model: Option<String>,
}

impl SummaryCallState {
    fn apply_legacy(&mut self, values: &BTreeMap<String, Option<String>>) {
        for (key, slot) in [
            ("summary_model", &mut self.summary_model),
            (
                "_last_aux_model_failure_error",
                &mut self.aux_model_failure_error,
            ),
            (
                "_last_aux_model_failure_model",
                &mut self.aux_model_failure_model,
            ),
            ("_last_aux_resolved_model", &mut self.aux_resolved_model),
        ] {
            if let Some(value) = values.get(key) {
                slot.clone_from(value);
            }
        }
    }
}

/// Call-state representation used by current and pre-update prepared passes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreparedCallState {
    /// Current typed call-state record.
    Current(SummaryCallState),
    /// Pre-update dictionary keyed by compressor attribute.
    Legacy(BTreeMap<String, Option<String>>),
    /// Restored summaries carry no live call state.
    Restored,
}

/// Prepared body plus the state that must splice with it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedSummary {
    /// Bare body extended by the next compaction.
    pub body: String,
    /// State representation of the completed pass.
    pub call_state: PreparedCallState,
}

/// Live summary state that adopts a prepared result.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PreparedSummaryOwner {
    /// Previous bare summary body.
    pub previous_summary: String,
    /// Route and failure state used by the next summary call.
    pub call_state: SummaryCallState,
}

/// Splice a prepared summary, accepting both typed and pre-update call state.
/// Missing legacy keys keep the live value; restored summaries change no call state.
pub fn adopt_prepared_summary(owner: &mut PreparedSummaryOwner, prepared: &PreparedSummary) {
    owner.previous_summary.clone_from(&prepared.body);
    match &prepared.call_state {
        PreparedCallState::Current(state) => owner.call_state.clone_from(state),
        PreparedCallState::Legacy(values) => owner.call_state.apply_legacy(values),
        PreparedCallState::Restored => {}
    }
}

/// Optional deferred-notice slot, absent by default on minimal hosts.
pub trait PendingNoticeRole {
    /// Staged notice, if this host has the slot and one is pending.
    fn pending_notice(&self) -> Option<&str> {
        let _ = self;
        None
    }
}

/// Optional engine-session slot, absent by default on minimal hosts.
pub trait EngineSessionRole {
    /// Opaque engine-session identifier, when held.
    fn engine_session(&self) -> Option<&str> {
        let _ = self;
        None
    }
}

/// Optional compaction-report slot, absent by default on minimal hosts.
pub trait CompressionReportRole {
    /// Report body, when present and correctly typed by the host.
    fn compression_report(&self) -> Option<&str> {
        let _ = self;
        None
    }
}

/// Optional timeout mirror, false by default on minimal hosts.
pub trait CompressionTimeoutRole {
    /// Whether the last owned compaction timed out.
    fn compression_timed_out(&self) -> bool {
        let _ = self;
        false
    }
}

/// Optional request-schema slot, absent by default on minimal hosts.
pub trait RequestSchemaRole {
    /// Number of request schemas carried by the host.
    fn request_schema_count(&self) -> Option<usize> {
        let _ = self;
        None
    }
}

/// Optional compaction-engine slot, absent by default on delegating hosts.
pub trait ContextEngineRole {
    /// Opaque engine identifier, when locally held.
    fn context_engine(&self) -> Option<&str> {
        let _ = self;
        None
    }
}

// Matrix missed-key retries and columnar file detection.

/// One Matrix device selected by the original room-key share.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct MatrixDevice {
    /// Fully qualified user identifier.
    pub user_id: String,
    /// Device identifier within that user.
    pub device_id: String,
}

impl MatrixDevice {
    /// Construct a device identity.
    #[must_use]
    pub fn new(user_id: &str, device_id: &str) -> Self {
        Self {
            user_id: user_id.to_owned(),
            device_id: device_id.to_owned(),
        }
    }
}

#[derive(Debug)]
struct MissedRoomKey {
    session_id: u64,
    key_index: u64,
    devices: BTreeSet<MatrixDevice>,
    next_claim_ms: u64,
}

/// Independent retry work for one room. It captures the original key, not the
/// latest message index, so devices can read messages sent while they waited.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatrixRoomKeyRetry {
    /// Room whose key is retried.
    pub room_id: String,
    /// Original outbound group-session id.
    pub session_id: u64,
    /// Original message index at which the key was first shared.
    pub key_index: u64,
    /// Devices still missing that original key.
    pub devices: Vec<MatrixDevice>,
    retry_id: u64,
}

/// Per-room retry scheduler. Only the same room can be retry-in-flight, so a
/// slow claim or send in one room never blocks another room's first message.
#[derive(Debug, Default)]
pub struct MatrixRoomKeyRetries {
    rooms: BTreeMap<String, MissedRoomKey>,
    active: BTreeMap<String, u64>,
    next_retry_id: u64,
}

impl MatrixRoomKeyRetries {
    /// Interval between one-time-key claims for the same room.
    pub const RESHARE_INTERVAL_MS: u64 = 60_000;

    /// Create an empty retry scheduler.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record devices skipped by a new share. A new session replaces the old
    /// room state, which implements rotation and membership-change invalidation.
    pub fn record_share(
        &mut self,
        room_id: &str,
        session_id: u64,
        key_index: u64,
        missed_devices: impl IntoIterator<Item = MatrixDevice>,
        now_ms: u64,
    ) {
        self.active.remove(room_id);
        self.rooms.insert(
            room_id.to_owned(),
            MissedRoomKey {
                session_id,
                key_index,
                devices: missed_devices.into_iter().collect(),
                next_claim_ms: now_ms.saturating_add(Self::RESHARE_INTERVAL_MS),
            },
        );
    }

    /// Start due retry work without waiting for a server or holding another
    /// room's lock. `None` means no claim is due or this room is already active.
    pub fn begin_retry(&mut self, room_id: &str, now_ms: u64) -> Option<MatrixRoomKeyRetry> {
        self.next_retry_id = self.next_retry_id.saturating_add(1);
        let retry_id = self.next_retry_id;
        let room = self.rooms.get_mut(room_id)?;
        if room.devices.is_empty()
            || self.active.contains_key(room_id)
            || now_ms < room.next_claim_ms
        {
            return None;
        }
        room.next_claim_ms = now_ms.saturating_add(Self::RESHARE_INTERVAL_MS);
        self.active.insert(room_id.to_owned(), retry_id);
        Some(MatrixRoomKeyRetry {
            room_id: room_id.to_owned(),
            session_id: room.session_id,
            key_index: room.key_index,
            devices: room.devices.iter().cloned().collect(),
            retry_id,
        })
    }

    /// Finish retry work after the server accepted direct key messages. Only
    /// delivered devices are removed; failures remain eligible for later retry.
    pub fn finish_retry(
        &mut self,
        retry: &MatrixRoomKeyRetry,
        delivered: impl IntoIterator<Item = MatrixDevice>,
    ) {
        if self.active.get(&retry.room_id) != Some(&retry.retry_id) {
            return;
        }
        self.active.remove(&retry.room_id);
        let Some(room) = self.rooms.get_mut(&retry.room_id) else {
            return;
        };
        if room.session_id != retry.session_id {
            room.devices.clear();
            return;
        }
        for device in delivered {
            room.devices.remove(&device);
        }
    }

    /// Abandon a failed attempt while keeping every missed device eligible.
    pub fn abandon_retry(&mut self, retry: &MatrixRoomKeyRetry) {
        if self.active.get(&retry.room_id) == Some(&retry.retry_id) {
            self.active.remove(&retry.room_id);
        }
    }

    /// Devices still missing the current key in one room.
    #[must_use]
    pub fn missed_devices(&self, room_id: &str) -> Vec<MatrixDevice> {
        self.rooms
            .get(room_id)
            .map_or_default(|room| room.devices.iter().cloned().collect())
    }
}

/// Columnar binary formats recognized by their own magic bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColumnarFormat {
    /// Parquet, including the encrypted-footer variant.
    Parquet,
    /// Optimized row columnar data.
    Orc,
    /// Feather data.
    Feather,
    /// Arrow stream or file data.
    Arrow,
}

impl ColumnarFormat {
    /// Human-readable format name suitable for a refusal.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Parquet => "Parquet",
            Self::Orc => "ORC",
            Self::Feather => "Feather",
            Self::Arrow => "Arrow",
        }
    }
}

/// Detect columnar bytes before text encodings are considered.
#[must_use]
pub fn columnar_magic(sample: &[u8]) -> Option<ColumnarFormat> {
    if sample.starts_with(b"PAR1") || sample.starts_with(b"PARE") {
        Some(ColumnarFormat::Parquet)
    } else if sample.starts_with(b"ORC") {
        Some(ColumnarFormat::Orc)
    } else if sample.starts_with(b"FEA1") {
        Some(ColumnarFormat::Feather)
    } else if sample.starts_with(b"ARROW1") {
        Some(ColumnarFormat::Arrow)
    } else {
        None
    }
}

/// Whether a path and its bytes agree on a columnar binary format.
///
/// Neither a suffix nor magic alone is sufficient: both must identify the same
/// Parquet, ORC, Feather, or Arrow format family.
#[must_use]
pub fn is_columnar_data(path: &Path, sample: &[u8]) -> bool {
    let Some(format) = columnar_magic(sample) else {
        return false;
    };
    let Some(extension) = path.extension().and_then(|suffix| suffix.to_str()) else {
        return false;
    };
    let has_suffix = |suffixes: &[&str]| {
        suffixes
            .iter()
            .any(|suffix| extension.eq_ignore_ascii_case(suffix))
    };
    match format {
        ColumnarFormat::Parquet => has_suffix(&["parquet", "pq"]),
        ColumnarFormat::Orc => has_suffix(&["orc"]),
        ColumnarFormat::Feather | ColumnarFormat::Arrow => has_suffix(&["feather", "arrow", "ipc"]),
    }
}

/// How a file reader should interpret the sampled bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileSampleKind {
    /// Ordinary UTF-8 or compatible plain text, regardless of filename suffix.
    Text,
    /// UTF-16 little-endian text.
    Utf16Le,
    /// UTF-16 big-endian text.
    Utf16Be,
    /// Columnar binary bytes that must be refused rather than decoded.
    Columnar(ColumnarFormat),
    /// Other bytes with enough NULs to be considered binary.
    OtherBinary,
}

/// Classify a path and read sample with matching columnar signatures first.
///
/// A columnar suffix alone does not force binary, and magic in a differently
/// named text file stays text. Matching signatures take precedence over UTF-16
/// heuristics even when the payload contains NUL bytes.
#[must_use]
pub fn classify_file_sample(path: &Path, sample: &[u8]) -> FileSampleKind {
    if let Some(format) = columnar_magic(sample).filter(|_| is_columnar_data(path, sample)) {
        return FileSampleKind::Columnar(format);
    }
    if sample.starts_with(&[0xff, 0xfe]) {
        return FileSampleKind::Utf16Le;
    }
    if sample.starts_with(&[0xfe, 0xff]) {
        return FileSampleKind::Utf16Be;
    }
    let pairs = sample.len() / 2;
    if pairs > 0 {
        let even_nuls = sample.iter().step_by(2).filter(|byte| **byte == 0).count();
        let odd_nuls = sample
            .iter()
            .skip(1)
            .step_by(2)
            .filter(|byte| **byte == 0)
            .count();
        if odd_nuls * 2 >= pairs && even_nuls == 0 {
            return FileSampleKind::Utf16Le;
        }
        if even_nuls * 2 >= pairs && odd_nuls == 0 {
            return FileSampleKind::Utf16Be;
        }
    }
    let mut nuls = 0_usize;
    for &byte in sample {
        if byte == 0 {
            nuls += 1;
        }
    }
    if nuls * 10 >= sample.len().max(1) {
        FileSampleKind::OtherBinary
    } else {
        FileSampleKind::Text
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    #[derive(Debug, Default)]
    struct MemoryCounts {
        values: BTreeMap<String, u64>,
        writable: bool,
        writes: usize,
    }

    impl CompressionCountReader for MemoryCounts {
        fn compression_count(&self, session_id: &str) -> Option<u64> {
            self.values.get(session_id).copied()
        }
    }

    impl CompressionCountWriter for MemoryCounts {
        fn set_compression_count(&mut self, session_id: &str, count: u64) -> bool {
            self.writes += 1;
            if self.writable {
                self.values.insert(session_id.to_owned(), count);
            }
            self.writable
        }
    }

    fn store_with(session_id: &str, count: u64) -> MemoryCounts {
        MemoryCounts {
            values: BTreeMap::from([(session_id.to_owned(), count)]),
            writable: true,
            writes: 0,
        }
    }

    #[test]
    fn pairing_uses_one_read_and_preserves_existing_users() {
        let reads = Cell::new(0);
        let writes = RefCell::new(Vec::new());
        let original = r#"{"old":{"user_name":"Existing","custom":7}}"#;
        let approval = approve_users_from_single_read(
            || {
                reads.set(reads.get() + 1);
                Ok(Some(original.to_owned()))
            },
            |document| {
                writes.borrow_mut().push(document.to_owned());
                Ok(())
            },
            "new-user",
            "New User",
            42,
        )
        .unwrap();

        assert_eq!(reads.get(), 1);
        assert_eq!(writes.borrow().len(), 1);
        assert_eq!(pairing_exit_status(&Ok(approval.clone())), 0);
        let saved: serde_json::Value = serde_json::from_str(&approval.updated_document).unwrap();
        assert_eq!(saved["old"]["custom"], 7);
        assert_eq!(saved["new-user"]["approved_at"], 42);
        assert_eq!(saved["new-user"]["user_name"], "New User");
    }

    #[test]
    fn pairing_refusal_never_writes_and_exits_nonzero() {
        for read_result in [
            Err(io::Error::new(io::ErrorKind::PermissionDenied, "denied")),
            Ok(Some("{ truncated".to_owned())),
            Ok(Some("[]".to_owned())),
        ] {
            let mut read_result = Some(read_result);
            let reads = Cell::new(0);
            let writes = Cell::new(0);
            let result = approve_users_from_single_read(
                || {
                    reads.set(reads.get() + 1);
                    read_result.take().unwrap_or(Ok(None))
                },
                |_| {
                    writes.set(writes.get() + 1);
                    Ok(())
                },
                "new-user",
                "New User",
                42,
            );
            assert_eq!(reads.get(), 1);
            assert_eq!(writes.get(), 0);
            assert_eq!(pairing_exit_status(&result), 1);
            assert!(matches!(result, Err(PairingApprovalError::Unreadable(_))));
        }
    }

    #[test]
    fn pairing_write_failure_is_also_a_nonzero_refusal() {
        let result = approve_users_from_single_read(
            || Ok(None),
            |_| Err(io::Error::other("full")),
            "user",
            "",
            1,
        );
        assert_eq!(result.unwrap_err().exit_status(), 1);
    }

    fn login_answers() -> Vec<String> {
        [
            "login",
            "Example login",
            "https://example.invalid",
            "email",
            "person@example.invalid",
            "not-a-real-password",
            "",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect()
    }

    #[test]
    fn vault_every_early_eof_stores_nothing_and_exits_one() {
        for prefix_len in 0..login_answers().len() {
            let stored = Cell::new(false);
            let result =
                vault_add_login_from_answers(login_answers().into_iter().take(prefix_len), |_| {
                    stored.set(true);
                });
            assert!(!stored.get(), "prefix {prefix_len} was stored");
            let error = result.unwrap_err();
            assert_eq!(error.exit_status(), 1, "prefix {prefix_len}");
            assert!(error.to_string().contains("nothing was stored"));
        }
    }

    #[test]
    fn vault_stores_only_after_the_optional_final_answer_arrives() {
        let stored = RefCell::new(Vec::new());
        vault_add_login_from_answers(login_answers(), |login| {
            stored.borrow_mut().push(login);
        })
        .unwrap();
        let saved = stored.borrow();
        assert_eq!(saved.len(), 1);
        assert_eq!(saved[0].identifier_type, "email");
        let debug = format!("{:?}", saved[0]);
        assert!(!debug.contains("not-a-real-password"));
        assert!(debug.contains("[redacted]"));
    }

    #[test]
    fn checksum_marker_is_removed_before_digest_comparison() {
        let digest = "aB09".repeat(16);
        assert_eq!(
            sha256sum_digest(&format!("{digest}  file")),
            Some(digest.as_str())
        );
        assert_eq!(
            sha256sum_digest(&format!("\\{digest}  odd\\name")),
            Some(digest.as_str())
        );
        assert!(uv_digest_matches(
            &format!("\\{digest}  file"),
            &digest.to_uppercase()
        ));
        assert!(!uv_digest_matches("\\not-a-digest  file", &digest));
    }

    #[test]
    fn uv_unpacks_inside_its_temporary_directory() {
        let plan = uv_unpack_plan(Path::new("odd\\name"));
        assert_eq!(plan.working_directory, Path::new("odd\\name"));
        assert_eq!(plan.archive_name, "uv.tar.gz");
        assert_eq!(plan.tar_arguments, ["-o", "-xzf", "uv.tar.gz"]);
        assert!(!plan.tar_arguments.iter().any(|arg| arg.contains("odd")));
    }

    #[test]
    fn desktop_run_files_are_unique_private_and_cleaned_up() {
        let temporary = tempfile::tempdir().unwrap();
        let home = temporary.path().join("home");
        fs::create_dir(&home).unwrap();
        let first = create_private_update_run(temporary.path(), &home).unwrap();
        let second = create_private_update_run(temporary.path(), &home).unwrap();
        assert_ne!(first.run_dir(), second.run_dir());
        assert_ne!(first.custody_file(), second.custody_file());
        assert_eq!(first.status_file().parent(), Some(first.run_dir()));
        assert_eq!(first.custody_file().parent(), Some(home.as_path()));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(first.run_dir()).unwrap().permissions().mode();
            assert_eq!(mode & 0o077, 0);
        }
        let first_dir = first.run_dir().to_path_buf();
        let first_custody = first.custody_file().to_path_buf();
        fs::write(&first_custody, "custody").unwrap();
        first.finish().unwrap();
        assert!(!first_dir.exists());
        assert!(!first_custody.exists());
        second.finish().unwrap();
    }

    #[test]
    fn relaunch_substitution_has_no_comments_and_recovery_tag_is_unsigned() {
        let substitution = POSIX_RELAUNCH_SCRIPT
            .split("lp=\"$(")
            .nth(1)
            .and_then(|tail| tail.split(")\"").next())
            .unwrap();
        assert!(!substitution.contains('#'));
        assert!(substitution.contains("printf '%s\\n' \"$!\""));

        let arguments = unsigned_recovery_tag_arguments("pre-update-20261229-010203");
        assert_eq!(
            arguments,
            [
                "-c",
                "tag.gpgSign=false",
                "tag",
                "--no-sign",
                "pre-update-20261229-010203",
            ]
        );
    }

    fn assert_balanced(chunks: &[String]) {
        for chunk in chunks {
            assert_eq!(fence_opener_after(chunk, None), None, "{chunk:?}");
            assert!(!chunk.contains("```ts\n```"), "empty block: {chunk:?}");
        }
    }

    #[test]
    fn fence_boundaries_emit_no_empty_code_blocks() {
        for limit in [20, 60, 100] {
            let closing = format!("```ts\n{}\n```\nExplanation.", "x".repeat(70));
            let opening = format!("{}\n```ts\n{}\n```", "p".repeat(30), "x".repeat(70));
            let both = format!(
                "```\n{}\n```\n```ts\n{}\n```",
                "x".repeat(70),
                "z".repeat(70)
            );
            for text in [closing, opening, both] {
                let requires_split = text.chars().count() > limit;
                let chunks = split_gateway_reply(&text, limit);
                assert_eq!(
                    chunks.len() > 1,
                    requires_split,
                    "limit {limit}: {chunks:?}"
                );
                assert_balanced(&chunks);
            }
        }
    }

    #[test]
    fn all_fence_line_text_survives_a_boundary() {
        for line in [
            "```python title=KEEPME",
            "```npm install KEEPME``` then restart",
        ] {
            let text = format!("{}\n{line}\n{}\n```", "p".repeat(50), "x".repeat(150));
            for limit in [60, 100] {
                let chunks = split_gateway_reply(&text, limit);
                assert_eq!(chunks.join(" ").matches("KEEPME").count(), 1, "{chunks:?}");
                assert_balanced(&chunks);
            }
        }
    }

    #[test]
    fn midline_backticks_and_bare_inner_fences_are_not_consumed() {
        let text = format!("```py\n{}```KEEP\n{}\n```", "x".repeat(70), "y".repeat(100));
        let chunks = split_gateway_reply(&text, 60);
        assert_eq!(chunks.join("").matches("KEEP").count(), 1);
        assert_balanced(&chunks);

        let outer = format!(
            "````markdown\n{}\n```\nafter bare\n````\n{}",
            "x".repeat(40),
            "y".repeat(60)
        );
        let chunks = split_gateway_reply(&outer, 60);
        let bare = chunks
            .join("\n")
            .lines()
            .filter(|line| *line == "```")
            .count();
        assert_eq!(bare, 1, "{chunks:?}");
        assert_balanced(&chunks);
    }

    #[test]
    fn whatsapp_mentions_require_the_exact_delimited_number() {
        let bot = "15551230000@s.whatsapp.net";
        for body in [
            "Order 15551230000 is ready",
            "Invoice 9915551230000001",
            "order@15551230000.example",
            "@15551230000abc",
            "@155512300001",
        ] {
            assert!(!whatsapp_exact_number_mention(body, bot), "{body}");
        }
        for body in [
            "@15551230000 status",
            "Please (@+15551230000), help",
            "hi @15551230000.",
            "_@15551230000 help_",
            "请@15551230000帮我看看",
            "Thanks.@15551230000",
            "@15551230000.please check",
        ] {
            assert!(whatsapp_exact_number_mention(body, bot), "{body}");
        }
    }

    #[test]
    fn cell_cache_keeps_earlier_source_and_parser_line_boundaries() {
        let mut cache = CellSourceCache::new();
        cache.insert(1, "def f(x):\r\n    return 1 / x\r");
        cache.insert(2, "def g():\n    return 2\n");
        for separator in ["\u{2028}", "\u{000c}", "\u{0085}"] {
            let source = format!("label = 'a{separator}b'\r\ndef g():\n    return 1 / 0\n");
            cache.insert(3, &source);
            let cell = cache.get(3).unwrap();
            assert_eq!(cell.filename, "<cell-3>");
            assert_eq!(cell.line_count(), 3, "{source:?}");
            assert_eq!(cell.line(2), Some("def g():\n"));
            assert_eq!(cell.line(3), Some("    return 1 / 0\n"));
            assert_eq!(cell.source(), source);
        }
        assert_eq!(cache.get(1).unwrap().line(2), Some("    return 1 / x\n"));
        assert_eq!(cache.get(1).unwrap().line_count(), 2);
        assert_eq!(cache.get(2).unwrap().source(), "def g():\n    return 2\n");
        assert_eq!(cache.get(99), None);
    }

    #[test]
    fn version_uses_utc_and_help_never_resolves_provenance() {
        let help = legacy_cli_early_response("--help", || {
            panic!("help probed version provenance");
        })
        .unwrap();
        assert!(!help.text.contains("2024."));

        let identity = || ReleaseIdentity {
            version: "1.2.3".to_owned(),
            commit_epoch: Some(1_704_067_200),
            fallback_date: "2000.1.1".to_owned(),
        };
        let version = legacy_cli_early_response("--version", identity).unwrap();
        assert_eq!(version.text, "Hermes v1.2.3 (2024.1.1)\n");
        assert_eq!(version.stream, CliStream::Stdout);
        assert_eq!(version.exit_status, 0);
        assert_eq!(release_date_utc(None, "2031.2.3"), "2031.2.3");
        assert_eq!(release_date_utc(Some(i64::MAX), "fallback"), "fallback");
    }

    #[test]
    fn held_events_rehold_only_pre_accept_failures_and_cancellation() {
        for outcome in [
            TelegramHandoffOutcome::FailedBeforeAccept,
            TelegramHandoffOutcome::CancelledBeforeAccept,
        ] {
            let mut state = TelegramHeldEvents::new();
            state.finish_handoff("event", outcome);
            assert_eq!(state.held_ids(), ["event"], "{outcome:?}");
        }
        for outcome in [
            TelegramHandoffOutcome::Accepted,
            TelegramHandoffOutcome::FailedAfterAccept,
            TelegramHandoffOutcome::CancelledAfterAccept,
        ] {
            let mut state = TelegramHeldEvents::new();
            state.finish_handoff("event", outcome);
            assert!(state.held_ids().is_empty(), "{outcome:?}");
        }
    }

    #[test]
    fn accepted_replay_failure_drops_only_the_accepted_event() {
        let mut state = TelegramHeldEvents::new();
        state.finish_handoff("accepted", TelegramHandoffOutcome::FailedBeforeAccept);
        state.finish_handoff("next", TelegramHandoffOutcome::FailedBeforeAccept);
        assert_eq!(
            state.replay_one(TelegramHandoffOutcome::FailedAfterAccept),
            Some("accepted".to_owned())
        );
        assert_eq!(state.held_ids(), ["next"]);

        assert_eq!(
            state.replay_one(TelegramHandoffOutcome::CancelledAfterAccept),
            Some("next".to_owned())
        );
        assert!(state.held_ids().is_empty());
    }

    #[test]
    fn successful_replay_requests_every_remaining_held_event() {
        let mut state = TelegramHeldEvents::new();
        for event in ["first", "second", "third"] {
            state.finish_handoff(event, TelegramHandoffOutcome::FailedBeforeAccept);
        }

        assert_eq!(
            state.replay_one(TelegramHandoffOutcome::Accepted),
            Some("first".to_owned())
        );
        assert_eq!(state.held_ids(), ["second", "third"]);
        assert!(state.take_redispatch_request());
        assert!(!state.take_redispatch_request());

        assert_eq!(
            state.replay_one(TelegramHandoffOutcome::Accepted),
            Some("second".to_owned())
        );
        assert_eq!(state.held_ids(), ["third"]);
        assert!(state.take_redispatch_request());

        assert_eq!(
            state.replay_one(TelegramHandoffOutcome::Accepted),
            Some("third".to_owned())
        );
        assert!(state.held_ids().is_empty());
        assert!(!state.take_redispatch_request());
    }

    #[test]
    fn pre_accept_replay_failure_stays_held_until_a_good_handoff() {
        let mut state = TelegramHeldEvents::new();
        state.finish_handoff("first", TelegramHandoffOutcome::FailedBeforeAccept);
        assert_eq!(
            state.replay_one(TelegramHandoffOutcome::FailedBeforeAccept),
            Some("first".to_owned())
        );
        assert_eq!(state.held_ids(), ["first"]);
        assert!(!state.take_redispatch_request());

        state.finish_handoff("second", TelegramHandoffOutcome::Accepted);
        assert!(state.take_redispatch_request());
        assert_eq!(
            state.replay_one(TelegramHandoffOutcome::Accepted),
            Some("first".to_owned())
        );
        assert!(state.held_ids().is_empty());
    }

    #[test]
    fn topic_reset_is_atomic_and_stale_handoffs_cannot_undo_it() {
        let mut state = TelegramTopicState::new("old");
        let handoff = state.begin_handoff("handoff");
        state.reset("fresh");
        assert!(!state.finish_handoff(&handoff));
        assert_eq!(
            state.snapshot(),
            TopicBinding {
                route_session_id: "fresh".to_owned(),
                topic_session_id: "fresh".to_owned(),
                revision: 2,
            }
        );

        assert!(!state.bind_if_route_holds("handoff"));
        assert_eq!(state.snapshot().topic_session_id, "fresh");
    }

    #[test]
    fn delayed_reset_bind_never_overwrites_a_newer_switch() {
        let mut state = TelegramTopicState::new("old");
        state.reset("fresh");
        let newer = state.begin_handoff("newer");
        assert!(!state.bind_if_route_holds("fresh"));
        assert!(state.finish_handoff(&newer));
        assert_eq!(state.snapshot().route_session_id, "newer");
        assert_eq!(state.snapshot().topic_session_id, "newer");
    }

    #[test]
    fn google_chat_declares_its_dialect_and_preserves_nested_markup() {
        let cases = [
            ("**Use `--dry-run`**", "*Use `--dry-run`*"),
            ("## Run `update`", "*Run `update`*"),
            ("[`x`](http://b)", "<http://b|`x`>"),
            ("- a\n    - b", "- a\n    - b"),
            ("2**8 + 3**2", "2**8 + 3**2"),
            ("a ** 2 + b ** 2", "a ** 2 + b ** 2"),
            ("(x + 1)**2 + a[0]**2", "(x + 1)**2 + a[0]**2"),
            ("f(**a, **b)", "f(**a, **b)"),
            (
                "ls src/**/*.rs tests/**/*.rs",
                "ls src/**/*.rs tests/**/*.rs",
            ),
            (
                "2**8 is **big**, 这是**重点**内容, **PR**s",
                "2**8 is *big*, 这是*重点*内容, *PR*s",
            ),
            ("***both***", "*_both_*"),
        ];
        for (markdown, expected) in cases {
            let message = GoogleChatTextMessage::new(markdown);
            assert_eq!(message.text, expected, "{markdown}");
            assert_eq!(message.markup_syntax, "MARKUP_SYNTAX_CHAT");
        }
    }

    #[test]
    fn google_chat_protects_fenced_code_and_strips_invisible_formatting() {
        let fenced = "```\nrun `echo **x**`\n```";
        let markdown = format!("before\u{200b}\n{fenced}\n**after**\u{fe0f}");
        assert_eq!(
            google_chat_markup(&markdown),
            format!("before\n{fenced}\n*after*")
        );

        for character in [
            '\u{200b}',
            '\u{200c}',
            '\u{200d}',
            '\u{200e}',
            '\u{200f}',
            '\u{2060}',
            '\u{feff}',
            '\u{fe00}',
            '\u{fe0f}',
            '\u{e0100}',
            '\u{e01ef}',
        ] {
            assert_eq!(google_chat_markup(&format!("a{character}b")), "ab");
        }
    }

    #[test]
    fn telegram_emphasis_survives_repeated_table_headers() {
        let raw = vec![
            "| key | value |\n|---|---|\n| one | 1 |\n*start ".to_owned(),
            "| key | value |\n|---|---|\ncontinued and finished*".to_owned(),
            "| key | value |\n|---|---|\nordinary tail".to_owned(),
        ];
        let styled = carry_telegram_emphasis(&raw);
        assert!(styled[0].ends_with("*start *"));
        assert!(styled[1].contains("|---|---|\n*continued and finished*"));
        assert_eq!(styled[2], raw[2]);
    }

    #[test]
    fn telegram_ignores_underscores_code_and_unmatched_markers_across_chunks() {
        let chunks = [
            vec!["snake_case".to_owned(), "_name 保持 literal".to_owned()],
            vec![
                "```\nrun *fenced".to_owned(),
                "*\n```\n`code *stars".to_owned(),
                "*` tail".to_owned(),
            ],
            vec!["prefix *not ".to_owned(), "closed".to_owned()],
        ];
        for raw in chunks {
            assert_eq!(carry_telegram_emphasis(&raw), raw);
        }
    }

    #[test]
    fn durable_count_tracks_every_commit_path_exactly_once() {
        for path in [
            CompactionCommitPath::InPlace,
            CompactionCommitPath::Rotated,
            CompactionCommitPath::External,
        ] {
            let mut counter = DurableCompactionCounter::bind(store_with("s", 7), "s");
            counter.note_summarized_attempt();
            counter.commit(path);
            assert_eq!(counter.count(), 8, "{path:?}");
            assert_eq!(counter.store().values["s"], 8);
            assert_eq!(counter.unsaved_count(), 0);
        }
    }

    #[test]
    fn refused_attempt_does_not_leak_into_the_next_commit() {
        let mut counter = DurableCompactionCounter::bind(store_with("s", 0), "s");
        counter.note_summarized_attempt();
        counter.commit(CompactionCommitPath::InPlace);
        assert_eq!(counter.count(), 1);
        assert_eq!(counter.store().values["s"], 1);

        counter.note_summarized_attempt();
        counter.rollback_attempt(1);
        counter.commit(CompactionCommitPath::InPlace);
        assert_eq!(counter.count(), 2);
        assert_eq!(counter.store().values["s"], 2);
    }

    #[test]
    fn next_successful_write_stores_previously_unsaved_commits() {
        let mut store = store_with("s", 0);
        store.writable = false;
        let mut counter = DurableCompactionCounter::bind(store, "s");
        counter.note_summarized_attempt();
        counter.commit(CompactionCommitPath::External);
        assert_eq!(counter.count(), 1);
        assert_eq!(counter.unsaved_count(), 1);
        assert_eq!(counter.store().values["s"], 0);

        counter.store_mut().writable = true;
        counter.commit(CompactionCommitPath::External);
        assert_eq!(counter.count(), 2);
        assert_eq!(counter.store().values["s"], 2);
        assert_eq!(counter.unsaved_count(), 0);
    }

    #[test]
    fn rebind_that_persists_unsaved_commits_clears_them() {
        let mut store = store_with("s", 0);
        store.writable = false;
        let mut counter = DurableCompactionCounter::bind(store, "s");
        counter.note_summarized_attempt();
        counter.commit(CompactionCommitPath::External);
        assert_eq!(counter.unsaved_count(), 1);

        counter.store_mut().writable = true;
        counter.sync_same_session();
        assert_eq!(counter.store().values["s"], 1);
        assert_eq!(counter.unsaved_count(), 0);
        counter.commit(CompactionCommitPath::External);
        assert_eq!(counter.store().values["s"], 2);
    }

    #[test]
    fn binding_another_row_and_parent_carry_never_mix_or_lower_counts() {
        let mut store = store_with("one", 4);
        store.values.insert("two".to_owned(), 9);
        let mut counter = DurableCompactionCounter::bind(store, "one");
        assert_eq!(counter.count(), 4);
        counter.rebind_session("two");
        assert_eq!(counter.count(), 9);
        counter.carry_from_parent(12);
        assert_eq!(counter.count(), 12);
        assert_eq!(counter.store().values["two"], 12);
        counter.carry_from_parent(3);
        assert_eq!(counter.count(), 12);
    }

    #[test]
    fn canonical_receipt_counts_its_own_transcript_after_a_cold_restart() {
        let mut store = MemoryCounts {
            values: BTreeMap::from([("logical".to_owned(), 0), ("current".to_owned(), 5)]),
            writable: true,
            writes: 0,
        };
        let mut live = 0;
        let receipt = CanonicalCompressionReceipt {
            target_session_id: "current".to_owned(),
            committed: true,
        };
        note_canonical_compression(&mut store, &mut live, &receipt);
        assert_eq!(live, 6);
        assert_eq!(store.values["current"], 6);
        assert_eq!(store.values["logical"], 0);

        note_canonical_compression(
            &mut store,
            &mut live,
            &CanonicalCompressionReceipt {
                target_session_id: "current".to_owned(),
                committed: false,
            },
        );
        assert_eq!(live, 6);
        assert_eq!(store.values["current"], 6);
    }

    #[test]
    fn gateway_owned_commit_never_lowers_a_durable_count() {
        let mut store = store_with("s", 9);
        let mut live = 2;
        note_gateway_compression(&mut store, &mut live, 3, "s");
        assert_eq!(live, 4);
        assert_eq!(store.values["s"], 9);

        note_gateway_compression(&mut store, &mut live, 10, "s");
        assert_eq!(live, 11);
        assert_eq!(store.values["s"], 11);
    }

    #[test]
    fn prepared_summaries_splice_typed_and_legacy_call_state() {
        let mut owner = PreparedSummaryOwner {
            previous_summary: "old".to_owned(),
            call_state: SummaryCallState {
                summary_model: Some("old-route".to_owned()),
                aux_model_failure_error: None,
                aux_model_failure_model: None,
                aux_resolved_model: Some("keep-resolved".to_owned()),
            },
        };
        let legacy = BTreeMap::from([
            ("summary_model".to_owned(), Some("new-route".to_owned())),
            (
                "_last_aux_model_failure_error".to_owned(),
                Some("rate limited".to_owned()),
            ),
        ]);
        adopt_prepared_summary(
            &mut owner,
            &PreparedSummary {
                body: "legacy body".to_owned(),
                call_state: PreparedCallState::Legacy(legacy),
            },
        );
        assert_eq!(owner.previous_summary, "legacy body");
        assert_eq!(owner.call_state.summary_model.as_deref(), Some("new-route"));
        assert_eq!(
            owner.call_state.aux_resolved_model.as_deref(),
            Some("keep-resolved")
        );

        adopt_prepared_summary(
            &mut owner,
            &PreparedSummary {
                body: "typed body".to_owned(),
                call_state: PreparedCallState::Current(SummaryCallState {
                    summary_model: Some("typed-route".to_owned()),
                    ..SummaryCallState::default()
                }),
            },
        );
        assert_eq!(owner.previous_summary, "typed body");
        assert_eq!(owner.call_state.aux_model_failure_error, None);

        let before = owner.call_state.clone();
        adopt_prepared_summary(
            &mut owner,
            &PreparedSummary {
                body: "restored".to_owned(),
                call_state: PreparedCallState::Restored,
            },
        );
        assert_eq!(owner.call_state, before);
    }

    #[derive(Default)]
    struct BareHost;

    impl PendingNoticeRole for BareHost {}
    impl EngineSessionRole for BareHost {}
    impl CompressionReportRole for BareHost {}
    impl CompressionTimeoutRole for BareHost {}
    impl RequestSchemaRole for BareHost {}
    impl ContextEngineRole for BareHost {}

    struct SlottedHost;

    impl PendingNoticeRole for SlottedHost {
        fn pending_notice(&self) -> Option<&str> {
            Some("notice")
        }
    }
    impl EngineSessionRole for SlottedHost {
        fn engine_session(&self) -> Option<&str> {
            Some("engine-session")
        }
    }
    impl CompressionReportRole for SlottedHost {
        fn compression_report(&self) -> Option<&str> {
            Some("report")
        }
    }
    impl CompressionTimeoutRole for SlottedHost {
        fn compression_timed_out(&self) -> bool {
            true
        }
    }
    impl RequestSchemaRole for SlottedHost {
        fn request_schema_count(&self) -> Option<usize> {
            Some(2)
        }
    }
    impl ContextEngineRole for SlottedHost {
        fn context_engine(&self) -> Option<&str> {
            Some("engine")
        }
    }

    #[test]
    fn narrow_host_roles_supply_defaults_and_real_slot_values() {
        let bare = BareHost;
        assert_eq!(bare.pending_notice(), None);
        assert_eq!(bare.engine_session(), None);
        assert_eq!(bare.compression_report(), None);
        assert!(!bare.compression_timed_out());
        assert_eq!(bare.request_schema_count(), None);
        assert_eq!(bare.context_engine(), None);

        let full = SlottedHost;
        assert_eq!(full.pending_notice(), Some("notice"));
        assert_eq!(full.engine_session(), Some("engine-session"));
        assert_eq!(full.compression_report(), Some("report"));
        assert!(full.compression_timed_out());
        assert_eq!(full.request_schema_count(), Some(2));
        assert_eq!(full.context_engine(), Some("engine"));
    }

    #[test]
    fn missed_room_key_retries_original_key_without_blocking_other_rooms() {
        let late = MatrixDevice::new("@person:example.invalid", "LATE");
        let other = MatrixDevice::new("@other:example.invalid", "OTHER");
        let mut retries = MatrixRoomKeyRetries::new();
        retries.record_share("!a:example.invalid", 1, 0, [late.clone()], 0);
        assert!(retries.begin_retry("!a:example.invalid", 1).is_none());

        let first = retries.begin_retry("!a:example.invalid", 60_000).unwrap();
        assert_eq!(first.session_id, 1);
        assert_eq!(first.key_index, 0);
        assert_eq!(first.devices, std::slice::from_ref(&late));
        assert!(retries.begin_retry("!a:example.invalid", 120_000).is_none());

        retries.record_share("!b:example.invalid", 8, 2, [other.clone()], 0);
        let second = retries.begin_retry("!b:example.invalid", 60_000).unwrap();
        assert_eq!(second.room_id, "!b:example.invalid");
        retries.finish_retry(&first, [late]);
        retries.finish_retry(&second, [other]);
        assert!(retries.missed_devices("!a:example.invalid").is_empty());
        assert!(retries.missed_devices("!b:example.invalid").is_empty());
    }

    #[test]
    fn failed_matrix_retry_stays_eligible_and_rotation_invalidates_old_work() {
        let late = MatrixDevice::new("@person:example.invalid", "LATE");
        let mut retries = MatrixRoomKeyRetries::new();
        retries.record_share("room", 1, 0, [late.clone()], 0);
        let attempt = retries.begin_retry("room", 60_000).unwrap();
        retries.abandon_retry(&attempt);
        assert_eq!(retries.missed_devices("room"), std::slice::from_ref(&late));

        let next = retries.begin_retry("room", 120_000).unwrap();
        retries.record_share("room", 2, 0, [late.clone()], 120_000);
        retries.finish_retry(&next, [late.clone()]);
        assert_eq!(retries.missed_devices("room"), [late]);
        let rotated = retries.begin_retry("room", 180_000).unwrap();
        assert_eq!(rotated.session_id, 2);
    }

    #[test]
    fn matching_suffix_and_columnar_magic_refuse_mostly_ascii_data() {
        for (name, magic, expected) in [
            ("data.parquet", &b"PAR1"[..], ColumnarFormat::Parquet),
            ("data.pq", &b"PARE"[..], ColumnarFormat::Parquet),
            ("data.orc", &b"ORC"[..], ColumnarFormat::Orc),
            ("data.feather", &b"FEA1"[..], ColumnarFormat::Feather),
            ("data.arrow", &b"ARROW1"[..], ColumnarFormat::Arrow),
            ("data.ipc", &b"ARROW1"[..], ColumnarFormat::Arrow),
        ] {
            let mut bytes = magic.to_vec();
            bytes.extend_from_slice(b"user_00001,person@example.invalid;");
            let path = Path::new(name);
            assert_eq!(columnar_magic(&bytes), Some(expected));
            assert!(is_columnar_data(path, &bytes));
            assert_eq!(
                classify_file_sample(path, &bytes),
                FileSampleKind::Columnar(expected)
            );
            assert!(!is_columnar_data(Path::new("data.txt"), &bytes));
        }

        let parquet_nuls = b"PAR1\x15\0\x15\0user_00001,person@example.invalid";
        let path = Path::new("data.parquet");
        assert_eq!(
            classify_file_sample(path, parquet_nuls),
            FileSampleKind::Columnar(ColumnarFormat::Parquet)
        );
        assert_ne!(
            classify_file_sample(path, parquet_nuls),
            FileSampleKind::Utf16Le
        );
    }

    #[test]
    fn suffix_free_text_and_utf16_still_follow_normal_read_rules() {
        let pointer = b"version https://example.invalid/spec/v1\nsize 12\n";
        assert_eq!(
            classify_file_sample(Path::new("pointer.parquet"), pointer),
            FileSampleKind::Text
        );
        assert_eq!(
            classify_file_sample(Path::new("notes.txt"), b"PAR1 is discussed here"),
            FileSampleKind::Text
        );
        assert_eq!(
            classify_file_sample(Path::new("utf16.txt"), &[0xff, 0xfe, b'a', 0]),
            FileSampleKind::Utf16Le
        );
        assert_eq!(
            classify_file_sample(Path::new("utf16.txt"), &[0, b'a', 0, b'b']),
            FileSampleKind::Utf16Be
        );
        assert_eq!(
            classify_file_sample(Path::new("binary.dat"), &[0, 0, 1, 2]),
            FileSampleKind::OtherBinary
        );
    }
}
