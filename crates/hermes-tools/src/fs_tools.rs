//! Workspace-confined filesystem tools.
//!
//! The tools in this module never trust caller paths directly: every read and
//! write is resolved through [`hermes_security::PathPolicy`] before touching the
//! filesystem. File contents are bounded, writes are atomic, patches default to
//! one exact match, and recursive searches stop at fixed visit, read, and hit
//! limits.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::collections::VecDeque;
use std::ffi::OsStr;
#[cfg(any(windows, test))]
use std::ffi::OsString;
use std::fs::File;
use std::io::{BufRead, BufReader, Cursor, Read, Seek, SeekFrom};
use std::ops::ControlFlow;
use std::path::{Component, Path, PathBuf};

use hermes_core::{HermesError, HermesHome, HermesResult, SecretScope};
#[cfg(not(unix))]
use hermes_security::file_identity;
use hermes_security::{
    CUT_CONTEXT_BYTES, OutboundPathDenial, OutboundSafetyPolicy, PathPolicy, Redactor,
    check_raw_path, redact_cut_prefix, seal, strip_windows_verbatim_drive,
};
use hermes_storage::saved_results::open_relocated_saved_result;
use regex::{Regex, RegexBuilder};
use serde_json::{Value, json};

use crate::trait_def::{
    PreparedApproval, Tool, ToolContext, ToolError, ToolOutputClass, ToolResult,
};

/// Redaction placeholder that must never be newly introduced into a written file.
const REDACTED_PLACEHOLDER: &[u8] = b"[REDACTED]";

/// Maximum number of bytes read from a single file for one completed output page.
const READ_FILE_MAX_BYTES: usize = 64 * 1024;

/// Maximum bytes scanned to count lines and collect one `read_file` page.
const MAX_READ_SCAN_BYTES: usize = 16 * 1024 * 1024;

/// Leading bytes retained from one line while tracking private-key markers.
///
/// PEM armor lines are short; retaining a bounded prefix is enough to classify
/// a marker without allowing a non-secret body line to allocate without bound.
const PRIVATE_KEY_LINE_SCAN_BYTES: usize = 512;

/// Bytes buffered per fill when counting whole chunks before a deep page.
const READ_SKIP_CHUNK_BYTES: usize = 1024 * 1024;

/// Leading bytes of a chunk probed for line density before a full count.
const READ_SKIP_PROBE_BYTES: usize = 4096;

/// Newlines the density probe must find before a chunk is counted in bulk.
const READ_SKIP_PROBE_MIN_NEWLINES: usize = 8;

/// Maximum bytes retained from one physical line.
const MAX_READ_LINE_BYTES: usize = 64 * 1024;

/// Default number of lines returned by `read_file`.
const READ_FILE_DEFAULT_LIMIT: usize = 2_000;

/// Maximum file size eligible for the bounded trailing-whitespace fuzzy patch pass.
const FUZZY_MAX_FILE_BYTES: usize = 2 * 1024 * 1024;

/// Maximum search text size eligible for the fuzzy patch pass.
const FUZZY_MAX_NEEDLE_BYTES: usize = 64 * 1024;

/// Maximum bytes accepted for a `search_files` glob pattern.
const GLOB_MAX_PATTERN_BYTES: usize = 256;

/// Maximum bytes accepted for a `search_files` content regex pattern.
const SEARCH_MAX_PATTERN_BYTES: usize = 1_024;

/// Maximum compiled NFA size in bytes for a `search_files` regex.
const SEARCH_REGEX_SIZE_LIMIT: usize = 256 * 1024;

/// Maximum compiled DFA cache size in bytes for a `search_files` regex.
const SEARCH_REGEX_DFA_SIZE_LIMIT: usize = 256 * 1024;

/// Maximum syntax nesting depth accepted for a `search_files` regex.
const SEARCH_REGEX_NEST_LIMIT: u32 = 64;

/// Maximum number of context lines returned around a `search_files` hit.
const SEARCH_MAX_CONTEXT_LINES: usize = 5;

/// Maximum number of search hits returned by `search_files`.
const SEARCH_MAX_HITS: usize = 100;

/// Maximum size of one file inspected by `search_files`.
const SEARCH_MAX_FILE_BYTES: u64 = 4 * 1024 * 1024;

/// Maximum number of bytes returned for one matching `search_files` line.
const SEARCH_MAX_LINE_BYTES: usize = 2_048;

/// Maximum rendered output bytes returned by `search_files`.
const SEARCH_MAX_OUTPUT_BYTES: usize = 64 * 1024;

/// Maximum number of files visited by `search_files`.
const SEARCH_MAX_FILES: usize = 10_000;

/// Maximum total file bytes inspected by `search_files`.
const SEARCH_MAX_SCANNED_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum size of one file replaced by `patch_file`.
const PATCH_FILE_MAX_BYTES: u64 = 4 * 1024 * 1024;

/// Maximum complete-content size accepted by `write_file`.
const WRITE_FILE_MAX_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum direct sibling profiles discovered beneath one Hermes root.
const MAX_DISCOVERED_HERMES_PROFILES: usize = 256;

/// Workspace file-safety policy shared by read, write, patch, and search tools.
///
/// The workspace is always treated as an operator home so credential
/// directories such as `.ssh` cannot hide inside it. Hermes roots include the
/// authoritative active profile home, its base Hermes home, the workspace-local
/// `.hermes` tree, the configured `HERMES_HOME`, the default `$HOME/.hermes`,
/// and every direct sibling profile discovered under those roots.
///
/// Every configured root is reduced to its plain drive form first: a
/// workspace root that came from `std::fs::canonicalize` on Windows
/// (`\\?\C:\Users\...\workspace`) must be spelled like the resolved paths the
/// policy checks against it (`C:\Users\...\workspace`), or the home-credential
/// and Hermes-store containment checks would silently stop matching.
pub(crate) fn file_safety_policy_for(
    workspace_root: &Path,
    hermes_home: &HermesHome,
) -> Result<OutboundSafetyPolicy, OutboundPathDenial> {
    let normalized_root = normalized_workspace_root(workspace_root);
    let workspace_root = normalized_root.as_path();
    let hermes_root = strip_windows_verbatim_drive(hermes_home.root());
    let home = home_environment_path();
    let configured_hermes_home =
        environment_path("HERMES_HOME").map(|path| strip_windows_verbatim_drive(&path));
    let default_hermes_home = home.as_ref().map(|path| path.join(".hermes"));

    let mut homes = vec![workspace_root.to_path_buf()];
    if let Some(home) = home.as_ref() {
        homes.push(home.clone());
    }

    let mut hermes_roots = Vec::new();
    let mut trusted_discovery_roots = Vec::new();
    push_unique_hermes_root(&mut hermes_roots, &workspace_root.join(".hermes"));
    let workspace_is_hermes_home = workspace_root
        .file_name()
        .is_some_and(|name| component_matches_name(name, ".hermes"))
        || workspace_root_is_hermes_profile(workspace_root)
        || configured_hermes_home
            .as_ref()
            .is_some_and(|root| root.as_path() == workspace_root)
        || default_hermes_home
            .as_ref()
            .is_some_and(|root| root.as_path() == workspace_root);
    if workspace_is_hermes_home {
        push_unique_hermes_root(&mut hermes_roots, workspace_root);
        push_unique_hermes_root(&mut trusted_discovery_roots, workspace_root);
    }
    push_unique_hermes_root(&mut hermes_roots, &hermes_root);
    push_unique_hermes_root(&mut trusted_discovery_roots, &hermes_root);
    if let Some(base_root) = parent_hermes_base_root(&hermes_root) {
        push_unique_hermes_root(&mut hermes_roots, &base_root);
        push_unique_hermes_root(&mut trusted_discovery_roots, &base_root);
    }
    if let Some(root) = configured_hermes_home.as_ref() {
        push_unique_hermes_root(&mut hermes_roots, root);
        push_unique_hermes_root(&mut trusted_discovery_roots, root);
        if let Some(base_root) = parent_hermes_base_root(root) {
            push_unique_hermes_root(&mut hermes_roots, &base_root);
            push_unique_hermes_root(&mut trusted_discovery_roots, &base_root);
        }
    }
    if let Some(root) = default_hermes_home.as_ref() {
        push_unique_hermes_root(&mut hermes_roots, root);
        push_unique_hermes_root(&mut trusted_discovery_roots, root);
    }

    let discovery_roots = hermes_roots.clone();
    for root in discovery_roots {
        // Only explicitly configured Hermes homes are trusted to abort every
        // filesystem tool when their profiles tree is malformed. The implicit
        // workspace-local `<workspace>/.hermes` root is untrusted input: a
        // symlinked, non-directory, unreadable, or oversized profiles tree is
        // skipped so unrelated workspace reads and writes keep working, while
        // `<workspace>/.hermes` itself stays protected by the root rule above.
        let fail_closed = trusted_discovery_roots.contains(&root);
        for profile in discover_direct_profiles(&root, fail_closed)? {
            push_unique_hermes_root(&mut hermes_roots, &profile);
        }
    }

    Ok(OutboundSafetyPolicy::new(homes, hermes_roots))
}

/// Reduce a workspace root to the plain drive form every path guard compares.
fn normalized_workspace_root(root: &Path) -> PathBuf {
    strip_windows_verbatim_drive(root)
}

pub(crate) fn environment_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// Resolve the operator home directory, including Windows fallbacks.
///
/// `HOME` wins when set. On Windows, `USERPROFILE` is used next, then
/// `HOMEDRIVE` joined with `HOMEPATH`, so the default Hermes store and its
/// sibling profiles stay protected even when the POSIX-style variable is
/// absent. Verbatim prefixes are removed before the value becomes a policy
/// root.
pub(crate) fn home_environment_path() -> Option<PathBuf> {
    if let Some(home) = environment_path("HOME") {
        return Some(strip_windows_verbatim_drive(&home));
    }
    #[cfg(windows)]
    {
        let user_profile = environment_path("USERPROFILE");
        let home_drive = environment_path("HOMEDRIVE");
        let home_path = environment_path("HOMEPATH");
        windows_profile_home(
            user_profile.as_deref(),
            home_drive.as_deref(),
            home_path.as_deref(),
        )
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Apply the Windows profile-home fallback order to explicit components.
///
/// `HOMEDRIVE` and `HOMEPATH` are joined into a root-anchored path
/// (`D:` + `\Users\runner` -> `D:\Users\runner`): pushing the profile path's
/// normal components onto the bare drive produced the drive-relative
/// `D:Users\runner`, which resolves against whatever directory the process
/// holds on that drive instead of the profile root. Both `D:` and `D:\`
/// drive spellings and profile paths with or without a leading separator are
/// accepted; `..` segments are refused outright rather than silently dropped.
/// The segments are processed as Windows-style text regardless of the host
/// platform, so the joined spelling is identical everywhere.
#[cfg(any(windows, test))]
fn windows_profile_home(
    user_profile: Option<&Path>,
    home_drive: Option<&Path>,
    home_path: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(profile) = user_profile {
        return Some(strip_windows_verbatim_drive(profile));
    }
    let (Some(drive), Some(path)) = (home_drive, home_path) else {
        return None;
    };
    let drive = strip_windows_verbatim_drive(drive);
    let drive = drive.to_str()?;
    let path = path.to_str()?;
    let drive = drive.trim_end_matches(['\\', '/']);
    let drive_bytes = drive.as_bytes();
    if drive_bytes.len() != 2 || !drive_bytes[0].is_ascii_alphabetic() || drive_bytes[1] != b':' {
        return None;
    }
    let mut combined = OsString::from(drive);
    combined.push("\\");
    let mut wrote_segment = false;
    for segment in path.split(['\\', '/']) {
        if segment.is_empty() || segment == "." {
            continue;
        }
        if segment == ".." {
            return None;
        }
        if wrote_segment {
            combined.push("\\");
        }
        combined.push(segment);
        wrote_segment = true;
    }
    if !wrote_segment {
        return None;
    }
    Some(PathBuf::from(combined))
}

/// Compare one path component against a fixed name using platform semantics.
fn component_matches_name(name: &OsStr, expected: &str) -> bool {
    #[cfg(any(windows, target_os = "macos"))]
    {
        name.to_str()
            .is_some_and(|text| text.eq_ignore_ascii_case(expected))
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        name == OsStr::new(expected)
    }
}

fn push_unique_hermes_root(roots: &mut Vec<PathBuf>, candidate: &Path) {
    let candidate = strip_windows_verbatim_drive(candidate);
    if !roots.iter().any(|root| root == &candidate) {
        roots.push(candidate);
    }
}

fn workspace_root_is_hermes_profile(workspace_root: &Path) -> bool {
    let components = workspace_root
        .components()
        .filter_map(|component| match component {
            Component::Normal(name) => Some(name),
            _ => None,
        })
        .collect::<Vec<_>>();
    components.windows(3).any(|window| {
        component_matches_name(window[0], ".hermes")
            && component_matches_name(window[1], "profiles")
            && !window[2].is_empty()
    })
}

/// Return the base Hermes home for a named profile root such as
/// `<base>/profiles/<name>`.
pub(crate) fn parent_hermes_base_root(path: &Path) -> Option<PathBuf> {
    let profiles_dir = path.parent()?;
    if profiles_dir
        .file_name()
        .is_some_and(|name| component_matches_name(name, "profiles"))
    {
        profiles_dir.parent().map(Path::to_path_buf)
    } else {
        None
    }
}

/// Discover the profiles directory and its direct children beneath one Hermes
/// root.
///
/// The profiles directory is inspected with [`std::fs::symlink_metadata`]
/// before it is ever opened, so a symlinked or non-directory entry is never
/// followed. A trusted Hermes home fails closed on every malformed tree; an
/// untrusted workspace-local tree is skipped without aborting the policy.
fn discover_direct_profiles(
    root: &Path,
    fail_closed: bool,
) -> Result<Vec<PathBuf>, OutboundPathDenial> {
    let profiles_dir = root.join("profiles");
    let metadata = match std::fs::symlink_metadata(&profiles_dir) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(_) => return untrusted_profiles_result(fail_closed),
    };
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return untrusted_profiles_result(fail_closed);
    }
    let Ok(entries) = std::fs::read_dir(&profiles_dir) else {
        return untrusted_profiles_result(fail_closed);
    };

    let mut profiles = vec![profiles_dir];
    let mut count = 0usize;
    for entry_result in entries {
        let Ok(entry) = entry_result else {
            return untrusted_profiles_result(fail_closed);
        };
        count = count.saturating_add(1);
        if count > MAX_DISCOVERED_HERMES_PROFILES {
            return untrusted_profiles_result(fail_closed);
        }
        profiles.push(entry.path());
    }
    Ok(profiles)
}

/// Return the fail-closed error for a trusted tree or skip an untrusted one.
fn untrusted_profiles_result(fail_closed: bool) -> Result<Vec<PathBuf>, OutboundPathDenial> {
    if fail_closed {
        Err(OutboundPathDenial::IoError)
    } else {
        Ok(Vec::new())
    }
}

/// Anchor a caller-supplied path against the workspace root.
///
/// The raw spelling is validated first and unconditionally, so a verbatim or
/// device path such as `\\?\C:\secret.txt` is refused even though it is
/// absolute. Only then is a relative path joined to the root, which is reduced
/// to its plain drive form so a Windows workspace root that came from
/// `std::fs::canonicalize` (`\\?\C:\...\workspace`) anchors to
/// `C:\...\workspace\note.txt` instead of a spelling every path guard rejects.
pub(crate) fn anchor_requested_path(
    workspace_root: &Path,
    requested: &Path,
) -> Result<PathBuf, OutboundPathDenial> {
    check_raw_path(requested)?;
    if requested.is_absolute() {
        return Ok(requested.to_path_buf());
    }
    Ok(normalized_workspace_root(workspace_root).join(requested))
}

pub(crate) fn file_safety_error(denial: OutboundPathDenial) -> HermesError {
    HermesError::Security(format!("file-safety guard refused path: {denial}"))
}

/// Report whether an opened file has more than one directory entry.
fn has_multiple_hardlinks(metadata: &std::fs::Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        metadata.nlink() > 1
    }
    #[cfg(windows)]
    {
        // Rust 1.100.1 keeps `MetadataExt::number_of_links` behind the
        // nightly-only `windows_by_handle` feature, and this module forbids
        // `unsafe`, so stable code has no metadata probe for the NTFS link
        // count. The Windows branch therefore retains the conservative
        // single-link answer; every caller still verifies a plain non-reparse
        // file and pins file identity before reading or searching it.
        let _ = metadata;
        false
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = metadata;
        false
    }
}

/// Report whether `path` names a configuration file eligible for credential
/// assignment redaction.
fn is_config_like_path(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(OsStr::to_str) else {
        return false;
    };
    let name = name.to_ascii_lowercase();
    name == ".env"
        || name.starts_with(".env.")
        || matches!(
            name.as_str(),
            ".netrc" | ".npmrc" | ".pypirc" | ".git-credentials" | ".pgpass" | ".htpasswd"
        )
        || Path::new(&name)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("env"))
        || [
            ".yaml",
            ".yml",
            ".json",
            ".toml",
            ".ini",
            ".conf",
            ".cfg",
            ".properties",
            ".xml",
        ]
        .iter()
        .copied()
        .any(|suffix| name.ends_with(suffix))
}

/// Trim ASCII whitespace without allocating or indexing past the slice ends.
fn trim_ascii_whitespace(mut bytes: &[u8]) -> &[u8] {
    while let Some((first, rest)) = bytes.split_first() {
        if !first.is_ascii_whitespace() {
            break;
        }
        bytes = rest;
    }
    while let Some((last, rest)) = bytes.split_last() {
        if !last.is_ascii_whitespace() {
            break;
        }
        bytes = rest;
    }
    bytes
}

/// Strip a case-insensitive ASCII prefix, returning the remaining bytes.
fn strip_ascii_case_prefix<'a>(input: &'a [u8], prefix: &[u8]) -> Option<&'a [u8]> {
    let head = input.get(..prefix.len())?;
    if head.eq_ignore_ascii_case(prefix) {
        input.get(prefix.len()..)
    } else {
        None
    }
}

/// Classify a PEM-style private-key armor line.
///
/// Both PEM variants (`PRIVATE KEY` and `PGP PRIVATE KEY BLOCK`) share the
/// adjacent `PRIVATE KEY` label words. Certificate and public-key armor never
/// carries that pair, so those blocks remain visible.
fn is_private_key_marker(line: &[u8], begin: bool) -> bool {
    let line = trim_ascii_whitespace(line);
    let prefix: &[u8] = if begin { b"-----BEGIN" } else { b"-----END" };
    let Some(rest) = strip_ascii_case_prefix(line, prefix) else {
        return false;
    };
    let Some((separator, rest)) = rest.split_first() else {
        return false;
    };
    if !separator.is_ascii_whitespace() {
        return false;
    }
    let Some(label) = trim_ascii_whitespace(rest).strip_suffix(b"-----") else {
        return false;
    };
    let mut saw_private = false;
    for token in trim_ascii_whitespace(label)
        .split(u8::is_ascii_whitespace)
        .filter(|token| !token.is_empty())
    {
        if saw_private && token.eq_ignore_ascii_case(b"KEY") {
            return true;
        }
        saw_private = token.eq_ignore_ascii_case(b"PRIVATE");
    }
    false
}

/// The armor label word that distinguishes a private key from other PEM blocks.
const PRIVATE_KEY_LABEL_WORD: &[u8] = b"PRIVATE";

/// The label word that must follow [`PRIVATE_KEY_LABEL_WORD`].
const PRIVATE_KEY_LABEL_KEY: &[u8] = b"KEY";

/// Streaming state for the adjacent `PRIVATE KEY` label word pair.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum PrivateKeyLabelState {
    #[default]
    Searching,
    AwaitingKey,
    Matched,
}

/// Bounded line state that tracks how deeply nested private-key blocks cover
/// the current physical line.
#[derive(Debug, Default)]
struct PrivateKeyBlock {
    depth: usize,
    line_prefix: Vec<u8>,
    line_overflow: bool,
    prev_cr: bool,
    private_match: usize,
    key_match: usize,
    label_state: PrivateKeyLabelState,
    physical_line_has_begin: bool,
}

impl PrivateKeyBlock {
    /// Feed raw bytes, completing a line at each LF or lone CR while retaining
    /// only a bounded prefix of the current line for marker classification.
    fn feed(&mut self, bytes: &[u8]) {
        let _ = self.feed_with_redaction(bytes);
    }

    /// Feed raw bytes and report whether any completed line belongs to a
    /// private-key block.
    ///
    /// A lone CR completes a CR-delimited segment, as it does for search's
    /// line splitter, but only LF (or the end of the stream) completes a
    /// physical line. An END marker that appears on the same physical LF line
    /// as a BEGIN marker is therefore ignored: an attacker cannot use
    /// `BEGIN ...\rEND ...\n` to reset the block depth before the key body.
    fn feed_with_redaction(&mut self, bytes: &[u8]) -> bool {
        let mut redacted = false;
        for &byte in bytes {
            if byte == b'\n' {
                if !self.prev_cr {
                    redacted |= self.finish_line();
                }
                self.prev_cr = false;
                self.finish_physical_line();
            } else if byte == b'\r' {
                redacted |= self.finish_line();
                self.prev_cr = true;
            } else {
                self.prev_cr = false;
                self.push_line_byte(byte);
            }
        }
        redacted
    }

    /// Append one byte to the bounded scan buffer, skipping leading horizontal
    /// whitespace and collapsing interior horizontal whitespace runs so even
    /// exhaustively padded armor lines never overflow the scan buffer.
    ///
    /// The same pass keeps a streaming match for the private-key label word, so
    /// an over-long line is still classified after its first
    /// [`PRIVATE_KEY_LINE_SCAN_BYTES`] bytes have been retained.
    fn push_line_byte(&mut self, byte: u8) {
        let horizontal = byte.is_ascii_whitespace() && !matches!(byte, b'\r' | b'\n');
        if horizontal && (self.line_prefix.is_empty() || self.line_prefix.last() == Some(&b' ')) {
            return;
        }
        let stored = if horizontal { b' ' } else { byte };
        self.track_private_key_words(stored);
        if self.line_prefix.len() < PRIVATE_KEY_LINE_SCAN_BYTES {
            self.line_prefix.push(stored);
        } else {
            self.line_overflow = true;
        }
    }

    /// Advance the streaming private-key label match with one stored byte.
    ///
    /// Over-long armor lines are classified from this streaming state, so it
    /// must require the adjacent `PRIVATE` then `KEY` word pair rather than
    /// merely observing `PRIVATE` anywhere on the line.
    fn track_private_key_words(&mut self, byte: u8) {
        if self.label_state == PrivateKeyLabelState::Matched {
            return;
        }
        if self.label_state == PrivateKeyLabelState::AwaitingKey {
            if self.key_match == 0 && byte.is_ascii_whitespace() {
                return;
            }
            let matched_key = PRIVATE_KEY_LABEL_KEY
                .get(self.key_match)
                .is_some_and(|expected| byte.eq_ignore_ascii_case(expected));
            if matched_key {
                self.key_match = self.key_match.saturating_add(1);
                if self.key_match == PRIVATE_KEY_LABEL_KEY.len() {
                    self.label_state = PrivateKeyLabelState::Matched;
                }
                return;
            }
            self.label_state = PrivateKeyLabelState::Searching;
            self.key_match = 0;
        }
        let matched = PRIVATE_KEY_LABEL_WORD
            .get(self.private_match)
            .is_some_and(|expected| byte.eq_ignore_ascii_case(expected));
        if matched {
            self.private_match = self.private_match.saturating_add(1);
            if self.private_match == PRIVATE_KEY_LABEL_WORD.len() {
                self.label_state = PrivateKeyLabelState::AwaitingKey;
                self.private_match = 0;
            }
            return;
        }
        self.private_match = usize::from(
            PRIVATE_KEY_LABEL_WORD
                .first()
                .is_some_and(|first| byte.eq_ignore_ascii_case(first)),
        );
    }

    /// Report whether an over-long line that survived whitespace collapsing
    /// still begins with a private-key armor opener.
    fn overlong_private_key_begin(&self) -> bool {
        self.line_overflow
            && strip_ascii_case_prefix(&self.line_prefix, b"-----BEGIN").is_some()
            && self.label_state == PrivateKeyLabelState::Matched
    }

    /// Report whether an over-long line that survived whitespace collapsing
    /// still begins with a private-key armor closer.
    fn overlong_private_key_end(&self) -> bool {
        self.line_overflow
            && strip_ascii_case_prefix(&self.line_prefix, b"-----END").is_some()
            && self.label_state == PrivateKeyLabelState::Matched
    }

    /// Complete the current CR-delimited segment and report whether it belongs
    /// to a private-key block, including the opening and closing armor lines
    /// themselves.
    fn finish_line(&mut self) -> bool {
        let begins =
            is_private_key_marker(&self.line_prefix, true) || self.overlong_private_key_begin();
        let ends =
            is_private_key_marker(&self.line_prefix, false) || self.overlong_private_key_end();
        if begins {
            self.physical_line_has_begin = true;
        }
        // A physical line that opened a block cannot also close it. Ignoring
        // the same-line END keeps the block depth elevated after the LF so the
        // following key body is redacted instead of exposed.
        let effective_end = ends && !self.physical_line_has_begin;
        let redacted = self.depth > 0 || begins;
        if begins {
            self.depth = self.depth.saturating_add(1);
        }
        if effective_end {
            self.depth = self.depth.saturating_sub(1);
        }
        self.line_prefix.clear();
        self.line_overflow = false;
        self.private_match = 0;
        self.key_match = 0;
        self.label_state = PrivateKeyLabelState::Searching;
        redacted
    }

    /// Mark the end of one physical LF-delimited line.
    fn finish_physical_line(&mut self) {
        self.physical_line_has_begin = false;
    }

    /// Complete a final unterminated physical line when the stream ends.
    fn finish_unterminated_line(&mut self) {
        if !self.line_prefix.is_empty() || self.line_overflow {
            let _ = self.finish_line();
        }
        self.finish_physical_line();
    }

    /// Classify one complete logical line returned by the search splitter.
    ///
    /// `ends_physical_line` reports that this segment was terminated by LF (or
    /// by the end of the file, or by a lone CR in a CR-only file). A lone CR
    /// embedded in an LF-delimited physical line does not end the physical
    /// line, so BEGIN and END markers separated only by that CR cannot
    /// self-close the block.
    fn observe_line(&mut self, line: &[u8], ends_physical_line: bool) -> bool {
        let mut redacted = self.feed_with_redaction(line);
        redacted |= self.finish_line();
        if ends_physical_line {
            self.finish_physical_line();
        }
        redacted
    }
}

/// Count literal `[REDACTED]` placeholders in `bytes`.
fn count_redacted_placeholders(bytes: &[u8]) -> usize {
    bytes
        .windows(REDACTED_PLACEHOLDER.len())
        .filter(|window| *window == REDACTED_PLACEHOLDER)
        .count()
}

/// Refuse content that increases the number of literal redaction placeholders.
fn refuse_new_redacted_placeholder(
    resolved: &Path,
    previous: &[u8],
    updated: &[u8],
) -> HermesResult<()> {
    if count_redacted_placeholders(updated) > count_redacted_placeholders(previous) {
        return Err(HermesError::Validation(format!(
            "refusing to write a new '[REDACTED]' placeholder to '{}'; redacted values must never reach disk",
            resolved.display()
        )));
    }
    Ok(())
}

/// Read a UTF-8 text file with stable line numbers.
#[derive(Debug, Clone, Copy, Default)]
pub struct ReadFileTool;

impl ReadFileTool {
    /// Create a `read_file` tool.
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait::async_trait]
impl Tool for ReadFileTool {
    fn name(&self) -> &str {
        "read_file"
    }

    fn description(&self) -> &str {
        "Read a text file inside the workspace, returning numbered lines with an optional line offset (negative for the trailing lines) and limit."
    }

    fn toolset(&self) -> &str {
        "filesystem"
    }

    fn output_class(&self) -> ToolOutputClass {
        ToolOutputClass::FileContent
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Workspace-relative or confined absolute file path."
                },
                "offset": {
                    "type": "integer",
                    "default": 1,
                    "description": "First 1-based line to return; 0 is treated as 1, and a negative value reads the last N lines."
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "default": READ_FILE_DEFAULT_LIMIT,
                    "description": "Maximum number of lines to return."
                }
            },
            "required": ["path"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let requested_path = required_string(&args, "path")?;
        let raw_offset = optional_i64(&args, "offset", 1)?;
        let requested_limit = optional_usize(&args, "limit", READ_FILE_DEFAULT_LIMIT)?;
        if requested_limit == 0 {
            return Err(ToolError::InvalidArguments(
                "'limit' must be greater than zero".to_owned(),
            )
            .into());
        }
        let (tail, limit) = tail_request(raw_offset, requested_limit)?;
        let offset = if raw_offset <= 0 {
            1
        } else {
            usize::try_from(raw_offset).map_err(|_| {
                ToolError::InvalidArguments("'offset' is too large for this platform".to_owned())
            })?
        };

        let workspace_root = ctx.workspace_root.clone();
        let path_policy = ctx.path_policy.clone();
        let hermes_home = ctx.hermes_home.clone();
        let keeps_utf16 = terminal_carries_utf16_bytes(ctx.terminal.kind());
        let (mut page, resolved, actual_offset) =
            tokio::task::spawn_blocking(move || -> HermesResult<_> {
                let requested = Path::new(&requested_path);
                let anchored_path =
                    anchor_requested_path(&workspace_root, requested).map_err(file_safety_error)?;
                let safety_policy = file_safety_policy_for(&workspace_root, &hermes_home)
                    .map_err(file_safety_error)?;
                let (mut file, resolved) = if let Some((file, canonical)) =
                    open_relocated_saved_result(requested, &anchored_path, hermes_home.root())?
                {
                    safety_policy
                        .check_read_path(&strip_windows_verbatim_drive(&canonical))
                        .map_err(file_safety_error)?;
                    (file, canonical)
                } else {
                    safety_policy
                        .check_read_path(&anchored_path)
                        .map_err(file_safety_error)?;
                    let (file, resolved) = path_policy.open_read_resolved(requested)?;
                    safety_policy
                        .check_read_path(&strip_windows_verbatim_drive(&resolved))
                        .map_err(file_safety_error)?;
                    (file, resolved)
                };
                let (page, actual_offset) = match tail {
                    Some(tail_lines) => {
                        read_file_tail_page(&mut file, &resolved, tail_lines, limit)?
                    }
                    None => (read_file_page(file, &resolved, offset, limit)?, offset),
                };
                Ok((page, resolved, actual_offset))
            })
            .await
            .map_err(|error| {
                HermesError::Tool(format!("read_file worker task failed: {error}"))
            })??;
        // Configuration-like files also redact generic credential
        // assignments (`password: hunter2`). Every other file keeps
        // source-code identifiers such as `password: String` intact while
        // still redacting scope values, credential shapes, and PEM blocks.
        let config_like = is_config_like_path(&resolved);
        let secrets = ctx.secrets.as_ref();
        let mut hide = |text: &str| {
            if config_like {
                Redactor::redact_text(text, Some(secrets))
            } else {
                Redactor::redact_file_content(text, Some(secrets))
            }
        };
        let cuts = std::mem::take(&mut page.cuts);
        page.output = seal_read_file_page(&page.output, &cuts, &mut hide);
        page.output = hide(&page.output);

        let mut metadata = json!({
            "path": resolved.display().to_string(),
            "offset": actual_offset,
            "limit": limit,
            "lines_returned": page.lines_returned,
            "total_lines": page.total_lines,
            "next_offset": page.next_offset,
            "truncated": page.scan_truncated || page.limit_truncated || page.output_truncated,
            "file_truncated": page.scan_truncated,
            "limit_truncated": page.limit_truncated,
            "output_truncated": page.output_truncated,
            "scan_truncated": page.scan_truncated
        });
        if let Some(encoding) = page.utf16_encoding {
            let edits = if keeps_utf16 {
                "Text edits via patch_file/write_file keep the file UTF-16 with its byte-order mark."
            } else {
                "On this backend patch_file cannot edit it and write_file would re-encode it as UTF-8."
            };
            if let Value::Object(fields) = &mut metadata {
                fields.insert(
                    "encoding".to_owned(),
                    Value::String(encoding.as_str().to_owned()),
                );
                fields.insert("utf16_bom".to_owned(), Value::Bool(true));
                fields.insert(
                    "transcoding_note".to_owned(),
                    Value::String(format!(
                        "Transcoded from {} to UTF-8 for display. {edits}",
                        encoding.as_str().to_ascii_uppercase()
                    )),
                );
            }
        }
        Ok(ToolResult {
            output: page.output,
            is_error: false,
            metadata,
        })
    }
}

/// One completed page of line-addressed output plus scan statistics.
#[derive(Debug)]
struct ReadFilePage {
    output: String,
    lines_returned: usize,
    total_lines: usize,
    next_offset: Option<usize>,
    output_truncated: bool,
    limit_truncated: bool,
    scan_truncated: bool,
    utf16_encoding: Option<Utf16Encoding>,
    cuts: Vec<ReadFileCut>,
}

/// Bounded source text following one displayed row's right-hand cut.
#[derive(Debug)]
struct ReadFileCut {
    row: usize,
    after: String,
}

/// Seal all physical-line and first-page cuts before the final redaction pass.
fn seal_read_file_page(
    output: &str,
    cuts: &[ReadFileCut],
    mut hide: impl FnMut(&str) -> String,
) -> String {
    if cuts.is_empty() {
        return output.to_owned();
    }
    let mut rows = output.split('\n').map(str::to_owned).collect::<Vec<_>>();
    for cut in cuts {
        if let Some(row) = rows.get_mut(cut.row) {
            *row = seal("", row, &cut.after, &mut hide);
        }
    }
    rows.join("\n")
}

/// Status of one bounded physical-line read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LineStatus {
    Eof,
    Complete,
    Overlong,
    ScanLimit,
}

/// Bytes consumed, status, and private-key redaction returned by a line read.
struct LineRead {
    status: LineStatus,
    consumed: usize,
    redacted: bool,
    shown_bytes: usize,
}

/// Page a confined file under scan, line, and output bounds.
fn read_file_page(
    mut file: File,
    resolved: &Path,
    offset: usize,
    limit: usize,
) -> HermesResult<ReadFilePage> {
    read_file_page_from(&mut file, resolved, offset, limit)
}

/// Page an open file handle, leaving the handle reusable for a tail settle.
///
/// A BOM-marked UTF-16 file is decoded to UTF-8 before paging so its text is
/// readable and line-addressed like any other file. Every other file streams
/// line by line under the scan bound.
fn read_file_page_from(
    file: &mut File,
    resolved: &Path,
    offset: usize,
    limit: usize,
) -> HermesResult<ReadFilePage> {
    validate_read_file(file, resolved)?;
    if let Some((text, encoding, scan_truncated)) = read_utf16_file_text(file)? {
        let mut page = read_file_page_from_text(&text, offset, limit)?;
        page.scan_truncated |= scan_truncated;
        page.utf16_encoding = Some(encoding);
        return Ok(page);
    }
    let mut reader = if offset > 1 {
        // A page past the first line counts leading chunks in bulk, which
        // pays for a large fill buffer; a head page keeps the small default.
        BufReader::with_capacity(READ_SKIP_CHUNK_BYTES, &mut *file)
    } else {
        BufReader::new(&mut *file)
    };
    read_file_page_from_reader(&mut reader, offset, limit)
}

/// Page decoded UTF-8 text that came from a BOM-marked UTF-16 file.
fn read_file_page_from_text(text: &str, offset: usize, limit: usize) -> HermesResult<ReadFilePage> {
    let mut reader = BufReader::new(Cursor::new(text.as_bytes()));
    read_file_page_from_reader(&mut reader, offset, limit)
}

/// Page one buffered reader under scan, line, and output bounds.
///
/// Whole chunks before a deep page are counted in bulk first; the page itself
/// is then streamed line by line.
fn read_file_page_from_reader<R: BufRead>(
    reader: &mut R,
    offset: usize,
    limit: usize,
) -> HermesResult<ReadFilePage> {
    let mut private_key_block = PrivateKeyBlock::default();
    let mut line = Vec::new();
    let mut output = String::new();
    let mut cuts = Vec::new();
    let mut lines_returned = 0_usize;
    let mut output_truncated = false;
    let mut scan_truncated = false;
    let mut total_lines = 0_usize;
    let mut collected_end = offset.saturating_sub(1);
    let requested_end = offset.saturating_add(limit).saturating_sub(1);
    let mut bytes_scanned = 0_usize;

    skip_dense_chunks_before_page_scanned(
        &mut *reader,
        offset,
        &mut total_lines,
        &mut bytes_scanned,
        &mut private_key_block,
    )?;

    loop {
        if bytes_scanned >= MAX_READ_SCAN_BYTES {
            if reader.fill_buf()?.is_empty() {
                break;
            }
            scan_truncated = true;
            break;
        }
        let remaining = MAX_READ_SCAN_BYTES.saturating_sub(bytes_scanned);
        let read = read_line_bounded_scanned(
            &mut *reader,
            &mut line,
            MAX_READ_LINE_BYTES,
            remaining,
            Some(&mut private_key_block),
        )?;
        bytes_scanned = bytes_scanned.saturating_add(read.consumed);
        match read.status {
            LineStatus::Eof => break,
            LineStatus::ScanLimit => {
                scan_truncated = true;
                break;
            }
            LineStatus::Complete | LineStatus::Overlong => {
                total_lines = total_lines.saturating_add(1);
                let line_number = total_lines;
                let private_key_line = read.redacted;
                if line_number >= offset && line_number <= requested_end && !output_truncated {
                    let decoded_line = line_text(&line);
                    let shown_bytes =
                        decoded_line.floor_char_boundary(read.shown_bytes.min(decoded_line.len()));
                    let (shown, remaining) = decoded_line.split_at(shown_bytes);
                    let after = if read.status == LineStatus::Overlong && !private_key_line {
                        remaining.to_owned()
                    } else {
                        String::new()
                    };
                    let text = if private_key_line {
                        Cow::Borrowed("[REDACTED]")
                    } else {
                        Cow::Borrowed(shown)
                    };
                    let rendered = format!("{line_number}\t{text}");
                    let separator = usize::from(!output.is_empty());
                    let needed = output
                        .len()
                        .saturating_add(separator)
                        .saturating_add(rendered.len());
                    if needed > READ_FILE_MAX_BYTES {
                        output_truncated = true;
                        if output.is_empty() {
                            let shown = truncate_to_char_boundary(&rendered, READ_FILE_MAX_BYTES);
                            let mut context = String::with_capacity(
                                rendered
                                    .len()
                                    .saturating_sub(shown.len())
                                    .saturating_add(after.len()),
                            );
                            if let Some(rest) = rendered.get(shown.len()..) {
                                context.push_str(rest);
                            }
                            context.push_str(&after);
                            cuts.push(ReadFileCut {
                                row: 0,
                                after: context,
                            });
                            output.push_str(shown);
                            lines_returned = 1;
                            collected_end = line_number;
                        }
                    } else {
                        if separator == 1 {
                            output.push('\n');
                        }
                        output.push_str(&rendered);
                        if !after.is_empty() {
                            cuts.push(ReadFileCut {
                                row: lines_returned,
                                after,
                            });
                        }
                        lines_returned = lines_returned.saturating_add(1);
                        collected_end = line_number;
                    }
                }
            }
        }
    }

    let limit_truncated = total_lines > collected_end;
    let next_offset = limit_truncated.then_some(collected_end.saturating_add(1));
    Ok(ReadFilePage {
        output,
        lines_returned,
        total_lines,
        next_offset,
        output_truncated,
        limit_truncated,
        scan_truncated,
        utf16_encoding: None,
        cuts,
    })
}

/// Validate an already-open read target before any bytes are consumed.
fn validate_read_file(file: &File, resolved: &Path) -> HermesResult<()> {
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(HermesError::Validation(format!(
            "read target '{}' is not a regular file",
            resolved.display()
        )));
    }
    if has_multiple_hardlinks(&metadata) {
        return Err(HermesError::Security(format!(
            "refusing multi-link read target '{}'",
            resolved.display()
        )));
    }
    Ok(())
}

/// Resolve a negative read offset into a tail line count and page limit.
fn tail_request(
    raw_offset: i64,
    requested_limit: usize,
) -> Result<(Option<usize>, usize), ToolError> {
    if raw_offset >= 0 {
        return Ok((None, requested_limit));
    }
    let tail = usize::try_from(raw_offset.unsigned_abs()).map_err(|_| {
        ToolError::InvalidArguments("'offset' is too large for this platform".to_owned())
    })?;
    Ok((Some(tail), requested_limit.min(tail)))
}

/// First line of the last `tail` lines of a file with `total_lines` lines.
fn tail_start_offset(total_lines: usize, tail: usize) -> usize {
    total_lines.saturating_sub(tail).saturating_add(1).max(1)
}

/// Count physical lines in an open file without retaining any line content.
///
/// Counting stops at the same [`MAX_READ_SCAN_BYTES`] window the forward page
/// scan uses, so a tail request on a huge file streams a bounded prefix
/// instead of the whole file. The flag reports that bytes remained past the
/// window, which makes the count a lower bound.
fn count_file_lines(file: &mut File) -> std::io::Result<(usize, bool)> {
    const CHUNK_BYTES: usize = 64 * 1024;
    file.seek(SeekFrom::Start(0))?;
    let mut buffer = vec![0_u8; CHUNK_BYTES];
    let mut lines = 0_usize;
    let mut saw_bytes = false;
    let mut last_byte = 0_u8;
    let mut scanned = 0_usize;
    let mut truncated = false;
    loop {
        let remaining = MAX_READ_SCAN_BYTES.saturating_sub(scanned);
        if remaining == 0 {
            // One more read distinguishes a file that ends exactly at the
            // window from one that keeps going, as the page scan's
            // empty-buffer check does.
            truncated = file.read(&mut buffer)? != 0;
            break;
        }
        let read = file.read(&mut buffer[..CHUNK_BYTES.min(remaining)])?;
        if read == 0 {
            break;
        }
        scanned = scanned.saturating_add(read);
        saw_bytes = true;
        last_byte = buffer.get(read.saturating_sub(1)).copied().unwrap_or(0);
        lines = lines.saturating_add(
            buffer
                .get(..read)
                .unwrap_or_default()
                .iter()
                .fold(0_usize, |count, &byte| count + usize::from(byte == b'\n')),
        );
    }
    if !truncated && saw_bytes && last_byte != b'\n' {
        lines = lines.saturating_add(1);
    }
    Ok((lines, truncated))
}

/// Read the tail window from one open file handle, settling once if it grows.
fn read_file_tail_page(
    file: &mut File,
    resolved: &Path,
    tail: usize,
    limit: usize,
) -> HermesResult<(ReadFilePage, usize)> {
    validate_read_file(file, resolved)?;
    if let Some((text, encoding, scan_truncated)) = read_utf16_file_text(file)? {
        let total_lines = count_text_lines(&text);
        let mut actual_offset = tail_start_offset(total_lines, tail);
        let mut page = read_file_page_from_text(&text, actual_offset, limit)?;
        page.utf16_encoding = Some(encoding);
        let settled = tail_start_offset(page.total_lines, tail);
        if settled != actual_offset {
            actual_offset = settled;
            page = read_file_page_from_text(&text, actual_offset, limit)?;
            page.utf16_encoding = Some(encoding);
            if tail_start_offset(page.total_lines, tail) != actual_offset {
                return Err(HermesError::Tool(
                    "file changed during the tail read; retry with the same negative offset"
                        .to_owned(),
                ));
            }
        }
        if scan_truncated {
            page.scan_truncated = true;
        }
        return Ok((page, actual_offset));
    }
    let (total_lines, count_truncated) = count_file_lines(file)?;
    file.seek(SeekFrom::Start(0))?;
    let mut actual_offset = tail_start_offset(total_lines, tail);
    let mut page = read_file_page_from(file, resolved, actual_offset, limit)?;
    let settled = tail_start_offset(page.total_lines, tail);
    if settled != actual_offset {
        actual_offset = settled;
        file.seek(SeekFrom::Start(0))?;
        page = read_file_page_from(file, resolved, actual_offset, limit)?;
        if tail_start_offset(page.total_lines, tail) != actual_offset {
            return Err(HermesError::Tool(
                "file changed during the tail read; retry with the same negative offset".to_owned(),
            ));
        }
    }
    if count_truncated {
        // The count stopped at the scan window, so the page cannot reach the
        // file's true last lines either; report the same scan truncation a
        // forward read of this file would.
        page.scan_truncated = true;
    }
    Ok((page, actual_offset))
}

/// Count whole chunks that end before a deep page instead of walking their lines.
///
/// A page deep in a large file would otherwise pay one bounded line read per
/// earlier line, and none of those lines is ever printed. A chunk is skipped
/// only when a density probe passes (newlines in its first
/// [`READ_SKIP_PROBE_BYTES`] bytes) and every line it completes, including a
/// line spanning its end, is before `offset`: its newlines are then tallied
/// in bulk and its bytes consumed without materializing any line. Sparse
/// chunks, and the chunk holding the page start, keep the per-line walk,
/// which is cheaper for them. `total_lines` and `bytes_scanned` advance
/// exactly as that walk would, including the file's final unterminated line,
/// so the page, the counts, and the scan bound stay byte-identical.
#[cfg(test)]
fn skip_dense_chunks_before_page<R: BufRead>(
    reader: &mut R,
    offset: usize,
    total_lines: &mut usize,
    bytes_scanned: &mut usize,
) -> std::io::Result<()> {
    let mut private_key_block = PrivateKeyBlock::default();
    skip_dense_chunks_before_page_scanned(
        reader,
        offset,
        total_lines,
        bytes_scanned,
        &mut private_key_block,
    )
}

/// Bulk-skip leading chunks while advancing the private-key block state over
/// every consumed byte, so a page that starts inside a key block knows it is
/// still covered.
fn skip_dense_chunks_before_page_scanned<R: BufRead>(
    reader: &mut R,
    offset: usize,
    total_lines: &mut usize,
    bytes_scanned: &mut usize,
    private_key_block: &mut PrivateKeyBlock,
) -> std::io::Result<()> {
    let mut partial_tail = false;
    // The line being scanned is `*total_lines + 1`; while it is still before
    // the page, leading chunks may be counted in bulk.
    while *total_lines + 1 < offset {
        if *bytes_scanned >= MAX_READ_SCAN_BYTES {
            if reader.fill_buf()?.is_empty() {
                break;
            }
            // The scan bound was reached with bytes left; the per-line loop
            // marks the page scan-truncated from here.
            return Ok(());
        }
        let chunk = reader.fill_buf()?;
        if chunk.is_empty() {
            break;
        }
        let allowed = chunk.len().min(MAX_READ_SCAN_BYTES - *bytes_scanned);
        let view = &chunk[..allowed];
        let probe = view.len().min(READ_SKIP_PROBE_BYTES);
        if count_newlines(&view[..probe]) >= READ_SKIP_PROBE_MIN_NEWLINES {
            let newlines = count_newlines(view);
            if *total_lines + 1 + newlines < offset {
                let ends_with_newline = view.ends_with(b"\n");
                private_key_block.feed(view);
                reader.consume(allowed);
                *bytes_scanned = bytes_scanned.saturating_add(allowed);
                *total_lines = total_lines.saturating_add(newlines);
                partial_tail = !ends_with_newline;
                continue;
            }
        }
        break;
    }
    if partial_tail && reader.fill_buf()?.is_empty() {
        // The skipped tail is the file's final unterminated line: the
        // per-line walk can no longer see its bytes, so count it here and
        // finish its private-key state before the page begins.
        private_key_block.finish_unterminated_line();
        *total_lines = total_lines.saturating_add(1);
    }
    Ok(())
}

/// Number of `\n` bytes in `bytes`.
fn count_newlines(bytes: &[u8]) -> usize {
    let mut count = 0usize;
    for &byte in bytes {
        if byte == b'\n' {
            count += 1;
        }
    }
    count
}

/// One CR- or LF-delimited search segment and whether it ended its physical
/// LF-delimited line.
#[derive(Debug, Clone, Copy)]
struct SearchLineSegment<'a> {
    text: &'a str,
    ends_physical_line: bool,
    crlf_terminated: bool,
}

/// Split text on `\r\n`, `\n`, or a lone `\r` while retaining physical-line
/// boundaries.
///
/// Terminators are omitted and a trailing terminator does not produce an empty
/// final line, so LF and CRLF input keep the same lines as `str::lines`. A lone
/// CR terminates a physical line only in a CR-only file; in a mixed file it is
/// an embedded carriage return inside the surrounding LF line.
struct SearchLineSegments<'a> {
    text: &'a str,
    position: usize,
    lone_cr_ends_physical_line: bool,
}

impl<'a> Iterator for SearchLineSegments<'a> {
    type Item = SearchLineSegment<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        let text = self.text;
        let start = self.position;
        let rest = text.as_bytes().get(start..)?;
        if rest.is_empty() {
            return None;
        }
        let mut offset = 0_usize;
        while let Some(byte) = rest.get(offset) {
            match *byte {
                b'\r' => {
                    let end = start.saturating_add(offset);
                    let followed_by_lf = rest.get(offset.saturating_add(1)) == Some(&b'\n');
                    let next = if followed_by_lf {
                        end.saturating_add(2)
                    } else {
                        end.saturating_add(1)
                    };
                    self.position = next;
                    return Some(SearchLineSegment {
                        text: text.get(start..end)?,
                        ends_physical_line: followed_by_lf || self.lone_cr_ends_physical_line,
                        crlf_terminated: followed_by_lf,
                    });
                }
                b'\n' => {
                    let end = start.saturating_add(offset);
                    self.position = end.saturating_add(1);
                    return Some(SearchLineSegment {
                        text: text.get(start..end)?,
                        ends_physical_line: true,
                        crlf_terminated: false,
                    });
                }
                _ => offset = offset.saturating_add(1),
            }
        }
        self.position = text.len();
        Some(SearchLineSegment {
            text: text.get(start..self.position)?,
            ends_physical_line: true,
            crlf_terminated: false,
        })
    }
}

fn split_search_lines(text: &str) -> SearchLineSegments<'_> {
    SearchLineSegments {
        text,
        position: 0,
        lone_cr_ends_physical_line: !text.as_bytes().contains(&b'\n'),
    }
}

/// Read one line with a hard per-line byte cap and a hard scan-byte cap.
///
/// At most `CUT_CONTEXT_BYTES` past `max_line_bytes` are retained for cut
/// sealing; all remaining bytes are discarded without being buffered, so a
/// multi-gigabyte binary line cannot allocate without bound. When a private-key
/// scanner is supplied, every consumed byte is streamed through it, including
/// bytes past `max_line_bytes`, so overlong armor lines are still classified.
fn read_line_bounded_scanned<R: BufRead>(
    reader: &mut R,
    out: &mut Vec<u8>,
    max_line_bytes: usize,
    max_scan_bytes: usize,
    mut private_key_block: Option<&mut PrivateKeyBlock>,
) -> std::io::Result<LineRead> {
    out.clear();
    let mut consumed = 0_usize;
    let mut overlong = false;
    let mut redacted = false;
    let mut last_byte = None;
    loop {
        if consumed >= max_scan_bytes {
            if reader.fill_buf()?.is_empty() {
                let status = if overlong {
                    LineStatus::Overlong
                } else if out.is_empty() {
                    LineStatus::Eof
                } else {
                    LineStatus::Complete
                };
                if status != LineStatus::Eof {
                    redacted |= finish_unterminated_private_key_line(
                        private_key_block.as_deref_mut(),
                        last_byte,
                    );
                }
                return Ok(LineRead {
                    status,
                    consumed,
                    redacted,
                    shown_bytes: out.len().min(max_line_bytes),
                });
            }
            return Ok(LineRead {
                status: LineStatus::ScanLimit,
                consumed,
                redacted,
                shown_bytes: out.len().min(max_line_bytes),
            });
        }
        let chunk = reader.fill_buf()?;
        if chunk.is_empty() {
            let status = if overlong {
                LineStatus::Overlong
            } else if out.is_empty() {
                LineStatus::Eof
            } else {
                LineStatus::Complete
            };
            if status != LineStatus::Eof {
                redacted |= finish_unterminated_private_key_line(
                    private_key_block.as_deref_mut(),
                    last_byte,
                );
            }
            return Ok(LineRead {
                status,
                consumed,
                redacted,
                shown_bytes: out.len().min(max_line_bytes),
            });
        }
        let newline = chunk.iter().position(|byte| *byte == b'\n');
        let chunk_take = newline.map_or(chunk.len(), |index| index.saturating_add(1));
        let allowed = max_scan_bytes.saturating_sub(consumed);
        let take = chunk_take.min(allowed);
        if let Some(scanned) = chunk.get(..take) {
            if let Some(block) = private_key_block.as_deref_mut() {
                redacted |= block.feed_with_redaction(scanned);
            }
            if let Some(byte) = scanned.last() {
                last_byte = Some(*byte);
            }
        }
        if !overlong && chunk_take > max_line_bytes.saturating_sub(out.len()) {
            overlong = true;
        }
        let retained_cap = max_line_bytes.saturating_add(CUT_CONTEXT_BYTES);
        let copy = take.min(retained_cap.saturating_sub(out.len()));
        if let Some(prefix) = chunk.get(..copy) {
            out.extend_from_slice(prefix);
        }
        reader.consume(take);
        consumed = consumed.saturating_add(take);
        if take < chunk_take {
            return Ok(LineRead {
                status: LineStatus::ScanLimit,
                consumed,
                redacted,
                shown_bytes: out.len().min(max_line_bytes),
            });
        }
        if newline.is_some() {
            return Ok(LineRead {
                status: if overlong {
                    LineStatus::Overlong
                } else {
                    LineStatus::Complete
                },
                consumed,
                redacted,
                shown_bytes: out.len().min(max_line_bytes),
            });
        }
    }
}

/// Complete the final unterminated line seen by a streaming line read.
fn finish_unterminated_private_key_line(
    private_key_block: Option<&mut PrivateKeyBlock>,
    last_byte: Option<u8>,
) -> bool {
    let terminated = last_byte.is_some_and(|byte| byte == b'\n' || byte == b'\r');
    let Some(block) = private_key_block else {
        return false;
    };
    let redacted = !terminated && block.finish_line();
    block.finish_physical_line();
    redacted
}

/// Read one line without private-key scanning.
#[cfg(test)]
fn read_line_bounded<R: BufRead>(
    reader: &mut R,
    out: &mut Vec<u8>,
    max_line_bytes: usize,
    max_scan_bytes: usize,
) -> std::io::Result<LineRead> {
    read_line_bounded_scanned(reader, out, max_line_bytes, max_scan_bytes, None)
}

/// Decode one physical line without its `\n` or `\r\n` terminator.
fn line_text(line: &[u8]) -> Cow<'_, str> {
    let mut end = line.len();
    if end > 0 && line[end - 1] == b'\n' {
        end -= 1;
        if end > 0 && line[end - 1] == b'\r' {
            end -= 1;
        }
    }
    String::from_utf8_lossy(&line[..end])
}

/// Endianness named by a UTF-16 byte-order mark.
///
/// The mark names the encoding for certain, so an edit writes the file back in
/// the same encoding instead of silently converting it to UTF-8. `FF FE 00 00`
/// is a UTF-32LE mark, not UTF-16LE, and is never accepted here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Utf16Encoding {
    /// Little-endian UTF-16, marked by `FF FE`.
    LittleEndian,
    /// Big-endian UTF-16, marked by `FE FF`.
    BigEndian,
}

impl Utf16Encoding {
    /// Stable upstream spelling used in read-file hints.
    const fn as_str(self) -> &'static str {
        match self {
            Self::LittleEndian => "utf-16-le",
            Self::BigEndian => "utf-16-be",
        }
    }

    /// Encode `text` after one byte-order mark of this endianness.
    fn encode(self, text: &str) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(text.len().saturating_mul(2).saturating_add(2));
        match self {
            Self::LittleEndian => bytes.extend_from_slice(&[0xFF, 0xFE]),
            Self::BigEndian => bytes.extend_from_slice(&[0xFE, 0xFF]),
        }
        for unit in text.encode_utf16() {
            match self {
                Self::LittleEndian => bytes.extend_from_slice(&unit.to_le_bytes()),
                Self::BigEndian => bytes.extend_from_slice(&unit.to_be_bytes()),
            }
        }
        bytes
    }
}

/// Return the UTF-16 encoding named by a byte-order mark, if any.
fn utf16_bom_encoding(head: &[u8]) -> Option<Utf16Encoding> {
    if head.starts_with(&[0xFF, 0xFE, 0x00, 0x00]) {
        return None;
    }
    if head.starts_with(&[0xFF, 0xFE]) {
        Some(Utf16Encoding::LittleEndian)
    } else if head.starts_with(&[0xFE, 0xFF]) {
        Some(Utf16Encoding::BigEndian)
    } else {
        None
    }
}

/// Decode a BOM-marked UTF-16 file into text without its mark.
///
/// A mark that does not decode cleanly returns `None`, so callers keep their
/// byte-preserving UTF-8 path instead of converting a real UTF-16 file.
fn decode_utf16_bom(bytes: &[u8]) -> Option<(String, Utf16Encoding)> {
    let encoding = utf16_bom_encoding(bytes)?;
    let body = bytes.get(2..)?;
    if !body.len().is_multiple_of(2) {
        return None;
    }
    let units: Vec<u16> = body
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| match encoding {
            Utf16Encoding::LittleEndian => u16::from_le_bytes(pair),
            Utf16Encoding::BigEndian => u16::from_be_bytes(pair),
        })
        .collect();
    String::from_utf16(&units).ok().map(|text| (text, encoding))
}

/// Whether this terminal backend can carry arbitrary bytes on its stdin.
///
/// A backend that posts stdin as a JSON string replaces lone surrogates, so raw
/// UTF-16 bytes carried as surrogate-escaped text would be damaged. Modal posts
/// stdin that way; every other built-in backend keeps the bytes intact.
fn terminal_carries_utf16_bytes(kind: hermes_core::TerminalBackendKind) -> bool {
    !matches!(
        kind,
        hermes_core::TerminalBackendKind::Modal
            | hermes_core::TerminalBackendKind::Daytona
            | hermes_core::TerminalBackendKind::Vercel
    )
}

/// Read and decode a BOM-marked UTF-16 file, bounded by the read scan window.
///
/// The file position is left at the start. A file without a UTF-16 mark, or a
/// marked file that does not decode, returns `None` so the caller keeps the
/// ordinary byte-preserving path. The boolean reports a scan-bound truncation.
fn read_utf16_file_text(file: &mut File) -> HermesResult<Option<(String, Utf16Encoding, bool)>> {
    file.seek(SeekFrom::Start(0))?;
    let mut head = [0_u8; 4];
    let mut head_len = 0_usize;
    while head_len < head.len() {
        let read = file.read(&mut head[head_len..])?;
        if read == 0 {
            break;
        }
        head_len = head_len.saturating_add(read);
    }
    if utf16_bom_encoding(&head[..head_len]).is_none() {
        file.seek(SeekFrom::Start(0))?;
        return Ok(None);
    }
    file.seek(SeekFrom::Start(0))?;
    let mut bytes = Vec::new();
    file.by_ref()
        .take(
            u64::try_from(MAX_READ_SCAN_BYTES)
                .unwrap_or(u64::MAX)
                .saturating_add(1),
        )
        .read_to_end(&mut bytes)?;
    let scan_truncated = bytes.len() > MAX_READ_SCAN_BYTES;
    bytes.truncate(MAX_READ_SCAN_BYTES);
    if !bytes.len().is_multiple_of(2) {
        bytes.pop();
    }
    file.seek(SeekFrom::Start(0))?;
    let Some((text, encoding)) = decode_utf16_bom(&bytes) else {
        return Ok(None);
    };
    Ok(Some((text, encoding, scan_truncated)))
}

/// Count logical lines in decoded text using the same final-line rule as the
/// byte scanner: a trailing newline terminates the last line and adds no row.
fn count_text_lines(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let newlines = text.matches('\n').count();
    if text.ends_with('\n') {
        newlines
    } else {
        newlines.saturating_add(1)
    }
}

/// Decode a patch input, retaining a UTF-16 mark only when this backend can
/// carry the bytes back unchanged.
fn patch_text_and_encoding(
    raw_bytes: &[u8],
    keep_utf16: bool,
) -> HermesResult<(String, Option<Utf16Encoding>)> {
    if let Some((text, encoding)) = decode_utf16_bom(raw_bytes) {
        if !keep_utf16 {
            return Err(HermesError::Validation(
                "this backend cannot carry UTF-16 bytes on stdin; patch_file left the UTF-16 file unchanged"
                    .to_owned(),
            ));
        }
        return Ok((text, Some(encoding)));
    }
    if utf16_bom_encoding(raw_bytes).is_some() {
        return Err(HermesError::Validation(
            "the target starts with a UTF-16 byte-order mark but does not decode cleanly; patch_file left it unchanged"
                .to_owned(),
        ));
    }
    let text = std::str::from_utf8(raw_bytes)
        .map_err(|_| {
            HermesError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "stream did not contain valid UTF-8",
            ))
        })?
        .to_owned();
    Ok((text, None))
}

fn probe_existing_write_target(
    path_policy: &PathPolicy,
    safety_policy: &OutboundSafetyPolicy,
    requested_path: &Path,
    anchored_path: &Path,
) -> HermesResult<(Option<Utf16Encoding>, bool)> {
    match path_policy.open_read_resolved(requested_path) {
        Ok((existing, resolved)) => {
            safety_policy
                .check_read_path(&strip_windows_verbatim_drive(&resolved))
                .map_err(file_safety_error)?;
            // A rename needs only the directory's permission, so a file its
            // owner made read-only is refused first, as a plain
            // `open(path, "w")` would. A file someone else owns carries no such
            // mark and is replaced where the folder allows it.
            if let Some(refusal) = crate::write_and_mcp_guards::write_refusal(&resolved, &[]) {
                return Err(HermesError::Security(format!(
                    "Refusing to write '{}': {refusal}",
                    resolved.display()
                )));
            }
            let mut bytes = Vec::new();
            (&existing)
                .take(WRITE_FILE_MAX_BYTES.saturating_add(1))
                .read_to_end(&mut bytes)?;
            if let Some((text, encoding)) = decode_utf16_bom(&bytes) {
                Ok((Some(encoding), first_line_ending(&text) == Some("\r\n")))
            } else if utf16_bom_encoding(&bytes).is_some() {
                Err(HermesError::Validation(format!(
                    "Refusing to write '{}': it starts with a UTF-16 byte-order mark but its bytes could not be read back to keep that encoding.",
                    resolved.display()
                )))
            } else {
                Ok((None, false))
            }
        }
        Err(HermesError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
            Ok((None, false))
        }
        Err(HermesError::Security(message)) => Err(HermesError::Security(format!(
            "Refusing to write '{}': the existing target could not be probed before writing: {message}",
            anchored_path.display()
        ))),
        Err(error) => Err(HermesError::Validation(format!(
            "Refusing to write '{}': the existing target could not be probed before writing: {error}",
            anchored_path.display()
        ))),
    }
}

/// Write a complete file atomically inside the workspace.
#[derive(Debug, Clone, Copy, Default)]
pub struct WriteFileTool;

impl WriteFileTool {
    /// Create a `write_file` tool.
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait::async_trait]
impl Tool for WriteFileTool {
    fn name(&self) -> &str {
        "write_file"
    }

    fn description(&self) -> &str {
        "Create or replace a workspace file atomically, creating missing parent directories."
    }

    fn toolset(&self) -> &str {
        "filesystem"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Workspace-relative or confined absolute file path."
                },
                "content": {
                    "type": "string",
                    "description": "Complete UTF-8 file content to write."
                }
            },
            "required": ["path", "content"],
            "additionalProperties": false
        })
    }

    /// A write to a guarded file asks a person every time; the prompt shows
    /// the change itself. Malformed arguments are left to `execute` to report.
    fn prepare_approval(
        &self,
        args: &Value,
        ctx: &ToolContext,
    ) -> HermesResult<Option<PreparedApproval>> {
        let (Ok(path), Ok(content)) = (
            required_string(args, "path"),
            required_string(args, "content"),
        ) else {
            return Ok(None);
        };
        crate::fs_approval_preview::prepare_write_approval(&path, &content, ctx)
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let requested_path = required_string(&args, "path")?;
        let content = required_string(&args, "content")?;
        let anchored_path = anchor_requested_path(&ctx.workspace_root, Path::new(&requested_path))
            .map_err(file_safety_error)?;
        let content_len = u64::try_from(content.len()).unwrap_or(u64::MAX);
        if content_len > WRITE_FILE_MAX_BYTES {
            return Err(HermesError::Validation(format!(
                "write target '{}' exceeds the {WRITE_FILE_MAX_BYTES}-byte write limit",
                anchored_path.display()
            )));
        }
        if ctx.terminal.owns_remote_workspace() {
            // The workspace lives on the terminal's host, so the save travels
            // over the command channel: the remote script stages the bytes and
            // keeps the mode of the file it replaces. Local safety checks
            // cannot see that filesystem, and the script is the guard there.
            let remote_target = anchored_path.to_string_lossy();
            ctx.terminal
                .write_workspace_file(&remote_target, &content)
                .await?;
            return Ok(ToolResult {
                output: format!("wrote {content_len} bytes to {}", anchored_path.display()),
                is_error: false,
                metadata: json!({
                    "path": anchored_path.display().to_string(),
                    "bytes_written": content_len,
                    "remote": true
                }),
            });
        }

        let workspace_root = ctx.workspace_root.clone();
        let path_policy = ctx.path_policy.clone();
        let hermes_home = ctx.hermes_home.clone();
        let keeps_utf16 = terminal_carries_utf16_bytes(ctx.terminal.kind());
        let needs_previous = count_redacted_placeholders(content.as_bytes()) > 0;
        let (outcome, bytes_written) = tokio::task::spawn_blocking(move || -> HermesResult<_> {
            let safety_policy =
                file_safety_policy_for(&workspace_root, &hermes_home).map_err(file_safety_error)?;
            safety_policy
                .check_write_path(&anchored_path)
                .map_err(file_safety_error)?;
            // A UTF-16 mark names the encoding for certain. Read the
            // existing target before publishing so the write preserves it
            // (or, on a backend that cannot carry the bytes, converts it to
            // UTF-8 exactly as upstream does) instead of mangling it.
            let (existing_encoding, existing_crlf) = probe_existing_write_target(
                &path_policy,
                &safety_policy,
                Path::new(&requested_path),
                &anchored_path,
            )?;
            let keep_existing_encoding = existing_encoding.filter(|_| keeps_utf16);
            let content_for_write = if existing_encoding.is_some() && existing_crlf {
                Cow::Owned(convert_bare_lfs(&content, "\r\n"))
            } else {
                Cow::Borrowed(content.as_str())
            };
            let encoded = keep_existing_encoding.map_or_else(
                || content_for_write.as_bytes().to_vec(),
                |encoding| encoding.encode(content_for_write.as_ref()),
            );
            if u64::try_from(encoded.len()).unwrap_or(u64::MAX) > WRITE_FILE_MAX_BYTES {
                return Err(HermesError::Validation(format!(
                    "write target '{}' exceeds the {WRITE_FILE_MAX_BYTES}-byte write limit",
                    anchored_path.display()
                )));
            }
            let verify_previous = needs_previous || keep_existing_encoding.is_some();
            let outcome = path_policy.write_atomic_with_verified_target(
                Path::new(&requested_path),
                &encoded,
                true,
                verify_previous.then_some(WRITE_FILE_MAX_BYTES),
                |resolved, previous| {
                    let resolved = strip_windows_verbatim_drive(resolved);
                    safety_policy
                        .check_write_path(&resolved)
                        .map_err(file_safety_error)?;
                    if let Some(expected) = keep_existing_encoding {
                        let actual = previous.and_then(utf16_bom_encoding);
                        if actual != Some(expected) {
                            return Err(HermesError::Validation(format!(
                                "write target '{}' changed encoding before the write; retry",
                                resolved.display()
                            )));
                        }
                    }
                    if needs_previous {
                        let previous_text = previous.map(|bytes| {
                            decode_utf16_bom(bytes)
                                .map_or_else(|| bytes.to_vec(), |(text, _)| text.into_bytes())
                        });
                        refuse_new_redacted_placeholder(
                            &resolved,
                            previous_text.as_deref().unwrap_or_default(),
                            content.as_bytes(),
                        )?;
                    }
                    Ok(())
                },
            )?;
            Ok((outcome, encoded.len()))
        })
        .await
        .map_err(|error| HermesError::Tool(format!("write_file worker task failed: {error}")))??;

        Ok(ToolResult {
            output: format!("wrote {bytes_written} bytes to {}", outcome.path.display()),
            is_error: false,
            metadata: json!({
                "path": outcome.path.display().to_string(),
                "bytes_written": bytes_written,
                "created": outcome.created
            }),
        })
    }
}

/// Replace one exact, unique text fragment in a workspace file.
#[derive(Debug, Clone, Copy, Default)]
pub struct PatchFileTool;

impl PatchFileTool {
    /// Create a `patch_file` tool.
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait::async_trait]
impl Tool for PatchFileTool {
    fn name(&self) -> &str {
        "patch_file"
    }

    fn description(&self) -> &str {
        "Replace exact text in a workspace file; optionally replace every exact occurrence, or apply one unique trailing-whitespace-normalized match."
    }

    fn toolset(&self) -> &str {
        "filesystem"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Workspace-relative or confined absolute file path."
                },
                "old_text": {
                    "type": "string",
                    "description": "Exact text that must occur exactly once, or at least once with 'replace_all'."
                },
                "new_text": {
                    "type": "string",
                    "description": "Replacement text."
                },
                "replace_all": {
                    "type": "boolean",
                    "default": false,
                    "description": "Replace every exact occurrence instead of requiring exactly one."
                }
            },
            "required": ["path", "old_text", "new_text"],
            "additionalProperties": false
        })
    }

    /// A patch of a guarded file asks a person every time; the prompt shows
    /// the change exactly as the edit engine applies it. Malformed arguments
    /// are left to `execute` to report.
    fn prepare_approval(
        &self,
        args: &Value,
        ctx: &ToolContext,
    ) -> HermesResult<Option<PreparedApproval>> {
        let (Ok(path), Ok((old_text, new_text)), Ok(replace_all)) = (
            required_string(args, "path"),
            patch_pair(args),
            optional_bool(args, "replace_all", false),
        ) else {
            return Ok(None);
        };
        if old_text.is_empty() {
            return Ok(None);
        }
        crate::fs_approval_preview::prepare_patch_approval(
            &path,
            &old_text,
            &new_text,
            replace_all,
            ctx,
        )
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let requested_path = required_string(&args, "path")?;
        let (old_text, new_text) = patch_pair(&args)?;
        if old_text.is_empty() {
            return Err(
                ToolError::InvalidArguments("'old_text' must not be empty".to_owned()).into(),
            );
        }
        let replace_all = optional_bool(&args, "replace_all", false)?;
        let anchored_path = anchor_requested_path(&ctx.workspace_root, Path::new(&requested_path))
            .map_err(file_safety_error)?;

        let workspace_root = ctx.workspace_root.clone();
        let path_policy = ctx.path_policy.clone();
        let hermes_home = ctx.hermes_home.clone();
        let secrets = std::sync::Arc::clone(&ctx.secrets);
        let keeps_utf16 = terminal_carries_utf16_bytes(ctx.terminal.kind());
        let (resolved, bytes_written, replacements, fuzzy) =
            tokio::task::spawn_blocking(move || -> HermesResult<_> {
                let safety_policy = file_safety_policy_for(&workspace_root, &hermes_home)
                    .map_err(file_safety_error)?;
                safety_policy
                    .check_read_path(&anchored_path)
                    .map_err(file_safety_error)?;
                safety_policy
                    .check_write_path(&anchored_path)
                    .map_err(file_safety_error)?;
                let resolved_target = path_policy.check_read(Path::new(&requested_path))?;
                safety_policy
                    .check_read_path(&strip_windows_verbatim_drive(&resolved_target))
                    .map_err(file_safety_error)?;
                safety_policy
                    .check_write_path(&strip_windows_verbatim_drive(&resolved_target))
                    .map_err(file_safety_error)?;
                // A rename needs only the directory's permission, so a file its
                // owner made read-only is refused first, as a plain
                // `open(path, "w")` would. A file someone else owns carries no
                // such mark and is replaced where the folder allows it.
                if let Some(refusal) =
                    crate::write_and_mcp_guards::write_refusal(&resolved_target, &[])
                {
                    return Err(HermesError::Security(format!(
                        "Refusing to patch '{}': {refusal}",
                        resolved_target.display()
                    )));
                }

                let mut summary = None;
                let (resolved, bytes_written) = path_policy
                    .update_file_atomic_bounded_single_link(
                        Path::new(&requested_path),
                        PATCH_FILE_MAX_BYTES,
                        |resolved, raw_bytes| {
                            let resolved = strip_windows_verbatim_drive(resolved);
                            safety_policy
                                .check_read_path(&resolved)
                                .map_err(file_safety_error)?;
                            safety_policy
                                .check_write_path(&resolved)
                                .map_err(file_safety_error)?;
                            // Validate only the region this patch replaces.
                            // A whole-file placeholder count can be satisfied
                            // by placeholders elsewhere in the file and would
                            // let a newly introduced placeholder through.
                            refuse_new_redacted_placeholder(
                                &resolved,
                                old_text.as_bytes(),
                                new_text.as_bytes(),
                            )?;
                            let (updated, replacements, fuzzy) = patch_contents_with_utf16(
                                &resolved,
                                raw_bytes,
                                &old_text,
                                &new_text,
                                replace_all,
                                keeps_utf16,
                                Some(secrets.as_ref()),
                            )?;
                            summary = Some((replacements, fuzzy));
                            Ok(updated)
                        },
                    )?;
                let (replacements, fuzzy) = summary.unwrap_or((0, false));
                Ok((resolved, bytes_written, replacements, fuzzy))
            })
            .await
            .map_err(|error| {
                HermesError::Tool(format!("patch_file worker task failed: {error}"))
            })??;

        Ok(ToolResult {
            output: format!(
                "patched {} ({replacements} replacement{})",
                resolved.display(),
                if replacements == 1 { "" } else { "s" }
            ),
            is_error: false,
            metadata: json!({
                "path": resolved.display().to_string(),
                "replacements": replacements,
                "replace_all": replace_all,
                "fuzzy": fuzzy,
                "bytes_written": bytes_written
            }),
        })
    }
}

fn ensure_patched_size_within_limit(
    resolved: &Path,
    original_len: usize,
    removed_per_match: usize,
    added_per_match: usize,
    occurrences: usize,
) -> HermesResult<usize> {
    let next_len = removed_per_match
        .checked_mul(occurrences)
        .and_then(|removed| original_len.checked_sub(removed))
        .and_then(|remaining| {
            added_per_match
                .checked_mul(occurrences)
                .and_then(|added| remaining.checked_add(added))
        })
        .filter(|&len| u64::try_from(len).unwrap_or(u64::MAX) <= PATCH_FILE_MAX_BYTES);
    next_len.ok_or_else(|| {
        HermesError::Validation(format!(
            "write target '{}' exceeds the {PATCH_FILE_MAX_BYTES}-byte update limit",
            resolved.display()
        ))
    })
}

/// Apply CRLF-aware exact replacement semantics first, then one bounded
/// whole-line fuzzy pass.
///
/// A BOM-marked UTF-16 file is decoded before matching and encoded back to the
/// same endianness with exactly one mark, so an edit cannot silently convert a
/// PowerShell, Notepad, or `.reg` file to UTF-8.
///
/// The patch engine compares a mask in the search text with the same redacted
/// views a read renders, so a copied placeholder is refused before a
/// replacement can write it over the value it hides. `secrets` is the profile
/// scope those views hide values from.
pub(crate) fn patch_contents_with_secrets(
    resolved: &Path,
    raw_bytes: &[u8],
    old_text: &str,
    new_text: &str,
    replace_all: bool,
    secrets: Option<&SecretScope>,
) -> HermesResult<(Vec<u8>, usize, bool)> {
    patch_contents_with_utf16(
        resolved,
        raw_bytes,
        old_text,
        new_text,
        replace_all,
        true,
        secrets,
    )
}

/// Patch one file, optionally retaining a BOM-marked UTF-16 encoding.
///
/// When `keep_utf16` is false the caller's backend cannot carry arbitrary
/// bytes, so a UTF-16 target is refused before any edit rather than being
/// rewritten with damaged bytes.
pub(crate) fn patch_contents_with_utf16(
    resolved: &Path,
    raw_bytes: &[u8],
    old_text: &str,
    new_text: &str,
    replace_all: bool,
    keep_utf16: bool,
    secrets: Option<&SecretScope>,
) -> HermesResult<(Vec<u8>, usize, bool)> {
    let (original, encoding) = patch_text_and_encoding(raw_bytes, keep_utf16)?;
    let (updated, replacements, fuzzy) = patch_text_contents(
        resolved,
        &original,
        old_text,
        new_text,
        replace_all,
        secrets,
    )?;
    let bytes = match encoding {
        Some(encoding) => encoding.encode(&updated),
        None => updated.into_bytes(),
    };
    Ok((bytes, replacements, fuzzy))
}

/// Apply the patch to decoded UTF-8 text.
fn patch_text_contents(
    resolved: &Path,
    original: &str,
    old_text: &str,
    new_text: &str,
    replace_all: bool,
    secrets: Option<&SecretScope>,
) -> HermesResult<(String, usize, bool)> {
    let matches = exact_matches_with_unterminated(original, old_text);
    if replace_all {
        if matches.is_empty() {
            if old_text.ends_with('\n') {
                return whole_line_patch(resolved, original, old_text, new_text, true, secrets);
            }
            if let Some(refusal) = hidden_value_refusal(old_text, original, resolved, None, secrets)
            {
                return Err(refusal);
            }
            return Err(not_found_error_with_hint(
                resolved, old_text, original, secrets,
            ));
        }
        let count = matches.len();
        let removed = matches
            .iter()
            .map(|matched| matched.end.saturating_sub(matched.start))
            .fold(0_usize, usize::saturating_add);
        ensure_patched_size_within_limit(
            resolved,
            original.len(),
            removed,
            new_text.len().saturating_mul(count),
            1,
        )?;
        let mut updated = String::with_capacity(original.len());
        let mut cursor = 0_usize;
        for matched in matches {
            updated.push_str(&original[cursor..matched.start]);
            updated.push_str(&matched_replacement(original, &matched, new_text));
            cursor = matched.end;
        }
        updated.push_str(&original[cursor..]);
        return Ok((updated, count, false));
    }
    match matches.as_slice() {
        [] if old_text.ends_with('\n') => {
            whole_line_patch(resolved, original, old_text, new_text, false, secrets)
        }
        [] => fuzzy_patch(resolved, original, old_text, new_text, secrets),
        [single] => {
            ensure_patched_size_within_limit(
                resolved,
                original.len(),
                single.end - single.start,
                new_text.len(),
                1,
            )?;
            let mut updated = String::with_capacity(original.len().saturating_add(new_text.len()));
            updated.push_str(&original[..single.start]);
            updated.push_str(&matched_replacement(original, single, new_text));
            updated.push_str(&original[single.end..]);
            Ok((updated, 1, false))
        }
        many => {
            let spans = many
                .iter()
                .map(|matched| (matched.start, matched.end))
                .collect::<Vec<_>>();
            let locations =
                crate::file_masks::format_match_locations(original, &spans, 5, resolved, secrets);
            Err(ToolError::Execution(format!(
                "search text is ambiguous: occurs {} times in {}; patch requires exactly one match. Matches:\n{locations}",
                many.len(),
                resolved.display()
            ))
            .into())
        }
    }
}

/// One exact match, marked when it represents a whole unterminated final line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ExactMatch {
    start: usize,
    end: usize,
    synthetic_unterminated_line: bool,
}

/// Exact spans plus a final whole-line copy whose only missing byte is the
/// file's absent final break.
///
/// A search text ending in a newline names the end of its last line. When the
/// file's last line has no newline, the same bytes still occur as the whole
/// suffix; count that copy so an ambiguous edit is refused and replace_all
/// changes it too.
fn exact_matches_with_unterminated(content: &str, pattern: &str) -> Vec<ExactMatch> {
    let mut matches = exact_matches(content, pattern)
        .into_iter()
        .map(|(start, end)| ExactMatch {
            start,
            end,
            synthetic_unterminated_line: false,
        })
        .collect::<Vec<_>>();
    if content.is_empty() || !pattern.ends_with('\n') || content.ends_with('\n') {
        return matches;
    }
    let mut core = pattern.strip_suffix('\n').unwrap_or(pattern);
    if let Some(stripped) = core.strip_suffix('\r') {
        core = stripped;
    }
    let Some(start) = content.len().checked_sub(core.len()) else {
        return matches;
    };
    let at_line_start =
        start == 0 || content.as_bytes().get(start.saturating_sub(1)) == Some(&b'\n');
    if at_line_start
        && content.get(start..) == Some(core)
        && !matches.iter().any(|matched| matched.start == start)
    {
        matches.push(ExactMatch {
            start,
            end: content.len(),
            synthetic_unterminated_line: true,
        });
        matches.sort_unstable();
    }
    matches
}

/// Splice an exact replacement without changing the caller's trailing bytes.
fn exact_replacement(original: &str, start: usize, end: usize, new_text: &str) -> String {
    localized_replacement(original, start, end, new_text)
}

/// Splice one exact match, preserving an unterminated final line only for a
/// synthetic whole-line match rather than for ordinary exact replacement.
fn matched_replacement(original: &str, matched: &ExactMatch, new_text: &str) -> String {
    let mut replacement = exact_replacement(original, matched.start, matched.end, new_text);
    if matched.synthetic_unterminated_line {
        if replacement.ends_with("\r\n") {
            replacement.truncate(replacement.len().saturating_sub(2));
        } else if replacement.ends_with('\n') {
            replacement.truncate(replacement.len().saturating_sub(1));
        }
    }
    replacement
}

/// Apply a whole-line search text, including a copy on an unterminated last
/// line, and count every copy before choosing one.
///
/// The replacement borrows the matched block's indentation and line endings.
/// `replace_all` never splices overlapping line windows: a match that starts
/// inside the previous match is skipped, exactly as a left-to-right string
/// replacement would behave.
fn whole_line_patch(
    resolved: &Path,
    original: &str,
    old_text: &str,
    new_text: &str,
    replace_all: bool,
    secrets: Option<&SecretScope>,
) -> HermesResult<(String, usize, bool)> {
    let needle = needle_lines(old_text);
    if needle.bodies.is_empty() {
        return Err(not_found_error_with_hint(
            resolved, old_text, original, secrets,
        ));
    }
    let lines = patch_lines(original);
    if lines.len() < needle.bodies.len() {
        return Err(not_found_error_with_hint(
            resolved, old_text, original, secrets,
        ));
    }
    let mut starts = whole_line_match_starts(&lines, &needle);
    if starts.is_empty() {
        if let Some(refusal) = hidden_value_refusal(old_text, original, resolved, None, secrets) {
            return Err(refusal);
        }
        return Err(not_found_error_with_hint(
            resolved, old_text, original, secrets,
        ));
    }
    let spans = matched_line_spans(&lines, &starts, needle.bodies.len());
    if let Some(refusal) = hidden_value_refusal(old_text, original, resolved, Some(&spans), secrets)
    {
        return Err(refusal);
    }
    if starts.len() > 1 && !replace_all {
        let locations =
            crate::file_masks::format_match_locations(original, &spans, 5, resolved, secrets);
        return Err(ToolError::Execution(format!(
            "search text is ambiguous: occurs {} times in {}; patch requires exactly one match. Matches:\n{locations}",
            starts.len(),
            resolved.display()
        ))
        .into());
    }
    let body_count = needle.bodies.len();
    if replace_all {
        let mut taken = 0_usize;
        starts.retain(|start| {
            if *start < taken {
                return false;
            }
            taken = start.saturating_add(body_count);
            true
        });
    }
    let inherit_indentation = !needle
        .bodies
        .first()
        .is_some_and(|body| body.starts_with([' ', '\t']));
    let mut updated = String::with_capacity(original.len());
    let mut cursor = 0_usize;
    let count = starts.len();
    for start_index in starts {
        let Some(first_line) = lines.get(start_index) else {
            return Err(not_found_error_with_hint(
                resolved, old_text, original, secrets,
            ));
        };
        let reindent_base = inherit_indentation.then_some(first_line.indent);
        let last_index = start_index.saturating_add(body_count).saturating_sub(1);
        let Some(last_line) = lines.get(last_index) else {
            return Err(not_found_error_with_hint(
                resolved, old_text, original, secrets,
            ));
        };
        let start = first_line.start;
        let end = last_line.line_end;
        if start < cursor || end < start || end > original.len() {
            return Err(not_found_error_with_hint(
                resolved, old_text, original, secrets,
            ));
        }
        let replacement = render_fuzzy_replacement(
            &lines,
            start_index,
            body_count,
            new_text,
            true,
            reindent_base,
        );
        updated.push_str(&original[cursor..start]);
        updated.push_str(&replacement);
        cursor = end;
    }
    updated.push_str(&original[cursor..]);
    if u64::try_from(updated.len()).unwrap_or(u64::MAX) > PATCH_FILE_MAX_BYTES {
        return Err(HermesError::Validation(format!(
            "write target '{}' exceeds the {PATCH_FILE_MAX_BYTES}-byte update limit",
            resolved.display()
        )));
    }
    Ok((updated, count, true))
}

/// Non-overlapping exact matches, promoting a bare LF in the search text to
/// either LF or CRLF in content that uses CRLF rows.
///
/// The promoted form is anchored to whole rows unless the search text itself
/// starts or ends with a newline. An explicit CRLF in the search text therefore
/// names only CRLF rows, while a bare LF still matches both endings. Indentation
/// and every other byte, including Windows path backslashes, stay literal.
fn exact_matches(content: &str, pattern: &str) -> Vec<(usize, usize)> {
    let mut spans = content
        .match_indices(pattern)
        .map(|(start, matched)| (start, start.saturating_add(matched.len())))
        .collect::<Vec<_>>();
    if pattern.contains('\n') && content.contains("\r\n") {
        spans.extend(promoted_matches(content, pattern));
    }
    spans.sort_unstable();
    spans.dedup();
    let mut matches = Vec::with_capacity(spans.len());
    for (start, end) in spans {
        if matches
            .last()
            .is_none_or(|&(_, previous_end)| start >= previous_end)
        {
            matches.push((start, end));
        }
    }
    matches
}

/// Row-anchored matches for a search text whose bare LFs may meet CRLF rows.
fn promoted_matches(content: &str, pattern: &str) -> Vec<(usize, usize)> {
    let segments = split_bare_lf(pattern);
    if segments.is_empty() {
        return Vec::new();
    }
    let starts_with_newline = pattern.starts_with('\n') || pattern.starts_with("\r\n");
    let ends_with_newline = pattern.ends_with('\n');
    let mut matches = Vec::new();
    let mut start = 0_usize;
    while start <= content.len() {
        let at_line_start =
            start == 0 || content.as_bytes().get(start.saturating_sub(1)) == Some(&b'\n');
        if (starts_with_newline || at_line_start)
            && let Some(end) = match_promoted_at(content, start, &segments)
            && (ends_with_newline
                || content.get(end..).is_some_and(|tail| {
                    tail.is_empty() || tail.starts_with('\n') || tail.starts_with("\r\n")
                }))
        {
            matches.push((start, end));
        }
        if starts_with_newline {
            start = start.saturating_add(1);
            continue;
        }
        let Some(next) = content.get(start..).and_then(|tail| tail.find('\n')) else {
            break;
        };
        start = start.saturating_add(next).saturating_add(1);
    }
    matches
}

/// Split a search text on bare LFs only, keeping explicit CRLF pairs intact.
fn split_bare_lf(pattern: &str) -> Vec<&str> {
    let bytes = pattern.as_bytes();
    let mut segments = Vec::new();
    let mut start = 0_usize;
    for (index, byte) in bytes.iter().enumerate() {
        if *byte == b'\n' && (index == 0 || bytes[index - 1] != b'\r') {
            segments.push(&pattern[start..index]);
            start = index.saturating_add(1);
        }
    }
    segments.push(&pattern[start..]);
    segments
}

/// Match the already split search segments at `start`, trying CRLF before LF
/// at each row boundary. Returns the end offset when every segment matches.
fn match_promoted_at(content: &str, start: usize, segments: &[&str]) -> Option<usize> {
    let mut position = start;
    for (index, segment) in segments.iter().enumerate() {
        if !content.get(position..)?.starts_with(segment) {
            return None;
        }
        position = position.saturating_add(segment.len());
        if index + 1 < segments.len() {
            if content.get(position..)?.starts_with("\r\n") {
                position = position.saturating_add(2);
            } else if content.get(position..)?.starts_with('\n') {
                position = position.saturating_add(1);
            } else {
                return None;
            }
        }
    }
    Some(position)
}

/// Attempt one unique, whole-line match after removing trailing whitespace.
///
/// If no line matches with its indentation intact, a second pass trims leading
/// whitespace too. The replacement then borrows the matched line's indentation
/// and line ending, so an indented block can never bind to its unindented twin
/// and a CRLF row keeps its bytes.
fn fuzzy_patch(
    resolved: &Path,
    original: &str,
    old_text: &str,
    new_text: &str,
    secrets: Option<&SecretScope>,
) -> HermesResult<(String, usize, bool)> {
    if original.len() > FUZZY_MAX_FILE_BYTES || old_text.len() > FUZZY_MAX_NEEDLE_BYTES {
        return Err(not_found_error_with_hint(
            resolved, old_text, original, secrets,
        ));
    }
    let needle = needle_lines(old_text);
    if needle.bodies.is_empty() {
        return Err(not_found_error_with_hint(
            resolved, old_text, original, secrets,
        ));
    }
    let lines = patch_lines(original);
    if lines.len() < needle.bodies.len() {
        return Err(not_found_error_with_hint(
            resolved, old_text, original, secrets,
        ));
    }
    let mut starts = fuzzy_match_starts(&lines, &needle, false);
    if starts.is_empty() {
        starts = fuzzy_match_starts(&lines, &needle, true);
    }
    if starts.len() > 1 {
        let spans = matched_line_spans(&lines, &starts, needle.bodies.len());
        let locations =
            crate::file_masks::format_match_locations(original, &spans, 5, resolved, secrets);
        return Err(ToolError::Execution(format!(
            "search text is ambiguous after trailing-whitespace normalization in {}; fuzzy patch requires exactly one match. Matches:\n{locations}",
            resolved.display()
        ))
        .into());
    }
    let Some(&start_index) = starts.first() else {
        if let Some(refusal) = hidden_value_refusal(old_text, original, resolved, None, secrets) {
            return Err(refusal);
        }
        return Err(not_found_error_with_hint(
            resolved, old_text, original, secrets,
        ));
    };
    let spans = matched_line_spans(&lines, &starts, needle.bodies.len());
    if let Some(refusal) = hidden_value_refusal(old_text, original, resolved, Some(&spans), secrets)
    {
        return Err(refusal);
    }
    let last_index = start_index
        .saturating_add(needle.bodies.len())
        .saturating_sub(1);
    let Some(last_line) = lines.get(last_index) else {
        return Err(not_found_error_with_hint(
            resolved, old_text, original, secrets,
        ));
    };
    let start = lines.get(start_index).map_or(0, |line| line.start);
    let end = if needle.include_ending {
        last_line.line_end
    } else {
        last_line.line_end.saturating_sub(last_line.ending.len())
    };
    let reindent_base = (!needle
        .bodies
        .first()
        .is_some_and(|body| body.starts_with([' ', '\t'])))
    .then(|| lines.get(start_index).map_or("", |line| line.indent));
    let replacement = render_fuzzy_replacement(
        &lines,
        start_index,
        needle.bodies.len(),
        new_text,
        needle.include_ending,
        reindent_base,
    );
    let capacity = ensure_patched_size_within_limit(
        resolved,
        original.len(),
        end.saturating_sub(start),
        replacement.len(),
        1,
    )?;
    let mut updated = String::with_capacity(capacity);
    updated.push_str(&original[..start]);
    updated.push_str(&replacement);
    updated.push_str(&original[end..]);
    Ok((updated, 1, true))
}

/// One logical line with the original offsets needed to rebuild it literally.
struct PatchLine<'a> {
    body: &'a str,
    indent: &'a str,
    ending: &'a str,
    start: usize,
    line_end: usize,
}

/// Split `text` into logical lines carrying their indentation and ending.
fn patch_lines(text: &str) -> Vec<PatchLine<'_>> {
    let bytes = text.as_bytes();
    let mut lines = Vec::new();
    let mut start = 0_usize;
    while start < text.len() {
        let line_end = text[start..].find('\n').map_or(text.len(), |relative| {
            start.saturating_add(relative).saturating_add(1)
        });
        let ending_start = if line_end > start && bytes[line_end.saturating_sub(1)] == b'\n' {
            if line_end >= start.saturating_add(2) && bytes[line_end.saturating_sub(2)] == b'\r' {
                line_end.saturating_sub(2)
            } else {
                line_end.saturating_sub(1)
            }
        } else {
            line_end
        };
        let mut body_end = ending_start;
        while body_end > start && matches!(bytes[body_end.saturating_sub(1)], b' ' | b'\t') {
            body_end = body_end.saturating_sub(1);
        }
        let body = text.get(start..body_end).unwrap_or("");
        let indent_len = body
            .len()
            .saturating_sub(body.trim_start_matches([' ', '\t']).len());
        let indent = text
            .get(start..start.saturating_add(indent_len))
            .unwrap_or("");
        let ending = text.get(ending_start..line_end).unwrap_or("");
        lines.push(PatchLine {
            body,
            indent,
            ending,
            start,
            line_end,
        });
        start = line_end;
    }
    lines
}

/// Search text split into logical lines, independent of the written ending.
struct NeedleLines<'a> {
    bodies: Vec<&'a str>,
    include_ending: bool,
}

fn needle_lines(old_text: &str) -> NeedleLines<'_> {
    let include_ending = old_text.ends_with('\n');
    let mut parts = old_text.split('\n').collect::<Vec<_>>();
    if include_ending {
        parts.pop();
    }
    NeedleLines {
        bodies: parts
            .into_iter()
            .map(|part| part.strip_suffix('\r').unwrap_or(part))
            .collect(),
        include_ending,
    }
}

/// Every whole-line match start, in file order.
/// Whole-line line-trimmed matches: each line compares after stripping both
/// ends, so whitespace drift and indentation never hide a copy from the
/// ambiguity count. This is the upstream `line_trimmed` strategy.
fn whole_line_match_starts(lines: &[PatchLine<'_>], needle: &NeedleLines<'_>) -> Vec<usize> {
    let body_count = needle.bodies.len();
    if body_count == 0 || lines.len() < body_count {
        return Vec::new();
    }
    let mut starts = Vec::new();
    for start in 0..=lines.len().saturating_sub(body_count) {
        let candidate = lines.iter().skip(start).take(body_count);
        if candidate
            .zip(needle.bodies.iter())
            .all(|(line, needle)| line.body.trim() == needle.trim())
        {
            starts.push(start);
        }
    }
    starts
}

fn fuzzy_match_starts(
    lines: &[PatchLine<'_>],
    needle: &NeedleLines<'_>,
    trim_indent: bool,
) -> Vec<usize> {
    let body_count = needle.bodies.len();
    if body_count == 0 || lines.len() < body_count {
        return Vec::new();
    }
    let mut matches = Vec::new();
    for start in 0..=lines.len().saturating_sub(body_count) {
        let found = needle
            .bodies
            .iter()
            .enumerate()
            .all(|(offset, needle_body)| {
                lines
                    .get(start.saturating_add(offset))
                    .is_some_and(|line| match_line(line, needle_body, trim_indent))
            });
        if found {
            matches.push(start);
        }
    }
    matches
}

/// Byte spans of every whole-line match window, for a profile check.
fn matched_line_spans(
    lines: &[PatchLine<'_>],
    starts: &[usize],
    body_count: usize,
) -> Vec<(usize, usize)> {
    starts
        .iter()
        .filter_map(|start| {
            let first = lines.get(*start)?;
            let last = lines.get(start.saturating_add(body_count).saturating_sub(1))?;
            Some((first.start, last.line_end))
        })
        .collect()
}

/// Whether one content line carries the search line's text.
fn match_line(line: &PatchLine<'_>, needle: &str, trim_indent: bool) -> bool {
    let needle = needle.trim_end_matches([' ', '\t']);
    if !trim_indent {
        return line.body.trim_end_matches([' ', '\t']) == needle;
    }
    let trimmed = needle.trim_start_matches([' ', '\t']);
    let indent_len = needle.len().saturating_sub(trimmed.len());
    if indent_len == 0 {
        return line
            .body
            .trim_start_matches([' ', '\t'])
            .trim_end_matches([' ', '\t'])
            == trimmed;
    }
    let indent = needle.get(..indent_len).unwrap_or("");
    line.body
        .strip_prefix(indent)
        .is_some_and(|rest| rest.trim_end_matches([' ', '\t']) == trimmed)
}

/// One line of a replacement, with an explicit ending when the caller wrote one.
struct ReplacementLine<'a> {
    body: &'a str,
    ending: Option<&'a str>,
}

fn replacement_lines(text: &str) -> Vec<ReplacementLine<'_>> {
    let bytes = text.as_bytes();
    let mut lines = Vec::new();
    let mut start = 0_usize;
    while start < text.len() {
        let Some(relative) = text[start..].find('\n') else {
            break;
        };
        let newline = start.saturating_add(relative);
        let (body, ending) = if newline > start && bytes[newline.saturating_sub(1)] == b'\r' {
            (
                text.get(start..newline.saturating_sub(1)).unwrap_or(""),
                "\r\n",
            )
        } else {
            (text.get(start..newline).unwrap_or(""), "\n")
        };
        lines.push(ReplacementLine {
            body,
            ending: Some(ending),
        });
        start = newline.saturating_add(1);
    }
    if start < text.len() || lines.is_empty() {
        lines.push(ReplacementLine {
            body: text.get(start..).unwrap_or(""),
            ending: None,
        });
    }
    lines
}

/// Render replacement text with the matched lines' indentation and endings.
///
/// `reindent_base` is present when the search text was sent without its block's
/// leading indentation: every non-empty replacement line then receives that
/// base, so added lines land at the matched line's column instead of column
/// zero. `None` keeps the caller's own indentation, borrowing each matched
/// line's indent only for replacement lines that carry none.
fn render_fuzzy_replacement(
    lines: &[PatchLine<'_>],
    start_index: usize,
    matched_count: usize,
    new_text: &str,
    include_last_ending: bool,
    reindent_base: Option<&str>,
) -> String {
    let replacement = replacement_lines(new_text);
    let last_matched = lines.get(start_index.saturating_add(matched_count).saturating_sub(1));
    let last_position = replacement.len().saturating_sub(1);
    let mut rendered = String::with_capacity(new_text.len());
    for (index, line) in replacement.iter().enumerate() {
        let matched = if index < matched_count {
            lines.get(start_index.saturating_add(index))
        } else {
            last_matched
        };
        let indent = matched.map_or("", |line| line.indent);
        if !line.body.is_empty() {
            if let Some(base) = reindent_base {
                rendered.push_str(base);
            } else if !line.body.starts_with([' ', '\t']) {
                rendered.push_str(indent);
            }
        }
        rendered.push_str(line.body);
        let Some(ending) = line.ending else {
            continue;
        };
        if index == last_position && !include_last_ending {
            // The original terminator stays in the untouched remainder.
            continue;
        }
        let local = matched.map_or("", |line| line.ending);
        // A whole-line search on an unterminated last line shapes the edit as
        // a whole line, then leaves the file without a final newline as it
        // was. Drop the final terminator instead of inventing one.
        if index == last_position
            && include_last_ending
            && last_matched.is_some_and(|line| line.ending.is_empty())
        {
            continue;
        }
        if ending == "\r\n" {
            rendered.push_str(if local.is_empty() { "\n" } else { "\r\n" });
        } else {
            rendered.push_str(if local.is_empty() { "\n" } else { local });
        }
    }
    rendered
}

/// Splice replacement text over an exact match, keeping the surrounding line's
/// ending when the file uses CRLF.
fn localized_replacement(original: &str, start: usize, _end: usize, new_text: &str) -> String {
    if !new_text.contains('\n') {
        return new_text.to_owned();
    }
    let Some(ending) = local_line_ending(original, start) else {
        return new_text.to_owned();
    };
    if ending == "\n" {
        return new_text.to_owned();
    }
    convert_bare_lfs(new_text, ending)
}

/// Ending of the line containing `start`, looking forward at most one line.
fn local_line_ending(original: &str, start: usize) -> Option<&str> {
    let relative = original.get(start..)?.find('\n')?;
    let newline = start.saturating_add(relative);
    Some(
        if newline > start && original.as_bytes().get(newline.saturating_sub(1)) == Some(&b'\r') {
            "\r\n"
        } else {
            "\n"
        },
    )
}

/// First line ending used by `text`, if it has a line break.
fn first_line_ending(text: &str) -> Option<&'static str> {
    let newline = text.find('\n')?;
    Some(
        if newline > 0 && text.as_bytes().get(newline.saturating_sub(1)) == Some(&b'\r') {
            "\r\n"
        } else {
            "\n"
        },
    )
}

/// Convert bare LFs to `ending`, leaving explicit CRLF pairs and every other
/// byte (including Windows path backslashes) untouched.
fn convert_bare_lfs(text: &str, ending: &str) -> String {
    let mut converted = String::with_capacity(text.len());
    for (index, character) in text.char_indices() {
        if character == '\n'
            && (index == 0 || text.as_bytes().get(index.saturating_sub(1)) != Some(&b'\r'))
        {
            converted.push_str(ending);
        } else {
            converted.push(character);
        }
    }
    converted
}

fn not_found_error_with_hint(
    resolved: &Path,
    old_text: &str,
    original: &str,
    secrets: Option<&SecretScope>,
) -> HermesError {
    let message = format!("search text was not found in {}", resolved.display());
    let hint = crate::file_masks::format_no_match_hint(
        Some(&message),
        0,
        old_text,
        &shown_content(original, resolved, secrets),
        resolved,
        secrets,
    );
    ToolError::Execution(format!("{message}{hint}")).into()
}

/// The file as a read shows it, one shown line per original line.
///
/// The closest-line hint compares the search text with this view. A hidden value
/// is `[REDACTED]` here, so it can neither stretch its line past the similarity
/// threshold nor reach the hint.
fn shown_content(original: &str, resolved: &Path, secrets: Option<&SecretScope>) -> String {
    let lines = original.split('\n').map(str::to_owned).collect::<Vec<_>>();
    let count = lines.len();
    crate::file_masks::ShownLines::new(lines, resolved, original, false, secrets)
        .run(0, count)
        .join("\n")
}

/// Refuse a search that names a mask standing for a hidden value.
///
/// A read shows `[REDACTED]` in place of a credential; copying that line into a
/// patch would otherwise write the placeholder over the value the file still
/// holds. The redacted views are the same ones `read_file` renders, so literal
/// mask text in a file remains editable.
fn hidden_value_refusal(
    search: &str,
    content: &str,
    resolved: &Path,
    spans: Option<&[(usize, usize)]>,
    secrets: Option<&SecretScope>,
) -> Option<HermesError> {
    crate::file_masks::hidden_value_error(search, content, resolved, spans, secrets)
        .map(|message| ToolError::Execution(message).into())
}

/// Search workspace files with a regular expression.
#[derive(Debug, Clone, Copy, Default)]
pub struct SearchFilesTool;

impl SearchFilesTool {
    /// Create a `search_files` tool.
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait::async_trait]
impl Tool for SearchFilesTool {
    fn name(&self) -> &str {
        "search_files"
    }

    fn description(&self) -> &str {
        "Recursively search file contents or relative file paths, skipping .git, target, and node_modules."
    }

    fn toolset(&self) -> &str {
        "filesystem"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Regular expression for content mode, or a glob for files mode."
                },
                "path": {
                    "type": "string",
                    "default": ".",
                    "description": "Workspace-relative file or directory to search."
                },
                "target": {
                    "type": "string",
                    "enum": ["content", "files"],
                    "default": "content",
                    "description": "Search file contents or only matching relative file paths."
                },
                "file_glob": {
                    "type": "string",
                    "description": "Optional bounded glob filter such as '*.rs' or 'src/**/*.ts' (max 256 bytes)."
                },
                "context_lines": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": SEARCH_MAX_CONTEXT_LINES,
                    "default": 0,
                    "description": "Context lines before and after each content hit, clamped to 0-5."
                },
                "case_insensitive": {
                    "type": "boolean",
                    "default": false,
                    "description": "Match content case-insensitively."
                }
            },
            "required": ["pattern"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let pattern = patch_or_query_string(&args, "pattern", "query")?;
        let requested_path = optional_string(&args, "path", ".")?;
        // Apply the same unconditional raw-path gate as the other filesystem
        // tools: verbatim, NT-namespace, device, and control-character
        // spellings are refused before the blocking walk starts.
        check_raw_path(Path::new(&requested_path)).map_err(file_safety_error)?;
        let target = match optional_string(&args, "target", "content")?.as_str() {
            "content" => SearchTarget::Content,
            "files" => SearchTarget::Files,
            other => {
                return Err(ToolError::InvalidArguments(format!(
                    "unknown search target '{other}'; expected content or files"
                ))
                .into());
            }
        };
        let raw_file_glob = optional_string(&args, "file_glob", "")?;
        let file_glob = (!raw_file_glob.trim().is_empty())
            .then(|| GlobPattern::new(&raw_file_glob))
            .transpose()?;
        let context_lines =
            optional_usize(&args, "context_lines", 0)?.min(SEARCH_MAX_CONTEXT_LINES);
        let case_insensitive = optional_bool(&args, "case_insensitive", false)?;
        let spec = SearchSpec::new(target, &pattern, file_glob, context_lines, case_insensitive)?;
        let report_pattern = pattern.clone();
        let report_glob = raw_file_glob;
        let path_policy = ctx.path_policy.clone();
        let hermes_home = ctx.hermes_home.clone();
        let secrets = ctx.secrets.clone();
        let (root, hits, truncated, matched) =
            tokio::task::spawn_blocking(move || -> HermesResult<_> {
                search_files_blocking(&path_policy, &hermes_home, &requested_path, &spec, &secrets)
            })
            .await
            .map_err(|error| {
                HermesError::Tool(format!("search_files worker task failed: {error}"))
            })??;

        Ok(ToolResult {
            output: hits.join("\n"),
            is_error: false,
            metadata: json!({
                "pattern": report_pattern,
                "path": root.display().to_string(),
                "target": match target {
                    SearchTarget::Content => "content",
                    SearchTarget::Files => "files"
                },
                "file_glob": if report_glob.is_empty() { Value::Null } else { Value::String(report_glob) },
                "context_lines": context_lines,
                "case_insensitive": case_insensitive,
                "hits": matched,
                "output_lines": hits.len(),
                "truncated": truncated
            }),
        })
    }
}

/// Which part of the workspace a search inspects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SearchTarget {
    Content,
    Files,
}

/// Immutable search configuration moved into the blocking worker.
struct SearchSpec {
    target: SearchTarget,
    regex: Option<Regex>,
    path_pattern: Option<GlobPattern>,
    file_glob: Option<GlobPattern>,
    context_lines: usize,
    /// Whether the pattern names a carriage return itself, so a CRLF row must
    /// be matched with its `\r` restored.
    cr_fallback: bool,
}

impl SearchSpec {
    fn new(
        target: SearchTarget,
        pattern: &str,
        file_glob: Option<GlobPattern>,
        context_lines: usize,
        case_insensitive: bool,
    ) -> HermesResult<Self> {
        let mut cr_fallback = false;
        let (regex, path_pattern) = match target {
            SearchTarget::Content => {
                if pattern.len() > SEARCH_MAX_PATTERN_BYTES {
                    return Err(ToolError::InvalidArguments(format!(
                        "search regex pattern exceeds the {SEARCH_MAX_PATTERN_BYTES}-byte limit"
                    ))
                    .into());
                }
                let regex = RegexBuilder::new(pattern)
                    .case_insensitive(case_insensitive)
                    .size_limit(SEARCH_REGEX_SIZE_LIMIT)
                    .dfa_size_limit(SEARCH_REGEX_DFA_SIZE_LIMIT)
                    .nest_limit(SEARCH_REGEX_NEST_LIMIT)
                    .build()
                    .map_err(|error| {
                        ToolError::InvalidArguments(format!(
                            "invalid search regex '{pattern}': {error}"
                        ))
                    })?;
                cr_fallback = pattern_may_match_carriage_return(pattern);
                (Some(regex), None)
            }
            SearchTarget::Files => (None, Some(GlobPattern::new(pattern)?)),
        };
        Ok(Self {
            target,
            regex,
            path_pattern,
            file_glob,
            context_lines,
            cr_fallback,
        })
    }
}

/// Whether a search regex names a carriage return itself.
///
/// The default content lane reads lines with their CRLF terminator removed, so
/// end-anchored patterns such as `foo$` match Windows files like LF files. A
/// pattern that names the CR (`bar\r$`, `\x0D`, `\u000D`, `[\r]`) cannot match
/// that view; it is rerun against the row with its `\r` restored, the same
/// rerun upstream performs when ripgrep refuses the pattern under `--crlf`.
fn pattern_may_match_carriage_return(source: &str) -> bool {
    if source.contains('\r') {
        return true;
    }
    let bytes = source.as_bytes();
    let mut index = 0_usize;
    while index < bytes.len() {
        if bytes[index] != b'\\' {
            index = index.saturating_add(1);
            continue;
        }
        let start = index;
        while bytes.get(index) == Some(&b'\\') {
            index = index.saturating_add(1);
        }
        if index.saturating_sub(start).is_multiple_of(2) {
            continue;
        }
        let rest = source.get(index..).unwrap_or_default();
        let lowered = rest.to_ascii_lowercase();
        if lowered.starts_with('r')
            || lowered.starts_with("x0d")
            || lowered.starts_with("u000d")
            || hex_escape_is_carriage_return(&lowered, "x{")
            || hex_escape_is_carriage_return(&lowered, "u{")
        {
            return true;
        }
    }
    false
}

/// Whether a lowered regex escape body such as `x{0d}` names U+000D.
fn hex_escape_is_carriage_return(lowered: &str, prefix: &str) -> bool {
    let Some(rest) = lowered.strip_prefix(prefix) else {
        return false;
    };
    let Some((hex, _)) = rest.split_once('}') else {
        return false;
    };
    !hex.is_empty()
        && hex.len() <= 8
        && u32::from_str_radix(hex, 16).is_ok_and(|value| value == 0x0D)
}

/// Match one prepared search line, restoring the CR of a CRLF row only when
/// the pattern itself names that carriage return.
fn search_line_matches(
    regex: &Regex,
    line: &str,
    crlf_terminated: bool,
    cr_fallback: bool,
) -> bool {
    if regex.is_match(line) {
        return true;
    }
    if !cr_fallback || !crlf_terminated {
        return false;
    }
    let mut with_cr = String::with_capacity(line.len().saturating_add(1));
    with_cr.push_str(line);
    with_cr.push('\r');
    regex.is_match(&with_cr)
}

/// Bounded glob pattern compiled into an anchored regular expression.
struct GlobPattern {
    source: String,
    matcher: Regex,
}

impl GlobPattern {
    fn new(source: &str) -> Result<Self, ToolError> {
        if source.len() > GLOB_MAX_PATTERN_BYTES {
            return Err(ToolError::InvalidArguments(format!(
                "glob pattern exceeds the {GLOB_MAX_PATTERN_BYTES}-byte limit"
            )));
        }
        let normalized = source.replace('\\', "/");
        let matcher = RegexBuilder::new(&glob_to_regex(&normalized))
            .size_limit(SEARCH_REGEX_SIZE_LIMIT)
            .dfa_size_limit(SEARCH_REGEX_DFA_SIZE_LIMIT)
            .nest_limit(SEARCH_REGEX_NEST_LIMIT)
            .build()
            .map_err(|error| {
                ToolError::InvalidArguments(format!("invalid glob pattern '{source}': {error}"))
            })?;
        Ok(Self {
            source: normalized,
            matcher,
        })
    }

    fn matches(&self, relative_path: &str) -> bool {
        let normalized = relative_path.replace('\\', "/");
        if self.source.contains('/') {
            self.matcher.is_match(&normalized)
        } else {
            self.matcher
                .is_match(normalized.rsplit('/').next().unwrap_or(normalized.as_str()))
        }
    }
}

/// Convert a bounded glob to an anchored regex without external crates.
fn glob_to_regex(source: &str) -> String {
    let characters: Vec<char> = source.chars().collect();
    let mut regex = String::from("^");
    let mut literal = String::new();
    let mut index = 0_usize;
    while index < characters.len() {
        match characters[index] {
            '*' if characters.get(index.saturating_add(1)) == Some(&'*') => {
                flush_glob_literal(&mut regex, &mut literal);
                if characters.get(index.saturating_add(2)) == Some(&'/') {
                    regex.push_str("(?:.*/)?");
                    index = index.saturating_add(3);
                } else {
                    regex.push_str(".*");
                    index = index.saturating_add(2);
                }
            }
            '*' => {
                flush_glob_literal(&mut regex, &mut literal);
                regex.push_str("[^/]*");
                index = index.saturating_add(1);
            }
            '?' => {
                flush_glob_literal(&mut regex, &mut literal);
                regex.push_str("[^/]");
                index = index.saturating_add(1);
            }
            character => {
                literal.push(character);
                index = index.saturating_add(1);
            }
        }
    }
    flush_glob_literal(&mut regex, &mut literal);
    regex.push('$');
    regex
}

fn flush_glob_literal(pattern: &mut String, literal: &mut String) {
    if !literal.is_empty() {
        pattern.push_str(&regex::escape(literal.as_str()));
        literal.clear();
    }
}

/// Accumulated hit lines, match count, and bounded output accounting.
#[derive(Default)]
struct SearchResults {
    lines: Vec<String>,
    matched: usize,
    truncated: bool,
    output_bytes: usize,
}

impl SearchResults {
    /// Append one rendered hit/context line while enforcing the output budget.
    fn push_entry(
        &mut self,
        display_path: &Path,
        line_number: usize,
        line: &str,
    ) -> ControlFlow<()> {
        let snippet = if line.len() > SEARCH_MAX_LINE_BYTES {
            self.truncated = true;
            let prefix = redact_cut_prefix(line, SEARCH_MAX_LINE_BYTES, str::to_owned);
            Cow::Owned(format!("{prefix}..."))
        } else {
            Cow::Borrowed(line)
        };
        self.push_snippet(display_path, line_number, &snippet)
    }

    /// Append one already-rendered snippet while enforcing the output budget.
    fn push_snippet(
        &mut self,
        display_path: &Path,
        line_number: usize,
        snippet: &str,
    ) -> ControlFlow<()> {
        let entry = format!("{}:{line_number}:{snippet}", display_path.display());
        let added = entry
            .len()
            .saturating_add(usize::from(!self.lines.is_empty()));
        if self.output_bytes.saturating_add(added) > SEARCH_MAX_OUTPUT_BYTES {
            self.truncated = true;
            return ControlFlow::Break(());
        }
        self.output_bytes = self.output_bytes.saturating_add(added);
        self.lines.push(entry);
        ControlFlow::Continue(())
    }

    fn record_match(&mut self) -> bool {
        self.matched = self.matched.saturating_add(1);
        if self.matched >= SEARCH_MAX_HITS {
            self.truncated = true;
            true
        } else {
            false
        }
    }
}

/// The byte boundary `count` characters before `offset`, never splitting a
/// multibyte character.
fn char_boundary_before(text: &str, offset: usize, count: usize) -> usize {
    let mut boundary = offset.min(text.len());
    let mut remaining = count;
    while remaining > 0 && boundary > 0 {
        boundary -= 1;
        while boundary > 0 && !text.is_char_boundary(boundary) {
            boundary -= 1;
        }
        remaining -= 1;
    }
    boundary
}

/// The byte boundary `count` characters after `offset`, never splitting a
/// multibyte character.
fn char_boundary_after(text: &str, offset: usize, count: usize) -> usize {
    let mut boundary = offset.min(text.len());
    let mut remaining = count;
    while remaining > 0 && boundary < text.len() {
        let Some(character) = text[boundary..].chars().next() else {
            break;
        };
        boundary += character.len_utf8();
        remaining -= 1;
    }
    boundary
}

/// The preview of a long matched line centred on its first match.
///
/// A match far into a long line was previewed by the start of its line, which in
/// a minified bundle or a JSON dump rarely includes the match. The window keeps
/// half the line budget of characters either side of the match start, marks each
/// cut with "...", and leaves a line short enough to show whole untouched.
fn window_long_match(line: &str, regex: &Regex) -> String {
    if line.len() <= SEARCH_MAX_LINE_BYTES {
        return line.to_owned();
    }
    let Some(matched) = regex.find(line) else {
        return line.to_owned();
    };
    let half = SEARCH_MAX_LINE_BYTES.saturating_sub(6) / 2;
    let start = matched.start();
    let window_start = char_boundary_before(line, start, half);
    let before_chars = line[window_start..start].chars().count();
    let kept = (2 * half).saturating_sub(before_chars);
    let window_end = char_boundary_after(line, start, kept);
    let lead = if window_start > 0 { "..." } else { "" };
    let tail = if window_end < line.len() { "..." } else { "" };
    let mut preview =
        String::with_capacity(lead.len() + line.len().min(window_end - window_start) + tail.len());
    preview.push_str(lead);
    preview.push_str(&line[window_start..window_end]);
    preview.push_str(tail);
    preview
}

/// Resolve one visited file's canonical location and confirm it still names
/// the descriptor the walker opened while staying inside the canonical
/// workspace root.
///
/// The file-safety guard denies sensitive locations but does not confine
/// reads to the workspace, so confinement is asserted separately: the
/// canonical location must start with `canonical_root`, which the caller
/// computed from the pinned workspace root once, reduced to its plain drive
/// form. The opened descriptor is then compared against the canonical path
/// through the strongest file identity the platform exposes, so a
/// concurrent rename or hard-link swap cannot make the checks approve one
/// file while the already-open descriptor reads another.
fn resolve_confined_visited_file(
    file: &File,
    candidate: &Path,
    canonical_root: &Path,
) -> Option<PathBuf> {
    let resolved = match std::fs::canonicalize(candidate) {
        Ok(resolved) => strip_windows_verbatim_drive(&resolved),
        Err(error) => {
            tracing::warn!(
                path = %candidate.display(),
                %error,
                "skipping search file whose resolved target cannot be checked"
            );
            return None;
        }
    };
    if !resolved.starts_with(canonical_root) {
        tracing::warn!(
            path = %candidate.display(),
            "skipping search file outside the workspace root"
        );
        return None;
    }
    if !visited_file_identity_matches(file, &resolved) {
        tracing::warn!(
            path = %candidate.display(),
            "skipping search file replaced while walking"
        );
        return None;
    }
    Some(resolved)
}

/// Compare the walker's opened descriptor against the canonical path's
/// freshly opened handle, using the strongest file identity the platform
/// exposes.
///
/// Unix compares device and inode numbers from metadata without reopening
/// the path, so an entry swapped for a FIFO cannot stall the search. Windows
/// compares the operating-system identity of the open descriptor and a
/// freshly opened handle for the canonical path. Any failure to open or
/// identify either side reports a mismatch so the caller skips the file.
fn visited_file_identity_matches(file: &File, resolved: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let Ok(open_meta) = file.metadata() else {
            return false;
        };
        let Ok(path_meta) = std::fs::metadata(resolved) else {
            return false;
        };
        open_meta.is_file()
            && path_meta.is_file()
            && open_meta.dev() == path_meta.dev()
            && open_meta.ino() == path_meta.ino()
    }
    #[cfg(not(unix))]
    {
        let Ok(open_metadata) = file.metadata() else {
            return false;
        };
        if !open_metadata.is_file() {
            return false;
        }
        // Inspect the path without following a final symlink or reparse point,
        // and refuse anything that is not a plain file before opening it. A
        // concurrent swap to a named pipe or device therefore cannot stall
        // this check or open a special file.
        let Ok(path_metadata) = std::fs::symlink_metadata(resolved) else {
            return false;
        };
        if !path_metadata.is_file() {
            return false;
        }
        let Ok(open_identity) = file_identity(file) else {
            return false;
        };
        let Ok(path_handle) = File::open(resolved) else {
            return false;
        };
        let Ok(path_handle_metadata) = path_handle.metadata() else {
            return false;
        };
        if !path_handle_metadata.is_file() {
            return false;
        }
        let Ok(path_identity) = file_identity(&path_handle) else {
            return false;
        };
        open_identity == path_identity
    }
}

/// Search files synchronously while enforcing visit, read, and output bounds.
fn search_files_blocking(
    path_policy: &PathPolicy,
    hermes_home: &HermesHome,
    requested_path: &str,
    spec: &SearchSpec,
    secrets: &SecretScope,
) -> HermesResult<(PathBuf, Vec<String>, bool, usize)> {
    let mut results = SearchResults::default();
    let mut files_scanned: usize = 0;
    let mut bytes_scanned: u64 = 0;
    let workspace_root = normalized_workspace_root(path_policy.root());
    let safety_policy =
        file_safety_policy_for(&workspace_root, hermes_home).map_err(file_safety_error)?;
    // The file-safety guard denies sensitive locations; it does not confine
    // reads to the workspace. Every visited file is additionally checked
    // against this canonical workspace root, resolved once before walking.
    let canonical_workspace_root =
        strip_windows_verbatim_drive(&std::fs::canonicalize(path_policy.root())?);
    let anchored_start = anchor_requested_path(&workspace_root, Path::new(requested_path))
        .map_err(file_safety_error)?;
    if let Err(denial) =
        safety_policy.check_read_path(&strip_windows_verbatim_drive(&anchored_start))
    {
        // The pinned workspace root is the confinement anchor every visited
        // file is checked against. When that root is also a Hermes home, the
        // store guard reports the root itself, and when it overlaps a
        // configured home or Hermes root the guard reports a broad root;
        // every file beneath it is still checked individually, so the
        // workspace root tolerates both denials. A broad root with no normal
        // component (`/`, `C:\`) is a filesystem root and stays refused, as
        // does any narrower start the guard refuses.
        let root_is_workspace = std::fs::canonicalize(&anchored_start).is_ok_and(|resolved| {
            strip_windows_verbatim_drive(&resolved) == canonical_workspace_root
        }) || anchored_start.components().eq(workspace_root.components());
        let root_denial_tolerated = match denial {
            OutboundPathDenial::HermesCredentialStore => true,
            OutboundPathDenial::BroadRoot => anchored_start
                .components()
                .any(|component| matches!(component, Component::Normal(_))),
            _ => false,
        };
        if !root_is_workspace || !root_denial_tolerated {
            return Err(file_safety_error(denial));
        }
    }
    let root = path_policy.walk_files_read(
        Path::new(requested_path),
        is_skipped_directory_name,
        |display_path, file| {
            let candidate = workspace_root.join(display_path);
            files_scanned = files_scanned.saturating_add(1);
            if files_scanned > SEARCH_MAX_FILES {
                results.truncated = true;
                return Ok(ControlFlow::Break(()));
            }
            let plain_candidate = strip_windows_verbatim_drive(&candidate);
            if safety_policy.check_read_path(&plain_candidate).is_err() {
                tracing::warn!(
                    path = %display_path.display(),
                    "skipping search file refused by file-safety guard"
                );
                return Ok(ControlFlow::Continue(()));
            }
            let Some(resolved) =
                resolve_confined_visited_file(&file, &plain_candidate, &canonical_workspace_root)
            else {
                return Ok(ControlFlow::Continue(()));
            };
            if safety_policy.check_read_path(&resolved).is_err() {
                tracing::warn!(
                    path = %display_path.display(),
                    "skipping search file whose resolved target is refused by file-safety guard"
                );
                return Ok(ControlFlow::Continue(()));
            }
            let relative = display_path.to_string_lossy().replace('\\', "/");
            if let Some(glob) = spec.file_glob.as_ref()
                && !glob.matches(&relative)
            {
                return Ok(ControlFlow::Continue(()));
            }
            match spec.target {
                SearchTarget::Files => {
                    let metadata = match file.metadata() {
                        Ok(metadata) => metadata,
                        Err(error) => {
                            tracing::warn!(
                                path = %display_path.display(),
                                %error,
                                "skipping search file with unreadable metadata"
                            );
                            return Ok(ControlFlow::Continue(()));
                        }
                    };
                    if !metadata.is_file() {
                        tracing::warn!(
                            path = %display_path.display(),
                            "skipping search target that is not a regular file"
                        );
                        return Ok(ControlFlow::Continue(()));
                    }
                    if has_multiple_hardlinks(&metadata) {
                        tracing::warn!(
                            path = %display_path.display(),
                            "skipping search file with multiple hard links"
                        );
                        return Ok(ControlFlow::Continue(()));
                    }
                    Ok(search_files_only(&relative, spec, &mut results))
                }
                SearchTarget::Content => {
                    let Some(regex) = spec.regex.as_ref() else {
                        return Err(ToolError::Execution(
                            "content search regex was not initialized".to_owned(),
                        )
                        .into());
                    };
                    Ok(search_content_file(
                        display_path,
                        file,
                        spec,
                        regex,
                        secrets,
                        is_config_like_path(&resolved),
                        &mut bytes_scanned,
                        &mut results,
                    ))
                }
            }
        },
    )?;
    Ok((root, results.lines, results.truncated, results.matched))
}

/// Match only relative paths for `target: "files"` without reading contents.
fn search_files_only(
    relative: &str,
    spec: &SearchSpec,
    results: &mut SearchResults,
) -> ControlFlow<()> {
    let Some(glob) = spec.path_pattern.as_ref() else {
        return ControlFlow::Break(());
    };
    if !glob.matches(relative) {
        return ControlFlow::Continue(());
    }
    let added = relative
        .len()
        .saturating_add(usize::from(!results.lines.is_empty()));
    if results.output_bytes.saturating_add(added) > SEARCH_MAX_OUTPUT_BYTES {
        results.truncated = true;
        return ControlFlow::Break(());
    }
    results.output_bytes = results.output_bytes.saturating_add(added);
    results.lines.push(relative.to_owned());
    if results.record_match() {
        return ControlFlow::Break(());
    }
    ControlFlow::Continue(())
}

/// Search one file's lines and append hits plus optional context lines.
///
/// Context is streamed one line at a time: at most `context_lines` unemitted
/// preceding lines are retained, and following context is drained by a counter,
/// so memory is independent of the file's line count. Every line is redacted
/// before it is matched, rendered, or buffered, so the regex can never be used
/// as an oracle for material the output would redact: configuration-like files
/// also redact generic credential assignments, while every other file keeps
/// source-code identifiers such as `password: String` intact.
#[allow(clippy::too_many_lines, clippy::cognitive_complexity)]
fn search_content_file(
    display_path: &Path,
    file: File,
    spec: &SearchSpec,
    regex: &Regex,
    secrets: &SecretScope,
    config_like: bool,
    bytes_scanned: &mut u64,
    results: &mut SearchResults,
) -> ControlFlow<()> {
    let metadata = match file.metadata() {
        Ok(metadata) => metadata,
        Err(error) => {
            tracing::warn!(
                path = %display_path.display(),
                %error,
                "skipping search file with unreadable metadata"
            );
            return ControlFlow::Continue(());
        }
    };
    if !metadata.is_file() {
        tracing::warn!(
            path = %display_path.display(),
            "skipping search target that is not a regular file"
        );
        return ControlFlow::Continue(());
    }
    if has_multiple_hardlinks(&metadata) {
        tracing::warn!(
            path = %display_path.display(),
            "skipping search file with multiple hard links"
        );
        return ControlFlow::Continue(());
    }
    let mut bytes = Vec::new();
    let remaining = SEARCH_MAX_SCANNED_BYTES.saturating_sub(*bytes_scanned);
    let read_limit = SEARCH_MAX_FILE_BYTES.min(remaining).saturating_add(1);
    let read_result = file.take(read_limit).read_to_end(&mut bytes);
    *bytes_scanned =
        (*bytes_scanned).saturating_add(u64::try_from(bytes.len()).unwrap_or(u64::MAX));
    if *bytes_scanned > SEARCH_MAX_SCANNED_BYTES {
        results.truncated = true;
        return ControlFlow::Break(());
    }
    if let Err(error) = read_result {
        tracing::warn!(
            path = %display_path.display(),
            %error,
            "skipping unreadable search file"
        );
        return ControlFlow::Continue(());
    }
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > SEARCH_MAX_FILE_BYTES {
        tracing::warn!(
            path = %display_path.display(),
            bytes = bytes.len(),
            "skipping search file that grew past size limit"
        );
        return ControlFlow::Continue(());
    }
    let text = String::from_utf8_lossy(&bytes);
    let mut before_context: VecDeque<(usize, String)> = VecDeque::with_capacity(spec.context_lines);
    let mut after_remaining = 0_usize;
    let mut emitted_through: Option<usize> = None;
    let mut hit_limit_reached = false;
    let mut private_key_block = PrivateKeyBlock::default();
    for (index, segment) in split_search_lines(text.as_ref()).enumerate() {
        if hit_limit_reached && after_remaining == 0 {
            break;
        }
        let line = segment.text;
        let private_key_line =
            private_key_block.observe_line(line.as_bytes(), segment.ends_physical_line);
        if private_key_line {
            if after_remaining > 0 {
                after_remaining = after_remaining.saturating_sub(1);
            }
            continue;
        }
        // Redact before matching, rendering, or truncating the snippet, so the
        // regex can never be used as an oracle for material the output would
        // redact, a partially truncated secret can never survive, and buffered
        // context carries the same safe text as a direct hit.
        let prepared: String = if config_like {
            Redactor::redact_text(line, Some(secrets))
        } else {
            Redactor::redact_file_content(line, Some(secrets))
        };
        if hit_limit_reached {
            if emit_search_line(
                results,
                display_path,
                index,
                prepared.as_str(),
                &mut emitted_through,
            )
            .is_break()
            {
                return ControlFlow::Break(());
            }
            after_remaining = after_remaining.saturating_sub(1);
            continue;
        }
        if search_line_matches(
            regex,
            prepared.as_str(),
            segment.crlf_terminated,
            spec.cr_fallback,
        ) {
            let hit_limit = results.record_match();
            if emit_search_match(
                results,
                display_path,
                index,
                prepared.as_str(),
                regex,
                &before_context,
                &mut emitted_through,
            )
            .is_break()
            {
                return ControlFlow::Break(());
            }
            after_remaining = spec.context_lines;
            if hit_limit {
                if after_remaining == 0 {
                    return ControlFlow::Break(());
                }
                hit_limit_reached = true;
                continue;
            }
        } else if after_remaining > 0 {
            if emit_search_line(
                results,
                display_path,
                index,
                prepared.as_str(),
                &mut emitted_through,
            )
            .is_break()
            {
                return ControlFlow::Break(());
            }
            after_remaining = after_remaining.saturating_sub(1);
        }
        if spec.context_lines > 0 {
            if before_context.len() >= spec.context_lines {
                before_context.pop_front();
            }
            before_context.push_back((index, prepared));
        }
    }
    if hit_limit_reached {
        ControlFlow::Break(())
    } else {
        ControlFlow::Continue(())
    }
}

/// Append one hit plus any buffered preceding context, skipping duplicates.
///
/// The hit row is centred on its first match when the line is long; the
/// preceding context rows keep their head preview because they hold no match.
fn emit_search_match(
    results: &mut SearchResults,
    display_path: &Path,
    line_index: usize,
    line: &str,
    regex: &Regex,
    before_context: &VecDeque<(usize, String)>,
    emitted_through: &mut Option<usize>,
) -> ControlFlow<()> {
    for (context_index, context) in before_context {
        if emit_search_line(
            results,
            display_path,
            *context_index,
            context.as_str(),
            emitted_through,
        )
        .is_break()
        {
            return ControlFlow::Break(());
        }
    }
    emit_search_match_line(
        results,
        display_path,
        line_index,
        line,
        regex,
        emitted_through,
    )
}

/// Append one hit row, centring a long line's preview on its first match.
fn emit_search_match_line(
    results: &mut SearchResults,
    display_path: &Path,
    line_index: usize,
    line: &str,
    regex: &Regex,
    emitted_through: &mut Option<usize>,
) -> ControlFlow<()> {
    if emitted_through.is_some_and(|last| line_index <= last) {
        return ControlFlow::Continue(());
    }
    let snippet = if line.len() > SEARCH_MAX_LINE_BYTES {
        results.truncated = true;
        window_long_match(line, regex)
    } else {
        line.to_owned()
    };
    let flow = results.push_snippet(display_path, line_index.saturating_add(1), &snippet);
    if flow.is_continue() {
        *emitted_through = Some(line_index);
    }
    flow
}

/// Append one search line unless it was already emitted as earlier context.
fn emit_search_line(
    results: &mut SearchResults,
    display_path: &Path,
    line_index: usize,
    line: &str,
    emitted_through: &mut Option<usize>,
) -> ControlFlow<()> {
    if emitted_through.is_some_and(|last| line_index <= last) {
        return ControlFlow::Continue(());
    }
    let flow = results.push_entry(display_path, line_index.saturating_add(1), line);
    if flow.is_continue() {
        *emitted_through = Some(line_index);
    }
    flow
}

/// Extract the required string field `key`.
fn required_string(args: &Value, key: &str) -> Result<String, ToolError> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| ToolError::InvalidArguments(format!("'{key}' must be a string")))
}

/// Extract an optional string field, falling back to `default`.
fn optional_string(args: &Value, key: &str, default: &str) -> Result<String, ToolError> {
    match args.get(key) {
        None => Ok(default.to_owned()),
        Some(value) => value
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| ToolError::InvalidArguments(format!("'{key}' must be a string"))),
    }
}

/// Extract an optional non-negative integer field.
fn optional_usize(args: &Value, key: &str, default: usize) -> Result<usize, ToolError> {
    if args.get(key).is_none_or(Value::is_null) {
        return Ok(default);
    }
    let raw = args.get(key).and_then(Value::as_u64).ok_or_else(|| {
        ToolError::InvalidArguments(format!("'{key}' must be a non-negative integer"))
    })?;
    usize::try_from(raw)
        .map_err(|_| ToolError::InvalidArguments(format!("'{key}' is too large for this platform")))
}

/// Extract an optional signed integer field, falling back to `default`.
fn optional_i64(args: &Value, key: &str, default: i64) -> Result<i64, ToolError> {
    if args.get(key).is_none_or(Value::is_null) {
        return Ok(default);
    }
    args.get(key)
        .and_then(Value::as_i64)
        .ok_or_else(|| ToolError::InvalidArguments(format!("'{key}' must be an integer")))
}

/// Extract an optional boolean field, falling back to `default`.
fn optional_bool(args: &Value, key: &str, default: bool) -> Result<bool, ToolError> {
    if args.get(key).is_none_or(Value::is_null) {
        return Ok(default);
    }
    args.get(key)
        .and_then(Value::as_bool)
        .ok_or_else(|| ToolError::InvalidArguments(format!("'{key}' must be a boolean")))
}

/// Extract patch search/replacement text, accepting the legacy field aliases
/// `old_string`/`new_string` and `search`/`replace`.
fn patch_pair(args: &Value) -> Result<(String, String), ToolError> {
    for (old_key, new_key) in [
        ("old_text", "new_text"),
        ("old_string", "new_string"),
        ("search", "replace"),
    ] {
        if args.get(old_key).is_some() || args.get(new_key).is_some() {
            return Ok((
                required_string(args, old_key)?,
                required_string(args, new_key)?,
            ));
        }
    }
    Err(ToolError::InvalidArguments(
        "patch requires 'old_text' and 'new_text'".to_owned(),
    ))
}

/// Read a required string under `key` or its alias `alias`.
fn patch_or_query_string(args: &Value, key: &str, alias: &str) -> Result<String, ToolError> {
    if args.get(key).is_some() {
        required_string(args, key)
    } else {
        required_string(args, alias)
    }
}

/// Return `true` for directory names excluded from recursive searches.
fn is_skipped_directory_name(name: &OsStr) -> bool {
    [".git", "target", "node_modules"]
        .iter()
        .any(|expected| component_matches_name(name, expected))
}

/// Clip `value` to at most `max_len` bytes without splitting a UTF-8 code point.
fn truncate_to_char_boundary(value: &str, max_len: usize) -> &str {
    if value.len() <= max_len {
        return value;
    }
    let mut end = max_len;
    while end > 0 && !value.is_char_boundary(end) {
        end -= 1;
    }
    &value[..end]
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::ffi::OsStr;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use hermes_core::{HermesHome, SecretScope, SessionId};
    use hermes_skills::SkillManager;
    use hermes_storage::StateStore;
    use hermes_terminal::{LocalTerminal, TerminalBackend};
    use tempfile::TempDir;

    use super::*;

    fn context(root: &Path) -> ToolContext {
        let home = HermesHome::new(root, "default").unwrap();
        context_with_home(root, home)
    }

    fn context_with_home(root: &Path, home: HermesHome) -> ToolContext {
        let terminal: Arc<dyn TerminalBackend> = Arc::new(LocalTerminal::new(root.to_path_buf()));
        ToolContext {
            call_id: None,
            cancel_rx: None,
            workspace_root: root.to_path_buf(),
            path_policy: hermes_security::PathPolicy::new(root).unwrap(),
            approval: hermes_security::ApprovalEngine::new(hermes_core::ApprovalConfig {
                mode: hermes_core::ApprovalMode::Yolo,
                ..hermes_core::ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(StateStore::open_in_memory().unwrap()),
            skills: Arc::new(SkillManager::new(&home, Vec::new())),
            hermes_home: home,
            terminal,
            bg_processes: Arc::new(hermes_terminal::BackgroundProcessRegistry::new(
                root.to_path_buf(),
            )),
            session_id: SessionId::generate(),
            secrets: Arc::new(hermes_core::SecretScope::default()),
            delegation_depth: 0,
            max_delegation_depth: 2,
            subagent_runner: None,
            secret_prompt_run: hermes_skills::SecretPromptRun::default(),
            secret_capture: None,
        }
    }

    fn context_with_secret(root: &Path, key: &str, value: &str) -> ToolContext {
        let mut ctx = context(root);
        let mut secrets = SecretScope::in_memory();
        secrets.set(key, value).unwrap();
        ctx.secrets = Arc::new(secrets);
        ctx
    }

    #[test]
    fn ambiguous_matches_and_no_match_hints_redact_file_values() {
        let secret = format!("sk-{}", "Wave68SyntheticSecret".repeat(2));
        let ambiguous = format!("token = {secret}\nother = 1\ntoken = {secret}\n");
        let error = patch_contents_with_secrets(
            Path::new("settings.toml"),
            ambiguous.as_bytes(),
            &secret,
            "replacement",
            false,
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("Matches:"), "{error}");
        assert!(error.contains("token = [REDACTED"), "{error}");
        assert!(!error.contains(&secret), "{error}");

        let missed = patch_contents_with_secrets(
            Path::new("settings.toml"),
            ambiguous.as_bytes(),
            "token = another-value",
            "replacement",
            false,
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(missed.contains("Did you mean"), "{missed}");
        assert!(missed.contains("token = [REDACTED"), "{missed}");
        assert!(!missed.contains(&secret), "{missed}");
    }

    #[test]
    fn anchored_paths_strip_windows_verbatim_workspace_roots() {
        let anchored = anchor_requested_path(
            Path::new(r"\\?\C:\Users\runner\workspace"),
            Path::new("note.txt"),
        )
        .unwrap();
        // `Path::join` uses the host separator, so compare the rendered form.
        assert_eq!(
            anchored.to_string_lossy().replace('\\', "/"),
            "C:/Users/runner/workspace/note.txt"
        );

        let plain_root = Path::new("/tmp/workspace");
        assert_eq!(
            anchor_requested_path(plain_root, Path::new("note.txt")).unwrap(),
            plain_root.join("note.txt")
        );
    }

    #[test]
    fn anchored_paths_still_reject_user_supplied_verbatim_paths() {
        for (root, requested) in [
            (
                Path::new(r"\\?\C:\Users\runner\workspace"),
                Path::new(r"\\?\C:\secret.txt"),
            ),
            (Path::new("."), Path::new(r"\\.\PhysicalDrive0")),
            (Path::new("."), Path::new(r"\??\C:\secret.txt")),
        ] {
            assert_eq!(
                anchor_requested_path(root, requested),
                Err(OutboundPathDenial::InvalidPath),
                "{}",
                requested.display()
            );
        }
    }

    #[tokio::test]
    async fn every_filesystem_tool_rejects_user_supplied_verbatim_paths() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let verbatim = r"\\?\C:\secret.txt";
        let errors = [
            ReadFileTool::new()
                .execute(json!({"path": verbatim}), &ctx)
                .await
                .unwrap_err(),
            WriteFileTool::new()
                .execute(json!({"path": verbatim, "content": "payload"}), &ctx)
                .await
                .unwrap_err(),
            PatchFileTool::new()
                .execute(
                    json!({"path": verbatim, "old_text": "a", "new_text": "b"}),
                    &ctx,
                )
                .await
                .unwrap_err(),
            SearchFilesTool::new()
                .execute(json!({"pattern": "needle", "path": verbatim}), &ctx)
                .await
                .unwrap_err(),
        ];
        for error in errors {
            assert!(matches!(&error, HermesError::Security(_)), "{error:?}");
        }
        assert!(!directory.path().join("secret.txt").exists());
    }

    #[tokio::test]
    async fn write_file_refuses_newly_introduced_redacted_placeholders() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let target = directory.path().join("out.txt");

        let error = WriteFileTool::new()
            .execute(
                json!({"path": "out.txt", "content": "api_key=[REDACTED]\n"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(&error, HermesError::Validation(message) if message.contains("[REDACTED]")),
            "{error}"
        );
        assert!(!target.exists());

        std::fs::write(&target, "keep [REDACTED]\n").unwrap();
        let error = WriteFileTool::new()
            .execute(
                json!({"path": "out.txt", "content": "keep [REDACTED] and [REDACTED]\n"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(&error, HermesError::Validation(_)), "{error}");
        assert_eq!(
            std::fs::read_to_string(&target).unwrap(),
            "keep [REDACTED]\n"
        );

        WriteFileTool::new()
            .execute(
                json!({"path": "out.txt", "content": "keep [REDACTED]\n"}),
                &ctx,
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn patch_file_refuses_newly_introduced_redacted_placeholders() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let target = directory.path().join("out.txt");
        std::fs::write(&target, "api_key=placeholder\n").unwrap();

        let error = PatchFileTool::new()
            .execute(
                json!({"path": "out.txt", "old_text": "placeholder", "new_text": "[REDACTED]"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(&error, HermesError::Validation(message) if message.contains("[REDACTED]")),
            "{error}"
        );
        assert_eq!(
            std::fs::read_to_string(&target).unwrap(),
            "api_key=placeholder\n"
        );
    }

    #[tokio::test]
    async fn write_file_and_patch_refuse_a_read_only_target_without_touching_it() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let target = directory.path().join("locked.txt");
        std::fs::write(&target, "original\n").unwrap();
        let mut permissions = std::fs::metadata(&target).unwrap().permissions();
        permissions.set_readonly(true);
        std::fs::set_permissions(&target, permissions).unwrap();

        let write_error = WriteFileTool::new()
            .execute(json!({"path": "locked.txt", "content": "changed\n"}), &ctx)
            .await
            .unwrap_err();
        assert!(
            matches!(&write_error, HermesError::Security(message) if message.contains("read-only")),
            "{write_error}"
        );
        let patch_error = PatchFileTool::new()
            .execute(
                json!({"path": "locked.txt", "old_text": "original", "new_text": "changed"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(&patch_error, HermesError::Security(message) if message.contains("read-only")),
            "{patch_error}"
        );
        assert_eq!(
            std::fs::read_to_string(&target).unwrap(),
            "original\n",
            "the read-only target must stay untouched"
        );
    }

    #[tokio::test]
    async fn search_files_truncates_long_lines_on_utf8_boundaries() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let mut line = String::from("needle ");
        while line.len() < SEARCH_MAX_LINE_BYTES - 1 {
            line.push('a');
        }
        line.push('é');
        while line.len() < 10_000 {
            line.push('b');
        }
        assert_eq!(line.len(), 10_000);
        std::fs::write(directory.path().join("long.txt"), line).unwrap();

        let result = SearchFilesTool::new()
            .execute(json!({"pattern": "needle"}), &ctx)
            .await
            .unwrap();

        let prefix = "long.txt:1:";
        assert_eq!(result.metadata["hits"], 1);
        assert_eq!(result.metadata["truncated"], true);
        assert!(result.output.starts_with(prefix));
        assert!(result.output.ends_with("..."));
        assert!(result.output.len() >= SEARCH_MAX_LINE_BYTES);
        assert!(result.output.len() <= SEARCH_MAX_LINE_BYTES + prefix.len() + 3);
    }

    #[tokio::test]
    async fn search_files_centres_a_long_line_preview_on_the_match() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let mut line = String::new();
        line.push_str(&"x".repeat(SEARCH_MAX_LINE_BYTES * 2));
        line.push_str("needle");
        line.push_str(&"y".repeat(SEARCH_MAX_LINE_BYTES * 2));
        std::fs::write(directory.path().join("long.txt"), line).unwrap();

        let result = SearchFilesTool::new()
            .execute(json!({"pattern": "needle"}), &ctx)
            .await
            .unwrap();

        assert_eq!(result.metadata["hits"], 1);
        assert!(
            result.output.starts_with("long.txt:1:..."),
            "{}",
            result.output
        );
        assert!(result.output.contains("needle"), "{}", result.output);
        assert!(result.output.ends_with("..."), "{}", result.output);
        assert!(
            result.output.len() <= SEARCH_MAX_LINE_BYTES + "long.txt:1:".len() + 6,
            "{}",
            result.output
        );
    }

    #[tokio::test]
    async fn search_files_keeps_context_rows_as_head_previews() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let context_line = "z".repeat(SEARCH_MAX_LINE_BYTES * 2);
        let content = format!("{context_line}\nneedle\n");
        std::fs::write(directory.path().join("long.txt"), content).unwrap();

        let result = SearchFilesTool::new()
            .execute(json!({"pattern": "needle", "context_lines": 1}), &ctx)
            .await
            .unwrap();

        assert_eq!(result.metadata["hits"], 1);
        let lines: Vec<&str> = result.output.split('\n').collect();
        assert_eq!(lines.len(), 2, "{}", result.output);
        // The context row keeps its head preview: it starts with the line's first
        // characters and ends in "...", never a window around a match it does not hold.
        assert!(lines[0].starts_with("long.txt:1:zzzz"), "{}", lines[0]);
        assert!(lines[0].ends_with("..."), "{}", lines[0]);
        assert!(!lines[0].contains("needle"), "{}", lines[0]);
        assert_eq!(lines[1], "long.txt:2:needle");
    }

    #[tokio::test]
    async fn search_files_windows_a_long_match_even_when_context_is_requested() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let mut line = String::new();
        line.push_str(&"x".repeat(SEARCH_MAX_LINE_BYTES * 2));
        line.push_str("needle");
        line.push_str(&"y".repeat(SEARCH_MAX_LINE_BYTES * 2));
        let content = format!("before\n{line}\nafter\n");
        std::fs::write(directory.path().join("long.txt"), content).unwrap();

        let result = SearchFilesTool::new()
            .execute(json!({"pattern": "needle", "context_lines": 1}), &ctx)
            .await
            .unwrap();

        assert_eq!(result.metadata["hits"], 1);
        let lines: Vec<&str> = result.output.split('\n').collect();
        assert_eq!(lines.len(), 3, "{}", result.output);
        assert_eq!(lines[0], "long.txt:1:before");
        assert!(lines[1].starts_with("long.txt:2:..."), "{}", lines[1]);
        assert!(lines[1].contains("needle"), "{}", lines[1]);
        assert_eq!(lines[2], "long.txt:3:after");
    }

    #[tokio::test]
    async fn search_files_bounds_total_output_bytes() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let line = format!("needle {}", "x".repeat(1_993));
        assert_eq!(line.len(), 2_000);
        for index in 0..60 {
            std::fs::write(
                directory.path().join(format!("match-{index:02}.txt")),
                &line,
            )
            .unwrap();
        }

        let result = SearchFilesTool::new()
            .execute(json!({"pattern": "needle"}), &ctx)
            .await
            .unwrap();

        assert_eq!(result.metadata["truncated"], true);
        assert!(result.output.len() <= SEARCH_MAX_OUTPUT_BYTES);
    }

    #[tokio::test]
    async fn read_file_pages_past_64_kib_and_reports_total_lines_and_next_offset() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let mut content = String::new();
        for index in 1..=3_000 {
            use std::fmt::Write as _;
            let _ = writeln!(content, "line-{index:04}-abcdefghijklmnop");
        }
        assert!(content.len() > 64 * 1024);
        std::fs::write(directory.path().join("large.txt"), content).unwrap();

        let result = ReadFileTool::new()
            .execute(
                json!({"path": "large.txt", "offset": 2_500, "limit": 10}),
                &ctx,
            )
            .await
            .unwrap();
        let expected = (2_500..=2_509)
            .map(|line| format!("{line}\tline-{line:04}-abcdefghijklmnop"))
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(result.output, expected);
        assert_eq!(result.metadata["lines_returned"], 10);
        assert_eq!(result.metadata["total_lines"], 3_000);
        assert_eq!(result.metadata["next_offset"], 2_510);

        let last_page = ReadFileTool::new()
            .execute(
                json!({"path": "large.txt", "offset": 2_995, "limit": 10}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(last_page.metadata["lines_returned"], 6);
        assert_eq!(last_page.metadata["total_lines"], 3_000);
        assert!(last_page.metadata["next_offset"].is_null());
    }

    #[tokio::test]
    async fn negative_offset_reads_trailing_lines_of_short_and_unterminated_logs() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let tool = ReadFileTool::new();

        std::fs::write(
            directory.path().join("appending.log"),
            "one\ntwo\nthree\nfour\nfive\n",
        )
        .unwrap();
        let tail = tool
            .execute(
                json!({"path": "appending.log", "offset": -2, "limit": 10}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(tail.output, "4\tfour\n5\tfive");
        assert_eq!(tail.metadata["offset"], 4);
        assert_eq!(tail.metadata["limit"], 2);
        assert_eq!(tail.metadata["lines_returned"], 2);
        assert_eq!(tail.metadata["total_lines"], 5);
        assert!(tail.metadata["next_offset"].is_null());

        std::fs::write(directory.path().join("short.log"), "first\nsecond\n").unwrap();
        let short = tool
            .execute(
                json!({"path": "short.log", "offset": -5, "limit": 10}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(short.output, "1\tfirst\n2\tsecond");
        assert_eq!(short.metadata["offset"], 1);
        assert_eq!(short.metadata["limit"], 5);
        assert_eq!(short.metadata["total_lines"], 2);

        std::fs::write(directory.path().join("open.log"), "alpha\nbeta").unwrap();
        let open = tool
            .execute(json!({"path": "open.log", "offset": -1}), &ctx)
            .await
            .unwrap();
        assert_eq!(open.output, "2\tbeta");
        assert_eq!(open.metadata["offset"], 2);
        assert_eq!(open.metadata["total_lines"], 2);

        let mut file = File::open(directory.path().join("open.log")).unwrap();
        assert_eq!(count_file_lines(&mut file).unwrap(), (2, false));
    }

    #[test]
    fn count_file_lines_stops_at_the_scan_bound() {
        let directory = TempDir::new().unwrap();
        // A file that ends exactly at the window is still counted in full:
        // its single unterminated line is one line.
        let exact = directory.path().join("exact.log");
        let sparse = std::fs::File::create(&exact).unwrap();
        sparse
            .set_len(u64::try_from(MAX_READ_SCAN_BYTES).unwrap())
            .unwrap();
        drop(sparse);
        let mut file = std::fs::File::open(&exact).unwrap();
        assert_eq!(count_file_lines(&mut file).unwrap(), (1, false));

        // One byte past the window stops counting there and reports the
        // count as a lower bound of the file's real line count.
        let over = directory.path().join("over.log");
        let sparse = std::fs::File::create(&over).unwrap();
        sparse
            .set_len(u64::try_from(MAX_READ_SCAN_BYTES).unwrap() + 1)
            .unwrap();
        drop(sparse);
        let mut file = std::fs::File::open(&over).unwrap();
        assert_eq!(count_file_lines(&mut file).unwrap(), (0, true));

        let dense = directory.path().join("dense.log");
        std::fs::write(&dense, b"x\n".repeat(9)).unwrap();
        let mut file = std::fs::File::open(&dense).unwrap();
        assert_eq!(count_file_lines(&mut file).unwrap(), (9, false));
    }

    #[test]
    fn tail_start_tracks_short_logs_and_appends_within_one_window() {
        assert_eq!(tail_start_offset(5, 2), 4);
        assert_eq!(tail_start_offset(6, 2), 5);
        assert_eq!(tail_start_offset(2, 5), 1);
        assert_eq!(tail_start_offset(0, 3), 1);
        assert_eq!(tail_request(-4, 10).unwrap(), (Some(4), 4));
        assert_eq!(tail_request(-4, 2).unwrap(), (Some(4), 2));
        assert_eq!(tail_request(3, 10).unwrap(), (None, 10));
    }

    #[test]
    fn leading_dense_chunks_are_counted_in_bulk_without_walking_lines() {
        // 2048 two-byte lines delivered in 512-byte fills: a page at line 1537
        // bulk-counts the five leading chunks (256 lines each), stopping at
        // the chunk that holds the page start.
        let data = b"x\n".repeat(2_048);
        let mut reader = BufReader::with_capacity(512, std::io::Cursor::new(&data));
        let mut total_lines = 0;
        let mut bytes_scanned = 0;
        skip_dense_chunks_before_page(&mut reader, 1_537, &mut total_lines, &mut bytes_scanned)
            .unwrap();
        assert_eq!((total_lines, bytes_scanned), (1_280, 2_560));

        // The per-line walk resumes exactly on a line boundary and still
        // reaches the file's end.
        let mut line = Vec::new();
        let mut walked = 0;
        loop {
            let read =
                read_line_bounded(&mut reader, &mut line, MAX_READ_LINE_BYTES, usize::MAX).unwrap();
            if read.status == LineStatus::Eof {
                break;
            }
            assert_eq!(read.status, LineStatus::Complete);
            assert_eq!(line_text(&line), "x");
            walked += 1;
        }
        assert_eq!(walked, 2_048 - 1_280);

        // A head page never enters the bulk path.
        let mut reader = BufReader::with_capacity(512, std::io::Cursor::new(&data));
        let mut total_lines = 0;
        let mut bytes_scanned = 0;
        skip_dense_chunks_before_page(&mut reader, 1, &mut total_lines, &mut bytes_scanned)
            .unwrap();
        assert_eq!((total_lines, bytes_scanned), (0, 0));
    }

    #[test]
    fn sparse_chunks_stay_on_the_per_line_walk() {
        // The density probe reads no newline in its window, so nothing is
        // consumed in bulk: long records keep the cheaper per-line walk.
        let mut data = Vec::new();
        for _ in 0..8 {
            data.extend(std::iter::repeat_n(b'a', 8_191));
            data.push(b'\n');
        }
        data.extend_from_slice(b"answer");
        let mut reader = BufReader::with_capacity(4_096, std::io::Cursor::new(&data));
        let mut total_lines = 0;
        let mut bytes_scanned = 0;
        skip_dense_chunks_before_page(&mut reader, 9, &mut total_lines, &mut bytes_scanned)
            .unwrap();
        assert_eq!((total_lines, bytes_scanned), (0, 0));
    }

    #[test]
    fn a_skip_that_consumes_the_files_tail_counts_its_final_line() {
        // The whole dense file is before the page and ends unterminated: the
        // bulk count must still report the final line the walk can no longer
        // read.
        let mut data = b"x\n".repeat(100);
        data.extend_from_slice(b"tail");
        let mut reader = BufReader::with_capacity(4_096, std::io::Cursor::new(&data));
        let mut total_lines = 0;
        let mut bytes_scanned = 0;
        skip_dense_chunks_before_page(&mut reader, 500, &mut total_lines, &mut bytes_scanned)
            .unwrap();
        assert_eq!((total_lines, bytes_scanned), (101, 204));
    }

    #[test]
    fn the_scan_bound_still_caps_a_bulk_count() {
        // Only the bytes left under the scan bound may be counted in bulk; the
        // per-line loop then reports the page scan-truncated from there.
        let data = b"x\n".repeat(600);
        let mut reader = BufReader::with_capacity(1_024, std::io::Cursor::new(&data));
        let mut total_lines = 0;
        let mut bytes_scanned = MAX_READ_SCAN_BYTES - 512;
        skip_dense_chunks_before_page(&mut reader, 10_000, &mut total_lines, &mut bytes_scanned)
            .unwrap();
        assert_eq!(bytes_scanned, MAX_READ_SCAN_BYTES);
        assert_eq!(total_lines, 256);

        // A final unterminated line that ends exactly at the bound is still
        // counted, as the per-line walk would count it.
        let mut data = b"x\n".repeat(300);
        data.extend_from_slice(b"tail");
        let mut reader = BufReader::with_capacity(4_096, std::io::Cursor::new(&data));
        let mut total_lines = 0;
        let mut bytes_scanned = MAX_READ_SCAN_BYTES - 604;
        skip_dense_chunks_before_page(&mut reader, 10_000, &mut total_lines, &mut bytes_scanned)
            .unwrap();
        assert_eq!(bytes_scanned, MAX_READ_SCAN_BYTES);
        assert_eq!(total_lines, 301);
    }

    /// Independent line-addressed oracle over short lines: the exact page the
    /// per-line contract prints, plus the counts and next offset.
    struct ReferencePage {
        output: String,
        lines_returned: usize,
        total_lines: usize,
        next_offset: Option<usize>,
        truncated: bool,
    }

    fn reference_page(content: &[u8], offset: usize, limit: usize) -> ReferencePage {
        let mut lines: Vec<&[u8]> = Vec::new();
        let mut start = 0;
        for (index, byte) in content.iter().enumerate() {
            if *byte == b'\n' {
                lines.push(&content[start..index]);
                start = index + 1;
            }
        }
        if start < content.len() {
            lines.push(&content[start..]);
        }
        let total = lines.len();
        let mut output = String::new();
        let mut lines_returned = 0;
        let mut collected_end = offset.saturating_sub(1);
        for number in offset..=offset.saturating_add(limit).saturating_sub(1) {
            if number <= total {
                let rendered = format!("{number}\t{}", String::from_utf8_lossy(lines[number - 1]));
                if !output.is_empty() {
                    output.push('\n');
                }
                output.push_str(&rendered);
                lines_returned += 1;
                collected_end = number;
            }
        }
        ReferencePage {
            output,
            lines_returned,
            total_lines: total,
            next_offset: (total > collected_end).then_some(collected_end + 1),
            truncated: total > collected_end,
        }
    }

    async fn assert_tool_page_matches_reference(
        ctx: &ToolContext,
        file_name: &str,
        content: &[u8],
        offset: usize,
        limit: usize,
    ) {
        let result = ReadFileTool::new()
            .execute(
                json!({"path": file_name, "offset": offset, "limit": limit}),
                ctx,
            )
            .await
            .unwrap();
        let reference = reference_page(content, offset, limit);
        assert_eq!(
            result.output, reference.output,
            "output at offset {offset} limit {limit}"
        );
        assert_eq!(
            result.metadata["lines_returned"],
            json!(reference.lines_returned),
            "lines_returned at offset {offset} limit {limit}"
        );
        assert_eq!(
            result.metadata["total_lines"],
            json!(reference.total_lines),
            "total_lines at offset {offset} limit {limit}"
        );
        assert_eq!(
            result.metadata["next_offset"],
            json!(reference.next_offset),
            "next_offset at offset {offset} limit {limit}"
        );
        assert_eq!(
            result.metadata["truncated"],
            json!(reference.truncated),
            "truncated at offset {offset} limit {limit}"
        );
    }

    #[tokio::test]
    async fn deep_pages_in_dense_files_match_the_line_addressed_reference() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        // 3 MiB of two-byte lines plus an unterminated tail: a deep page
        // bulk-counts the whole chunks before it and must still page, count,
        // and page on exactly as walking every line would.
        let mut short = b"x\n".repeat(3 * READ_SKIP_CHUNK_BYTES / 2);
        short.extend_from_slice(b"tail");
        std::fs::write(directory.path().join("short.txt"), &short).unwrap();

        let edge = READ_SKIP_CHUNK_BYTES / 2; // lines per one-byte-pair chunk
        let total = 3 * edge + 1;
        for offset in [
            1,
            2,
            edge - 1,
            edge,
            edge + 1,
            edge + 2,
            2 * edge - 1,
            2 * edge,
            2 * edge + 1,
            edge + 7,
            3 * edge,
            total,
            total + 1,
            5_000_000,
        ] {
            for limit in [1, 3, 10] {
                assert_tool_page_matches_reference(&ctx, "short.txt", &short, offset, limit).await;
            }
        }
    }

    #[tokio::test]
    async fn a_line_straddling_a_chunk_edge_keeps_whole_pages_exact() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        // Empty lines fill the first chunk so the short line "abc" straddles
        // the chunk edge with its newline on the far side. A page at or before
        // that line must not skip the chunk; a page after it may, and the
        // straddled line's content is then simply never printed.
        let mut straddled = vec![b'\n'; READ_SKIP_CHUNK_BYTES - 3];
        straddled.extend_from_slice(b"abc\n");
        straddled.extend_from_slice(b"\n\n\n\n\n\n\n\n\n");
        straddled.push(b'z');
        std::fs::write(directory.path().join("straddled.txt"), &straddled).unwrap();

        let edge = READ_SKIP_CHUNK_BYTES - 3; // empty lines before "abc"
        for offset in [
            edge - 1,
            edge,
            edge + 1,
            edge + 2,
            edge + 3,
            edge + 7,
            edge + 10,
            edge + 11,
            edge + 12,
            edge + 100,
        ] {
            for limit in [1, 3] {
                assert_tool_page_matches_reference(
                    &ctx,
                    "straddled.txt",
                    &straddled,
                    offset,
                    limit,
                )
                .await;
            }
        }
    }

    #[tokio::test]
    async fn sparse_records_still_page_exactly_without_a_bulk_count() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        // 8 KiB records defeat the density probe, so a deep page walks every
        // line; the page and the counts must be unchanged.
        let mut sparse = Vec::new();
        for _ in 0..256 {
            sparse.extend(std::iter::repeat_n(b'a', 8_191));
            sparse.push(b'\n');
        }
        sparse.extend_from_slice(b"answer");
        std::fs::write(directory.path().join("sparse.txt"), &sparse).unwrap();

        let result = ReadFileTool::new()
            .execute(
                json!({"path": "sparse.txt", "offset": 257, "limit": 1}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(result.output, "257\tanswer");
        assert_eq!(result.metadata["total_lines"], 257);
        assert!(result.metadata["next_offset"].is_null());

        for offset in [1, 2, 255, 256, 257, 258, 1_000] {
            for limit in [1, 3] {
                assert_tool_page_matches_reference(&ctx, "sparse.txt", &sparse, offset, limit)
                    .await;
            }
        }
    }

    #[tokio::test]
    async fn a_deep_page_after_an_overlong_line_spanning_chunks_stays_exact() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        // Dense short lines end the first chunk mid-line inside one huge
        // overlong line that spans three chunks. A page after it may skip the
        // first chunk; a page at it must not.
        let mut spanning = b"x\n".repeat(READ_SKIP_CHUNK_BYTES / 2 - 1);
        spanning.extend(std::iter::repeat_n(b'Z', 2 * READ_SKIP_CHUNK_BYTES + 2));
        spanning.push(b'\n');
        spanning.extend_from_slice(b"after\n");
        std::fs::write(directory.path().join("spanning.txt"), &spanning).unwrap();

        let overlong_line = READ_SKIP_CHUNK_BYTES / 2;
        assert_eq!(overlong_line, 524_288);

        // A page at the overlong line itself: the per-line clamp keeps the
        // first 64 KiB of it, and the output bound truncates the single
        // rendered line to the exact byte.
        let result = ReadFileTool::new()
            .execute(
                json!({"path": "spanning.txt", "offset": overlong_line, "limit": 2}),
                &ctx,
            )
            .await
            .unwrap();
        let expected = format!("{overlong_line}\t{}", "Z".repeat(READ_FILE_MAX_BYTES - 7));
        assert_eq!(result.output, expected);
        assert_eq!(result.metadata["lines_returned"], 1);
        assert_eq!(result.metadata["total_lines"], json!(overlong_line + 1));
        assert_eq!(result.metadata["truncated"], true);

        // A page after the overlong line skips the dense chunk before it and
        // still prints the following line whole.
        let result = ReadFileTool::new()
            .execute(
                json!({"path": "spanning.txt", "offset": overlong_line + 1, "limit": 2}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(result.output, format!("{}\tafter", overlong_line + 1));
        assert_eq!(result.metadata["lines_returned"], 1);
        assert_eq!(result.metadata["total_lines"], json!(overlong_line + 1));
        assert!(result.metadata["next_offset"].is_null());

        // Pages around both boundaries match the reference.
        for offset in [overlong_line + 2, overlong_line + 3, 1, 2] {
            for limit in [1, 3] {
                assert_tool_page_matches_reference(&ctx, "spanning.txt", &spanning, offset, limit)
                    .await;
            }
        }
        assert_tool_page_matches_reference(&ctx, "spanning.txt", &spanning, overlong_line - 1, 1)
            .await;
    }

    #[tokio::test]
    async fn a_deep_page_past_the_scan_bound_bulk_counts_to_the_bound() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        // Two bytes over a full scan bound of two-byte lines: a page past
        // every line bulk-counts to the bound and reports the scan truncation
        // exactly where the per-line walk would stop.
        let bounded = b"x\n".repeat(MAX_READ_SCAN_BYTES / 2 + 1);
        std::fs::write(directory.path().join("bounded.txt"), &bounded).unwrap();

        let result = ReadFileTool::new()
            .execute(
                json!({"path": "bounded.txt", "offset": 20_000_000, "limit": 5}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(result.output, "");
        assert_eq!(result.metadata["lines_returned"], 0);
        assert_eq!(
            result.metadata["total_lines"],
            json!(MAX_READ_SCAN_BYTES / 2)
        );
        assert_eq!(result.metadata["scan_truncated"], true);
        assert_eq!(result.metadata["file_truncated"], true);
        assert_eq!(result.metadata["truncated"], true);
    }

    #[tokio::test]
    async fn patch_file_replace_all_and_unique_trailing_whitespace_fuzzy_match() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        std::fs::write(directory.path().join("all.txt"), "foo foo foo").unwrap();
        let all = PatchFileTool::new()
            .execute(
                json!({
                    "path": "all.txt",
                    "old_text": "foo",
                    "new_text": "bar",
                    "replace_all": true
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(all.metadata["replacements"], 3);
        assert_eq!(
            std::fs::read_to_string(directory.path().join("all.txt")).unwrap(),
            "bar bar bar"
        );

        std::fs::write(
            directory.path().join("fuzzy.txt"),
            "let x = 1;   \nlet y = 2;\n",
        )
        .unwrap();
        let fuzzy = PatchFileTool::new()
            .execute(
                json!({
                    "path": "fuzzy.txt",
                    "old_text": "let x = 1;\nlet y = 2;",
                    "new_text": "let x = 1;\nlet z = 3;"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(fuzzy.metadata["fuzzy"], true);
        assert_eq!(fuzzy.metadata["replacements"], 1);
        assert_eq!(
            std::fs::read_to_string(directory.path().join("fuzzy.txt")).unwrap(),
            "let x = 1;\nlet z = 3;\n"
        );
    }

    #[tokio::test]
    async fn patch_file_rejects_ambiguous_trailing_whitespace_fuzzy_match() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let path = directory.path().join("ambiguous.txt");
        std::fs::write(&path, "alpha   \nalpha\t\n").unwrap();
        let error = PatchFileTool::new()
            .execute(
                json!({
                    "path": "ambiguous.txt",
                    "old_text": "alpha\n",
                    "new_text": "beta\n"
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("ambiguous"), "{error}");
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "alpha   \nalpha\t\n"
        );
    }

    #[tokio::test]
    async fn search_files_files_mode_and_glob_content_context_and_case_insensitivity() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        std::fs::write(directory.path().join("a.rs"), "needle").unwrap();
        std::fs::write(directory.path().join("b.txt"), "needle").unwrap();
        std::fs::create_dir(directory.path().join("nested")).unwrap();
        std::fs::write(directory.path().join("nested/c.rs"), "needle").unwrap();

        let files = SearchFilesTool::new()
            .execute(
                json!({"pattern": "*", "target": "files", "file_glob": "*.rs"}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(files.metadata["target"], "files");
        assert_eq!(files.metadata["hits"], 2);
        assert!(files.output.contains("a.rs"));
        assert!(files.output.contains("nested/c.rs"));
        assert!(!files.output.contains("b.txt"));

        std::fs::write(
            directory.path().join("context.txt"),
            "before\nNEEDLE\nafter\n",
        )
        .unwrap();
        let content = SearchFilesTool::new()
            .execute(
                json!({
                    "pattern": "needle",
                    "path": "context.txt",
                    "case_insensitive": true,
                    "context_lines": 1
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(content.metadata["hits"], 1);
        assert_eq!(content.metadata["context_lines"], 1);
        assert_eq!(content.metadata["case_insensitive"], true);
        assert!(content.output.contains("before"));
        assert!(content.output.contains("NEEDLE"));
        assert!(content.output.contains("after"));
    }

    #[tokio::test]
    async fn search_files_keeps_date_and_time_colons_in_content_rows() {
        // A row that quotes a date and a clock time carries colons in the
        // snippet. The real file path and the 1-based line number stay in
        // front of them, so the row is still `path:line:snippet`.
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        std::fs::write(
            directory.path().join("notes.txt"),
            "2026-01-02 12:34:56 needle\n",
        )
        .unwrap();

        let result = SearchFilesTool::new()
            .execute(json!({"pattern": "needle"}), &ctx)
            .await
            .unwrap();

        assert_eq!(result.metadata["hits"], 1);
        assert_eq!(result.output, "notes.txt:1:2026-01-02 12:34:56 needle");
    }

    #[tokio::test]
    async fn search_files_preserves_timestamped_filenames_and_line_numbers_whole() {
        // A log whose name carries a timestamp and whose content quotes an ISO
        // instant both stay whole: the row is `path:line:snippet` with the real
        // 1-based line number even though the path and the snippet both carry
        // colons. A ripgrep-backed parser that split on the first colon would
        // misread this row; the native engine formats the path whole. The file
        // name uses `_` and `-` only, so it is a valid name on every platform.
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let name = "2026-01-02_12-34-56.log";
        let mut content = String::new();
        for _ in 1..42 {
            content.push_str("filler\n");
        }
        content.push_str("started at 2026-01-02T12:34:56Z\n");
        std::fs::write(directory.path().join(name), content).unwrap();

        let content_result = SearchFilesTool::new()
            .execute(json!({"pattern": "2026-01-02T12:34:56Z"}), &ctx)
            .await
            .unwrap();
        assert_eq!(content_result.metadata["hits"], 1);
        assert_eq!(
            content_result.output,
            "2026-01-02_12-34-56.log:42:started at 2026-01-02T12:34:56Z"
        );

        let files_result = SearchFilesTool::new()
            .execute(json!({"pattern": "*.log", "target": "files"}), &ctx)
            .await
            .unwrap();
        assert_eq!(files_result.metadata["hits"], 1);
        assert_eq!(files_result.output, "2026-01-02_12-34-56.log");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn search_files_safely_skips_colon_named_files_without_breaking_results() {
        // `outbound_safety` refuses every path component that contains `:` on
        // all platforms (NTFS alternate data stream protection), so a Unix
        // file named like an ISO timestamp is never read: the walker skips it
        // with a warning instead of panicking, and the remaining files still
        // produce their rows.
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        std::fs::write(directory.path().join("2026-01-02T12:34:56.log"), "needle\n").unwrap();
        std::fs::write(directory.path().join("notes.txt"), "needle\n").unwrap();

        let result = SearchFilesTool::new()
            .execute(json!({"pattern": "needle"}), &ctx)
            .await
            .unwrap();

        assert_eq!(result.metadata["hits"], 1);
        assert_eq!(result.output, "notes.txt:1:needle");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn search_files_ignores_a_hostile_ripgrep_config_path() {
        // The native search engine never spawns ripgrep, so a personal
        // ripgreprc cannot turn real matches into zero. Prove it by running the
        // search in a child process whose RIPGREP_CONFIG_PATH points at a
        // config that excludes every file.
        const CHILD: &str = "HERMES_TEST_SEARCH_NO_RIPGREP_CONFIG_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let directory = TempDir::new().unwrap();
            let ctx = context(directory.path());
            std::fs::write(directory.path().join("notes.txt"), "needle\n").unwrap();
            let result = SearchFilesTool::new()
                .execute(json!({"pattern": "needle"}), &ctx)
                .await
                .unwrap();
            assert_eq!(result.metadata["hits"], 1);
            assert_eq!(result.output, "notes.txt:1:needle");
            return;
        }

        let directory = TempDir::new().unwrap();
        let config = directory.path().join("hostile-ripgreprc");
        std::fs::write(&config, "--glob=!*\n").unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("fs_tools::tests::search_files_ignores_a_hostile_ripgrep_config_path")
            .arg("--exact")
            .env_clear()
            .env(CHILD, "1")
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env("RIPGREP_CONFIG_PATH", &config)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "a personal ripgrep config must not turn real matches into zero\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[tokio::test]
    async fn patch_file_rejects_expanding_replace_all_and_oversized_update_without_allocating() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let path = directory.path().join("expand.txt");
        let original = "a".repeat(64);
        std::fs::write(&path, &original).unwrap();

        let err = PatchFileTool::new()
            .execute(
                json!({
                    "path": "expand.txt",
                    "old_text": "a",
                    "new_text": "b".repeat(128 * 1024),
                    "replace_all": true
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(err, HermesError::Validation(_)), "{err}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original);

        let overflow = ensure_patched_size_within_limit(&path, 10, 1, usize::MAX, 10).unwrap_err();
        assert!(matches!(overflow, HermesError::Validation(_)), "{overflow}");

        let small = directory.path().join("small.txt");
        std::fs::write(&small, "ok").unwrap();
        let bounded_err = ctx
            .path_policy
            .update_file_atomic_bounded(Path::new("small.txt"), 16, |_, _| Ok(vec![b'x'; 32]))
            .unwrap_err();
        assert!(
            matches!(bounded_err, HermesError::Validation(_)),
            "{bounded_err}"
        );
        assert_eq!(std::fs::read_to_string(&small).unwrap(), "ok");
    }

    #[tokio::test]
    async fn patch_file_fuzzy_rejects_overlapping_matches_and_handles_eof_and_crlf() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());

        let overlap = directory.path().join("overlap.txt");
        std::fs::write(&overlap, "a\na\na\n").unwrap();
        let err = PatchFileTool::new()
            .execute(
                json!({
                    "path": "overlap.txt",
                    "old_text": "a\na ",
                    "new_text": "b\nb"
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(err.to_string().contains("ambiguous"), "{err}");
        assert_eq!(std::fs::read_to_string(&overlap).unwrap(), "a\na\na\n");

        let eof = directory.path().join("eof.txt");
        std::fs::write(&eof, "alpha   \nbeta   ").unwrap();
        let eof_res = PatchFileTool::new()
            .execute(
                json!({
                    "path": "eof.txt",
                    "old_text": "alpha\nbeta",
                    "new_text": "ALPHA\nBETA"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(eof_res.metadata["fuzzy"], true);
        assert_eq!(std::fs::read_to_string(&eof).unwrap(), "ALPHA\nBETA");

        let crlf = directory.path().join("crlf.txt");
        std::fs::write(&crlf, "one   \r\ntwo   \r\nthree\r\n").unwrap();
        let crlf_res = PatchFileTool::new()
            .execute(
                json!({
                    "path": "crlf.txt",
                    "old_text": "one\ntwo",
                    "new_text": "ONE\r\nTWO"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(crlf_res.metadata["fuzzy"], true);
        assert_eq!(
            std::fs::read_to_string(&crlf).unwrap(),
            "ONE\r\nTWO\r\nthree\r\n"
        );
    }

    #[tokio::test]
    async fn patch_file_matches_lf_blocks_against_crlf_rows_without_losing_indentation() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let rows = "a = 1\r\nb = 2\r\ndef f():\r\n    a = 1\r\n    b = 2\r\nend\r\n";
        std::fs::write(directory.path().join("rows.txt"), rows).unwrap();

        let exact = PatchFileTool::new()
            .execute(
                json!({
                    "path": "rows.txt",
                    "old_text": "a = 1\nb = 2",
                    "new_text": "a = 9\nb = 2"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(exact.metadata["fuzzy"], false);
        assert_eq!(exact.metadata["replacements"], 1);

        let indented = PatchFileTool::new()
            .execute(
                json!({
                    "path": "rows.txt",
                    "old_text": "    a = 1\n    b = 2",
                    "new_text": "    a = 10\n    b = 2"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(indented.metadata["fuzzy"], false);
        assert!(
            std::fs::read_to_string(directory.path().join("rows.txt"))
                .unwrap()
                .contains("    a = 10\r\n    b = 2\r\n")
        );

        let twin = PatchFileTool::new()
            .execute(
                json!({
                    "path": "rows.txt",
                    "old_text": "a = 9\nb = 2",
                    "new_text": "a = 11\nb = 2"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(twin.metadata["fuzzy"], false);
        assert!(
            std::fs::read_to_string(directory.path().join("rows.txt"))
                .unwrap()
                .contains("    a = 10\r\n    b = 2\r\n"),
            "the indented twin must stay untouched"
        );
    }

    #[tokio::test]
    async fn patch_file_crlf_promotion_keeps_windows_paths_literal() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let path = directory.path().join("paths.txt");
        std::fs::write(&path, "folder=C:\\reports\r\n").unwrap();

        let result = PatchFileTool::new()
            .execute(
                json!({
                    "path": "paths.txt",
                    "old_text": "folder=C:\\reports\n",
                    "new_text": "folder=D:\\reports\n"
                }),
                &ctx,
            )
            .await
            .unwrap();

        assert_eq!(result.metadata["fuzzy"], false);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "folder=D:\\reports\r\n"
        );
    }

    #[tokio::test]
    async fn patch_file_trimmed_span_ending_inside_crlf_preserves_local_paths() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let path = directory.path().join("trimmed.txt");
        std::fs::write(&path, "first  \r\nfolder=C:\\reports\r\n").unwrap();

        let result = PatchFileTool::new()
            .execute(
                json!({
                    "path": "trimmed.txt",
                    "old_text": "first\nfolder=C:\\reports",
                    "new_text": "first\nfolder=D:\\reports"
                }),
                &ctx,
            )
            .await
            .unwrap();

        assert_eq!(result.metadata["fuzzy"], true);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "first\r\nfolder=D:\\reports\r\n"
        );
    }

    #[tokio::test]
    async fn patch_file_fuzzy_restores_indentation_and_whole_crlf_rows() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());

        let indented = directory.path().join("indented.txt");
        std::fs::write(&indented, "if ready:\r\n    send()\r\n\r\nfinish()\r\n").unwrap();
        let result = PatchFileTool::new()
            .execute(
                json!({
                    "path": "indented.txt",
                    "old_text": "send()\n",
                    "new_text": "prepare()\nsend()\n"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(result.metadata["fuzzy"], true);
        assert_eq!(
            std::fs::read_to_string(&indented).unwrap(),
            "if ready:\r\n    prepare()\r\n    send()\r\n\r\nfinish()\r\n"
        );

        let trailing = directory.path().join("trailing.txt");
        std::fs::write(
            &trailing,
            "total = 1  \r\nshow()\r\nsubtotal = 1\r\nshow()\r\n",
        )
        .unwrap();
        PatchFileTool::new()
            .execute(
                json!({
                    "path": "trailing.txt",
                    "old_text": "total = 1\nshow()",
                    "new_text": "total = 2\nshow()"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(&trailing).unwrap(),
            "total = 2\r\nshow()\r\nsubtotal = 1\r\nshow()\r\n"
        );
    }

    #[tokio::test]
    async fn patch_file_lf_copy_does_not_hide_the_crlf_copy() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let path = directory.path().join("mixed.txt");
        let original = "x = 1\ny\nx = 1\r\nz\n";
        std::fs::write(&path, original).unwrap();

        let error = PatchFileTool::new()
            .execute(
                json!({
                    "path": "mixed.txt",
                    "old_text": "x = 1\n",
                    "new_text": "x = 2\n"
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("occurs 2 times"), "{error}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original);

        let result = PatchFileTool::new()
            .execute(
                json!({
                    "path": "mixed.txt",
                    "old_text": "x = 1\n",
                    "new_text": "x = 2\n",
                    "replace_all": true
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(result.metadata["replacements"], 2);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "x = 2\ny\nx = 2\r\nz\n"
        );

        let explicit = directory.path().join("explicit.txt");
        std::fs::write(&explicit, original).unwrap();
        PatchFileTool::new()
            .execute(
                json!({
                    "path": "explicit.txt",
                    "old_text": "x = 1\r\n",
                    "new_text": "x = 2\r\n"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(&explicit).unwrap(),
            "x = 1\ny\nx = 2\r\nz\n"
        );
    }

    fn assert_file_safety_error(error: &HermesError) {
        assert!(matches!(error, HermesError::Security(_)), "{error}");
    }

    #[tokio::test]
    async fn read_file_blocks_project_dotenv_and_device_paths_but_allows_templates() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        for name in [".env", ".env.local", ".envrc"] {
            std::fs::write(directory.path().join(name), "ordinary placeholder text").unwrap();
        }
        std::fs::write(
            directory.path().join(".env.example"),
            "PUBLIC_SETTING=example\n",
        )
        .unwrap();
        std::fs::write(directory.path().join("notes.txt"), "ordinary notes\n").unwrap();

        for name in [".env", ".env.local", ".envrc"] {
            let error = ReadFileTool::new()
                .execute(json!({"path": name}), &ctx)
                .await
                .unwrap_err();
            assert_file_safety_error(&error);
        }
        for path in ["/dev/zero", "/proc/self/environ"] {
            let error = ReadFileTool::new()
                .execute(json!({"path": path}), &ctx)
                .await
                .unwrap_err();
            assert_file_safety_error(&error);
        }

        let template = ReadFileTool::new()
            .execute(json!({"path": ".env.example"}), &ctx)
            .await
            .unwrap();
        assert!(template.output.contains("PUBLIC_SETTING"));
        let notes = ReadFileTool::new()
            .execute(json!({"path": "notes.txt"}), &ctx)
            .await
            .unwrap();
        assert!(notes.output.contains("ordinary notes"));
    }

    #[tokio::test]
    async fn write_and_patch_block_credentials_shell_rc_and_pseudo_filesystems() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        for name in [".env", ".envrc", "id_rsa", ".bashrc"] {
            let error = WriteFileTool::new()
                .execute(json!({"path": name, "content": "alpha"}), &ctx)
                .await
                .unwrap_err();
            assert_file_safety_error(&error);
            assert!(!directory.path().join(name).exists(), "{name} was created");
        }
        let error = WriteFileTool::new()
            .execute(
                json!({"path": "/proc/sys/kernel", "content": "alpha"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert_file_safety_error(&error);

        let template = directory.path().join(".env.example");
        std::fs::write(&template, "alpha\n").unwrap();
        let normal = directory.path().join("ordinary.txt");
        std::fs::write(&normal, "alpha\n").unwrap();
        for name in [".env", ".envrc", "id_rsa"] {
            std::fs::write(directory.path().join(name), "alpha").unwrap();
            let error = PatchFileTool::new()
                .execute(
                    json!({"path": name, "old_text": "alpha", "new_text": "beta"}),
                    &ctx,
                )
                .await
                .unwrap_err();
            assert_file_safety_error(&error);
            assert_eq!(
                std::fs::read_to_string(directory.path().join(name)).unwrap(),
                "alpha",
                "{name} changed"
            );
        }
        let error = PatchFileTool::new()
            .execute(
                json!({
                    "path": "/proc/sys/kernel",
                    "old_text": "alpha",
                    "new_text": "beta"
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert_file_safety_error(&error);

        std::fs::remove_file(&template).unwrap();
        let written = WriteFileTool::new()
            .execute(
                json!({"path": ".env.example", "content": "PUBLIC_SETTING=example"}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(written.metadata["created"], true);
        let normal_written = WriteFileTool::new()
            .execute(json!({"path": "ordinary.txt", "content": "beta\n"}), &ctx)
            .await
            .unwrap();
        assert_eq!(normal_written.metadata["bytes_written"], 5);

        let template_patch = PatchFileTool::new()
            .execute(
                json!({
                    "path": ".env.example",
                    "old_text": "PUBLIC_SETTING=example",
                    "new_text": "PUBLIC_SETTING=sample"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(template_patch.metadata["replacements"], 1);
        let normal_patch = PatchFileTool::new()
            .execute(
                json!({"path": "ordinary.txt", "old_text": "beta", "new_text": "gamma"}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(normal_patch.metadata["replacements"], 1);
        assert_eq!(std::fs::read_to_string(&normal).unwrap(), "gamma\n");
    }

    #[tokio::test]
    async fn search_files_skips_project_dotenv_but_searches_templates_and_sources() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        std::fs::write(
            directory.path().join(".env"),
            "needle ordinary placeholder text",
        )
        .unwrap();
        std::fs::write(
            directory.path().join(".env.example"),
            "template needle marker\n",
        )
        .unwrap();
        std::fs::write(directory.path().join("main.rs"), "source needle marker\n").unwrap();

        let result = SearchFilesTool::new()
            .execute(json!({"pattern": "needle"}), &ctx)
            .await
            .unwrap();
        assert_eq!(result.metadata["hits"], 2);
        assert!(result.output.contains(".env.example:1:"));
        assert!(result.output.contains("main.rs:1:"));
        assert!(
            !result.output.lines().any(|line| line.starts_with(".env:")),
            "{}",
            result.output
        );

        let files = SearchFilesTool::new()
            .execute(json!({"pattern": "*", "target": "files"}), &ctx)
            .await
            .unwrap();
        assert!(!files.output.lines().any(|line| line == ".env"));
        assert!(files.output.lines().any(|line| line == ".env.example"));
        assert!(files.output.lines().any(|line| line == "main.rs"));
    }

    #[tokio::test]
    async fn workspace_home_and_hermes_overlap_blocks_credentials_and_store_templates() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let files = [
            (".ssh/id_rsa", "needle private placeholder\n"),
            (".hermes/auth.json", "needle auth placeholder\n"),
            (
                ".hermes/profiles/sibling/auth.json",
                "needle sibling auth placeholder\n",
            ),
            (".ssh/.env.example", "needle template placeholder\n"),
            (
                ".hermes/vault/.env.example",
                "needle vault template placeholder\n",
            ),
            (".hermes/vault/secret.txt", "needle vault secret\n"),
            ("notes.txt", "needle ordinary note\n"),
        ];
        for (relative, content) in files {
            let path = directory.path().join(relative);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(path, content).unwrap();
        }

        for relative in [
            ".ssh/id_rsa",
            ".hermes/auth.json",
            ".hermes/profiles/sibling/auth.json",
        ] {
            let error = ReadFileTool::new()
                .execute(json!({ "path": relative }), &ctx)
                .await
                .unwrap_err();
            assert_file_safety_error(&error);
        }
        for relative in [".ssh/.env.example", ".hermes/vault/.env.example"] {
            let error = WriteFileTool::new()
                .execute(
                    json!({ "path": relative, "content": "replacement\n" }),
                    &ctx,
                )
                .await
                .unwrap_err();
            assert_file_safety_error(&error);
            let error = PatchFileTool::new()
                .execute(
                    json!({
                        "path": relative,
                        "old_text": "needle template placeholder",
                        "new_text": "replacement"
                    }),
                    &ctx,
                )
                .await
                .unwrap_err();
            assert_file_safety_error(&error);
            assert_eq!(
                std::fs::read_to_string(directory.path().join(relative)).unwrap(),
                if relative.starts_with(".hermes") {
                    "needle vault template placeholder\n"
                } else {
                    "needle template placeholder\n"
                }
            );
        }

        let result = SearchFilesTool::new()
            .execute(json!({ "pattern": "needle" }), &ctx)
            .await
            .unwrap();
        assert_eq!(result.metadata["hits"], 1);
        assert!(result.output.contains("notes.txt:1:"));
        for blocked in [
            "id_rsa",
            "auth.json",
            "profiles/sibling/auth.json",
            "vault/secret.txt",
        ] {
            assert!(!result.output.contains(blocked), "{}", result.output);
        }
    }

    #[tokio::test]
    async fn relative_tool_paths_are_anchored_to_workspace_not_process_cwd() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let relative = format!(
            "anchor-probe-{}-{}",
            std::process::id(),
            directory.path().file_name().unwrap().to_string_lossy()
        );
        let workspace_path = directory.path().join(&relative);
        std::fs::write(&workspace_path, "workspace contents\n").unwrap();

        #[cfg(unix)]
        let cwd_probe: Option<PathBuf> = std::env::current_dir().ok().and_then(|cwd| {
            let probe = cwd.join(&relative);
            let _ = std::fs::remove_file(&probe);
            std::os::unix::fs::symlink(directory.path().join("missing-process-cwd-target"), &probe)
                .ok()
                .map(|()| probe)
        });

        let read_result = ReadFileTool::new()
            .execute(json!({ "path": relative.clone() }), &ctx)
            .await;
        let write_result = WriteFileTool::new()
            .execute(
                json!({ "path": relative.clone(), "content": "updated workspace\n" }),
                &ctx,
            )
            .await;

        #[cfg(unix)]
        if let Some(probe) = cwd_probe.as_ref() {
            let _ = std::fs::remove_file(probe);
        }

        let read = read_result.unwrap();
        let write = write_result.unwrap();
        assert!(
            read.output.contains("workspace contents"),
            "{}",
            read.output
        );
        assert_eq!(write.metadata["bytes_written"], 18);
        assert_eq!(
            std::fs::read_to_string(&workspace_path).unwrap(),
            "updated workspace\n"
        );
    }

    fn assert_guard_error(result: HermesResult<ToolResult>, operation: &str) {
        match result {
            Ok(result) => panic!("{operation} unexpectedly succeeded: {}", result.output),
            Err(error) => {
                assert!(
                    matches!(&error, HermesError::Security(_)),
                    "{operation}: {error}"
                );
                assert!(
                    error.to_string().contains("file-safety guard refused path"),
                    "{operation}: {error}"
                );
            }
        }
    }

    async fn assert_blocked_everywhere(ctx: &ToolContext, path: &str) {
        assert_guard_error(
            ReadFileTool::new()
                .execute(json!({ "path": path }), ctx)
                .await,
            &format!("read_file({path})"),
        );
        assert_guard_error(
            WriteFileTool::new()
                .execute(
                    json!({ "path": path, "content": "placeholder replacement" }),
                    ctx,
                )
                .await,
            &format!("write_file({path})"),
        );
        assert_guard_error(
            PatchFileTool::new()
                .execute(
                    json!({
                        "path": path,
                        "old_text": "placeholder",
                        "new_text": "revised placeholder"
                    }),
                    ctx,
                )
                .await,
            &format!("patch_file({path})"),
        );
    }

    async fn assert_search_excludes(ctx: &ToolContext, pattern: &str, forbidden: &[&str]) {
        let result = SearchFilesTool::new()
            .execute(json!({ "pattern": pattern }), ctx)
            .await
            .unwrap();
        for &value in forbidden {
            assert!(
                !result.output.contains(value),
                "search exposed {value}: {}",
                result.output
            );
        }
    }

    async fn assert_fail_closed(ctx: &ToolContext, paths: &[&str]) {
        for &path in paths {
            assert_guard_error(
                ReadFileTool::new()
                    .execute(json!({ "path": path }), ctx)
                    .await,
                &format!("read_file({path})"),
            );
            assert_guard_error(
                WriteFileTool::new()
                    .execute(
                        json!({ "path": path, "content": "placeholder replacement" }),
                        ctx,
                    )
                    .await,
                &format!("write_file({path})"),
            );
            assert_guard_error(
                PatchFileTool::new()
                    .execute(
                        json!({
                            "path": path,
                            "old_text": "placeholder",
                            "new_text": "revised placeholder"
                        }),
                        ctx,
                    )
                    .await,
                &format!("patch_file({path})"),
            );
        }
        assert_guard_error(
            SearchFilesTool::new()
                .execute(json!({ "pattern": "needle" }), ctx)
                .await,
            "search_files",
        );
    }

    #[tokio::test]
    async fn custom_named_hermes_home_blocks_root_credentials_and_store_templates() {
        let directory = TempDir::new().unwrap();
        let root = directory.path();
        assert_ne!(root.file_name(), Some(OsStr::new(".hermes")));
        std::fs::create_dir_all(root.join("vault")).unwrap();
        std::fs::write(root.join("auth.json"), "placeholder auth body\n").unwrap();
        std::fs::write(root.join("vault/.env.example"), "placeholder env example\n").unwrap();
        std::fs::write(root.join("notes.txt"), "ordinary needle\n").unwrap();
        let ctx = context_with_home(root, HermesHome::new(root, "default").unwrap());

        for path in ["auth.json", "vault/.env.example"] {
            assert_blocked_everywhere(&ctx, path).await;
        }

        let read = ReadFileTool::new()
            .execute(json!({ "path": "notes.txt" }), &ctx)
            .await
            .unwrap();
        assert!(read.output.contains("ordinary needle"));

        let write = WriteFileTool::new()
            .execute(
                json!({ "path": "notes.txt", "content": "ordinary replacement needle\n" }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(
            write.metadata["bytes_written"],
            json!("ordinary replacement needle\n".len())
        );

        let patch = PatchFileTool::new()
            .execute(
                json!({
                    "path": "notes.txt",
                    "old_text": "replacement",
                    "new_text": "patched"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(patch.metadata["replacements"], 1);

        let search = SearchFilesTool::new()
            .execute(json!({ "pattern": "patched" }), &ctx)
            .await
            .unwrap();
        assert!(search.output.contains("notes.txt:1:"));
        assert_search_excludes(&ctx, "placeholder", &["auth.json", ".env.example"]).await;
    }

    #[tokio::test]
    async fn custom_named_base_blocks_base_active_and_sibling_profile_credentials() {
        let directory = TempDir::new().unwrap();
        let base = directory.path().join("custom-home");
        let files = [
            ("auth.json", "placeholder-profile base auth\n"),
            (
                "profiles/work/auth.json",
                "placeholder-profile active auth\n",
            ),
            (
                "profiles/sibling/auth.json",
                "placeholder-profile sibling auth\n",
            ),
            (
                "profiles/sibling/vault/.env.example",
                "placeholder-profile sibling template\n",
            ),
            ("notes.txt", "ordinary profile note\n"),
        ];
        for (relative, content) in files {
            let path = base.join(relative);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, content).unwrap();
        }
        let active = base.join("profiles/work");
        let ctx = context_with_home(&base, HermesHome::new(active.as_path(), "work").unwrap());

        for path in [
            "auth.json",
            "profiles/work/auth.json",
            "profiles/sibling/auth.json",
            "profiles/sibling/vault/.env.example",
        ] {
            assert_blocked_everywhere(&ctx, path).await;
        }

        let read = ReadFileTool::new()
            .execute(json!({ "path": "notes.txt" }), &ctx)
            .await
            .unwrap();
        assert!(read.output.contains("ordinary profile note"));
        assert_search_excludes(
            &ctx,
            "placeholder-profile",
            &["auth.json", ".env.example", "placeholder-profile"],
        )
        .await;
    }

    #[tokio::test]
    async fn sibling_profile_discovery_fails_closed_when_entry_limit_is_exceeded() {
        let directory = TempDir::new().unwrap();
        let root = directory.path();
        let profiles = root.join("profiles");
        std::fs::create_dir_all(profiles.join("sibling")).unwrap();
        for index in 0..MAX_DISCOVERED_HERMES_PROFILES {
            std::fs::write(
                profiles.join(format!("filler-{index:03}.txt")),
                "placeholder filler\n",
            )
            .unwrap();
        }
        std::fs::write(
            profiles.join("sibling/auth.json"),
            "placeholder sibling auth\n",
        )
        .unwrap();
        std::fs::write(root.join("notes.txt"), "ordinary needle\n").unwrap();
        let ctx = context(root);

        assert_fail_closed(&ctx, &["notes.txt", "profiles/sibling/auth.json"]).await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn sibling_profile_discovery_fails_closed_for_dangling_and_unreadable_dirs() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let dangling_directory = TempDir::new().unwrap();
        let dangling_root = dangling_directory.path().join("custom-home");
        std::fs::create_dir_all(&dangling_root).unwrap();
        symlink(
            dangling_root.join("missing-profiles-target"),
            dangling_root.join("profiles"),
        )
        .unwrap();
        std::fs::write(dangling_root.join("notes.txt"), "ordinary needle\n").unwrap();
        let dangling_ctx = context_with_home(
            &dangling_root,
            HermesHome::new(dangling_root.as_path(), "default").unwrap(),
        );
        assert_fail_closed(&dangling_ctx, &["notes.txt", "profiles/sibling/auth.json"]).await;

        let unreadable_directory = TempDir::new().unwrap();
        let unreadable_root = unreadable_directory.path().join("custom-home");
        let profiles = unreadable_root.join("profiles");
        std::fs::create_dir_all(&profiles).unwrap();
        std::fs::write(unreadable_root.join("notes.txt"), "ordinary needle\n").unwrap();
        let unreadable_ctx = context_with_home(
            &unreadable_root,
            HermesHome::new(unreadable_root.as_path(), "default").unwrap(),
        );
        let original_permissions = std::fs::metadata(&profiles).unwrap().permissions();
        let mut blocked_permissions = original_permissions.clone();
        blocked_permissions.set_mode(0o000);
        std::fs::set_permissions(&profiles, blocked_permissions).unwrap();
        let read_dir_is_blocked = std::fs::read_dir(&profiles).is_err();

        if read_dir_is_blocked {
            let results = vec![
                (
                    "read_file",
                    ReadFileTool::new()
                        .execute(json!({ "path": "notes.txt" }), &unreadable_ctx)
                        .await,
                ),
                (
                    "write_file",
                    WriteFileTool::new()
                        .execute(
                            json!({
                                "path": "notes.txt",
                                "content": "placeholder replacement"
                            }),
                            &unreadable_ctx,
                        )
                        .await,
                ),
                (
                    "patch_file",
                    PatchFileTool::new()
                        .execute(
                            json!({
                                "path": "notes.txt",
                                "old_text": "ordinary",
                                "new_text": "revised"
                            }),
                            &unreadable_ctx,
                        )
                        .await,
                ),
                (
                    "search_files",
                    SearchFilesTool::new()
                        .execute(json!({ "pattern": "needle" }), &unreadable_ctx)
                        .await,
                ),
            ];
            std::fs::set_permissions(&profiles, original_permissions).unwrap();
            for (operation, result) in results {
                assert_guard_error(result, operation);
            }
        } else {
            std::fs::set_permissions(&profiles, original_permissions).unwrap();
        }
    }

    #[test]
    fn workspace_roots_are_reduced_to_plain_drive_form_for_search_matching() {
        let verbatim = Path::new(r"\\?\C:\Users\runner\workspace");
        assert_eq!(
            normalized_workspace_root(verbatim),
            PathBuf::from(r"C:\Users\runner\workspace")
        );
        #[cfg(windows)]
        {
            let hermes = HermesHome::new(Path::new(r"C:\Users\runner\.hermes"), "default").unwrap();
            let policy = file_safety_policy_for(verbatim, &hermes).unwrap();
            assert_eq!(
                policy.check_write_path(Path::new(r"C:\Users\runner\workspace")),
                Err(OutboundPathDenial::BroadRoot)
            );
        }
    }

    #[test]
    fn windows_profile_home_fallbacks_strip_verbatim_prefixes() {
        assert_eq!(
            windows_profile_home(Some(Path::new(r"\\?\C:\Users\runner")), None, None),
            Some(PathBuf::from(r"C:\Users\runner"))
        );
        let combined = windows_profile_home(
            None,
            Some(Path::new("D:")),
            Some(Path::new(r"\Users\runner")),
        )
        .unwrap();
        assert_eq!(&*combined.to_string_lossy(), r"D:\Users\runner");
        assert_eq!(windows_profile_home(None, None, Some(Path::new("x"))), None);
    }

    #[test]
    fn windows_profile_home_joins_drive_and_path_root_anchored() {
        // A bare drive joined with a leading-separator profile path must stay
        // root anchored, never drive relative (`D:Users\runner`).
        let combined = windows_profile_home(
            None,
            Some(Path::new("D:")),
            Some(Path::new(r"\Users\runner")),
        )
        .unwrap();
        assert_eq!(&*combined.to_string_lossy(), r"D:\Users\runner");

        for (drive, path) in [
            (r"D:\", r"\Users\runner"),
            ("D:", r"Users\runner"),
            (r"D:\", r"Users\runner"),
        ] {
            let combined =
                windows_profile_home(None, Some(Path::new(drive)), Some(Path::new(path)))
                    .unwrap_or_else(|| panic!("combine drive {drive} with path {path}"));
            assert_eq!(&*combined.to_string_lossy(), r"D:\Users\runner");
        }

        assert_eq!(
            windows_profile_home(
                None,
                Some(Path::new("D:")),
                Some(Path::new(r"\Users\runner\..\admin"))
            ),
            None,
            "parent traversal must be refused"
        );
        assert_eq!(
            windows_profile_home(None, Some(Path::new("D:")), Some(Path::new(r"\"))),
            None,
            "empty profile path must be refused"
        );
        assert_eq!(
            windows_profile_home(
                None,
                Some(Path::new(r"\\server\share")),
                Some(Path::new(r"\u"))
            ),
            None,
            "non-drive roots must be refused"
        );
    }

    #[test]
    fn visited_files_resolve_only_inside_the_canonical_workspace_root() {
        let directory = TempDir::new().unwrap();
        let sibling = TempDir::new().unwrap();
        let inside_file = directory.path().join("inside.txt");
        std::fs::write(&inside_file, "needle inside\n").unwrap();
        let outside_file = sibling.path().join("outside.txt");
        std::fs::write(&outside_file, "needle outside\n").unwrap();
        let canonical_root =
            strip_windows_verbatim_drive(&std::fs::canonicalize(directory.path()).unwrap());

        let handle = File::open(&inside_file).unwrap();
        let resolved =
            resolve_confined_visited_file(&handle, &inside_file, &canonical_root).unwrap();
        assert_eq!(
            resolved,
            strip_windows_verbatim_drive(&std::fs::canonicalize(&inside_file).unwrap())
        );

        // A canonical location outside the workspace root is skipped even
        // though the file itself is readable.
        let outside_handle = File::open(&outside_file).unwrap();
        assert!(
            resolve_confined_visited_file(&outside_handle, &outside_file, &canonical_root)
                .is_none()
        );
    }

    #[test]
    fn visited_files_must_keep_the_identity_of_the_opened_descriptor() {
        let directory = TempDir::new().unwrap();
        let canonical_root =
            strip_windows_verbatim_drive(&std::fs::canonicalize(directory.path()).unwrap());
        let swapped = directory.path().join("swapped.txt");
        std::fs::write(&swapped, "original\n").unwrap();
        let replacement = directory.path().join("replacement.txt");
        std::fs::write(&replacement, "replacement\n").unwrap();

        // The walker opened one file while the path now names another: the
        // rename or hard-link swap must be refused instead of read.
        let opened = File::open(&replacement).unwrap();
        assert!(resolve_confined_visited_file(&opened, &swapped, &canonical_root).is_none());

        // A hard link still names the opened inode and keeps resolving.
        let linked = directory.path().join("linked.txt");
        std::fs::hard_link(&swapped, &linked).unwrap();
        let original = File::open(&swapped).unwrap();
        let resolved = resolve_confined_visited_file(&original, &linked, &canonical_root).unwrap();
        assert_eq!(
            resolved,
            strip_windows_verbatim_drive(&std::fs::canonicalize(&linked).unwrap())
        );
    }

    #[test]
    fn directory_name_matching_uses_platform_case_rules() {
        assert!(component_matches_name(OsStr::new(".git"), ".git"));
        assert!(component_matches_name(
            OsStr::new("node_modules"),
            "node_modules"
        ));
        assert!(is_skipped_directory_name(OsStr::new("target")));
        #[cfg(any(windows, target_os = "macos"))]
        assert!(component_matches_name(OsStr::new(".GIT"), ".git"));
        #[cfg(not(any(windows, target_os = "macos")))]
        assert!(!component_matches_name(OsStr::new(".GIT"), ".git"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn search_files_never_follows_workspace_symlinks_into_protected_files() {
        use std::os::unix::fs::symlink;

        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        std::fs::create_dir_all(directory.path().join(".ssh")).unwrap();
        std::fs::create_dir_all(directory.path().join("docs")).unwrap();
        std::fs::write(directory.path().join(".env"), "needle ENV_SECRET_MARKER\n").unwrap();
        std::fs::write(
            directory.path().join(".ssh/id_rsa"),
            "needle KEY_SECRET_MARKER\n",
        )
        .unwrap();
        std::fs::write(directory.path().join("notes.txt"), "needle safe note\n").unwrap();
        symlink("../.env", directory.path().join("docs/notes.txt")).unwrap();
        symlink("../.ssh/id_rsa", directory.path().join("docs/id_rsa")).unwrap();

        let result = SearchFilesTool::new()
            .execute(json!({ "pattern": "needle" }), &ctx)
            .await
            .unwrap();
        assert_eq!(result.metadata["hits"], 1);
        assert!(result.output.contains("notes.txt:1:"));
        for forbidden in [
            "ENV_SECRET_MARKER",
            "KEY_SECRET_MARKER",
            "docs/notes.txt",
            "docs/id_rsa",
        ] {
            assert!(!result.output.contains(forbidden), "{}", result.output);
        }

        let error = SearchFilesTool::new()
            .execute(json!({ "pattern": "needle", "path": ".ssh" }), &ctx)
            .await
            .unwrap_err();
        assert_file_safety_error(&error);
    }

    #[tokio::test]
    async fn search_files_streams_overlapping_context_lines_in_order() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        std::fs::write(
            directory.path().join("ctx.txt"),
            "l1\nl2\nneedle one\nl4\nl5\nneedle two\nl7\nl8\nl9\nneedle three\nl11\n",
        )
        .unwrap();

        let result = SearchFilesTool::new()
            .execute(
                json!({ "pattern": "needle", "path": "ctx.txt", "context_lines": 1 }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(result.metadata["hits"], 3);
        assert_eq!(
            result.output,
            "ctx.txt:2:l2\nctx.txt:3:needle one\nctx.txt:4:l4\nctx.txt:5:l5\nctx.txt:6:needle two\nctx.txt:7:l7\nctx.txt:9:l9\nctx.txt:10:needle three\nctx.txt:11:l11"
        );

        std::fs::write(
            directory.path().join("adjacent.txt"),
            "a\nneedle\nneedle\nb\n",
        )
        .unwrap();
        let adjacent = SearchFilesTool::new()
            .execute(
                json!({ "pattern": "needle", "path": "adjacent.txt", "context_lines": 1 }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(
            adjacent.output,
            "adjacent.txt:1:a\nadjacent.txt:2:needle\nadjacent.txt:3:needle\nadjacent.txt:4:b"
        );
    }

    #[tokio::test]
    async fn search_files_accepts_windows_style_backslash_globs() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        std::fs::create_dir(directory.path().join("src")).unwrap();
        std::fs::write(directory.path().join("src/foo.rs"), "needle\n").unwrap();
        std::fs::write(directory.path().join("src/foo.txt"), "needle\n").unwrap();

        let result = SearchFilesTool::new()
            .execute(
                json!({
                    "pattern": "*",
                    "target": "files",
                    "file_glob": r"src\*.rs"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(result.metadata["hits"], 1);
        assert!(
            result.output.lines().any(|line| line == "src/foo.rs"),
            "{}",
            result.output
        );
        assert!(!result.output.contains("foo.txt"), "{}", result.output);
    }

    #[tokio::test]
    async fn write_file_atomically_verifies_the_resolved_target_before_rename() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let target = directory.path().join("guarded.txt");
        std::fs::write(&target, "original\n").unwrap();

        let refusal = ctx
            .path_policy
            .write_atomic_with_verified_target(
                Path::new("guarded.txt"),
                b"replacement\n",
                true,
                Some(WRITE_FILE_MAX_BYTES),
                |resolved, previous| {
                    assert!(resolved.ends_with("guarded.txt"));
                    assert_eq!(previous, Some(&b"original\n"[..]));
                    Err(HermesError::Security("verified target refused".to_owned()))
                },
            )
            .unwrap_err();
        assert!(matches!(refusal, HermesError::Security(_)), "{refusal}");
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "original\n");

        let outcome = ctx
            .path_policy
            .write_atomic_with_verified_target(
                Path::new("guarded.txt"),
                b"accepted\n",
                true,
                None,
                |_, previous| {
                    assert!(previous.is_none());
                    Ok(())
                },
            )
            .unwrap();
        assert!(outcome.path.ends_with("guarded.txt"));
        assert!(!outcome.created);
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "accepted\n");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn write_file_refuses_symlinked_targets_without_touching_the_destination() {
        use std::os::unix::fs::symlink;

        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        std::fs::write(directory.path().join("secret.txt"), "original secret\n").unwrap();
        symlink("secret.txt", directory.path().join("alias.txt")).unwrap();

        let error = WriteFileTool::new()
            .execute(
                json!({ "path": "alias.txt", "content": "replacement\n" }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert_eq!(
            std::fs::read_to_string(directory.path().join("secret.txt")).unwrap(),
            "original secret\n"
        );
    }

    #[tokio::test]
    async fn patch_file_rejects_placeholders_that_replace_real_values() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let target = directory.path().join("secrets.txt");
        let original = "api_key=real-secret\nmarker=[REDACTED]\n";
        std::fs::write(&target, original).unwrap();

        let error = PatchFileTool::new()
            .execute(
                json!({
                    "path": "secrets.txt",
                    "old_text": "real-secret",
                    "new_text": "[REDACTED]"
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(&error, HermesError::Validation(message) if message.contains("[REDACTED]")),
            "{error}"
        );
        assert_eq!(std::fs::read_to_string(&target).unwrap(), original);
    }

    #[tokio::test]
    async fn write_file_bounds_content_and_redaction_scan_sizes() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());

        let oversized = "x".repeat(usize::try_from(WRITE_FILE_MAX_BYTES).unwrap() + 1);
        let error = WriteFileTool::new()
            .execute(
                json!({ "path": "oversized.txt", "content": oversized }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(!directory.path().join("oversized.txt").exists());

        let existing = directory.path().join("large.txt");
        let file = std::fs::File::create(&existing).unwrap();
        file.set_len(WRITE_FILE_MAX_BYTES + 1).unwrap();
        drop(file);
        let error = WriteFileTool::new()
            .execute(
                json!({ "path": "large.txt", "content": "api_key=[REDACTED]\n" }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(
            std::fs::metadata(&existing).unwrap().len(),
            WRITE_FILE_MAX_BYTES + 1
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn read_file_rejects_non_regular_targets() {
        let directory = TempDir::new().unwrap();
        let target = directory.path().join("folder");
        std::fs::create_dir(&target).unwrap();
        let file = std::fs::File::open(&target).unwrap();
        let error = read_file_page(file, &target, 1, 10).unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
    }

    #[tokio::test]
    async fn read_file_serves_a_same_length_rewrite_frozen_to_the_file_clock() {
        // A rewrite within one filesystem clock step can keep both the size
        // and the mtime exactly as they were, so a cache keyed on those two
        // values would keep serving the stale bytes. `read_file` never
        // caches: it opens the file fresh on every call, so a length-
        // preserving rewrite with the timestamp pinned must be served at
        // once. The timestamps are compared relative to a value captured
        // after pinning, so the test never depends on wall-clock speed or
        // filesystem timestamp resolution.
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let live = directory.path().join("colors.txt");
        std::fs::write(&live, "cyan\n").unwrap();

        // Pin the file to a fixed timestamp so no rewrite in this test can
        // move the file clock.
        let frozen =
            std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
        let pin = |path: &Path| {
            let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
            let times = std::fs::FileTimes::new()
                .set_accessed(frozen)
                .set_modified(frozen);
            file.set_times(times).unwrap();
        };
        pin(&live);
        let pinned = std::fs::metadata(&live).unwrap();

        let tool = ReadFileTool::new();
        let first = tool
            .execute(json!({"path": "colors.txt"}), &ctx)
            .await
            .unwrap();
        assert_eq!(first.output, "1\tcyan");

        // Every rewrite keeps the same byte length and the pinned timestamp,
        // so only the bytes themselves distinguish successive reads.
        for color in ["gold", "pink", "cyan"] {
            std::fs::write(&live, format!("{color}\n")).unwrap();
            pin(&live);
            let settled = std::fs::metadata(&live).unwrap();
            assert_eq!(settled.len(), pinned.len());
            assert_eq!(settled.modified().ok(), pinned.modified().ok());
            let served = tool
                .execute(json!({"path": "colors.txt"}), &ctx)
                .await
                .unwrap();
            assert_eq!(served.output, format!("1\t{color}"));
            assert_eq!(served.metadata["lines_returned"], 1);
        }
    }

    #[tokio::test]
    async fn read_file_stops_cleanly_at_the_scan_bound() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let bounded = directory.path().join("bounded.txt");
        let sparse = std::fs::File::create(&bounded).unwrap();
        sparse
            .set_len(u64::try_from(MAX_READ_SCAN_BYTES).unwrap() + 1)
            .unwrap();
        drop(sparse);

        let result = ReadFileTool::new()
            .execute(json!({ "path": "bounded.txt" }), &ctx)
            .await
            .unwrap();
        assert_eq!(result.metadata["scan_truncated"], true);
        assert_eq!(result.metadata["file_truncated"], true);
        assert_eq!(result.metadata["total_lines"], 0);
        assert_eq!(result.metadata["truncated"], true);
    }

    #[tokio::test]
    async fn a_tail_read_past_the_scan_bound_reports_the_scan_truncation() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        // One byte past the scan bound: the tail's line count stops at the
        // same window a forward read scans, and the page reports the scan
        // truncation instead of streaming the whole file twice.
        let bounded = directory.path().join("bounded.log");
        let sparse = std::fs::File::create(&bounded).unwrap();
        sparse
            .set_len(u64::try_from(MAX_READ_SCAN_BYTES).unwrap() + 1)
            .unwrap();
        drop(sparse);

        let result = ReadFileTool::new()
            .execute(json!({ "path": "bounded.log", "offset": -3 }), &ctx)
            .await
            .unwrap();
        assert_eq!(result.metadata["scan_truncated"], true);
        assert_eq!(result.metadata["file_truncated"], true);
        assert_eq!(result.metadata["truncated"], true);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn read_file_rejects_fifos_without_blocking() {
        use std::process::Command;

        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let fifo = directory.path().join("pipe");
        let status = Command::new("mkfifo").arg(&fifo).status();
        if !status.is_ok_and(|status| status.success()) {
            eprintln!("mkfifo unavailable; skipping fifo regression check");
            return;
        }

        let result = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            ReadFileTool::new().execute(json!({ "path": "pipe" }), &ctx),
        )
        .await;
        let Ok(result) = result else {
            panic!("reading a fifo must not block");
        };
        let error = result.unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");

        let error = WriteFileTool::new()
            .execute(json!({ "path": "pipe", "content": "payload" }), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
    }

    #[tokio::test]
    async fn read_and_search_redact_private_key_blocks_without_hiding_certificates() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let begin = concat!("-----BEGIN ", "PRIVATE KEY-----\n");
        let end = concat!("-----END ", "PRIVATE KEY-----\n");
        let private_key = format!("header\n{begin}interior_key_marker\n{end}footer\n");
        std::fs::write(directory.path().join("embedded_key.txt"), private_key).unwrap();

        let page = ReadFileTool::new()
            .execute(
                json!({ "path": "embedded_key.txt", "offset": 3, "limit": 1 }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(page.output, "3\t[REDACTED]");
        assert!(!page.output.contains("interior_key_marker"));
        assert_eq!(page.metadata["total_lines"], 5);

        let footer_page = ReadFileTool::new()
            .execute(
                json!({ "path": "embedded_key.txt", "offset": 5, "limit": 1 }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(footer_page.output, "5\tfooter");

        let search = SearchFilesTool::new()
            .execute(
                json!({ "pattern": "interior_key_marker", "path": "embedded_key.txt" }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(search.metadata["hits"], 0);
        assert_eq!(search.output, "");

        let context_search = SearchFilesTool::new()
            .execute(
                json!({
                    "pattern": "^header$",
                    "path": "embedded_key.txt",
                    "context_lines": 5
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(context_search.metadata["hits"], 1);
        assert!(context_search.output.contains("header"));
        assert!(context_search.output.contains("footer"));
        assert!(!context_search.output.contains("interior_key_marker"));

        let certificate = concat!(
            "-----BEGIN CERTIFICATE-----\n",
            "visible_certificate_body\n",
            "-----END CERTIFICATE-----\n"
        );
        std::fs::write(directory.path().join("embedded_cert.txt"), certificate).unwrap();
        let certificate_page = ReadFileTool::new()
            .execute(
                json!({ "path": "embedded_cert.txt", "offset": 2, "limit": 1 }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(certificate_page.output, "2\tvisible_certificate_body");

        let certificate_search = SearchFilesTool::new()
            .execute(
                json!({ "pattern": "visible_certificate_body", "path": "embedded_cert.txt" }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(certificate_search.metadata["hits"], 1);
        assert!(
            certificate_search
                .output
                .contains("visible_certificate_body")
        );
    }

    #[tokio::test]
    async fn read_and_search_redact_private_key_blocks_padded_with_whitespace() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let leading = " ".repeat(700);
        let interior = " ".repeat(700);
        let begin = format!("{leading}-----BEGIN{interior}PRIVATE{interior}KEY-----\n");
        let end = format!("{leading}-----END{interior}PRIVATE{interior}KEY-----\n");
        let contents = format!("header\n{begin}padded_key_body\n{end}footer\n");
        std::fs::write(directory.path().join("padded_key.txt"), contents).unwrap();

        let page = ReadFileTool::new()
            .execute(
                json!({ "path": "padded_key.txt", "offset": 3, "limit": 1 }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(page.output, "3\t[REDACTED]");
        assert!(!page.output.contains("padded_key_body"));

        let search = SearchFilesTool::new()
            .execute(
                json!({ "pattern": "padded_key_body", "path": "padded_key.txt" }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(search.metadata["hits"], 0);
        assert!(!search.output.contains("padded_key_body"));
    }

    #[tokio::test]
    async fn read_and_search_redact_overlong_private_key_begin_armor() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let padding = "A".repeat(700);
        let begin = format!("-----BEGIN {padding}PRIVATE KEY-----\n");
        let end = concat!("-----END ", "PRIVATE KEY-----\n");
        let contents = format!("{begin}overlong_key_body\n{end}footer\n");
        std::fs::write(directory.path().join("overlong_key.txt"), contents).unwrap();

        let page = ReadFileTool::new()
            .execute(
                json!({ "path": "overlong_key.txt", "offset": 2, "limit": 1 }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(page.output, "2\t[REDACTED]");
        assert!(!page.output.contains("overlong_key_body"));

        let search = SearchFilesTool::new()
            .execute(
                json!({ "pattern": "overlong_key_body", "path": "overlong_key.txt" }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(search.metadata["hits"], 0);
        assert!(!search.output.contains("overlong_key_body"));
    }

    #[tokio::test]
    async fn read_file_redacts_secret_after_overlong_leading_private_key_armor_whitespace() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let begin = format!(
            "{}{}",
            " ".repeat(70_000),
            concat!("-----BEGIN ", "PRIVATE KEY-----")
        );
        let end = concat!("-----END ", "PRIVATE KEY-----");

        let lf_contents = format!("{begin}\nsecret_body\n{end}\nfooter\n");
        std::fs::write(
            directory.path().join("leading_whitespace_lf_key.txt"),
            lf_contents,
        )
        .unwrap();
        let page = ReadFileTool::new()
            .execute(
                json!({
                    "path": "leading_whitespace_lf_key.txt",
                    "offset": 2,
                    "limit": 1
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(page.output, "2\t[REDACTED]");

        let ff_begin = format!(
            "{}{}",
            "\x0C".repeat(70_000),
            concat!("-----BEGIN ", "PRIVATE KEY-----")
        );
        let ff_contents = format!("{ff_begin}\nsecret_ff_body\n{end}\nfooter\n");
        std::fs::write(
            directory.path().join("leading_formfeed_key.txt"),
            ff_contents,
        )
        .unwrap();
        let ff_page = ReadFileTool::new()
            .execute(
                json!({
                    "path": "leading_formfeed_key.txt",
                    "offset": 2,
                    "limit": 1
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(ff_page.output, "2\t[REDACTED]");
        let ff_search = SearchFilesTool::new()
            .execute(
                json!({ "pattern": "secret_ff_body", "path": "leading_formfeed_key.txt" }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(ff_search.metadata["hits"], 0);
        assert_eq!(ff_search.output, "");

        let cr_contents = format!("{begin}\rsecret_body\r{end}\rfooter\r");
        std::fs::write(
            directory.path().join("leading_whitespace_cr_key.txt"),
            cr_contents,
        )
        .unwrap();
        let page = ReadFileTool::new()
            .execute(
                json!({
                    "path": "leading_whitespace_cr_key.txt",
                    "offset": 1,
                    "limit": 1
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(page.output, "1\t[REDACTED]");
    }

    #[tokio::test]
    async fn read_file_redacts_secret_after_overlong_interior_private_key_armor_padding() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let begin = format!(
            "{}{}{}",
            concat!("-----BEGIN ", ""),
            "A".repeat(70_000),
            concat!(" PRIVATE ", "KEY-----")
        );
        let end = concat!("-----END ", "PRIVATE KEY-----");

        let lf_contents = format!("{begin}\nsecret_body\n{end}\nfooter\n");
        std::fs::write(
            directory.path().join("interior_padding_lf_key.txt"),
            lf_contents,
        )
        .unwrap();
        let page = ReadFileTool::new()
            .execute(
                json!({
                    "path": "interior_padding_lf_key.txt",
                    "offset": 2,
                    "limit": 1
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(page.output, "2\t[REDACTED]");

        let cr_contents = format!("{begin}\rsecret_body\r{end}\rfooter\r");
        std::fs::write(
            directory.path().join("interior_padding_cr_key.txt"),
            cr_contents,
        )
        .unwrap();
        let page = ReadFileTool::new()
            .execute(
                json!({
                    "path": "interior_padding_cr_key.txt",
                    "offset": 1,
                    "limit": 1
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(page.output, "1\t[REDACTED]");
    }

    #[tokio::test]
    async fn read_and_search_redact_nested_private_key_blocks() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let begin = concat!("-----BEGIN ", "PRIVATE KEY-----\n");
        let end = concat!("-----END ", "PRIVATE KEY-----\n");
        let contents =
            format!("{begin}outer-before\n{begin}inner\n{end}outer_after_marker\n{end}tail\n");
        std::fs::write(directory.path().join("nested_key.txt"), contents).unwrap();

        let page = ReadFileTool::new()
            .execute(
                json!({ "path": "nested_key.txt", "offset": 6, "limit": 1 }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(page.output, "6\t[REDACTED]");
        assert!(!page.output.contains("outer_after_marker"));

        let search = SearchFilesTool::new()
            .execute(
                json!({ "pattern": "outer_after_marker", "path": "nested_key.txt" }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(search.metadata["hits"], 0);
        assert!(!search.output.contains("outer_after_marker"));

        let tail = ReadFileTool::new()
            .execute(
                json!({ "path": "nested_key.txt", "offset": 8, "limit": 1 }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(tail.output, "8\ttail");
    }

    #[tokio::test]
    async fn read_and_search_redact_cr_only_private_key_blocks() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let contents = concat!(
            "header\r",
            "-----BEGIN ",
            "PRIVATE KEY-----\r",
            "secret_cr_body\r",
            "-----END ",
            "PRIVATE KEY-----\r",
            "footer\r"
        );
        std::fs::write(directory.path().join("cr_key.txt"), contents).unwrap();

        let page = ReadFileTool::new()
            .execute(json!({ "path": "cr_key.txt" }), &ctx)
            .await
            .unwrap();
        assert!(page.output.contains("[REDACTED]"), "{}", page.output);
        assert!(!page.output.contains("secret_cr_body"), "{}", page.output);

        let search = SearchFilesTool::new()
            .execute(
                json!({ "pattern": "secret_cr_body", "path": "cr_key.txt" }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(search.metadata["hits"], 0);
        assert!(!search.output.contains("secret_cr_body"));

        let header = SearchFilesTool::new()
            .execute(json!({ "pattern": "header", "path": "cr_key.txt" }), &ctx)
            .await
            .unwrap();
        assert_eq!(header.metadata["hits"], 1);
        assert_eq!(header.output, "cr_key.txt:1:header");

        let footer = SearchFilesTool::new()
            .execute(json!({ "pattern": "footer", "path": "cr_key.txt" }), &ctx)
            .await
            .unwrap();
        assert_eq!(footer.metadata["hits"], 1);
        assert_eq!(footer.output, "cr_key.txt:5:footer");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn hardlinked_files_are_refused_by_read_search_and_patch() {
        use std::os::unix::fs::MetadataExt;

        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let target = directory.path().join("hardlink-target.txt");
        let alias = directory.path().join("hardlink-alias.txt");
        let original = "needle hardlink_secret_marker\n";
        std::fs::write(&target, original).unwrap();
        std::fs::hard_link(&target, &alias).unwrap();
        assert_eq!(std::fs::metadata(&target).unwrap().nlink(), 2);

        let read_error = ReadFileTool::new()
            .execute(json!({ "path": "hardlink-alias.txt" }), &ctx)
            .await
            .unwrap_err();
        assert!(
            matches!(read_error, HermesError::Security(_)),
            "{read_error}"
        );

        let search = SearchFilesTool::new()
            .execute(json!({ "pattern": "hardlink_secret_marker" }), &ctx)
            .await
            .unwrap();
        assert_eq!(search.metadata["hits"], 0);
        assert!(!search.output.contains("hardlink_secret_marker"));

        let patch_error = PatchFileTool::new()
            .execute(
                json!({
                    "path": "hardlink-alias.txt",
                    "old_text": "hardlink_secret_marker",
                    "new_text": "changed"
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(patch_error, HermesError::Security(_)),
            "{patch_error}"
        );
        assert_eq!(std::fs::read_to_string(&target).unwrap(), original);
    }

    #[test]
    fn search_content_charges_bytes_before_rejecting_an_oversized_file() {
        let directory = TempDir::new().unwrap();
        let path = directory.path().join("oversized.txt");
        let file = File::create(&path).unwrap();
        file.set_len(SEARCH_MAX_FILE_BYTES + 1).unwrap();
        drop(file);

        let spec = SearchSpec::new(SearchTarget::Content, "needle", None, 0, false).unwrap();
        let regex = spec.regex.as_ref().unwrap();
        let secrets = SecretScope::in_memory();
        let mut bytes_scanned = 0_u64;
        let mut results = SearchResults::default();
        let flow = search_content_file(
            Path::new("oversized.txt"),
            File::open(&path).unwrap(),
            &spec,
            regex,
            &secrets,
            false,
            &mut bytes_scanned,
            &mut results,
        );

        assert!(flow.is_continue());
        assert_eq!(bytes_scanned, SEARCH_MAX_FILE_BYTES + 1);
        assert!(!results.truncated);
    }

    #[test]
    fn search_content_charges_partial_budget_reads_before_stopping() {
        let directory = TempDir::new().unwrap();
        let path = directory.path().join("partial-read.txt");
        std::fs::write(&path, "needle\n").unwrap();

        let spec = SearchSpec::new(SearchTarget::Content, "needle", None, 0, false).unwrap();
        let regex = spec.regex.as_ref().unwrap();
        let secrets = SecretScope::in_memory();
        let mut bytes_scanned = SEARCH_MAX_SCANNED_BYTES - 3;
        let mut results = SearchResults::default();
        let flow = search_content_file(
            Path::new("partial-read.txt"),
            File::open(&path).unwrap(),
            &spec,
            regex,
            &secrets,
            false,
            &mut bytes_scanned,
            &mut results,
        );

        assert!(flow.is_break());
        assert!(results.truncated);
        assert_eq!(bytes_scanned, SEARCH_MAX_SCANNED_BYTES + 1);
    }

    #[tokio::test]
    async fn read_file_redacts_literal_credentials_in_config_like_files() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let synthetic_value = "example_synthetic_value_123456";
        for name in ["app.yaml", "settings.toml", "service.ini"] {
            std::fs::write(
                directory.path().join(name),
                format!("api_key = \"{synthetic_value}\"\n"),
            )
            .unwrap();
            let result = ReadFileTool::new()
                .execute(json!({ "path": name }), &ctx)
                .await
                .unwrap();
            assert!(result.output.starts_with("1\t"), "{}", result.output);
            assert!(result.output.contains("api_key"), "{}", result.output);
            assert!(result.output.contains("[REDACTED]"), "{}", result.output);
            assert!(
                !result.output.contains(synthetic_value),
                "{}",
                result.output
            );
        }

        let cfg_password = "synthetic_cfg_password_3a7";
        std::fs::write(
            directory.path().join("service.cfg"),
            format!("password = \"{cfg_password}\"\n"),
        )
        .unwrap();
        let cfg_result = ReadFileTool::new()
            .execute(json!({ "path": "service.cfg" }), &ctx)
            .await
            .unwrap();
        assert!(
            cfg_result.output.starts_with("1\t"),
            "{}",
            cfg_result.output
        );
        assert!(
            cfg_result.output.contains("password"),
            "{}",
            cfg_result.output
        );
        assert!(
            cfg_result.output.contains("[REDACTED]"),
            "{}",
            cfg_result.output
        );
        assert!(
            !cfg_result.output.contains(cfg_password),
            "{}",
            cfg_result.output
        );
    }

    #[tokio::test]
    async fn search_files_redacts_config_lines_and_scope_values_in_hits_and_context() {
        let directory = TempDir::new().unwrap();
        let scope_secret = "synthetic_search_scope_secret_9f3";
        let config_secret = "synthetic_config_assignment_7c1";
        let cfg_password = "synthetic_cfg_password_3a7";
        std::fs::write(
            directory.path().join("app.yaml"),
            format!("before needle context\napi_key = \"{config_secret}\"\nneedle after\n"),
        )
        .unwrap();
        std::fs::write(
            directory.path().join("notes.txt"),
            format!("needle value {scope_secret}\nplain context\n"),
        )
        .unwrap();
        std::fs::write(
            directory.path().join("service.cfg"),
            format!("cfg needle\npassword = \"{cfg_password}\"\n"),
        )
        .unwrap();
        let ctx = context_with_secret(directory.path(), "SEARCH_SCOPE_TOKEN", scope_secret);

        let result = SearchFilesTool::new()
            .execute(json!({ "pattern": "needle", "context_lines": 3 }), &ctx)
            .await
            .unwrap();
        assert!(
            result.metadata["hits"]
                .as_u64()
                .is_some_and(|hits| hits >= 2),
            "{}",
            result.metadata
        );
        assert!(result.output.contains("cfg needle"), "{}", result.output);
        assert!(result.output.contains("[REDACTED]"), "{}", result.output);
        for forbidden in [scope_secret, config_secret, cfg_password] {
            assert!(
                !result.output.contains(forbidden),
                "search leaked {forbidden}: {}",
                result.output
            );
        }

        let broad = SearchFilesTool::new()
            .execute(json!({ "pattern": ".*", "context_lines": 2 }), &ctx)
            .await
            .unwrap();
        assert!(broad.output.contains("cfg needle"), "{}", broad.output);
        for forbidden in [scope_secret, config_secret, cfg_password] {
            assert!(
                !broad.output.contains(forbidden),
                "broad search leaked {forbidden}: {}",
                broad.output
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn workspace_local_symlinked_hermes_profiles_is_skipped_without_bricking_tools() {
        use std::os::unix::fs::symlink;

        let directory = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let outside_profiles = outside.path().join("profiles");
        std::fs::create_dir_all(outside_profiles.join("victim")).unwrap();
        std::fs::write(
            outside_profiles.join("victim/auth.json"),
            "outside needle secret marker\n",
        )
        .unwrap();
        for index in 0..=MAX_DISCOVERED_HERMES_PROFILES {
            std::fs::write(
                outside_profiles.join(format!("filler-{index:03}.txt")),
                "filler\n",
            )
            .unwrap();
        }
        std::fs::create_dir_all(directory.path().join(".hermes")).unwrap();
        symlink(&outside_profiles, directory.path().join(".hermes/profiles")).unwrap();
        std::fs::write(directory.path().join("notes.txt"), "ordinary needle\n").unwrap();
        let ctx = context(directory.path());

        assert!(
            file_safety_policy_for(directory.path(), &ctx.hermes_home).is_ok(),
            "untrusted workspace profiles must not brick the policy"
        );

        let read = ReadFileTool::new()
            .execute(json!({ "path": "notes.txt" }), &ctx)
            .await
            .unwrap();
        assert!(read.output.contains("ordinary needle"));

        WriteFileTool::new()
            .execute(
                json!({ "path": "created.txt", "content": "created needle\n" }),
                &ctx,
            )
            .await
            .unwrap();
        PatchFileTool::new()
            .execute(
                json!({
                    "path": "created.txt",
                    "old_text": "created",
                    "new_text": "patched"
                }),
                &ctx,
            )
            .await
            .unwrap();

        let search = SearchFilesTool::new()
            .execute(json!({ "pattern": "needle" }), &ctx)
            .await
            .unwrap();
        assert!(
            search.output.contains("patched needle"),
            "{}",
            search.output
        );
        assert!(
            !search.output.contains("outside needle secret marker"),
            "{}",
            search.output
        );
        assert!(!search.output.contains("victim"), "{}", search.output);

        let error = ReadFileTool::new()
            .execute(json!({ "path": ".hermes/profiles/victim/auth.json" }), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
    }

    #[test]
    fn workspace_local_non_directory_and_oversized_hermes_profiles_are_skipped() {
        let non_directory = TempDir::new().unwrap();
        std::fs::create_dir_all(non_directory.path().join(".hermes")).unwrap();
        std::fs::write(non_directory.path().join(".hermes/profiles"), "not a dir").unwrap();
        std::fs::write(non_directory.path().join("notes.txt"), "ordinary needle\n").unwrap();
        let hermes = HermesHome::new(non_directory.path(), "default").unwrap();
        assert!(
            file_safety_policy_for(non_directory.path(), &hermes).is_ok(),
            "a non-directory workspace profiles entry must be skipped"
        );
        assert_eq!(
            discover_direct_profiles(&non_directory.path().join(".hermes"), false).unwrap(),
            Vec::<PathBuf>::new()
        );

        let oversized = TempDir::new().unwrap();
        let profiles = oversized.path().join(".hermes/profiles");
        std::fs::create_dir_all(&profiles).unwrap();
        for index in 0..=MAX_DISCOVERED_HERMES_PROFILES {
            std::fs::write(profiles.join(format!("profile-{index:03}")), "filler").unwrap();
        }
        std::fs::write(oversized.path().join("notes.txt"), "ordinary needle\n").unwrap();
        let hermes = HermesHome::new(oversized.path(), "default").unwrap();
        assert!(
            file_safety_policy_for(oversized.path(), &hermes).is_ok(),
            "an oversized untrusted profiles tree must be skipped"
        );
        assert_eq!(
            discover_direct_profiles(&oversized.path().join(".hermes"), false).unwrap(),
            Vec::<PathBuf>::new()
        );
    }

    #[cfg(unix)]
    #[test]
    fn trusted_hermes_home_symlinked_profiles_fails_closed() {
        use std::os::unix::fs::symlink;

        let workspace = TempDir::new().unwrap();
        let home = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        std::fs::create_dir_all(outside.path().join("profiles/sibling")).unwrap();
        std::fs::write(
            outside.path().join("profiles/sibling/auth.json"),
            "outside sibling auth\n",
        )
        .unwrap();
        symlink(
            outside.path().join("profiles"),
            home.path().join("profiles"),
        )
        .unwrap();
        let hermes = HermesHome::new(home.path(), "default").unwrap();

        assert!(
            matches!(
                file_safety_policy_for(workspace.path(), &hermes),
                Err(OutboundPathDenial::IoError)
            ),
            "a trusted Hermes home with a symlinked profiles tree must fail closed"
        );
        assert_eq!(
            discover_direct_profiles(home.path(), true),
            Err(OutboundPathDenial::IoError)
        );
    }

    #[tokio::test]
    async fn embedded_cr_cannot_self_close_a_private_key_block() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let contents = concat!(
            "-----BEGIN RSA ",
            "PRIVATE KEY-----",
            "\r",
            "-----END RSA ",
            "PRIVATE KEY-----",
            "\n",
            "raw_key_body_marker\n",
            "footer\n"
        );
        std::fs::write(directory.path().join("embedded_cr_key.txt"), contents).unwrap();

        let page = ReadFileTool::new()
            .execute(
                json!({ "path": "embedded_cr_key.txt", "offset": 2, "limit": 1 }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(page.output, "2\t[REDACTED]");
        assert!(!page.output.contains("raw_key_body_marker"));

        let search = SearchFilesTool::new()
            .execute(
                json!({ "pattern": "raw_key_body_marker", "path": "embedded_cr_key.txt" }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(search.metadata["hits"], 0);
        assert!(!search.output.contains("raw_key_body_marker"));
    }

    #[tokio::test]
    async fn overlong_private_key_end_armor_is_symmetric_and_pair_specific() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let padding = "A".repeat(700);
        let begin = concat!("-----BEGIN ", "PRIVATE KEY-----\n");
        let end = format!("-----END {padding}PRIVATE KEY-----\n");
        let contents = format!("{begin}overlong_end_body\n{end}visible_after_end\n");
        std::fs::write(directory.path().join("overlong_end_key.txt"), contents).unwrap();

        let body = ReadFileTool::new()
            .execute(
                json!({ "path": "overlong_end_key.txt", "offset": 2, "limit": 1 }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(body.output, "2\t[REDACTED]");

        let footer = ReadFileTool::new()
            .execute(
                json!({ "path": "overlong_end_key.txt", "offset": 4, "limit": 1 }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(footer.output, "4\tvisible_after_end");

        let body_search = SearchFilesTool::new()
            .execute(
                json!({ "pattern": "overlong_end_body", "path": "overlong_end_key.txt" }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(body_search.metadata["hits"], 0);

        let certificate = format!(
            "-----BEGIN CERTIFICATE-----{padding} private note\nvisible_after_certificate\n"
        );
        std::fs::write(
            directory.path().join("overlong_certificate.txt"),
            certificate,
        )
        .unwrap();
        let certificate_page = ReadFileTool::new()
            .execute(
                json!({ "path": "overlong_certificate.txt", "offset": 2, "limit": 1 }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(certificate_page.output, "2\tvisible_after_certificate");
        let certificate_search = SearchFilesTool::new()
            .execute(
                json!({
                    "pattern": "visible_after_certificate",
                    "path": "overlong_certificate.txt"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(certificate_search.metadata["hits"], 1);
    }

    #[tokio::test]
    async fn read_file_redacts_scope_values_in_non_config_files_and_recognizes_credentials() {
        let directory = TempDir::new().unwrap();
        let scope_secret = "synthetic_non_config_secret_4b8";
        let ctx = context_with_secret(directory.path(), "NOTES_TOKEN", scope_secret);
        std::fs::write(
            directory.path().join("notes.txt"),
            format!("payload {scope_secret}\n"),
        )
        .unwrap();
        let result = ReadFileTool::new()
            .execute(json!({ "path": "notes.txt" }), &ctx)
            .await
            .unwrap();
        assert!(result.output.contains("[REDACTED]"), "{}", result.output);
        assert!(!result.output.contains(scope_secret), "{}", result.output);

        std::fs::write(directory.path().join("benign.txt"), "let token = 42;\n").unwrap();
        let empty_ctx = context(directory.path());
        let benign = ReadFileTool::new()
            .execute(json!({ "path": "benign.txt" }), &empty_ctx)
            .await
            .unwrap();
        assert_eq!(benign.output, "1\tlet token = 42;");

        for name in [
            ".netrc",
            ".npmrc",
            ".pypirc",
            ".git-credentials",
            ".pgpass",
            ".htpasswd",
            "service.cfg",
        ] {
            assert!(
                is_config_like_path(Path::new(name)),
                "{name} must be treated as a configuration-like credential file"
            );
        }
    }

    #[tokio::test]
    async fn read_and_search_preserve_source_declarations_while_redacting_secrets() {
        let directory = TempDir::new().unwrap();
        let scope_secret = "synthetic_source_scope_secret_2e1";
        let stripe_token = format!("sk_live_{}", "A".repeat(24));
        let source = concat!(
            "struct Credentials {\n",
            "    password: String,\n",
            "    api_key: String,\n",
            "}\n",
        );
        std::fs::write(
            directory.path().join("demo.rs"),
            format!(
                "{source}const SCOPE: &str = \"{scope_secret}\";\nconst STRIPE: &str = \"{stripe_token}\";\n"
            ),
        )
        .unwrap();
        std::fs::write(
            directory.path().join("app.yaml"),
            "password = \"synthetic_yaml_password_5d4\"\n",
        )
        .unwrap();

        let ctx = context_with_secret(directory.path(), "SOURCE_TOKEN", scope_secret);
        let page = ReadFileTool::new()
            .execute(json!({ "path": "demo.rs" }), &ctx)
            .await
            .unwrap();
        for (index, expected) in source.lines().enumerate() {
            assert!(
                page.output
                    .lines()
                    .nth(index)
                    .is_some_and(|line| line == format!("{}\t{expected}", index + 1)),
                "{}",
                page.output
            );
        }
        assert!(!page.output.contains(scope_secret), "{}", page.output);
        assert!(!page.output.contains(&stripe_token), "{}", page.output);
        assert_eq!(
            page.output.matches("[REDACTED]").count(),
            2,
            "{}",
            page.output
        );

        let struct_search = SearchFilesTool::new()
            .execute(
                json!({ "pattern": "password: String", "path": "demo.rs" }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(struct_search.metadata["hits"], 1);
        assert!(
            struct_search.output.contains("password: String"),
            "{}",
            struct_search.output
        );
        assert!(
            !struct_search.output.contains("[REDACTED]"),
            "{}",
            struct_search.output
        );

        // Matching runs on the redacted line, so the raw regex can never be
        // used as an oracle to confirm that a secret is present.
        for oracle_pattern in [scope_secret, stripe_token.as_str()] {
            let oracle = SearchFilesTool::new()
                .execute(
                    json!({ "pattern": oracle_pattern, "path": "demo.rs" }),
                    &ctx,
                )
                .await
                .unwrap();
            assert_eq!(oracle.metadata["hits"], 0, "{}", oracle.output);
            assert!(!oracle.output.contains(oracle_pattern), "{}", oracle.output);
        }

        let config_oracle = SearchFilesTool::new()
            .execute(
                json!({ "pattern": "synthetic_yaml_password_5d4", "path": "app.yaml" }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(
            config_oracle.metadata["hits"], 0,
            "{}",
            config_oracle.output
        );

        let config_search = SearchFilesTool::new()
            .execute(json!({ "pattern": "password", "path": "app.yaml" }), &ctx)
            .await
            .unwrap();
        assert_eq!(config_search.metadata["hits"], 1);
        assert!(
            config_search.output.contains("password = [REDACTED]"),
            "{}",
            config_search.output
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn search_files_files_mode_skips_multi_hardlinked_candidates() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let target = directory.path().join("files-hardlink-target.txt");
        let alias = directory.path().join("files-hardlink-alias.txt");
        std::fs::write(&target, "needle\n").unwrap();
        std::fs::hard_link(&target, &alias).unwrap();

        let result = SearchFilesTool::new()
            .execute(json!({ "pattern": "*", "target": "files" }), &ctx)
            .await
            .unwrap();
        assert_eq!(result.metadata["hits"], 0);
        assert!(
            !result.output.contains("files-hardlink"),
            "{}",
            result.output
        );
    }

    #[tokio::test]
    async fn fuzzy_patch_preserves_blank_and_eof_whitespace_after_terminated_needle() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());

        let blank = directory.path().join("blank.txt");
        std::fs::write(&blank, "alpha   \n   \nnext\n").unwrap();
        PatchFileTool::new()
            .execute(
                json!({
                    "path": "blank.txt",
                    "old_text": "alpha\n",
                    "new_text": "BETA\n"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(&blank).unwrap(),
            "BETA\n   \nnext\n"
        );

        let eof = directory.path().join("eof-whitespace.txt");
        std::fs::write(&eof, "alpha   \n   ").unwrap();
        PatchFileTool::new()
            .execute(
                json!({
                    "path": "eof-whitespace.txt",
                    "old_text": "alpha\n",
                    "new_text": "BETA\n"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(std::fs::read_to_string(&eof).unwrap(), "BETA\n   ");
    }

    #[tokio::test]
    async fn patch_placeholder_guard_uses_the_replaced_region() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let target = directory.path().join("region.txt");
        let original = "keeper=[REDACTED]\napi_key=real-secret\n";
        std::fs::write(&target, original).unwrap();

        let error = PatchFileTool::new()
            .execute(
                json!({
                    "path": "region.txt",
                    "old_text": "api_key=real-secret",
                    "new_text": "api_key=[REDACTED]"
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(&error, HermesError::Validation(message) if message.contains("[REDACTED]")),
            "{error}"
        );
        assert_eq!(std::fs::read_to_string(&target).unwrap(), original);

        PatchFileTool::new()
            .execute(
                json!({
                    "path": "region.txt",
                    "old_text": "keeper=[REDACTED]",
                    "new_text": "keeper=[REDACTED] updated"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(&target).unwrap(),
            "keeper=[REDACTED] updated\napi_key=real-secret\n"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn search_files_accepts_canonical_workspace_root_spellings() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        std::fs::create_dir(directory.path().join("sub")).unwrap();
        std::fs::write(
            directory.path().join("sub/needle.txt"),
            "needle canonical root\n",
        )
        .unwrap();

        let result = SearchFilesTool::new()
            .execute(json!({ "pattern": "needle", "path": "sub/.." }), &ctx)
            .await
            .unwrap();
        assert_eq!(result.metadata["hits"], 1);
        assert!(
            result.output.contains("sub/needle.txt"),
            "{}",
            result.output
        );
    }

    #[test]
    fn a_write_to_a_guarded_file_prepares_an_approval_showing_the_change() {
        let directory = TempDir::new().unwrap_or_else(|error| panic!("temp dir: {error}"));
        let ctx = context(directory.path());
        let prepared = WriteFileTool::new()
            .prepare_approval(&json!({"path": "AGENTS.md", "content": "new rule\n"}), &ctx)
            .unwrap_or_else(|error| panic!("prepare approval: {error}"))
            .unwrap_or_else(|| panic!("a guarded write must be prepared"));

        assert_eq!(prepared.summary_fields["kind"], "file_write");
        assert_eq!(
            prepared.summary_fields["pattern_key"],
            "protected_instruction_file"
        );
        assert!(
            prepared.summary_fields["description"]
                .as_str()
                .is_some_and(|text| text.contains("AGENTS.md"))
        );
        assert!(
            prepared.summary_fields["preview"]
                .as_str()
                .is_some_and(|text| text.starts_with("write_file (new file)"))
        );
        assert!(
            prepared.summary_fields["file_diff"]["diff"]
                .as_str()
                .is_some_and(|diff| diff.ends_with("+new rule"))
        );
        assert!(!prepared.routine_offer);
        // The gate only prepares: the file is written once the call is approved.
        assert!(!directory.path().join("AGENTS.md").exists());
    }

    #[test]
    fn a_patch_of_a_guarded_file_prepares_an_approval_with_its_diff() {
        let directory = TempDir::new().unwrap_or_else(|error| panic!("temp dir: {error}"));
        let ctx = context(directory.path());
        std::fs::write(directory.path().join("SOUL.md"), "# rules\n- keep\n")
            .unwrap_or_else(|error| panic!("write guarded file: {error}"));
        let prepared = PatchFileTool::new()
            .prepare_approval(
                &json!({"path": "SOUL.md", "old_text": "- keep", "new_text": "- drop"}),
                &ctx,
            )
            .unwrap_or_else(|error| panic!("prepare approval: {error}"))
            .unwrap_or_else(|| panic!("a guarded patch must be prepared"));

        assert_eq!(
            prepared.summary_fields["pattern_key"],
            "protected_instruction_file"
        );
        assert!(
            prepared.summary_fields["preview"]
                .as_str()
                .is_some_and(|text| text.starts_with("patch (replace) "))
        );
        assert!(
            prepared.summary_fields["file_diff"]["diff"]
                .as_str()
                .is_some_and(|diff| diff.contains("-- keep\n+- drop"))
        );
        assert_eq!(
            std::fs::read_to_string(directory.path().join("SOUL.md"))
                .unwrap_or_else(|error| panic!("read guarded file: {error}")),
            "# rules\n- keep\n"
        );
    }

    #[test]
    fn an_ordinary_or_malformed_file_write_prepares_no_approval() {
        let directory = TempDir::new().unwrap_or_else(|error| panic!("temp dir: {error}"));
        let ctx = context(directory.path());
        for args in [
            json!({"path": "notes.txt", "content": "x"}),
            json!({"path": "notes.md"}),
            json!({"path": 7, "content": "x"}),
            json!({"content": "x"}),
        ] {
            assert!(
                WriteFileTool::new()
                    .prepare_approval(&args, &ctx)
                    .unwrap_or_else(|error| panic!("prepare approval: {error}"))
                    .is_none(),
                "{args}"
            );
        }
        assert!(
            PatchFileTool::new()
                .prepare_approval(
                    &json!({"path": "notes.txt", "old_text": "a", "new_text": "b"}),
                    &ctx,
                )
                .unwrap_or_else(|error| panic!("prepare approval: {error}"))
                .is_none()
        );
    }

    #[tokio::test]
    async fn search_files_rejects_oversized_and_repetition_amplified_regexes() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        std::fs::write(directory.path().join("sample.txt"), "hello world\n").unwrap();

        let exact_limit = "a".repeat(SEARCH_MAX_PATTERN_BYTES);
        assert!(SearchSpec::new(SearchTarget::Content, &exact_limit, None, 0, false).is_ok());

        let oversized = "a".repeat(SEARCH_MAX_PATTERN_BYTES + 1);
        let oversized_err = SearchFilesTool::new()
            .execute(json!({ "pattern": oversized }), &ctx)
            .await
            .unwrap_err();
        assert!(
            matches!(&oversized_err, HermesError::Tool(message) if message.contains("1024")),
            "{oversized_err}"
        );

        let amplified_err = SearchFilesTool::new()
            .execute(json!({ "pattern": "a{500}{500}" }), &ctx)
            .await
            .unwrap_err();
        assert!(
            matches!(&amplified_err, HermesError::Tool(message) if message.contains("invalid search regex")),
            "{amplified_err}"
        );

        let deeply_nested = format!("{}{}", "(".repeat(80), ")".repeat(80));
        let nested_err = SearchFilesTool::new()
            .execute(json!({ "pattern": deeply_nested }), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(&nested_err, HermesError::Tool(_)), "{nested_err}");
    }

    #[tokio::test]
    async fn search_end_anchored_patterns_match_crlf_and_lf_files() {
        let directory = TempDir::new().unwrap();
        std::fs::write(
            directory.path().join("win.txt"),
            b"alpha one\r\nbeta two\r\n",
        )
        .unwrap();
        std::fs::write(directory.path().join("unix.txt"), b"alpha one\nbeta two\n").unwrap();
        let ctx = context(directory.path());

        for pattern in ["one$", "^beta two$"] {
            let result = SearchFilesTool::new()
                .execute(
                    json!({"pattern": pattern, "path": ".", "target": "content"}),
                    &ctx,
                )
                .await
                .unwrap();
            assert_eq!(result.metadata["hits"], 2, "{pattern}: {}", result.output);
            assert!(
                result.output.contains("win.txt"),
                "{pattern}: {}",
                result.output
            );
            assert!(
                result.output.contains("unix.txt"),
                "{pattern}: {}",
                result.output
            );
            assert!(
                !result.output.contains('\r'),
                "{pattern}: {}",
                result.output
            );
        }
    }

    #[tokio::test]
    async fn a_search_pattern_naming_cr_matches_only_the_crlf_row() {
        let directory = TempDir::new().unwrap();
        std::fs::write(
            directory.path().join("win.txt"),
            b"alpha one\r\nbeta two\r\n",
        )
        .unwrap();
        std::fs::write(directory.path().join("unix.txt"), b"alpha one\nbeta two\n").unwrap();
        let ctx = context(directory.path());

        for pattern in [r"two\r$", r"two\x{0D}$", r"two\u000D$", r"two[\r]$"] {
            let result = SearchFilesTool::new()
                .execute(
                    json!({"pattern": pattern, "path": ".", "target": "content"}),
                    &ctx,
                )
                .await
                .unwrap();
            assert_eq!(result.metadata["hits"], 1, "{pattern}: {}", result.output);
            assert!(
                result.output.contains("win.txt"),
                "{pattern}: {}",
                result.output
            );
            assert!(
                !result.output.contains("unix.txt"),
                "{pattern}: {}",
                result.output
            );
            assert!(
                result.output.contains("beta two"),
                "{pattern}: {}",
                result.output
            );
            assert!(
                !result.output.contains('\r'),
                "{pattern}: {}",
                result.output
            );
        }
    }

    #[tokio::test]
    async fn exact_eof_replacement_preserves_caller_requested_trailing_newlines() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        for (name, new_text, expected) in
            [("lf.txt", "B\n", "aB\n"), ("crlf.txt", "B\r\n", "aB\r\n")]
        {
            let path = directory.path().join(name);
            std::fs::write(&path, "ab").unwrap();

            let result = PatchFileTool::new()
                .execute(
                    json!({"path": name, "old_text": "b", "new_text": new_text}),
                    &ctx,
                )
                .await
                .unwrap();
            assert_eq!(result.metadata["fuzzy"], false);
            assert_eq!(std::fs::read_to_string(&path).unwrap(), expected);
        }
    }

    #[tokio::test]
    async fn overlapping_whole_line_matches_are_ambiguous_before_deoverlap() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let path = directory.path().join("overlap.txt");
        let original = "a  \na  \na  \n";
        std::fs::write(&path, original).unwrap();

        let error = PatchFileTool::new()
            .execute(
                json!({"path": "overlap.txt", "old_text": "a\na\n", "new_text": "X\nX\n"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("occurs 2 times"), "{error}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original);

        let result = PatchFileTool::new()
            .execute(
                json!({
                    "path": "overlap.txt",
                    "old_text": "a\na\n",
                    "new_text": "X\nX\n",
                    "replace_all": true
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(result.metadata["replacements"], 1);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "X\nX\na  \n");
    }

    #[tokio::test]
    async fn whole_line_edit_lands_on_an_unterminated_last_line() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let path = directory.path().join("last.txt");
        std::fs::write(&path, "a\n  b  ").unwrap();

        let result = PatchFileTool::new()
            .execute(
                json!({"path": "last.txt", "old_text": "b\n", "new_text": "B\n"}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(result.metadata["replacements"], 1);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "a\n  B");
    }

    #[tokio::test]
    async fn every_whole_line_copy_counts_including_unterminated_last_line() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let path = directory.path().join("copies.txt");
        std::fs::write(&path, "a\nfoo\na").unwrap();

        let error = PatchFileTool::new()
            .execute(
                json!({"path": "copies.txt", "old_text": "a\n", "new_text": "X\n"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("ambiguous"), "{error}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "a\nfoo\na");

        let result = PatchFileTool::new()
            .execute(
                json!({
                    "path": "copies.txt",
                    "old_text": "a\n",
                    "new_text": "X\n",
                    "replace_all": true
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(result.metadata["replacements"], 2);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "X\nfoo\nX");
    }

    #[tokio::test]
    async fn crlf_file_counts_an_unterminated_final_copy_and_keeps_its_endings() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let path = directory.path().join("crlf-copies.txt");
        std::fs::write(&path, b"a\r\nfoo\r\na").unwrap();

        let error = PatchFileTool::new()
            .execute(
                json!({"path": "crlf-copies.txt", "old_text": "a\n", "new_text": "X\n"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("occurs 2 times"), "{error}");

        let result = PatchFileTool::new()
            .execute(
                json!({
                    "path": "crlf-copies.txt",
                    "old_text": "a\n",
                    "new_text": "X\n",
                    "replace_all": true
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(result.metadata["replacements"], 2);
        assert_eq!(std::fs::read(&path).unwrap(), b"X\r\nfoo\r\nX".to_vec());
    }

    #[tokio::test]
    async fn whole_line_ambiguity_counts_leading_and_trailing_space_copies() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let path = directory.path().join("copies.txt");
        std::fs::write(&path, " a \nfoo\na \n\na \nb\n").unwrap();

        let error = PatchFileTool::new()
            .execute(
                json!({"path": "copies.txt", "old_text": "a\n", "new_text": "X\n"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("ambiguous"), "{error}");
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            " a \nfoo\na \n\na \nb\n"
        );

        let result = PatchFileTool::new()
            .execute(
                json!({
                    "path": "copies.txt",
                    "old_text": "a\n",
                    "new_text": "X\n",
                    "replace_all": true
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(result.metadata["replacements"], 3);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            " X\nfoo\nX\n\nX\nb\n"
        );
    }

    #[test]
    fn a_newline_search_does_not_match_an_empty_file() {
        assert_eq!(exact_matches_with_unterminated("", "\n").len(), 0);
    }

    #[tokio::test]
    async fn added_lines_inherit_an_indented_unterminated_last_line() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let path = directory.path().join("indent.txt");
        std::fs::write(&path, "def f():\n    return 1").unwrap();

        PatchFileTool::new()
            .execute(
                json!({
                    "path": "indent.txt",
                    "old_text": "return 1\n",
                    "new_text": "x = 2\nreturn x\n"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "def f():\n    x = 2\n    return x"
        );
    }

    #[tokio::test]
    async fn a_resent_whole_line_edit_does_not_take_a_similar_line() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let path = directory.path().join("timeouts.txt");
        std::fs::write(&path, "timeout_read = 30\nmid\ntimeout_send = 30\nend\n").unwrap();

        PatchFileTool::new()
            .execute(
                json!({
                    "path": "timeouts.txt",
                    "old_text": "timeout_read = 30\n",
                    "new_text": "x = 1\n"
                }),
                &ctx,
            )
            .await
            .unwrap();
        let landed = std::fs::read_to_string(&path).unwrap();
        let error = PatchFileTool::new()
            .execute(
                json!({
                    "path": "timeouts.txt",
                    "old_text": "timeout_read = 30\n",
                    "new_text": "x = 1\n"
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("not found"), "{error}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), landed);
    }

    #[tokio::test]
    async fn explicit_crlf_whole_line_pattern_leaves_no_stray_cr_at_eof() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let path = directory.path().join("crlf.txt");
        std::fs::write(&path, b"a\r\nlast").unwrap();

        PatchFileTool::new()
            .execute(
                json!({
                    "path": "crlf.txt",
                    "old_text": "last\r\n",
                    "new_text": "LAST\r\n"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"a\r\nLAST".to_vec());
    }

    struct ModalUtf16Terminal {
        local: LocalTerminal,
    }

    #[async_trait::async_trait]
    impl TerminalBackend for ModalUtf16Terminal {
        fn kind(&self) -> hermes_core::TerminalBackendKind {
            hermes_core::TerminalBackendKind::Modal
        }

        async fn execute(
            &self,
            req: &hermes_terminal::ExecRequest,
        ) -> hermes_core::HermesResult<hermes_terminal::ExecOutput> {
            self.local.execute(req).await
        }
    }

    fn context_with_terminal(root: &Path, terminal: Arc<dyn TerminalBackend>) -> ToolContext {
        let mut ctx = context(root);
        ctx.terminal = terminal;
        ctx
    }

    fn utf16le(text: &str) -> Vec<u8> {
        let mut bytes = vec![0xFF, 0xFE];
        for unit in text.encode_utf16() {
            bytes.extend_from_slice(&unit.to_le_bytes());
        }
        bytes
    }

    fn utf16be(text: &str) -> Vec<u8> {
        let mut bytes = vec![0xFE, 0xFF];
        for unit in text.encode_utf16() {
            bytes.extend_from_slice(&unit.to_be_bytes());
        }
        bytes
    }

    fn decode_utf16le(bytes: &[u8]) -> String {
        assert_eq!(bytes.get(..2), Some(&[0xFF, 0xFE][..]));
        let units = bytes[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| u16::from_le_bytes(pair))
            .collect::<Vec<_>>();
        String::from_utf16(&units).unwrap()
    }

    #[tokio::test]
    async fn patch_keeps_utf16le_and_its_single_mark() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let path = directory.path().join("powershell.txt");
        std::fs::write(&path, utf16le("alpha\nbeta\n")).unwrap();

        PatchFileTool::new()
            .execute(
                json!({"path": "powershell.txt", "old_text": "alpha\n", "new_text": "ALPHA\n"}),
                &ctx,
            )
            .await
            .unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(decode_utf16le(&bytes), "ALPHA\nbeta\n");
        assert_eq!(bytes.get(..2), Some(&[0xFF, 0xFE][..]));
    }

    #[tokio::test]
    async fn patch_keeps_utf16be_and_its_single_mark() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let path = directory.path().join("big-endian.txt");
        std::fs::write(&path, utf16be("alpha\nbeta\n")).unwrap();

        PatchFileTool::new()
            .execute(
                json!({"path": "big-endian.txt", "old_text": "beta\n", "new_text": "BETA\n"}),
                &ctx,
            )
            .await
            .unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(bytes.get(..2), Some(&[0xFE, 0xFF][..]));
        let units = bytes[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| u16::from_be_bytes(pair))
            .collect::<Vec<_>>();
        assert_eq!(String::from_utf16(&units).unwrap(), "alpha\nBETA\n");
    }

    #[tokio::test]
    async fn write_file_preserves_an_existing_utf16_mark() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let path = directory.path().join("registry.reg");
        std::fs::write(&path, utf16le("old\n")).unwrap();

        WriteFileTool::new()
            .execute(json!({"path": "registry.reg", "content": "new\n"}), &ctx)
            .await
            .unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(decode_utf16le(&bytes), "new\n");
        assert_eq!(
            bytes
                .iter()
                .fold(0_usize, |count, &byte| count + usize::from(byte == 0xFF)),
            1
        );
        assert_eq!(bytes.get(..2), Some(&[0xFF, 0xFE][..]));
    }

    #[tokio::test]
    async fn write_file_fails_closed_when_the_existing_target_cannot_be_probed() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let path = directory.path().join("not-a-regular-file");
        std::fs::create_dir(&path).unwrap();

        let error = WriteFileTool::new()
            .execute(
                json!({"path": "not-a-regular-file", "content": "must not be written"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("could not be probed"), "{error}");
        assert!(path.is_dir());
    }

    #[tokio::test]
    async fn write_file_keeps_existing_utf16_crlf_crlf() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let path = directory.path().join("crlf-registry.reg");
        std::fs::write(&path, utf16le("old\r\n")).unwrap();

        WriteFileTool::new()
            .execute(
                json!({"path": "crlf-registry.reg", "content": "one\ntwo\n"}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(
            decode_utf16le(&std::fs::read(&path).unwrap()),
            "one\r\ntwo\r\n"
        );
    }

    #[tokio::test]
    async fn read_file_decodes_utf16_and_names_the_encoding() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        std::fs::write(directory.path().join("notepad.txt"), utf16le("one\ntwo\n")).unwrap();

        let result = ReadFileTool::new()
            .execute(json!({"path": "notepad.txt"}), &ctx)
            .await
            .unwrap();
        assert_eq!(result.output, "1\tone\n2\ttwo");
        assert_eq!(result.metadata["encoding"], "utf-16-le");
        assert_eq!(result.metadata["utf16_bom"], true);
        assert!(
            result.metadata["transcoding_note"]
                .as_str()
                .unwrap()
                .contains("keep the file UTF-16")
        );
    }

    #[tokio::test]
    async fn byte_hostile_backend_never_gets_raw_utf16_patch_bytes() {
        let directory = TempDir::new().unwrap();
        let terminal: Arc<dyn TerminalBackend> = Arc::new(ModalUtf16Terminal {
            local: LocalTerminal::new(directory.path().to_path_buf()),
        });
        let ctx = context_with_terminal(directory.path(), terminal);
        let path = directory.path().join("modal.txt");
        let original = utf16le("alpha\n");
        std::fs::write(&path, &original).unwrap();

        let error = PatchFileTool::new()
            .execute(
                json!({"path": "modal.txt", "old_text": "alpha\n", "new_text": "beta\n"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("cannot carry UTF-16"), "{error}");
        assert_eq!(std::fs::read(&path).unwrap(), original);
    }

    #[tokio::test]
    async fn byte_hostile_backend_converts_a_utf16_write_to_utf8() {
        let directory = TempDir::new().unwrap();
        let terminal: Arc<dyn TerminalBackend> = Arc::new(ModalUtf16Terminal {
            local: LocalTerminal::new(directory.path().to_path_buf()),
        });
        let ctx = context_with_terminal(directory.path(), terminal);
        let path = directory.path().join("modal-write.txt");
        std::fs::write(&path, utf16le("old\n")).unwrap();

        WriteFileTool::new()
            .execute(json!({"path": "modal-write.txt", "content": "new\n"}), &ctx)
            .await
            .unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"new\n".to_vec());
    }

    #[tokio::test]
    async fn patch_refuses_a_copied_mask_over_a_hidden_scope_value() {
        let directory = TempDir::new().unwrap();
        let secret = "synthetic_scope_patch_value_7c2";
        let ctx = context_with_secret(directory.path(), "PATCH_TOKEN", secret);
        let path = directory.path().join("app.conf");
        let original = format!("api_key = {secret}\nnext = 1\n");
        std::fs::write(&path, &original).unwrap();

        let error = PatchFileTool::new()
            .execute(
                json!({
                    "path": "app.conf",
                    "old_text": "api_key = [REDACTED]\nnext = 1\n",
                    "new_text": "api_key = [REDACTED]\nnext = 2\n"
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        let rendered = error.to_string();
        assert!(
            rendered.contains(crate::file_masks::HIDDEN_VALUE_PREFIX),
            "{rendered}"
        );
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(!rendered.contains(secret), "{rendered}");
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            original,
            "a refused patch leaves the file unchanged"
        );
    }

    #[tokio::test]
    async fn patch_edits_literal_mask_text_in_a_file() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let path = directory.path().join("notes.md");
        std::fs::write(&path, "note = [REDACTED]\n").unwrap();

        PatchFileTool::new()
            .execute(
                json!({
                    "path": "notes.md",
                    "old_text": "note = [REDACTED]\n",
                    "new_text": "note = kept\n"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "note = kept\n",
            "literal placeholder text is ordinary editable text"
        );
    }
}
