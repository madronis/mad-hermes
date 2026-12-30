//! Fail-closed path validation for outbound media replies and uploads.

#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]

use std::collections::VecDeque;
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::io::ErrorKind;
#[cfg(any(unix, windows))]
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use hermes_core::{HermesError, SecretScope};

use crate::Redactor;
use crate::approval::{
    SENSITIVE_CREDENTIAL_FILES, SENSITIVE_HERMES_HOME_FILES, SENSITIVE_HOME_DIRS,
    SENSITIVE_SHELL_RC_FILES,
};

/// Default maximum number of bytes inspected by an outbound upload scan.
pub const DEFAULT_MAX_UPLOAD_SCAN_BYTES: usize = 4 * 1024 * 1024;

/// Hard upper bound for a caller-selected outbound upload scan limit.
pub const MAX_UPLOAD_SCAN_CAP_BYTES: usize = 32 * 1024 * 1024;

/// Maximum distance between a `BEGIN` prefix and its closing armor line.
const PEM_PRIVATE_KEY_HEADER_WINDOW: usize = 256;

/// `/dev` child names that are blocked; entries ending in `*` are ASCII prefix
/// matches (e.g. `tty*` covers `/dev/tty0` and `/dev/ttyUSB0`). The exact
/// lowercase `/dev/null` spelling is exempted by the classifier before this
/// list is consulted.
const BLOCKED_DEV_CHILD_PREFIXES: &[&str] = &[
    "pts",
    "ptmx",
    "tty*",
    "fd",
    "mem",
    "kmem",
    "port",
    "kmsg",
    "sd*",
    "nvme*",
    "vd*",
    "hd*",
    "loop*",
    "dm-*",
    "md*",
    "nbd*",
    "mapper",
    "fuse",
    "kvm",
    "shm",
    "watchdog*",
    "zero",
    "random",
    "urandom",
    "full",
    "null",
    "stdin",
    "stdout",
    "stderr",
    "console",
];

/// Case-insensitive project dotenv basenames whose contents may hold credentials.
///
/// Every name that starts with `.env` or `.op.env` is one, so a backup
/// (`.env.backup`, `.op.env.bak`) and a name with a second part
/// (`.env.production.local`, `.op.env.local`) are denied too, unless the
/// whole name is one of [`SAFE_ENV_TEMPLATE_BASENAMES`].
const PROJECT_DOTENV_BASENAMES: &[&str] = &[".env", ".op.env"];

/// Template basenames that are safe to read and write outside credential roots.
const SAFE_DOTENV_TEMPLATE_BASENAMES: &[&str] = &[".env.example", ".env.sample", ".env.template"];

/// Env template basenames that hold placeholders instead of credentials, for
/// `.env` and for `.op.env` files.
const SAFE_ENV_TEMPLATE_BASENAMES: &[&str] = &[
    ".env.example",
    ".env.sample",
    ".env.template",
    ".env.dist",
    ".op.env.example",
    ".op.env.sample",
    ".op.env.template",
];

const CREDENTIAL_NAME_GLOBS: &[&str] = &[
    ".env*",
    ".envrc",
    ".op.env",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa*",
    "id_dsa*",
    "id_ecdsa*",
    "id_ed25519*",
    "*_history",
];

const HERMES_CREDENTIAL_FILES: &[&str] = &[
    "auth.json",
    "auth.lock",
    "credentials",
    ".anthropic_oauth.json",
    "auth/google_oauth.json",
    "webhook_subscriptions.json",
    "proxy_token",
    "bws_cache.json",
    "bws_cache.enc.json",
    "op_cache.json",
    "photon-sidecar.json",
    "google_token.json",
    "google_client_secret.json",
    "google_oauth_pending.json",
];

const HERMES_CREDENTIAL_FILE_GLOBS: &[&str] = &[
    "auth.json.*",
    ".proxy_token.*.tmp",
    "state.db*",
    "kanban.db*",
];

const HERMES_CREDENTIAL_DIRS: &[&str] = &[
    "mcp-tokens",
    "vault",
    "webapp",
    "sessions",
    "browser-profile",
    "browser-profiles",
    "pairing",
    "platforms/pairing",
    "whatsapp/session",
    "platforms/whatsapp/session",
    "matrix/store",
    "platforms/matrix/store",
    "backend_migration",
    "skills/.hub",
];

const HERMES_CACHE_FILES: &[&str] = &["bws_cache.json", "bws_cache.enc.json", "op_cache.json"];

/// Filesystem roots against which outbound paths are checked.
///
/// The policy never discovers roots from process environment variables. Callers
/// provide every home and every active, root, or sibling-profile Hermes home so
/// validation is deterministic and cannot silently omit another profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutboundSafetyPolicy {
    homes: Vec<PathBuf>,
    hermes_roots: Vec<PathBuf>,
}

impl OutboundSafetyPolicy {
    /// Build a policy from explicit operator homes and Hermes profile homes.
    ///
    /// Configured roots are lexically normalized and any exact Windows
    /// local-drive verbatim prefix is removed, so a root that came from
    /// `std::fs::canonicalize` (`\\?\C:\Users\runner`) still matches the plain
    /// drive form (`C:\Users\runner`) that resolved candidates and raw caller
    /// paths use.
    pub fn new<H, R>(homes: H, hermes_roots: R) -> Self
    where
        H: IntoIterator,
        H::Item: Into<PathBuf>,
        R: IntoIterator,
        R::Item: Into<PathBuf>,
    {
        Self {
            homes: homes
                .into_iter()
                .map(Into::into)
                .map(|path| lexical_normalize(&strip_windows_verbatim_drive(&path)))
                .collect(),
            hermes_roots: hermes_roots
                .into_iter()
                .map(Into::into)
                .map(|path| lexical_normalize(&strip_windows_verbatim_drive(&path)))
                .collect(),
        }
    }

    /// Build a policy from operator homes and explicit active, root, and sibling profiles.
    pub fn from_profile_homes<H, S>(
        homes: H,
        active_profile_home: impl Into<PathBuf>,
        root_profile_home: impl Into<PathBuf>,
        sibling_profile_homes: S,
    ) -> Self
    where
        H: IntoIterator,
        H::Item: Into<PathBuf>,
        S: IntoIterator,
        S::Item: Into<PathBuf>,
    {
        let mut hermes_roots = vec![active_profile_home.into(), root_profile_home.into()];
        hermes_roots.extend(sibling_profile_homes.into_iter().map(Into::into));
        Self::new(homes, hermes_roots)
    }

    /// Validate a path used by an outbound media reply.
    ///
    /// Device and process pseudo-files, broad roots, protected credential
    /// paths, credential-like filenames, and UNC or drive-relative spellings
    /// are refused. Both the supplied lexical path and its resolved form are
    /// checked. When the leaf does not exist yet, the deepest existing ancestor
    /// is canonicalized and the missing components are appended. Dangling links
    /// and filesystem failures are refused rather than treated as new paths.
    /// Every intermediate symbolic-link hop is classified before resolution, so
    /// a chain that passes through a blocked device is refused even when its
    /// final target is exempt. On Unix, existing special files are refused
    /// except for `/dev/null`.
    pub fn check_outbound_path(&self, raw_path: &Path) -> Result<PathBuf, OutboundPathDenial> {
        validate_raw_path(raw_path)?;
        Self::check_candidate(raw_path, &self.homes, &self.hermes_roots)?;

        let normalized = absolute_normalized(raw_path)?;
        Self::check_candidate(&normalized, &self.homes, &self.hermes_roots)?;

        check_intermediate_symlink_hops(&normalized, false)?;
        let resolved = resolve_through_existing_ancestor(&normalized)?;
        Self::check_candidate(&resolved, &self.homes, &self.hermes_roots)?;
        #[cfg(unix)]
        check_special_file_target(&resolved)?;
        let canonical_homes = canonical_roots(&self.homes)?;
        let canonical_hermes_roots = canonical_roots(&self.hermes_roots)?;
        Self::check_candidate(&resolved, &canonical_homes, &canonical_hermes_roots)?;
        Ok(resolved)
    }

    /// Validate an outbound upload and require an existing regular file.
    ///
    /// Safe links to regular files are resolved, but device and process
    /// pseudo-files, directories, FIFOs, sockets, missing paths, dangling links,
    /// and other non-regular targets are rejected. A resolved link cannot
    /// bypass any lexical or root check.
    pub fn check_outbound_upload(&self, raw_path: &Path) -> Result<PathBuf, OutboundPathDenial> {
        validate_raw_path(raw_path)?;
        Self::check_candidate(raw_path, &self.homes, &self.hermes_roots)?;

        let normalized = absolute_normalized(raw_path)?;
        Self::check_candidate(&normalized, &self.homes, &self.hermes_roots)?;

        check_intermediate_symlink_hops(&normalized, false)?;
        let raw_metadata =
            std::fs::symlink_metadata(raw_path).map_err(|error| upload_metadata_error(&error))?;
        if !raw_metadata.file_type().is_symlink() && !raw_metadata.is_file() {
            return Err(OutboundPathDenial::NotRegularFile);
        }

        let resolved =
            std::fs::canonicalize(&normalized).map_err(|error| upload_metadata_error(&error))?;
        let resolved = strip_windows_verbatim_drive(&resolved);
        Self::check_candidate(&resolved, &self.homes, &self.hermes_roots)?;
        let canonical_homes = canonical_roots(&self.homes)?;
        let canonical_hermes_roots = canonical_roots(&self.hermes_roots)?;
        Self::check_candidate(&resolved, &canonical_homes, &canonical_hermes_roots)?;

        let resolved_metadata =
            std::fs::symlink_metadata(&resolved).map_err(|error| upload_metadata_error(&error))?;
        if !resolved_metadata.is_file() {
            return Err(OutboundPathDenial::NotRegularFile);
        }
        Ok(resolved)
    }

    /// Validate a path before it is read by a workspace tool.
    ///
    /// Device and process pseudo-files, broad roots, protected home credential
    /// directories, profile credential stores, credential-like filenames,
    /// shell startup files, and dotenv basenames other than the explicit
    /// templates are refused. The raw path is checked before resolution so a
    /// device or process file is never opened merely to classify it, then the
    /// resolved path is checked against both the supplied and the
    /// canonicalized roots. On Unix an existing resolved char device, block
    /// device, FIFO, or socket is refused as well, closing symlink routes such
    /// as `/dev/stdin` to `/dev/pts/N`. Every intermediate symbolic-link hop is
    /// classified before resolution, so a chain through `/dev/stdin` or
    /// `/proc/self/fd/*` is refused even when descriptor 0 resolves to the
    /// exempt `/dev/null`. The lowercase `/dev/null` target remains explicitly
    /// exempt.
    pub fn check_read_path(&self, raw_path: &Path) -> Result<PathBuf, OutboundPathDenial> {
        validate_raw_path(raw_path)?;
        if is_blocked_device_path(raw_path) {
            return Err(OutboundPathDenial::BlockedDevicePath);
        }
        check_read_candidate(raw_path, &self.homes, &self.hermes_roots)?;

        let normalized = absolute_normalized(raw_path)?;
        check_read_candidate(&normalized, &self.homes, &self.hermes_roots)?;

        check_intermediate_symlink_hops(&normalized, false)?;
        let resolved = resolve_through_existing_ancestor(&normalized)?;
        check_read_candidate(&resolved, &self.homes, &self.hermes_roots)?;
        #[cfg(unix)]
        check_special_file_target(&resolved)?;
        let canonical_homes = canonical_roots(&self.homes)?;
        let canonical_hermes_roots = canonical_roots(&self.hermes_roots)?;
        check_read_candidate(&resolved, &canonical_homes, &canonical_hermes_roots)?;
        Ok(resolved)
    }

    /// Prepare reusable credential roots for checking direct children of one resolved directory.
    ///
    /// Canonical homes and Hermes roots are computed once for the whole listing. Roots that
    /// neither contain the directory nor lie beneath it are omitted from lexical checks of
    /// ordinary direct children on Unix. Every final resolved target is still checked against
    /// every canonical root, and links or unusual entries always use every configured root.
    ///
    /// # Errors
    ///
    /// Returns the same fail-closed resolution error as [`Self::check_read_path`] when any
    /// configured home or Hermes root cannot be canonicalized safely.
    pub fn prepare_listing_scope(
        &self,
        resolved_base: &Path,
    ) -> Result<PreparedListingScope, OutboundPathDenial> {
        let canonical_homes = canonical_roots(&self.homes)?;
        let canonical_hermes_roots = canonical_roots(&self.hermes_roots)?;
        Ok(PreparedListingScope {
            resolved_base: resolved_base.to_path_buf(),
            homes: self.homes.clone(),
            hermes_roots: self.hermes_roots.clone(),
            near_homes: nearby_listing_roots(&self.homes, resolved_base),
            near_hermes_roots: nearby_listing_roots(&self.hermes_roots, resolved_base),
            canonical_homes,
            canonical_hermes_roots,
        })
    }

    /// Validate a path before a workspace tool writes to it.
    ///
    /// Device, process, and sysfs pseudo-filesystems are refused, as are broad
    /// roots, protected home credential directories, profile credential stores,
    /// project dotenv basenames, credential-like filenames, and shell startup
    /// files. The three safe template basenames remain writable outside a
    /// credential directory or store. Both the supplied and the canonicalized
    /// roots are checked after resolution. Every intermediate symbolic-link hop
    /// is classified before resolution, so a write chain through a blocked
    /// device or pseudo-filesystem is refused even when its final target is
    /// exempt. On Unix, existing special files are refused, while the lowercase
    /// `/dev/null` target remains explicitly exempt.
    pub fn check_write_path(&self, raw_path: &Path) -> Result<PathBuf, OutboundPathDenial> {
        validate_raw_path(raw_path)?;
        if is_pseudo_filesystem_write_path(raw_path) {
            return Err(OutboundPathDenial::PseudoFilesystemWrite);
        }
        check_write_candidate(raw_path, &self.homes, &self.hermes_roots)?;

        let normalized = absolute_normalized(raw_path)?;
        check_write_candidate(&normalized, &self.homes, &self.hermes_roots)?;

        check_intermediate_symlink_hops(&normalized, true)?;
        let resolved = resolve_through_existing_ancestor(&normalized)?;
        check_write_candidate(&resolved, &self.homes, &self.hermes_roots)?;
        #[cfg(unix)]
        check_special_file_target(&resolved)?;
        let canonical_homes = canonical_roots(&self.homes)?;
        let canonical_hermes_roots = canonical_roots(&self.hermes_roots)?;
        check_write_candidate(&resolved, &canonical_homes, &canonical_hermes_roots)?;
        Ok(resolved)
    }

    fn check_candidate(
        candidate: &Path,
        homes: &[PathBuf],
        hermes_roots: &[PathBuf],
    ) -> Result<(), OutboundPathDenial> {
        validate_candidate_path(candidate)?;
        if is_windows_drive_root(candidate) {
            return Err(OutboundPathDenial::BroadRoot);
        }
        let normalized = lexical_normalize(candidate);
        if is_network_share_path(&normalized) || is_windows_drive_relative_path(&normalized) {
            return Err(OutboundPathDenial::InvalidPath);
        }
        // Normalizing rewrites `/` to `\` on Windows, where only the supplied spelling still
        // shows a POSIX device path.
        if is_blocked_device_path(candidate) || is_blocked_device_path(&normalized) {
            return Err(OutboundPathDenial::BlockedDevicePath);
        }
        if is_broad_root(&normalized, homes, hermes_roots) {
            return Err(OutboundPathDenial::BroadRoot);
        }
        if is_under_sensitive_home_dir(&normalized, homes) {
            return Err(OutboundPathDenial::HomeCredentialDir);
        }
        if is_hermes_credential_store(&normalized, hermes_roots) {
            return Err(OutboundPathDenial::HermesCredentialStore);
        }
        if is_blocked_credential_filename(&normalized, false) {
            return Err(OutboundPathDenial::CredentialFileName);
        }
        Ok(())
    }
}

/// Reusable read-path policy for entries listed directly beneath one resolved directory.
///
/// The scope owns both the complete root sets and the smaller nearby sets. A regular file or
/// real directory may use the nearby sets for lexical checks only when its lexical parent is
/// exactly the prepared base. Every entry, including one whose type became stale after
/// enumeration, receives a final resolved-path check against all canonical roots.
#[derive(Debug)]
pub struct PreparedListingScope {
    resolved_base: PathBuf,
    homes: Vec<PathBuf>,
    hermes_roots: Vec<PathBuf>,
    near_homes: Vec<PathBuf>,
    near_hermes_roots: Vec<PathBuf>,
    canonical_homes: Vec<PathBuf>,
    canonical_hermes_roots: Vec<PathBuf>,
}

impl PreparedListingScope {
    /// Check one listed entry with the same read policy as a full read-path check.
    ///
    /// On Unix, `is_regular_or_dir` must come from metadata that does not follow symbolic
    /// links. It is `true` only for a regular file or real directory. Symbolic links, dangling
    /// links, special files, and other entry kinds must pass `false`, which checks every root.
    /// Non-Unix platforms always check every root regardless of this flag. Paths that are not
    /// direct lexical children of the prepared base also use every root.
    ///
    /// # Errors
    ///
    /// Returns the same denial as [`OutboundSafetyPolicy::check_read_path`] for invalid or
    /// sensitive lexical paths, blocked devices and special files, failed symbolic-link or
    /// filesystem resolution, and targets inside any configured or canonical credential root.
    pub fn check_listed_entry(
        &self,
        path: &Path,
        is_regular_or_dir: bool,
    ) -> Result<PathBuf, OutboundPathDenial> {
        validate_raw_path(path)?;
        if is_blocked_device_path(path) {
            return Err(OutboundPathDenial::BlockedDevicePath);
        }

        let is_direct_child =
            path.parent() == Some(self.resolved_base.as_path()) && path.file_name().is_some();
        let use_nearby_roots = cfg!(unix) && is_regular_or_dir && is_direct_child;
        let (homes, hermes_roots) = if use_nearby_roots {
            (&self.near_homes, &self.near_hermes_roots)
        } else {
            (&self.homes, &self.hermes_roots)
        };

        check_read_candidate(path, homes, hermes_roots)?;
        let normalized = absolute_normalized(path)?;
        check_read_candidate(&normalized, homes, hermes_roots)?;

        check_intermediate_symlink_hops(&normalized, false)?;
        let resolved = resolve_through_existing_ancestor(&normalized)?;
        check_read_candidate(&resolved, homes, hermes_roots)?;
        #[cfg(unix)]
        check_special_file_target(&resolved)?;
        check_read_candidate(
            &resolved,
            &self.canonical_homes,
            &self.canonical_hermes_roots,
        )?;
        Ok(resolved)
    }
}

/// Neutral, path-redacted reasons for refusing an outbound path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutboundPathDenial {
    /// The supplied path contains an invalid, platform-ambiguous, or non-UTF-8
    /// form.
    InvalidPath,
    /// The path is a filesystem, drive, home, or Hermes root.
    BroadRoot,
    /// The path is inside a protected home credential directory.
    HomeCredentialDir,
    /// The path has a credential-like filename.
    CredentialFileName,
    /// The path belongs to a protected Hermes credential store.
    HermesCredentialStore,
    /// The path targets a blocked device or process pseudo-file.
    BlockedDevicePath,
    /// A write targets a blocked pseudo-filesystem root.
    PseudoFilesystemWrite,
    /// An upload target is missing or is not a regular file.
    NotRegularFile,
    /// Filesystem inspection failed and the path could not be proven safe.
    IoError,
}

impl fmt::Display for OutboundPathDenial {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::InvalidPath => "outbound path has an invalid form",
            Self::BroadRoot => "outbound path targets a broad filesystem root",
            Self::HomeCredentialDir => "outbound path is in a protected home credential directory",
            Self::CredentialFileName => "outbound path has a protected credential filename",
            Self::HermesCredentialStore => {
                "outbound path targets a protected Hermes credential store"
            }
            Self::BlockedDevicePath => "path targets a blocked device or process pseudo-file",
            Self::PseudoFilesystemWrite => "write targets a blocked pseudo-filesystem root",
            Self::NotRegularFile => "outbound upload is not an existing regular file",
            Self::IoError => "outbound path could not be safely resolved",
        };
        formatter.write_str(message)
    }
}

impl std::error::Error for OutboundPathDenial {}

/// Validate only the raw lexical form of a path without touching the filesystem.
///
/// Callers use this before anchoring a relative workspace path so invalid,
/// control-character, Windows-device, and NT-namespace spellings cannot be
/// joined to a trusted root and reinterpreted later.
pub fn check_raw_path(path: &Path) -> Result<(), OutboundPathDenial> {
    validate_raw_path(path)
}

/// Byte length of the `\\?\` verbatim namespace introducer that is removed.
const VERBATIM_NAMESPACE_LEN: usize = 4;

/// Rewrite an exact Windows verbatim local-drive path to its plain form.
///
/// Windows `std::fs::canonicalize` returns verbatim paths such as
/// `\\?\C:\Users\runner\workspace`. [`check_raw_path`] refuses every
/// `\\`-rooted spelling because verbatim and NT namespaces must never be
/// honoured from caller-supplied input, so internal canonicalization results are
/// rewritten before they are compared with operator homes, Hermes roots, and
/// configured workspace roots.
///
/// Only the exact local-drive form `\\?\<ASCII-letter>:\...` is rewritten
/// to `C:\...`. Verbatim UNC paths (`\\?\UNC\...`), `GLOBALROOT`, device
/// (`\\?\PhysicalDrive0`, `\\.\...`), NT (`\??\...`), drive-relative
/// (`\\?\C:relative`), forward-slash (`//?/C:/...`), and Unix paths are
/// returned unchanged, so a verbatim UNC or device namespace can never alias a
/// trusted local root.
///
/// This helper never weakens raw-path validation: it is applied only to trusted
/// internal results, never to the path a caller supplied.
///
/// The function is compiled on every platform so its accepted and rejected
/// spellings are covered by unit tests everywhere, and it never touches the
/// filesystem.
#[must_use]
pub fn strip_windows_verbatim_drive(path: &Path) -> PathBuf {
    let encoded = path.as_os_str().as_encoded_bytes();
    if is_verbatim_drive_prefix(encoded) {
        return strip_encoded_prefix(path, VERBATIM_NAMESPACE_LEN)
            .unwrap_or_else(|| path.to_path_buf());
    }
    path.to_path_buf()
}

/// Whether `encoded` starts with the exact `\\?\<drive>:\` prefix.
///
/// The compared bytes are ASCII, so the check is identical for the raw bytes
/// (`Unix`) and the WTF-8 encoding (`Windows`) reported by
/// `OsStr::as_encoded_bytes`. The trailing separator is required, so
/// drive-relative (`\\?\C:foo`) and non-drive (`\\?\UNC\`, `\\?\GLOBALROOT\`)
/// namespaces never match.
fn is_verbatim_drive_prefix(encoded: &[u8]) -> bool {
    encoded.starts_with(b"\\\\?\\")
        && encoded
            .get(VERBATIM_NAMESPACE_LEN)
            .is_some_and(u8::is_ascii_alphabetic)
        && encoded.get(VERBATIM_NAMESPACE_LEN + 1) == Some(&b':')
        && encoded.get(VERBATIM_NAMESPACE_LEN + 2) == Some(&b'\\')
}

/// Return `path` without its first `prefix_len` platform-encoded bytes.
///
/// The caller has already verified that those bytes are the pure-ASCII verbatim
/// introducer, so no encoding context is lost by dropping them.
#[cfg(unix)]
fn strip_encoded_prefix(path: &Path, prefix_len: usize) -> Option<PathBuf> {
    use std::os::unix::ffi::OsStrExt;

    path.as_os_str()
        .as_encoded_bytes()
        .get(prefix_len..)
        .map(|stripped| PathBuf::from(OsStr::from_bytes(stripped)))
}

/// Return `path` without its first `prefix_len` platform-encoded code units.
///
/// The caller has already verified that those units are the pure-ASCII verbatim
/// introducer, so `prefix_len` encoded bytes are exactly `prefix_len` UTF-16
/// code units.
#[cfg(windows)]
fn strip_encoded_prefix(path: &Path, prefix_len: usize) -> Option<PathBuf> {
    use std::os::windows::ffi::{OsStrExt, OsStringExt};

    let remaining: Vec<u16> = path.as_os_str().encode_wide().skip(prefix_len).collect();
    Some(PathBuf::from(OsString::from_wide(&remaining)))
}

/// No Windows-compatible encoding exists on this platform, so nothing is
/// rewritten.
#[cfg(not(any(unix, windows)))]
fn strip_encoded_prefix(_path: &Path, _prefix_len: usize) -> Option<PathBuf> {
    None
}

fn validate_raw_path(path: &Path) -> Result<(), OutboundPathDenial> {
    let mut normalized = path.as_os_str().as_encoded_bytes().to_vec();
    if normalized.is_empty() {
        return Err(OutboundPathDenial::InvalidPath);
    }
    let Some(raw) = path.as_os_str().to_str() else {
        return Err(OutboundPathDenial::InvalidPath);
    };
    for byte in &mut normalized {
        if *byte == b'/' {
            *byte = b'\\';
        }
    }
    let forbidden_prefixes: [&[u8]; 4] = [
        b"\\??\\",
        b"\\\\.\\",
        b"\\\\?\\UNC\\",
        b"\\\\?\\GLOBALROOT\\",
    ];
    let forbidden_namespace = normalized.starts_with(b"\\\\")
        || forbidden_prefixes.iter().any(|prefix| {
            normalized
                .get(..prefix.len())
                .is_some_and(|start| start.eq_ignore_ascii_case(prefix))
        });
    if forbidden_namespace
        || normalized.iter().any(u8::is_ascii_control)
        || raw.chars().any(is_forbidden_unicode_path_character)
        || has_disallowed_windows_colon(raw)
        || is_windows_drive_relative_path(path)
    {
        return Err(OutboundPathDenial::InvalidPath);
    }
    if raw.split(['/', '\\']).any(is_windows_device_name) {
        return Err(OutboundPathDenial::InvalidPath);
    }
    Ok(())
}

/// Whether a character is an invisible Unicode control, bidi override, format
/// character, filler, or variation selector that must not appear in a path
/// supplied to the policy.
fn is_forbidden_unicode_path_character(character: char) -> bool {
    character.is_control()
        || matches!(
            character,
            '\u{00ad}'
                | '\u{034f}'
                | '\u{0600}'..='\u{0605}'
                | '\u{061c}'
                | '\u{06dd}'
                | '\u{070f}'
                | '\u{0890}'..='\u{0891}'
                | '\u{08e2}'
                | '\u{115f}'..='\u{1160}'
                | '\u{17b4}'..='\u{17b5}'
                | '\u{180b}'..='\u{180f}'
                | '\u{200b}'..='\u{200f}'
                | '\u{2028}'..='\u{202e}'
                | '\u{2060}'..='\u{206f}'
                | '\u{3164}'
                | '\u{fe00}'..='\u{fe0f}'
                | '\u{feff}'
                | '\u{ffa0}'
                | '\u{fff9}'..='\u{fffb}'
                | '\u{110bd}'
                | '\u{110cd}'
                | '\u{13430}'..='\u{1343f}'
                | '\u{1bca0}'..='\u{1bca3}'
                | '\u{1d173}'..='\u{1d17a}'
                | '\u{e0000}'..='\u{e007f}'
                | '\u{e0100}'..='\u{e01ef}'
        )
}

/// Whether the path contains a Windows drive-relative component such as `C:foo`.
///
/// A drive letter followed by `:` is absolute only when the next byte is a
/// separator. The same ambiguous spelling after a separator is rejected too,
/// because NTFS does not permit a plain colon in a file name.
fn is_windows_drive_relative_path(path: &Path) -> bool {
    let encoded = path.as_os_str().as_encoded_bytes();
    for index in 0..encoded.len().saturating_sub(1) {
        let starts_component = index == 0 || matches!(encoded[index - 1], b'/' | b'\\');
        if !starts_component || !encoded[index].is_ascii_alphabetic() || encoded[index + 1] != b':'
        {
            continue;
        }
        if !encoded
            .get(index + 2)
            .is_some_and(|separator| matches!(separator, b'/' | b'\\'))
        {
            return true;
        }
    }
    false
}

/// Whether the path uses a UNC or network-share root.
fn is_network_share_path(path: &Path) -> bool {
    let encoded = path.as_os_str().as_encoded_bytes();
    encoded.starts_with(b"\\\\")
        || encoded.starts_with(b"//")
        || path.components().any(|component| match component {
            Component::Prefix(prefix) => matches!(
                prefix.kind(),
                std::path::Prefix::UNC(_, _) | std::path::Prefix::VerbatimUNC(_, _)
            ),
            _ => false,
        })
}

fn validate_candidate_path(path: &Path) -> Result<(), OutboundPathDenial> {
    let Some(text) = path.as_os_str().to_str() else {
        return Err(OutboundPathDenial::InvalidPath);
    };
    if text.chars().any(is_forbidden_unicode_path_character) || has_disallowed_windows_colon(text) {
        return Err(OutboundPathDenial::InvalidPath);
    }
    Ok(())
}

/// Whether `raw` contains a colon outside an allowed leading Windows drive prefix.
///
/// NTFS alternate data streams address hidden data through a colon in a path
/// component (`secret.txt:hidden`, `file.txt::$DATA`, or a trailing `:`), so
/// every component after an optional drive prefix is rejected when it contains
/// `:`. Only a leading ASCII drive letter immediately followed by `:` and a
/// separator (`C:\...` or `C:/...`) is accepted, along with the internal
/// verbatim local-drive spelling `\\?\C:\...`. Caller-supplied verbatim paths
/// are still refused earlier by [`validate_raw_path`]; the helper exists so
/// candidate validation never misclassifies an internal verbatim drive path.
fn has_disallowed_windows_colon(raw: &str) -> bool {
    let remaining = strip_windows_drive_prefix(raw);
    remaining
        .split(['/', '\\'])
        .any(|component| component.contains(':'))
}

/// Return `raw` without an allowed leading Windows drive prefix.
///
/// The returned slice starts immediately after `<letter>:<separator>` (or
/// `\\?\<letter>:<separator>`), so a colon in the drive designator itself is
/// not treated as an alternate data stream. Any other leading colon remains in
/// the returned slice and is rejected by the caller.
fn strip_windows_drive_prefix(raw: &str) -> &str {
    if let Some(rest) = raw.strip_prefix(r"\\?\")
        && has_windows_drive_separator_prefix(rest)
    {
        return &rest[3..];
    }
    if raw.starts_with(r"\\?\") {
        return raw;
    }
    if has_windows_drive_separator_prefix(raw) {
        return &raw[3..];
    }
    raw
}

/// Whether `raw` begins with an ASCII drive letter, `:`, and a separator.
fn has_windows_drive_separator_prefix(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && matches!(bytes[2], b'/' | b'\\')
}

fn is_windows_device_name(component: &str) -> bool {
    let bytes = component.as_bytes();
    let component = if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        component.get(2..).map_or("", |stripped| stripped)
    } else {
        component
    };
    let trimmed = component.trim_end_matches([' ', '.']);
    let base = trimmed
        .split(['.', ':'])
        .next()
        .map_or("", |base| base)
        .to_uppercase();
    if matches!(
        base.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) {
        return true;
    }
    for prefix in ["COM", "LPT"] {
        if let Some(number) = base.strip_prefix(prefix) {
            return matches!(
                number,
                "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
            );
        }
    }
    false
}

fn absolute_normalized(path: &Path) -> Result<PathBuf, OutboundPathDenial> {
    validate_candidate_path(path)?;
    if is_windows_drive_relative_path(path) || is_network_share_path(path) {
        return Err(OutboundPathDenial::InvalidPath);
    }
    if path.is_absolute() {
        return Ok(lexical_normalize(path));
    }
    let current_directory = std::env::current_dir().map_err(|_| OutboundPathDenial::IoError)?;
    Ok(lexical_normalize(&current_directory.join(path)))
}

fn lexical_normalize(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(_) | Component::RootDir => normalized.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if normalized
                    .file_name()
                    .is_some_and(|name| name != OsStr::new(".."))
                {
                    normalized.pop();
                } else if !normalized.has_root() {
                    normalized.push(component.as_os_str());
                }
            }
            Component::Normal(part) => normalized.push(part),
        }
    }
    normalized
}

/// Maximum number of symbolic links the intermediate-hop inspector follows.
///
/// The bound matches the kernel's own symlink traversal limit on Linux. A
/// chain that exceeds this many hops is refused fail-closed with
/// [`OutboundPathDenial::IoError`] by the inspector itself instead of relying
/// on an OS-specific `ELOOP` result or allowing an unbounded walk.
pub const MAX_SYMLINK_HOPS: usize = 40;

/// Maximum number of component steps the intermediate-hop inspector performs.
///
/// Link targets are expanded in place without lexical normalization, so a
/// crafted chain of relative links that grows the pending queue cannot make the
/// inspector do unbounded work. Exceeding the cap fails closed.
const MAX_SYMLINK_WALK_STEPS: usize = 4_096;

/// A path component detached from its source `Path` so the walk can rebuild
/// the pending queue after expanding a symbolic link.
enum OwnedComponent {
    Prefix(OsString),
    RootDir(OsString),
    CurDir,
    ParentDir,
    Normal(OsString),
}

impl From<Component<'_>> for OwnedComponent {
    fn from(component: Component<'_>) -> Self {
        match component {
            Component::Prefix(prefix) => Self::Prefix(prefix.as_os_str().to_os_string()),
            Component::RootDir => Self::RootDir(component.as_os_str().to_os_string()),
            Component::CurDir => Self::CurDir,
            Component::ParentDir => Self::ParentDir,
            Component::Normal(part) => Self::Normal(part.to_os_string()),
        }
    }
}

/// Refuse any symbolic-link hop toward `path` that lands on a blocked device
/// or process pseudo-file.
///
/// `resolve_through_existing_ancestor` canonicalizes a whole chain at once,
/// so a link such as `alias -> /dev/stdin -> /proc/self/fd/0` resolves to the
/// descriptor's final target, for example `/dev/null` when descriptor 0 is
/// redirected, which every lexical guard exempts, and every post-resolution
/// check passes. This inspector walks `path` component by component from its
/// root before that resolution: when a component is a symbolic link, the link
/// name is replaced in the pending queue by the link target's own components,
/// which are visited in order. The target is never collapsed lexically, so
/// `symlink/..` expands the symlink first and applies `..` to the directory
/// the link actually points into. Each component is classified before
/// `symlink_metadata`, so a blocked device cannot be popped by a later `..`
/// before it is seen. A symbolic link in an ancestor directory is therefore
/// expanded and classified before its target is traversed, so a directory
/// alias such as `/proc/self/fd` or `/dev` cannot hide a blocked hop in a
/// later component. An intermediate `/dev/stdin`, `/dev/fd/*`, `/proc/*`,
/// `/sys/*`, or other blocked-device hop is refused with
/// `OutboundPathDenial::BlockedDevicePath` even when the final target is
/// exempt. Writes additionally refuse hops inside a blocked pseudo-filesystem
/// with `OutboundPathDenial::PseudoFilesystemWrite`, while the exact
/// `/dev/null` and `/dev/shm` exemptions remain in effect.
///
/// The walk is iterative, non-recursive, and bounded by `MAX_SYMLINK_HOPS` and
/// `MAX_SYMLINK_WALK_STEPS`. Missing components and dangling links return
/// `Ok(())`, keeping the existing fail-closed handling of
/// `resolve_through_existing_ancestor`. A chain that exceeds `MAX_SYMLINK_HOPS`
/// symbolic links, a walk that exceeds `MAX_SYMLINK_WALK_STEPS` components, or
/// a hop whose link cannot be read fails closed with
/// `OutboundPathDenial::IoError`.
fn check_intermediate_symlink_hops(path: &Path, for_write: bool) -> Result<(), OutboundPathDenial> {
    let mut pending: VecDeque<OwnedComponent> =
        path.components().map(OwnedComponent::from).collect();
    let mut resolved = PathBuf::new();
    let mut hops = 0usize;
    let mut steps = 0usize;

    while let Some(component) = pending.pop_front() {
        steps += 1;
        if steps > MAX_SYMLINK_WALK_STEPS {
            return Err(OutboundPathDenial::IoError);
        }
        match component {
            OwnedComponent::Prefix(prefix) => resolved.push(prefix.as_os_str()),
            OwnedComponent::RootDir(root) => resolved.push(root.as_os_str()),
            OwnedComponent::CurDir => {}
            OwnedComponent::ParentDir => {
                resolved.pop();
                if pending.is_empty() && for_write && is_pseudo_filesystem_write_path(&resolved) {
                    return Err(OutboundPathDenial::PseudoFilesystemWrite);
                }
            }
            OwnedComponent::Normal(segment) => {
                resolved.push(segment.as_os_str());
                // The write policy exempts the world-writable `/dev/shm` tmpfs,
                // while reads still classify it as a blocked device.
                let shm_write_exempt = for_write && resolved.starts_with(Path::new("/dev/shm"));
                if !shm_write_exempt && is_blocked_device_path(&resolved) {
                    return Err(OutboundPathDenial::BlockedDevicePath);
                }
                let dev_exempt_prefix = resolved == Path::new("/dev")
                    && matches!(
                        pending.front(),
                        Some(OwnedComponent::Normal(next))
                            if next.as_os_str() == OsStr::new("null")
                                || next.as_os_str() == OsStr::new("shm")
                    );
                if for_write && !dev_exempt_prefix && is_pseudo_filesystem_write_path(&resolved) {
                    // A blocked `/dev` child such as `/dev/stdin` classifies itself
                    // as `BlockedDevicePath` on the next step instead.
                    let blocked_dev_child_follows = resolved == Path::new("/dev")
                        && matches!(
                            pending.front(),
                            Some(OwnedComponent::Normal(next))
                                if is_blocked_device_path(&resolved.join(next.as_os_str()))
                        );
                    if !blocked_dev_child_follows {
                        return Err(OutboundPathDenial::PseudoFilesystemWrite);
                    }
                }
                let metadata = match std::fs::symlink_metadata(&resolved) {
                    Ok(metadata) => metadata,
                    Err(error)
                        if error.kind() == ErrorKind::NotFound
                            || error.kind() == ErrorKind::NotADirectory =>
                    {
                        return Ok(());
                    }
                    Err(_) => return Err(OutboundPathDenial::IoError),
                };
                if !metadata.file_type().is_symlink() {
                    continue;
                }
                hops += 1;
                if hops > MAX_SYMLINK_HOPS {
                    return Err(OutboundPathDenial::IoError);
                }
                let target =
                    std::fs::read_link(&resolved).map_err(|_| OutboundPathDenial::IoError)?;
                if target.is_absolute() {
                    resolved.clear();
                } else {
                    resolved.pop();
                }
                for target_component in target.components().rev() {
                    pending.push_front(OwnedComponent::from(target_component));
                }
            }
        }
    }
    Ok(())
}

/// Canonicalize the deepest existing ancestor of `normalized` and reattach the
/// missing tail.
///
/// The canonical result has any exact Windows local-drive verbatim prefix
/// removed so it compares cleanly against configured homes and Hermes roots.
fn resolve_through_existing_ancestor(normalized: &Path) -> Result<PathBuf, OutboundPathDenial> {
    let mut ancestor = normalized.to_path_buf();
    let mut missing: Vec<OsString> = Vec::new();
    loop {
        match std::fs::canonicalize(&ancestor) {
            Ok(resolved) => {
                if !missing.is_empty() {
                    let metadata =
                        std::fs::metadata(&resolved).map_err(|_| OutboundPathDenial::IoError)?;
                    if !metadata.is_dir() {
                        return Err(OutboundPathDenial::IoError);
                    }
                }
                let mut resolved = strip_windows_verbatim_drive(&resolved);
                for component in missing.iter().rev() {
                    resolved.push(component);
                }
                return Ok(lexical_normalize(&resolved));
            }
            Err(error) if error.kind() == ErrorKind::NotFound => {
                match std::fs::symlink_metadata(&ancestor) {
                    Err(metadata_error) if metadata_error.kind() == ErrorKind::NotFound => {}
                    Ok(_) | Err(_) => return Err(OutboundPathDenial::IoError),
                }
                let Some(name) = ancestor.file_name() else {
                    return Err(OutboundPathDenial::IoError);
                };
                missing.push(name.to_os_string());
                if !ancestor.pop() {
                    return Err(OutboundPathDenial::IoError);
                }
            }
            Err(_) => return Err(OutboundPathDenial::IoError),
        }
    }
}

fn canonical_roots(roots: &[PathBuf]) -> Result<Vec<PathBuf>, OutboundPathDenial> {
    let mut canonical = Vec::with_capacity(roots.len());
    for root in roots {
        match std::fs::canonicalize(root) {
            Ok(path) => canonical.push(strip_windows_verbatim_drive(&path)),
            Err(error) if error.kind() == ErrorKind::NotFound => {
                canonical.push(resolve_through_existing_ancestor(root)?);
            }
            Err(_) => return Err(OutboundPathDenial::IoError),
        }
    }
    Ok(canonical)
}

/// Keep roots that can match a direct lexical child of `resolved_base`.
///
/// A root is related when it contains the base or lies beneath it. Case-insensitive platforms
/// compare path components after Unicode case folding. An unrepresentable path stays related so
/// narrowing can never discard a root merely because it cannot be folded.
fn nearby_listing_roots(roots: &[PathBuf], resolved_base: &Path) -> Vec<PathBuf> {
    let fold_case = cfg!(any(windows, target_os = "macos"));
    roots
        .iter()
        .filter(|root| listing_paths_related(resolved_base, root, fold_case))
        .cloned()
        .collect()
}

fn listing_paths_related(base: &Path, root: &Path, fold_case: bool) -> bool {
    if fold_case {
        folded_path_has_prefix(base, root) || folded_path_has_prefix(root, base)
    } else {
        base.starts_with(root) || root.starts_with(base)
    }
}

fn folded_path_has_prefix(path: &Path, prefix: &Path) -> bool {
    if path.as_os_str().to_str().is_none() || prefix.as_os_str().to_str().is_none() {
        return true;
    }
    let mut path_components = path.components();
    for prefix_component in prefix.components() {
        let Some(path_component) = path_components.next() else {
            return false;
        };
        let matches = match (path_component, prefix_component) {
            (Component::Normal(left), Component::Normal(right)) => {
                fold_component(left) == fold_component(right)
            }
            (Component::Prefix(left), Component::Prefix(right)) => {
                fold_component(left.as_os_str()) == fold_component(right.as_os_str())
            }
            (left, right) => left == right,
        };
        if !matches {
            return false;
        }
    }
    true
}

fn upload_metadata_error(error: &std::io::Error) -> OutboundPathDenial {
    if error.kind() == ErrorKind::NotFound {
        OutboundPathDenial::NotRegularFile
    } else {
        OutboundPathDenial::IoError
    }
}

/// Refuse an existing Unix special file while allowing directories and new paths.
///
/// Char devices, block devices, FIFOs, and sockets can block, drain a terminal,
/// or expose kernel state. The resolved lowercase `/dev/null` target retains its
/// explicit exemption. Metadata failures other than a missing new path fail closed.
#[cfg(unix)]
fn check_special_file_target(path: &Path) -> Result<(), OutboundPathDenial> {
    use std::os::unix::fs::FileTypeExt;

    if path == Path::new("/dev/null") {
        return Ok(());
    }
    let metadata = match std::fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(()),
        Err(_) => return Err(OutboundPathDenial::IoError),
    };
    let file_type = metadata.file_type();
    if file_type.is_char_device()
        || file_type.is_block_device()
        || file_type.is_fifo()
        || file_type.is_socket()
    {
        return Err(OutboundPathDenial::BlockedDevicePath);
    }
    Ok(())
}

/// Whether `path` names a blocked device or process pseudo-file.
///
/// The path is reduced to a collapsed POSIX absolute form first, then matched
/// component by component after ASCII case folding, so a differently-cased
/// spelling cannot evade the device or process-file guard. Device families
/// (`/dev/pts/*`, `/dev/tty*`, `/dev/fd/*`, block devices, ...), all of
/// `/proc`, and all of `/sys` are refused. The exact lowercase `/dev/null`
/// spelling is deliberately allowed because it is a benign discard sink rather
/// than an infinite or process-state source; case variants are refused so a
/// case-insensitive filesystem cannot widen that exception.
///
/// On a Windows host the separators are folded `ntpath`-style first: the list
/// holds POSIX spellings, Windows normalization turns `/dev/zero` into
/// `\dev\zero`, and a container the Windows host drives keeps these files. A
/// path with a drive never matches.
///
/// A non-UTF-8 path is refused as blocked rather than treated as unclassified.
#[must_use]
pub fn is_blocked_device_path(path: &Path) -> bool {
    is_blocked_device_path_with_flavour(path, cfg!(unix))
}

/// Core of [`is_blocked_device_path`] over an explicit path flavour, so tests
/// on every host cover the Windows spelling too (`ntpath` normalizes
/// `/dev/zero` to `\dev\zero`). The POSIX flavour keeps backslash paths
/// untouched, exactly like `posixpath` does.
fn is_blocked_device_path_with_flavour(path: &Path, posix_flavour: bool) -> bool {
    let Some(raw) = path.as_os_str().to_str() else {
        return true;
    };
    let replaced;
    let flavoured: &Path = if posix_flavour {
        path
    } else {
        replaced = PathBuf::from(raw.replace('\\', "/"));
        replaced.as_path()
    };
    let Some(normalized) = normalize_posix_absolute(flavoured) else {
        return false;
    };
    if normalized == Path::new("/dev/null") {
        return false;
    }
    let raw_components = normal_components(&normalized);
    let mut components = Vec::with_capacity(raw_components.len());
    for component in raw_components {
        let Some(folded) = fold_component(component) else {
            return true;
        };
        components.push(folded);
    }
    match components.first().map(String::as_str) {
        Some("dev") => components
            .get(1)
            .is_some_and(|child| is_blocked_dev_child(child.as_str())),
        Some("proc" | "sys") => true,
        _ => false,
    }
}

/// Whether `child` is a `/dev` entry (or family prefix) that is always blocked.
fn is_blocked_dev_child(child: &str) -> bool {
    BLOCKED_DEV_CHILD_PREFIXES
        .iter()
        .any(|blocked| match blocked.strip_suffix('*') {
            Some(prefix) => child.starts_with(prefix),
            None => child == *blocked,
        })
}

/// Whether `path` is an absolute POSIX pseudo-filesystem write target.
///
/// Lowercase `/dev/null`, `/dev/shm`, and paths strictly beneath `/dev/shm` are
/// exempt with exact, case-sensitive matching. `/dev`, `/proc`, and `/sys` are
/// matched after Unicode case folding, so a differently-cased spelling cannot
/// widen either exemption or bypass the block. A non-UTF-8 path is treated as blocked.
#[must_use]
pub fn is_pseudo_filesystem_write_path(path: &Path) -> bool {
    if path.as_os_str().to_str().is_none() {
        return true;
    }
    let Some(normalized) = normalize_posix_absolute(path) else {
        return false;
    };
    if normalized == Path::new("/dev/null")
        || normalized == Path::new("/dev/shm")
        || normalized.starts_with(Path::new("/dev/shm"))
    {
        return false;
    }
    ["/dev", "/proc", "/sys"]
        .iter()
        .any(|prefix| path_equals_or_is_under_folded(&normalized, prefix))
}

/// Whether `name` is a project env basename that may hold scoped credentials.
///
/// Every basename that starts with `.env` or `.op.env` is one, so a backup
/// (`.env.backup`, `.op.env.bak`) and a name with a second part
/// (`.env.production.local`, `.op.env.local`) are denied too. The explicit
/// template basenames hold placeholders only and are not matched. Matching
/// folds Unicode case, including the long-s character, so alternate
/// spellings cannot evade the guard.
#[must_use]
pub fn is_project_env_basename(name: &str) -> bool {
    let folded = fold_for_match(name);
    if SAFE_ENV_TEMPLATE_BASENAMES
        .iter()
        .any(|template| folded == *template)
    {
        return false;
    }
    PROJECT_DOTENV_BASENAMES
        .iter()
        .any(|prefix| folded.starts_with(prefix))
}

fn normalize_posix_absolute(path: &Path) -> Option<PathBuf> {
    path.as_os_str().to_str()?;
    if !path.as_os_str().as_encoded_bytes().starts_with(b"/") {
        return None;
    }
    let normalized = lexical_normalize(path);
    let mut collapsed = PathBuf::from("/");
    for component in normalized.components() {
        match component {
            Component::Prefix(_) | Component::RootDir | Component::CurDir => {}
            Component::ParentDir => {
                if !collapsed.pop() {
                    return Some(PathBuf::from("/"));
                }
            }
            Component::Normal(part) => collapsed.push(part),
        }
    }
    Some(collapsed)
}

fn path_equals_or_is_under_folded(path: &Path, prefix: &str) -> bool {
    let mut components = path.components().filter_map(|component| match component {
        Component::Normal(part) => Some(part),
        _ => None,
    });
    for expected in prefix.split('/').filter(|part| !part.is_empty()) {
        let Some(component) = components.next() else {
            return false;
        };
        if fold_component(component).is_none_or(|folded| folded != fold_for_match(expected)) {
            return false;
        }
    }
    true
}

fn check_read_candidate(
    candidate: &Path,
    homes: &[PathBuf],
    hermes_roots: &[PathBuf],
) -> Result<(), OutboundPathDenial> {
    validate_candidate_path(candidate)?;
    if is_windows_drive_root(candidate) {
        return Err(OutboundPathDenial::BroadRoot);
    }
    let normalized = lexical_normalize(candidate);
    if is_network_share_path(&normalized) || is_windows_drive_relative_path(&normalized) {
        return Err(OutboundPathDenial::InvalidPath);
    }
    if is_blocked_device_path(&normalized) {
        return Err(OutboundPathDenial::BlockedDevicePath);
    }
    if is_broad_root(&normalized, homes, hermes_roots) {
        return Err(OutboundPathDenial::BroadRoot);
    }
    if is_under_sensitive_home_dir(&normalized, homes) {
        return Err(OutboundPathDenial::HomeCredentialDir);
    }
    if is_hermes_credential_store(&normalized, hermes_roots) {
        return Err(OutboundPathDenial::HermesCredentialStore);
    }
    if is_blocked_credential_filename(&normalized, true) {
        return Err(OutboundPathDenial::CredentialFileName);
    }
    Ok(())
}

fn check_write_candidate(
    candidate: &Path,
    homes: &[PathBuf],
    hermes_roots: &[PathBuf],
) -> Result<(), OutboundPathDenial> {
    validate_candidate_path(candidate)?;
    if is_windows_drive_root(candidate) {
        return Err(OutboundPathDenial::BroadRoot);
    }
    let normalized = lexical_normalize(candidate);
    if is_network_share_path(&normalized) || is_windows_drive_relative_path(&normalized) {
        return Err(OutboundPathDenial::InvalidPath);
    }
    if is_pseudo_filesystem_write_path(&normalized) {
        return Err(OutboundPathDenial::PseudoFilesystemWrite);
    }
    if is_broad_root(&normalized, homes, hermes_roots) {
        return Err(OutboundPathDenial::BroadRoot);
    }
    if is_under_sensitive_home_dir(&normalized, homes) {
        return Err(OutboundPathDenial::HomeCredentialDir);
    }
    if is_hermes_credential_store(&normalized, hermes_roots) {
        return Err(OutboundPathDenial::HermesCredentialStore);
    }
    if is_blocked_credential_filename(&normalized, true) {
        return Err(OutboundPathDenial::CredentialFileName);
    }
    Ok(())
}

/// Whether the final path component is credential-like.
///
/// Workspace read and write policy permits the explicit dotenv templates
/// outside credential roots. Outbound media policy keeps the stricter
/// credential glob contract and passes `allow_dotenv_templates = false`.
fn is_blocked_credential_filename(path: &Path, allow_dotenv_templates: bool) -> bool {
    let Some(name) = path.file_name().and_then(OsStr::to_str) else {
        return true;
    };
    let folded = fold_for_match(name);
    if allow_dotenv_templates
        && SAFE_DOTENV_TEMPLATE_BASENAMES
            .iter()
            .any(|template| folded == *template)
    {
        return false;
    }
    if is_project_env_basename(name) {
        return true;
    }
    if CREDENTIAL_NAME_GLOBS
        .iter()
        .any(|pattern| simple_glob_matches(&folded, pattern))
    {
        return true;
    }
    SENSITIVE_CREDENTIAL_FILES
        .iter()
        .chain(SENSITIVE_SHELL_RC_FILES)
        .any(|sensitive| folded == fold_for_match(sensitive))
}

fn is_broad_root(path: &Path, homes: &[PathBuf], hermes_roots: &[PathBuf]) -> bool {
    let has_normal_component = path
        .components()
        .any(|component| matches!(component, Component::Normal(_)));
    if path.has_root() && !has_normal_component {
        return true;
    }
    if is_windows_drive_root(path) {
        return true;
    }
    homes
        .iter()
        .chain(hermes_roots)
        .any(|root| path == lexical_normalize(root))
}

fn is_windows_drive_root(path: &Path) -> bool {
    let Some(raw) = path.as_os_str().to_str() else {
        return false;
    };
    let raw = raw.replace('\\', "/");
    let mut components = raw.split('/');
    let Some(prefix) = components.next() else {
        return false;
    };
    let bytes = prefix.as_bytes();
    bytes.len() == 2
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && components.all(|component| component.is_empty() || component == ".")
}

fn is_under_sensitive_home_dir(path: &Path, homes: &[PathBuf]) -> bool {
    homes.iter().any(|home| {
        let Ok(relative) = path.strip_prefix(home) else {
            return false;
        };
        let components = normal_components(relative);
        (0..components.len()).any(|start| {
            SENSITIVE_HOME_DIRS
                .iter()
                .any(|sensitive| sensitive_path_starts_at(&components, start, sensitive))
        })
    })
}

fn normal_components(path: &Path) -> Vec<&OsStr> {
    path.components()
        .filter_map(|component| match component {
            Component::Normal(part) => Some(part),
            _ => None,
        })
        .collect()
}

fn fold_component(component: &OsStr) -> Option<String> {
    component.to_str().map(fold_for_match)
}

fn sensitive_path_starts_at(components: &[&OsStr], start: usize, sensitive: &str) -> bool {
    sensitive.split('/').enumerate().all(|(offset, part)| {
        components
            .get(start + offset)
            .and_then(|component| fold_component(component))
            .is_some_and(|folded| folded == fold_for_match(part))
    })
}

fn components_equal_sensitive_path(components: &[&OsStr], sensitive: &str) -> bool {
    components.len() == sensitive.split('/').count()
        && sensitive_path_starts_at(components, 0, sensitive)
}

fn is_hermes_credential_store(path: &Path, hermes_roots: &[PathBuf]) -> bool {
    hermes_roots.iter().any(|root| {
        let Ok(relative) = path.strip_prefix(root) else {
            return false;
        };
        let components = normal_components(relative);
        let Some((first, rest)) = components.split_first() else {
            return true;
        };
        if HERMES_CREDENTIAL_DIRS
            .iter()
            .any(|sensitive| sensitive_path_starts_at(&components, 0, sensitive))
        {
            return true;
        }
        if HERMES_CREDENTIAL_FILES
            .iter()
            .chain(SENSITIVE_HERMES_HOME_FILES)
            .any(|sensitive| components_equal_sensitive_path(&components, sensitive))
        {
            return true;
        }
        let Some(first_name) = fold_component(first) else {
            return true;
        };
        if rest.is_empty()
            && HERMES_CREDENTIAL_FILE_GLOBS
                .iter()
                .any(|pattern| simple_glob_matches(&first_name, pattern))
        {
            return true;
        }
        if rest.len() == 1 && first_name == "cache" {
            let Some(name) = fold_component(rest[0]) else {
                return true;
            };
            return HERMES_CACHE_FILES
                .iter()
                .any(|sensitive| name == fold_for_match(sensitive));
        }
        if rest.len() == 1 && first_name == "runtime" {
            return fold_component(rest[0]).is_some_and(|name| name == "photon-sidecar.json");
        }
        false
    })
}

/// Match a case-folded name against a pattern where `*` spans any byte sequence.
///
/// The iterative matcher records only the most recent star and backtracks to it
/// one input byte at a time, so arbitrary numbers of stars are bounded by the
/// input and pattern lengths instead of recursive exponential branching.
fn simple_glob_matches(name: &str, pattern: &str) -> bool {
    let name = name.as_bytes();
    let pattern = pattern.as_bytes();
    let mut name_index = 0_usize;
    let mut pattern_index = 0_usize;
    let mut last_star = None;
    let mut star_consumed = 0_usize;

    while name_index < name.len() {
        match pattern.get(pattern_index).copied() {
            Some(b'*') => {
                last_star = Some(pattern_index);
                pattern_index = pattern_index.saturating_add(1);
                star_consumed = name_index;
            }
            Some(expected) if expected == name[name_index] => {
                name_index = name_index.saturating_add(1);
                pattern_index = pattern_index.saturating_add(1);
            }
            _ => {
                let Some(star_index) = last_star else {
                    return false;
                };
                star_consumed = star_consumed.saturating_add(1);
                name_index = star_consumed;
                pattern_index = star_index.saturating_add(1);
            }
        }
    }

    pattern
        .get(pattern_index..)
        .is_some_and(|remaining| remaining.iter().all(|byte| *byte == b'*'))
}

/// Normalize and case-fold a file name the way a guard compares names.
///
/// The name is first normalized to NFKC, so a compatibility spelling (a
/// full-width `AGENTS.md`, for instance) cannot stand in for the ASCII name a
/// loader reads, then folded by `fold_for_match`.
#[must_use]
pub fn fold_file_name(name: &str) -> String {
    fold_for_match(&icu_normalizer::ComposingNormalizer::new_nfkc().normalize(name))
}

fn fold_for_match(value: &str) -> String {
    let mut folded = String::new();
    for character in value.chars().flat_map(char::to_lowercase) {
        match character {
            '\u{00df}' => folded.push_str("ss"),
            '\u{017f}' => folded.push('s'),
            '\u{fb00}' => folded.push_str("ff"),
            '\u{fb01}' => folded.push_str("fi"),
            '\u{fb02}' => folded.push_str("fl"),
            '\u{fb03}' => folded.push_str("ffi"),
            '\u{fb04}' => folded.push_str("ffl"),
            '\u{fb05}' | '\u{fb06}' => folded.push_str("st"),
            other => folded.push(other),
        }
    }
    folded
}

/// Pinned identity of the exact file version that was scanned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScannedFileIdentity {
    /// Device identifier, or the Windows volume serial number.
    pub dev: u64,
    /// Inode number, or the Windows file index.
    pub ino: u64,
    /// File size in bytes.
    pub size_bytes: u64,
    /// Modification time seconds component.
    pub mtime_secs: i64,
    /// Modification time nanoseconds component.
    pub mtime_nanos: i64,
    /// Status-change time seconds component.
    pub ctime_secs: i64,
    /// Status-change time nanoseconds component.
    pub ctime_nanos: i64,
}

/// Content and identity proven by [`OutboundUploadScanner::scan_and_read_file`].
#[derive(Clone, PartialEq, Eq)]
pub struct VerifiedUploadPayload {
    /// Canonical path whose identity and content were verified.
    pub canonical_path: PathBuf,
    /// Number of bytes in `bytes`.
    pub size_bytes: u64,
    /// Lowercase hexadecimal SHA-256 digest of `bytes`.
    pub sha256: String,
    /// Pinned identity observed after the bounded read completed.
    pub identity: ScannedFileIdentity,
    /// Exact bytes that passed content scanning.
    pub bytes: Vec<u8>,
}

impl fmt::Debug for VerifiedUploadPayload {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VerifiedUploadPayload")
            .field("canonical_path", &self.canonical_path)
            .field("size_bytes", &self.size_bytes)
            .field("sha256", &self.sha256)
            .field("identity", &self.identity)
            .field("bytes_len", &self.bytes.len())
            .finish()
    }
}

/// Result of scanning one outbound upload or export candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UploadScanOutcome {
    /// The file passed path validation and content scanning.
    Clean {
        /// Canonical path that was scanned.
        canonical_path: PathBuf,
        /// Number of bytes inspected.
        size_bytes: u64,
        /// Lowercase hexadecimal SHA-256 digest of the scanned bytes.
        sha256: String,
        /// Pinned identity observed after the bounded read completed.
        identity: ScannedFileIdentity,
    },
    /// Path validation refused the candidate before any content was read.
    BlockedPath(OutboundPathDenial),
    /// Content scanning found credential-shaped material.
    BlockedSecretContent {
        /// Stable rule identifier for the match.
        rule: &'static str,
    },
    /// The candidate exceeds the configured scan size limit.
    FileTooLarge {
        /// Active scan limit in bytes.
        max_bytes: usize,
    },
}

/// Fail-closed outbound upload and export content scanner.
///
/// The scanner validates the path through [`OutboundSafetyPolicy`], pins and
/// inspects a regular file without following links, and rejects private-key
/// headers, scoped secret values (including inside binary payloads), and text
/// that the redactor would change.
pub struct OutboundUploadScanner<'a> {
    policy: &'a OutboundSafetyPolicy,
    secrets: Option<&'a SecretScope>,
    max_bytes: usize,
}

impl fmt::Debug for OutboundUploadScanner<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OutboundUploadScanner")
            .field("max_bytes", &self.max_bytes)
            .field("has_secrets", &self.secrets.is_some())
            .finish()
    }
}

impl<'a> OutboundUploadScanner<'a> {
    /// Build a scanner with the default 4 MiB limit.
    #[must_use]
    pub fn new(policy: &'a OutboundSafetyPolicy, secrets: Option<&'a SecretScope>) -> Self {
        Self {
            policy,
            secrets,
            max_bytes: DEFAULT_MAX_UPLOAD_SCAN_BYTES,
        }
    }

    /// Build a scanner with an explicit byte limit.
    ///
    /// A zero limit and limits above [`MAX_UPLOAD_SCAN_CAP_BYTES`] are rejected
    /// rather than clamped silently.
    pub fn with_max_bytes(
        policy: &'a OutboundSafetyPolicy,
        secrets: Option<&'a SecretScope>,
        max_bytes: usize,
    ) -> Result<Self, HermesError> {
        if max_bytes == 0 {
            return Err(HermesError::Validation(
                "outbound upload scan limit must be greater than zero".to_owned(),
            ));
        }
        if max_bytes > MAX_UPLOAD_SCAN_CAP_BYTES {
            return Err(HermesError::Validation(format!(
                "outbound upload scan limit exceeds the {MAX_UPLOAD_SCAN_CAP_BYTES}-byte cap"
            )));
        }
        Ok(Self {
            policy,
            secrets,
            max_bytes,
        })
    }

    /// Scan an in-memory payload.
    ///
    /// The size check runs first, followed by raw-byte private-key header
    /// detection, contiguous scoped-secret matching (valid for binary input),
    /// and finally a text redaction pass.
    pub fn scan_bytes(&self, bytes: &[u8]) -> Result<(), &'static str> {
        self.scan_bytes_with_scope(bytes, self.secrets)
    }

    /// Scan an in-memory payload against an explicit secret scope.
    ///
    /// Callers that must enforce more than one independent [`SecretScope`] (for
    /// example a profile store plus gateway credentials) run this once per
    /// scope over the exact same bytes. The size, private-key-header, and
    /// redactor checks are identical to [`Self::scan_bytes`]; only the scoped
    /// secret store changes.
    pub fn scan_bytes_with_scope(
        &self,
        bytes: &[u8],
        scope: Option<&SecretScope>,
    ) -> Result<(), &'static str> {
        if bytes.len() > self.max_bytes {
            return Err("payload_too_large");
        }
        if contains_private_key_header(bytes) {
            return Err("private_key_material");
        }
        if let Some(scope) = scope
            && scope.contains_secret_bytes(bytes)
        {
            return Err("scoped_secret_match");
        }
        let text = String::from_utf8_lossy(bytes);
        if Redactor::redact_text(&text, scope) != text.as_ref() {
            return Err("redactor_secret_match");
        }
        Ok(())
    }

    /// Validate, open without following links, verify identity, and return the
    /// exact bytes that passed content scanning.
    ///
    /// Device and process pseudo-files are rejected by the raw read guard before
    /// the upload check or any open. The opened descriptor and the path are
    /// identity-pinned before and after the bounded read, and all read, upload,
    /// and content guards run again before the payload is returned. Callers that
    /// already hold a confined descriptor should prefer
    /// [`Self::scan_and_read_pinned_file`] to eliminate path lookup between
    /// validation and reading.
    pub fn scan_and_read_file(
        &self,
        raw_path: &Path,
    ) -> Result<VerifiedUploadPayload, UploadScanOutcome> {
        if let Err(denial) = self.policy.check_read_path(raw_path) {
            return Err(UploadScanOutcome::BlockedPath(denial));
        }
        let canonical_path = match self.policy.check_outbound_upload(raw_path) {
            Ok(path) => path,
            Err(denial) => return Err(UploadScanOutcome::BlockedPath(denial)),
        };

        #[cfg(unix)]
        {
            self.scan_and_read_file_unix(&canonical_path)
        }
        #[cfg(windows)]
        {
            self.scan_and_read_file_windows(&canonical_path)
        }
        #[cfg(all(not(unix), not(windows)))]
        {
            let _ = &canonical_path;
            Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError))
        }
    }

    /// Validate and scan an already-opened descriptor without resolving a pathname.
    ///
    /// `display_path` is the caller-visible path that must satisfy the outbound
    /// read and upload policies; `canonical_path` is the pre-resolved path under
    /// the caller's confinement root; `file` is the exact descriptor the caller
    /// opened for that path. The descriptor must be a regular file matching the
    /// no-follow metadata of `canonical_path`, and its identity is inspected
    /// before and after the bounded read. The returned bytes are the bytes that
    /// were scanned, so a concurrent rename or symlink swap cannot substitute a
    /// different file between validation and use on supported platforms.
    pub fn scan_and_read_pinned_file(
        &self,
        display_path: &Path,
        canonical_path: &Path,
        file: &std::fs::File,
    ) -> Result<VerifiedUploadPayload, UploadScanOutcome> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;

        if let Err(denial) = self.policy.check_read_path(display_path) {
            return Err(UploadScanOutcome::BlockedPath(denial));
        }
        if let Err(denial) = self.policy.check_outbound_upload(display_path) {
            return Err(UploadScanOutcome::BlockedPath(denial));
        }
        if let Err(denial) = self.policy.check_read_path(canonical_path) {
            return Err(UploadScanOutcome::BlockedPath(denial));
        }
        if let Err(denial) = self.policy.check_outbound_upload(canonical_path) {
            return Err(UploadScanOutcome::BlockedPath(denial));
        }

        #[cfg(unix)]
        {
            let Ok(path_metadata) = std::fs::symlink_metadata(canonical_path) else {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            };
            let Ok(descriptor_metadata) = file.metadata() else {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            };
            if !descriptor_metadata.file_type().is_file() {
                return Err(UploadScanOutcome::BlockedPath(
                    OutboundPathDenial::NotRegularFile,
                ));
            }
            if !path_metadata.file_type().is_file()
                || (descriptor_metadata.dev(), descriptor_metadata.ino())
                    != (path_metadata.dev(), path_metadata.ino())
            {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            }
            self.read_pinned_file(canonical_path, file)
        }
        #[cfg(windows)]
        {
            let Ok(path_before_meta) = std::fs::symlink_metadata(canonical_path) else {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            };
            if metadata_is_link_or_reparse(&path_before_meta) || !path_before_meta.is_file() {
                return Err(UploadScanOutcome::BlockedPath(
                    OutboundPathDenial::NotRegularFile,
                ));
            }
            let Ok(desc_meta) = file.metadata() else {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            };
            let desc_identity =
                windows_file_identity(file, &desc_meta).map_err(UploadScanOutcome::BlockedPath)?;
            let Ok(path_before_file) = open_windows_read(canonical_path) else {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            };
            let Ok(path_before_handle_meta) = path_before_file.metadata() else {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            };
            let path_before_identity =
                windows_file_identity(&path_before_file, &path_before_handle_meta)
                    .map_err(UploadScanOutcome::BlockedPath)?;
            if (desc_identity.dev, desc_identity.ino)
                != (path_before_identity.dev, path_before_identity.ino)
            {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            }

            let payload = self.read_pinned_file(canonical_path, file)?;

            let Ok(path_after_meta) = std::fs::symlink_metadata(canonical_path) else {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            };
            if metadata_is_link_or_reparse(&path_after_meta) || !path_after_meta.is_file() {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            }
            let Ok(path_after_file) = open_windows_read(canonical_path) else {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            };
            let Ok(path_after_handle_meta) = path_after_file.metadata() else {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            };
            let path_after_identity =
                windows_file_identity(&path_after_file, &path_after_handle_meta)
                    .map_err(UploadScanOutcome::BlockedPath)?;
            if (path_after_identity.dev, path_after_identity.ino)
                != (payload.identity.dev, payload.identity.ino)
            {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            }

            if let Err(denial) = self.policy.check_read_path(canonical_path) {
                return Err(UploadScanOutcome::BlockedPath(denial));
            }
            if let Err(denial) = self.policy.check_outbound_upload(canonical_path) {
                return Err(UploadScanOutcome::BlockedPath(denial));
            }

            Ok(payload)
        }
        #[cfg(all(not(unix), not(windows)))]
        {
            let _ = (canonical_path, file);
            Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError))
        }
    }

    /// Validate, open without following links, and scan one outbound upload.
    #[must_use]
    pub fn scan_file(&self, raw_path: &Path) -> UploadScanOutcome {
        match self.scan_and_read_file(raw_path) {
            Ok(payload) => UploadScanOutcome::Clean {
                canonical_path: payload.canonical_path,
                size_bytes: payload.size_bytes,
                sha256: payload.sha256,
                identity: payload.identity,
            },
            Err(outcome) => outcome,
        }
    }

    /// Scan a validated path on Windows.
    ///
    /// The opened descriptor, the validated path before reading, and the same
    /// path after reading must expose one disk file with the same volume serial
    /// number and file index. Every handle is opened without traversing a final
    /// reparse point, and the bounded read is shared with the Unix path so both
    /// implementations apply identical content checks and size limits.
    #[cfg(windows)]
    fn scan_and_read_file_windows(
        &self,
        canonical_path: &Path,
    ) -> Result<VerifiedUploadPayload, UploadScanOutcome> {
        if let Err(denial) = self.policy.check_outbound_path(canonical_path) {
            return Err(UploadScanOutcome::BlockedPath(denial));
        }

        let Ok(file) = open_windows_read(canonical_path) else {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        };
        let Ok(desc_meta) = file.metadata() else {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        };
        let desc_identity =
            windows_file_identity(&file, &desc_meta).map_err(UploadScanOutcome::BlockedPath)?;

        let Ok(path_before_meta) = std::fs::symlink_metadata(canonical_path) else {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        };
        if metadata_is_link_or_reparse(&path_before_meta) || !path_before_meta.is_file() {
            return Err(UploadScanOutcome::BlockedPath(
                OutboundPathDenial::NotRegularFile,
            ));
        }
        let Ok(path_before_file) = open_windows_read(canonical_path) else {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        };
        let Ok(path_before_handle_meta) = path_before_file.metadata() else {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        };
        let path_before_identity =
            windows_file_identity(&path_before_file, &path_before_handle_meta)
                .map_err(UploadScanOutcome::BlockedPath)?;
        if (desc_identity.dev, desc_identity.ino)
            != (path_before_identity.dev, path_before_identity.ino)
        {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        }

        let payload = self.read_pinned_file(canonical_path, &file)?;

        let Ok(path_after_meta) = std::fs::symlink_metadata(canonical_path) else {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        };
        if metadata_is_link_or_reparse(&path_after_meta) || !path_after_meta.is_file() {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        }
        let Ok(path_after_file) = open_windows_read(canonical_path) else {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        };
        let Ok(path_after_handle_meta) = path_after_file.metadata() else {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        };
        let path_after_identity = windows_file_identity(&path_after_file, &path_after_handle_meta)
            .map_err(UploadScanOutcome::BlockedPath)?;
        if (path_after_identity.dev, path_after_identity.ino)
            != (payload.identity.dev, payload.identity.ino)
        {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        }

        if let Err(denial) = self.policy.check_read_path(canonical_path) {
            return Err(UploadScanOutcome::BlockedPath(denial));
        }
        if let Err(denial) = self.policy.check_outbound_upload(canonical_path) {
            return Err(UploadScanOutcome::BlockedPath(denial));
        }

        Ok(payload)
    }

    /// Open and identity-pin a validated Unix path for an outbound scan.
    ///
    /// Every component is opened with `O_NOFOLLOW` relative to its pinned parent,
    /// and device/inode equality binds the descriptor to the validated path before
    /// the bounded read and again afterward. Callers that already hold a confined
    /// descriptor should prefer [`Self::scan_and_read_pinned_file`] so no second
    /// path lookup is needed after validation.
    #[cfg(unix)]
    fn scan_and_read_file_unix(
        &self,
        canonical_path: &Path,
    ) -> Result<VerifiedUploadPayload, UploadScanOutcome> {
        use std::os::unix::fs::MetadataExt;

        let file =
            open_canonical_file_unix(canonical_path).map_err(UploadScanOutcome::BlockedPath)?;

        if let Err(denial) = self.policy.check_read_path(canonical_path) {
            return Err(UploadScanOutcome::BlockedPath(denial));
        }

        let Ok(path_before) = std::fs::symlink_metadata(canonical_path) else {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        };
        let Ok(before) = file.metadata() else {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        };
        if !before.is_file() {
            return Err(UploadScanOutcome::BlockedPath(
                OutboundPathDenial::NotRegularFile,
            ));
        }
        if (before.dev(), before.ino()) != (path_before.dev(), path_before.ino()) {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        }

        let payload = self.read_pinned_file(canonical_path, &file)?;

        let Ok(path_after) = std::fs::symlink_metadata(canonical_path) else {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        };
        if (path_after.dev(), path_after.ino()) != (payload.identity.dev, payload.identity.ino) {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        }

        if let Err(denial) = self.policy.check_read_path(canonical_path) {
            return Err(UploadScanOutcome::BlockedPath(denial));
        }
        if let Err(denial) = self.policy.check_outbound_upload(canonical_path) {
            return Err(UploadScanOutcome::BlockedPath(denial));
        }

        Ok(payload)
    }

    /// Read one already-opened descriptor under the scan limits and verify that
    /// its identity did not change across the read.
    ///
    /// A file with multiple hard links is refused because another name for the
    /// same underlying file could live in a credential location that the
    /// resolved path check cannot see. The descriptor must already be opened by
    /// the caller; this routine never performs a second pathname lookup.
    fn read_pinned_file(
        &self,
        canonical_path: &Path,
        file: &std::fs::File,
    ) -> Result<VerifiedUploadPayload, UploadScanOutcome> {
        #[cfg(unix)]
        {
            let Ok(before) = file.metadata() else {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            };
            if !before.is_file() {
                return Err(UploadScanOutcome::BlockedPath(
                    OutboundPathDenial::NotRegularFile,
                ));
            }
            if metadata_has_multiple_links(&before) {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            }
            let before_identity = scanned_file_identity(&before);
            if before_identity.size_bytes > self.max_bytes as u64 {
                return Err(UploadScanOutcome::FileTooLarge {
                    max_bytes: self.max_bytes,
                });
            }

            let mut bytes = Vec::new();
            let read_limit = self.max_bytes.saturating_add(1) as u64;
            if file.take(read_limit).read_to_end(&mut bytes).is_err() {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            }
            if bytes.len() > self.max_bytes {
                return Err(UploadScanOutcome::FileTooLarge {
                    max_bytes: self.max_bytes,
                });
            }

            let Ok(after) = file.metadata() else {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            };
            let after_identity = scanned_file_identity(&after);
            if !after.is_file()
                || metadata_has_multiple_links(&after)
                || after_identity != before_identity
                || after_identity.size_bytes != bytes.len() as u64
            {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            }

            self.finish_pinned_payload(canonical_path, after_identity, bytes)
        }
        #[cfg(windows)]
        {
            let Ok(before) = file.metadata() else {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            };
            let before_identity =
                windows_file_identity(file, &before).map_err(UploadScanOutcome::BlockedPath)?;
            if before_identity.size_bytes > self.max_bytes as u64 {
                return Err(UploadScanOutcome::FileTooLarge {
                    max_bytes: self.max_bytes,
                });
            }

            let mut bytes = Vec::new();
            let read_limit = self.max_bytes.saturating_add(1) as u64;
            if file.take(read_limit).read_to_end(&mut bytes).is_err() {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            }
            if bytes.len() > self.max_bytes {
                return Err(UploadScanOutcome::FileTooLarge {
                    max_bytes: self.max_bytes,
                });
            }

            let Ok(after) = file.metadata() else {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            };
            let after_identity =
                windows_file_identity(file, &after).map_err(UploadScanOutcome::BlockedPath)?;
            if after_identity != before_identity || after_identity.size_bytes != bytes.len() as u64
            {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            }

            self.finish_pinned_payload(canonical_path, after_identity, bytes)
        }
        #[cfg(all(not(unix), not(windows)))]
        {
            let _ = (canonical_path, file);
            Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError))
        }
    }

    #[cfg(any(unix, windows))]
    fn finish_pinned_payload(
        &self,
        canonical_path: &Path,
        identity: ScannedFileIdentity,
        bytes: Vec<u8>,
    ) -> Result<VerifiedUploadPayload, UploadScanOutcome> {
        let sha256 = Redactor::sha256_hex(&bytes);
        match self.scan_bytes(&bytes) {
            Ok(()) => Ok(VerifiedUploadPayload {
                canonical_path: canonical_path.to_path_buf(),
                size_bytes: bytes.len() as u64,
                sha256,
                identity,
                bytes,
            }),
            Err("payload_too_large") => Err(UploadScanOutcome::FileTooLarge {
                max_bytes: self.max_bytes,
            }),
            Err(rule) => Err(UploadScanOutcome::BlockedSecretContent { rule }),
        }
    }
}

/// Open a canonical absolute file without following any symbolic link component.
#[cfg(unix)]
fn open_canonical_file_unix(canonical_path: &Path) -> Result<std::fs::File, OutboundPathDenial> {
    use rustix::fs::{CWD, Mode, OFlags, openat};

    if !canonical_path.is_absolute() {
        return Err(OutboundPathDenial::InvalidPath);
    }
    let mut segments = Vec::new();
    for component in canonical_path.components() {
        match component {
            Component::RootDir => {}
            Component::Normal(segment) => segments.push(segment),
            Component::Prefix(_) | Component::ParentDir | Component::CurDir => {
                return Err(OutboundPathDenial::InvalidPath);
            }
        }
    }
    let Some((leaf, directories)) = segments.split_last() else {
        return Err(OutboundPathDenial::InvalidPath);
    };

    let mut directory = openat(
        CWD,
        "/",
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|_| OutboundPathDenial::IoError)?;
    for segment in directories {
        directory = openat(
            &directory,
            *segment,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(|_| OutboundPathDenial::IoError)?;
    }
    let descriptor = openat(
        &directory,
        *leaf,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::NOCTTY | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|_| OutboundPathDenial::IoError)?;
    Ok(std::fs::File::from(descriptor))
}

#[cfg(unix)]
fn scanned_file_identity(metadata: &std::fs::Metadata) -> ScannedFileIdentity {
    use std::os::unix::fs::MetadataExt;

    ScannedFileIdentity {
        dev: metadata.dev(),
        ino: metadata.ino(),
        size_bytes: metadata.len(),
        mtime_secs: metadata.mtime(),
        mtime_nanos: metadata.mtime_nsec(),
        ctime_secs: metadata.ctime(),
        ctime_nanos: metadata.ctime_nsec(),
    }
}

#[cfg(windows)]
const FILE_ATTRIBUTE_REPARSE_POINT: u64 = 0x0000_0400;

#[cfg(windows)]
fn windows_file_identity(
    file: &std::fs::File,
    metadata: &std::fs::Metadata,
) -> Result<ScannedFileIdentity, OutboundPathDenial> {
    let file_type = winapi_util::file::typ(file).map_err(|_| OutboundPathDenial::NotRegularFile)?;
    if !file_type.is_disk() {
        return Err(OutboundPathDenial::NotRegularFile);
    }

    let information =
        winapi_util::file::information(file).map_err(|_| OutboundPathDenial::IoError)?;
    if (information.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
        || metadata_is_link_or_reparse(metadata)
        || !metadata.is_file()
    {
        return Err(OutboundPathDenial::NotRegularFile);
    }
    if information.number_of_links() > 1 {
        return Err(OutboundPathDenial::IoError);
    }

    let dev = information.volume_serial_number();
    let ino = information.file_index();
    if dev == 0 || ino == 0 {
        return Err(OutboundPathDenial::IoError);
    }

    let modified = metadata.modified().ok();
    let created = metadata.created().ok();
    let (mtime_secs, mtime_nanos) = duration_parts(modified);
    let (ctime_secs, ctime_nanos) = duration_parts(created);

    Ok(ScannedFileIdentity {
        dev,
        ino,
        size_bytes: information.file_size(),
        mtime_secs,
        mtime_nanos,
        ctime_secs,
        ctime_nanos,
    })
}

#[cfg(any(windows, test))]
fn duration_parts(time: Option<std::time::SystemTime>) -> (i64, i64) {
    let Some(time) = time else {
        return (0, 0);
    };
    match time.duration_since(std::time::UNIX_EPOCH) {
        Ok(duration) => (
            i64::try_from(duration.as_secs()).unwrap_or(i64::MAX),
            i64::from(duration.subsec_nanos()),
        ),
        Err(error) => {
            let duration = error.duration();
            let seconds = i64::try_from(duration.as_secs()).map_or(i64::MIN, i64::saturating_neg);
            (seconds, -i64::from(duration.subsec_nanos()))
        }
    }
}

/// Whether metadata describes a symlink or another Windows reparse point.
#[cfg(windows)]
fn metadata_is_link_or_reparse(metadata: &std::fs::Metadata) -> bool {
    metadata.file_type().is_symlink() || is_windows_reparse_point(metadata)
}

#[cfg(windows)]
fn is_windows_reparse_point(metadata: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;

    u64::from(metadata.file_attributes()) & FILE_ATTRIBUTE_REPARSE_POINT != 0
}

#[cfg(unix)]
fn metadata_has_multiple_links(metadata: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;

    metadata.nlink() > 1
}

/// Open a Windows upload path without following a final reparse point.
///
/// Sharing read, write, and delete access lets a second handle to the same
/// validated path be opened for identity comparison while the descriptor is
/// still open. `FILE_FLAG_OPEN_REPARSE_POINT` keeps the final component itself
/// as the handle target instead of traversing it.
#[cfg(windows)]
fn open_windows_read(path: &Path) -> std::io::Result<std::fs::File> {
    use std::os::windows::fs::OpenOptionsExt;

    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const FILE_SHARE_DELETE: u32 = 0x0000_0004;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

    std::fs::OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
}

fn contains_private_key_header(bytes: &[u8]) -> bool {
    const BEGIN: &[u8] = b"-----BEGIN";
    const CLOSE: &[u8] = b"-----";
    if bytes.len() < BEGIN.len().saturating_add(CLOSE.len()) {
        return false;
    }
    for start in 0..=bytes.len().saturating_sub(BEGIN.len()) {
        let Some(candidate) = bytes.get(start..start.saturating_add(BEGIN.len())) else {
            continue;
        };
        if !candidate.eq_ignore_ascii_case(BEGIN) {
            continue;
        }
        let header_start = start.saturating_add(BEGIN.len());
        let header_end = header_start
            .saturating_add(PEM_PRIVATE_KEY_HEADER_WINDOW)
            .min(bytes.len());
        let Some(window) = bytes.get(header_start..header_end) else {
            continue;
        };
        let line_end = window
            .iter()
            .position(|byte| matches!(*byte, b'\r' | b'\n'))
            .unwrap_or(window.len());
        let Some(header_line) = window.get(..line_end) else {
            continue;
        };
        let Some(close_offset) = header_line
            .windows(CLOSE.len())
            .rposition(|candidate| candidate == CLOSE)
        else {
            continue;
        };
        let Some(header) = header_line.get(..close_offset) else {
            continue;
        };
        if header_has_private_key_tokens(header) {
            return true;
        }
    }
    false
}

fn header_has_private_key_tokens(header: &[u8]) -> bool {
    let mut saw_private_or_secret = false;
    let mut saw_key = false;
    for part in header
        .split(|byte| byte.is_ascii_whitespace() || matches!(*byte, b'-' | b'_'))
        .filter(|part| !part.is_empty())
    {
        if part.eq_ignore_ascii_case(b"PRIVATEKEY") || part.eq_ignore_ascii_case(b"SECRETKEY") {
            return true;
        }
        saw_private_or_secret |=
            part.eq_ignore_ascii_case(b"PRIVATE") || part.eq_ignore_ascii_case(b"SECRET");
        saw_key |= part.eq_ignore_ascii_case(b"KEY");
    }
    saw_private_or_secret && saw_key
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::{TempDir, tempdir};

    struct Fixture {
        temporary_directory: TempDir,
        workspace: PathBuf,
        home: PathBuf,
        active: PathBuf,
        root_profile: PathBuf,
        sibling: PathBuf,
        policy: OutboundSafetyPolicy,
    }

    impl Fixture {
        fn new() -> Self {
            let temporary_directory = tempdir().unwrap();
            // The policy reports canonical paths, and the temporary directory may be spelled
            // through a symlink (macOS) or a short name (Windows).
            let base = canonical(temporary_directory.path());
            let workspace = base.join("workspace");
            let home = base.join("operator-home");
            let active = base.join("profiles/active");
            let root_profile = base.join("profiles/root");
            let sibling = base.join("profiles/sibling");
            for directory in [&workspace, &home, &active, &root_profile, &sibling] {
                std::fs::create_dir_all(directory).unwrap();
            }
            let policy = OutboundSafetyPolicy::from_profile_homes(
                [home.clone()],
                active.clone(),
                root_profile.clone(),
                [sibling.clone()],
            );
            Self {
                temporary_directory,
                workspace,
                home,
                active,
                root_profile,
                sibling,
                policy,
            }
        }

        fn all_hermes_roots(&self) -> [&Path; 3] {
            [&self.active, &self.root_profile, &self.sibling]
        }
    }

    /// The canonical form of an existing path as the policy reports it.
    fn canonical(path: &Path) -> PathBuf {
        strip_windows_verbatim_drive(&std::fs::canonicalize(path).unwrap())
    }

    fn write_file(path: &Path) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, b"ordinary test data").unwrap();
    }

    fn synthetic_pgp_private_key() -> String {
        [
            "-----BEGIN ",
            "PGP ",
            "PRIVATE",
            " KEY BLOCK",
            "-----",
            "\n",
        ]
        .concat()
    }

    fn synthetic_whitespace_private_key() -> String {
        ["-----BEGIN", "  ", "PRIVATE", "\t", "KEY", "-----", "\n"].concat()
    }

    fn assert_denied(result: &Result<PathBuf, OutboundPathDenial>, expected: OutboundPathDenial) {
        assert_eq!(result, &Err(expected));
    }

    fn test_file_identity(path: &Path) -> ScannedFileIdentity {
        #[cfg(unix)]
        {
            scanned_file_identity(&std::fs::metadata(path).unwrap())
        }
        #[cfg(windows)]
        {
            let file = open_windows_read(path).unwrap();
            let metadata = std::fs::symlink_metadata(path).unwrap();
            windows_file_identity(&file, &metadata).unwrap()
        }
        #[cfg(all(not(unix), not(windows)))]
        {
            panic!("file identity is unsupported on this target");
        }
    }

    #[test]
    fn exact_verbatim_local_drive_prefixes_are_stripped() {
        for (verbatim, expected) in [
            (
                r"\\?\C:\Users\runner\workspace\note.txt",
                r"C:\Users\runner\workspace\note.txt",
            ),
            (r"\\?\D:\", "D:\\"),
            (r"\\?\z:\deep\nested\file.txt", r"z:\deep\nested\file.txt"),
            (r"\\?\C:\trailing\", "C:\\trailing\\"),
        ] {
            assert_eq!(
                strip_windows_verbatim_drive(Path::new(verbatim)),
                PathBuf::from(expected),
                "{verbatim}"
            );
        }
    }

    #[test]
    fn verbatim_unc_prefixes_are_never_rewritten() {
        for unchanged in [
            r"\\?\UNC\server\share\file",
            r"\\?\UNC\server\share",
            r"\\?\unc\server\share\file.txt",
        ] {
            assert_eq!(
                strip_windows_verbatim_drive(Path::new(unchanged)),
                PathBuf::from(unchanged),
                "{unchanged}"
            );
        }
    }

    #[test]
    fn non_drive_namespaces_and_malformed_spellings_are_never_stripped() {
        for unchanged in [
            r"\\?\UNC",
            r"\\?\UNC\",
            r"\\?\GLOBALROOT\Device\Harddisk0",
            r"\\?\PhysicalDrive0",
            r"\\.\PhysicalDrive0",
            r"\??\C:\secret.txt",
            r"\\host\share",
            r"\\host\share\file.txt",
            "//?/C:/secret.txt",
            "//./PhysicalDrive0",
            r"\\?\C:relative",
            r"\\?\C:",
            r"\\?\1:\path",
            r"\\?",
            r"\\?\",
            "/tmp/workspace/note.txt",
            r"C:\Users\runner\workspace\note.txt",
            "relative/note.txt",
            "",
        ] {
            assert_eq!(
                strip_windows_verbatim_drive(Path::new(unchanged)),
                PathBuf::from(unchanged),
                "{unchanged}"
            );
        }
    }

    #[test]
    fn user_supplied_verbatim_paths_are_still_rejected_by_every_entry_point() {
        let fixture = Fixture::new();
        let verbatim = Path::new(r"\\?\C:\secret.txt");
        assert_eq!(
            check_raw_path(verbatim),
            Err(OutboundPathDenial::InvalidPath)
        );
        assert_denied(
            &fixture.policy.check_outbound_path(verbatim),
            OutboundPathDenial::InvalidPath,
        );
        assert_denied(
            &fixture.policy.check_outbound_upload(verbatim),
            OutboundPathDenial::InvalidPath,
        );
        assert_denied(
            &fixture.policy.check_read_path(verbatim),
            OutboundPathDenial::InvalidPath,
        );
        assert_denied(
            &fixture.policy.check_write_path(verbatim),
            OutboundPathDenial::InvalidPath,
        );
    }

    #[test]
    fn verbatim_policy_roots_match_identical_clean_roots() {
        let verbatim =
            OutboundSafetyPolicy::new([r"\\?\C:\Users\runner"], [r"\\?\C:\Users\runner\.hermes"]);
        let clean = OutboundSafetyPolicy::new([r"C:\Users\runner"], [r"C:\Users\runner\.hermes"]);
        assert_eq!(verbatim, clean);
    }

    #[test]
    fn every_sensitive_home_directory_is_blocked_lexically_and_after_resolution() {
        let fixture = Fixture::new();
        for &entry in SENSITIVE_HOME_DIRS {
            let existing = fixture.home.join(entry).join("artifact.txt");
            write_file(&existing);
            assert_denied(
                &fixture.policy.check_outbound_upload(&existing),
                OutboundPathDenial::HomeCredentialDir,
            );

            let folded_case = fixture
                .home
                .join(entry.to_uppercase())
                .join("not-created.txt");
            assert_denied(
                &fixture.policy.check_outbound_path(&folded_case),
                OutboundPathDenial::HomeCredentialDir,
            );
        }
        assert_eq!(SENSITIVE_HOME_DIRS.len(), 12);
    }

    #[test]
    fn sensitive_home_directories_are_blocked_below_nested_components() {
        let fixture = Fixture::new();
        for relative in [
            "backup/.aws/credentials",
            "backup/.ssh/config",
            "backup/.config/gh/hosts.yml",
            "backup/.config/gcloud/credentials.db",
            "backup/AppData/Roaming/gcloud/credentials.db",
            "backup/AppData/Roaming/GitHub CLI/hosts.yml",
        ] {
            let path = fixture.home.join(relative);
            write_file(&path);
            assert_denied(
                &fixture.policy.check_outbound_upload(&path),
                OutboundPathDenial::HomeCredentialDir,
            );
        }
    }

    #[test]
    fn unicode_case_folding_covers_sensitive_directory_names() {
        let fixture = Fixture::new();
        let path = fixture.home.join(".\u{17f}sh").join("artifact.txt");
        write_file(&path);
        assert_denied(
            &fixture.policy.check_outbound_upload(&path),
            OutboundPathDenial::HomeCredentialDir,
        );
    }

    #[test]
    fn credential_globs_and_home_credential_filenames_are_blocked() {
        let fixture = Fixture::new();
        for name in [
            ".env",
            ".env.local",
            ".envrc",
            "server.key",
            "cert.pem",
            "bundle.p12",
            "bundle.pfx",
            "id_rsa_backup",
            "id_dsa",
            "id_ecdsa",
            "id_ed25519_backup",
            ".bash_history",
            ".netrc",
            "_netrc",
            ".npmrc",
            ".pypirc",
            ".git-credentials",
            ".pgpass",
            ".op.env",
            ".bashrc",
            ".zshrc",
            ".profile",
            ".bash_profile",
            ".zprofile",
            ".ENV.LOCAL",
            ".BASHRC",
            "SERVER.KEY",
        ] {
            for base in [&fixture.workspace, &fixture.home] {
                let path = base.join(name);
                write_file(&path);
                assert_denied(
                    &fixture.policy.check_outbound_upload(&path),
                    OutboundPathDenial::CredentialFileName,
                );
            }
        }
    }

    #[test]
    fn every_hermes_credential_store_is_blocked_for_every_profile_root() {
        let fixture = Fixture::new();
        let protected = [
            "auth.json",
            "auth.json.backup",
            "auth.lock",
            "credentials",
            "config.yaml",
            ".env",
            ".op.env",
            ".anthropic_oauth.json",
            "auth/google_oauth.json",
            "webhook_subscriptions.json",
            ".proxy_token.12345.tmp",
            "mcp-tokens/token.json",
            "proxy_token",
            "bws_cache.json",
            "bws_cache.enc.json",
            "op_cache.json",
            "photon-sidecar.json",
            "cache/bws_cache.json",
            "cache/bws_cache.enc.json",
            "cache/op_cache.json",
            "runtime/photon-sidecar.json",
            "google_token.json",
            "google_client_secret.json",
            "google_oauth_pending.json",
            "skills/.hub/token.json",
            "vault/item.json",
            "webapp/index.html",
            "sessions/session.json",
            "state.db",
            "state.db-wal",
            "state.db-shm",
            "state.db-journal",
            "state.db.backup",
            "kanban.db",
            "kanban.db-wal",
            "browser-profile/default/preferences.json",
            "browser-profiles/default/preferences.json",
            "pairing/request.json",
            "platforms/pairing/request.json",
            "whatsapp/session/credentials.json",
            "platforms/whatsapp/session/credentials.json",
            "matrix/store/state.json",
            "platforms/matrix/store/state.json",
            "backend_migration/migration.json",
        ];
        for root in fixture.all_hermes_roots() {
            for relative in protected {
                let path = root.join(relative);
                write_file(&path);
                assert_denied(
                    &fixture.policy.check_outbound_upload(&path),
                    OutboundPathDenial::HermesCredentialStore,
                );
            }
        }
    }

    #[test]
    fn hermes_credential_directories_are_blocked_themselves() {
        let fixture = Fixture::new();
        for root in fixture.all_hermes_roots() {
            for &relative in HERMES_CREDENTIAL_DIRS {
                let directory = root.join(relative);
                std::fs::create_dir_all(&directory).unwrap();
                assert_denied(
                    &fixture.policy.check_outbound_path(&directory),
                    OutboundPathDenial::HermesCredentialStore,
                );
            }
        }
    }

    #[test]
    fn ordinary_project_files_and_missing_media_targets_are_allowed() {
        let fixture = Fixture::new();
        let project_auth = fixture.workspace.join("project/auth.json");
        let report = fixture.workspace.join("report.json");
        write_file(&project_auth);
        write_file(&report);
        assert_eq!(
            fixture.policy.check_outbound_upload(&project_auth),
            Ok(canonical(&project_auth))
        );
        assert_eq!(
            fixture.policy.check_outbound_upload(&report),
            Ok(canonical(&report))
        );
        let missing = fixture.workspace.join("project/new-report.json");
        assert!(fixture.policy.check_outbound_path(&missing).is_ok());
        let unrelated_store = fixture.workspace.join("mcp-tokens/example.json");
        write_file(&unrelated_store);
        assert!(
            fixture
                .policy
                .check_outbound_upload(&unrelated_store)
                .is_ok()
        );
    }

    #[test]
    fn broad_roots_are_blocked() {
        let fixture = Fixture::new();
        assert_denied(
            &fixture.policy.check_outbound_path(Path::new("/")),
            OutboundPathDenial::BroadRoot,
        );
        assert_denied(
            &fixture.policy.check_outbound_path(&fixture.home),
            OutboundPathDenial::BroadRoot,
        );
        assert_denied(
            &fixture.policy.check_read_path(Path::new("/")),
            OutboundPathDenial::BroadRoot,
        );
        assert_denied(
            &fixture.policy.check_read_path(&fixture.home),
            OutboundPathDenial::BroadRoot,
        );
        for root in fixture.all_hermes_roots() {
            assert_denied(
                &fixture.policy.check_outbound_path(root),
                OutboundPathDenial::BroadRoot,
            );
            assert_denied(
                &fixture.policy.check_read_path(root),
                OutboundPathDenial::BroadRoot,
            );
        }
        for drive_root in [r"C:\", "D:/"] {
            assert_denied(
                &fixture.policy.check_outbound_path(Path::new(drive_root)),
                OutboundPathDenial::BroadRoot,
            );
            assert_denied(
                &fixture.policy.check_read_path(Path::new(drive_root)),
                OutboundPathDenial::BroadRoot,
            );
            assert_denied(
                &fixture.policy.check_write_path(Path::new(drive_root)),
                OutboundPathDenial::BroadRoot,
            );
        }
    }

    #[test]
    fn workspace_directly_inside_hermes_home_stays_writable_but_stores_stay_blocked() {
        // A workspace folder placed directly inside a Hermes home must keep
        // ordinary writes allowed, while the home root itself, its credential
        // store, and links into that store stay refused.
        let fixture = Fixture::new();
        let hermes_home = &fixture.active;
        let index = hermes_home.join("workspace/site/index.html");
        write_file(&index);
        assert_eq!(
            fixture.policy.check_write_path(&index),
            Ok(canonical(&index))
        );

        assert_denied(
            &fixture.policy.check_write_path(hermes_home),
            OutboundPathDenial::BroadRoot,
        );

        let credentials = hermes_home.join("auth.json");
        write_file(&credentials);
        assert_denied(
            &fixture.policy.check_write_path(&credentials),
            OutboundPathDenial::HermesCredentialStore,
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let link = hermes_home.join("workspace/link");
            symlink(&credentials, &link).unwrap();
            assert_denied(
                &fixture.policy.check_write_path(&link),
                OutboundPathDenial::HermesCredentialStore,
            );
        }
    }

    #[test]
    fn nt_unc_device_and_drive_relative_paths_are_rejected() {
        let fixture = Fixture::new();
        for invalid in [
            "",
            "bad\0name",
            r"\??\C:\secret.txt",
            r"\\?\C:\secret.txt",
            r"\\.\PhysicalDrive0",
            r"\\host\share",
            "//?/C:/secret.txt",
            "//./PhysicalDrive0",
            "//host/share/secret.txt",
            "/??/UNC/host/share",
            r"\??/C:/Windows",
            r"\/??/UNC/host/share",
            "//?/GLOBALROOT/Device/Harddisk0",
            "CON",
            "C:CON",
            "C:NUL.txt",
            "report/PRN.txt",
            r"C:\AUX\artifact.txt",
            "com1.txt",
            "COM0.txt",
            "LPT0.txt",
            "LPT9:stream",
            "C:foo",
            "D:.env",
            "C:",
            "report/C:foo",
            r"\\?\UNC\server\share\file",
        ] {
            assert_eq!(
                check_raw_path(Path::new(invalid)),
                Err(OutboundPathDenial::InvalidPath),
                "{invalid}"
            );
            assert_denied(
                &fixture.policy.check_outbound_path(Path::new(invalid)),
                OutboundPathDenial::InvalidPath,
            );
            assert_denied(
                &fixture.policy.check_outbound_upload(Path::new(invalid)),
                OutboundPathDenial::InvalidPath,
            );
        }
    }

    #[test]
    fn ntfs_alternate_data_streams_are_rejected_while_drive_prefixes_are_allowed() {
        let fixture = Fixture::new();
        for invalid in [
            "foo.txt:stream",
            "foo::$DATA",
            "report/secret.txt:hidden",
            "report/secret.txt::$DATA",
            "report.txt:",
            "directory/name:",
            r"C:\safe\report.txt:hidden",
            r"C:\safe\report.txt::$DATA",
            r"C:\safe\report.txt:",
        ] {
            assert_eq!(
                check_raw_path(Path::new(invalid)),
                Err(OutboundPathDenial::InvalidPath),
                "{invalid}"
            );
            assert_eq!(
                validate_candidate_path(Path::new(invalid)),
                Err(OutboundPathDenial::InvalidPath),
                "{invalid}"
            );
            assert_denied(
                &fixture
                    .policy
                    .check_outbound_path(&fixture.workspace.join(invalid)),
                OutboundPathDenial::InvalidPath,
            );
        }
        for valid in [
            r"C:\safe\report.txt",
            "C:/safe/report.txt",
            r"c:\safe\report.txt",
        ] {
            assert_eq!(check_raw_path(Path::new(valid)), Ok(()), "{valid}");
            assert_eq!(validate_candidate_path(Path::new(valid)), Ok(()), "{valid}");
        }
        assert_eq!(
            validate_candidate_path(Path::new(r"\\?\C:\safe\report.txt")),
            Ok(())
        );
    }

    #[test]
    fn absolute_normalization_rejects_drive_relative_and_network_spellings() {
        for invalid in [
            "C:foo",
            "D:.env",
            "C:",
            "report/C:foo",
            r"\\server\share\file",
            "//server/share/file",
        ] {
            assert_eq!(
                absolute_normalized(Path::new(invalid)),
                Err(OutboundPathDenial::InvalidPath),
                "{invalid}"
            );
        }
    }

    #[test]
    fn every_ascii_control_byte_is_rejected_before_filesystem_access() {
        let fixture = Fixture::new();
        for byte in (0x00_u8..=0x1F).chain(std::iter::once(0x7F)) {
            let invalid = format!("report{}artifact.png", char::from(byte));
            assert_denied(
                &fixture.policy.check_outbound_path(Path::new(&invalid)),
                OutboundPathDenial::InvalidPath,
            );
            assert_denied(
                &fixture.policy.check_outbound_upload(Path::new(&invalid)),
                OutboundPathDenial::InvalidPath,
            );
        }
    }

    #[test]
    fn unicode_controls_bidi_and_format_characters_are_rejected() {
        let fixture = Fixture::new();
        for invalid in [
            "report\u{202e}gpj.exe",
            "report\u{200b}name.txt",
            "report\u{0085}name.txt",
            "report\u{2028}name.txt",
            "report\u{feff}name.txt",
        ] {
            assert_denied(
                &fixture.policy.check_outbound_path(Path::new(invalid)),
                OutboundPathDenial::InvalidPath,
            );
            assert_denied(
                &fixture.policy.check_outbound_upload(Path::new(invalid)),
                OutboundPathDenial::InvalidPath,
            );
        }
    }

    #[test]
    fn bidi_and_zero_width_spoofed_extensions_are_rejected() {
        let fixture = Fixture::new();
        for invalid in [
            "report\u{202E}txt.exe",
            "report\u{202A}txt.exe",
            "report\u{202D}txt.exe",
            "report\u{2066}txt.exe",
            "report\u{2069}txt.exe",
            "report\u{200E}txt.exe",
            "report\u{200F}txt.exe",
            "report\u{061C}txt.exe",
            ".e\u{200B}nv",
            ".e\u{200C}nv",
            ".e\u{200D}nv",
            ".\u{FEFF}env",
        ] {
            assert_eq!(
                check_raw_path(Path::new(invalid)),
                Err(OutboundPathDenial::InvalidPath),
                "{invalid:?}"
            );
            assert_eq!(
                validate_candidate_path(Path::new(invalid)),
                Err(OutboundPathDenial::InvalidPath),
                "{invalid:?}"
            );
            assert_denied(
                &fixture
                    .policy
                    .check_outbound_path(&fixture.workspace.join(invalid)),
                OutboundPathDenial::InvalidPath,
            );
        }
    }

    #[test]
    fn unicode_format_controls_invisible_fillers_and_variation_selectors_are_rejected() {
        let fixture = Fixture::new();
        let homes = [fixture.home.clone()];
        let hermes_roots = [
            fixture.active.clone(),
            fixture.root_profile.clone(),
            fixture.sibling.clone(),
        ];
        for character in [
            '\u{0600}',
            '\u{06dd}',
            '\u{070f}',
            '\u{08e2}',
            '\u{110bd}',
            '\u{13430}',
            '\u{e0100}',
            '\u{e01ef}',
        ] {
            let invalid = format!("report{character}name.txt");
            let path = Path::new(&invalid);
            assert_eq!(
                validate_raw_path(path),
                Err(OutboundPathDenial::InvalidPath),
                "{character:?}"
            );
            assert_eq!(
                OutboundSafetyPolicy::check_candidate(path, &homes, &hermes_roots),
                Err(OutboundPathDenial::InvalidPath),
                "{character:?}"
            );
            assert_eq!(
                check_read_candidate(path, &homes, &hermes_roots),
                Err(OutboundPathDenial::InvalidPath),
                "{character:?}"
            );
            assert_denied(
                &fixture.policy.check_outbound_path(path),
                OutboundPathDenial::InvalidPath,
            );
            assert_denied(
                &fixture.policy.check_read_path(path),
                OutboundPathDenial::InvalidPath,
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn non_utf8_path_bytes_fail_closed_at_every_entry_point() {
        use std::os::unix::ffi::OsStrExt;

        let fixture = Fixture::new();
        let invalid = Path::new(OsStr::from_bytes(b"bad\xff.env"));
        assert_eq!(
            check_raw_path(invalid),
            Err(OutboundPathDenial::InvalidPath)
        );
        assert_denied(
            &fixture.policy.check_outbound_path(invalid),
            OutboundPathDenial::InvalidPath,
        );
        assert_denied(
            &fixture.policy.check_outbound_upload(invalid),
            OutboundPathDenial::InvalidPath,
        );
        assert_denied(
            &fixture.policy.check_read_path(invalid),
            OutboundPathDenial::InvalidPath,
        );
        assert_denied(
            &fixture.policy.check_write_path(invalid),
            OutboundPathDenial::InvalidPath,
        );
        assert!(is_blocked_device_path(invalid));
        assert!(is_pseudo_filesystem_write_path(invalid));
        assert!(is_blocked_credential_filename(invalid, false));
    }

    #[test]
    fn upload_rejects_a_directory() {
        let fixture = Fixture::new();
        let directory = fixture.workspace.join("images");
        std::fs::create_dir(&directory).unwrap();
        assert_denied(
            &fixture.policy.check_outbound_upload(&directory),
            OutboundPathDenial::NotRegularFile,
        );
        assert!(fixture.policy.check_outbound_path(&directory).is_ok());
    }

    #[test]
    fn missing_paths_are_not_regular_uploads() {
        let fixture = Fixture::new();
        assert_denied(
            &fixture
                .policy
                .check_outbound_upload(&fixture.workspace.join("missing.png")),
            OutboundPathDenial::NotRegularFile,
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_cannot_hide_home_or_sibling_profile_credentials() {
        use std::os::unix::fs::symlink;

        let fixture = Fixture::new();
        let private_key = fixture.home.join(".ssh/id_ed25519");
        write_file(&private_key);
        let key_link = fixture.workspace.join("harmless-image.png");
        symlink(&private_key, &key_link).unwrap();
        assert_denied(
            &fixture.policy.check_outbound_upload(&key_link),
            OutboundPathDenial::HomeCredentialDir,
        );

        let sibling_auth = fixture.sibling.join("auth.json");
        write_file(&sibling_auth);
        let auth_link = fixture.workspace.join("ordinary-response.json");
        symlink(&sibling_auth, &auth_link).unwrap();
        assert_denied(
            &fixture.policy.check_outbound_upload(&auth_link),
            OutboundPathDenial::HermesCredentialStore,
        );

        let missing_target = fixture.workspace.join("future-image.png");
        let directory_link = fixture.workspace.join("linked-media");
        symlink(fixture.home.join(".ssh"), &directory_link).unwrap();
        assert_denied(
            &fixture
                .policy
                .check_outbound_path(&directory_link.join(missing_target.file_name().unwrap())),
            OutboundPathDenial::HomeCredentialDir,
        );
    }

    #[cfg(unix)]
    #[test]
    fn uploads_reject_fifos_sockets_and_broken_links() {
        use std::os::unix::fs::symlink;
        use std::os::unix::net::UnixListener;
        use std::process::Command;

        let fixture = Fixture::new();
        let fifo = fixture.workspace.join("stream.fifo");
        assert!(
            Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success()
        );
        assert_denied(
            &fixture.policy.check_outbound_upload(&fifo),
            OutboundPathDenial::NotRegularFile,
        );

        let socket = fixture.workspace.join("service.socket");
        let _listener = UnixListener::bind(&socket).unwrap();
        assert_denied(
            &fixture.policy.check_outbound_upload(&socket),
            OutboundPathDenial::NotRegularFile,
        );

        let broken_link = fixture.workspace.join("broken.png");
        symlink(fixture.workspace.join("absent-target.png"), &broken_link).unwrap();
        assert_denied(
            &fixture.policy.check_outbound_upload(&broken_link),
            OutboundPathDenial::NotRegularFile,
        );
        assert_denied(
            &fixture.policy.check_outbound_path(&broken_link),
            OutboundPathDenial::IoError,
        );
    }

    #[test]
    fn denial_messages_are_neutral_and_path_redacted() {
        let fixture = Fixture::new();
        let home = fixture.home.to_string_lossy();
        for denial in [
            OutboundPathDenial::InvalidPath,
            OutboundPathDenial::BroadRoot,
            OutboundPathDenial::HomeCredentialDir,
            OutboundPathDenial::CredentialFileName,
            OutboundPathDenial::HermesCredentialStore,
            OutboundPathDenial::BlockedDevicePath,
            OutboundPathDenial::PseudoFilesystemWrite,
            OutboundPathDenial::NotRegularFile,
            OutboundPathDenial::IoError,
        ] {
            let message = denial.to_string();
            assert!(!message.contains(home.as_ref()));
            assert!(!message.contains("artifact.txt"));
            assert!(!message.contains("ordinary test data"));
        }
    }

    #[test]
    fn device_and_pseudo_filesystem_classification_matches_the_contract() {
        for path in [
            "/dev/zero",
            "/dev/random",
            "/dev/urandom",
            "/dev/full",
            "/dev/fd/0",
            "/dev/fd/1",
            "/dev/fd/2",
            "/dev/stdout",
            "/proc/self/environ",
            "/proc/4321/cmdline",
            "/proc/4321/task/8765/maps",
            "/proc/self/smaps_rollup",
            "/proc",
            "/proc/self/status",
            "/proc/self/mountinfo",
            "/proc/1/environ",
            "/proc/1/fdinfo/0",
            "/proc/sys/kernel/randomize_va_space",
            "/proc/4321/fdinfo/7",
            "/sys/kernel/notes",
            "/sys",
            "/dev/CONSOLE",
            "/DEV/TTY",
            "/DEV/NULL",
        ] {
            assert!(is_blocked_device_path(Path::new(path)), "{path}");
        }
        assert!(!is_blocked_device_path(Path::new("/dev/null")));
        assert!(is_blocked_device_path(Path::new("/dev/shm/note")));

        for path in [
            "/dev/sda",
            "/proc/self/mem",
            "/sys/kernel",
            "/DEV/SHM/x",
            "/dev",
        ] {
            assert!(is_pseudo_filesystem_write_path(Path::new(path)), "{path}");
        }
        for path in ["/dev/shm", "/dev/shm/ok", "proc/self/mem", "relative/dev"] {
            assert!(!is_pseudo_filesystem_write_path(Path::new(path)), "{path}");
        }
    }

    #[test]
    fn every_proc_and_sys_path_is_blocked_by_default() {
        for path in [
            "/proc",
            "/proc/",
            "/proc/self/fd/0",
            "/proc/self/fd/1",
            "/proc/self/fd/2",
            "/proc/4321/environ",
            "/proc/4321/cmdline",
            "/proc/4321/maps",
            "/proc/4321/smaps",
            "/proc/4321/smaps_rollup",
            "/proc/4321/numa_maps",
            "/proc/4321/mem",
            "/proc/4321/auxv",
            "/proc/4321/pagemap",
            "/proc/4321/task/8765/fd/2",
            "/proc/./self/../self/environ",
            "/PROC/self/ENVIRON",
            "/Proc/Self/Fd/1",
            "/proc/self/status",
            "/proc/self/mountinfo",
            "/proc/self/environ.bak",
            "/proc/self/memory",
            "/proc/1/fdinfo/0",
            "/proc/sys/kernel",
            "/sys",
            "/sys/kernel/notes",
        ] {
            assert!(is_blocked_device_path(Path::new(path)), "{path}");
        }
        for path in ["/procfs/self/environ", "proc/self/environ"] {
            assert!(!is_blocked_device_path(Path::new(path)), "{path}");
        }
    }

    #[test]
    fn device_list_matches_under_either_path_flavour() {
        for path in [
            "/dev/zero",
            "/dev/../dev/stdin",
            "/proc/1/environ",
            "/proc/self/fd/0",
            "/proc/cpuinfo",
        ] {
            assert!(
                is_blocked_device_path_with_flavour(Path::new(path), true),
                "{path}"
            );
        }
        for path in [
            r"C:\dev\zero",
            "C:/proc/1/environ",
            "/dev/null",
            "/procfs/cpuinfo",
            "notes.txt",
        ] {
            assert!(
                !is_blocked_device_path_with_flavour(Path::new(path), true),
                "{path}"
            );
        }
        for path in [
            "/dev/zero",
            r"\dev\zero",
            r"\proc\1\environ",
            r"\proc\cpuinfo",
            "/proc/1/environ",
        ] {
            assert!(
                is_blocked_device_path_with_flavour(Path::new(path), false),
                "{path}"
            );
        }
        for path in [
            r"C:\dev\zero",
            "C:/proc/1/environ",
            r"\dev\null",
            "notes.txt",
        ] {
            assert!(
                !is_blocked_device_path_with_flavour(Path::new(path), false),
                "{path}"
            );
        }
    }

    #[test]
    fn project_env_basenames_fold_case_and_keep_templates_safe() {
        for name in [
            ".env",
            ".env.local",
            ".env.development",
            ".env.production",
            ".env.test",
            ".env.staging",
            ".envrc",
            ".op.env",
            ".ENV.LOCAL",
            ".env.\u{17f}taging",
        ] {
            assert!(is_project_env_basename(name), "{name}");
        }
        for name in [".env.example", ".env.sample", ".env.template", "notes.env"] {
            assert!(!is_project_env_basename(name), "{name}");
        }
    }

    #[test]
    fn env_basenames_are_denied_by_prefix_backup_names_included() {
        for name in [
            ".env.production.local",
            ".env.backup",
            ".env.bak.2024",
            ".env.bak-20261214T122529Z",
            ".env.pre-docker-migrate.20261214-122529",
            ".env.local.bak",
            ".env.dist.bak",
            ".op.env.bak",
            ".op.env.local",
            ".OP.ENV.PRODUCTION.LOCAL",
            ".ENV.BACKUP",
            ".env-\u{17f}taging",
        ] {
            assert!(is_project_env_basename(name), "{name}");
        }
        for name in [
            ".env.example",
            ".env.sample",
            ".env.template",
            ".env.dist",
            ".op.env.example",
            ".op.env.sample",
            ".op.env.template",
            ".ENV.EXAMPLE",
            ".OP.ENV.EXAMPLE",
            "env.production.local",
            "notes.env.local",
        ] {
            assert!(!is_project_env_basename(name), "{name}");
        }
    }

    #[test]
    fn read_and_write_guards_refuse_credentials_and_allow_templates() {
        let fixture = Fixture::new();
        let blocked_names = [
            ".env",
            ".env.local",
            ".env.production.local",
            ".env.backup",
            ".op.env.bak",
            ".op.env.local",
            ".envrc",
            ".op.env",
            "server.pem",
            "private.key",
            "id_rsa",
            "id_ed25519.pub",
            ".bash_history",
            ".netrc",
            ".bashrc",
            ".zshrc",
        ];
        for name in blocked_names {
            write_file(&fixture.workspace.join(name));
        }
        for name in [".env.example", ".env.sample", ".env.template"] {
            write_file(&fixture.workspace.join(name));
        }
        write_file(&fixture.workspace.join("Cargo.toml"));
        write_file(&fixture.workspace.join("README.md"));
        write_file(&fixture.sibling.join("auth.json"));
        write_file(&fixture.sibling.join("vault/item.json"));

        for name in blocked_names {
            assert_denied(
                &fixture
                    .policy
                    .check_read_path(&fixture.workspace.join(name)),
                OutboundPathDenial::CredentialFileName,
            );
            assert_denied(
                &fixture
                    .policy
                    .check_write_path(&fixture.workspace.join(name)),
                OutboundPathDenial::CredentialFileName,
            );
        }
        assert_denied(
            &fixture.policy.check_read_path(Path::new("/dev/zero")),
            OutboundPathDenial::BlockedDevicePath,
        );
        assert_denied(
            &fixture
                .policy
                .check_read_path(Path::new("/proc/self/environ")),
            OutboundPathDenial::BlockedDevicePath,
        );
        assert_denied(
            &fixture
                .policy
                .check_write_path(Path::new("/proc/sys/kernel")),
            OutboundPathDenial::PseudoFilesystemWrite,
        );
        assert_denied(
            &fixture
                .policy
                .check_read_path(&fixture.sibling.join("auth.json")),
            OutboundPathDenial::HermesCredentialStore,
        );
        assert_denied(
            &fixture
                .policy
                .check_read_path(&fixture.sibling.join("vault/item.json")),
            OutboundPathDenial::HermesCredentialStore,
        );
        for name in [
            ".env.example",
            ".env.sample",
            ".env.template",
            ".op.env.example",
            "Cargo.toml",
            "README.md",
            "notes.txt",
        ] {
            let path = fixture.workspace.join(name);
            assert!(
                fixture.policy.check_read_path(&path).is_ok(),
                "{name} must remain readable"
            );
            assert!(
                fixture.policy.check_write_path(&path).is_ok(),
                "{name} must remain writable"
            );
        }

        assert_denied(
            &fixture
                .policy
                .check_outbound_upload(&fixture.workspace.join(".env.example")),
            OutboundPathDenial::CredentialFileName,
        );
    }

    #[test]
    fn upload_scanner_detects_scoped_text_binary_and_private_key_material() {
        let fixture = Fixture::new();
        let mut scope = SecretScope::in_memory();
        let scoped_marker = ["synth", "etic", "upload", "value", "42"].join("-");
        scope.set("SCANNED_VALUE", scoped_marker.clone()).unwrap();
        let short_marker = ["98", "76"].concat();
        scope
            .set("SHORT_SCANNED_VALUE", short_marker.clone())
            .unwrap();
        let scanner = OutboundUploadScanner::new(&fixture.policy, Some(&scope));

        assert_eq!(scanner.scan_bytes(b"ordinary build notes\n"), Ok(()));
        assert_eq!(
            scanner.scan_bytes(format!("prefix {scoped_marker} suffix").as_bytes()),
            Err("scoped_secret_match")
        );
        let mut binary = b"header\0".to_vec();
        binary.extend_from_slice(scoped_marker.as_bytes());
        binary.extend_from_slice(b"\xff\n");
        assert_eq!(scanner.scan_bytes(&binary), Err("scoped_secret_match"));
        assert_eq!(
            scanner.scan_bytes(format!("short {short_marker} value").as_bytes()),
            Err("scoped_secret_match")
        );
        let mut short_binary = b"binary\0".to_vec();
        short_binary.extend_from_slice(short_marker.as_bytes());
        short_binary.extend_from_slice(b"\xff\n");
        assert_eq!(
            scanner.scan_bytes(&short_binary),
            Err("scoped_secret_match")
        );

        let pem = [
            "-----BEGIN ",
            "RSA ",
            "PRIVATE",
            " KEY-----",
            "\n",
            "synthetic body\n",
            "-----END ",
            "RSA ",
            "PRIVATE",
            " KEY-----",
            "\n",
        ]
        .concat();
        assert_eq!(
            scanner.scan_bytes(pem.as_bytes()),
            Err("private_key_material")
        );
        let ec_header = ["-----BEGIN ", "EC ", "PRIVATE", " KEY-----", "\n"].concat();
        assert_eq!(
            scanner.scan_bytes(ec_header.as_bytes()),
            Err("private_key_material")
        );
        assert_eq!(
            scanner.scan_bytes(synthetic_pgp_private_key().as_bytes()),
            Err("private_key_material")
        );
        assert_eq!(
            scanner.scan_bytes(synthetic_whitespace_private_key().as_bytes()),
            Err("private_key_material")
        );

        let debug = format!("{scanner:?}");
        assert!(debug.contains("has_secrets: true"), "{debug}");
        assert!(!debug.contains(&scoped_marker), "{debug}");
    }

    #[test]
    fn private_key_header_detection_handles_pgp_and_whitespace_variants() {
        let pgp = synthetic_pgp_private_key();
        let whitespace = synthetic_whitespace_private_key();
        let openssh = ["-----BEGIN ", "OPENSSH ", "PRIVATE", " KEY-----"].concat();
        let encrypted = ["-----BEGIN ", "ENCRYPTED ", "PRIVATE", " KEY-----"].concat();
        let hyphenated = ["-----BEGIN ", "PRIVATE-KEY", "-----"].concat();
        let underscored = ["-----BEGIN ", "PRIVATE_KEY", "-----"].concat();
        for header in [pgp, whitespace, openssh, encrypted, hyphenated, underscored] {
            assert!(
                contains_private_key_header(header.as_bytes()),
                "header was not detected"
            );
        }

        let public = ["-----BEGIN ", "PUBLIC KEY", "-----"].concat();
        assert!(!contains_private_key_header(public.as_bytes()));
        let line_broken = ["-----BEGIN ", "PRIVATE", "\n", "KEY", "-----"].concat();
        assert!(!contains_private_key_header(line_broken.as_bytes()));
    }

    #[test]
    fn glob_matcher_handles_arbitrary_star_counts() {
        for (name, pattern, expected) in [
            ("id_rsa", "id_rsa*", true),
            ("id_rsa_backup", "id_rsa*", true),
            ("id_rsa_backup", "id_*_*", true),
            ("id_rsa_backup", "id_*rsa*", true),
            ("id_rsa_backup", "**id**rsa**", true),
            ("id_rsa_backup", "id_*ed25519*", false),
            ("a", "*", true),
            ("", "*", true),
            ("", "**", true),
            ("", "a*", false),
            ("abc", "a*c", true),
            ("abcd", "a*c", false),
            ("abc", "*a*b*c*", true),
            ("abc", "*a*b*c*d*", false),
            ("a-b-c", "*a*b*c", true),
        ] {
            assert_eq!(
                simple_glob_matches(name, pattern),
                expected,
                "{name:?} against {pattern:?}"
            );
        }

        let adversarial_name = "a".repeat(4096);
        let adversarial_pattern = format!("{}b", "*a".repeat(2048));
        assert!(!simple_glob_matches(
            &adversarial_name,
            &adversarial_pattern
        ));
    }

    #[test]
    fn upload_scanner_rejects_device_paths_before_opening() {
        let fixture = Fixture::new();
        let scanner = OutboundUploadScanner::new(&fixture.policy, None);
        for path in [
            "/dev/zero",
            "/proc/self/maps",
            "/proc/self/environ",
            "/proc/self/cmdline",
            "/proc/self/status",
            "/proc/1/environ",
            "/proc/1/fdinfo/0",
            "/proc/sys/kernel/randomize_va_space",
            "/sys/kernel/notes",
        ] {
            assert_eq!(
                scanner.scan_file(Path::new(path)),
                UploadScanOutcome::BlockedPath(OutboundPathDenial::BlockedDevicePath),
                "{path}"
            );
            assert_denied(
                &fixture.policy.check_outbound_path(Path::new(path)),
                OutboundPathDenial::BlockedDevicePath,
            );
            assert_denied(
                &fixture.policy.check_outbound_upload(Path::new(path)),
                OutboundPathDenial::BlockedDevicePath,
            );
        }
    }

    #[test]
    fn upload_scanner_caps_limits_and_scans_existing_files() {
        let fixture = Fixture::new();
        assert!(OutboundUploadScanner::with_max_bytes(&fixture.policy, None, 0).is_err());
        assert!(
            OutboundUploadScanner::with_max_bytes(
                &fixture.policy,
                None,
                MAX_UPLOAD_SCAN_CAP_BYTES.saturating_add(1)
            )
            .is_err()
        );

        let clean = fixture.workspace.join("clean.txt");
        write_file(&clean);
        let scanner = OutboundUploadScanner::new(&fixture.policy, None);
        let expected_size = std::fs::metadata(&clean).unwrap().len();
        let expected_canonical_path = canonical(&clean);
        let expected_sha256 = Redactor::sha256_hex(b"ordinary test data");
        let expected_identity = test_file_identity(&clean);
        match scanner.scan_file(&clean) {
            UploadScanOutcome::Clean {
                canonical_path,
                size_bytes,
                sha256,
                identity,
            } => {
                assert_eq!(canonical_path, expected_canonical_path);
                assert_eq!(size_bytes, expected_size);
                assert_eq!(sha256, expected_sha256);
                assert_eq!(identity, expected_identity);
            }
            other => panic!("clean scan returned {other:?}"),
        }

        let payload = scanner.scan_and_read_file(&clean).unwrap();
        assert_eq!(payload.canonical_path, expected_canonical_path);
        assert_eq!(payload.size_bytes, expected_size);
        assert_eq!(payload.sha256, expected_sha256);
        assert_eq!(payload.identity, expected_identity);
        assert_eq!(payload.bytes.as_slice(), b"ordinary test data".as_slice());
        let payload_debug = format!("{payload:?}");
        assert!(payload_debug.contains("bytes_len: 18"), "{payload_debug}");
        assert!(
            !payload_debug.contains("ordinary test data"),
            "{payload_debug}"
        );

        let large = fixture.workspace.join("large.txt");
        std::fs::write(&large, b"0123456789abcdef").unwrap();
        let capped = OutboundUploadScanner::with_max_bytes(&fixture.policy, None, 8).unwrap();
        assert_eq!(
            capped.scan_file(&large),
            UploadScanOutcome::FileTooLarge { max_bytes: 8 }
        );
        assert_eq!(scanner.scan_bytes(b"0123456789abcdef"), Ok(()));
        assert_eq!(
            capped.scan_bytes(b"0123456789abcdef"),
            Err("payload_too_large")
        );
    }

    #[cfg(unix)]
    #[test]
    fn pinned_scan_refuses_the_descriptor_after_a_symlink_swap() {
        let fixture = Fixture::new();
        let inside = fixture.workspace.join("inside.txt");
        std::fs::write(&inside, b"original inside bytes").unwrap();
        let outside_directory = fixture.temporary_directory.path().join("outside");
        std::fs::create_dir_all(&outside_directory).unwrap();
        let outside = outside_directory.join("outside.txt");
        std::fs::write(&outside, b"outside replacement bytes").unwrap();

        let canonical = std::fs::canonicalize(&inside).unwrap();
        let file = std::fs::File::open(&inside).unwrap();
        std::fs::remove_file(&inside).unwrap();
        std::os::unix::fs::symlink(&outside, &inside).unwrap();

        let scanner = OutboundUploadScanner::new(&fixture.policy, None);
        assert_eq!(
            scanner.scan_and_read_pinned_file(&inside, &canonical, &file),
            Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError))
        );
    }

    #[cfg(unix)]
    #[test]
    fn pinned_scan_succeeds_when_descriptor_matches_validated_path() {
        let fixture = Fixture::new();
        let path = fixture.workspace.join("pinned-match.txt");
        std::fs::write(&path, b"verified pinned descriptor bytes").unwrap();
        let canonical = std::fs::canonicalize(&path).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let scanner = OutboundUploadScanner::new(&fixture.policy, None);
        let payload = scanner
            .scan_and_read_pinned_file(&path, &canonical, &file)
            .unwrap();
        assert_eq!(
            payload.bytes.as_slice(),
            b"verified pinned descriptor bytes".as_slice()
        );
        assert_eq!(payload.canonical_path, canonical);
        assert_eq!(payload.identity, test_file_identity(&path));
    }

    #[cfg(unix)]
    #[test]
    fn outbound_scans_refuse_hard_linked_files() {
        let fixture = Fixture::new();
        let original = fixture.workspace.join("source.txt");
        let alias = fixture.workspace.join("alias.txt");
        write_file(&original);
        std::fs::hard_link(&original, &alias).unwrap();

        let scanner = OutboundUploadScanner::new(&fixture.policy, None);
        assert_eq!(
            scanner.scan_file(&alias),
            UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError)
        );

        let canonical = std::fs::canonicalize(&alias).unwrap();
        let file = std::fs::File::open(&alias).unwrap();
        assert_eq!(
            scanner.scan_and_read_pinned_file(&alias, &canonical, &file),
            Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError))
        );
    }

    #[cfg(unix)]
    #[test]
    fn pinned_scan_refuses_descriptor_identity_mismatch() {
        let fixture = Fixture::new();
        let declared_path = fixture.workspace.join("declared.txt");
        let decoy_path = fixture.workspace.join("decoy.txt");
        std::fs::write(&declared_path, b"declared file bytes").unwrap();
        std::fs::write(&decoy_path, b"decoy file bytes").unwrap();
        let mismatched_file = std::fs::File::open(&decoy_path).unwrap();
        let declared_canonical = std::fs::canonicalize(&declared_path).unwrap();
        let scanner = OutboundUploadScanner::new(&fixture.policy, None);
        assert_eq!(
            scanner.scan_and_read_pinned_file(
                &declared_path,
                &declared_canonical,
                &mismatched_file
            ),
            Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError))
        );

        let directory_handle = std::fs::File::open(&fixture.workspace).unwrap();
        assert_eq!(
            scanner.scan_and_read_pinned_file(
                &declared_path,
                &declared_canonical,
                &directory_handle
            ),
            Err(UploadScanOutcome::BlockedPath(
                OutboundPathDenial::NotRegularFile
            ))
        );
    }

    #[cfg(unix)]
    #[test]
    fn non_existent_symlinked_root_is_resolved_and_rejected_by_callers() {
        use std::os::unix::fs::symlink;

        let fixture = Fixture::new();
        let base = fixture.temporary_directory.path();
        let real_profiles = base.join("real-profiles");
        std::fs::create_dir_all(&real_profiles).unwrap();
        let linked_profiles = base.join("linked-profiles");
        symlink(&real_profiles, &linked_profiles).unwrap();

        let configured_sibling = linked_profiles.join("sibling");
        let resolved_sibling = std::fs::canonicalize(&real_profiles)
            .unwrap()
            .join("sibling");
        let canonical = canonical_roots(std::slice::from_ref(&configured_sibling)).unwrap();
        assert_eq!(
            canonical.as_slice(),
            std::slice::from_ref(&resolved_sibling)
        );

        let policy = OutboundSafetyPolicy::from_profile_homes(
            [fixture.home.clone()],
            fixture.active.clone(),
            fixture.root_profile.clone(),
            [configured_sibling],
        );
        let store_target = resolved_sibling.join("vault").join("artifact.bin");
        assert_denied(
            &policy.check_outbound_path(&store_target),
            OutboundPathDenial::HermesCredentialStore,
        );
        assert_denied(
            &policy.check_read_path(&store_target),
            OutboundPathDenial::HermesCredentialStore,
        );
        assert_denied(
            &policy.check_write_path(&store_target),
            OutboundPathDenial::HermesCredentialStore,
        );
        assert_denied(
            &policy.check_outbound_upload(&store_target),
            OutboundPathDenial::NotRegularFile,
        );

        std::fs::create_dir_all(store_target.parent().unwrap()).unwrap();
        std::fs::write(&store_target, b"ordinary test data").unwrap();
        assert_denied(
            &policy.check_outbound_upload(&store_target),
            OutboundPathDenial::HermesCredentialStore,
        );
    }

    #[cfg(unix)]
    #[test]
    fn pinned_scan_refuses_scoped_secrets_in_the_opened_descriptor() {
        let fixture = Fixture::new();
        let path = fixture.workspace.join("carrier.png");
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        bytes.extend_from_slice(b"custom-profile-value-9f8e7d");
        std::fs::write(&path, &bytes).unwrap();
        let canonical = std::fs::canonicalize(&path).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let mut scope = SecretScope::in_memory();
        scope
            .set("CUSTOM_PROFILE_VALUE", "custom-profile-value-9f8e7d")
            .unwrap();
        let scanner = OutboundUploadScanner::new(&fixture.policy, Some(&scope));
        assert_eq!(
            scanner.scan_and_read_pinned_file(&path, &canonical, &file),
            Err(UploadScanOutcome::BlockedSecretContent {
                rule: "scoped_secret_match"
            })
        );
    }

    #[test]
    fn extended_device_proc_and_sys_paths_are_blocked() {
        for path in [
            "/dev/pts/0",
            "/dev/pts/12",
            "/dev/tty0",
            "/dev/ttyUSB0",
            "/dev/fd/3",
            "/dev/mem",
            "/dev/kmem",
            "/dev/port",
            "/dev/kmsg",
            "/dev/sda",
            "/dev/nvme0n1",
            "/dev/vda",
            "/dev/hda",
            "/dev/loop0",
            "/dev/mapper/crypt",
            "/dev/stdin",
            "/proc/kcore",
            "/proc/keys",
            "/proc/kallsyms",
            "/proc/net/tcp",
            "/proc/self/fd/3",
            "/proc/self/syscall",
            "/proc/self/stack",
            "/proc/self/io",
            "/sys/kernel/notes",
        ] {
            assert!(is_blocked_device_path(Path::new(path)), "{path}");
        }
        assert!(!is_blocked_device_path(Path::new("/dev/null")));
        assert!(is_blocked_device_path(Path::new("/dev/shm/note")));
    }

    #[cfg(unix)]
    #[test]
    fn check_read_path_blocks_devices_proc_sys_and_stdin_symlink() {
        use std::os::unix::fs::symlink;
        use std::process::Command;

        let fixture = Fixture::new();
        for path in [
            "/dev/pts/0",
            "/dev/tty0",
            "/dev/fd/3",
            "/proc/kcore",
            "/proc/self/fd/3",
            "/proc/self/status",
            "/proc/1/fdinfo/0",
            "/proc/sys/kernel/randomize_va_space",
            "/sys/kernel/notes",
            "/sys/class/net",
            "/dev/CONSOLE",
        ] {
            assert_denied(
                &fixture.policy.check_read_path(Path::new(path)),
                OutboundPathDenial::BlockedDevicePath,
            );
        }

        if Path::new("/dev/stdin").exists() {
            let link = fixture.workspace.join("stdin-link.txt");
            symlink("/dev/stdin", &link).unwrap();
            let denied = fixture.policy.check_read_path(&link);
            assert!(
                denied.is_err(),
                "symlink to /dev/stdin must be refused: {denied:?}"
            );
        }

        let fifo = fixture.workspace.join("read-stream.fifo");
        if Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .is_ok_and(|status| status.success())
        {
            assert_denied(
                &fixture.policy.check_read_path(&fifo),
                OutboundPathDenial::BlockedDevicePath,
            );
        }

        let ordinary = fixture.workspace.join("ordinary-read.txt");
        write_file(&ordinary);
        assert!(fixture.policy.check_read_path(&ordinary).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn symlink_hops_through_stdin_and_proc_fd_are_refused_before_resolution() {
        use std::os::unix::fs::symlink;

        let fixture = Fixture::new();
        // The hop guard classifies every link target lexically while walking
        // the chain, so the refusal does not depend on what descriptor 0
        // resolves to: the chains below are refused both when a
        // non-interactive runner redirects stdin to /dev/null and when it
        // redirects stdin to a regular file.
        for (name, target) in [
            ("stdin-hop.txt", "/dev/stdin"),
            ("proc-fd-hop.txt", "/proc/self/fd/0"),
        ] {
            let link = fixture.workspace.join(name);
            assert!(symlink(target, &link).is_ok(), "create {name}");
            assert_denied(
                &fixture.policy.check_read_path(&link),
                OutboundPathDenial::BlockedDevicePath,
            );
            assert_denied(
                &fixture.policy.check_outbound_path(&link),
                OutboundPathDenial::BlockedDevicePath,
            );
            assert_denied(
                &fixture.policy.check_write_path(&link),
                OutboundPathDenial::BlockedDevicePath,
            );
        }

        // A chain whose first hop is an ordinary workspace link and whose
        // second hop is a blocked device is refused at the device hop.
        let inner = fixture.workspace.join("inner-hop.txt");
        let outer = fixture.workspace.join("outer-hop.txt");
        assert!(symlink("/dev/stdin", &inner).is_ok());
        assert!(symlink(&inner, &outer).is_ok());
        assert_denied(
            &fixture.policy.check_read_path(&outer),
            OutboundPathDenial::BlockedDevicePath,
        );

        // A symlink loop that never touches a blocked device stays with the
        // resolver, which fails closed instead of spinning.
        let loop_first = fixture.workspace.join("loop-first.txt");
        let loop_second = fixture.workspace.join("loop-second.txt");
        assert!(symlink(&loop_second, &loop_first).is_ok());
        assert!(symlink(&loop_first, &loop_second).is_ok());
        assert_denied(
            &fixture.policy.check_read_path(&loop_first),
            OutboundPathDenial::IoError,
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlink_chains_longer_than_the_hop_ceiling_are_rejected_fail_closed() {
        use std::os::unix::fs::symlink;

        let fixture = Fixture::new();
        let target = fixture.workspace.join("hop-target.txt");
        write_file(&target);

        let mut previous = target;
        for index in 0..=MAX_SYMLINK_HOPS {
            let link = fixture.workspace.join(format!("hop-{index}.txt"));
            symlink(&previous, &link).unwrap();
            previous = link;
        }
        let head = previous;
        let within_index = MAX_SYMLINK_HOPS - 1;
        let within_ceiling = fixture.workspace.join(format!("hop-{within_index}.txt"));

        assert_eq!(
            check_intermediate_symlink_hops(&absolute_normalized(&within_ceiling).unwrap(), false),
            Ok(())
        );
        assert_eq!(
            check_intermediate_symlink_hops(&absolute_normalized(&head).unwrap(), false),
            Err(OutboundPathDenial::IoError)
        );
        assert_denied(
            &fixture.policy.check_read_path(&head),
            OutboundPathDenial::IoError,
        );
        assert_denied(
            &fixture.policy.check_outbound_path(&head),
            OutboundPathDenial::IoError,
        );
        assert_denied(
            &fixture.policy.check_outbound_upload(&head),
            OutboundPathDenial::IoError,
        );
        assert_denied(
            &fixture.policy.check_write_path(&head),
            OutboundPathDenial::IoError,
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_directories_to_proc_fd_and_dev_are_refused() {
        use std::os::unix::fs::symlink;

        let fixture = Fixture::new();

        let proc_fd_alias = fixture.workspace.join("proc-fd-alias");
        assert!(
            symlink("/proc/self/fd", &proc_fd_alias).is_ok(),
            "create the proc fd directory alias"
        );
        let proc_fd_child = proc_fd_alias.join("0");
        assert_denied(
            &fixture.policy.check_read_path(&proc_fd_child),
            OutboundPathDenial::BlockedDevicePath,
        );
        assert_denied(
            &fixture.policy.check_outbound_path(&proc_fd_child),
            OutboundPathDenial::BlockedDevicePath,
        );
        assert_denied(
            &fixture.policy.check_write_path(&proc_fd_child),
            OutboundPathDenial::BlockedDevicePath,
        );

        let dev_alias = fixture.workspace.join("dev-alias");
        assert!(
            symlink("/dev", &dev_alias).is_ok(),
            "create the dev directory alias"
        );
        let dev_child = dev_alias.join("stdin");
        assert_denied(
            &fixture.policy.check_read_path(&dev_child),
            OutboundPathDenial::BlockedDevicePath,
        );
        assert_denied(
            &fixture.policy.check_outbound_path(&dev_child),
            OutboundPathDenial::BlockedDevicePath,
        );
        assert_denied(
            &fixture.policy.check_write_path(&dev_child),
            OutboundPathDenial::BlockedDevicePath,
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlink_target_parent_dir_is_applied_after_the_hop() {
        use std::os::unix::fs::symlink;

        let fixture = Fixture::new();

        let jump = fixture.workspace.join("jump");
        assert!(
            symlink("/dev/pts", &jump).is_ok(),
            "create the device-directory hop"
        );
        let dir_alias = fixture.workspace.join("dir_alias");
        assert!(
            symlink("jump/..", &dir_alias).is_ok(),
            "create the relative parent alias"
        );
        let dir_child = dir_alias.join("null");
        assert_denied(
            &fixture.policy.check_read_path(&dir_child),
            OutboundPathDenial::BlockedDevicePath,
        );
        assert_denied(
            &fixture.policy.check_outbound_path(&dir_child),
            OutboundPathDenial::BlockedDevicePath,
        );
        assert!(
            matches!(
                fixture.policy.check_write_path(&dir_child),
                Err(OutboundPathDenial::PseudoFilesystemWrite
                    | OutboundPathDenial::BlockedDevicePath)
            ),
            "relative parent alias write must be refused"
        );

        let abs_alias = fixture.workspace.join("abs_alias");
        assert!(
            symlink("/dev/pts/..", &abs_alias).is_ok(),
            "create the absolute parent alias"
        );
        let abs_child = abs_alias.join("null");
        assert_denied(
            &fixture.policy.check_read_path(&abs_child),
            OutboundPathDenial::BlockedDevicePath,
        );
        assert_denied(
            &fixture.policy.check_outbound_path(&abs_child),
            OutboundPathDenial::BlockedDevicePath,
        );
        assert!(
            matches!(
                fixture.policy.check_write_path(&abs_child),
                Err(OutboundPathDenial::PseudoFilesystemWrite
                    | OutboundPathDenial::BlockedDevicePath)
            ),
            "absolute parent alias write must be refused"
        );
    }

    #[cfg(unix)]
    #[test]
    fn direct_dev_null_and_shm_write_remain_allowed() {
        let fixture = Fixture::new();
        let null = Path::new("/dev/null");
        assert!(
            fixture.policy.check_read_path(null).is_ok(),
            "direct /dev/null must remain readable"
        );
        assert!(
            fixture.policy.check_write_path(null).is_ok(),
            "direct /dev/null must remain writable"
        );
        assert!(
            fixture
                .policy
                .check_write_path(Path::new("/dev/shm/probe"))
                .is_ok(),
            "direct /dev/shm write must remain allowed"
        );
    }

    #[cfg(unix)]
    #[test]
    fn direct_dev_null_remains_allowed_for_read_and_write() {
        let fixture = Fixture::new();
        let null = Path::new("/dev/null");
        assert!(
            fixture.policy.check_read_path(null).is_ok(),
            "direct /dev/null must remain readable"
        );
        assert!(
            fixture.policy.check_write_path(null).is_ok(),
            "direct /dev/null must remain writable"
        );
    }

    #[test]
    fn proc_per_process_net_paths_are_blocked() {
        for path in [
            "/proc/net/tcp",
            "/proc/self/net/tcp",
            "/proc/thread-self/net/route",
            "/proc/1234/net/tcp6",
        ] {
            assert!(
                is_blocked_device_path(Path::new(path)),
                "expected {path} to be blocked"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn canonical_file_open_refuses_symlinked_parent_directories() {
        use std::os::unix::fs::symlink;

        let fixture = Fixture::new();
        let real_directory = fixture.workspace.join("real-directory");
        std::fs::create_dir(&real_directory).unwrap();
        let target = real_directory.join("artifact.txt");
        write_file(&target);
        let linked_directory = fixture.workspace.join("linked-directory");
        symlink(&real_directory, &linked_directory).unwrap();

        assert_eq!(
            open_canonical_file_unix(&linked_directory.join("artifact.txt")).err(),
            Some(OutboundPathDenial::IoError)
        );
        assert!(open_canonical_file_unix(&canonical(&target)).is_ok());
        assert_eq!(
            open_canonical_file_unix(Path::new("relative/artifact.txt")).err(),
            Some(OutboundPathDenial::InvalidPath)
        );
        assert_eq!(
            open_canonical_file_unix(&fixture.workspace.join("../workspace/artifact.txt")).err(),
            Some(OutboundPathDenial::InvalidPath)
        );
    }

    #[test]
    fn sensitive_device_families_are_blocked_and_null_remains_exempt() {
        for path in [
            "/dev/ptmx",
            "/dev/kvm",
            "/dev/fuse",
            "/dev/shm/foo",
            "/dev/watchdog0",
            "/dev/dm-0",
            "/dev/md0",
            "/dev/nbd0",
        ] {
            assert!(is_blocked_device_path(Path::new(path)), "{path}");
        }
        assert!(!is_blocked_device_path(Path::new("/dev/null")));
    }

    #[cfg(unix)]
    #[test]
    fn path_guards_reject_fifos_but_keep_null_directories_and_new_files() {
        use std::process::Command;

        let fixture = Fixture::new();
        let fifo = fixture.workspace.join("outbound-stream.fifo");
        assert!(
            Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success()
        );
        assert_denied(
            &fixture.policy.check_outbound_path(&fifo),
            OutboundPathDenial::BlockedDevicePath,
        );
        assert_denied(
            &fixture.policy.check_write_path(&fifo),
            OutboundPathDenial::BlockedDevicePath,
        );

        let directory = fixture.workspace.join("writable-directory");
        std::fs::create_dir(&directory).unwrap();
        assert!(fixture.policy.check_write_path(&directory).is_ok());
        assert!(
            fixture
                .policy
                .check_write_path(&fixture.workspace.join("new-file.txt"))
                .is_ok()
        );

        let null = Path::new("/dev/null");
        assert_eq!(
            fixture.policy.check_outbound_path(null),
            Ok(null.to_path_buf())
        );
        assert_eq!(fixture.policy.check_read_path(null), Ok(null.to_path_buf()));
        assert_eq!(
            fixture.policy.check_write_path(null),
            Ok(null.to_path_buf())
        );
    }

    #[test]
    fn private_key_headers_use_the_last_delimiter_and_all_sensitive_tokens() {
        for header in [
            concat!("-----BEGIN ", "----- RSA ", "PRIVATE", " KEY-----"),
            concat!("-----BEGIN ", "PRIVATE", " RSA KEY-----"),
            concat!("-----BEGIN ", "PRIVATEKEY-----"),
            concat!("-----BEGIN ", "RSA SECRET KEY-----"),
            concat!("-----BEGIN ", "SECRETKEY-----"),
            concat!("-----BEGIN ", "FOO-----", "PRIVATE", " KEY-----"),
        ] {
            assert!(
                contains_private_key_header(header.as_bytes()),
                "header was not detected: {header}"
            );
        }

        let long_header = format!(
            "{}{}{}",
            "-----BEGIN ",
            "A".repeat(128),
            concat!(" PRIVATE", " KEY-----")
        );
        assert!(contains_private_key_header(long_header.as_bytes()));

        for header in [
            concat!("-----BEGIN ", "CERTIFICATE-----"),
            concat!("-----BEGIN ", "PUBLIC KEY-----"),
            concat!("-----BEGIN ", "PGP PUBLIC KEY BLOCK-----"),
            concat!("-----BEGIN ", "PGP SIGNED MESSAGE-----"),
            concat!("-----BEGIN ", "X509 CRL-----"),
        ] {
            assert!(
                !contains_private_key_header(header.as_bytes()),
                "non-private header was detected: {header}"
            );
        }
    }

    #[test]
    fn pre_epoch_timestamps_have_distinct_negative_parts() {
        use std::time::{Duration, UNIX_EPOCH};

        let pre_epoch = UNIX_EPOCH - Duration::from_secs(123);
        assert_eq!(duration_parts(Some(pre_epoch)), (-123, 0));
        assert_ne!(duration_parts(Some(pre_epoch)), (0, 0));
        assert_ne!(
            duration_parts(Some(pre_epoch)),
            duration_parts(Some(UNIX_EPOCH - Duration::from_secs(124)))
        );
        assert_eq!(
            duration_parts(Some(UNIX_EPOCH - Duration::new(123, 500))),
            (-123, -500)
        );
        assert_eq!(duration_parts(Some(UNIX_EPOCH)), (0, 0));
        assert_eq!(duration_parts(None), (0, 0));
    }

    fn assert_listing_entry_matches_full(
        policy: &OutboundSafetyPolicy,
        scope: &PreparedListingScope,
        path: &Path,
        is_regular_or_dir: bool,
    ) {
        assert_eq!(
            scope.check_listed_entry(path, is_regular_or_dir),
            policy.check_read_path(path),
            "listing scope disagreed for {path:?}, regular_or_dir={is_regular_or_dir}"
        );
    }

    fn assert_listing_directory_matches_full(policy: &OutboundSafetyPolicy, base: &Path) {
        let resolved_base = canonical(base);
        let scope = policy.prepare_listing_scope(&resolved_base).unwrap();
        let mut checked = 0_usize;
        for entry in std::fs::read_dir(&resolved_base).unwrap() {
            let entry = entry.unwrap();
            let file_type = entry.file_type().unwrap();
            assert_listing_entry_matches_full(
                policy,
                &scope,
                &entry.path(),
                file_type.is_file() || file_type.is_dir(),
            );
            checked = checked.saturating_add(1);
        }
        assert!(checked > 0, "no listing entries checked in {base:?}");
    }

    struct ListingFixture {
        _temporary_directory: TempDir,
        base: PathBuf,
        home: PathBuf,
        workspace: PathBuf,
        hermes: PathBuf,
        first_profile: PathBuf,
        second_profile: PathBuf,
        unrelated_profile: PathBuf,
        policy: OutboundSafetyPolicy,
    }

    impl ListingFixture {
        fn new() -> Self {
            let temporary_directory = tempdir().unwrap();
            let base = canonical(temporary_directory.path());
            let home = base.join("home");
            let workspace = home.join("project");
            let hermes = workspace.join(".hermes");
            let first_profile = hermes.join("profiles/first");
            let second_profile = hermes.join("profiles/second");
            let unrelated_profile = base.join("unrelated-profile");
            for directory in [
                home.join(".ssh"),
                home.join(".aws"),
                workspace.join("plain/deep"),
                workspace.join(".config/gh"),
                hermes.join("mcp-tokens"),
                hermes.join("backend_migration"),
                first_profile.join("vault"),
                second_profile.clone(),
                unrelated_profile.clone(),
            ] {
                std::fs::create_dir_all(directory).unwrap();
            }
            for file in [
                home.join("notes.txt"),
                home.join(".ssh/ordinary.txt"),
                home.join(".aws/ordinary.txt"),
                workspace.join("ordinary.txt"),
                workspace.join("project-auth.json"),
                workspace.join(".env"),
                workspace.join(".env.example"),
                workspace.join("server.key"),
                workspace.join(".config/gh/hosts.yml"),
                hermes.join("notes.txt"),
                hermes.join("auth.json"),
                hermes.join("mcp-tokens/token.json"),
                hermes.join("backend_migration/state.txt"),
                first_profile.join("notes.txt"),
                first_profile.join("auth.json"),
                first_profile.join("vault/item.json"),
                second_profile.join("auth.json"),
                unrelated_profile.join("notes.txt"),
                unrelated_profile.join("auth.json"),
            ] {
                write_file(&file);
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::symlink;

                for (name, target) in [
                    ("link-home-key", home.join(".ssh/ordinary.txt")),
                    ("link-profile-auth", first_profile.join("auth.json")),
                    ("link-unrelated-auth", unrelated_profile.join("auth.json")),
                    ("link-credential-dir", first_profile.join("vault")),
                    ("link-safe-directory", workspace.join("plain")),
                    ("dangling", base.join("missing-target")),
                ] {
                    symlink(target, workspace.join(name)).unwrap();
                }
                let _listener =
                    std::os::unix::net::UnixListener::bind(workspace.join("service.socket"))
                        .unwrap();
            }
            let policy = OutboundSafetyPolicy::new(
                [home.clone()],
                [
                    hermes.clone(),
                    first_profile.clone(),
                    second_profile.clone(),
                    unrelated_profile.clone(),
                ],
            );
            Self {
                _temporary_directory: temporary_directory,
                base,
                home,
                workspace,
                hermes,
                first_profile,
                second_profile,
                unrelated_profile,
                policy,
            }
        }
    }

    #[test]
    fn prepared_listing_scope_matches_full_checks_across_workspace_layouts() {
        let fixture = ListingFixture::new();
        for base in [
            fixture.workspace.clone(),
            fixture.home.clone(),
            fixture.home.join(".ssh"),
            fixture.home.join(".aws"),
            fixture.workspace.join(".config"),
            fixture.hermes.clone(),
            fixture.first_profile.clone(),
            fixture.second_profile.clone(),
            fixture.unrelated_profile.clone(),
            fixture.base.clone(),
        ] {
            assert_listing_directory_matches_full(&fixture.policy, &base);
        }

        let workspace_scope = fixture
            .policy
            .prepare_listing_scope(&fixture.workspace)
            .unwrap();
        for name in ["ordinary.txt", "project-auth.json", ".env.example", "plain"] {
            assert!(
                workspace_scope
                    .check_listed_entry(&fixture.workspace.join(name), true)
                    .is_ok(),
                "ordinary workspace entry {name} must remain readable"
            );
        }
        for name in [".env", "server.key", ".hermes"] {
            assert!(
                workspace_scope
                    .check_listed_entry(&fixture.workspace.join(name), true)
                    .is_err(),
                "protected workspace entry {name} must stay hidden"
            );
        }

        let home_scope = fixture.policy.prepare_listing_scope(&fixture.home).unwrap();
        assert!(
            home_scope
                .check_listed_entry(&fixture.home.join(".ssh"), true)
                .is_err()
        );
        assert!(
            home_scope
                .check_listed_entry(&fixture.workspace, true)
                .is_ok(),
            "a workspace equal to or beneath HOME must keep ordinary directories"
        );
        let hermes_scope = fixture
            .policy
            .prepare_listing_scope(&fixture.hermes)
            .unwrap();
        assert!(
            hermes_scope
                .check_listed_entry(&fixture.hermes.join("notes.txt"), true)
                .is_ok()
        );
        for name in ["auth.json", "mcp-tokens", "backend_migration"] {
            assert!(
                hermes_scope
                    .check_listed_entry(&fixture.hermes.join(name), true)
                    .is_err()
            );
        }
    }

    #[test]
    fn listing_root_narrowing_handles_case_unicode_and_component_boundaries() {
        for (base, root) in [
            ("/Home/project", "/home"),
            ("/home", "/HOME/project"),
            ("/tmp/straSSe/project", "/tmp/straße"),
            ("/tmp/straße", "/tmp/straSSe/project"),
            ("/tmp/mcp-tokenſ", "/tmp/mcp-tokens/project"),
        ] {
            assert!(
                listing_paths_related(Path::new(base), Path::new(root), true),
                "folded paths should be related: {base} and {root}"
            );
        }
        for (base, root) in [
            ("/Home/project", "/home"),
            ("/tmp/homeless/project", "/tmp/home"),
            ("/tmp/home", "/tmp/homeless/project"),
            ("/tmp/one/project", "/tmp/two"),
        ] {
            assert!(
                !listing_paths_related(Path::new(base), Path::new(root), false),
                "case-sensitive or component-distinct paths must be unrelated: {base} and {root}"
            );
        }
        assert!(!listing_paths_related(
            Path::new("/Home/project"),
            Path::new("/home"),
            false
        ));

        let fixture = ListingFixture::new();
        let home_scope = fixture.policy.prepare_listing_scope(&fixture.home).unwrap();
        for name in [".SSH", ".\u{17f}sh"] {
            assert_listing_entry_matches_full(
                &fixture.policy,
                &home_scope,
                &fixture.home.join(name),
                true,
            );
        }
        let hermes_scope = fixture
            .policy
            .prepare_listing_scope(&fixture.hermes)
            .unwrap();
        for name in ["AUTH.JSON", "mcp-tokenſ"] {
            assert_listing_entry_matches_full(
                &fixture.policy,
                &hermes_scope,
                &fixture.hermes.join(name),
                true,
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn prepared_listing_scope_checks_links_dangling_entries_and_special_files_against_all_roots() {
        let fixture = ListingFixture::new();
        let scope = fixture
            .policy
            .prepare_listing_scope(&fixture.workspace)
            .unwrap();
        for name in [
            "link-home-key",
            "link-profile-auth",
            "link-unrelated-auth",
            "link-credential-dir",
            "dangling",
            "service.socket",
        ] {
            let path = fixture.workspace.join(name);
            assert!(scope.check_listed_entry(&path, false).is_err(), "{name}");
            assert_eq!(
                scope.check_listed_entry(&path, false),
                fixture.policy.check_read_path(&path),
                "{name}"
            );
        }
        let safe_link = fixture.workspace.join("link-safe-directory");
        assert_eq!(
            scope.check_listed_entry(&safe_link, false),
            fixture.policy.check_read_path(&safe_link)
        );
        assert!(scope.check_listed_entry(&safe_link, false).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn prepared_listing_scope_matches_full_checks_with_symlinked_homes_and_roots() {
        use std::os::unix::fs::symlink;

        let temporary_directory = tempdir().unwrap();
        let base = canonical(temporary_directory.path());
        let real_home = base.join("real-home");
        let real_hermes = base.join("real-hermes");
        let workspace = real_home.join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        write_file(&real_home.join(".ssh/ordinary.txt"));
        write_file(&real_hermes.join("vault/ordinary.txt"));
        write_file(&real_hermes.join("auth.json"));
        write_file(&real_hermes.join("notes.txt"));
        write_file(&workspace.join("ordinary.txt"));
        symlink(&workspace, base.join("safe-link")).unwrap();
        symlink(
            real_home.join(".ssh/ordinary.txt"),
            workspace.join("home-target"),
        )
        .unwrap();
        symlink(
            real_hermes.join("vault/ordinary.txt"),
            workspace.join("hermes-target"),
        )
        .unwrap();
        let linked_home = base.join("linked-home");
        let linked_hermes = base.join("linked-hermes");
        symlink(&real_home, &linked_home).unwrap();
        symlink(&real_hermes, &linked_hermes).unwrap();
        let policy = OutboundSafetyPolicy::new([linked_home], [linked_hermes]);

        assert_listing_directory_matches_full(&policy, &workspace);
        assert_listing_directory_matches_full(&policy, &real_home.join(".ssh"));
        assert_listing_directory_matches_full(&policy, &real_hermes);
        let scope = policy.prepare_listing_scope(&real_hermes).unwrap();
        assert!(
            scope
                .check_listed_entry(&real_hermes.join("notes.txt"), true)
                .is_ok()
        );
        assert!(
            scope
                .check_listed_entry(&real_hermes.join("auth.json"), true)
                .is_err()
        );
    }

    #[cfg(unix)]
    #[test]
    fn stale_regular_entry_cannot_escape_narrowing_after_a_symlink_swap() {
        use std::os::unix::fs::symlink;

        let fixture = Fixture::new();
        let target = fixture.home.join(".ssh/ordinary.txt");
        write_file(&target);
        let entry = fixture.workspace.join("ordinary.txt");
        write_file(&entry);
        let scope = fixture
            .policy
            .prepare_listing_scope(&fixture.workspace)
            .unwrap();
        assert!(scope.check_listed_entry(&entry, true).is_ok());

        std::fs::remove_file(&entry).unwrap();
        symlink(&target, &entry).unwrap();
        assert_eq!(
            scope.check_listed_entry(&entry, true),
            fixture.policy.check_read_path(&entry)
        );
        assert!(scope.check_listed_entry(&entry, true).is_err());

        let outside_base = fixture.sibling.join("auth.json");
        write_file(&outside_base);
        assert_eq!(
            scope.check_listed_entry(&outside_base, true),
            fixture.policy.check_read_path(&outside_base),
            "a path outside the prepared directory must use every root"
        );
        assert!(scope.check_listed_entry(&outside_base, true).is_err());
    }

    #[test]
    fn resolve_through_existing_ancestor_rejects_a_regular_file_ancestor() {
        let temporary_directory = tempdir().unwrap();
        let non_directory = temporary_directory.path().join("not-a-directory");
        write_file(&non_directory);
        let missing_below = non_directory.join("home").join("child");

        assert_eq!(
            resolve_through_existing_ancestor(&missing_below),
            Err(OutboundPathDenial::IoError)
        );
    }

    #[test]
    fn listing_scope_canonicalization_failure_denies_like_a_full_read_check() {
        let temporary_directory = tempdir().unwrap();
        let workspace = temporary_directory.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let ordinary = workspace.join("ordinary.txt");
        write_file(&ordinary);
        let non_directory = temporary_directory.path().join("not-a-directory");
        write_file(&non_directory);
        let policy = OutboundSafetyPolicy::new([non_directory.join("home")], Vec::<PathBuf>::new());

        assert!(matches!(
            policy.prepare_listing_scope(&workspace),
            Err(OutboundPathDenial::IoError)
        ));
        assert_eq!(
            policy.check_read_path(&ordinary),
            Err(OutboundPathDenial::IoError)
        );
    }
}
