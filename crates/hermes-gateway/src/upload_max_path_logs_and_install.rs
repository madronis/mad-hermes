#![forbid(unsafe_code)]

//! Pure-Rust guards for retained-upload paths, log following, and installers.
//!
//! Retained uploads can exceed Windows' legacy `MAX_PATH`; their file calls are
//! normalized to extended-length paths while lexical traversal and symlink
//! escapes are refused. The log follower detects rename/recreate, in-place
//! truncation, and replacement files whose length does not shrink. Install
//! helpers model the shell-profile and clone fallbacks that keep a new login
//! shell working after a repair run.
//!
//! PDF capability reporting is host-side only: the minimal non-root runtime
//! image deliberately does not install apt packages such as Poppler or CJK
//! fonts, so [`PdfToolchain`] describes an optional helper/host environment and
//! never assumes those packages exist inside the shipped container.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

use sha2::{Digest, Sha256};

/// Windows' legacy path ceiling before extended-length opt-in.
pub const WINDOWS_MAX_PATH: usize = 260;

/// Windows extended-length path prefix.
pub const WINDOWS_EXTENDED_PREFIX: &str = "\\\\?\\";

/// Windows extended-length UNC prefix.
pub const WINDOWS_EXTENDED_UNC_PREFIX: &str = "\\\\?\\UNC\\";

/// Error from retained-upload path validation or reading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UploadPathError {
    /// The path was empty.
    Empty,
    /// A relative path was supplied where an absolute Windows path was required.
    RelativeWindowsPath,
    /// A parent component could escape the confinement root.
    Traversal,
    /// A Windows device namespace was supplied.
    DeviceNamespace,
    /// A Windows path segment was invalid.
    InvalidWindowsPath,
    /// A retained digest was not exactly 64 hexadecimal characters.
    InvalidDigest,
    /// A retained file name was not a single safe component.
    InvalidFileName,
    /// A symlink was encountered anywhere below the retention root.
    Symlink,
    /// A component was not a directory where one was required.
    NotDirectory,
    /// The final target was not a regular file.
    NotRegularFile,
    /// A canonical path did not remain inside the retention root.
    OutsideRoot,
    /// A read exceeded the caller's byte budget.
    TooLarge,
    /// Retained bytes did not match the SHA-256 digest directory name.
    IntegrityMismatch,
    /// An operating-system call failed.
    Io(String),
}

impl fmt::Display for UploadPathError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => formatter.write_str("path is empty"),
            Self::RelativeWindowsPath => {
                formatter.write_str("Windows retained paths must be absolute")
            }
            Self::Traversal => formatter.write_str("path contains a traversal component"),
            Self::DeviceNamespace => {
                formatter.write_str("Windows device namespaces are not retained-upload paths")
            }
            Self::InvalidWindowsPath => formatter.write_str("invalid Windows path"),
            Self::InvalidDigest => formatter.write_str("invalid retained-upload digest"),
            Self::InvalidFileName => formatter.write_str("invalid retained-upload file name"),
            Self::Symlink => formatter.write_str("retained uploads must not traverse symlinks"),
            Self::NotDirectory => formatter.write_str("retained-upload parent is not a directory"),
            Self::NotRegularFile => formatter.write_str("retained upload is not a regular file"),
            Self::OutsideRoot => formatter.write_str("retained upload escapes its root"),
            Self::TooLarge => formatter.write_str("retained upload exceeds the read budget"),
            Self::IntegrityMismatch => {
                formatter.write_str("retained upload does not match its SHA-256 digest")
            }
            Self::Io(error) => write!(formatter, "retained-upload I/O failed: {error}"),
        }
    }
}

impl std::error::Error for UploadPathError {}

impl From<io::Error> for UploadPathError {
    fn from(error: io::Error) -> Self {
        Self::Io(error.to_string())
    }
}

/// Host path spelling for retained-upload calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostPathKind {
    /// The process's native spelling.
    Native,
    /// Windows extended-length spelling.
    WindowsExtended,
}

/// Normalize a Windows absolute path to its extended-length spelling.
///
/// Drive paths become `\\?\C:\...`; UNC paths become
/// `\\?\UNC\server\share\...`. Traversal, device namespaces, alternate data
/// streams, and reserved device names are refused before any file call.
pub fn normalize_windows_extended_path(raw: &str) -> Result<String, UploadPathError> {
    if raw.is_empty() {
        return Err(UploadPathError::Empty);
    }
    if raw.contains('\0') {
        return Err(UploadPathError::InvalidWindowsPath);
    }
    let normalized = raw.replace('/', "\\");
    if normalized.starts_with("\\\\.\\") || normalized.starts_with("\\??\\") {
        return Err(UploadPathError::DeviceNamespace);
    }
    let unprefixed = normalized
        .strip_prefix(WINDOWS_EXTENDED_PREFIX)
        .unwrap_or(normalized.as_str());

    if let Some(unc) = unprefixed.strip_prefix("UNC\\") {
        return normalize_unc_components(unc);
    }
    if is_windows_drive_path(unprefixed) {
        let drive = unprefixed
            .get(..2)
            .ok_or(UploadPathError::InvalidWindowsPath)?;
        let rest = unprefixed
            .get(3..)
            .ok_or(UploadPathError::InvalidWindowsPath)?;
        let tail = validate_windows_tail(rest)?;
        return Ok(format!("{WINDOWS_EXTENDED_PREFIX}{drive}\\{tail}"));
    }
    if let Some(unc) = normalized.strip_prefix("\\\\")
        && !normalized.starts_with(WINDOWS_EXTENDED_PREFIX)
    {
        return normalize_unc_components(unc);
    }
    Err(UploadPathError::RelativeWindowsPath)
}

fn is_windows_drive_path(path: &str) -> bool {
    let bytes = path.as_bytes();
    bytes.len() >= 3
        && bytes.first().is_some_and(u8::is_ascii_alphabetic)
        && bytes.get(1) == Some(&b':')
        && bytes.get(2) == Some(&b'\\')
}

fn normalize_unc_components(rest: &str) -> Result<String, UploadPathError> {
    let mut components = rest.split('\\');
    let server = components
        .next()
        .ok_or(UploadPathError::InvalidWindowsPath)?;
    let share = components
        .next()
        .ok_or(UploadPathError::InvalidWindowsPath)?;
    if server.is_empty() || share.is_empty() {
        return Err(UploadPathError::InvalidWindowsPath);
    }
    validate_windows_segment(server)?;
    validate_windows_segment(share)?;
    let tail = components.collect::<Vec<_>>().join("\\");
    let tail = validate_windows_tail(&tail)?;
    if tail.is_empty() {
        Ok(format!("{WINDOWS_EXTENDED_UNC_PREFIX}{server}\\{share}"))
    } else {
        Ok(format!(
            "{WINDOWS_EXTENDED_UNC_PREFIX}{server}\\{share}\\{tail}"
        ))
    }
}

fn validate_windows_tail(rest: &str) -> Result<String, UploadPathError> {
    if rest.is_empty() {
        return Ok(String::new());
    }
    let mut components = Vec::new();
    for segment in rest.split('\\') {
        if segment.is_empty() {
            continue;
        }
        validate_windows_segment(segment)?;
        components.push(segment);
    }
    Ok(components.join("\\"))
}

fn validate_windows_segment(segment: &str) -> Result<(), UploadPathError> {
    if segment.is_empty() || segment == "." {
        return Err(UploadPathError::InvalidWindowsPath);
    }
    if segment == ".." {
        return Err(UploadPathError::Traversal);
    }
    if segment.ends_with(' ') || segment.ends_with('.') {
        return Err(UploadPathError::InvalidWindowsPath);
    }
    if segment.chars().any(|character| {
        character.is_control() || matches!(character, '<' | '>' | ':' | '"' | '|' | '?' | '*')
    }) {
        return Err(UploadPathError::InvalidWindowsPath);
    }
    if is_reserved_windows_name(segment) {
        return Err(UploadPathError::InvalidWindowsPath);
    }
    Ok(())
}

fn is_reserved_windows_name(segment: &str) -> bool {
    let stem = segment
        .split('.')
        .next()
        .unwrap_or(segment)
        .trim_end_matches(' ')
        .to_ascii_uppercase();
    if matches!(
        stem.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CLOCK$" | "CONIN$" | "CONOUT$"
    ) {
        return true;
    }
    let bytes = stem.as_bytes();
    matches!(
        bytes,
        [b'C', b'O', b'M', b'1'..=b'9'] | [b'L', b'P', b'T', b'1'..=b'9']
    )
}

/// Validate a retained digest directory makes up exactly one safe component.
pub fn validate_retained_digest(digest: &str) -> Result<(), UploadPathError> {
    if digest.len() != 64 || !digest.as_bytes().iter().all(u8::is_ascii_hexdigit) {
        return Err(UploadPathError::InvalidDigest);
    }
    Ok(())
}

/// Validate a retained file name as exactly one portable component.
pub fn validate_retained_file_name(name: &str) -> Result<(), UploadPathError> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
    {
        return Err(UploadPathError::InvalidFileName);
    }
    validate_windows_segment(name).map_err(|_| UploadPathError::InvalidFileName)
}

/// Build the confinement-relative `<digest>/<name>` path.
pub fn retained_upload_relative_path(digest: &str, name: &str) -> Result<PathBuf, UploadPathError> {
    validate_retained_digest(digest)?;
    validate_retained_file_name(name)?;
    Ok(PathBuf::from(digest).join(name))
}

/// Validate that a relative path uses only normal components.
pub fn validate_relative_retained_path(path: &Path) -> Result<(), UploadPathError> {
    if path.as_os_str().is_empty() {
        return Err(UploadPathError::Empty);
    }
    let mut saw_component = false;
    for component in path.components() {
        match component {
            Component::Normal(_) => saw_component = true,
            Component::ParentDir => return Err(UploadPathError::Traversal),
            Component::RootDir | Component::Prefix(_) | Component::CurDir => {
                return Err(UploadPathError::Traversal);
            }
        }
    }
    if saw_component {
        Ok(())
    } else {
        Err(UploadPathError::Empty)
    }
}

/// Confined root for retained uploads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetainedUploadRoot {
    root: PathBuf,
}

impl RetainedUploadRoot {
    /// Canonicalize and retain a root directory.
    ///
    /// On Windows the canonical spelling is normalized back to a clean
    /// extended-length prefix before it is stored.
    pub fn new(root: impl Into<PathBuf>) -> Result<Self, UploadPathError> {
        let root = root.into();
        let canonical = canonicalize_checked(root)?;
        if !canonical.is_dir() {
            return Err(UploadPathError::NotDirectory);
        }
        Ok(Self { root: canonical })
    }

    /// Canonical retention root.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Resolve a retained upload path, using extended-length spelling on Windows.
    pub fn path_for(
        &self,
        digest: &str,
        name: &str,
        host: HostPathKind,
    ) -> Result<PathBuf, UploadPathError> {
        let relative = retained_upload_relative_path(digest, name)?;
        let joined = self.root.join(relative);
        spell_for_host(&joined, host)
    }

    /// Open and read one retained upload through a no-symlink, confined path.
    pub fn read(
        &self,
        digest: &str,
        name: &str,
        max_bytes: usize,
        host: HostPathKind,
    ) -> Result<Vec<u8>, UploadPathError> {
        let relative = retained_upload_relative_path(digest, name)?;
        self.read_relative(&relative, digest, max_bytes, host)
    }

    fn read_relative(
        &self,
        relative: &Path,
        digest: &str,
        max_bytes: usize,
        host: HostPathKind,
    ) -> Result<Vec<u8>, UploadPathError> {
        validate_relative_retained_path(relative)?;
        let mut cursor = self.root.clone();
        let components = relative
            .components()
            .filter_map(|component| match component {
                Component::Normal(value) => Some(value.to_owned()),
                _ => None,
            })
            .collect::<Vec<_>>();
        if components.is_empty() {
            return Err(UploadPathError::Empty);
        }
        let last = components.len().saturating_sub(1);
        let mut parent_metadata = None;
        let mut target_metadata = None;
        for (index, component) in components.iter().enumerate() {
            cursor.push(component);
            let check_path = spell_for_host(&cursor, host)?;
            let metadata = fs::symlink_metadata(&check_path)?;
            if metadata.file_type().is_symlink() || is_reparse_point(&metadata) {
                return Err(UploadPathError::Symlink);
            }
            if index < last {
                if !metadata.is_dir() {
                    return Err(UploadPathError::NotDirectory);
                }
                parent_metadata = Some(metadata);
            } else if metadata.is_file() {
                target_metadata = Some(metadata);
            } else {
                return Err(UploadPathError::NotRegularFile);
            }
        }
        let Some(expected) = target_metadata else {
            return Err(UploadPathError::Empty);
        };
        let canonical = canonicalize_checked(spell_for_host(&cursor, host)?)?;
        if !path_is_confined(&canonical, &self.root) {
            return Err(UploadPathError::OutsideRoot);
        }
        let open_path = spell_for_host(&canonical, host)?;
        let file = open_no_follow(&open_path)?;
        let opened_metadata = file.metadata()?;
        if !opened_metadata.is_file() {
            return Err(UploadPathError::NotRegularFile);
        }
        self.verify_opened_handle(
            &file,
            &opened_metadata,
            &canonical,
            &expected,
            parent_metadata.as_ref(),
        )?;
        let limit = u64::try_from(max_bytes).unwrap_or(u64::MAX);
        let mut payload = Vec::new();
        file.take(limit.saturating_add(1))
            .read_to_end(&mut payload)?;
        if payload.len() > max_bytes {
            return Err(UploadPathError::TooLarge);
        }
        if !payload_matches_digest(digest, &payload) {
            return Err(UploadPathError::IntegrityMismatch);
        }
        Ok(payload)
    }

    /// Confirm that the opened descriptor still names the expected confined file.
    ///
    /// Linux resolves the process's own descriptor through `/proc/self/fd`, so a
    /// path swapped after the pre-open checks cannot redirect the read. Other
    /// Unix systems compare the descriptor's `(device, inode)` with both the
    /// checked target and its canonical parent. Windows canonicalizes the root
    /// and target again and requires the normalized target to stay beneath the
    /// normalized root.
    fn verify_opened_handle(
        &self,
        file: &File,
        opened: &fs::Metadata,
        canonical: &Path,
        expected: &fs::Metadata,
        parent_expected: Option<&fs::Metadata>,
    ) -> Result<(), UploadPathError> {
        #[cfg(all(unix, target_os = "linux"))]
        {
            use std::os::unix::io::AsRawFd;

            let opened_identity = metadata_identity(opened);
            if opened_identity != metadata_identity(expected) {
                return Err(UploadPathError::OutsideRoot);
            }
            let descriptor = format!("/proc/self/fd/{}", file.as_raw_fd());
            let resolved = fs::read_link(&descriptor)?;
            if !path_is_confined(&resolved, &self.root) {
                return Err(UploadPathError::OutsideRoot);
            }
            let resolved_metadata = fs::metadata(&descriptor)?;
            if metadata_identity(&resolved_metadata) != opened_identity {
                return Err(UploadPathError::OutsideRoot);
            }
            let _ = (canonical, parent_expected);
            Ok(())
        }
        #[cfg(all(unix, not(target_os = "linux")))]
        {
            let opened_identity = metadata_identity(opened);
            if opened_identity != metadata_identity(expected) {
                return Err(UploadPathError::OutsideRoot);
            }
            let current = fs::symlink_metadata(canonical)?;
            if metadata_identity(&current) != opened_identity {
                return Err(UploadPathError::OutsideRoot);
            }
            let parent = canonical.parent().ok_or(UploadPathError::OutsideRoot)?;
            let canonical_parent = fs::canonicalize(parent)?;
            if !path_is_confined(&canonical_parent, &self.root) {
                return Err(UploadPathError::OutsideRoot);
            }
            if let Some(parent_expected) = parent_expected {
                let parent_metadata = fs::symlink_metadata(&canonical_parent)?;
                if metadata_identity(&parent_metadata) != metadata_identity(parent_expected) {
                    return Err(UploadPathError::OutsideRoot);
                }
            }
            Ok(())
        }
        #[cfg(windows)]
        {
            let canonicalized = canonicalize_checked(canonical.to_path_buf())?;
            if !path_is_confined(&canonicalized, &self.root) || canonicalized.as_path() != canonical
            {
                return Err(UploadPathError::OutsideRoot);
            }
            if !opened.is_file() {
                return Err(UploadPathError::NotRegularFile);
            }
            let _ = (file, expected, parent_expected);
            Ok(())
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (file, opened, canonical, expected, parent_expected);
            Ok(())
        }
    }
}

#[cfg(unix)]
fn metadata_identity(metadata: &fs::Metadata) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;

    (metadata.dev(), metadata.ino())
}

fn payload_matches_digest(digest: &str, payload: &[u8]) -> bool {
    hex::encode(Sha256::digest(payload)) == digest.to_ascii_lowercase()
}

#[cfg(windows)]
fn canonicalize_checked(path: PathBuf) -> io::Result<PathBuf> {
    // `canonicalize` returns the `\\?\` spelling; normalize it so the stored
    // root and the confinement check use one clean extended-length form.
    let canonical = fs::canonicalize(path)?;
    let normalized = normalize_windows_extended_path(&canonical.to_string_lossy())
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
    Ok(PathBuf::from(normalized))
}

#[cfg(not(windows))]
fn canonicalize_checked(path: PathBuf) -> io::Result<PathBuf> {
    fs::canonicalize(path)
}

#[cfg(windows)]
fn path_is_confined(path: &Path, root: &Path) -> bool {
    let Ok(path) = normalize_windows_extended_path(&path.to_string_lossy()) else {
        return false;
    };
    let Ok(root) = normalize_windows_extended_path(&root.to_string_lossy()) else {
        return false;
    };
    Path::new(&path.to_ascii_lowercase()).starts_with(Path::new(&root.to_ascii_lowercase()))
}

#[cfg(not(windows))]
fn path_is_confined(path: &Path, root: &Path) -> bool {
    path.starts_with(root)
}

fn spell_for_host(path: &Path, host: HostPathKind) -> Result<PathBuf, UploadPathError> {
    match host {
        HostPathKind::Native => {
            #[cfg(windows)]
            {
                let spelling = normalize_windows_extended_path(&path.to_string_lossy())?;
                Ok(PathBuf::from(spelling))
            }
            #[cfg(not(windows))]
            {
                Ok(path.to_path_buf())
            }
        }
        HostPathKind::WindowsExtended => {
            let spelling = normalize_windows_extended_path(&path.to_string_lossy())?;
            Ok(PathBuf::from(spelling))
        }
    }
}

#[cfg(windows)]
fn is_reparse_point(metadata: &fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;

    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
    metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
}

#[cfg(not(windows))]
fn is_reparse_point(_metadata: &fs::Metadata) -> bool {
    false
}

#[cfg(unix)]
fn open_no_follow(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;

    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(target_os = "linux")]
    options.custom_flags(0o400_000);
    #[cfg(not(target_os = "linux"))]
    options.custom_flags(0x0100);
    options.open(path)
}

#[cfg(windows)]
fn open_no_follow(path: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;

    OpenOptions::new()
        .read(true)
        .custom_flags(0x0020_0000)
        .open(path)
}

#[cfg(not(any(unix, windows)))]
fn open_no_follow(path: &Path) -> io::Result<File> {
    OpenOptions::new().read(true).open(path)
}

/// File identity used to detect rename/recreate and in-place truncation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileIdentity {
    /// Device id when the platform exposes one.
    pub device: Option<u64>,
    /// Inode/file id when the platform exposes one.
    pub inode: Option<u64>,
    /// Current byte length.
    pub length: u64,
}

impl FileIdentity {
    /// Read identity from metadata.
    #[must_use]
    pub fn from_metadata(metadata: &fs::Metadata) -> Self {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Self {
                device: Some(metadata.dev()),
                inode: Some(metadata.ino()),
                length: metadata.len(),
            }
        }
        #[cfg(not(unix))]
        {
            Self {
                device: None,
                inode: None,
                length: metadata.len(),
            }
        }
    }
}

/// Why a follower must reopen the live log path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RotationReason {
    /// The path now names a different file.
    IdentityChanged,
    /// The same path was truncated below the open offset.
    Truncated,
}

/// Decide whether an idle follower's handle still matches its path.
#[must_use]
pub fn rotation_reason(
    open: FileIdentity,
    path: FileIdentity,
    offset: u64,
) -> Option<RotationReason> {
    if open.device.is_some()
        && open.inode.is_some()
        && path.device.is_some()
        && path.inode.is_some()
        && (open.device, open.inode) != (path.device, path.inode)
    {
        return Some(RotationReason::IdentityChanged);
    }
    if path.length < offset {
        return Some(RotationReason::Truncated);
    }
    None
}

/// Number of leading log bytes fingerprinted for rotation detection.
pub const LOG_HEADER_FINGERPRINT_BYTES: usize = 512;

/// Bounded leading-content and creation-time identity for a log file.
///
/// Windows does not expose a stable device/inode pair through portable
/// `std::fs::Metadata`, so a rotated file that is equal to or longer than the
/// old offset needs a content fingerprint as well as its length.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct FileHeaderFingerprint {
    /// SHA-256 of the first [`LOG_HEADER_FINGERPRINT_BYTES`] bytes.
    pub sha256: [u8; 32],
    /// Creation timestamp in nanoseconds since the Unix epoch, when available.
    pub created_nanos: Option<u64>,
}

impl fmt::Debug for FileHeaderFingerprint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("FileHeaderFingerprint")
            .field("sha256", &"<redacted>")
            .field("created_nanos", &self.created_nanos)
            .finish()
    }
}

/// Metadata identity plus the bounded header fingerprint for one log handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RotationProbe {
    /// Portable metadata identity.
    pub identity: FileIdentity,
    /// Leading-content identity, when the handle could be read.
    pub header: Option<FileHeaderFingerprint>,
}

/// Decide rotation using metadata identity plus a bounded content fingerprint.
///
/// This is the Windows-safe counterpart to [`rotation_reason`]: when a
/// replacement file is the same length or longer than the old offset, a
/// different header or creation timestamp still forces a reopen from zero.
#[must_use]
pub fn rotation_reason_with_header(
    open: RotationProbe,
    path: RotationProbe,
    offset: u64,
) -> Option<RotationReason> {
    if let Some(reason) = rotation_reason(open.identity, path.identity, offset) {
        return Some(reason);
    }
    if let (Some(open_header), Some(path_header)) = (open.header, path.header) {
        if open_header.sha256 != path_header.sha256 {
            return Some(RotationReason::IdentityChanged);
        }
        if let (Some(open_created), Some(path_created)) =
            (open_header.created_nanos, path_header.created_nanos)
            && open_created != path_created
        {
            return Some(RotationReason::IdentityChanged);
        }
    }
    None
}

/// Fingerprint the first [`LOG_HEADER_FINGERPRINT_BYTES`] bytes of an open file.
///
/// The file position is restored before returning, so a concurrent
/// [`BufReader`] keeps its logical position.
fn read_header_fingerprint(file: &File) -> io::Result<FileHeaderFingerprint> {
    let mut handle = file;
    let position = handle.stream_position()?;
    let mut header = [0_u8; LOG_HEADER_FINGERPRINT_BYTES];
    let mut filled = 0_usize;
    let mut read_error = None;
    handle.seek(SeekFrom::Start(0))?;
    while filled < header.len() {
        match handle.read(&mut header[filled..]) {
            Ok(0) => break,
            Ok(read) => filled = filled.saturating_add(read),
            Err(error) => {
                read_error = Some(error);
                break;
            }
        }
    }
    handle.seek(SeekFrom::Start(position))?;
    if let Some(error) = read_error {
        return Err(error);
    }
    let created_nanos = handle
        .metadata()
        .ok()
        .and_then(|metadata| metadata.created().ok())
        .and_then(system_time_nanos);
    Ok(FileHeaderFingerprint {
        sha256: Sha256::digest(&header[..filled]).into(),
        created_nanos,
    })
}

fn system_time_nanos(time: std::time::SystemTime) -> Option<u64> {
    let duration = time.duration_since(std::time::UNIX_EPOCH).ok()?;
    Some(
        duration
            .as_secs()
            .saturating_mul(1_000_000_000)
            .saturating_add(u64::from(duration.subsec_nanos())),
    )
}

/// A log follower that reopens a rotated or truncated file from offset zero.
#[derive(Debug)]
pub struct RotatingLogFollower {
    path: PathBuf,
    reader: BufReader<File>,
    offset: u64,
    idle_polls: u32,
    generation: u64,
}

impl RotatingLogFollower {
    /// Open a log at its current end and follow appended lines.
    pub fn open(path: impl Into<PathBuf>) -> io::Result<Self> {
        let path = path.into();
        let mut file = File::open(&path)?;
        let offset = file.seek(SeekFrom::End(0))?;
        Ok(Self {
            path,
            reader: BufReader::new(file),
            offset,
            idle_polls: 0,
            generation: 0,
        })
    }

    /// Number of successful reopens.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Read currently available lines, reopening once rotation is observed.
    pub fn poll(&mut self) -> io::Result<Vec<String>> {
        let lines = self.read_available()?;
        if !lines.is_empty() {
            return Ok(lines);
        }
        self.idle_polls = self.idle_polls.saturating_add(1);
        if self.idle_polls < 2 {
            return Ok(Vec::new());
        }
        let open_file = self.reader.get_ref();
        let open_identity = FileIdentity::from_metadata(&open_file.metadata()?);
        let open_probe = RotationProbe {
            identity: open_identity,
            header: read_header_fingerprint(open_file).ok(),
        };
        let path_file = match File::open(&self.path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Ok(Vec::new());
            }
            Err(error) => return Err(error),
        };
        let path_identity = FileIdentity::from_metadata(&path_file.metadata()?);
        let path_probe = RotationProbe {
            identity: path_identity,
            header: read_header_fingerprint(&path_file).ok(),
        };
        if rotation_reason_with_header(open_probe, path_probe, self.offset).is_none() {
            return Ok(Vec::new());
        }
        self.reopen()?;
        self.read_available()
    }

    fn read_available(&mut self) -> io::Result<Vec<String>> {
        let mut lines = Vec::new();
        loop {
            let mut bytes = Vec::new();
            let read = self.reader.read_until(b'\n', &mut bytes)?;
            if read == 0 {
                break;
            }
            self.offset = self.offset.saturating_add(read as u64);
            lines.push(String::from_utf8_lossy(&bytes).into_owned());
        }
        if !lines.is_empty() {
            self.idle_polls = 0;
        }
        Ok(lines)
    }

    fn reopen(&mut self) -> io::Result<()> {
        let file = File::open(&self.path)?;
        self.reader = BufReader::new(file);
        self.offset = 0;
        self.idle_polls = 0;
        self.generation = self.generation.saturating_add(1);
        Ok(())
    }
}

/// Marker written before the PATH snippet.
pub const PROFILE_MARKER: &str = "# Hermes Agent - ensure ~/.local/bin is on PATH";

/// Runtime-guarded POSIX PATH snippet.
pub const POSIX_PATH_SNIPPET: &str = "case \":$PATH:\" in *\":$HOME/.local/bin:\"*) ;; *) export PATH=\"$HOME/.local/bin:$PATH\" ;; esac";

/// Fish PATH snippet.
pub const FISH_PATH_SNIPPET: &str = "fish_add_path \"$HOME/.local/bin\"";

/// Login shell family used to choose startup files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShellKind {
    /// Bash or another POSIX login shell.
    Bash,
    /// Zsh.
    Zsh,
    /// Fish.
    Fish,
}

impl ShellKind {
    /// Classify a shell path such as `/usr/bin/zsh`.
    #[must_use]
    pub fn from_shell(shell: &str) -> Self {
        let name = shell.rsplit('/').next().unwrap_or(shell);
        match name {
            "zsh" => Self::Zsh,
            "fish" => Self::Fish,
            _ => Self::Bash,
        }
    }
}

/// What to do with one startup file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfileAction {
    /// Append the marker and snippet.
    Append,
    /// Leave the file untouched.
    AlreadyWired,
}

/// One startup-file edit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileWrite {
    /// Home-relative startup file.
    pub relative_path: String,
    /// Snippet to append.
    pub snippet: String,
    /// Whether this run appends or observes existing wiring.
    pub action: ProfileAction,
}

/// Plan startup-file wiring without creating `~/.bash_profile`.
///
/// A login bash reads only the first existing file among `.bash_profile`,
/// `.bash_login`, and `.profile`. The plan always wires `.profile` and
/// `.bashrc`, repairs an existing shadower, but never creates `.bash_profile`.
#[must_use]
pub fn shell_profile_writes(
    shell: ShellKind,
    existing: &BTreeMap<String, String>,
) -> Vec<ProfileWrite> {
    let candidates: Vec<(&str, &str)> = match shell {
        ShellKind::Zsh => vec![(".zshrc", POSIX_PATH_SNIPPET)],
        ShellKind::Fish => vec![(".config/fish/config.fish", FISH_PATH_SNIPPET)],
        ShellKind::Bash => {
            let mut files = vec![
                (".profile", POSIX_PATH_SNIPPET),
                (".bashrc", POSIX_PATH_SNIPPET),
            ];
            for shadower in [".bash_profile", ".bash_login"] {
                if existing.contains_key(shadower) {
                    files.push((shadower, POSIX_PATH_SNIPPET));
                }
            }
            files
        }
    };
    candidates
        .into_iter()
        .map(|(relative_path, snippet)| {
            let action = if existing
                .get(relative_path)
                .is_some_and(|content| local_bin_is_wired(content))
            {
                ProfileAction::AlreadyWired
            } else {
                ProfileAction::Append
            };
            ProfileWrite {
                relative_path: relative_path.to_owned(),
                snippet: snippet.to_owned(),
                action,
            }
        })
        .collect()
}

/// Whether a startup file already has an executable `.local/bin` path line.
#[must_use]
pub fn local_bin_is_wired(content: &str) -> bool {
    content.lines().any(|line| {
        let trimmed = line.trim_start();
        !trimmed.starts_with('#')
            && trimmed.contains(".local/bin")
            && (trimmed.contains("PATH=") || trimmed.contains("fish_add_path"))
    })
}

/// Apply one profile write to an in-memory file map.
pub fn apply_profile_write(existing: &mut BTreeMap<String, String>, write: &ProfileWrite) {
    if write.action == ProfileAction::AlreadyWired {
        return;
    }
    let content = existing.entry(write.relative_path.clone()).or_default();
    if !content.is_empty() && !content.ends_with('\n') {
        content.push('\n');
    }
    if !content.is_empty() {
        content.push('\n');
    }
    content.push_str(PROFILE_MARKER);
    content.push('\n');
    content.push_str(&write.snippet);
    content.push('\n');
}

/// One planned fallback-clone command line.
///
/// The command lines can contain a repository URL, so `Debug` redacts them.
pub struct FallbackClonePlan {
    steps: Vec<Vec<String>>,
    progress_flag: Option<String>,
}

impl FallbackClonePlan {
    /// Command lines in execution order.
    #[must_use]
    pub fn steps(&self) -> &[Vec<String>] {
        &self.steps
    }

    /// Scalar progress flag supplied to the clone/fetch/checkout commands.
    #[must_use]
    pub fn progress_flag(&self) -> Option<&str> {
        self.progress_flag.as_deref()
    }
}

impl fmt::Debug for FallbackClonePlan {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("FallbackClonePlan")
            .field("steps", &"<redacted command lines>")
            .field("progress_flag", &self.progress_flag)
            .finish()
    }
}

/// Build a full, unfiltered clone fallback for a refused blobless checkout.
///
/// The clone deliberately omits both `--filter` and `--depth`: a shallow
/// fallback breaks a pinned rerun's ancestry check and later updates. The
/// scalar `progress` value is inserted exactly once when non-empty.
#[must_use]
pub fn unfiltered_clone_plan(
    repo_url: &str,
    branch: &str,
    tree: &str,
    target: Option<&str>,
    expected_commit: Option<&str>,
    progress: Option<&str>,
) -> FallbackClonePlan {
    let progress_flag = progress
        .filter(|value| !value.is_empty())
        .map(str::to_owned);
    let mut clone = vec!["git".to_owned(), "clone".to_owned()];
    if let Some(flag) = &progress_flag {
        clone.push(flag.clone());
    }
    clone.extend([
        "--no-checkout".to_owned(),
        "--branch".to_owned(),
        branch.to_owned(),
        repo_url.to_owned(),
        tree.to_owned(),
    ]);
    let mut steps = vec![clone];
    if let Some(target) = target {
        let fetch_ref = expected_commit.unwrap_or(target);
        let mut fetch_refspec = fetch_ref.to_owned();
        if expected_commit.is_none() {
            fetch_refspec = format!("+refs/tags/{fetch_ref}:refs/tags/{fetch_ref}");
        }
        let mut fetch = vec![
            "git".to_owned(),
            "-C".to_owned(),
            tree.to_owned(),
            "fetch".to_owned(),
        ];
        if let Some(flag) = &progress_flag {
            fetch.push(flag.clone());
        }
        fetch.extend(["origin".to_owned(), fetch_refspec]);
        steps.push(fetch);
        steps.push(vec![
            "git".to_owned(),
            "-C".to_owned(),
            tree.to_owned(),
            "checkout".to_owned(),
            "--force".to_owned(),
            "--detach".to_owned(),
            expected_commit.unwrap_or(target).to_owned(),
        ]);
    } else {
        steps.push(vec![
            "git".to_owned(),
            "-C".to_owned(),
            tree.to_owned(),
            "reset".to_owned(),
            "--hard".to_owned(),
            "HEAD".to_owned(),
        ]);
    }
    FallbackClonePlan {
        steps,
        progress_flag,
    }
}

/// Whether a fallback checkout may be published.
#[must_use]
pub fn validate_fallback_checkout(expected: Option<&str>, resolved: Option<&str>) -> bool {
    match expected {
        Some(expected) => resolved == Some(expected),
        None => resolved.is_some(),
    }
}

/// Keep the original checkout error unless the fallback resolves the expected commit.
pub fn checkout_with_fallback(
    partial_checkout: Result<String, String>,
    expected: Option<&str>,
    fallback_resolved: Option<&str>,
) -> Result<String, String> {
    match partial_checkout {
        Ok(commit) => Ok(commit),
        Err(original_error) => {
            if validate_fallback_checkout(expected, fallback_resolved) {
                fallback_resolved.map(str::to_owned).ok_or(original_error)
            } else {
                Err(original_error)
            }
        }
    }
}

/// PDF and CJK capabilities available in an image or host.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PdfToolchain {
    commands: BTreeSet<String>,
    packages: BTreeSet<String>,
}

impl PdfToolchain {
    /// Construct from available commands and installed packages.
    #[must_use]
    pub fn new(
        commands: impl IntoIterator<Item = String>,
        packages: impl IntoIterator<Item = String>,
    ) -> Self {
        Self {
            commands: commands.into_iter().collect(),
            packages: packages.into_iter().collect(),
        }
    }

    /// Whether `pdftotext` is callable.
    #[must_use]
    pub fn can_extract_text(&self) -> bool {
        self.commands.contains("pdftotext")
    }

    /// Whether `pdftoppm` is callable.
    #[must_use]
    pub fn can_render_pages(&self) -> bool {
        self.commands.contains("pdftoppm")
    }

    /// Whether CJK PDFs that name fonts can decode and render.
    #[must_use]
    pub fn can_render_cjk(&self) -> bool {
        self.can_render_pages()
            && self.packages.contains("poppler-data")
            && self.packages.contains("fonts-wqy-microhei")
    }

    /// Missing capability package names, in deterministic order.
    #[must_use]
    pub fn missing_cjk_packages(&self) -> Vec<&'static str> {
        let mut missing = Vec::new();
        if !self.commands.contains("pdftotext") {
            missing.push("poppler-utils");
        }
        if !self.commands.contains("pdftoppm") && !missing.contains(&"poppler-utils") {
            missing.push("poppler-utils");
        }
        if !self.packages.contains("poppler-data") {
            missing.push("poppler-data");
        }
        if !self.packages.contains("fonts-wqy-microhei") {
            missing.push("fonts-wqy-microhei");
        }
        missing
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::io::Write;

    use tempfile::tempdir;

    use super::*;

    fn digest() -> String {
        "a".repeat(64)
    }

    fn digest_for(payload: &[u8]) -> String {
        hex::encode(Sha256::digest(payload))
    }

    fn append(path: &Path, text: &str) {
        let file = OpenOptions::new().create(true).append(true).open(path);
        assert!(file.is_ok());
        if let Ok(mut file) = file {
            assert!(file.write_all(text.as_bytes()).is_ok());
        }
    }

    #[test]
    fn long_windows_paths_become_extended_length_paths() {
        let raw = format!(r"C:\data\native-inputs\{}", "a".repeat(300));
        assert!(raw.len() > WINDOWS_MAX_PATH);
        let normalized = normalize_windows_extended_path(&raw);
        assert!(normalized.is_ok());
        assert_eq!(
            normalized.ok(),
            Some(format!("{WINDOWS_EXTENDED_PREFIX}{raw}"))
        );
    }

    #[test]
    fn unc_paths_use_the_extended_unc_prefix() {
        assert_eq!(
            normalize_windows_extended_path(r"\\server\share\dir\file.png"),
            Ok(format!(
                "{WINDOWS_EXTENDED_UNC_PREFIX}server\\share\\dir\\file.png"
            ))
        );
        assert_eq!(
            normalize_windows_extended_path(r"\\?\UNC\server\share\dir\file.png"),
            Ok(format!(
                "{WINDOWS_EXTENDED_UNC_PREFIX}server\\share\\dir\\file.png"
            ))
        );
    }

    #[test]
    fn traversal_device_namespaces_and_ads_are_refused() {
        assert_eq!(
            normalize_windows_extended_path(r"C:\data\..\escape"),
            Err(UploadPathError::Traversal)
        );
        assert_eq!(
            normalize_windows_extended_path(r"\\.\pipe\name"),
            Err(UploadPathError::DeviceNamespace)
        );
        assert_eq!(
            normalize_windows_extended_path(r"C:\data\file:stream"),
            Err(UploadPathError::InvalidWindowsPath)
        );
        assert_eq!(
            normalize_windows_extended_path(r"C:\data\CON.txt"),
            Err(UploadPathError::InvalidWindowsPath)
        );
        assert_eq!(
            normalize_windows_extended_path("relative\\path"),
            Err(UploadPathError::RelativeWindowsPath)
        );
    }

    #[test]
    fn relative_retained_components_refuse_traversal() {
        assert_eq!(
            retained_upload_relative_path(&digest(), "../escape.png"),
            Err(UploadPathError::InvalidFileName)
        );
        assert_eq!(
            validate_relative_retained_path(Path::new("../escape.png")),
            Err(UploadPathError::Traversal)
        );
        assert!(validate_relative_retained_path(Path::new("digest/file.png")).is_ok());
        assert_eq!(
            retained_upload_relative_path("short", "file.png"),
            Err(UploadPathError::InvalidDigest)
        );
        assert_eq!(
            retained_upload_relative_path(&digest(), "CON"),
            Err(UploadPathError::InvalidFileName)
        );
    }

    #[test]
    fn confinement_check_rejects_a_sibling_with_the_same_prefix() {
        let Ok(directory) = tempdir() else {
            return;
        };
        let root = directory.path();
        let inside = root.join("inside.png");
        let sibling = root.with_file_name("sibling.png");
        assert!(path_is_confined(&inside, root));
        assert!(!path_is_confined(&sibling, root));
    }

    #[test]
    fn confined_upload_reads_bytes_and_refuses_oversize() {
        let Ok(directory) = tempdir() else {
            return;
        };
        let root = RetainedUploadRoot::new(directory.path());
        assert!(root.is_ok());
        let Some(root) = root.ok() else {
            return;
        };
        let payload = b"image-bytes";
        let digest = digest_for(payload);
        let upload_dir = root.root().join(&digest);
        assert!(fs::create_dir_all(&upload_dir).is_ok());
        assert!(fs::write(upload_dir.join("upload.png"), payload).is_ok());
        assert_eq!(
            root.read(&digest, "upload.png", 32, HostPathKind::Native),
            Ok(payload.to_vec())
        );
        assert_eq!(
            root.read(&digest, "upload.png", 2, HostPathKind::Native),
            Err(UploadPathError::TooLarge)
        );
    }

    #[test]
    fn confined_upload_rejects_tampered_bytes_that_miss_the_digest() {
        let Ok(directory) = tempdir() else {
            return;
        };
        let root = RetainedUploadRoot::new(directory.path());
        assert!(root.is_ok());
        let Some(root) = root.ok() else {
            return;
        };
        let digest = digest_for(b"original-bytes");
        let upload_dir = root.root().join(&digest);
        assert!(fs::create_dir_all(&upload_dir).is_ok());
        assert!(fs::write(upload_dir.join("upload.png"), b"tampered-bytes").is_ok());
        assert_eq!(
            root.read(&digest, "upload.png", 64, HostPathKind::Native),
            Err(UploadPathError::IntegrityMismatch)
        );
    }

    #[test]
    fn opened_handle_must_still_resolve_inside_the_root() {
        let Ok(root_directory) = tempdir() else {
            return;
        };
        let Ok(outside_directory) = tempdir() else {
            return;
        };
        let root = RetainedUploadRoot::new(root_directory.path());
        assert!(root.is_ok());
        let Some(root) = root.ok() else {
            return;
        };
        let outside = outside_directory.path().join("outside.png");
        assert!(fs::write(&outside, b"outside-bytes").is_ok());
        let file = File::open(&outside);
        assert!(file.is_ok());
        let Some(file) = file.ok() else {
            return;
        };
        let metadata = file.metadata();
        assert!(metadata.is_ok());
        let Some(metadata) = metadata.ok() else {
            return;
        };
        let parent = outside
            .parent()
            .and_then(|parent| fs::symlink_metadata(parent).ok());
        assert_eq!(
            root.verify_opened_handle(&file, &metadata, &outside, &metadata, parent.as_ref(),),
            Err(UploadPathError::OutsideRoot)
        );
    }

    #[cfg(unix)]
    #[test]
    fn confined_upload_refuses_symlinks_even_inside_the_root() {
        use std::os::unix::fs::symlink;

        let Ok(directory) = tempdir() else {
            return;
        };
        let root = RetainedUploadRoot::new(directory.path());
        assert!(root.is_ok());
        let Some(root) = root.ok() else {
            return;
        };
        let digest = digest();
        let upload_dir = root.root().join(&digest);
        assert!(fs::create_dir_all(&upload_dir).is_ok());
        let target = upload_dir.join("target.png");
        assert!(fs::write(&target, b"bytes").is_ok());
        let link = upload_dir.join("upload.png");
        assert!(symlink(&target, &link).is_ok());
        assert_eq!(
            root.read(&digest, "upload.png", 32, HostPathKind::Native),
            Err(UploadPathError::Symlink)
        );
    }

    #[cfg(unix)]
    #[test]
    fn confined_upload_refuses_a_symlinked_digest_ancestor() {
        use std::os::unix::fs::symlink;

        let Ok(directory) = tempdir() else {
            return;
        };
        let Ok(outside_directory) = tempdir() else {
            return;
        };
        let root = RetainedUploadRoot::new(directory.path());
        assert!(root.is_ok());
        let Some(root) = root.ok() else {
            return;
        };
        let digest = digest();
        assert!(fs::write(outside_directory.path().join("upload.png"), b"bytes").is_ok());
        let link = root.root().join(&digest);
        assert!(symlink(outside_directory.path(), &link).is_ok());
        assert_eq!(
            root.read(&digest, "upload.png", 32, HostPathKind::Native),
            Err(UploadPathError::Symlink)
        );
    }

    #[test]
    fn header_fingerprint_detects_same_or_longer_windows_rotation() {
        let open = RotationProbe {
            identity: FileIdentity {
                device: None,
                inode: None,
                length: 64,
            },
            header: Some(FileHeaderFingerprint {
                sha256: [1; 32],
                created_nanos: Some(10),
            }),
        };
        let replaced = RotationProbe {
            identity: FileIdentity {
                device: None,
                inode: None,
                length: 96,
            },
            header: Some(FileHeaderFingerprint {
                sha256: [2; 32],
                created_nanos: Some(10),
            }),
        };
        assert_eq!(
            rotation_reason_with_header(open, replaced, 64),
            Some(RotationReason::IdentityChanged)
        );
        let equal_length = RotationProbe {
            header: Some(FileHeaderFingerprint {
                sha256: [3; 32],
                created_nanos: Some(10),
            }),
            ..open
        };
        assert_eq!(
            rotation_reason_with_header(open, equal_length, 64),
            Some(RotationReason::IdentityChanged)
        );
        let recreated = RotationProbe {
            header: Some(FileHeaderFingerprint {
                sha256: [1; 32],
                created_nanos: Some(11),
            }),
            ..replaced
        };
        assert_eq!(
            rotation_reason_with_header(open, recreated, 64),
            Some(RotationReason::IdentityChanged)
        );
        let unchanged = RotationProbe {
            header: Some(FileHeaderFingerprint {
                sha256: [1; 32],
                created_nanos: Some(10),
            }),
            ..replaced
        };
        assert_eq!(rotation_reason_with_header(open, unchanged, 64), None);
    }

    #[test]
    fn header_fingerprint_tracks_the_bounded_prefix_not_appends() {
        let Ok(directory) = tempdir() else {
            return;
        };
        let path = directory.path().join("agent.log");
        let mut contents = vec![b'h'; LOG_HEADER_FINGERPRINT_BYTES];
        contents.extend_from_slice(b"tail");
        assert!(fs::write(&path, &contents).is_ok());
        let file = File::open(&path);
        assert!(file.is_ok());
        let Some(file) = file.ok() else {
            return;
        };
        let first = read_header_fingerprint(&file);
        assert!(first.is_ok());
        let Some(first) = first.ok() else {
            return;
        };
        assert_eq!(
            first.sha256,
            <[u8; 32]>::from(Sha256::digest(&contents[..LOG_HEADER_FINGERPRINT_BYTES]))
        );
        append(&path, "more");
        let second = read_header_fingerprint(&file);
        assert_eq!(second.ok(), Some(first));
    }

    #[test]
    fn rotation_detection_covers_inode_change_and_truncation() {
        let open = FileIdentity {
            device: Some(1),
            inode: Some(2),
            length: 10,
        };
        assert_eq!(
            rotation_reason(
                open,
                FileIdentity {
                    device: Some(1),
                    inode: Some(3),
                    length: 10
                },
                10
            ),
            Some(RotationReason::IdentityChanged)
        );
        assert_eq!(
            rotation_reason(
                open,
                FileIdentity {
                    device: Some(1),
                    inode: Some(2),
                    length: 4
                },
                10
            ),
            Some(RotationReason::Truncated)
        );
        assert_eq!(
            rotation_reason(
                open,
                FileIdentity {
                    device: Some(1),
                    inode: Some(2),
                    length: 12
                },
                10
            ),
            None
        );
    }

    #[test]
    fn follower_reads_appended_lines() {
        let Ok(directory) = tempdir() else {
            return;
        };
        let path = directory.path().join("agent.log");
        assert!(fs::write(&path, "before\n").is_ok());
        let follower = RotatingLogFollower::open(&path);
        assert!(follower.is_ok());
        let Some(mut follower) = follower.ok() else {
            return;
        };
        assert_eq!(follower.poll().ok(), Some(Vec::<String>::new()));
        append(&path, "tail\n");
        assert_eq!(follower.poll().ok(), Some(vec!["tail\n".to_owned()]));
    }

    #[cfg(unix)]
    #[test]
    fn follower_reopens_after_rename_and_recreate() {
        let Ok(directory) = tempdir() else {
            return;
        };
        let path = directory.path().join("agent.log");
        let rotated = directory.path().join("agent.log.1");
        assert!(fs::write(&path, "before\n").is_ok());
        let follower = RotatingLogFollower::open(&path);
        assert!(follower.is_ok());
        let Some(mut follower) = follower.ok() else {
            return;
        };
        assert!(fs::rename(&path, &rotated).is_ok());
        assert!(fs::write(&path, "after-rotation\n").is_ok());
        assert_eq!(follower.poll().ok(), Some(Vec::<String>::new()));
        assert_eq!(
            follower.poll().ok(),
            Some(vec!["after-rotation\n".to_owned()])
        );
        assert_eq!(follower.generation(), 1);
    }

    #[test]
    fn follower_reopens_after_in_place_truncation() {
        let Ok(directory) = tempdir() else {
            return;
        };
        let path = directory.path().join("agent.log");
        assert!(fs::write(&path, "a much longer old line\n").is_ok());
        let follower = RotatingLogFollower::open(&path);
        assert!(follower.is_ok());
        let Some(mut follower) = follower.ok() else {
            return;
        };
        assert!(fs::write(&path, "new\n").is_ok());
        assert_eq!(follower.poll().ok(), Some(Vec::<String>::new()));
        assert_eq!(follower.poll().ok(), Some(vec!["new\n".to_owned()]));
        assert_eq!(follower.generation(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn follower_retries_a_missing_path_without_losing_the_new_file() {
        let Ok(directory) = tempdir() else {
            return;
        };
        let path = directory.path().join("agent.log");
        let rotated = directory.path().join("agent.log.1");
        assert!(fs::write(&path, "before\n").is_ok());
        let follower = RotatingLogFollower::open(&path);
        assert!(follower.is_ok());
        let Some(mut follower) = follower.ok() else {
            return;
        };
        assert!(fs::rename(&path, &rotated).is_ok());
        assert_eq!(follower.poll().ok(), Some(Vec::<String>::new()));
        assert_eq!(follower.poll().ok(), Some(Vec::<String>::new()));
        assert!(fs::write(&path, "created-later\n").is_ok());
        assert_eq!(
            follower.poll().ok(),
            Some(vec!["created-later\n".to_owned()])
        );
    }

    #[test]
    fn bash_repair_never_creates_a_bash_profile() {
        let existing = BTreeMap::from([(
            ".profile".to_owned(),
            "if [ -d \"$HOME/.local/bin\" ]; then\n    PATH=\"$HOME/.local/bin:$PATH\"\nfi\n"
                .to_owned(),
        )]);
        let writes = shell_profile_writes(ShellKind::Bash, &existing);
        assert!(
            !writes
                .iter()
                .any(|write| write.relative_path == ".bash_profile")
        );
        let profile = writes
            .iter()
            .find(|write| write.relative_path == ".profile");
        assert_eq!(
            profile.map(|write| write.action),
            Some(ProfileAction::AlreadyWired)
        );
        let bashrc = writes.iter().find(|write| write.relative_path == ".bashrc");
        assert_eq!(
            bashrc.map(|write| write.action),
            Some(ProfileAction::Append)
        );
    }

    #[test]
    fn empty_bash_profile_shadow_is_repaired() {
        let existing = BTreeMap::from([
            (".profile".to_owned(), POSIX_PATH_SNIPPET.to_owned()),
            (".bash_profile".to_owned(), String::new()),
        ]);
        let writes = shell_profile_writes(ShellKind::Bash, &existing);
        let shadower = writes
            .iter()
            .find(|write| write.relative_path == ".bash_profile");
        assert_eq!(
            shadower.map(|write| write.action),
            Some(ProfileAction::Append)
        );
        assert_eq!(
            shadower.map(|write| write.snippet.as_str()),
            Some(POSIX_PATH_SNIPPET)
        );
    }

    #[test]
    fn bash_login_and_profile_both_receive_the_line() {
        let existing = BTreeMap::from([(".bash_login".to_owned(), "# mine\n".to_owned())]);
        let writes = shell_profile_writes(ShellKind::Bash, &existing);
        assert!(
            writes
                .iter()
                .any(|write| write.relative_path == ".bash_login")
        );
        assert!(writes.iter().any(|write| write.relative_path == ".profile"));
    }

    #[test]
    fn wiring_twice_appends_once() {
        let mut existing = BTreeMap::new();
        for write in shell_profile_writes(ShellKind::Bash, &existing) {
            apply_profile_write(&mut existing, &write);
        }
        for write in shell_profile_writes(ShellKind::Bash, &existing) {
            apply_profile_write(&mut existing, &write);
        }
        let content = existing.get(".bashrc").map_or_default(String::as_str);
        assert_eq!(content.matches(PROFILE_MARKER).count(), 1);
        assert!(
            existing
                .get(".profile")
                .is_some_and(|value| { value.matches(PROFILE_MARKER).count() == 1 })
        );
    }

    #[test]
    fn zsh_and_fish_use_only_their_own_config_files() {
        let zsh = shell_profile_writes(ShellKind::Zsh, &BTreeMap::new());
        assert_eq!(zsh.len(), 1);
        assert_eq!(zsh[0].relative_path, ".zshrc");
        assert!(!zsh.iter().any(|write| write.relative_path == ".profile"));

        let fish = shell_profile_writes(ShellKind::Fish, &BTreeMap::new());
        assert_eq!(fish.len(), 1);
        assert_eq!(fish[0].relative_path, ".config/fish/config.fish");
        assert!(fish[0].snippet.contains("fish_add_path"));
    }

    #[test]
    fn comments_do_not_count_as_wired_paths() {
        assert!(!local_bin_is_wired(
            "# export PATH=\"$HOME/.local/bin:$PATH\"\n"
        ));
        assert!(local_bin_is_wired(
            "export PATH=\"$HOME/.local/bin:$PATH\"\n"
        ));
    }

    #[test]
    fn unfiltered_fallback_is_a_full_clone_with_scalar_progress() {
        let plan = unfiltered_clone_plan(
            "https://example.invalid/repo.git",
            "main",
            "staging/tree",
            Some("v1.2.3"),
            None,
            Some("--progress"),
        );
        let steps = plan.steps();
        assert_eq!(steps.len(), 3);
        assert_eq!(plan.progress_flag(), Some("--progress"));
        let clone = &steps[0];
        assert_eq!(
            clone
                .iter()
                .filter(|arg| arg.as_str() == "--progress")
                .count(),
            1
        );
        assert!(!clone.iter().any(|arg| arg.as_str() == "--depth"));
        assert!(!clone.iter().any(|arg| arg.as_str() == "--filter"));
        assert!(!clone.iter().any(String::is_empty));
        assert!(clone.iter().any(|arg| arg.as_str() == "--no-checkout"));
        assert!(steps[1].iter().any(|arg| arg.contains("refs/tags/v1.2.3")));
        let debug = format!("{plan:?}");
        assert!(debug.contains("redacted"));
        assert!(!debug.contains("example.invalid"));
    }

    #[test]
    fn fallback_progress_off_adds_no_empty_argument() {
        let plan = unfiltered_clone_plan(
            "https://example.invalid/repo.git",
            "main",
            "tree",
            None,
            None,
            None,
        );
        assert_eq!(plan.progress_flag(), None);
        assert!(!plan.steps()[0].iter().any(String::is_empty));
    }

    #[test]
    fn moved_tag_is_not_published_and_original_error_survives() {
        let expected = "1".repeat(40);
        let moved = "2".repeat(40);
        assert!(!validate_fallback_checkout(
            Some(expected.as_str()),
            Some(moved.as_str())
        ));
        assert_eq!(
            checkout_with_fallback(
                Err(String::from("HTTP 400 lazy fetch refused")),
                Some(expected.as_str()),
                Some(moved.as_str())
            ),
            Err(String::from("HTTP 400 lazy fetch refused"))
        );
        assert_eq!(
            checkout_with_fallback(
                Err(String::from("HTTP 400 lazy fetch refused")),
                Some(expected.as_str()),
                Some(expected.as_str())
            ),
            Ok(expected)
        );
    }

    #[test]
    fn pdf_capabilities_require_poppler_and_cjk_support() {
        let bare = PdfToolchain::new(Vec::new(), Vec::new());
        assert!(!bare.can_extract_text());
        assert!(!bare.can_render_pages());
        assert!(!bare.can_render_cjk());

        let poppler = PdfToolchain::new(
            vec!["pdftotext".to_owned(), "pdftoppm".to_owned()],
            vec!["poppler-utils".to_owned()],
        );
        assert!(poppler.can_extract_text());
        assert!(poppler.can_render_pages());
        assert!(!poppler.can_render_cjk());
        assert!(poppler.missing_cjk_packages().contains(&"poppler-data"));

        let cjk = PdfToolchain::new(
            vec!["pdftotext".to_owned(), "pdftoppm".to_owned()],
            vec![
                "poppler-utils".to_owned(),
                "poppler-data".to_owned(),
                "fonts-wqy-microhei".to_owned(),
            ],
        );
        assert!(cjk.can_render_cjk());
        assert_eq!(cjk.missing_cjk_packages(), [] as [&str; 0]);
    }
}
