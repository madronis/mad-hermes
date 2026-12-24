#![forbid(unsafe_code)]

//! Pure-Rust `multipart/form-data` transport for verified outbound media.
//!
//! Path-based uploads start from [`prepare_telegram_outbound_upload`], while
//! staged copies can be pinned by [`validate_pinned_media_copy`] and consumed by
//! [`prepare_outbound_upload_from_pinned`]. Every path scans exact verified
//! bytes before reaching the wire. [`PreparedOutboundUpload`] retains those
//! bytes and their SHA-256 digest, preventing swaps before multipart encoding.
//!
//! [`PreparedOutboundUpload`] can only be produced by the scanner; there is no
//! other constructor. Media classification is fail-closed: executables,
//! scripts, and HTML/SVG/XML markup are refused instead of being downgraded to
//! a document upload.

use std::borrow::Cow;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hermes_core::{HermesError, HermesHome, HermesResult, SecretScope};
use hermes_security::{OutboundSafetyPolicy, OutboundUploadScanner, UploadScanOutcome};
use sha2::{Digest as _, Sha256};
use tokio::sync::Semaphore;
use uuid::Uuid;

/// Maximum attachment filename length retained in a multipart header.
const MAX_UPLOAD_FILENAME_CHARS: usize = 128;

/// Maximum number of boundary candidates tried before failing closed.
const MAX_BOUNDARY_ATTEMPTS: usize = 16;

/// Fixed prefix shared by every generated multipart boundary.
const BOUNDARY_PREFIX: &str = "----hermesFormBoundary";

/// Maximum accepted multipart boundary length per RFC 2046.
const MAX_BOUNDARY_CHARS: usize = 70;

/// Fallback attachment filename used when the source name sanitizes to empty.
const DEFAULT_UPLOAD_FILENAME: &str = "attachment";

/// Maximum direct sibling profiles inspected beneath one Hermes root.
const MAX_DISCOVERED_HERMES_PROFILES: usize = 256;

/// Default size limit for one Telegram media attachment.
pub const DEFAULT_OUTBOUND_MEDIA_MAX_BYTES: usize = 20 * 1024 * 1024;

/// Hard upper bound for pinned and direct outbound uploads.
pub const MAX_OUTBOUND_UPLOAD_BYTES: usize = hermes_security::MAX_UPLOAD_SCAN_CAP_BYTES;

/// Default number of concurrent blocking media preparations per guard.
pub const DEFAULT_MEDIA_PREPARATION_PERMITS: usize = 4;

/// File-version metadata captured before and after the bounded descriptor read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PinnedFileMetadata {
    size_bytes: u64,
    modified: std::time::SystemTime,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    mtime_secs: i64,
    #[cfg(unix)]
    mtime_nanos: i64,
    #[cfg(unix)]
    ctime_secs: i64,
    #[cfg(unix)]
    ctime_nanos: i64,
}

impl PinnedFileMetadata {
    fn capture(metadata: &std::fs::Metadata) -> HermesResult<Self> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt as _;

        let modified = metadata.modified().map_err(|_| {
            HermesError::Security("pinned media modification time is unavailable".to_owned())
        })?;
        Ok(Self {
            size_bytes: metadata.len(),
            modified,
            #[cfg(unix)]
            dev: metadata.dev(),
            #[cfg(unix)]
            ino: metadata.ino(),
            #[cfg(unix)]
            mtime_secs: metadata.mtime(),
            #[cfg(unix)]
            mtime_nanos: metadata.mtime_nsec(),
            #[cfg(unix)]
            ctime_secs: metadata.ctime(),
            #[cfg(unix)]
            ctime_nanos: metadata.ctime_nsec(),
        })
    }
}

/// One staged attachment pinned to immutable, verified in-memory bytes.
///
/// Validation reads a regular file through descriptor-relative traversal,
/// hashes the exact bytes read, and pins device/inode, size, and modification
/// metadata. Later path swaps and same-size in-place overwrites cannot change
/// what is uploaded because preparation never reopens the source path.
#[derive(Clone, PartialEq, Eq)]
pub struct PinnedMediaAttachment {
    canonical_path: PathBuf,
    bytes: Vec<u8>,
    sha256_hex: String,
    metadata: PinnedFileMetadata,
}

impl fmt::Debug for PinnedMediaAttachment {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PinnedMediaAttachment")
            .field("file_name", &self.canonical_path.file_name())
            .field("sha256_hex", &self.sha256_hex)
            .field("metadata", &self.metadata)
            .field("size_bytes", &self.bytes.len())
            .finish()
    }
}

impl PinnedMediaAttachment {
    /// Canonical path used for policy checks and attachment naming.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.canonical_path
    }

    /// Verified payload size in bytes.
    #[must_use]
    pub const fn size_bytes(&self) -> u64 {
        self.metadata.size_bytes
    }

    /// Verifying device id of the pinned descriptor (Unix only).
    #[cfg(unix)]
    #[must_use]
    pub const fn device_id(&self) -> u64 {
        self.metadata.dev
    }

    /// Verifying inode number of the pinned descriptor (Unix only).
    #[cfg(unix)]
    #[must_use]
    pub const fn inode(&self) -> u64 {
        self.metadata.ino
    }

    /// Modification time observed while pinning the verified bytes.
    #[must_use]
    pub const fn modified(&self) -> std::time::SystemTime {
        self.metadata.modified
    }

    /// Exact immutable bytes read from the verified descriptor.
    #[must_use]
    pub fn read_pinned_bytes(&self) -> &[u8] {
        self.bytes()
    }

    /// Exact immutable bytes retained after path validation.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Pinned attachment filename without accessing its former path.
    #[must_use]
    pub fn file_name(&self) -> Option<&str> {
        self.canonical_path
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
    }

    /// Verify that the retained bytes still match their pinned digest.
    #[must_use]
    pub fn verify_digest(&self) -> bool {
        hex::encode(Sha256::digest(self.bytes())) == self.sha256_hex
    }

    /// Lowercase SHA-256 digest of the exact pinned bytes.
    #[must_use]
    pub fn sha256_hex(&self) -> &str {
        &self.sha256_hex
    }

    /// Consume this pin and prepare an upload without reopening its source path.
    pub fn into_prepared_upload(
        self,
        policy: &OutboundSafetyPolicy,
        secrets: &SecretScope,
        max_bytes: usize,
    ) -> HermesResult<PreparedOutboundUpload> {
        prepare_outbound_upload_from_pinned(self, policy, secrets, max_bytes)
    }
}

/// Reject every filesystem error without disclosing canonical host paths.
fn pinned_media_open_error() -> HermesError {
    HermesError::Security("pinned media attachment could not be opened safely".to_owned())
}

/// Re-apply the active policy to a pinned canonical path before using its bytes.
fn validate_pinned_path_policy(
    canonical_path: &Path,
    policy: &OutboundSafetyPolicy,
) -> HermesResult<()> {
    let read_path = policy
        .check_read_path(canonical_path)
        .map_err(|_| pinned_media_open_error())?;
    let outbound_path = policy
        .check_outbound_upload(&read_path)
        .map_err(|_| pinned_media_open_error())?;
    if outbound_path != canonical_path {
        return Err(pinned_media_open_error());
    }
    Ok(())
}

/// Locate an absolute attachment below the canonical form of `trusted_root`.
///
/// `trusted_root` may spell the canonical root differently: through a directory that the
/// operating system links elsewhere, such as `/var` on macOS, or with a short name on
/// Windows. Any other symlink on the way to the root is refused.
fn relative_to_pinned_root<'a>(
    path: &'a Path,
    trusted_root: &Path,
    canonical_root: &Path,
) -> HermesResult<&'a Path> {
    if let Ok(relative) = path.strip_prefix(canonical_root) {
        return Ok(relative);
    }
    let relative = path.strip_prefix(trusted_root).map_err(|_| {
        HermesError::Security("pinned media attachment escaped the trusted root".to_owned())
    })?;
    let (mut current, tail) = hermes_core::paths::split_trusted_os_prefix(trusted_root);
    for component in tail.components() {
        current.push(component);
        let metadata =
            std::fs::symlink_metadata(&current).map_err(|_| pinned_media_open_error())?;
        if metadata.file_type().is_symlink() {
            return Err(HermesError::Security(
                "refusing a symlink in the pinned media root".to_owned(),
            ));
        }
    }
    Ok(relative)
}

/// Validate every relative component before the descriptor-relative open.
fn verify_pinned_components(root: &Path, relative: &Path) -> HermesResult<()> {
    if relative.as_os_str().is_empty() {
        return Err(HermesError::Security(
            "pinned media attachment must name a file".to_owned(),
        ));
    }
    let mut current = root.to_path_buf();
    let components: Vec<std::path::Component<'_>> = relative
        .components()
        .filter(|component| !matches!(component, std::path::Component::CurDir))
        .collect();
    if components.is_empty() {
        return Err(HermesError::Security(
            "pinned media attachment must name a file".to_owned(),
        ));
    }
    for (index, component) in components.iter().enumerate() {
        let std::path::Component::Normal(part) = component else {
            return Err(HermesError::Security(
                "pinned media path must not traverse or reset the root".to_owned(),
            ));
        };
        current.push(part);
        let metadata =
            std::fs::symlink_metadata(&current).map_err(|_| pinned_media_open_error())?;
        if metadata.file_type().is_symlink() {
            return Err(HermesError::Security(
                "refusing a symlink in the pinned media path".to_owned(),
            ));
        }
        let is_last = index.saturating_add(1) == components.len();
        if (!is_last && !metadata.is_dir()) || (is_last && !metadata.is_file()) {
            return Err(HermesError::Security(
                "pinned media path must traverse directories and end at a regular file".to_owned(),
            ));
        }
    }
    Ok(())
}

/// Compare a no-follow path's identity with the descriptor actually opened.
fn verify_opened_media_identity(
    descriptor: &std::fs::Metadata,
    path: &std::fs::Metadata,
) -> HermesResult<()> {
    if !descriptor.is_file() || !path.is_file() || path.file_type().is_symlink() {
        return Err(pinned_media_open_error());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if (descriptor.dev(), descriptor.ino()) != (path.dev(), path.ino()) {
            return Err(pinned_media_open_error());
        }
    }
    Ok(())
}

/// Validate one staged attachment and retain the exact verified bytes.
///
/// This compatibility entry point applies a root-scoped outbound policy. Use
/// [`validate_pinned_media_copy_with_policy`] to retain a guard's full policy.
pub fn validate_pinned_media_copy(
    path: &Path,
    trusted_root: &Path,
    max_bytes: usize,
) -> HermesResult<PinnedMediaAttachment> {
    let outbound_policy =
        OutboundSafetyPolicy::new([trusted_root.to_path_buf()], std::iter::empty::<PathBuf>());
    validate_pinned_media_copy_with_policy(path, trusted_root, &outbound_policy, max_bytes)
}

/// Validate and open one staged attachment beneath `trusted_root`.
///
/// Both path checks and the descriptor-relative open finish before any byte is
/// read. The returned attachment is the only input needed by later preparation.
pub fn validate_pinned_media_copy_with_policy(
    path: &Path,
    trusted_root: &Path,
    outbound_policy: &OutboundSafetyPolicy,
    max_bytes: usize,
) -> HermesResult<PinnedMediaAttachment> {
    if max_bytes == 0 {
        return Err(HermesError::Validation(
            "pinned media size limit must be greater than zero".to_owned(),
        ));
    }
    if max_bytes > MAX_OUTBOUND_UPLOAD_BYTES {
        return Err(HermesError::Validation(format!(
            "pinned media size limit exceeds the {MAX_OUTBOUND_UPLOAD_BYTES}-byte cap"
        )));
    }
    if path
        .components()
        .any(|component| matches!(component, std::path::Component::ParentDir))
    {
        return Err(HermesError::Security(
            "refusing parent traversal in a pinned media path".to_owned(),
        ));
    }
    let policy = hermes_security::PathPolicy::new(trusted_root)
        .map_err(|_| HermesError::Security("pinned media root could not be resolved".to_owned()))?;
    let relative = if path.is_absolute() {
        relative_to_pinned_root(path, trusted_root, policy.root())?
    } else {
        path
    };
    verify_pinned_components(policy.root(), relative)?;
    let candidate = if path.is_absolute() {
        path.to_path_buf()
    } else {
        policy.root().join(relative)
    };
    let read_path = outbound_policy
        .check_read_path(&candidate)
        .map_err(|_| pinned_media_open_error())?;
    let outbound_path = outbound_policy
        .check_outbound_upload(&read_path)
        .map_err(|_| pinned_media_open_error())?;
    let resolved_read = outbound_policy
        .check_read_path(&outbound_path)
        .map_err(|_| pinned_media_open_error())?;
    let canonical_outbound = outbound_policy
        .check_outbound_upload(&outbound_path)
        .map_err(|_| pinned_media_open_error())?;
    if resolved_read != outbound_path || canonical_outbound != outbound_path {
        return Err(pinned_media_open_error());
    }
    let (file, canonical_path) = policy
        .open_read_resolved(relative)
        .map_err(|_| pinned_media_open_error())?;
    if canonical_path != outbound_path {
        return Err(pinned_media_open_error());
    }
    read_verified_pinned_bytes(&file, canonical_path, max_bytes)
}

/// Read through the verified descriptor and pin bytes, digest, and version.
fn read_verified_pinned_bytes(
    file: &std::fs::File,
    canonical_path: PathBuf,
    max_bytes: usize,
) -> HermesResult<PinnedMediaAttachment> {
    use std::io::Read as _;

    let descriptor_metadata = file.metadata().map_err(|_| pinned_media_open_error())?;
    let path_metadata =
        std::fs::symlink_metadata(&canonical_path).map_err(|_| pinned_media_open_error())?;
    verify_opened_media_identity(&descriptor_metadata, &path_metadata)?;
    let before = PinnedFileMetadata::capture(&descriptor_metadata)?;
    let limit = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    if before.size_bytes == 0 {
        return Err(HermesError::Validation(
            "pinned media attachment must not be empty".to_owned(),
        ));
    }
    if before.size_bytes > limit {
        return Err(HermesError::Validation(format!(
            "pinned media attachment exceeds the {max_bytes}-byte limit"
        )));
    }
    let mut bytes = Vec::new();
    file.take(limit.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|_| pinned_media_open_error())?;
    if bytes.len() > max_bytes {
        return Err(HermesError::Validation(format!(
            "pinned media attachment exceeds the {max_bytes}-byte limit"
        )));
    }
    let after =
        PinnedFileMetadata::capture(&file.metadata().map_err(|_| pinned_media_open_error())?)?;
    if before != after || after.size_bytes != u64::try_from(bytes.len()).unwrap_or(u64::MAX) {
        return Err(HermesError::Security(
            "pinned media attachment changed while its bytes were read".to_owned(),
        ));
    }
    let sha256_hex = hex::encode(Sha256::digest(&bytes));
    Ok(PinnedMediaAttachment {
        canonical_path,
        bytes,
        sha256_hex,
        metadata: after,
    })
}

/// Binary executable magics rejected at byte zero.
const REJECTED_BINARY_PREFIXES: [&[u8]; 11] = [
    b"\x7FELF",
    b"MZ",
    &[0xFE, 0xED, 0xFA, 0xCE],
    &[0xFE, 0xED, 0xFA, 0xCF],
    &[0xCE, 0xFA, 0xED, 0xFE],
    &[0xCF, 0xFA, 0xED, 0xFE],
    &[0xCA, 0xFE, 0xBA, 0xBE],
    &[0xBE, 0xBA, 0xFE, 0xCA],
    &[0xCA, 0xFE, 0xBA, 0xBF],
    &[0xBF, 0xBA, 0xFE, 0xCA],
    &[0xBE, 0xBA, 0xFE, 0xCA],
];

/// Active markup fragments rejected case-insensitively anywhere in a payload.
const FORBIDDEN_MARKUP: [&[u8]; 6] = [
    b"<!doctype",
    b"<?xml",
    b"<!--",
    b"javascript:",
    b"vbscript:",
    b"data:text/html",
];

/// HTML tag names rejected when they open a real tag or a bare fragment.
///
/// Each name is matched after `<` only when the next byte is a tag boundary,
/// so `<baseline>` is ordinary text while `<base href=...>` is markup.
const FORBIDDEN_TAG_NAMES: &[&[u8]] = &[
    b"html",
    b"head",
    b"body",
    b"script",
    b"svg",
    b"xml",
    b"iframe",
    b"object",
    b"embed",
    b"img",
    b"math",
    b"style",
    b"link",
    b"meta",
    b"form",
    b"base",
    b"details",
    b"video",
    b"audio",
    b"source",
    b"marquee",
    b"template",
    b"noscript",
    b"applet",
    b"input",
    b"button",
    b"textarea",
    b"select",
    b"title",
];

/// Inline HTML event handlers rejected when followed by optional whitespace and `=`.
///
/// These names are unambiguous browser handlers, so they are refused even in a
/// bare fragment without a surrounding tag.
const KNOWN_HTML_EVENT_HANDLERS: &[&[u8]] = &[
    b"onabort",
    b"onafterprint",
    b"onanimationcancel",
    b"onanimationend",
    b"onanimationiteration",
    b"onanimationstart",
    b"onauxclick",
    b"onbeforecopy",
    b"onbeforecut",
    b"onbeforeinput",
    b"onbeforematch",
    b"onbeforepaste",
    b"onbeforeprint",
    b"onbeforetoggle",
    b"onbeforeunload",
    b"onblur",
    b"oncancel",
    b"oncanplay",
    b"oncanplaythrough",
    b"onchange",
    b"onclick",
    b"onclose",
    b"oncompositionend",
    b"oncompositionstart",
    b"oncompositionupdate",
    b"oncontextlost",
    b"oncontextmenu",
    b"oncontextrestored",
    b"oncopy",
    b"oncuechange",
    b"oncut",
    b"ondblclick",
    b"ondevicemotion",
    b"ondeviceorientation",
    b"ondeviceorientationabsolute",
    b"ondrag",
    b"ondragend",
    b"ondragenter",
    b"ondragleave",
    b"ondragover",
    b"ondragstart",
    b"ondrop",
    b"ondurationchange",
    b"onemptied",
    b"onended",
    b"onerror",
    b"onfocus",
    b"onfocusin",
    b"onfocusout",
    b"onformdata",
    b"onfreeze",
    b"onfullscreenchange",
    b"onfullscreenerror",
    b"ongamepadconnected",
    b"ongamepaddisconnected",
    b"ongotpointercapture",
    b"onhashchange",
    b"oninput",
    b"oninvalid",
    b"onkeydown",
    b"onkeypress",
    b"onkeyup",
    b"onlanguagechange",
    b"onload",
    b"onloadeddata",
    b"onloadedmetadata",
    b"onloadstart",
    b"onlostpointercapture",
    b"onmessage",
    b"onmessageerror",
    b"onmousedown",
    b"onmouseenter",
    b"onmouseleave",
    b"onmousemove",
    b"onmouseout",
    b"onmouseover",
    b"onmouseup",
    b"onmousewheel",
    b"onoffline",
    b"ononline",
    b"onpagehide",
    b"onpagereveal",
    b"onpageshow",
    b"onpageswap",
    b"onpaste",
    b"onpause",
    b"onplay",
    b"onplaying",
    b"onpointercancel",
    b"onpointerdown",
    b"onpointerenter",
    b"onpointerleave",
    b"onpointermove",
    b"onpointerout",
    b"onpointerover",
    b"onpointerrawupdate",
    b"onpointerup",
    b"onpopstate",
    b"onprogress",
    b"onratechange",
    b"onreadystatechange",
    b"onrejectionhandled",
    b"onreset",
    b"onresize",
    b"onresume",
    b"onscroll",
    b"onscrollend",
    b"onsecuritypolicyviolation",
    b"onseeked",
    b"onseeking",
    b"onselect",
    b"onslotchange",
    b"onstalled",
    b"onstorage",
    b"onsubmit",
    b"onsuspend",
    b"ontimeupdate",
    b"ontoggle",
    b"ontouchcancel",
    b"ontouchend",
    b"ontouchmove",
    b"ontouchstart",
    b"ontransitioncancel",
    b"ontransitionend",
    b"ontransitionrun",
    b"ontransitionstart",
    b"onunhandledrejection",
    b"onunload",
    b"onvisibilitychange",
    b"onvolumechange",
    b"onwaiting",
    b"onwebkitanimationend",
    b"onwebkitanimationiteration",
    b"onwebkitanimationstart",
    b"onwebkittransitionend",
    b"onwheel",
];

/// Filename extensions that can be opened as active web or script content.
const ACTIVE_SCRIPT_EXTENSIONS: [&str; 31] = [
    "html", "htm", "xhtml", "svg", "xml", "js", "mjs", "cjs", "sh", "bash", "zsh", "ps1", "bat",
    "cmd", "exe", "dll", "so", "dylib", "py", "vbs", "hta", "wsf", "shtml", "mht", "mhtml", "jar",
    "msi", "scr", "php", "jsp", "aspx",
];

/// Media class carried by one Telegram Bot API upload call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TelegramMediaKind {
    /// A PNG, JPEG, GIF, or WebP image sent with `sendPhoto`.
    Photo,
    /// An MP3, WAV, FLAC, M4A, or non-Opus Ogg payload sent with `sendAudio`.
    Audio,
    /// An Opus voice note sent with `sendVoice`.
    Voice,
    /// A PDF, plain-text, or otherwise safe payload sent with `sendDocument`.
    Document,
}

impl TelegramMediaKind {
    /// Return the Bot API method that carries this media kind.
    pub fn telegram_method(self) -> &'static str {
        match self {
            Self::Photo => "sendPhoto",
            Self::Audio => "sendAudio",
            Self::Voice => "sendVoice",
            Self::Document => "sendDocument",
        }
    }

    /// Return the Bot API form field that carries this media kind.
    pub fn telegram_field(self) -> &'static str {
        match self {
            Self::Photo => "photo",
            Self::Audio => "audio",
            Self::Voice => "voice",
            Self::Document => "document",
        }
    }
}

/// Verified outbound upload ready for multipart encoding.
///
/// Every field is private: the only constructor is
/// [`prepare_telegram_outbound_upload`], which requires a clean
/// [`OutboundUploadScanner`] scan.
pub struct PreparedOutboundUpload {
    canonical_path: PathBuf,
    filename: String,
    kind: TelegramMediaKind,
    mime_type: &'static str,
    sha256_hex: String,
    bytes: Vec<u8>,
}

impl PreparedOutboundUpload {
    /// Canonical path whose identity and content were verified.
    pub fn canonical_path(&self) -> &Path {
        &self.canonical_path
    }

    /// Sanitized attachment filename used in the multipart header.
    pub fn filename(&self) -> &str {
        &self.filename
    }

    /// Classified media kind of the verified payload.
    pub fn kind(&self) -> TelegramMediaKind {
        self.kind
    }

    /// Canonical MIME type of the verified payload.
    pub fn mime_type(&self) -> &'static str {
        self.mime_type
    }

    /// Lowercase hexadecimal SHA-256 digest of the verified payload.
    pub fn sha256_hex(&self) -> &str {
        &self.sha256_hex
    }

    /// Exact bytes that passed outbound scanning.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

impl fmt::Debug for PreparedOutboundUpload {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreparedOutboundUpload")
            .field("canonical_path", &self.canonical_path)
            .field("filename", &self.filename)
            .field("kind", &self.kind)
            .field("mime_type", &self.mime_type)
            .field("sha256_hex", &self.sha256_hex)
            .field("size_bytes", &self.bytes.len())
            .finish()
    }
}

/// Outbound media guard shared by every local-attachment delivery path.
///
/// The policy carries the authoritative workspace, home, and Hermes roots. The
/// secret scopes are re-applied to every scanned payload so a copied credential
/// cannot ride along inside an otherwise valid image or archive. Two scopes can
/// be held side by side so profile `.env` values and gateway platform
/// credentials are both enforced over the same bytes without copying either
/// store into a combined map.
#[derive(Debug, Clone)]
pub struct OutboundMediaGuard {
    policy: OutboundSafetyPolicy,
    secrets: Arc<SecretScope>,
    additional_secrets: Option<Arc<SecretScope>>,
    max_bytes: usize,
}

impl OutboundMediaGuard {
    /// Bundle a validated policy with the scopes it re-checks.
    ///
    /// `secrets` is required: there is no implicit empty production scope. A
    /// second, independent scope can be supplied for gateway credentials.
    #[must_use]
    pub fn new(
        policy: OutboundSafetyPolicy,
        secrets: Arc<SecretScope>,
        additional_secrets: Option<Arc<SecretScope>>,
    ) -> Self {
        Self {
            policy,
            secrets,
            additional_secrets,
            max_bytes: DEFAULT_OUTBOUND_MEDIA_MAX_BYTES,
        }
    }

    /// Replace the maximum accepted attachment size.
    #[must_use]
    pub fn with_max_bytes(mut self, max_bytes: usize) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// Borrow the outbound path and content policy.
    pub fn policy(&self) -> &OutboundSafetyPolicy {
        &self.policy
    }

    /// Borrow the primary scoped secrets re-checked for every payload.
    pub fn secrets(&self) -> &SecretScope {
        self.secrets.as_ref()
    }

    /// Borrow the optional independent secret scope re-checked for every payload.
    pub fn additional_secrets(&self) -> Option<&SecretScope> {
        self.additional_secrets.as_deref()
    }

    /// Maximum accepted attachment size in bytes.
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Verify, classify, and prepare one local file on the calling thread.
    pub fn prepare_upload(&self, path: &Path) -> HermesResult<PreparedOutboundUpload> {
        prepare_telegram_outbound_upload_scoped(
            path,
            &self.policy,
            self.secrets.as_ref(),
            self.additional_secrets.as_deref(),
            self.max_bytes,
        )
    }

    /// Prepare an existing pin with both configured secret scopes.
    pub fn prepare_pinned_upload(
        &self,
        pinned: PinnedMediaAttachment,
    ) -> HermesResult<PreparedOutboundUpload> {
        prepare_outbound_upload_from_pinned_scoped(
            pinned,
            &self.policy,
            self.secrets.as_ref(),
            self.additional_secrets.as_deref(),
            self.max_bytes,
        )
    }

    /// Verify, classify, and prepare one local file on the blocking pool.
    ///
    /// The blocking permit is acquired before submission, moved into the
    /// closure, and held for the entire read/hash/scan operation. It is dropped
    /// as soon as the blocking closure returns, before any network upload is
    /// awaited by the caller.
    pub async fn prepare_upload_async(
        &self,
        path: PathBuf,
        permits: Arc<Semaphore>,
    ) -> HermesResult<PreparedOutboundUpload> {
        let permit = permits.acquire_owned().await.map_err(|_| {
            HermesError::Security("outbound media preparation permits are closed".to_owned())
        })?;
        let policy = self.policy.clone();
        let secrets = Arc::clone(&self.secrets);
        let additional_secrets = self.additional_secrets.clone();
        let max_bytes = self.max_bytes;
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            prepare_telegram_outbound_upload_scoped(
                &path,
                &policy,
                secrets.as_ref(),
                additional_secrets.as_deref(),
                max_bytes,
            )
        })
        .await
        .map_err(|error| {
            HermesError::Security(format!("outbound media preparation task failed: {error}"))
        })?
    }
}

/// Build the outbound media guard for one authoritative file context.
///
/// The caller must supply the authoritative secret scope; there is no silent
/// empty-scope fallback in production. The workspace root is treated as an
/// operator home so credential directories such as `.ssh` cannot hide inside
/// it. Hermes roots include the workspace-local `.hermes` tree, the
/// authoritative profile home, its base root when nested under `profiles/`, and
/// every direct sibling profile. Discovery fails closed on any unreadable
/// entry, dangling `profiles` symlink, or more than
/// `MAX_DISCOVERED_HERMES_PROFILES` entries.
pub fn outbound_media_guard_for(
    workspace_root: &Path,
    hermes_home: Option<&HermesHome>,
    secrets: Arc<SecretScope>,
    additional_secrets: Option<Arc<SecretScope>>,
) -> HermesResult<OutboundMediaGuard> {
    let mut homes = vec![workspace_root.to_path_buf()];
    if let Some(home) = std::env::var_os("HOME").filter(|value| !value.is_empty()) {
        homes.push(PathBuf::from(home));
    }
    let mut hermes_roots = Vec::new();
    push_unique_root(&mut hermes_roots, workspace_root.join(".hermes"));
    if let Some(home) = hermes_home {
        push_unique_root(&mut hermes_roots, home.root().to_path_buf());
        if let Some(base) = parent_hermes_base_root(home.root()) {
            push_unique_root(&mut hermes_roots, base);
        }
    }
    let discovery_roots = hermes_roots.clone();
    for discovery_root in discovery_roots {
        for profile in discover_direct_profiles(&discovery_root)? {
            push_unique_root(&mut hermes_roots, profile);
        }
    }
    Ok(OutboundMediaGuard::new(
        OutboundSafetyPolicy::new(homes, hermes_roots),
        secrets,
        additional_secrets,
    ))
}

fn push_unique_root(roots: &mut Vec<PathBuf>, candidate: PathBuf) {
    if !roots.iter().any(|root| root == &candidate) {
        roots.push(candidate);
    }
}

/// Return the base Hermes home for a named profile root `<base>/profiles/<name>`.
fn parent_hermes_base_root(path: &Path) -> Option<PathBuf> {
    let profiles_dir = path.parent()?;
    if profiles_dir.file_name() == Some(std::ffi::OsStr::new("profiles")) {
        profiles_dir.parent().map(Path::to_path_buf)
    } else {
        None
    }
}

/// Discover direct sibling profiles beneath one Hermes root, failing closed.
fn discover_direct_profiles(root: &Path) -> HermesResult<Vec<PathBuf>> {
    let profiles_dir = root.join("profiles");
    let entries = match std::fs::read_dir(&profiles_dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            match std::fs::symlink_metadata(&profiles_dir) {
                Err(metadata_error) if metadata_error.kind() == std::io::ErrorKind::NotFound => {
                    return Ok(Vec::new());
                }
                Ok(_) | Err(_) => {
                    return Err(HermesError::Security(
                        "sibling profile discovery could not be completed".to_owned(),
                    ));
                }
            }
        }
        Err(_) => {
            return Err(HermesError::Security(
                "sibling profile discovery could not be completed".to_owned(),
            ));
        }
    };
    let mut profiles = vec![profiles_dir];
    let mut count = 0_usize;
    for entry in entries {
        let entry = entry.map_err(|_| {
            HermesError::Security("sibling profile discovery could not be completed".to_owned())
        })?;
        count = count.saturating_add(1);
        if count > MAX_DISCOVERED_HERMES_PROFILES {
            return Err(HermesError::Security(
                "sibling profile discovery exceeded its entry budget".to_owned(),
            ));
        }
        profiles.push(entry.path());
    }
    Ok(profiles)
}

/// Verify, classify, and prepare one local file for a media upload.
///
/// The file is validated by [`OutboundUploadScanner`], so credential stores,
/// sensitive home directories, protected filenames, private-key material,
/// scoped secrets, and payloads above `max_bytes` are refused before any byte
/// is retained. A zero limit, an empty file, and a refused scan all fail
/// closed.
pub fn prepare_telegram_outbound_upload(
    path: &Path,
    policy: &OutboundSafetyPolicy,
    secrets: &SecretScope,
    max_bytes: usize,
) -> HermesResult<PreparedOutboundUpload> {
    prepare_telegram_outbound_upload_scoped(path, policy, secrets, None, max_bytes)
}

/// Prepare one already-pinned attachment without reopening its source path.
///
/// The pinned canonical path is checked again against both the read and
/// outbound policy rules, then the exact bytes and digest established by
/// [`validate_pinned_media_copy`] are checked locally, scanned against the
/// supplied secret scope, and classified before they can be encoded for
/// transport.
pub fn prepare_outbound_upload_from_pinned(
    pinned: PinnedMediaAttachment,
    policy: &OutboundSafetyPolicy,
    secrets: &SecretScope,
    max_bytes: usize,
) -> HermesResult<PreparedOutboundUpload> {
    prepare_outbound_upload_from_pinned_scoped(pinned, policy, secrets, None, max_bytes)
}

/// Prepare pinned bytes with an additional independent secret scope.
fn prepare_outbound_upload_from_pinned_scoped(
    pinned: PinnedMediaAttachment,
    policy: &OutboundSafetyPolicy,
    secrets: &SecretScope,
    additional_secrets: Option<&SecretScope>,
    max_bytes: usize,
) -> HermesResult<PreparedOutboundUpload> {
    if max_bytes == 0 || max_bytes > MAX_OUTBOUND_UPLOAD_BYTES {
        return Err(HermesError::Validation(
            "pinned media preparation size limit is outside the supported range".to_owned(),
        ));
    }
    if !pinned.verify_digest() {
        return Err(HermesError::Security(
            "pinned media attachment failed its digest check".to_owned(),
        ));
    }
    if pinned.bytes().len() > max_bytes {
        return Err(upload_scan_error(UploadScanOutcome::FileTooLarge {
            max_bytes,
        }));
    }
    validate_pinned_path_policy(&pinned.canonical_path, policy)?;
    let scanner = OutboundUploadScanner::with_max_bytes(policy, Some(secrets), max_bytes)?;
    if let Err(rule) = scanner.scan_bytes(pinned.bytes()) {
        return Err(if rule == "payload_too_large" {
            upload_scan_error(UploadScanOutcome::FileTooLarge { max_bytes })
        } else {
            upload_scan_error(UploadScanOutcome::BlockedSecretContent { rule })
        });
    }
    let PinnedMediaAttachment {
        canonical_path,
        bytes,
        sha256_hex,
        ..
    } = pinned;
    build_prepared_upload(
        &scanner,
        additional_secrets,
        canonical_path,
        bytes,
        sha256_hex,
    )
}

/// Verify, classify, and prepare one local file against two independent scopes.
fn prepare_telegram_outbound_upload_scoped(
    path: &Path,
    policy: &OutboundSafetyPolicy,
    secrets: &SecretScope,
    additional_secrets: Option<&SecretScope>,
    max_bytes: usize,
) -> HermesResult<PreparedOutboundUpload> {
    let trusted_root = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let pinned = validate_pinned_media_copy_with_policy(path, trusted_root, policy, max_bytes)?;
    prepare_outbound_upload_from_pinned_scoped(
        pinned,
        policy,
        secrets,
        additional_secrets,
        max_bytes,
    )
}

/// Apply remaining scopes and classify an already scanned byte string.
fn build_prepared_upload(
    scanner: &OutboundUploadScanner<'_>,
    additional_secrets: Option<&SecretScope>,
    canonical_path: PathBuf,
    bytes: Vec<u8>,
    sha256_hex: String,
) -> HermesResult<PreparedOutboundUpload> {
    if let Some(additional) = additional_secrets
        && let Err(rule) = scanner.scan_bytes_with_scope(&bytes, Some(additional))
    {
        return Err(upload_scan_error(UploadScanOutcome::BlockedSecretContent {
            rule,
        }));
    }
    let raw_name = canonical_path.file_name().and_then(std::ffi::OsStr::to_str);
    let filename = sanitize_upload_filename(raw_name);
    if has_active_script_extension(Some(filename.as_str())) {
        return Err(HermesError::Security(
            "outbound media attachment has an active script or markup filename".to_owned(),
        ));
    }
    let (kind, mime_type) = classify_telegram_media_with_filename(&bytes, raw_name)?;
    Ok(PreparedOutboundUpload {
        canonical_path,
        filename,
        kind,
        mime_type,
        sha256_hex,
        bytes,
    })
}

/// Convert a refused scan into a neutral, path-redacted error.
#[allow(clippy::needless_pass_by_value)]
fn upload_scan_error(outcome: UploadScanOutcome) -> HermesError {
    match outcome {
        UploadScanOutcome::BlockedPath(denial) => {
            HermesError::Security(format!("outbound media attachment refused: {denial}"))
        }
        UploadScanOutcome::BlockedSecretContent { .. } => HermesError::Security(
            "outbound media attachment contains credential-shaped content".to_owned(),
        ),
        UploadScanOutcome::FileTooLarge { max_bytes } => HermesError::Validation(format!(
            "outbound media attachment exceeds the {max_bytes}-byte limit"
        )),
        UploadScanOutcome::Clean { .. } => {
            HermesError::Security("outbound media attachment could not be verified".to_owned())
        }
    }
}

/// Classify verified bytes into a Telegram media kind and canonical MIME type.
///
/// Executable, script, active-markup, and event-handler payloads are refused
/// after an optional UTF-8 BOM and leading ASCII whitespace are stripped.
/// Unrecognized binary payloads fail closed instead of being uploaded as opaque
/// `application/octet-stream` documents. Only verified images, audio
/// containers, PDFs, ZIP archives, and safe plain UTF-8 text are accepted.
pub fn classify_telegram_media(bytes: &[u8]) -> HermesResult<(TelegramMediaKind, &'static str)> {
    classify_telegram_media_with_filename(bytes, None)
}

/// Classify verified bytes, refusing active raw or sanitized filename extensions before sniffing.
pub fn classify_telegram_media_with_filename(
    bytes: &[u8],
    file_name: Option<&str>,
) -> HermesResult<(TelegramMediaKind, &'static str)> {
    if bytes.is_empty() {
        return Err(HermesError::Validation(
            "outbound media attachment must not be empty".to_owned(),
        ));
    }
    let sanitized_file_name = sanitize_upload_filename(file_name);
    if has_active_script_extension(file_name)
        || has_active_script_extension(Some(sanitized_file_name.as_str()))
    {
        return Err(HermesError::Security(
            "outbound media attachment has an active script or markup filename".to_owned(),
        ));
    }

    let trimmed = trim_leading_bom_and_whitespace(bytes);
    if REJECTED_BINARY_PREFIXES
        .iter()
        .any(|prefix| bytes.starts_with(prefix))
    {
        return Err(HermesError::Security(
            "outbound media attachment looks like an executable".to_owned(),
        ));
    }
    if trimmed.starts_with(b"#!") {
        return Err(HermesError::Security(
            "outbound media attachment looks like a script".to_owned(),
        ));
    }
    if FORBIDDEN_MARKUP
        .iter()
        .any(|markup| contains_ascii_ignore_case(trimmed, markup))
        || contains_forbidden_tag(trimmed)
        || contains_html_event_handler(trimmed)
        || contains_encoded_active_scheme(trimmed)
    {
        return Err(HermesError::Security(
            "outbound media attachment contains active HTML, SVG, or XML content".to_owned(),
        ));
    }

    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Ok((TelegramMediaKind::Photo, "image/png"));
    }
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Ok((TelegramMediaKind::Photo, "image/jpeg"));
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return Ok((TelegramMediaKind::Photo, "image/gif"));
    }
    if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
        return Ok((TelegramMediaKind::Photo, "image/webp"));
    }
    if bytes.starts_with(b"OggS") {
        return if is_opus_ogg(bytes) {
            Ok((TelegramMediaKind::Voice, "audio/ogg"))
        } else {
            Ok((TelegramMediaKind::Audio, "audio/ogg"))
        };
    }
    if bytes.starts_with(b"ID3") || is_mpeg_audio_frame(bytes) {
        return Ok((TelegramMediaKind::Audio, "audio/mpeg"));
    }
    if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WAVE" {
        return Ok((TelegramMediaKind::Audio, "audio/wav"));
    }
    if bytes.starts_with(b"fLaC") {
        return Ok((TelegramMediaKind::Audio, "audio/flac"));
    }
    if is_iso_audio_container(bytes) {
        return Ok((TelegramMediaKind::Audio, "audio/mp4"));
    }
    if bytes.starts_with(b"%PDF-") {
        return Ok((TelegramMediaKind::Document, "application/pdf"));
    }
    if bytes.starts_with(b"PK\x03\x04") {
        return Ok((TelegramMediaKind::Document, "application/zip"));
    }
    if !bytes.contains(&0) && std::str::from_utf8(bytes).is_ok() {
        return Ok((TelegramMediaKind::Document, "text/plain"));
    }
    Err(HermesError::Security(
        "outbound media attachment does not match an allowed media format".to_owned(),
    ))
}

/// Strip one optional UTF-8 BOM and leading ASCII whitespace.
fn trim_leading_bom_and_whitespace(bytes: &[u8]) -> &[u8] {
    let bytes = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
    let mut start = 0_usize;
    while let Some(byte) = bytes.get(start) {
        if matches!(*byte, b' ' | b'\t' | b'\r' | b'\n' | 0x0B | 0x0C) {
            start = start.saturating_add(1);
        } else {
            break;
        }
    }
    &bytes[start..]
}

/// Whether any forbidden tag name opens a real HTML tag.
fn contains_forbidden_tag(bytes: &[u8]) -> bool {
    FORBIDDEN_TAG_NAMES
        .iter()
        .any(|name| contains_forbidden_tag_name(bytes, name))
}

/// Whether `<name` opens a tag instead of an inert Rust generic type argument.
fn contains_forbidden_tag_name(bytes: &[u8], name: &[u8]) -> bool {
    if name.is_empty() {
        return false;
    }
    let open_len = name.len().saturating_add(1);
    if bytes.len() < open_len {
        return false;
    }
    for start in 0..=bytes.len().saturating_sub(open_len) {
        let Some(candidate) = bytes.get(start..start.saturating_add(open_len)) else {
            continue;
        };
        let Some(tag) = candidate.get(1..) else {
            continue;
        };
        if candidate.first() != Some(&b'<') || !tag.eq_ignore_ascii_case(name) {
            continue;
        }
        let after_name = start.saturating_add(open_len);
        if !is_html_tag_boundary(bytes.get(after_name).copied()) {
            continue;
        }
        if is_inert_rust_generic_argument(bytes, start, after_name, name) {
            continue;
        }
        return true;
    }
    false
}

/// Whether `byte` terminates an HTML tag name.
fn is_html_tag_boundary(byte: Option<u8>) -> bool {
    match byte {
        None => true,
        Some(byte) => matches!(
            byte,
            b' ' | b'\t' | b'\r' | b'\n' | 0x0B | 0x0C | b'>' | b'/'
        ),
    }
}

/// Whether `<Base>` or `<Input>` is a Rust generic argument rather than a tag.
///
/// The exemption is limited to the two attribute-less void elements that cannot
/// run code with zero attributes. It also requires UpperCamelCase spelling, an
/// identifier byte immediately before `<`, and an immediate `>` after the name,
/// so any attribute or content turns the fragment back into rejected markup.
fn is_inert_rust_generic_argument(
    bytes: &[u8],
    open: usize,
    after_name: usize,
    name: &[u8],
) -> bool {
    if !name.eq_ignore_ascii_case(b"base") && !name.eq_ignore_ascii_case(b"input") {
        return false;
    }
    let Some(first) = bytes.get(open.saturating_add(1)) else {
        return false;
    };
    if !first.is_ascii_uppercase() {
        return false;
    }
    let preceded_by_identifier = open
        .checked_sub(1)
        .and_then(|index| bytes.get(index))
        .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_');
    preceded_by_identifier && bytes.get(after_name) == Some(&b'>')
}

/// HTML5 states used while scanning text, comments, and the most recent start tag.
///
/// Quoted `>` never closes a start tag, unquoted values treat `=`, `"`, and `'`
/// as ordinary bytes, comments close only at an HTML5 comment terminator or
/// abrupt empty-comment close, and bogus comments close at the first `>`
/// regardless of quotes.
#[derive(Debug, Clone, Copy, Default)]
enum HtmlTagState {
    /// Not inside markup.
    #[default]
    Outside,
    /// Reading the tag name after `<`.
    TagName,
    /// Before an attribute name, after tag whitespace or `/`.
    BeforeAttrName,
    /// Reading an attribute name.
    AttrName,
    /// After an attribute name and before `=` or the next attribute.
    AfterAttrName,
    /// After `=` and before an attribute value.
    BeforeAttrValue,
    /// Inside a double-quoted attribute value.
    AttrValueDoubleQuoted,
    /// Inside a single-quoted attribute value.
    AttrValueSingleQuoted,
    /// Inside an unquoted attribute value.
    AttrValueUnquoted,
    /// At the first byte immediately after the `<!--` delimiter.
    CommentStart,
    /// After one `-` immediately following the `<!--` delimiter.
    CommentStartDash,
    /// Inside a comment after `<!--`.
    Comment,
    /// After one `-` inside a comment.
    CommentDash,
    /// After two consecutive `-` bytes inside a comment.
    CommentDashDash,
    /// After `--!` inside a comment.
    CommentDashDashBang,
    /// Inside a declaration or processing instruction that ends at the first `>`.
    BogusComment,
}

/// HTML markup state for the most recent start tag or comment.
#[derive(Debug, Default)]
struct HtmlTagScanState {
    state: HtmlTagState,
    generic_handler: bool,
}

impl HtmlTagScanState {
    /// Advance one byte and report whether the tag closed with a generic handler.
    fn advance(&mut self, bytes: &[u8], cursor: usize, starts_tag: bool) -> bool {
        let Some(byte) = bytes.get(cursor).copied() else {
            return false;
        };
        match self.state {
            HtmlTagState::Outside => {
                if byte == b'<' && starts_tag {
                    let bogus_comment = bytes
                        .get(cursor.saturating_add(1))
                        .is_some_and(|next| matches!(*next, b'!' | b'?'));
                    self.state = if bogus_comment {
                        HtmlTagState::BogusComment
                    } else {
                        HtmlTagState::TagName
                    };
                    self.generic_handler = false;
                }
            }
            HtmlTagState::TagName => {
                if is_html_attribute_whitespace(byte) || byte == b'/' {
                    self.state = HtmlTagState::BeforeAttrName;
                } else if byte == b'>' {
                    return self.close_tag();
                }
            }
            HtmlTagState::BeforeAttrName => {
                if byte == b'>' {
                    return self.close_tag();
                }
                if !is_html_attribute_whitespace(byte) && byte != b'/' {
                    self.state = HtmlTagState::AttrName;
                    self.check_generic_handler(bytes, cursor);
                }
            }
            HtmlTagState::AttrName => {
                if is_html_attribute_whitespace(byte) {
                    self.state = HtmlTagState::AfterAttrName;
                } else if byte == b'=' {
                    self.state = HtmlTagState::BeforeAttrValue;
                } else if byte == b'/' {
                    self.state = HtmlTagState::BeforeAttrName;
                } else if byte == b'>' {
                    return self.close_tag();
                }
            }
            HtmlTagState::AfterAttrName => {
                if byte == b'=' {
                    self.state = HtmlTagState::BeforeAttrValue;
                } else if byte == b'/' {
                    self.state = HtmlTagState::BeforeAttrName;
                } else if byte == b'>' {
                    return self.close_tag();
                } else if !is_html_attribute_whitespace(byte) {
                    self.state = HtmlTagState::AttrName;
                    self.check_generic_handler(bytes, cursor);
                }
            }
            HtmlTagState::BeforeAttrValue => {
                if byte == b'"' {
                    self.state = HtmlTagState::AttrValueDoubleQuoted;
                } else if byte == b'\'' {
                    self.state = HtmlTagState::AttrValueSingleQuoted;
                } else if byte == b'>' {
                    return self.close_tag();
                } else if !is_html_attribute_whitespace(byte) {
                    self.state = HtmlTagState::AttrValueUnquoted;
                }
            }
            HtmlTagState::AttrValueDoubleQuoted => {
                if byte == b'"' {
                    self.state = HtmlTagState::BeforeAttrName;
                }
            }
            HtmlTagState::AttrValueSingleQuoted => {
                if byte == b'\'' {
                    self.state = HtmlTagState::BeforeAttrName;
                }
            }
            HtmlTagState::AttrValueUnquoted => {
                if byte == b'>' {
                    return self.close_tag();
                }
                if is_html_attribute_whitespace(byte) {
                    self.state = HtmlTagState::BeforeAttrName;
                }
            }
            HtmlTagState::CommentStart
            | HtmlTagState::CommentStartDash
            | HtmlTagState::Comment
            | HtmlTagState::CommentDash
            | HtmlTagState::CommentDashDash
            | HtmlTagState::CommentDashDashBang => self.advance_comment(byte),
            HtmlTagState::BogusComment => {
                if byte == b'>' {
                    self.close_comment();
                }
            }
        }
        false
    }

    /// Advance a normal comment without interpreting quotes as tag state.
    fn advance_comment(&mut self, byte: u8) {
        match self.state {
            HtmlTagState::CommentStart => match byte {
                b'>' => self.close_comment(),
                b'-' => self.state = HtmlTagState::CommentStartDash,
                _ => self.state = HtmlTagState::Comment,
            },
            HtmlTagState::CommentStartDash => match byte {
                b'>' => self.close_comment(),
                b'-' => self.state = HtmlTagState::CommentDashDash,
                _ => self.state = HtmlTagState::Comment,
            },
            HtmlTagState::Comment => {
                if byte == b'-' {
                    self.state = HtmlTagState::CommentDash;
                }
            }
            HtmlTagState::CommentDash => {
                self.state = if byte == b'-' {
                    HtmlTagState::CommentDashDash
                } else {
                    HtmlTagState::Comment
                };
            }
            HtmlTagState::CommentDashDash => match byte {
                b'>' => self.close_comment(),
                b'!' => self.state = HtmlTagState::CommentDashDashBang,
                b'-' => {}
                _ => self.state = HtmlTagState::Comment,
            },
            HtmlTagState::CommentDashDashBang => match byte {
                b'>' => self.close_comment(),
                b'-' => self.state = HtmlTagState::CommentDash,
                _ => self.state = HtmlTagState::Comment,
            },
            _ => {}
        }
    }

    /// Enter a normal comment immediately after its `<!--` delimiter.
    fn start_comment(&mut self) {
        self.state = HtmlTagState::CommentStart;
        self.generic_handler = false;
    }

    /// Return to text after a normal or bogus comment.
    fn close_comment(&mut self) {
        self.state = HtmlTagState::Outside;
        self.generic_handler = false;
    }

    /// Close the tag and report whether a generic handler was recorded for it.
    fn close_tag(&mut self) -> bool {
        self.state = HtmlTagState::Outside;
        std::mem::take(&mut self.generic_handler)
    }

    /// Record a generic handler that starts at the first byte of an attribute name.
    fn check_generic_handler(&mut self, bytes: &[u8], cursor: usize) {
        if event_handler_name_at(bytes, cursor).is_some() {
            self.generic_handler = true;
        }
    }
}

/// Whether `byte` is HTML5 ASCII whitespace between tag attributes.
fn is_html_attribute_whitespace(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r' | 0x0C)
}

/// Whether any inline HTML event handler is followed by optional whitespace and `=`.
///
/// The scan follows the WHATWG HTML5 tag-attribute states, so a `>` inside a
/// quoted value never ends the tag, `=` and quotes inside an unquoted value are
/// ordinary bytes, and a quote after an unquoted value does not open a new
/// quoted value. Normal comments end only at `-->`, `--!>`, or an abrupt
/// HTML5 empty-comment close (`<!-->`, `<!--->`), while bogus comments end at
/// the first `>`, with quotes inert in both. A generic `on...=`
/// handler is rejected only when it begins an attribute name in an open tag
/// that later closes with `>`; a start tag discarded at end of input never
/// creates an element. Known browser handlers stay rejected even in quoted or
/// unclosed input.
fn contains_html_event_handler(bytes: &[u8]) -> bool {
    let mut tag = HtmlTagScanState::default();
    let mut cursor = 0_usize;
    while let Some(byte) = bytes.get(cursor).copied() {
        if matches!(tag.state, HtmlTagState::Outside)
            && bytes
                .get(cursor..cursor.saturating_add(4))
                .is_some_and(|delimiter| delimiter == b"<!--".as_slice())
        {
            tag.start_comment();
            cursor = cursor.saturating_add(4);
            continue;
        }
        let starts_tag = byte == b'<' && starts_html_tag(bytes, cursor.saturating_add(1));
        if tag.advance(bytes, cursor, starts_tag) {
            return true;
        }
        if let Some(name) = event_handler_name_at(bytes, cursor) {
            let previous = cursor.checked_sub(1).and_then(|index| bytes.get(index));
            let known_boundary = previous
                .is_none_or(|previous| !previous.is_ascii_alphanumeric() && *previous != b'_');
            if is_known_event_handler_name(name) && known_boundary {
                return true;
            }
        }
        cursor = cursor.saturating_add(1);
    }
    false
}

/// Whether `name` is one of the unambiguous browser event handlers.
fn is_known_event_handler_name(name: &[u8]) -> bool {
    KNOWN_HTML_EVENT_HANDLERS
        .iter()
        .any(|handler| handler.eq_ignore_ascii_case(name))
}

/// Return the `on...` attribute name when followed by optional whitespace and `=`.
fn event_handler_name_at(bytes: &[u8], start: usize) -> Option<&[u8]> {
    let prefix = bytes.get(start..start.checked_add(2)?)?;
    if !prefix.eq_ignore_ascii_case(b"on") {
        return None;
    }
    let mut cursor = start.checked_add(2)?;
    let mut name_bytes = 0_usize;
    while let Some(byte) = bytes.get(cursor) {
        if !byte.is_ascii_alphabetic() || name_bytes == 32 {
            break;
        }
        name_bytes = name_bytes.saturating_add(1);
        cursor = cursor.saturating_add(1);
    }
    if name_bytes < 2 {
        return None;
    }
    let name_end = cursor;
    while bytes.get(cursor).is_some_and(u8::is_ascii_whitespace) {
        cursor = cursor.saturating_add(1);
    }
    if bytes.get(cursor) != Some(&b'=') {
        return None;
    }
    bytes.get(start..name_end)
}

/// Whether the byte after `<` starts HTML markup rather than a comparison.
fn starts_html_tag(bytes: &[u8], cursor: usize) -> bool {
    bytes
        .get(cursor)
        .is_some_and(|byte| byte.is_ascii_alphabetic() || matches!(*byte, b'/' | b'!' | b'?'))
}

/// Whether literal or encoded ASCII controls hide an active URL scheme.
fn contains_encoded_active_scheme(bytes: &[u8]) -> bool {
    const ACTIVE_URL_SCHEMES: [&[u8]; 3] = [b"javascript:", b"vbscript:", b"data:text/html"];
    let canonical = canonicalize_active_scheme_candidates(bytes);
    ACTIVE_URL_SCHEMES
        .iter()
        .any(|scheme| contains_ascii_ignore_case(canonical.as_ref(), scheme))
}

/// Placeholder kept for a decoded character reference outside ASCII.
///
/// It cannot match a byte of an ASCII URL scheme, so a non-ASCII reference keeps
/// `java&#19968;script:` from collapsing into `javascript:`.
const NON_ASCII_REFERENCE_PLACEHOLDER: u8 = 0xFF;

/// Decode character references and drop ASCII controls that URL parsers ignore.
///
/// Browsers remove ASCII tab, LF, and CR before parsing a URL and tolerate other
/// C0 controls in a scheme candidate. The pass runs for every payload, not only
/// payloads that contain `&`, so literal whitespace cannot split a scheme.
/// Non-ASCII references keep a placeholder byte instead of vanishing, so they
/// cannot rejoin the bytes around them into an active scheme.
fn canonicalize_active_scheme_candidates(bytes: &[u8]) -> Cow<'_, [u8]> {
    if !bytes
        .iter()
        .any(|byte| *byte == b'&' || byte.is_ascii_control())
    {
        return Cow::Borrowed(bytes);
    }
    let mut canonical = Vec::with_capacity(bytes.len());
    let mut cursor = 0_usize;
    while let Some(byte) = bytes.get(cursor) {
        if *byte == b'&' {
            if let Some((value, next)) = parse_html_character_reference(bytes, cursor) {
                if value > 0x7F {
                    canonical.push(NON_ASCII_REFERENCE_PLACEHOLDER);
                } else if let Ok(ascii) = u8::try_from(value)
                    && !ascii.is_ascii_control()
                {
                    canonical.push(ascii);
                }
                cursor = next;
                continue;
            }
            canonical.push(b'&');
            cursor = cursor.saturating_add(1);
            continue;
        }
        if !byte.is_ascii_control() {
            canonical.push(*byte);
        }
        cursor = cursor.saturating_add(1);
    }
    Cow::Owned(canonical)
}

/// Parse one numeric or supported named character reference.
///
/// Numeric references skip any number of leading zeroes before the significant
/// digit cap, matching HTML5's arbitrary-length references without overflow.
fn parse_html_character_reference(bytes: &[u8], start: usize) -> Option<(u32, usize)> {
    let mut cursor = start.checked_add(1)?;
    if bytes.get(cursor) == Some(&b'#') {
        cursor = cursor.checked_add(1)?;
        let radix = match bytes.get(cursor) {
            Some(byte) if matches!(*byte, b'x' | b'X') => {
                cursor = cursor.checked_add(1)?;
                16_u32
            }
            _ => 10_u32,
        };
        let significant_limit = if radix == 16 { 6_usize } else { 7_usize };
        let mut saw_zero = false;
        while bytes.get(cursor) == Some(&b'0') {
            saw_zero = true;
            cursor = cursor.checked_add(1)?;
        }
        let mut value = 0_u32;
        let mut digits = 0_usize;
        while let Some(byte) = bytes.get(cursor) {
            if *byte == b';' {
                return (digits > 0 || saw_zero).then_some((value, cursor.saturating_add(1)));
            }
            let digit = match (*byte, radix) {
                (b'0'..=b'9', 10 | 16) => u32::from((*byte).saturating_sub(b'0')),
                (b'a'..=b'f', 16) => u32::from((*byte).saturating_sub(b'a')).saturating_add(10),
                (b'A'..=b'F', 16) => u32::from((*byte).saturating_sub(b'A')).saturating_add(10),
                _ => return (digits > 0 || saw_zero).then_some((value, cursor)),
            };
            if digits >= significant_limit {
                value = u32::MAX;
            } else {
                value = value.saturating_mul(radix).saturating_add(digit);
                digits = digits.saturating_add(1);
            }
            cursor = cursor.saturating_add(1);
        }
        return (digits > 0 || saw_zero).then_some((value, cursor));
    }
    for (name, value) in [
        (b"colon".as_slice(), b':'),
        (b"tab".as_slice(), b'\t'),
        (b"newline".as_slice(), b'\n'),
    ] {
        let end = cursor.checked_add(name.len())?;
        if bytes
            .get(cursor..end)
            .is_some_and(|candidate| candidate.eq_ignore_ascii_case(name))
            && bytes.get(end) == Some(&b';')
        {
            return Some((u32::from(value), end.saturating_add(1)));
        }
    }
    None
}

/// Whether a filename carries an active web or script extension.
fn has_active_script_extension(file_name: Option<&str>) -> bool {
    let Some(file_name) = file_name else {
        return false;
    };
    let trimmed = file_name.trim_end_matches(|ch: char| ch.is_ascii_whitespace() || ch == '.');
    let Some((_, extension)) = trimmed.rsplit_once('.') else {
        return false;
    };
    ACTIVE_SCRIPT_EXTENSIONS
        .iter()
        .any(|active| extension.eq_ignore_ascii_case(active))
}

/// Whether an Ogg stream's first BOS packet is an RFC 7845 `OpusHead`.
fn is_opus_ogg(bytes: &[u8]) -> bool {
    const OPUS_HEAD_MIN_BYTES: usize = 19;
    if bytes.len() < 27 {
        return false;
    }
    if &bytes[0..4] != b"OggS" || bytes[4] != 0 || (bytes[5] & 0x02) == 0 {
        return false;
    }
    if u32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]) != 0 {
        return false;
    }
    let page_segments = usize::from(bytes[26]);
    let payload_offset = 27_usize.saturating_add(page_segments);
    let Some(segment_table) = bytes.get(27..payload_offset) else {
        return false;
    };
    let mut packet_len = 0_usize;
    for lace in segment_table {
        packet_len = packet_len.saturating_add(usize::from(*lace));
        if *lace < 255 {
            break;
        }
    }
    if packet_len < OPUS_HEAD_MIN_BYTES {
        return false;
    }
    let Some(payload) = bytes.get(payload_offset..) else {
        return false;
    };
    payload.len() >= packet_len && payload.starts_with(b"OpusHead")
}

/// Whether `bytes` begins with a complete, valid MPEG audio frame header.
fn is_mpeg_audio_frame(bytes: &[u8]) -> bool {
    bytes.len() >= 4
        && bytes[0] == 0xFF
        && (bytes[1] & 0xE0) == 0xE0
        && (bytes[1] & 0x18) != 0x08
        && (bytes[1] & 0x06) != 0
        && !matches!(bytes[2] & 0xF0, 0x00 | 0xF0)
        && (bytes[2] & 0x0C) != 0x0C
}

/// Whether `bytes` is an ISO base media file carrying an M4A audio brand.
fn is_iso_audio_container(bytes: &[u8]) -> bool {
    if bytes.len() < 16 || &bytes[4..8] != b"ftyp" {
        return false;
    }
    let brand = &bytes[8..12];
    brand == b"M4A " || brand == b"M4B " || brand == b"M4P "
}

fn contains_ascii_ignore_case(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|window| window.eq_ignore_ascii_case(needle))
}

/// Sanitize one attachment filename for a `Content-Disposition` header.
///
/// Quotes, backslashes, slashes, CR, LF, NUL, and every other control character
/// are removed. A blank or all-dot result falls back to
/// [`DEFAULT_UPLOAD_FILENAME`].
fn sanitize_upload_filename(raw: Option<&str>) -> String {
    let mut cleaned = String::new();
    let mut retained = 0_usize;
    for character in raw.unwrap_or_default().chars() {
        if character.is_control() || matches!(character, '"' | '\\' | '/' | '\0') {
            continue;
        }
        if retained >= MAX_UPLOAD_FILENAME_CHARS {
            break;
        }
        cleaned.push(character);
        retained = retained.saturating_add(1);
    }
    let trimmed = cleaned.trim_matches(['.', ' ']);
    if trimmed.is_empty() {
        DEFAULT_UPLOAD_FILENAME.to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// One text field in a multipart form body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultipartField {
    name: String,
    value: String,
}

impl MultipartField {
    /// Build one `form-data` text field.
    pub fn new(name: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            value: value.into(),
        }
    }

    /// Return the sanitized field name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Return the field value.
    pub fn value(&self) -> &str {
        &self.value
    }
}

/// Encoded `multipart/form-data` request body and its `Content-Type`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultipartBody {
    /// Complete `Content-Type` header value including the boundary.
    pub content_type: String,
    /// Fully framed request body bytes.
    pub body: Vec<u8>,
}

/// Encode one multipart body with an injected, deterministic boundary.
///
/// The boundary is validated as a safe HTTP token before use, every field
/// name must be a non-empty token, every field value is refused when it carries
/// CR, LF, or NUL, and the attachment payload is refused when it already
/// contains the boundary so a caller cannot smuggle extra parts.
pub fn encode_telegram_multipart_with_boundary(
    fields: &[MultipartField],
    file_field: &str,
    upload: &PreparedOutboundUpload,
    boundary: &str,
) -> HermesResult<MultipartBody> {
    validate_boundary(boundary)?;
    validate_token(file_field, "multipart file field")?;
    if contains_bytes(&upload.bytes, boundary.as_bytes()) {
        return Err(HermesError::Validation(
            "multipart boundary collides with the attachment payload".to_owned(),
        ));
    }
    let mut body = Vec::new();
    for field in fields {
        validate_token(field.name(), "multipart field name")?;
        if field
            .value()
            .bytes()
            .any(|byte| matches!(byte, b'\r' | b'\n' | 0))
        {
            return Err(HermesError::Validation(
                "multipart field values must not contain CR, LF, or NUL".to_owned(),
            ));
        }
        body.extend_from_slice(b"--");
        body.extend_from_slice(boundary.as_bytes());
        body.extend_from_slice(b"\r\nContent-Disposition: form-data; name=\"");
        body.extend_from_slice(field.name().as_bytes());
        body.extend_from_slice(b"\"\r\n\r\n");
        body.extend_from_slice(field.value().as_bytes());
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(b"--");
    body.extend_from_slice(boundary.as_bytes());
    body.extend_from_slice(b"\r\nContent-Disposition: form-data; name=\"");
    body.extend_from_slice(file_field.as_bytes());
    body.extend_from_slice(b"\"; filename=\"");
    body.extend_from_slice(upload.filename.as_bytes());
    body.extend_from_slice(b"\"\r\nContent-Type: ");
    body.extend_from_slice(upload.mime_type.as_bytes());
    body.extend_from_slice(b"\r\n\r\n");
    body.extend_from_slice(&upload.bytes);
    body.extend_from_slice(b"\r\n--");
    body.extend_from_slice(boundary.as_bytes());
    body.extend_from_slice(b"--\r\n");
    Ok(MultipartBody {
        content_type: format!("multipart/form-data; boundary={boundary}"),
        body,
    })
}

/// Encode one multipart body with a fresh CSPRNG boundary.
///
/// The boundary is a UUID v4 carrying 122 bits of randomness; a candidate is
/// regenerated whenever it appears inside the attachment payload.
pub fn encode_telegram_multipart(
    fields: &[MultipartField],
    file_field: &str,
    upload: &PreparedOutboundUpload,
) -> HermesResult<MultipartBody> {
    for _attempt in 0..MAX_BOUNDARY_ATTEMPTS {
        let boundary = format!("{BOUNDARY_PREFIX}{}", Uuid::new_v4().simple());
        if contains_bytes(&upload.bytes, boundary.as_bytes()) {
            continue;
        }
        return encode_telegram_multipart_with_boundary(fields, file_field, upload, &boundary);
    }
    Err(HermesError::Protocol(
        "unable to derive a collision-free multipart boundary".to_owned(),
    ))
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

/// Validate one boundary against the safe HTTP token character subset.
fn validate_boundary(boundary: &str) -> HermesResult<()> {
    let valid = !boundary.is_empty()
        && boundary.len() <= MAX_BOUNDARY_CHARS
        && boundary.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'\'' | b'.' | b'_' | b'+' | b'-')
        });
    if valid {
        Ok(())
    } else {
        Err(HermesError::Validation(
            "multipart boundary contains unsupported characters".to_owned(),
        ))
    }
}

/// Validate one multipart token such as a field name.
fn validate_token(token: &str, label: &str) -> HermesResult<()> {
    let valid = !token.is_empty()
        && token.len() <= 64
        && token
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'));
    if valid {
        Ok(())
    } else {
        Err(HermesError::Validation(format!(
            "{label} must be a non-empty ASCII token"
        )))
    }
}

/// Truncate one Telegram caption to the Bot API limit on a char boundary.
pub fn truncate_telegram_caption(text: &str) -> String {
    const CAPTION_MAX_CHARS: usize = 1_024;
    let mut end = text.len();
    let mut seen = 0_usize;
    for (index, _character) in text.char_indices() {
        if seen == CAPTION_MAX_CHARS {
            end = index;
            break;
        }
        seen = seen.saturating_add(1);
    }
    text.get(..end).unwrap_or_default().to_owned()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::path::PathBuf;
    use std::time::Duration;

    use tempfile::{TempDir, tempdir};

    use super::*;

    fn png_bytes() -> Vec<u8> {
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        bytes.extend_from_slice(b"synthetic-image-body");
        bytes
    }

    fn ogg_page(sequence: u32, header_type: u8, packet: &[u8]) -> Vec<u8> {
        assert!(packet.len() <= 255);
        let mut page = Vec::with_capacity(28 + packet.len());
        page.extend_from_slice(b"OggS");
        page.push(0);
        page.push(header_type);
        page.extend_from_slice(&[0_u8; 8]);
        page.extend_from_slice(&1_u32.to_le_bytes());
        page.extend_from_slice(&sequence.to_le_bytes());
        page.extend_from_slice(&[0_u8; 4]);
        page.push(1);
        page.push(u8::try_from(packet.len()).unwrap());
        page.extend_from_slice(packet);
        page
    }

    fn opus_head_packet() -> Vec<u8> {
        let mut packet = b"OpusHead".to_vec();
        packet.extend_from_slice(&[1, 1, 0, 0, 0x80, 0xbb, 0, 0, 0, 0, 0]);
        packet
    }

    fn opus_ogg() -> Vec<u8> {
        ogg_page(0, 0x02, &opus_head_packet())
    }

    fn vorbis_ogg_with_opus_comment() -> Vec<u8> {
        let mut identification = vec![0x01];
        identification.extend_from_slice(b"vorbis");
        identification.resize(30, 0);
        let mut stream = ogg_page(0, 0x02, &identification);
        stream.extend_from_slice(&ogg_page(1, 0, b"OpusHead"));
        stream
    }

    fn fixture() -> (TempDir, OutboundSafetyPolicy, SecretScope, PathBuf) {
        let directory = tempdir().unwrap();
        let base = directory.path();
        let workspace = base.join("workspace");
        let home = base.join("home");
        let active = base.join("profiles/active");
        for path in [&workspace, &home, &active] {
            std::fs::create_dir_all(path).unwrap();
        }
        let policy = OutboundSafetyPolicy::new([home], [active]);
        let secrets = SecretScope::in_memory();
        (directory, policy, secrets, workspace)
    }

    #[test]
    fn classify_detects_each_media_kind() {
        assert_eq!(
            classify_telegram_media(&png_bytes()).unwrap(),
            (TelegramMediaKind::Photo, "image/png")
        );
        let mut gif = b"GIF89a".to_vec();
        gif.extend_from_slice(b"synthetic");
        assert_eq!(
            classify_telegram_media(&gif).unwrap(),
            (TelegramMediaKind::Photo, "image/gif")
        );
        let opus = opus_ogg();
        assert_eq!(
            classify_telegram_media(&opus).unwrap(),
            (TelegramMediaKind::Voice, "audio/ogg")
        );
        let vorbis = ogg_page(0, 0x02, b"\x01vorbis synthetic");
        assert_eq!(
            classify_telegram_media(&vorbis).unwrap(),
            (TelegramMediaKind::Audio, "audio/ogg")
        );
        assert_eq!(
            classify_telegram_media(&vorbis_ogg_with_opus_comment()).unwrap(),
            (TelegramMediaKind::Audio, "audio/ogg")
        );
        assert_eq!(
            classify_telegram_media(b"%PDF-1.7 synthetic").unwrap(),
            (TelegramMediaKind::Document, "application/pdf")
        );
        assert_eq!(
            classify_telegram_media(&[0xFF, 0xFB, 0x90, 0x64]).unwrap(),
            (TelegramMediaKind::Audio, "audio/mpeg")
        );
        assert_eq!(
            classify_telegram_media(b"synthetic plain text").unwrap(),
            (TelegramMediaKind::Document, "text/plain")
        );
    }

    #[test]
    fn classify_refuses_executables_and_markup() {
        assert!(classify_telegram_media(b"\x7FELF\x02\x01\x01").is_err());
        assert!(classify_telegram_media(b"MZ\x90\x00stub").is_err());
        assert!(classify_telegram_media(b"#!/bin/sh\nrm -rf /\n").is_err());
        assert!(classify_telegram_media(b"<html><body>evil</body></html>").is_err());
        assert!(classify_telegram_media(b"<svg></svg>").is_err());
        assert!(classify_telegram_media(b"<?xml version=\"1.0\"?>").is_err());
        assert!(classify_telegram_media(b"\xEF\xBB\xBF \t\r\n#!/bin/sh\necho active\n").is_err());
        assert!(classify_telegram_media(b"<!DOCTYPE html><img src=x onerror=alert(1)>").is_err());
        assert!(classify_telegram_media(b"plain text <object data=x>").is_err());
        assert!(classify_telegram_media(b"click <a onclick = \"x()\">here</a>").is_err());
        assert!(classify_telegram_media(b"fetch(\"JAVASCRIPT:alert(1)\")").is_err());
        assert!(classify_telegram_media(b"data:text/html,<h1>x</h1>").is_err());
        assert!(classify_telegram_media(b"<base>").is_err());
        assert!(classify_telegram_media(b"<base href=\"https://example.invalid/\">").is_err());
        assert!(classify_telegram_media(b"<title>plain</title>").is_err());
        let mut polyglot = png_bytes();
        polyglot.extend_from_slice(b"<script>alert(1)</script>");
        assert!(classify_telegram_media(&polyglot).is_err());

        assert!(
            classify_telegram_media_with_filename(b"synthetic plain text", Some("report.html"))
                .is_err()
        );
        assert!(
            classify_telegram_media_with_filename(b"synthetic plain text", Some("report.SVG"))
                .is_err()
        );
        assert_eq!(
            classify_telegram_media_with_filename(b"synthetic plain text", Some("report.txt"))
                .unwrap(),
            (TelegramMediaKind::Document, "text/plain")
        );
    }

    #[test]
    fn classify_rejects_active_extensions_before_magic_byte_matching() {
        for extension in ACTIVE_SCRIPT_EXTENSIONS {
            let file_name = format!("PAYLOAD.{} .", extension.to_ascii_uppercase());
            assert!(
                classify_telegram_media_with_filename(b"synthetic plain text", Some(&file_name))
                    .is_err(),
                "{file_name}"
            );
        }

        let gif = b"GIF89a-synthetic-polyglot";
        let pdf = b"%PDF-1.7 synthetic polyglot";
        let zip = b"PK\x03\x04synthetic-polyglot";
        let mpeg = [0xFF_u8, 0xFB, 0x90, 0x64];
        for (bytes, file_name) in [
            (gif.as_slice(), "payload.exe"),
            (pdf.as_slice(), "xss.html"),
            (zip.as_slice(), "evil.svg"),
            (mpeg.as_slice(), "payload.py"),
        ] {
            assert!(classify_telegram_media(bytes).is_ok(), "{file_name}");
            assert!(
                classify_telegram_media_with_filename(bytes, Some(file_name)).is_err(),
                "{file_name}"
            );
        }
    }

    #[test]
    fn classify_rejects_active_extensions_exposed_by_sanitization() {
        let truncated = format!("{}.html.txt", "a".repeat(123));
        let sanitized_truncated = format!("{}.html", "a".repeat(123));
        for (file_name, sanitized) in [
            ("evil.ht\"ml", "evil.html"),
            ("evil.ht\\ml", "evil.html"),
            ("evil.s\x01vg", "evil.svg"),
            (truncated.as_str(), sanitized_truncated.as_str()),
            ("evil.html.", "evil.html"),
            ("evil.html ", "evil.html"),
        ] {
            assert_eq!(sanitize_upload_filename(Some(file_name)), sanitized);
            assert!(
                classify_telegram_media_with_filename(b"synthetic plain text", Some(file_name))
                    .is_err(),
                "{file_name:?}"
            );
        }
        assert_eq!(
            classify_telegram_media_with_filename(b"synthetic plain text", Some("note.txt"))
                .unwrap(),
            (TelegramMediaKind::Document, "text/plain")
        );
    }

    #[cfg(unix)]
    #[test]
    fn prepare_rejects_active_extensions_exposed_by_sanitization() {
        let (_directory, policy, secrets, workspace) = fixture();
        let scanner =
            OutboundUploadScanner::with_max_bytes(&policy, Some(&secrets), 4_096).unwrap();
        let truncated = format!("{}.html.txt", "a".repeat(123));
        for file_name in [
            "evil.ht\"ml",
            "evil.ht\\ml",
            "evil.s\x01vg",
            truncated.as_str(),
            "evil.html.",
            "evil.html ",
            "report.html",
        ] {
            let path = workspace.join(file_name);
            let bytes = b"synthetic plain text".to_vec();
            std::fs::write(&path, &bytes).unwrap();
            let digest = hex::encode(Sha256::digest(&bytes));
            assert!(
                build_prepared_upload(&scanner, None, path.clone(), bytes, digest,).is_err(),
                "{file_name:?}"
            );
            assert!(
                prepare_telegram_outbound_upload(&path, &policy, &secrets, 4_096).is_err(),
                "{file_name:?}"
            );
        }

        let path = workspace.join("note.txt");
        let bytes = b"synthetic plain text".to_vec();
        std::fs::write(&path, &bytes).unwrap();
        let digest = hex::encode(Sha256::digest(&bytes));
        let upload = build_prepared_upload(&scanner, None, path.clone(), bytes, digest).unwrap();
        assert_eq!(upload.filename(), "note.txt");
        let upload = prepare_telegram_outbound_upload(&path, &policy, &secrets, 4_096).unwrap();
        assert_eq!(upload.filename(), "note.txt");
    }

    #[test]
    fn classify_rejects_generic_event_handlers_and_encoded_schemes() {
        for payload in [
            b"<details open ontoggle=alert(1)>".as_slice(),
            b"<video src=x oncanplay=alert(1)>",
            b"<x ontoggle=alert(1)>",
            b"<x oncanplay=alert(1)>",
            b"<x onpointerenter=alert(1)>",
            b"<x onfrobnicate=alert(1)>",
            b"<x/onload=alert(1)>",
            b"<x\"onfocus=alert(1)>",
            b"<x'onblur = alert(1)>",
            b"plain text ONTOGGLE = alert(1)",
            b"onerror=alert(1)",
            b"onload = alert(1)",
            b"<a href=\"&#106;avascript:alert(1)\">x</a>",
            b"<a href=\"&#106avascript:alert(1)\">x</a>",
            b"<a href=\"&#x6A;avascript:alert(1)\">x</a>",
            b"<a href=\"java&#115;cript&#58;alert(1)\">x</a>",
            b"<a href=\"javascript&colon;alert(1)\">x</a>",
            b"<a href=\"java&Tab;script&colon;alert(1)\">x</a>",
            b"<a href=\"java&#x0A;script&#58;alert(1)\">x</a>",
            b"<a href=\"vb&#x73;cript:alert(1)\">x</a>",
            b"<a href=\"data&#58;text/html,<h1>x</h1>\">x</a>",
        ] {
            assert!(
                classify_telegram_media(payload).is_err(),
                "{}",
                String::from_utf8_lossy(payload)
            );
        }
    }

    #[test]
    fn classify_rejects_overlong_numeric_character_references() {
        for payload in [
            b"<a href=\"&#000000106;avascript&colon;alert(1)\">x</a>".as_slice(),
            b"<a href=\"&#x0000006a;avascript:alert(1)\">x</a>",
            b"<a href=\"&#X0000006A;avascript&colon;alert(1)\">x</a>",
            b"<a href=\"&#000000000000106;avascript:alert(1)\">x</a>",
            b"&#000000000000000000000000106;avascript:alert(1)",
        ] {
            assert!(
                classify_telegram_media(payload).is_err(),
                "{}",
                String::from_utf8_lossy(payload)
            );
        }
    }

    #[test]
    fn classify_rejects_literal_ascii_controls_in_active_schemes() {
        for payload in [
            b"<a href=\"java\nscript:alert(1)\">x</a>".as_slice(),
            b"<a href=\"java\tscript:alert(1)\">x</a>",
            b"<a href=\"java\r\nscript:alert(1)\">x</a>",
            b"<a href=\"vb\nscript:alert(1)\">x</a>",
            b"<a href=\"data:\ntext/html,<h1>x</h1>\">x</a>",
            b"<a href=\"java\x01script:alert(1)\">x</a>",
            b"java\nscript:alert(1)",
            b"data:\r\ntext/html,<h1>x</h1>",
        ] {
            assert!(
                classify_telegram_media(payload).is_err(),
                "{}",
                String::from_utf8_lossy(payload)
            );
        }
    }

    #[test]
    fn classify_rejects_handlers_after_quoted_angle_brackets() {
        for payload in [
            b"<div foo=\">\" onscrollsnapchange=alert(1)></div>".as_slice(),
            b"<div foo='>' onscrollsnapchange=alert(1)></div>",
            b"<div a='\"' foo=\">\" onscrollsnapchange=alert(1)></div>",
        ] {
            assert!(
                classify_telegram_media(payload).is_err(),
                "{}",
                String::from_utf8_lossy(payload)
            );
        }
        for payload in [
            b"<div data-query=\"a>b\">plain</div>".as_slice(),
            b"<div title='>' data-note=\"a>b\">plain</div>",
            b"a > b and c < d stay prose",
        ] {
            assert_eq!(
                classify_telegram_media(payload).unwrap(),
                (TelegramMediaKind::Document, "text/plain"),
                "{}",
                String::from_utf8_lossy(payload)
            );
        }
    }

    #[test]
    fn classify_rejects_handlers_after_comments_and_bogus_comments() {
        for payload in [
            b"<!-- x=\" --> <div onbeforetoggle=alert(1)>".as_slice(),
            b"<!-- x=' --!> <div onscrollend=alert(1)>",
            b"<? x=\" > <div onbeforetoggle=alert(1)>",
            b"<!foo=\" > <div oncontentvisibilityautostatechange=alert(1)>",
        ] {
            assert!(
                contains_html_event_handler(payload),
                "{}",
                String::from_utf8_lossy(payload)
            );
            assert!(
                classify_telegram_media(payload).is_err(),
                "{}",
                String::from_utf8_lossy(payload)
            );
        }

        for payload in [
            b"<!-- x=\" --> <x onfrobnicate=alert(1)>".as_slice(),
            b"<!-- x=' --!> <x onscrollsnapchange=alert(1)>",
            b"<? x=\" > <x onfrobnicate=alert(1)>",
            b"<!foo x=\" > <x onscrollsnapchange=alert(1)>",
        ] {
            assert!(
                contains_html_event_handler(payload),
                "{}",
                String::from_utf8_lossy(payload)
            );
            assert!(
                classify_telegram_media(payload).is_err(),
                "{}",
                String::from_utf8_lossy(payload)
            );
        }

        let harmless_comment = b"<!-- todo --> hello world";
        assert!(!contains_html_event_handler(harmless_comment));
        assert!(classify_telegram_media(harmless_comment).is_err());
        for payload in [
            b"<? processor \" > hello world".as_slice(),
            b"<!foo=\" > hello world",
        ] {
            assert!(!contains_html_event_handler(payload));
            assert_eq!(
                classify_telegram_media(payload).unwrap(),
                (TelegramMediaKind::Document, "text/plain")
            );
        }
    }

    #[test]
    fn classify_rejects_handlers_after_abrupt_comment_closes() {
        for payload in [
            b"<!--> <div oncontentvisibilityautostatechange=alert(1)>".as_slice(),
            b"<!---> <x onscrollsnapchange=alert(1)>",
            b"<!----> <x onscrollsnapchange=alert(1)>",
        ] {
            assert!(
                contains_html_event_handler(payload),
                "{}",
                String::from_utf8_lossy(payload)
            );
            assert!(
                classify_telegram_media(payload).is_err(),
                "{}",
                String::from_utf8_lossy(payload)
            );
        }

        let still_open = b"<!-- - > <x onscrollsnapchange=alert(1)> -->";
        assert!(!contains_html_event_handler(still_open));
        for payload in [b"<!--".as_slice(), b"<!---", b"<!-->", b"<!--->"] {
            assert!(
                !contains_html_event_handler(payload),
                "{}",
                String::from_utf8_lossy(payload)
            );
        }
    }

    #[test]
    fn classify_rejects_handlers_after_unquoted_attribute_values() {
        for payload in [
            b"<div foo=x=\" onscrollsnapchange=alert(1)></div>".as_slice(),
            b"<div foo=x=' onscrollsnapchange=alert(1)></div>",
            b"<div foo=\"a\"onscrollsnapchange=alert(1)></div>",
            b"<div a=\"\"b=\">\" onscrollsnapchange=alert(1)></div>",
            b"<div foo=\">\" onscrollsnapchange=alert(1)></div>",
            b"<div foo=\"<bar\" onscrollsnapchange=alert(1)></div>",
            b"<a <b onscrollsnapchange=alert(1)>",
            b"<img src=x onerror=alert(1)>",
            b"<x onerror=alert(1)",
        ] {
            assert!(
                classify_telegram_media(payload).is_err(),
                "{}",
                String::from_utf8_lossy(payload)
            );
        }
    }

    #[test]
    fn classify_rejects_active_tags_behind_identifier_prefixes() {
        for payload in [
            b"x<style>body{display:none}</style>".as_slice(),
            b"x<script>alert(1)</script>",
            b"x<svg><circle/></svg>",
            b"x<iframe>",
            b"x<object>",
            b"x<embed>",
            b"x<math><mi>x</mi></math>",
            b"x<applet>",
            b"x<form>",
            b"x<meta>",
            b"x<link>",
            b"<base href=\"https://evil.example\">",
            b"<input onfocus=alert(1)>",
            b"Vec<Base href=\"https://evil.example\">",
            b"Box<Source>",
            b"Vec<Title>",
            b"std::vec::Vec<Html>",
        ] {
            assert!(
                classify_telegram_media(payload).is_err(),
                "{}",
                String::from_utf8_lossy(payload)
            );
        }
        for payload in [
            b"Vec<Base>".as_slice(),
            b"Option<Input>",
            b"Result<Vec<Base>, Option<Input>>",
        ] {
            assert_eq!(
                classify_telegram_media(payload).unwrap(),
                (TelegramMediaKind::Document, "text/plain"),
                "{}",
                String::from_utf8_lossy(payload)
            );
        }
    }

    #[test]
    fn classify_rejects_unknown_handlers_only_in_closed_tags() {
        for payload in [
            b"fn f(a: bool, b: bool) { if a<b { let once = true; } }".as_slice(),
            b"if left<right { let online = true; }",
            b"while low<high { count = count + 1; }",
        ] {
            assert_eq!(
                classify_telegram_media(payload).unwrap(),
                (TelegramMediaKind::Document, "text/plain"),
                "{}",
                String::from_utf8_lossy(payload)
            );
        }
        for payload in [
            b"<div foo=\">\" onscrollsnapchange=alert(1)></div>".as_slice(),
            b"<div onscrollsnapchange=alert(1)>",
            b"<img onerror=alert(1)",
            b"<x onerror=alert(1)",
            b"<x onfrobnicate=alert(1)>",
        ] {
            assert!(
                classify_telegram_media(payload).is_err(),
                "{}",
                String::from_utf8_lossy(payload)
            );
        }
    }

    #[test]
    fn classify_preserves_non_ascii_references_in_scheme_candidates() {
        for payload in [
            b"java&#19968;script: plain text".as_slice(),
            b"java&#x4E00;script: plain text",
            b"caf&#233; and java&#x1F600;script: are prose",
        ] {
            assert_eq!(
                classify_telegram_media(payload).unwrap(),
                (TelegramMediaKind::Document, "text/plain"),
                "{}",
                String::from_utf8_lossy(payload)
            );
        }
        for payload in [
            b"<a href=\"jav&#97;script:alert(1)\">x</a>".as_slice(),
            b"java&#0;script:alert(1)",
            b"java&#127;script:alert(1)",
            b"<a href=\"java&#115;cript&#58;alert(1)\">x</a>",
        ] {
            assert!(
                classify_telegram_media(payload).is_err(),
                "{}",
                String::from_utf8_lossy(payload)
            );
        }
    }

    #[test]
    fn classify_accepts_benign_plain_text_and_code() {
        for payload in [
            b"a < b".as_slice(),
            b"1 < 2",
            b"Vec<T>",
            b"Vec<Base>",
            b"Option<Input>",
            b"Box<Dynamic>",
            b"Vec<Element>",
            b"Result<Option<Base>>",
            b"std::vec::Vec<Widget>",
            b"<baseline>plain baseline text</baseline>",
            b"fn less<T: Ord>(a: T, b: T) -> bool { a < b }",
            b"fn f() { let online = true; }",
            b"numeric tail &#000000000000000000000000000000000000; stays text",
            b"prose without markup, attributes, or schemes",
            b"log line: status=ok duration=12ms",
            b"markdown\n\n- item\n- `Vec<T>`\n- 1 < 2",
        ] {
            assert_eq!(
                classify_telegram_media(payload).unwrap(),
                (TelegramMediaKind::Document, "text/plain"),
                "{}",
                String::from_utf8_lossy(payload)
            );
        }
    }

    #[test]
    fn classify_requires_a_complete_valid_mpeg_audio_header() {
        let valid = [0xFF_u8, 0xFB, 0x90, 0x64];
        assert_eq!(
            classify_telegram_media(&valid).unwrap(),
            (TelegramMediaKind::Audio, "audio/mpeg")
        );
        let invalid: [&[u8]; 6] = [
            &[0xFF, 0xFB],
            &[0xFF, 0xFB, 0x00, 0x00],
            &[0xFF, 0xFB, 0xF0, 0x00],
            &[0xFF, 0xEA, 0x90, 0x00],
            &[0xFF, 0xF8, 0x90, 0x00],
            &[0xFF, 0xFB, 0x9C, 0x00],
        ];
        for invalid in invalid {
            assert!(classify_telegram_media(invalid).is_err(), "{invalid:02X?}");
        }
    }

    #[test]
    fn classify_fails_closed_for_unrecognized_binary_formats() {
        assert!(classify_telegram_media(b"\x00\x01\x02\x03").is_err());
        assert!(classify_telegram_media(b"\xDE\xAD\xBE\xEF\x00").is_err());
        assert!(classify_telegram_media(&[0x1F, 0x8B, 0x08, 0x00]).is_err());
    }

    #[test]
    fn ogg_voice_requires_the_opus_identification_packet() {
        assert_eq!(
            classify_telegram_media(&opus_ogg()).unwrap(),
            (TelegramMediaKind::Voice, "audio/ogg")
        );
        assert_eq!(
            classify_telegram_media(&vorbis_ogg_with_opus_comment()).unwrap(),
            (TelegramMediaKind::Audio, "audio/ogg")
        );
        let mut truncated = opus_ogg();
        truncated.truncate(30);
        assert_eq!(
            classify_telegram_media(&truncated).unwrap(),
            (TelegramMediaKind::Audio, "audio/ogg")
        );
        let mut wrong_sequence = opus_ogg();
        wrong_sequence[18] = 1;
        assert_eq!(
            classify_telegram_media(&wrong_sequence).unwrap(),
            (TelegramMediaKind::Audio, "audio/ogg")
        );
        let mut no_bos = opus_ogg();
        no_bos[5] = 0;
        assert_eq!(
            classify_telegram_media(&no_bos).unwrap(),
            (TelegramMediaKind::Audio, "audio/ogg")
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn prepare_upload_async_offloads_and_respects_permits() {
        let (_directory, policy, secrets, workspace) = fixture();
        let path = workspace.join("pixel.png");
        let mut bytes = png_bytes();
        bytes.resize(4 * 1024 * 1024, b'x');
        std::fs::write(&path, bytes).unwrap();
        let guard = OutboundMediaGuard::new(policy, Arc::new(secrets), None);
        let permits = Arc::new(Semaphore::new(1));

        let held = Arc::clone(&permits).acquire_owned().await.unwrap();
        let mut preparation =
            Box::pin(guard.prepare_upload_async(path.clone(), Arc::clone(&permits)));
        assert!(
            tokio::time::timeout(Duration::from_millis(25), &mut preparation)
                .await
                .is_err(),
            "preparation ignored the exhausted permit"
        );
        drop(held);

        let mut heartbeat = 0_usize;
        let mut completed = false;
        tokio::select! {
            biased;
            result = &mut preparation => {
                result.unwrap();
                completed = true;
            }
            () = async {
                for _ in 0..8 {
                    tokio::task::yield_now().await;
                    heartbeat = heartbeat.saturating_add(1);
                }
            } => {}
        }
        assert!(
            heartbeat > 0,
            "blocking preparation did not yield to the async runtime"
        );
        if !completed {
            preparation.await.unwrap();
        }
    }

    #[test]
    fn sanitize_strips_header_injection_and_falls_back() {
        assert_eq!(
            sanitize_upload_filename(Some("ev\"il\r\nX: y.png")),
            "evilX: y.png"
        );
        assert_eq!(
            sanitize_upload_filename(Some("../")),
            DEFAULT_UPLOAD_FILENAME
        );
        assert_eq!(sanitize_upload_filename(None), DEFAULT_UPLOAD_FILENAME);
        assert_eq!(sanitize_upload_filename(Some(".env")), "env");
    }

    #[test]
    fn multipart_framing_is_deterministic() {
        let (_directory, policy, secrets, workspace) = fixture();
        let path = workspace.join("pixel.png");
        std::fs::write(&path, png_bytes()).unwrap();
        let upload = prepare_telegram_outbound_upload(&path, &policy, &secrets, 4096).unwrap();
        let fields = [
            MultipartField::new("chat_id", "42"),
            MultipartField::new("caption", "synthetic"),
        ];
        let first = encode_telegram_multipart_with_boundary(
            &fields,
            "photo",
            &upload,
            "synthetic-boundary",
        )
        .unwrap();
        let second = encode_telegram_multipart_with_boundary(
            &fields,
            "photo",
            &upload,
            "synthetic-boundary",
        )
        .unwrap();
        assert_eq!(first, second);
        assert_eq!(
            first.content_type,
            "multipart/form-data; boundary=synthetic-boundary"
        );
        let framer: &[u8] = &first.body;
        let text = String::from_utf8_lossy(framer);
        assert!(text.starts_with("--synthetic-boundary\r\n"));
        assert!(text.contains("name=\"chat_id\"\r\n\r\n42\r\n"));
        assert!(text.contains("name=\"photo\"; filename=\"pixel.png\""));
        assert!(text.contains("Content-Type: image/png"));
        assert!(text.ends_with("--synthetic-boundary--\r\n"));
    }

    #[test]
    fn multipart_boundary_rejects_collisions_and_bad_chars() {
        let (_directory, policy, secrets, workspace) = fixture();
        let path = workspace.join("pixel.png");
        std::fs::write(&path, png_bytes()).unwrap();
        let upload = prepare_telegram_outbound_upload(&path, &policy, &secrets, 4096).unwrap();
        let fields = [MultipartField::new("chat_id", "42")];

        let bad = encode_telegram_multipart_with_boundary(
            &fields,
            "photo",
            &upload,
            "boundary with \"quote\"",
        );
        assert!(bad.is_err());

        let newline = encode_telegram_multipart_with_boundary(&fields, "photo", &upload, "a\r\nb");
        assert!(newline.is_err());

        let safe =
            encode_telegram_multipart_with_boundary(&fields, "photo", &upload, "Safe'._+-123")
                .unwrap();
        assert_eq!(
            safe.content_type,
            "multipart/form-data; boundary=Safe'._+-123"
        );

        for boundary in [
            "part 1", "part=1", "part/1", "part(1)", "part)1", "part<1", "part>1", "part@1",
            "part,1", "part;1", "part:1", "part\\1", "part[1]", "part]1", "part?1", "part\t1",
        ] {
            assert!(
                encode_telegram_multipart_with_boundary(&fields, "photo", &upload, boundary)
                    .is_err(),
                "{boundary:?}"
            );
        }

        let mut collision = png_bytes();
        collision.extend_from_slice(b"synthetic-boundary");
        let collision_path = workspace.join("collision.png");
        std::fs::write(&collision_path, collision).unwrap();
        let collision_upload =
            prepare_telegram_outbound_upload(&collision_path, &policy, &secrets, 4096).unwrap();
        assert!(
            encode_telegram_multipart_with_boundary(
                &fields,
                "photo",
                &collision_upload,
                "synthetic-boundary"
            )
            .is_err()
        );
    }

    #[test]
    fn generated_boundaries_are_unique_and_never_in_payload() {
        let (_directory, policy, secrets, workspace) = fixture();
        let path = workspace.join("pixel.png");
        std::fs::write(&path, png_bytes()).unwrap();
        let upload = prepare_telegram_outbound_upload(&path, &policy, &secrets, 4096).unwrap();
        let fields = [MultipartField::new("chat_id", "42")];
        let first = encode_telegram_multipart(&fields, "photo", &upload).unwrap();
        let second = encode_telegram_multipart(&fields, "photo", &upload).unwrap();
        assert_ne!(first.content_type, second.content_type);
        assert!(
            first
                .content_type
                .starts_with("multipart/form-data; boundary=----")
        );
    }

    #[test]
    fn guard_checks_the_additional_secret_scope() {
        let (_directory, policy, secrets, workspace) = fixture();
        let mut carrier = png_bytes();
        carrier.extend_from_slice(b"gateway-scope-value-4c2a1b");
        let path = workspace.join("carrier.png");
        std::fs::write(&path, carrier).unwrap();
        let mut gateway_scope = SecretScope::in_memory();
        gateway_scope
            .set("GATEWAY_SCOPE_VALUE", "gateway-scope-value-4c2a1b")
            .unwrap();
        let guard =
            OutboundMediaGuard::new(policy, Arc::new(secrets), Some(Arc::new(gateway_scope)));
        assert!(guard.prepare_upload(&path).is_err());
    }

    #[test]
    fn prepare_refuses_secrets_oversized_and_missing_files() {
        let (_directory, policy, secrets, workspace) = fixture();
        let path = workspace.join("pixel.png");
        std::fs::write(&path, png_bytes()).unwrap();
        assert!(prepare_telegram_outbound_upload(&path, &policy, &secrets, 0).is_err());
        assert!(prepare_telegram_outbound_upload(&path, &policy, &secrets, 4).is_err());
        assert!(
            prepare_telegram_outbound_upload(
                &workspace.join("missing.png"),
                &policy,
                &secrets,
                4096
            )
            .is_err()
        );

        let mut secret_scope = SecretScope::in_memory();
        secret_scope
            .set("SYNTHETIC_PNG_SECRET", "synp-secret-42")
            .unwrap();
        let mut carrier = png_bytes();
        carrier.extend_from_slice(b"synp-secret-42");
        let carrier_path = workspace.join("carrier.png");
        std::fs::write(&carrier_path, carrier).unwrap();
        assert!(
            prepare_telegram_outbound_upload(&carrier_path, &policy, &secret_scope, 4096).is_err()
        );
    }

    #[test]
    fn caption_truncates_on_char_boundary() {
        let caption = "a".repeat(2_000);
        assert_eq!(truncate_telegram_caption(&caption).chars().count(), 1_024);
        assert_eq!(truncate_telegram_caption("short"), "short");
    }

    #[test]
    fn pinned_media_upload_uses_original_bytes_after_same_size_overwrite() {
        let (_directory, policy, secrets, workspace) = fixture();
        let path = workspace.join("report.txt");
        std::fs::write(&path, b"workspace-copy").unwrap();
        let original_inode = {
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt as _;
                Some(std::fs::symlink_metadata(&path).unwrap().ino())
            }
            #[cfg(not(unix))]
            {
                None::<u64>
            }
        };
        let pinned = validate_pinned_media_copy(&path, &workspace, 1_024).unwrap();
        assert_eq!(
            pinned.path(),
            hermes_security::strip_windows_verbatim_drive(&path.canonicalize().unwrap())
        );
        assert_eq!(pinned.size_bytes(), 14);
        assert_eq!(pinned.read_pinned_bytes(), b"workspace-copy");
        assert_eq!(
            pinned.sha256_hex(),
            hex::encode(Sha256::digest(b"workspace-copy"))
        );

        std::fs::write(&path, b"overwritten!!!").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            assert_eq!(
                original_inode,
                Some(std::fs::symlink_metadata(&path).unwrap().ino())
            );
        }
        let upload = prepare_outbound_upload_from_pinned(pinned, &policy, &secrets, 1_024).unwrap();
        assert_eq!(upload.bytes(), b"workspace-copy");
        assert_eq!(
            upload.sha256_hex(),
            hex::encode(Sha256::digest(b"workspace-copy"))
        );
        assert_ne!(upload.bytes(), std::fs::read(&path).unwrap().as_slice());
    }

    #[test]
    fn pinned_media_preparation_verifies_its_digest_without_reopening() {
        let (_directory, policy, secrets, workspace) = fixture();
        let path = workspace.join("digest.txt");
        std::fs::write(&path, b"verified bytes").unwrap();
        let mut pinned = validate_pinned_media_copy(&path, &workspace, 1_024).unwrap();
        let expected = pinned.sha256_hex().to_owned();
        let upload = pinned
            .clone()
            .into_prepared_upload(&policy, &secrets, 1_024)
            .unwrap();
        assert_eq!(upload.sha256_hex(), expected);

        pinned.sha256_hex = "00".repeat(32);
        assert!(
            pinned
                .into_prepared_upload(&policy, &secrets, 1_024)
                .is_err()
        );
    }

    #[test]
    fn prepare_pinned_upload_accepts_an_unchanged_allowed_path() {
        let (directory, _policy, _secrets, _workspace) = fixture();
        let home = directory.path().join("home");
        let allowed_root = home.join("uploads");
        std::fs::create_dir_all(&allowed_root).unwrap();
        let path = allowed_root.join("pinned.txt");
        std::fs::write(&path, b"allowed pinned bytes").unwrap();
        let policy = OutboundSafetyPolicy::new([home], [directory.path().join("home/.hermes")]);
        let pinned =
            validate_pinned_media_copy_with_policy(&path, &allowed_root, &policy, 1_024).unwrap();
        let guard = OutboundMediaGuard::new(policy, Arc::new(SecretScope::in_memory()), None);
        let upload = guard.prepare_pinned_upload(pinned).unwrap();
        assert_eq!(upload.bytes(), b"allowed pinned bytes");
        assert_eq!(upload.filename(), "pinned.txt");
    }

    #[test]
    fn prepare_pinned_upload_rechecks_the_guard_policy() {
        let (directory, _policy, secrets, _workspace) = fixture();
        let home = directory.path().join("home");
        let permissive_root = home.join(".ssh");
        std::fs::create_dir_all(&permissive_root).unwrap();
        let path = permissive_root.join("pinned.txt");
        std::fs::write(&path, b"permissively pinned benign bytes").unwrap();
        let permissive =
            OutboundSafetyPolicy::new([permissive_root.clone()], std::iter::empty::<PathBuf>());
        let pinned =
            validate_pinned_media_copy_with_policy(&path, &permissive_root, &permissive, 1_024)
                .unwrap();

        let restricted = OutboundSafetyPolicy::new([home.clone()], [home.join(".hermes")]);
        let guard =
            OutboundMediaGuard::new(restricted.clone(), Arc::new(SecretScope::in_memory()), None);
        let error = guard.prepare_pinned_upload(pinned.clone()).unwrap_err();
        let rendered = error.to_string();
        assert!(!rendered.contains("pinned.txt"), "{rendered}");
        assert!(
            !rendered.contains(&home.display().to_string()),
            "{rendered}"
        );
        assert!(prepare_outbound_upload_from_pinned(pinned, &restricted, &secrets, 1_024).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn pinned_media_preparation_rejects_source_delete_and_relink() {
        let (_directory, policy, secrets, workspace) = fixture();
        let source = workspace.join("mounted.txt");
        let original = b"originally pinned benign bytes";
        std::fs::write(&source, original).unwrap();
        let pinned =
            validate_pinned_media_copy_with_policy(&source, &workspace, &policy, 1_024).unwrap();
        let debug = format!("{pinned:?}");
        assert!(debug.contains("mounted.txt"), "{debug}");
        assert!(!debug.contains(&workspace.display().to_string()), "{debug}");

        let replacement = workspace.join("replacement.txt");
        std::fs::write(&replacement, b"replacement bytes must not be uploaded").unwrap();
        std::fs::remove_file(&source).unwrap();
        std::os::unix::fs::symlink(&replacement, &source).unwrap();
        assert_eq!(pinned.read_pinned_bytes(), original);
        assert!(pinned.verify_digest());
        let error =
            prepare_outbound_upload_from_pinned(pinned, &policy, &secrets, 1_024).unwrap_err();
        let rendered = error.to_string();
        assert!(!rendered.contains("mounted.txt"), "{rendered}");
        assert!(
            !rendered.contains(&workspace.display().to_string()),
            "{rendered}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn pinned_media_preparation_rejects_parent_directory_swap() {
        let (directory, policy, secrets, workspace) = fixture();
        let out = workspace.join("out");
        std::fs::create_dir_all(&out).unwrap();
        let source = out.join("report.txt");
        let original = b"workspace-copy";
        std::fs::write(&source, original).unwrap();
        let pinned =
            validate_pinned_media_copy_with_policy(&source, &workspace, &policy, 1_024).unwrap();

        // Replacing an approved directory changes what the canonical path now
        // resolves to, so preparation must fail closed even though the pinned
        // bytes remain immutable and available to the caller.
        let elsewhere = directory.path().join("elsewhere");
        std::fs::create_dir_all(&elsewhere).unwrap();
        std::fs::write(elsewhere.join("report.txt"), b"not-for-delivery").unwrap();
        std::fs::rename(&out, workspace.join("out.old")).unwrap();
        std::os::unix::fs::symlink(&elsewhere, &out).unwrap();

        assert_eq!(pinned.read_pinned_bytes(), original);
        assert!(pinned.verify_digest());
        let error =
            prepare_outbound_upload_from_pinned(pinned, &policy, &secrets, 1_024).unwrap_err();
        let rendered = error.to_string();
        assert!(!rendered.contains("report.txt"), "{rendered}");
        assert!(
            !rendered.contains(&workspace.display().to_string()),
            "{rendered}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn validate_pinned_media_copy_refuses_every_symlink_component_and_traversal() {
        let directory = tempdir().unwrap();
        let root = directory.path().join("staged");
        let outside = directory.path().join("outside");
        std::fs::create_dir_all(root.join("nested")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(root.join("nested/report.txt"), b"inside").unwrap();
        std::fs::write(outside.join("report.txt"), b"outside").unwrap();
        assert!(validate_pinned_media_copy(Path::new("nested/report.txt"), &root, 1_024).is_ok());
        assert!(validate_pinned_media_copy(&root.join("nested/report.txt"), &root, 1_024).is_ok());

        let root_link = directory.path().join("staged-link");
        std::os::unix::fs::symlink(&root, &root_link).unwrap();
        assert!(
            validate_pinned_media_copy(&root_link.join("nested/report.txt"), &root_link, 1_024)
                .is_err()
        );
        let file_link = root.join("link.txt");
        std::os::unix::fs::symlink(root.join("nested/report.txt"), &file_link).unwrap();
        assert!(validate_pinned_media_copy(&file_link, &root, 1_024).is_err());
        let directory_link = root.join("escape");
        std::os::unix::fs::symlink(&outside, &directory_link).unwrap();
        assert!(
            validate_pinned_media_copy(&directory_link.join("report.txt"), &root, 1_024).is_err()
        );
        assert!(validate_pinned_media_copy(&outside.join("report.txt"), &root, 1_024).is_err());
        assert!(
            validate_pinned_media_copy(Path::new("../outside/report.txt"), &root, 1_024).is_err()
        );
    }

    #[test]
    fn validate_pinned_media_copy_enforces_limits_and_scrubs_paths_from_errors() {
        let (_directory, policy, secrets, workspace) = fixture();
        let root = workspace.join("staged");
        std::fs::create_dir_all(&root).unwrap();
        let empty = root.join("empty.txt");
        std::fs::write(&empty, b"").unwrap();
        assert!(validate_pinned_media_copy(&empty, &root, 1_024).is_err());

        let oversized = root.join("large.txt");
        std::fs::write(&oversized, b"too large").unwrap();
        assert!(validate_pinned_media_copy(&oversized, &root, 4).is_err());
        assert!(validate_pinned_media_copy(&oversized, &root, 0).is_err());
        assert!(validate_pinned_media_copy(&root.join("absent.txt"), &root, usize::MAX).is_err());
        assert!(
            validate_pinned_media_copy(&oversized, &root, MAX_OUTBOUND_UPLOAD_BYTES + 1).is_err()
        );

        let hidden_name = "canonical-host-location-that-must-not-leak.txt";
        let missing = root.join(hidden_name);
        let error = validate_pinned_media_copy(&missing, &root, 1_024).unwrap_err();
        let rendered = error.to_string();
        assert!(!rendered.contains(hidden_name), "{rendered}");
        assert!(
            !rendered.contains(&root.display().to_string()),
            "{rendered}"
        );
        assert!(
            prepare_outbound_upload_from_pinned(
                validate_pinned_media_copy(&oversized, &root, 1_024).unwrap(),
                &policy,
                &secrets,
                4,
            )
            .is_err()
        );
    }
}
