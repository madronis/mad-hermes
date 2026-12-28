//! Confined, content-addressed storage for native tool images.
//!
//! A tool that hands the main model pixels (the native `vision_analyze` fast
//! path and the browser screenshot twin) commits the exact bytes the model saw
//! below the active profile's `cache/native-inputs` root as
//! `tool_<sha256[:32]>.<ext>` inside the full SHA-256 digest directory. Later
//! turns rebuilt from the session database can then re-attach the identical
//! bytes instead of losing the image when the durable row is projected to text.
//!
//! Every operation is fail-closed:
//!
//! * the root must be a plain directory, never a symbolic link or a Windows
//!   reparse point;
//! * the digest directory and the retained file are opened with no-follow
//!   component walks;
//! * publication is atomic and content-addressed, so concurrent captures of the
//!   same bytes cannot observe a partial file;
//! * the bytes are re-hashed and must equal the digest directory name before a
//!   replay returns an [`ImageInput`];
//! * the age sweep enumerates only the supplied profile store, refuses links,
//!   and unlinks only matching `tool_*` regular files older than the cutoff.

#![forbid(unsafe_code)]

use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use hermes_core::{HermesError, HermesHome, HermesResult, ImageInput, MAX_IMAGE_BYTES};

use crate::path::PathPolicy;
use crate::redact::Redactor;

/// Opening text of a saved native image hint.
pub const TOOL_IMAGE_HINT_PREFIX: &str = "[Image attached at: ";

/// Historical spelling accepted for a saved native image hint.
pub const TOOL_IMAGE_HINT_PREFIX_LEGACY: &str = "[Image attached: ";

/// File-name prefix for a retained tool image.
pub const TOOL_IMAGE_PREFIX: &str = "tool_";

/// Number of SHA-256 hexadecimal characters carried in the file name.
pub const TOOL_IMAGE_DIGEST_HEX_LEN: usize = 32;

/// Age past which the profile media sweep retires a retained tool image.
pub const MEDIA_CACHE_MAX_AGE_HOURS: u64 = 24;

/// Maximum entries inspected in one directory by a sweep.
const MAX_SWEEP_ENTRIES: usize = 65_536;

/// One validated native tool image retained under the active profile store.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RetainedToolImage {
    /// Exact retained path under the profile's `native-inputs` root.
    path: PathBuf,
    /// Image re-encoded from the committed file, identical on every replay.
    image: ImageInput,
    /// Full SHA-256 of the retained bytes.
    digest: String,
    /// Saved hint that names the retained path in the tool row's text.
    hint: String,
}

impl RetainedToolImage {
    /// Return the exact retained path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Return the image re-encoded from the committed file.
    #[must_use]
    pub fn image(&self) -> &ImageInput {
        &self.image
    }

    /// Return the image re-encoded from the committed file, consuming `self`.
    #[must_use]
    pub fn into_image(self) -> ImageInput {
        self.image
    }

    /// Return the full lowercase SHA-256 hex digest of the retained bytes.
    #[must_use]
    pub fn digest(&self) -> &str {
        &self.digest
    }

    /// Return the saved `[Image attached at: <path>]` hint.
    #[must_use]
    pub fn hint(&self) -> &str {
        &self.hint
    }
}

/// A profile-scoped store for native tool images.
///
/// Construct production stores with [`ToolImageStore::for_home`] so the root is
/// always `<active profile>/cache/native-inputs`; [`ToolImageStore::new`] is for
/// callers that already hold that exact directory (tests and review forks).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolImageStore {
    root: PathBuf,
}

impl ToolImageStore {
    /// Build a store rooted at an already resolved `native-inputs` directory.
    #[must_use]
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// Build the store for exactly one active profile home.
    #[must_use]
    pub fn for_home(home: &HermesHome) -> Self {
        Self::new(home.cache_dir().join("native-inputs"))
    }

    /// Return the configured `native-inputs` root.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Retain one native tool image under this store's root.
    ///
    /// Returns `Ok(None)` for an unsupported or empty payload; any filesystem
    /// or confinement failure is returned so a caller can fall back to a text
    /// result instead of publishing an unsafe path.
    ///
    /// # Errors
    ///
    /// Returns a security or I/O error when the store root, digest directory,
    /// or retained file cannot be created or read through a confined path.
    pub fn retain(&self, image: &ImageInput) -> HermesResult<Option<RetainedToolImage>> {
        retain_tool_image(&self.root, image)
    }

    /// Read one retained tool image by its exact saved path.
    ///
    /// # Errors
    ///
    /// Returns a security error for a path outside this store or one that
    /// traverses a symbolic link, and an I/O error when a confined read fails.
    pub fn read(&self, path: &Path) -> HermesResult<Option<ImageInput>> {
        read_retained_tool_image(&self.root, path)
    }

    /// Read one retained tool image while preserving its saved detail hint.
    ///
    /// # Errors
    ///
    /// Returns a security error for a path outside this store or one that
    /// traverses a symbolic link, and an I/O error when a confined read fails.
    pub fn read_with_detail(
        &self,
        path: &Path,
        detail: Option<&str>,
    ) -> HermesResult<Option<ImageInput>> {
        read_retained_tool_image_with_detail(&self.root, path, detail)
    }

    /// Remove aged `tool_*` files from exactly this profile store.
    ///
    /// # Errors
    ///
    /// Returns a security or I/O error when the store root or one of its
    /// digest directories cannot be inspected safely.
    pub fn sweep_aged(&self, max_age: Duration, now: SystemTime) -> HermesResult<usize> {
        sweep_aged_tool_images(&self.root, max_age, now)
    }
}

/// Retain one native tool image under `root`.
///
/// The bytes are validated, hashed, and atomically published at
/// `<root>/<sha256>/tool_<sha256[:32]>.<ext>`. The returned image is re-encoded
/// from the committed file, so the live request and every later replay carry
/// byte-identical base64.
///
/// # Errors
///
/// Returns a security or I/O error when the root is not a plain directory or
/// the digest directory and retained file cannot be published atomically.
pub fn retain_tool_image(
    root: &Path,
    image: &ImageInput,
) -> HermesResult<Option<RetainedToolImage>> {
    let Ok(bytes) = image.decoded_bytes() else {
        return Ok(None);
    };
    if bytes.is_empty() || bytes.len() > MAX_IMAGE_BYTES {
        return Ok(None);
    }
    let Some(extension) = tool_image_extension(&image.media_type) else {
        return Ok(None);
    };
    let digest = Redactor::sha256_hex(&bytes);
    let file_name = tool_image_file_name(&digest, extension);
    let path = root.join(&digest).join(&file_name);
    let Some(hint) = tool_image_hint_with_detail(&path, image.detail.as_deref()) else {
        return Ok(None);
    };
    ensure_plain_store_root(root)?;
    let policy = PathPolicy::new(root)?;
    let relative = Path::new(&digest).join(&file_name);
    match std::fs::symlink_metadata(&path) {
        Ok(meta) => {
            if PathPolicy::metadata_is_link_or_reparse(&meta) || !meta.is_file() {
                return Err(HermesError::Security(
                    "retained tool image entry must be a plain regular file".to_owned(),
                ));
            }
            // A kept copy whose bytes no longer match the digest is never
            // overwritten: the live result falls back to text, and the changed
            // file can never reach the model from a later replay either.
            let Some(retained) =
                read_retained_tool_image_with_detail(root, &path, image.detail.as_deref())?
            else {
                return Ok(None);
            };
            // Re-open the verified entry through the confined no-follow walk
            // and restart its age on that exact handle, so a pathname swapped
            // for a symbolic link between the read and the timestamp can never
            // redirect the update outside the profile store.
            let _ = refresh_modified_time(&policy, &relative);
            return Ok(Some(RetainedToolImage {
                path,
                image: retained,
                digest,
                hint,
            }));
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    policy.write_atomic(&relative, &bytes, true)?;
    let Some(retained) =
        read_retained_tool_image_with_detail(root, &path, image.detail.as_deref())?
    else {
        return Err(HermesError::Security(
            "retained tool image vanished after publication".to_owned(),
        ));
    };
    Ok(Some(RetainedToolImage {
        path,
        image: retained,
        digest,
        hint,
    }))
}

/// Read one retained tool image from exactly `root`.
///
/// The path must resolve to a plain regular file exactly two components below
/// the root, its directory must be a full lowercase SHA-256 digest, its file
/// name must carry the first 32 digest characters, and the bytes must re-hash
/// to that digest. Any other shape returns `Ok(None)`; a symbolic link or an
/// escaping component is refused with [`HermesError::Security`].
///
/// # Errors
///
/// Returns a security error for a path outside `root` or one that traverses a
/// symbolic link, and an I/O error when a confined read fails.
pub fn read_retained_tool_image(root: &Path, path: &Path) -> HermesResult<Option<ImageInput>> {
    read_retained_tool_image_with_detail(root, path, None)
}

/// Read one retained tool image, restoring a saved detail hint.
///
/// The path, confinement, and digest checks are identical to
/// [`read_retained_tool_image`]; `detail` is the parsed `low` / `high` / `auto`
/// value carried by the saved marker, so a replay sends byte-identical pixels
/// with the same provider detail hint as the live capture.
///
/// # Errors
///
/// Returns a security error for a path outside `root` or one that traverses a
/// symbolic link, and an I/O error when a confined read fails.
pub fn read_retained_tool_image_with_detail(
    root: &Path,
    path: &Path,
    detail: Option<&str>,
) -> HermesResult<Option<ImageInput>> {
    ensure_plain_store_root(root)?;
    let policy = PathPolicy::new(root)?;
    let relative = path
        .strip_prefix(policy.root())
        .or_else(|_| path.strip_prefix(root))
        .map_err(|_| {
            HermesError::Security(
                "retained tool image resolves outside its profile store".to_owned(),
            )
        })?;
    let mut components = relative.components();
    let Some(std::path::Component::Normal(digest_os)) = components.next() else {
        return Err(HermesError::Security(
            "retained tool image has no digest directory".to_owned(),
        ));
    };
    let Some(std::path::Component::Normal(name_os)) = components.next() else {
        return Err(HermesError::Security(
            "retained tool image has no file name".to_owned(),
        ));
    };
    if components.next().is_some() {
        return Err(HermesError::Security(
            "retained tool image is nested too deeply".to_owned(),
        ));
    }
    let Some(digest) = digest_os.to_str().filter(|digest| is_sha256_hex(digest)) else {
        return Err(HermesError::Security(
            "retained tool image directory is not a SHA-256 digest".to_owned(),
        ));
    };
    let Some(name) = name_os.to_str() else {
        return Ok(None);
    };
    let Some((name_digest, media_type)) = parse_tool_image_name(name) else {
        return Ok(None);
    };
    if !digest.starts_with(name_digest) {
        return Ok(None);
    }
    let (file, _resolved) = match policy.open_read_resolved(relative) {
        Ok(opened) => opened,
        Err(HermesError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    let metadata = file.metadata()?;
    let length = usize::try_from(metadata.len()).unwrap_or(usize::MAX);
    if !metadata.is_file() || length == 0 || length > MAX_IMAGE_BYTES {
        return Ok(None);
    }
    let mut bytes = Vec::with_capacity(length.min(64 * 1024));
    let mut bounded = file.take(
        u64::try_from(MAX_IMAGE_BYTES)
            .unwrap_or(u64::MAX)
            .saturating_add(1),
    );
    bounded.read_to_end(&mut bytes)?;
    if bytes.is_empty() || bytes.len() > MAX_IMAGE_BYTES {
        return Ok(None);
    }
    if !Redactor::sha256_hex(&bytes).eq_ignore_ascii_case(digest) {
        return Ok(None);
    }
    ImageInput::from_bytes(media_type, &bytes, detail.map(str::to_owned)).map(Some)
}

/// Remove aged `tool_*` files from exactly one profile's `native-inputs` root.
///
/// Only a matching regular file older than `now - max_age` is unlinked; the
/// digest directory is kept so a concurrent capture can publish into it. A
/// symbolic link anywhere at the root or below it is refused or skipped and is
/// never followed. Returns the number of files removed.
///
/// # Errors
///
/// Returns a security or I/O error when the root or one of its digest
/// directories cannot be inspected safely.
pub fn sweep_aged_tool_images(
    root: &Path,
    max_age: Duration,
    now: SystemTime,
) -> HermesResult<usize> {
    match std::fs::symlink_metadata(root) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error.into()),
        Ok(_) => ensure_plain_store_root(root)?,
    }
    let cutoff = now.checked_sub(max_age).unwrap_or(SystemTime::UNIX_EPOCH);
    #[cfg(unix)]
    let policy = PathPolicy::new(root)?;
    #[cfg(unix)]
    {
        let root_fd = policy_root_fd(&policy)?;
        let (digests, _) =
            PathPolicy::read_dir_entries_in_dir_bounded(&root_fd, MAX_SWEEP_ENTRIES)?;
        let mut removed = 0_usize;
        for digest_entry in digests {
            if !digest_entry.is_dir() {
                continue;
            }
            let Some(digest) = digest_entry
                .name()
                .to_str()
                .filter(|name| is_sha256_hex(name))
            else {
                continue;
            };
            let Ok((digest_fd, _)) = policy.open_dir(Path::new(digest)) else {
                continue;
            };
            let (files, _) =
                PathPolicy::read_dir_entries_in_dir_bounded(&digest_fd, MAX_SWEEP_ENTRIES)?;
            for file_entry in files {
                if !file_entry.is_regular_file() || file_entry.modified() >= cutoff {
                    continue;
                }
                let Some(name) = file_entry.name().to_str() else {
                    continue;
                };
                if !is_tool_image_name(name) {
                    continue;
                }
                match PathPolicy::unlink_regular_in_dir(&digest_fd, name) {
                    Ok(true) => removed = removed.saturating_add(1),
                    Ok(false) => {}
                    Err(error) => return Err(error.into()),
                }
            }
        }
        Ok(removed)
    }
    #[cfg(not(unix))]
    {
        let canonical_root = std::fs::canonicalize(root)?;
        let mut removed = 0_usize;
        let digests = match contained_plain_dir(root, &canonical_root) {
            Some(path) => match std::fs::read_dir(&path) {
                Ok(entries) => entries,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
                Err(error) => return Err(error.into()),
            },
            None => return Ok(0),
        };
        for digest_entry in digests.take(MAX_SWEEP_ENTRIES) {
            let digest_entry = digest_entry?;
            let digest_name = digest_entry.file_name();
            let Some(name) = digest_name.to_str() else {
                continue;
            };
            if !is_sha256_hex(name) {
                continue;
            }
            // Re-verify no-follow metadata and root containment immediately
            // before opening the digest directory: a swap to a symbolic link
            // can never redirect the sweep outside this profile store.
            let Some(digest_path) = contained_plain_dir(&digest_entry.path(), &canonical_root)
            else {
                continue;
            };
            let files = match std::fs::read_dir(&digest_path) {
                Ok(entries) => entries,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => return Err(error.into()),
            };
            for file_entry in files.take(MAX_SWEEP_ENTRIES) {
                let file_entry = file_entry?;
                let Some(name) = file_entry.file_name().to_str().map(str::to_owned) else {
                    continue;
                };
                if !is_tool_image_name(&name) {
                    continue;
                }
                let candidate = digest_path.join(&name);
                let Ok(metadata) = std::fs::symlink_metadata(&candidate) else {
                    continue;
                };
                if PathPolicy::metadata_is_link_or_reparse(&metadata)
                    || !metadata.is_file()
                    || metadata.modified()? >= cutoff
                {
                    continue;
                }
                // Re-establish the confined parent immediately before the
                // unlink and inspect the exact target once more.
                let Some(parent) = contained_plain_dir(&digest_path, &canonical_root) else {
                    continue;
                };
                let target = parent.join(&name);
                let Ok(metadata) = std::fs::symlink_metadata(&target) else {
                    continue;
                };
                if PathPolicy::metadata_is_link_or_reparse(&metadata)
                    || !metadata.is_file()
                    || metadata.modified()? >= cutoff
                {
                    continue;
                }
                match std::fs::remove_file(&target) {
                    Ok(()) => removed = removed.saturating_add(1),
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => return Err(error.into()),
                }
            }
        }
        Ok(removed)
    }
}

/// Resolve one no-follow directory that stays under `canonical_root`.
///
/// The metadata check happens immediately before the caller opens the returned
/// canonical path, so a component swapped for a symbolic link after the check
/// is either refused here or canonicalizes outside the profile store and is
/// refused by the containment test.
#[cfg(not(unix))]
fn contained_plain_dir(path: &Path, canonical_root: &Path) -> Option<PathBuf> {
    let meta = std::fs::symlink_metadata(path).ok()?;
    if PathPolicy::metadata_is_link_or_reparse(&meta) || !meta.is_dir() {
        return None;
    }
    let canonical = std::fs::canonicalize(path).ok()?;
    canonical.starts_with(canonical_root).then_some(canonical)
}

/// One parsed saved native-image hint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ToolImageHint<'a> {
    /// Path named by the hint, exactly as saved.
    pub path: &'a str,
    /// Optional provider detail hint (`auto`, `low`, or `high`).
    pub detail: Option<&'a str>,
}

/// Build the saved hint for one retained tool image path.
///
/// Returns `None` when the platform path contains a line break, which would
/// make the one-line hint ambiguous.
#[must_use]
pub fn tool_image_hint(path: &Path) -> Option<String> {
    tool_image_hint_with_detail(path, None)
}

/// Build the saved hint for one retained tool image path with its detail hint.
///
/// A `low` / `high` / `auto` detail is encoded inside the hint so a rebuilt
/// turn restores the exact provider hint the live capture used. Other values
/// are rejected, keeping the saved marker unambiguous.
#[must_use]
pub fn tool_image_hint_with_detail(path: &Path, detail: Option<&str>) -> Option<String> {
    let display = path.to_string_lossy();
    if display.contains('\n') || display.contains('\r') {
        return None;
    }
    let Some(detail) = detail else {
        return Some(format!("{TOOL_IMAGE_HINT_PREFIX}{display}]"));
    };
    if !matches!(detail, "auto" | "low" | "high") {
        return None;
    }
    Some(format!(
        "{TOOL_IMAGE_HINT_PREFIX}{display} (detail: {detail})]"
    ))
}

/// Return the path named by one saved native image hint line.
#[must_use]
pub fn parse_tool_image_hint(line: &str) -> Option<&str> {
    parse_tool_image_hint_parts(line).map(|hint| hint.path)
}

/// Return the path and optional detail named by one saved native image hint.
#[must_use]
pub fn parse_tool_image_hint_parts(line: &str) -> Option<ToolImageHint<'_>> {
    let inner = line
        .strip_prefix(TOOL_IMAGE_HINT_PREFIX)
        .or_else(|| line.strip_prefix(TOOL_IMAGE_HINT_PREFIX_LEGACY))?
        .strip_suffix(']')?;
    if inner.is_empty() || inner.contains('\n') || inner.contains('\r') {
        return None;
    }
    if let Some((path, detail)) = inner.rsplit_once(" (detail: ")
        && let Some(detail) = detail.strip_suffix(')')
        && !path.is_empty()
        && matches!(detail, "auto" | "low" | "high")
    {
        return Some(ToolImageHint {
            path,
            detail: Some(detail),
        });
    }
    Some(ToolImageHint {
        path: inner,
        detail: None,
    })
}

/// Whether `name` is exactly a retained `tool_*` image file name.
#[must_use]
pub fn is_tool_image_name(name: &str) -> bool {
    parse_tool_image_name(name).is_some()
}

/// Extension selected for one supported image media type.
fn tool_image_extension(media_type: &str) -> Option<&'static str> {
    match media_type {
        "image/png" => Some("png"),
        "image/jpeg" => Some("jpg"),
        "image/gif" => Some("gif"),
        "image/webp" => Some("webp"),
        _ => None,
    }
}

/// Build `tool_<digest[:32]>.<extension>` from a full digest.
fn tool_image_file_name(digest: &str, extension: &str) -> String {
    let prefix = digest.get(..TOOL_IMAGE_DIGEST_HEX_LEN).unwrap_or(digest);
    format!("{TOOL_IMAGE_PREFIX}{prefix}.{extension}")
}

/// Split one retained file name into its 32-hex digest prefix and media type.
fn parse_tool_image_name(name: &str) -> Option<(&str, &'static str)> {
    let rest = name.strip_prefix(TOOL_IMAGE_PREFIX)?;
    let (digest, extension) = rest.rsplit_once('.')?;
    if digest.len() != TOOL_IMAGE_DIGEST_HEX_LEN
        || !digest.bytes().all(|byte| byte.is_ascii_hexdigit())
        || !digest.bytes().all(|byte| !byte.is_ascii_uppercase())
    {
        return None;
    }
    let media_type = match extension {
        "png" => "image/png",
        "jpg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        _ => return None,
    };
    Some((digest, media_type))
}

/// Whether `value` is one lowercase hexadecimal SHA-256 digest.
fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Restart a retained file's age without changing its bytes.
///
/// The file is re-opened through the policy's no-follow component walk, so the
/// timestamp is set on the exact verified handle rather than a pathname that a
/// concurrent swap could redirect.
fn refresh_modified_time(policy: &PathPolicy, relative: &Path) -> HermesResult<()> {
    let (file, _) = policy.open_read_resolved(relative)?;
    file.set_times(std::fs::FileTimes::new().set_modified(SystemTime::now()))?;
    Ok(())
}

/// Refuse a root that is a symbolic link, a reparse point, or not a directory.
fn ensure_plain_store_root(root: &Path) -> HermesResult<()> {
    match std::fs::symlink_metadata(root) {
        Ok(meta) => {
            if PathPolicy::metadata_is_link_or_reparse(&meta) || !meta.is_dir() {
                return Err(HermesError::Security(
                    "native-inputs root must be a plain directory".to_owned(),
                ));
            }
            Ok(())
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            hermes_core::ensure_private_dir(root)?;
            let meta = std::fs::symlink_metadata(root)?;
            if PathPolicy::metadata_is_link_or_reparse(&meta) || !meta.is_dir() {
                return Err(HermesError::Security(
                    "native-inputs root must be a plain directory".to_owned(),
                ));
            }
            Ok(())
        }
        Err(error) => Err(error.into()),
    }
}

/// Open the policy's pinned root descriptor for a bounded root enumeration.
#[cfg(unix)]
fn policy_root_fd(policy: &PathPolicy) -> HermesResult<std::os::fd::OwnedFd> {
    policy.open_dir(Path::new(".")).map(|(fd, _)| fd)
}

#[cfg(all(test, unix))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::fs;
    use std::os::unix::fs::symlink;

    use hermes_core::HermesHome;

    use super::*;

    fn png(shade: u8) -> ImageInput {
        ImageInput::from_bytes(
            "image/png",
            &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, shade],
            None,
        )
        .unwrap()
    }

    #[test]
    fn a_retained_tool_image_replays_byte_identically() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().join("native-inputs");
        let retained = retain_tool_image(&root, &png(7)).unwrap().unwrap();
        assert!(retained.path().starts_with(&root));
        assert_eq!(retained.image(), &png(7));
        assert!(retained.hint().starts_with(TOOL_IMAGE_HINT_PREFIX));
        let replayed = read_retained_tool_image(&root, retained.path())
            .unwrap()
            .unwrap();
        assert_eq!(replayed, png(7));
    }

    #[test]
    fn a_changed_kept_copy_is_never_returned() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().join("native-inputs");
        let retained = retain_tool_image(&root, &png(1)).unwrap().unwrap();
        fs::write(retained.path(), [0x89, b'P', b'N', b'G', 9]).unwrap();
        assert!(
            read_retained_tool_image(&root, retained.path())
                .unwrap()
                .is_none()
        );
        assert!(retain_tool_image(&root, &png(1)).unwrap().is_none());
    }

    #[test]
    fn a_symlinked_root_or_file_is_refused() {
        let directory = tempfile::tempdir().unwrap();
        let real = directory.path().join("real");
        fs::create_dir_all(&real).unwrap();
        let linked = directory.path().join("native-inputs");
        symlink(&real, &linked).unwrap();
        assert!(matches!(
            retain_tool_image(&linked, &png(2)),
            Err(HermesError::Security(_))
        ));

        let root = directory.path().join("plain");
        let retained = retain_tool_image(&root, &png(3)).unwrap().unwrap();
        let outside = directory.path().join("outside.png");
        fs::write(&outside, [0x89, b'P', b'N', b'G', 4]).unwrap();
        fs::remove_file(retained.path()).unwrap();
        symlink(&outside, retained.path()).unwrap();
        assert!(read_retained_tool_image(&root, retained.path()).is_err());
    }

    #[test]
    fn the_age_sweep_is_profile_scoped_and_refuses_links() {
        let first_root = tempfile::tempdir().unwrap();
        let second_root = tempfile::tempdir().unwrap();
        let home = HermesHome::new(first_root.path(), "default").unwrap();
        let first = ToolImageStore::for_home(&home);
        let second = ToolImageStore::new(second_root.path().join("native-inputs"));
        let old = first.retain(&png(4)).unwrap().unwrap();
        let fresh = first.retain(&png(5)).unwrap().unwrap();
        let other = second.retain(&png(6)).unwrap().unwrap();
        let old_time = SystemTime::now() - Duration::from_hours(25);
        fs::File::options()
            .write(true)
            .open(old.path())
            .unwrap()
            .set_times(fs::FileTimes::new().set_modified(old_time))
            .unwrap();
        let removed = first
            .sweep_aged(
                Duration::from_secs(MEDIA_CACHE_MAX_AGE_HOURS * 3600),
                SystemTime::now(),
            )
            .unwrap();
        assert_eq!(removed, 1);
        assert!(!old.path().exists());
        assert!(fresh.path().exists());
        assert!(other.path().exists(), "another profile store is untouched");
    }

    #[test]
    fn hints_parse_only_well_formed_lines() {
        let hint = tool_image_hint(Path::new("/tmp/native-inputs/a/tool_x.png")).unwrap();
        assert_eq!(
            parse_tool_image_hint(&hint),
            Some("/tmp/native-inputs/a/tool_x.png")
        );
        let detailed =
            tool_image_hint_with_detail(Path::new("/tmp/native-inputs/a/tool_x.png"), Some("high"))
                .unwrap();
        assert_eq!(
            parse_tool_image_hint_parts(&detailed),
            Some(ToolImageHint {
                path: "/tmp/native-inputs/a/tool_x.png",
                detail: Some("high"),
            })
        );
        assert_eq!(
            tool_image_hint_with_detail(Path::new("/tmp/x"), Some("huge")),
            None
        );
        assert_eq!(parse_tool_image_hint("contact sheet"), None);
        assert!(is_tool_image_name(
            "tool_0123456789abcdef0123456789abcdef.png"
        ));
        assert!(!is_tool_image_name(
            "tool_0123456789ABCDEF0123456789abcdef.png"
        ));
        assert!(!is_tool_image_name(
            "api_0123456789abcdef0123456789abcdef.png"
        ));
    }

    #[test]
    fn the_saved_detail_hint_survives_retention_and_replay() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().join("native-inputs");
        let image = ImageInput::from_bytes(
            "image/png",
            &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 11],
            Some("low".to_owned()),
        )
        .unwrap();
        let retained = retain_tool_image(&root, &image).unwrap().unwrap();
        assert_eq!(retained.image().detail.as_deref(), Some("low"));
        let parsed = parse_tool_image_hint_parts(retained.hint()).unwrap();
        assert_eq!(parsed.detail, Some("low"));
        let replayed = read_retained_tool_image_with_detail(&root, retained.path(), parsed.detail)
            .unwrap()
            .unwrap();
        assert_eq!(replayed, image);
    }
}
