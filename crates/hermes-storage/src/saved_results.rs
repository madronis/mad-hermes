//! Saved tool-result identity after a Hermes home moves.
//!
//! A transcript row points at a saved tool result by path, and that path names
//! the home that existed when the result was stored. After a backup is restored
//! somewhere else, the pointer still names the old home even though the file
//! moved along with it. Names carry a digest of the content, so a copy under
//! the current home can prove it is the result the pointer names before it is
//! returned. Session and call identifiers repeat across homes, so the name
//! alone never identifies a file; only matching bytes do. A path that still
//! exists always wins, and results saved before names carried a digest are
//! readable in place only.
//!
//! Both the CLI restore rules and `read_file` use this shared contract: the
//! former to name stored results, the latter to find a relocated result before
//! its normal read.

use std::fs::{self, File};
use std::io::{self, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use hermes_core::{HermesError, HermesHome, HermesResult, SessionId};

/// Cache subdirectories under a home root that hold full tool outputs named by `state.db` rows.
pub const SAVED_TOOL_RESULTS: [&str; 2] = ["spillover", "pruned"];
/// Directory holding saved result subdirectories below a home root.
const CACHE_DIR: &str = "cache";
/// Directory holding archived tool results replaced by projection.
const PRUNED_DIR: &str = "pruned";
/// Maximum bytes of the readable session prefix retained in its directory name.
const SESSION_DIRECTORY_PREFIX_BYTES: usize = 32;
/// Hex characters of the content digest carried by a saved result's name.
const RESULT_DIGEST_HEX_LEN: usize = 16;
/// Hex characters of the optional retry suffix a repeated save appends.
const RETRY_DIGEST_HEX_LEN: usize = 32;
/// Extensions a saved result may carry.
const RESULT_EXTENSIONS: [&str; 2] = ["txt", "json"];

/// Return the session-scoped directory used for recoverable projection archives.
#[must_use]
pub fn projection_archive_dir(home: &Path, session_id: &SessionId) -> PathBuf {
    let mut prefix: String = session_id
        .as_str()
        .bytes()
        .take(SESSION_DIRECTORY_PREFIX_BYTES)
        .map(|byte| {
            if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_') {
                char::from(byte)
            } else {
                '_'
            }
        })
        .collect();
    if prefix.is_empty() || prefix.starts_with('-') {
        prefix.insert(0, 's');
    }
    let digest = Sha256::digest(session_id.as_str().as_bytes());
    let suffix = decode_hex_prefix(digest.as_slice());
    home.join(CACHE_DIR)
        .join(PRUNED_DIR)
        .join(format!("{prefix}-{suffix}"))
}

/// Remove one session's projection archives without traversing linked directories.
///
/// Missing path components are already clean. A linked or non-directory path
/// component refuses deletion so session removal cannot cross its archive root.
pub fn delete_session_projection_archives(
    home: &HermesHome,
    session_id: &SessionId,
) -> HermesResult<()> {
    let cache = home.cache_dir();
    let pruned = cache.join(PRUNED_DIR);
    let archive = projection_archive_dir(home.root(), session_id);
    for directory in [home.root().to_path_buf(), cache, pruned, archive.clone()] {
        match fs::symlink_metadata(&directory) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() || !metadata.is_dir() {
                    return Err(HermesError::Security(
                        "projection archive path must contain only plain directories".to_owned(),
                    ));
                }
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(error.into()),
        }
    }
    // `remove_dir_all` unlinks nested symbolic links instead of following them.
    fs::remove_dir_all(archive)?;
    Ok(())
}

/// A saved tool result pointer parsed from a transcript path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SavedResultPointer {
    /// Home-relative path, optionally with a projection session component.
    pub relative: String,
    /// Lowercase digest recorded in the filename.
    pub digest: String,
}

/// Name a result file after its content so a moved copy can prove its identity.
///
/// The digest is appended before the extension: `call_1.txt` becomes
/// `call_1_<digest>.txt`, and a name without an extension gains the suffix at
/// the end.
#[must_use]
pub fn content_named_filename(filename: &str, content: &[u8]) -> String {
    let digest = content_digest(content);
    let (stem, extension) = split_filename_extension(filename);
    format!("{stem}_{digest}{extension}")
}

/// Split a result filename at its extension, treating leading dots as part of the stem.
fn split_filename_extension(filename: &str) -> (&str, &str) {
    let Some(index) = filename.rfind('.') else {
        return (filename, "");
    };
    let stem = &filename[..index];
    if stem.is_empty() || stem.bytes().all(|byte| byte == b'.') {
        (filename, "")
    } else {
        (stem, &filename[index..])
    }
}

/// The file to read for `pointer`: `resolved` while it exists, else this home's
/// copy of the saved result the pointer names, else `resolved`, which reports
/// the miss.
///
/// A copy counts only when its bytes match the digest in its name. If the
/// current home has no such file, or the bytes differ, the original resolved
/// path is returned so the caller reports the miss at the path the transcript
/// recorded.
#[must_use]
pub fn current_archive_path(pointer: &Path, resolved: &Path, home: &Path) -> PathBuf {
    match open_relocated_saved_result(pointer, resolved, home) {
        Ok(Some((_file, path))) => path,
        _ => resolved.to_path_buf(),
    }
}

/// Open the relocated saved result for `pointer`, if the original path is absent.
///
/// Returns the exact descriptor that was opened once and verified against the
/// content digest, rewound to the start, together with its validated canonical
/// path. Callers must page from that handle instead of reopening by path so the
/// containment proof and digest verification stay bound to the bytes read.
pub fn open_relocated_saved_result(
    pointer: &Path,
    resolved: &Path,
    home: &Path,
) -> HermesResult<Option<(File, PathBuf)>> {
    if resolved.exists() {
        return Ok(None);
    }
    let Some(saved) = saved_result_pointer(pointer) else {
        return Ok(None);
    };
    open_verified_relocated_candidate(home, &saved.relative, &saved.digest)
}

/// Parse the saved-result path out of a transcript pointer, if it carries one.
///
/// Both separator styles are accepted, and the `cache/` segment may follow an
/// older home's absolute prefix. Pruned results may additionally carry one
/// session directory between the saved-result subdirectory and the file.
#[must_use]
pub fn saved_result_pointer(pointer: &Path) -> Option<SavedResultPointer> {
    let text = pointer.to_str()?;
    let normalized = text.replace('\\', "/");
    for (index, _) in normalized.match_indices("cache/") {
        if index > 0 && normalized.as_bytes().get(index - 1) != Some(&b'/') {
            continue;
        }
        let Some(relative) = normalized.get(index..) else {
            continue;
        };
        if let Some(parsed) = parse_saved_result_relative(relative) {
            return Some(parsed);
        }
    }
    None
}

/// Parse one normalized saved-result member with an optional projection session.
fn parse_saved_result_relative(relative: &str) -> Option<SavedResultPointer> {
    let rest = relative.strip_prefix("cache/")?;
    let mut parts = rest.split('/');
    let subdir = parts.next()?;
    let first = parts.next()?;
    let second = parts.next();
    let (session, file) = match (second, parts.next()) {
        (Some(file), None) if subdir == PRUNED_DIR && is_result_component(first) => {
            (Some(first), file)
        }
        (None, None) => (None, first),
        _ => return None,
    };
    if !SAVED_TOOL_RESULTS.contains(&subdir) || !is_result_component(file) {
        return None;
    }
    let (stem, extension) = file.rsplit_once('.')?;
    if !RESULT_EXTENSIONS.contains(&extension) {
        return None;
    }
    let digest = digest_from_stem(stem)?;
    let relative = session.map_or_else(
        || format!("{CACHE_DIR}/{subdir}/{file}"),
        |session| format!("{CACHE_DIR}/{subdir}/{session}/{file}"),
    );
    Some(SavedResultPointer {
        relative,
        digest: digest.to_owned(),
    })
}

/// Extract the content digest that ends a result filename stem.
fn digest_from_stem(stem: &str) -> Option<&str> {
    let (head, tail) = stem.rsplit_once('_')?;
    if is_lower_hex(tail, RETRY_DIGEST_HEX_LEN) {
        let (_, digest) = head.rsplit_once('_')?;
        return is_lower_hex(digest, RESULT_DIGEST_HEX_LEN).then_some(digest);
    }
    is_lower_hex(tail, RESULT_DIGEST_HEX_LEN).then_some(tail)
}

/// Whether `value` is exactly `length` lowercase hexadecimal characters.
fn is_lower_hex(value: &str, length: usize) -> bool {
    value.len() == length
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
}

/// Whether a saved-result or session component is nonempty and filename-safe.
fn is_result_component(value: &str) -> bool {
    !value.is_empty() && !matches!(value, "." | "..") && value.bytes().all(is_result_filename_char)
}

/// Characters a saved result filename may contain before its extension.
fn is_result_filename_char(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-')
}

fn decode_hex_prefix(prefix: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";

    let mut encoded = String::with_capacity(prefix.len() * 2);
    for &byte in prefix {
        encoded.push(char::from(HEX[usize::from(byte >> 4)]));
        encoded.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    encoded
}

/// The first part of a content digest, as carried by a saved result name.
fn content_digest(content: &[u8]) -> String {
    let digest = Sha256::digest(content);
    let bytes = digest.as_slice();
    let end = RESULT_DIGEST_HEX_LEN / 2;
    decode_hex_prefix(bytes.get(..end).unwrap_or(bytes))
}

/// Validate every relocated component, then return the canonical candidate path.
///
/// `home`, every directory below it, and the leaf file are checked with
/// `symlink_metadata`; a linked ancestor is refused before the candidate is
/// hashed or opened. The canonical candidate must stay under the canonical home.
fn validate_relocated_candidate(home: &Path, relative: &str) -> Option<PathBuf> {
    let parts: Vec<_> = relative.split('/').collect();
    let valid_shape = match parts.as_slice() {
        [cache, subdir, file] => {
            *cache == CACHE_DIR && SAVED_TOOL_RESULTS.contains(subdir) && is_result_component(file)
        }
        [cache, subdir, session, file] => {
            *cache == CACHE_DIR
                && *subdir == PRUNED_DIR
                && is_result_component(session)
                && is_result_component(file)
        }
        _ => false,
    };
    if !valid_shape {
        return None;
    }
    let home_meta = fs::symlink_metadata(home).ok()?;
    if home_meta.file_type().is_symlink() || !home_meta.is_dir() {
        return None;
    }
    let part_count = parts.len();
    let mut candidate = home.to_path_buf();
    for (index, part) in parts.into_iter().enumerate() {
        candidate.push(part);
        let metadata = fs::symlink_metadata(&candidate).ok()?;
        if metadata.file_type().is_symlink() {
            return None;
        }
        let valid = if index + 1 == part_count {
            metadata.is_file()
        } else {
            metadata.is_dir()
        };
        if !valid {
            return None;
        }
    }
    let canonical_home = fs::canonicalize(home).ok()?;
    let canonical_candidate = fs::canonicalize(&candidate).ok()?;
    if !canonical_candidate.starts_with(&canonical_home) {
        return None;
    }
    Some(canonical_candidate)
}

/// Open, hash, and verify the relocated candidate, returning that exact handle.
///
/// The canonical path is opened once with `open_regular_nofollow`; the digest is
/// always computed from byte zero of that open file and checked before the
/// handle is rewound and returned for paging. No cache may skip hashing the
/// descriptor being returned.
fn open_verified_relocated_candidate(
    home: &Path,
    relative: &str,
    expected: &str,
) -> HermesResult<Option<(File, PathBuf)>> {
    let Some(candidate) = validate_relocated_candidate(home, relative) else {
        return Ok(None);
    };
    let Some((mut file, metadata)) =
        hermes_core::paths::open_regular_nofollow(&candidate, "saved tool result", false)?
    else {
        return Ok(None);
    };
    let digest = digest_open_file(&mut file, metadata.len())?;
    let after = file.metadata()?;
    if after.len() != metadata.len() {
        return Ok(None);
    }
    if digest.get(..RESULT_DIGEST_HEX_LEN) != Some(expected) {
        return Ok(None);
    }
    file.seek(SeekFrom::Start(0))?;
    Ok(Some((file, candidate)))
}

/// Digest an open file from byte zero, refusing bytes beyond its expected length.
fn digest_open_file(file: &mut File, expected_size: u64) -> HermesResult<String> {
    file.seek(SeekFrom::Start(0))?;
    let limit = usize::try_from(expected_size).unwrap_or(usize::MAX);
    let mut hasher = LimitedSha256::new(limit);
    io::copy(file, &mut hasher)?;
    Ok(hasher.finish())
}

/// SHA-256 writer that refuses bytes beyond the expected file length.
struct LimitedSha256 {
    hasher: Sha256,
    remaining: usize,
}

impl LimitedSha256 {
    fn new(limit: usize) -> Self {
        Self {
            hasher: Sha256::new(),
            remaining: limit,
        }
    }

    fn finish(self) -> String {
        let digest = self.hasher.finalize();
        decode_hex_prefix(digest.as_slice())
    }
}

impl io::Write for LimitedSha256 {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.len() > self.remaining {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "saved tool result grew while hashing",
            ));
        }
        self.remaining -= buf.len();
        self.hasher.update(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::io::Read;
    use std::path::{Path, PathBuf};

    use hermes_core::SessionId;

    use super::{
        content_digest, content_named_filename, current_archive_path, open_relocated_saved_result,
        projection_archive_dir, saved_result_pointer,
    };

    fn digest_of(content: &[u8]) -> String {
        content_digest(content)
    }

    fn pointer_with(name: &str) -> PathBuf {
        PathBuf::from("old-home").join("cache/pruned").join(name)
    }

    #[test]
    fn a_content_named_file_ends_in_the_digest_of_its_bytes() {
        let body = b"full output";
        let digest = digest_of(body);
        assert_eq!(
            content_named_filename("session-a_call-1.txt", body),
            format!("session-a_call-1_{digest}.txt")
        );
        assert_eq!(
            content_named_filename("session-a_call-1", body),
            format!("session-a_call-1_{digest}")
        );
        assert_eq!(
            content_named_filename(".hidden", body),
            format!(".hidden_{digest}")
        );
        assert_eq!(
            content_named_filename("..hidden", body),
            format!("..hidden_{digest}")
        );
        assert_eq!(
            content_named_filename("archive.tar.json", body),
            format!("archive.tar_{digest}.json")
        );
    }

    #[test]
    fn a_retry_suffix_and_the_digest_both_parse() {
        let body = b"retried";
        let digest = digest_of(body);
        let name = content_named_filename("s1_1.txt", body);
        assert_eq!(name, format!("s1_1_{digest}.txt"));
        let parsed = saved_result_pointer(&pointer_with(&name)).unwrap();
        assert_eq!(parsed.relative, format!("cache/pruned/{name}"));
        assert_eq!(parsed.digest, digest);
    }

    #[test]
    fn a_pointer_exposes_its_digest_and_refuses_other_paths() {
        let body = b"payload";
        let name = content_named_filename("session-a_call-1.json", body);
        let parsed = saved_result_pointer(&pointer_with(&name)).unwrap();
        assert_eq!(parsed.relative, format!("cache/pruned/{name}"));
        assert_eq!(parsed.digest, digest_of(body));

        let retry = format!("session-a_call-1_{}_{}.txt", "0".repeat(16), "a".repeat(32));
        let parsed = saved_result_pointer(&pointer_with(&retry)).unwrap();
        assert_eq!(parsed.digest, "0".repeat(16));

        for refused in [
            "cache/pruned/model_catalog.json",
            "cache/spillover/call_1_0123456789ABCDEF.txt",
            "cache/other/call_1_0123456789abcdef.txt",
            "cache/pruned/call_1_0123456789abcdef.bin",
            "cache/pruned/../call_1_0123456789abcdef.txt",
        ] {
            assert!(
                saved_result_pointer(Path::new(refused)).is_none(),
                "{refused}"
            );
        }
    }

    #[test]
    fn an_old_name_without_a_digest_is_readable_in_place_only() {
        let base = tempfile::tempdir().unwrap();
        let home = base.path().join("current-home");
        let relative = "cache/pruned/session-a_call-1.txt";
        let body = "mine line 0\n";
        std::fs::create_dir_all(home.join("cache/pruned")).unwrap();
        std::fs::write(home.join(relative), body).unwrap();
        let pointer = base.path().join("old-home").join(relative);

        assert_eq!(current_archive_path(&pointer, &pointer, &home), pointer);
        assert!(!pointer.exists());

        std::fs::create_dir_all(pointer.parent().unwrap()).unwrap();
        std::fs::write(&pointer, body).unwrap();
        let found = current_archive_path(&pointer, &pointer, &home);
        assert_eq!(found, pointer);
        assert_eq!(std::fs::read_to_string(found).unwrap(), body);
    }

    #[test]
    fn a_moved_result_reads_back_from_the_current_home() {
        for (subdir, extension) in [("spillover", "txt"), ("pruned", "json")] {
            let base = tempfile::tempdir().unwrap();
            let old = base.path().join("old-home");
            let new = base.path().join("new-home");
            let body = format!("mine line 0\n{extension} line 1\n");
            let name =
                content_named_filename(&format!("session-a_call-1.{extension}"), body.as_bytes());
            let relative = format!("cache/{subdir}/{name}");
            let path = old.join(&relative);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, &body).unwrap();
            let pointer = path.clone();
            std::fs::rename(&old, &new).unwrap();

            let found = current_archive_path(&pointer, &pointer, &new);
            assert_eq!(found, std::fs::canonicalize(new.join(&relative)).unwrap());
            assert_eq!(std::fs::read_to_string(found).unwrap(), body);
        }
    }

    #[test]
    fn a_session_scoped_projection_result_reads_back_after_a_home_move() {
        let base = tempfile::tempdir().unwrap();
        let old = base.path().join("old-home");
        let new = base.path().join("new-home");
        let body = b"projection output\n";
        let name = content_named_filename("tool-result-1.txt", body);
        let session = SessionId("projection/session".to_owned());
        let relative = projection_archive_dir(Path::new(""), &session)
            .join(&name)
            .to_string_lossy()
            .into_owned();
        let path = old.join(&relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, body).unwrap();
        let pointer = path.clone();

        let parsed = saved_result_pointer(&pointer).unwrap();
        assert_eq!(parsed.relative, relative.replace('\\', "/"));
        std::fs::rename(&old, &new).unwrap();
        let found = current_archive_path(&pointer, &pointer, &new);
        assert_eq!(found, std::fs::canonicalize(new.join(&relative)).unwrap());
        assert_eq!(std::fs::read(found).unwrap(), body);
    }

    #[test]
    fn a_relocated_result_handle_reads_the_exact_verified_bytes() {
        let base = tempfile::tempdir().unwrap();
        let old = base.path().join("old-home");
        let new = base.path().join("new-home");
        let body = b"mine line 0\nverified bytes\n";
        let name = content_named_filename("session-a_call-1.txt", body);
        let relative = format!("cache/spillover/{name}");
        let path = old.join(&relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, body).unwrap();
        let pointer = path.clone();
        std::fs::rename(&old, &new).unwrap();

        let (mut file, canonical) = open_relocated_saved_result(&pointer, &pointer, &new)
            .unwrap()
            .unwrap();
        assert_eq!(
            canonical,
            std::fs::canonicalize(new.join(&relative)).unwrap()
        );
        let mut read = Vec::new();
        file.read_to_end(&mut read).unwrap();
        assert_eq!(read.as_slice(), body);
    }

    #[test]
    fn a_path_that_still_exists_wins_over_the_current_home() {
        for subdir in ["spillover", "pruned"] {
            let base = tempfile::tempdir().unwrap();
            let home = base.path().join("current-home");
            let body = "mine line 0\n";
            let name = content_named_filename("session-a_call-1.txt", body.as_bytes());
            let relative = format!("cache/{subdir}/{name}");
            let pointer = base.path().join("old-home").join(&relative);
            std::fs::create_dir_all(pointer.parent().unwrap()).unwrap();
            std::fs::write(&pointer, body).unwrap();
            let candidate = home.join(&relative);
            std::fs::create_dir_all(candidate.parent().unwrap()).unwrap();
            std::fs::write(&candidate, "someone else").unwrap();

            assert_eq!(current_archive_path(&pointer, &pointer, &home), pointer);
        }
    }

    #[test]
    fn a_same_named_file_with_other_bytes_is_not_returned() {
        for subdir in ["spillover", "pruned"] {
            let base = tempfile::tempdir().unwrap();
            let home = base.path().join("current-home");
            let original = "mine line 0\n";
            let name = content_named_filename("session-a_call-1.txt", original.as_bytes());
            let relative = format!("cache/{subdir}/{name}");
            let pointer = base.path().join("old-home").join(&relative);
            let candidate = home.join(&relative);
            std::fs::create_dir_all(candidate.parent().unwrap()).unwrap();
            std::fs::write(&candidate, "someone else").unwrap();

            let found = current_archive_path(&pointer, &pointer, &home);
            assert_eq!(found, pointer);
            assert!(!found.exists());
        }
    }

    #[test]
    fn a_same_size_same_mtime_replacement_is_rejected_after_a_primed_lookup() {
        for subdir in ["spillover", "pruned"] {
            let base = tempfile::tempdir().unwrap();
            let home = base.path().join("current-home");
            let body = "mine line 0\n";
            let replacement = "evil line 0\n";
            assert_eq!(body.len(), replacement.len());
            let name = content_named_filename("session-a_call-1.txt", body.as_bytes());
            let relative = format!("cache/{subdir}/{name}");
            let pointer = base.path().join("old-home").join(&relative);
            let candidate = home.join(&relative);
            std::fs::create_dir_all(candidate.parent().unwrap()).unwrap();
            std::fs::write(&candidate, body).unwrap();
            let original_mtime = std::fs::metadata(&candidate).unwrap().modified().unwrap();

            let (mut file, _canonical) = open_relocated_saved_result(&pointer, &pointer, &home)
                .unwrap()
                .unwrap();
            let mut verified = String::new();
            file.read_to_string(&mut verified).unwrap();
            assert_eq!(verified, body);

            std::fs::write(&candidate, replacement).unwrap();
            let replacement_file = std::fs::OpenOptions::new()
                .write(true)
                .open(&candidate)
                .unwrap();
            replacement_file.set_modified(original_mtime).unwrap();
            let replaced = std::fs::metadata(&candidate).unwrap();
            assert_eq!(replaced.len(), u64::try_from(body.len()).unwrap());
            assert_eq!(replaced.modified().unwrap(), original_mtime);

            assert!(
                open_relocated_saved_result(&pointer, &pointer, &home)
                    .unwrap()
                    .is_none()
            );
            assert_eq!(current_archive_path(&pointer, &pointer, &home), pointer);
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_candidate_is_not_returned() {
        use std::os::unix::fs::symlink;

        for subdir in ["spillover", "pruned"] {
            let base = tempfile::tempdir().unwrap();
            let home = base.path().join("current-home");
            let outside = base.path().join("outside.txt");
            let body = "mine line 0\n";
            let name = content_named_filename("session-a_call-1.txt", body.as_bytes());
            let relative = format!("cache/{subdir}/{name}");
            let candidate = home.join(&relative);
            std::fs::create_dir_all(candidate.parent().unwrap()).unwrap();
            std::fs::write(&outside, body).unwrap();
            symlink(&outside, candidate).unwrap();
            let pointer = base.path().join("old-home").join(&relative);

            assert_eq!(current_archive_path(&pointer, &pointer, &home), pointer);
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_result_parent_is_not_followed() {
        use std::os::unix::fs::symlink;

        for subdir in ["spillover", "pruned"] {
            let base = tempfile::tempdir().unwrap();
            let home = base.path().join("current-home");
            let outside = base.path().join("outside");
            let body = "mine line 0\n";
            let name = content_named_filename("session-a_call-1.txt", body.as_bytes());
            let relative = format!("cache/{subdir}/{name}");
            std::fs::create_dir_all(&outside).unwrap();
            std::fs::write(outside.join(&name), body).unwrap();
            std::fs::create_dir_all(home.join("cache")).unwrap();
            symlink(&outside, home.join("cache").join(subdir)).unwrap();
            let pointer = base.path().join("old-home").join(&relative);

            assert_eq!(current_archive_path(&pointer, &pointer, &home), pointer);
        }
    }
}
