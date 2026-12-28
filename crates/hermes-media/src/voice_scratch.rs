//! Scratch directories for voice and speech output, never the OS temp dir.
//!
//! Voice recordings, CLI voice replies, TUI speech, gateway auto-TTS and
//! platform acknowledgements used to write one fixed `hermes_voice` directory
//! under the OS temp dir. Hermes points its own scratch dir at `TMPDIR` by
//! default, but a user-exported `TMPDIR` is often the shared `/tmp`: there a
//! fixed-name directory may already exist and belong to another account, and a
//! deployment that confines writes to `HERMES_WRITE_SAFE_ROOT` refuses every
//! path outside it, which broke each speech path at once.
//!
//! Both resolvers answer from the Hermes home on every call, so a long-lived
//! backend follows the active profile:
//!
//! - [`voice_recordings_dir`] is `<HERMES_HOME>/cache/hermes_voice`, created
//!   with the home-directory permission policy (owner-only by default);
//! - [`tts_scratch_dir`] is the profile's audio cache dir, or the first safe
//!   root's `cache/hermes_voice` when the home sits outside the configured
//!   write-safe roots.
//!
//! Neither resolver reads the temp dir, so there is no temp-dir fallback.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::path::{Component, Path, PathBuf};

use hermes_core::paths::user_home_dir;
use hermes_core::{HermesError, HermesHome, HermesResult, ensure_private_dir};

/// Environment variable holding the list of roots Hermes may write inside.
pub const WRITE_SAFE_ROOT_ENV: &str = "HERMES_WRITE_SAFE_ROOT";

/// Leaf name of the voice scratch tree under a home or a safe root.
pub const VOICE_SCRATCH_DIRNAME: &str = "hermes_voice";

/// Lexically normalize `path`: drop `.` segments and resolve `..` against the
/// segments before it. A `..` with nothing to resolve against (a relative path
/// climbing above its start) leaves `path` as written.
#[must_use]
pub fn normalize_lexical(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    return path.to_path_buf();
                }
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

/// True when `path` is `root` itself or lies below it, comparing normalized
/// path components (so a sibling that merely shares a prefix is outside).
#[must_use]
pub fn path_within_root(path: &Path, root: &Path) -> bool {
    let path = normalize_lexical(path);
    let root = normalize_lexical(root);
    path == root || path.starts_with(&root)
}

/// Expand a leading `~` of a root entry to the user's home directory.
fn expand_home(entry: &str) -> PathBuf {
    let Some(rest) = entry.strip_prefix('~') else {
        return PathBuf::from(entry);
    };
    let home_shorthand = rest.is_empty() || rest.starts_with(['/', '\\']);
    if !home_shorthand {
        // `~user` names another account; leave it for the filesystem to refuse.
        return PathBuf::from(entry);
    }
    match user_home_dir() {
        Ok(home) if rest.is_empty() => home,
        Ok(home) => home.join(rest.trim_start_matches(['/', '\\'])),
        Err(_) => PathBuf::from(entry),
    }
}

/// Parse a write-safe root list in the `HERMES_WRITE_SAFE_ROOT` spelling:
/// `:`-separated on Unix, `;` on Windows, with blank entries skipped.
#[must_use]
pub fn parse_safe_write_roots(raw: &str) -> BTreeSet<PathBuf> {
    let separator = if cfg!(windows) { ';' } else { ':' };
    raw.split(separator)
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
        .map(expand_home)
        .collect()
}

/// The write-safe roots configured for this process, or none.
#[must_use]
pub fn safe_write_roots() -> BTreeSet<PathBuf> {
    parse_safe_write_roots(&std::env::var(WRITE_SAFE_ROOT_ENV).unwrap_or_default())
}

/// The directory a voice-mode recording is written to, created with the
/// home-directory permission policy (owner-only by default).
///
/// Resolved on every call, so a long-lived TUI or desktop backend follows the
/// active profile instead of a directory computed once at start.
pub fn voice_recordings_dir(home: &HermesHome) -> HermesResult<PathBuf> {
    let dir = home.cache_dir().join(VOICE_SCRATCH_DIRNAME);
    ensure_private_dir(&dir)?;
    Ok(dir)
}

/// A timestamped `recording_<stamp>.<ext>` path inside `dir`.
///
/// `stamp` and `ext` may hold only ASCII letters, digits, `_`, `-` and `.`, so
/// neither can add a path separator or climb out of the recording directory.
pub fn recording_path(dir: &Path, stamp: &str, ext: &str) -> HermesResult<PathBuf> {
    let safe = |part: &str| {
        !part.is_empty()
            && part
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
            && !part.starts_with('.')
            && !part.ends_with('.')
    };
    if !safe(stamp) || !safe(ext) {
        return Err(HermesError::Validation(
            "recording stamp and extension may hold only letters, digits, '_', '-' and '.'"
                .to_owned(),
        ));
    }
    Ok(dir.join(format!("recording_{stamp}.{ext}")))
}

/// Where Hermes's own synthesis writes: the profile's audio cache dir, or the
/// first safe root's `cache/hermes_voice` when the home sits outside every
/// configured write-safe root. The path is chosen without touching the disk.
#[must_use]
pub fn tts_scratch_path(home: &HermesHome, safe_roots: &BTreeSet<PathBuf>) -> PathBuf {
    let scratch = home.cache_dir().join("audio");
    let inside = safe_roots
        .iter()
        .any(|root| path_within_root(&scratch, root));
    match safe_roots.iter().next() {
        Some(first) if !inside => first.join("cache").join(VOICE_SCRATCH_DIRNAME),
        _ => scratch,
    }
}

/// Create and return the directory described by [`tts_scratch_path`], with the
/// home-directory permission policy.
pub fn tts_scratch_dir(home: &HermesHome, safe_roots: &BTreeSet<PathBuf>) -> HermesResult<PathBuf> {
    let dir = tts_scratch_path(home, safe_roots);
    ensure_private_dir(&dir)?;
    Ok(dir)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::{
        normalize_lexical, parse_safe_write_roots, path_within_root, recording_path,
        safe_write_roots, tts_scratch_dir, tts_scratch_path, voice_recordings_dir,
    };
    use std::collections::BTreeSet;
    use std::path::{Path, PathBuf};

    use hermes_core::paths::user_home_dir;
    use hermes_core::{HermesError, HermesHome};

    fn hermes_home(root: &std::path::Path) -> HermesHome {
        HermesHome::new(root, "default").unwrap()
    }

    #[test]
    fn recordings_land_under_hermes_home_even_when_tmpdir_points_elsewhere() {
        let shared_tmp = tempfile::tempdir().unwrap();
        let home_dir = tempfile::tempdir().unwrap();
        let home = hermes_home(home_dir.path());
        let dir = voice_recordings_dir(&home).unwrap();
        assert!(dir.is_dir());
        assert!(dir.starts_with(home.root()));
        assert!(dir.ends_with("cache/hermes_voice"));
        assert!(!path_within_root(&dir, shared_tmp.path()));
        let recording = recording_path(&dir, "20260925_235900", "wav").unwrap();
        assert_eq!(recording, dir.join("recording_20260925_235900.wav"));
        assert!(recording.starts_with(home.root()));
        assert!(!path_within_root(&recording, shared_tmp.path()));
    }

    #[test]
    fn recording_names_cannot_leave_the_directory() {
        let dir = PathBuf::from("/home/hermes/cache/hermes_voice");
        for (stamp, ext) in [
            ("../escape", "wav"),
            ("ok", "../../x"),
            ("", "wav"),
            ("ok", ""),
            (".hidden", "wav"),
            ("ok", "a/b"),
        ] {
            assert!(
                matches!(
                    recording_path(&dir, stamp, ext),
                    Err(HermesError::Validation(_))
                ),
                "{stamp}.{ext}"
            );
        }
        assert_eq!(
            recording_path(&dir, "t_1-2.3", "mp3").unwrap(),
            dir.join("recording_t_1-2.3.mp3")
        );
    }

    #[test]
    fn auto_tts_output_is_writable_under_the_write_safe_root() {
        let base = tempfile::tempdir().unwrap();
        for home_inside_root in [true, false] {
            let root = base.path().join("opt").join("data");
            let home = if home_inside_root {
                hermes_home(&root)
            } else {
                hermes_home(&base.path().join("home"))
            };
            std::fs::create_dir_all(&root).unwrap();
            let roots: BTreeSet<PathBuf> = BTreeSet::from([root.clone()]);
            let path = tts_scratch_dir(&home, &roots).unwrap();
            assert!(path.is_dir());
            assert!(path_within_root(&path, &root), "{}", path.display());
            if home_inside_root {
                assert_eq!(path, root.join("cache").join("audio"));
            } else {
                assert_eq!(path, root.join("cache").join("hermes_voice"));
            }
        }
    }

    #[test]
    fn without_safe_roots_synthesis_writes_to_the_profile_audio_cache() {
        let home_dir = tempfile::tempdir().unwrap();
        let home = hermes_home(home_dir.path());
        let roots: BTreeSet<PathBuf> = BTreeSet::new();
        assert_eq!(
            tts_scratch_path(&home, &roots),
            home.root().join("cache").join("audio")
        );
        assert!(tts_scratch_dir(&home, &roots).unwrap().is_dir());
    }

    #[test]
    fn root_containment_is_component_wise_and_normalized() {
        let root = PathBuf::from("/opt/data");
        assert!(path_within_root(&root, &root));
        assert!(path_within_root(Path::new("/opt/data/cache/audio"), &root));
        assert!(!path_within_root(Path::new("/opt/datax"), &root));
        assert!(path_within_root(
            Path::new("/opt/data/./cache/../audio"),
            &root
        ));
        assert!(!path_within_root(Path::new("/opt/data/../other"), &root));
        assert_eq!(
            normalize_lexical(Path::new("/a/./b/../c")),
            PathBuf::from("/a/c")
        );
        assert_eq!(
            normalize_lexical(Path::new("../escape")),
            PathBuf::from("../escape")
        );
    }

    #[test]
    fn safe_roots_parse_from_the_list_spelling() {
        let separator = if cfg!(windows) { ';' } else { ':' };
        let raw = format!("/opt/data{separator} /srv/x{separator}{separator}");
        assert_eq!(
            parse_safe_write_roots(&raw),
            BTreeSet::from([PathBuf::from("/opt/data"), PathBuf::from("/srv/x")])
        );
        assert_eq!(
            parse_safe_write_roots("~"),
            BTreeSet::from([user_home_dir().unwrap_or_else(|_| PathBuf::from("~"))])
        );
        assert_eq!(parse_safe_write_roots("~nobody").len(), 1);
        assert!(parse_safe_write_roots("").is_empty());
        assert_eq!(
            safe_write_roots(),
            parse_safe_write_roots(&std::env::var(super::WRITE_SAFE_ROOT_ENV).unwrap_or_default())
        );
    }
}
