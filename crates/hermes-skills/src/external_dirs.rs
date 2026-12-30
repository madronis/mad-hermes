//! Resolve `skills.external_dirs` without pinning a retargeted symlink.
//!
//! Only the config parse is cached. Expansion, symlink resolution, and the
//! directory check run on every call, so an installer can switch a `current`
//! symlink to a new generation (or create a directory after the first scan)
//! and a running gateway sees the new target without a restart.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

use hermes_core::HermesHome;

/// Largest config file read while extracting `skills.external_dirs`.
const MAX_CONFIG_BYTES: u64 = 4 * 1024 * 1024;

/// Resolve the profile's configured external skill directories that exist now.
///
/// This is the standalone probe for callers that are not a [`crate::SkillManager`].
#[must_use]
pub fn external_skills_dirs(home: &HermesHome) -> Vec<PathBuf> {
    ExternalDirsCache::default().resolve(&home.config_file(), home.root(), &home.skills_dir())
}

/// Upstream-compatible spelling for [`external_skills_dirs`].
#[must_use]
pub fn get_external_skills_dirs(home: &HermesHome) -> Vec<PathBuf> {
    external_skills_dirs(home)
}

/// Identity of one parsed config file.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ConfigIdentity {
    len: u64,
    modified: Option<SystemTime>,
}

/// Expanded entries from one unchanged config file.
#[derive(Debug, Clone)]
struct CachedEntries {
    identity: ConfigIdentity,
    entries: Vec<PathBuf>,
}

/// Parse cache for external skill directories.
#[derive(Debug, Default)]
pub(crate) struct ExternalDirsCache {
    parsed: Mutex<Option<CachedEntries>>,
}

impl ExternalDirsCache {
    /// Resolve the configured external directories that exist now.
    ///
    /// The returned paths are canonical and deduplicated, and the local skills
    /// directory is omitted. A missing, oversized, or malformed config yields
    /// no external directories.
    pub(crate) fn resolve(
        &self,
        config_file: &Path,
        hermes_home: &Path,
        local_skills: &Path,
    ) -> Vec<PathBuf> {
        let entries = self.expanded_entries(config_file, hermes_home);
        let local =
            std::fs::canonicalize(local_skills).unwrap_or_else(|_| local_skills.to_path_buf());
        let mut resolved = Vec::new();
        for entry in entries {
            // An entry that goes through a link this process may not follow (e.g.
            // WinError 448 untrusted mount point) is skipped, never fatal.
            let Ok(path) = std::fs::canonicalize(&entry) else {
                tracing::debug!(
                    entry = %entry.display(),
                    "skipping unreadable external skills dir"
                );
                continue;
            };
            if path == local || resolved.contains(&path) || !path.is_dir() {
                continue;
            }
            resolved.push(path);
        }
        resolved
    }

    /// Return expanded entries, reparsing only when the config file changed.
    fn expanded_entries(&self, config_file: &Path, hermes_home: &Path) -> Vec<PathBuf> {
        let Ok(metadata) = std::fs::metadata(config_file) else {
            return Vec::new();
        };
        if !metadata.is_file() || metadata.len() > MAX_CONFIG_BYTES {
            return Vec::new();
        }
        let identity = ConfigIdentity {
            len: metadata.len(),
            modified: metadata.modified().ok(),
        };
        let mut parsed = self
            .parsed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = parsed.as_ref()
            && cached.identity == identity
        {
            return cached.entries.clone();
        }
        let entries = std::fs::read(config_file)
            .ok()
            .and_then(|bytes| parse_external_dirs(&bytes))
            .map_or_default(|entries| {
                entries
                    .iter()
                    .filter_map(|entry| expand_entry(entry, hermes_home))
                    .collect::<Vec<_>>()
            });
        *parsed = Some(CachedEntries {
            identity,
            entries: entries.clone(),
        });
        entries
    }
}

/// Parse the `skills.external_dirs` scalar or sequence from YAML bytes.
fn parse_external_dirs(bytes: &[u8]) -> Option<Vec<String>> {
    let text = std::str::from_utf8(bytes).ok()?;
    let document: serde_yaml_ng::Value = serde_yaml_ng::from_str(text).ok()?;
    let skills = document.get("skills")?;
    let raw = skills.get("external_dirs")?;
    let mut entries = match raw {
        serde_yaml_ng::Value::String(entry) => vec![entry.clone()],
        serde_yaml_ng::Value::Sequence(sequence) => sequence
            .iter()
            .filter_map(serde_yaml_ng::Value::as_str)
            .map(str::to_owned)
            .collect(),
        _ => return Some(Vec::new()),
    };
    entries.retain(|entry| !entry.trim().is_empty());
    Some(entries)
}

/// Expand `~` and `$VAR`/`${VAR}`, then anchor a relative entry at HERMES_HOME.
fn expand_entry(raw: &str, hermes_home: &Path) -> Option<PathBuf> {
    let raw = raw.trim();
    if raw.is_empty() {
        return None;
    }
    let expanded = expand_environment(&expand_home(raw));
    let path = PathBuf::from(expanded);
    Some(if path.is_absolute() {
        path
    } else {
        hermes_home.join(path)
    })
}

/// Expand a leading `~` to the user's home directory.
fn expand_home(raw: &str) -> String {
    if raw != "~" && !raw.starts_with("~/") && !raw.starts_with("~\\") {
        return raw.to_owned();
    }
    let Some(home) = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|home| !home.is_empty())
    else {
        return raw.to_owned();
    };
    let rest = raw.get(1..).unwrap_or_default();
    format!("{}{rest}", PathBuf::from(home).display())
}

/// Expand `$VAR` and `${VAR}` with the process environment.
fn expand_environment(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut expanded = String::with_capacity(raw.len());
    let mut index = 0_usize;
    while index < bytes.len() {
        if bytes[index] != b'$' {
            let Some(character) = raw.get(index..).and_then(|rest| rest.chars().next()) else {
                break;
            };
            expanded.push(character);
            index = index.saturating_add(character.len_utf8());
            continue;
        }
        let start = index.saturating_add(1);
        let (name, next) = if bytes.get(start) == Some(&b'{') {
            let name_start = start.saturating_add(1);
            let Some(relative_end) = raw.get(name_start..).and_then(|rest| rest.find('}')) else {
                expanded.push('$');
                index = start;
                continue;
            };
            let end = name_start.saturating_add(relative_end);
            (
                raw.get(name_start..end).unwrap_or_default(),
                end.saturating_add(1),
            )
        } else {
            let mut end = start;
            while let Some(byte) = bytes.get(end) {
                if byte.is_ascii_alphanumeric() || *byte == b'_' {
                    end = end.saturating_add(1);
                } else {
                    break;
                }
            }
            if end == start {
                expanded.push('$');
                index = start;
                continue;
            }
            (raw.get(start..end).unwrap_or_default(), end)
        };
        if name.is_empty() {
            expanded.push('$');
            index = start;
            continue;
        }
        match std::env::var(name) {
            Ok(value) => expanded.push_str(&value),
            Err(_) => expanded.push_str(raw.get(index..next).unwrap_or_default()),
        }
        index = next;
    }
    expanded
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;

    #[test]
    fn env_and_home_expansion_anchor_relative_entries() {
        let directory = tempfile::tempdir().unwrap();
        let home = directory.path().join("hermes-home");
        let absolute = directory.path().join("absolute-skills");
        assert_eq!(
            expand_entry("relative/skills", &home).unwrap(),
            home.join("relative/skills")
        );
        assert_eq!(
            expand_entry(absolute.to_str().unwrap(), &home).unwrap(),
            absolute
        );
        if let Ok(home_dir) = std::env::var("HOME") {
            assert_eq!(
                expand_entry("${HOME}/skills", &home).unwrap(),
                PathBuf::from(home_dir).join("skills")
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_retargeted_symlink_is_seen_without_a_config_change() {
        let directory = tempfile::tempdir().unwrap();
        let home = directory.path().join("home");
        let local = home.join("skills");
        let generations = directory.path().join("generations");
        let first = generations.join("first");
        let second = generations.join("second");
        std::fs::create_dir_all(&local).unwrap();
        std::fs::create_dir_all(&first).unwrap();
        std::fs::create_dir_all(&second).unwrap();
        let current = directory.path().join("current");
        std::os::unix::fs::symlink(&first, &current).unwrap();
        let config = home.join("config.yaml");
        std::fs::write(
            &config,
            format!("skills:\n  external_dirs:\n    - {}\n", current.display()),
        )
        .unwrap();
        let cache = ExternalDirsCache::default();
        assert_eq!(
            cache.resolve(&config, &home, &local),
            vec![std::fs::canonicalize(&first).unwrap()]
        );

        std::fs::remove_file(&current).unwrap();
        std::os::unix::fs::symlink(&second, &current).unwrap();
        assert_eq!(
            cache.resolve(&config, &home, &local),
            vec![std::fs::canonicalize(&second).unwrap()]
        );
    }

    #[test]
    fn a_directory_created_after_the_first_scan_is_seen() {
        let directory = tempfile::tempdir().unwrap();
        let home = directory.path().join("home");
        let local = home.join("skills");
        let late = directory.path().join("late");
        std::fs::create_dir_all(&home).unwrap();
        let config = home.join("config.yaml");
        std::fs::write(
            &config,
            format!("skills:\n  external_dirs:\n    - {}\n", late.display()),
        )
        .unwrap();
        let cache = ExternalDirsCache::default();
        assert!(cache.resolve(&config, &home, &local).is_empty());

        std::fs::create_dir_all(&late).unwrap();
        let canonical = std::fs::canonicalize(&late).unwrap_or(late);
        assert_eq!(cache.resolve(&config, &home, &local), vec![canonical]);
    }

    #[test]
    fn an_unreadable_external_dir_is_skipped() {
        let directory = tempfile::tempdir().unwrap();
        let home = directory.path().join("home");
        let local = home.join("skills");
        let external = directory.path().join("external");
        let missing = directory.path().join("missing");
        std::fs::create_dir_all(&local).unwrap();
        std::fs::create_dir_all(&external).unwrap();
        let config = home.join("config.yaml");
        std::fs::write(
            &config,
            format!(
                "skills:\n  external_dirs:\n    - {}\n    - {}\n",
                missing.display(),
                external.display()
            ),
        )
        .unwrap();
        let cache = ExternalDirsCache::default();
        assert_eq!(
            cache.resolve(&config, &home, &local),
            vec![std::fs::canonicalize(&external).unwrap()]
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_running_manager_sees_a_retargeted_external_dirs_symlink() {
        use hermes_core::HermesHome;

        use crate::SkillManager;

        fn write_skill(root: &Path, directory: &str, name: &str) {
            let skill = root.join(directory);
            std::fs::create_dir_all(&skill).unwrap();
            std::fs::write(
                skill.join("SKILL.md"),
                format!("---\nname: {name}\ndescription: from {name}\n---\nbody\n"),
            )
            .unwrap();
        }

        let directory = tempfile::tempdir().unwrap();
        let home_root = directory.path().join("home");
        let first = directory.path().join("generations/first");
        let second = directory.path().join("generations/second");
        write_skill(&first, "skill-one", "skill-one");
        write_skill(&second, "skill-two", "skill-two");
        let current = directory.path().join("current");
        std::os::unix::fs::symlink(&first, &current).unwrap();
        let profile_root = home_root.join("profiles/retarget");
        std::fs::create_dir_all(&profile_root).unwrap();
        std::fs::write(
            profile_root.join("config.yaml"),
            format!("skills:\n  external_dirs:\n    - {}\n", current.display()),
        )
        .unwrap();

        let home = HermesHome::new(&profile_root, "retarget").unwrap();
        let manager = SkillManager::new(&home, Vec::new());
        let names = manager
            .discover()
            .unwrap()
            .into_iter()
            .map(|record| record.name)
            .collect::<Vec<_>>();
        assert!(names.contains(&"skill-one".to_owned()), "{names:?}");
        assert!(!names.contains(&"skill-two".to_owned()), "{names:?}");

        std::fs::remove_file(&current).unwrap();
        std::os::unix::fs::symlink(&second, &current).unwrap();
        let names = manager
            .discover()
            .unwrap()
            .into_iter()
            .map(|record| record.name)
            .collect::<Vec<_>>();
        assert!(names.contains(&"skill-two".to_owned()), "{names:?}");
        assert!(!names.contains(&"skill-one".to_owned()), "{names:?}");
    }
}
