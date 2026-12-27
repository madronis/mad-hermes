//! Built-in ticker liveness and config-only external-scheduler detection.
//!
//! The dashboard asks two questions about a profile home without loading a
//! scheduler plugin: how long ago the built-in ticker last iterated, and
//! whether the configured cron provider is an external one that the built-in
//! ticker is not standing in for. Both answers are best effort; unreadable
//! configuration or filesystem metadata never hides the jobs a caller can
//! already list.

use std::ffi::OsStr;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use hermes_core::HermesConfig;

/// Process-local counter making concurrent heartbeat temp files disjoint.
static HEARTBEAT_TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Expected interval between built-in ticker iterations, in seconds.
pub const TICKER_INTERVAL_SECONDS: u64 = 60;

/// A heartbeat at most this old means the built-in ticker is still iterating.
///
/// Mirrors upstream's three missed intervals plus twenty seconds of grace.
pub const TICKER_FRESHNESS_SECONDS: u64 = TICKER_INTERVAL_SECONDS * 3 + 20;

/// Name of the heartbeat marker below a profile home's `cron/` directory.
pub const TICKER_HEARTBEAT_FILE: &str = "ticker_heartbeat";

/// Provider names that mean "run the built-in ticker".
const BUILTIN_PROVIDER_NAMES: [&str; 4] = ["", "builtin", "in-process", "inprocess"];

/// Maximum bytes accepted from a heartbeat marker.
const MAX_HEARTBEAT_BYTES: u64 = 4_096;

/// Maximum number of named profile directories inspected on one host.
const MAX_PROFILE_ENTRIES: usize = 10_000;

/// Current wall-clock time as Unix seconds, saturating at the epoch.
fn unix_now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |duration| duration.as_secs_f64())
}

/// Seconds since the built-in ticker last iterated for `home`.
///
/// The marker is `<epoch>` or `<epoch> <pid>`; only the first field is used.
/// A missing, unreadable, oversized, or malformed marker returns `None`,
/// meaning "cannot determine", never "dead".
#[must_use]
pub fn ticker_heartbeat_age(home: &Path) -> Option<f64> {
    ticker_heartbeat_age_at(&home.join("cron").join(TICKER_HEARTBEAT_FILE))
}

/// Seconds since the marker at `path` was stamped.
///
/// This is the file-level form of [`ticker_heartbeat_age`], useful to tests
/// and callers that already resolved the profile's cron directory.
#[must_use]
pub fn ticker_heartbeat_age_at(path: &Path) -> Option<f64> {
    let metadata = std::fs::symlink_metadata(path).ok()?;
    if !metadata.is_file() || metadata.len() > MAX_HEARTBEAT_BYTES {
        return None;
    }
    let raw = std::fs::read_to_string(path).ok()?;
    let stamp = raw.split_whitespace().next()?.parse::<f64>().ok()?;
    if !stamp.is_finite() {
        return None;
    }
    Some((unix_now_secs() - stamp).max(0.0))
}

/// Whether a heartbeat age is recent enough to prove the built-in ticker runs.
#[must_use]
pub fn ticker_age_is_fresh(age: Option<f64>) -> bool {
    const FRESHNESS_F64: f64 = 200.0;
    const _: () = assert!(TICKER_FRESHNESS_SECONDS == 200);
    age.is_some_and(|age| age.is_finite() && age <= FRESHNESS_F64)
}

/// Whether `name` selects the built-in scheduler.
///
/// Matching is trimmed and ASCII case-insensitive, matching the plugin
/// registry's accepted aliases.
#[must_use]
pub fn is_builtin_provider_name(name: &str) -> bool {
    let trimmed = name.trim();
    BUILTIN_PROVIDER_NAMES
        .iter()
        .any(|builtin| trimmed.eq_ignore_ascii_case(builtin))
}

/// Read `cron.provider` from `home/config.yaml` without loading plugin code.
///
/// Returns `None` when the file is unreadable, malformed, or the key is not a
/// string. A missing key is also `None`; a present empty value returns an
/// empty string so it can be classified as the built-in provider.
#[must_use]
pub fn configured_cron_provider(home: &Path) -> Option<String> {
    let config = HermesConfig::load(&home.join("config.yaml")).ok()?;
    let value = config.get_dot_path("cron.provider").ok()?;
    match value {
        serde_json::Value::String(provider) => Some(provider.trim().to_owned()),
        serde_json::Value::Null => Some(String::new()),
        _ => None,
    }
}

/// Resolve the host root containing `home`.
///
/// A profile home is `<host>/profiles/<name>`; any other home is its own host
/// root. This keeps profile counting identical whichever profile's home the
/// gateway was constructed with.
fn host_root(home: &Path) -> PathBuf {
    let named_root = home
        .parent()
        .filter(|parent| parent.file_name() == Some(OsStr::new("profiles")))
        .and_then(|path| path.parent());
    named_root.map_or_else(|| home.to_path_buf(), Path::to_path_buf)
}

/// Whether a named profile directory carries an identity marker.
fn has_profile_identity(path: &Path) -> bool {
    ["config.yaml", ".env", "SOUL.md"]
        .iter()
        .any(|marker| path.join(*marker).is_file())
}

/// Count configured profiles on the host that owns `home`.
///
/// The default profile always counts as one. Named profile directories count
/// when their name is valid and they carry a config, env, or soul identity
/// marker. `None` means the profiles directory could not be read, which callers
/// treat as "not provably external".
#[must_use]
pub fn configured_profile_count(home: &Path) -> Option<usize> {
    let profiles = host_root(home).join("profiles");
    let entries = match std::fs::read_dir(&profiles) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Some(1),
        Err(_) => return None,
    };

    let mut count = 1_usize;
    for (index, entry) in entries.enumerate() {
        if index >= MAX_PROFILE_ENTRIES {
            return None;
        }
        let entry = entry.ok()?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if name == "default" || hermes_core::validate_profile_name(name).is_err() {
            continue;
        }
        let path = entry.path();
        if path.is_dir() && has_profile_identity(&path) {
            count = count.saturating_add(1);
        }
    }
    Some(count)
}

/// Pure three-input external-scheduler predicate.
///
/// True only when a non-built-in provider is configured, the built-in ticker
/// heartbeat is not fresh, and the host has at most one configured profile.
#[must_use]
pub fn uses_external_scheduler_for(
    provider: Option<&str>,
    heartbeat_age: Option<f64>,
    profile_count: usize,
) -> bool {
    provider.is_some_and(|provider| !is_builtin_provider_name(provider))
        && !ticker_age_is_fresh(heartbeat_age)
        && profile_count <= 1
}

/// Whether `home` is configured to use an external scheduler.
///
/// This reads configuration and directory metadata only. It never resolves,
/// imports, or executes a cron provider plugin. Any configuration or I/O error
/// returns `false`, leaving the built-in-ticker interpretation in place.
#[must_use]
pub fn uses_external_scheduler(home: &Path, heartbeat_age: Option<f64>) -> bool {
    let provider = configured_cron_provider(home);
    let profile_count = configured_profile_count(home);
    match (provider.as_deref(), profile_count) {
        (Some(provider), Some(profile_count)) => {
            uses_external_scheduler_for(Some(provider), heartbeat_age, profile_count)
        }
        _ => false,
    }
}

/// Convenience form of [`uses_external_scheduler`] that reads the marker too.
#[must_use]
pub fn uses_external_scheduler_at_home(home: &Path) -> bool {
    uses_external_scheduler(home, ticker_heartbeat_age(home))
}

/// Record one built-in ticker iteration for `home` atomically.
///
/// The marker carries `<epoch> <pid>`, matching upstream, and is written via a
/// sibling temporary file so a reader never observes a torn value. The stamp
/// is not fsynced: every served profile rewrites it on each tick whether or
/// not a job ran, so forcing the disk for it each time buys nothing. A power
/// loss that drops a stamp also ended the ticker it vouched for, and the next
/// tick rewrites it. No durable record is written this way; jobs and runs
/// keep the store's own durability. Callers use this best effort; a failed
/// heartbeat must not stop scheduling.
///
/// # Errors
///
/// Returns the underlying I/O error when the cron directory or temporary
/// marker cannot be created or renamed.
pub fn record_ticker_heartbeat(home: &Path) -> std::io::Result<()> {
    record_ticker_heartbeat_at(&home.join("cron"))
}

/// Record one built-in ticker iteration in an explicit `cron/` directory.
///
/// # Errors
///
/// Returns the underlying I/O error when the marker cannot be written.
pub fn record_ticker_heartbeat_at(cron_dir: &Path) -> std::io::Result<()> {
    let stamp = format!("{:.3} {}\n", unix_now_secs(), std::process::id());
    replace_heartbeat_marker(cron_dir, |file| file.write_all(stamp.as_bytes()))
}

/// Replace the heartbeat marker under `cron_dir` with what `write` puts in a
/// fresh temporary file.
///
/// The temporary file is renamed over the marker only once `write` has
/// succeeded, so a reader sees either the previous marker or the complete new
/// one, never a partial write.
///
/// # Errors
///
/// Returns the error `write` failed with, or the underlying I/O error when
/// the cron directory, the temporary marker, or the rename fails. A failed
/// write or rename removes the temporary file it created.
fn replace_heartbeat_marker(
    cron_dir: &Path,
    write: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>,
) -> std::io::Result<()> {
    std::fs::create_dir_all(cron_dir)?;
    let path = cron_dir.join(TICKER_HEARTBEAT_FILE);
    // Concurrent writers in one process previously shared one
    // `<pid>`-suffixed temp file, so one writer could rename another's
    // partially written buffer. The counter makes every temp path unique,
    // and a bounded retry tolerates a stale file left by a reused PID while
    // `create_new` still refuses to follow a symlink planted at the temp path.
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    let mut temporary = None;
    for _ in 0..8 {
        let counter = HEARTBEAT_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = cron_dir.join(format!(
            ".{TICKER_HEARTBEAT_FILE}.tmp-{}-{counter}",
            std::process::id()
        ));
        match options.open(&candidate) {
            Ok(mut file) => {
                // Record the created path before any fallible write so a
                // failed write removes the temp file instead of leaving
                // unbounded stale files behind.
                temporary = Some(candidate);
                let written = write(&mut file);
                drop(file);
                if let Err(error) = written {
                    if let Some(path) = temporary.as_ref() {
                        let _ = std::fs::remove_file(path);
                    }
                    return Err(error);
                }
                break;
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
    }
    let temporary = temporary.ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "could not allocate a unique heartbeat temp file",
        )
    })?;
    if let Err(error) = std::fs::rename(&temporary, &path) {
        let _ = std::fs::remove_file(&temporary);
        return Err(error);
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn write_config(home: &Path, provider: &str) {
        std::fs::write(
            home.join("config.yaml"),
            format!("cron:\n  provider: {provider}\n"),
        )
        .unwrap();
    }

    #[test]
    fn heartbeat_age_accepts_epoch_and_epoch_pid_forms() {
        let directory = tempdir().unwrap();
        let cron = directory.path().join("cron");
        std::fs::create_dir_all(&cron).unwrap();
        let now = unix_now_secs();

        std::fs::write(
            cron.join(TICKER_HEARTBEAT_FILE),
            format!("{} 123", now - 5.0),
        )
        .unwrap();
        let stamped = ticker_heartbeat_age(directory.path()).unwrap();
        assert!((4.0..30.0).contains(&stamped), "{stamped}");
        assert!(ticker_age_is_fresh(Some(stamped)));

        std::fs::write(cron.join(TICKER_HEARTBEAT_FILE), format!("{now}")).unwrap();
        assert!(ticker_age_is_fresh(ticker_heartbeat_age(directory.path())));

        std::fs::write(cron.join(TICKER_HEARTBEAT_FILE), "not-a-timestamp").unwrap();
        assert_eq!(ticker_heartbeat_age(directory.path()), None);
        assert!(!ticker_age_is_fresh(None));
    }

    #[test]
    fn recording_a_heartbeat_makes_it_fresh() {
        let directory = tempdir().unwrap();
        record_ticker_heartbeat(directory.path()).unwrap();
        let age = ticker_heartbeat_age(directory.path()).unwrap();
        assert!(age < 5.0, "{age}");
        assert!(ticker_age_is_fresh(Some(age)));
    }

    /// Heartbeat temp files left behind under a `cron/` directory.
    fn heartbeat_temp_files(cron: &Path) -> Vec<String> {
        std::fs::read_dir(cron)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.starts_with(".ticker_heartbeat.tmp-"))
            .collect()
    }

    #[test]
    fn concurrent_heartbeats_use_disjoint_temp_files() {
        let directory = tempdir().unwrap();
        let cron = directory.path().join("cron");
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let cron = cron.clone();
                let _worker = scope.spawn(move || {
                    record_ticker_heartbeat_at(&cron).unwrap();
                });
            }
        });

        assert!(ticker_heartbeat_age(directory.path()).is_some());
        assert!(
            heartbeat_temp_files(&cron).is_empty(),
            "stale temp files: {:?}",
            heartbeat_temp_files(&cron)
        );
    }

    #[test]
    fn a_failed_marker_write_removes_its_temp_file_and_keeps_the_previous_marker() {
        let directory = tempdir().unwrap();
        let cron = directory.path().join("cron");
        record_ticker_heartbeat_at(&cron).unwrap();
        let marker = cron.join(TICKER_HEARTBEAT_FILE);
        let previous = std::fs::read_to_string(&marker).unwrap();

        let error = replace_heartbeat_marker(&cron, |_| {
            Err(std::io::Error::other("injected marker write failure"))
        })
        .unwrap_err();
        assert_eq!(error.to_string(), "injected marker write failure");
        assert_eq!(std::fs::read_to_string(&marker).unwrap(), previous);
        assert!(
            heartbeat_temp_files(&cron).is_empty(),
            "stale temp files: {:?}",
            heartbeat_temp_files(&cron)
        );
    }

    #[test]
    fn a_marker_that_cannot_be_replaced_removes_its_temp_file() {
        let directory = tempdir().unwrap();
        let cron = directory.path().join("cron");
        // A directory in place of the marker refuses the rename.
        std::fs::create_dir_all(cron.join(TICKER_HEARTBEAT_FILE)).unwrap();

        assert!(record_ticker_heartbeat_at(&cron).is_err());
        assert!(
            heartbeat_temp_files(&cron).is_empty(),
            "stale temp files: {:?}",
            heartbeat_temp_files(&cron)
        );
    }

    #[test]
    fn readers_never_see_a_torn_or_missing_marker_while_it_is_rewritten() {
        let directory = tempdir().unwrap();
        let cron = directory.path().join("cron");
        record_ticker_heartbeat_at(&cron).unwrap();
        let marker = cron.join(TICKER_HEARTBEAT_FILE);

        let mut reads = 0_u32;
        std::thread::scope(|scope| {
            let writer = scope.spawn(|| {
                for _ in 0..500 {
                    record_ticker_heartbeat_at(&cron).unwrap();
                }
            });
            while !writer.is_finished() {
                // A missing or half-written marker reads as `None`.
                let age = ticker_heartbeat_age_at(&marker).unwrap();
                assert!((0.0..60.0).contains(&age), "{age}");
                reads += 1;
            }
        });
        assert!(reads > 0, "the writer finished before a single read");
    }

    #[test]
    fn external_scheduler_requires_a_provider_a_stale_ticker_and_one_profile() {
        let directory = tempdir().unwrap();
        write_config(directory.path(), "remote");

        assert!(uses_external_scheduler(directory.path(), None));
        assert!(uses_external_scheduler(directory.path(), Some(3_600.0)));
        assert!(!uses_external_scheduler(directory.path(), Some(0.0)));

        let worker = directory.path().join("profiles").join("worker");
        std::fs::create_dir_all(&worker).unwrap();
        std::fs::write(worker.join("config.yaml"), "cron:\n  provider: remote\n").unwrap();
        assert!(!uses_external_scheduler(directory.path(), None));
    }

    #[test]
    fn builtin_and_unreadable_configs_never_claim_external_scheduling() {
        for provider in ["", "builtin", "in-process", "inprocess", "BUILTIN"] {
            let directory = tempdir().unwrap();
            write_config(directory.path(), provider);
            assert!(
                !uses_external_scheduler(directory.path(), None),
                "{provider}"
            );
        }

        let missing = tempdir().unwrap();
        assert!(!uses_external_scheduler(missing.path(), None));

        let malformed = tempdir().unwrap();
        std::fs::write(malformed.path().join("config.yaml"), "cron: [not-a-map\n").unwrap();
        assert!(!uses_external_scheduler(malformed.path(), None));
    }

    #[test]
    fn host_root_is_stable_from_a_named_profile_home() {
        let directory = tempdir().unwrap();
        let named = directory.path().join("profiles").join("worker");
        std::fs::create_dir_all(&named).unwrap();
        write_config(directory.path(), "remote");
        std::fs::write(named.join("config.yaml"), "cron:\n  provider: remote\n").unwrap();

        assert_eq!(host_root(&named).as_path(), directory.path());
        assert_eq!(configured_profile_count(&named), Some(2));
        // A named profile is still one profile of one two-profile host.
        assert!(!uses_external_scheduler(&named, None));
    }
}
