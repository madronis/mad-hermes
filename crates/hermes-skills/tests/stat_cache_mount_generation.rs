//! Integration tests for mount-generation keyed filesystem trust in the
//! declared-name stat cache.
//!
//! An unmount and a new mount can reuse one `st_dev`, so a cached filesystem
//! trust verdict is keyed by `(mount generation, device)` and a settled stamp
//! carries the generation read before its stat. These tests drive the
//! generation through an injected watch (a real remount needs privileges):
//! a generation change retires cached names even when the file's device and
//! metadata are identical, a generation that changes across the stat fails
//! closed, an unreadable mount table is untrusted without caching, and a
//! host with no signal at all never lets a stamp vouch for its file.

#![forbid(unsafe_code)]

#[cfg(unix)]
use std::error::Error;
#[cfg(unix)]
use std::fs;
#[cfg(unix)]
use std::io;
#[cfg(unix)]
use std::path::Path;
#[cfg(unix)]
use std::path::PathBuf;
#[cfg(unix)]
use std::sync::Arc;
#[cfg(unix)]
use std::sync::Mutex;
#[cfg(unix)]
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
#[cfg(unix)]
use std::time::{Duration, SystemTime};

#[cfg(unix)]
use hermes_core::HermesHome;
use hermes_skills::stat_cache::MountTableWatch;
#[cfg(unix)]
use hermes_skills::stat_cache::{DeclaredNameStatCache, FilesystemTypeResolver, StatClock};
#[cfg(unix)]
use hermes_skills::{SkillLoadOutcome, SkillManager};
#[cfg(unix)]
use tempfile::TempDir;

#[cfg(unix)]
type TestResult<T = ()> = Result<T, Box<dyn Error>>;

/// The mount-table change generation, driven by the test.
#[cfg(unix)]
#[derive(Debug)]
struct FixedWatch {
    value: Mutex<Option<u64>>,
}

#[cfg(unix)]
impl FixedWatch {
    fn new(value: Option<u64>) -> Self {
        Self {
            value: Mutex::new(value),
        }
    }

    fn set(&self, value: Option<u64>) {
        *self
            .value
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = value;
    }
}

#[cfg(unix)]
impl MountTableWatch for FixedWatch {
    fn generation(&self) -> Option<u64> {
        *self
            .value
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// A watch that reports a different generation on every call, so the
/// generation moves between the pre-stat read and the verdict.
#[cfg(unix)]
#[derive(Debug)]
struct TickingWatch {
    value: AtomicUsize,
}

#[cfg(unix)]
impl TickingWatch {
    fn new() -> Self {
        Self {
            value: AtomicUsize::new(0),
        }
    }
}

#[cfg(unix)]
impl MountTableWatch for TickingWatch {
    fn generation(&self) -> Option<u64> {
        Some(u64::try_from(self.value.fetch_add(1, Ordering::SeqCst) + 1).unwrap_or(u64::MAX))
    }
}

/// A resolver that counts its calls and can be made to report an unreadable
/// mount table.
#[cfg(unix)]
#[derive(Debug, Default)]
struct CountingResolver {
    calls: AtomicUsize,
    unreadable: AtomicBool,
}

#[cfg(unix)]
impl CountingResolver {
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn set_unreadable(&self, unreadable: bool) {
        self.unreadable.store(unreadable, Ordering::SeqCst);
    }
}

#[cfg(unix)]
impl FilesystemTypeResolver for CountingResolver {
    fn filesystem_type(&self, _path: &Path, _st_dev: u64) -> io::Result<Option<String>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if self.unreadable.load(Ordering::SeqCst) {
            return Err(io::Error::other("mount table unreadable"));
        }
        Ok(Some("ext4".to_owned()))
    }
}

/// A clock whose wall time sits past the settle window of freshly written
/// files.
#[cfg(unix)]
#[derive(Debug)]
struct FixedClock {
    wall: Mutex<SystemTime>,
    monotonic: Mutex<Duration>,
}

#[cfg(unix)]
impl FixedClock {
    fn settled_now() -> Self {
        Self {
            wall: Mutex::new(SystemTime::now() + Duration::from_secs(60)),
            monotonic: Mutex::new(Duration::ZERO),
        }
    }
}

#[cfg(unix)]
impl StatClock for FixedClock {
    fn wall_clock(&self) -> SystemTime {
        *self
            .wall
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn monotonic_now(&self) -> Duration {
        *self
            .monotonic
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[cfg(unix)]
fn write_skill(root: &Path, declared: &str) -> TestResult<PathBuf> {
    let skill_dir = root.join("alias-dir");
    fs::create_dir_all(&skill_dir)?;
    let path = skill_dir.join("SKILL.md");
    fs::write(
        &path,
        format!("---\nname: {declared}\ndescription: d.\n---\nbody\n"),
    )?;
    Ok(path)
}

#[cfg(unix)]
fn parse_name(text: &str) -> Option<String> {
    hermes_skills::parse_skill_markdown(text)
        .ok()
        .map(|parsed| parsed.frontmatter.name)
}

#[cfg(unix)]
fn lookup(
    cache: &DeclaredNameStatCache,
    path: &Path,
    wanted: Option<&str>,
    reads: &AtomicUsize,
) -> Option<String> {
    cache.lookup_name(
        path,
        wanted,
        |candidate| {
            reads.fetch_add(1, Ordering::SeqCst);
            fs::read_to_string(candidate).ok()
        },
        parse_name,
    )
}

#[cfg(unix)]
#[test]
fn a_mount_generation_change_retires_a_cached_name_with_identical_metadata() -> TestResult {
    let home = TempDir::new()?;
    let path = write_skill(home.path(), "alpha")?;
    let resolver = Arc::new(CountingResolver::default());
    let watch = Arc::new(FixedWatch::new(Some(1)));
    let cache = DeclaredNameStatCache::with_components(
        resolver.clone(),
        Arc::new(FixedClock::settled_now()),
        watch.clone(),
    );
    let reads = AtomicUsize::new(0);

    assert_eq!(
        lookup(&cache, &path, Some("alpha"), &reads).as_deref(),
        Some("alpha")
    );
    assert_eq!(
        lookup(&cache, &path, Some("alpha"), &reads).as_deref(),
        Some("alpha")
    );
    assert_eq!(reads.load(Ordering::SeqCst), 1);
    assert_eq!(resolver.calls(), 1);

    // A remount hands the same device number to another trusted filesystem.
    // The file itself is untouched: device, inode, timestamps, and size are
    // identical, so only the mount generation can retire the cached name.
    watch.set(Some(2));
    assert_eq!(
        lookup(&cache, &path, Some("alpha"), &reads).as_deref(),
        Some("alpha")
    );
    assert_eq!(
        reads.load(Ordering::SeqCst),
        2,
        "identical metadata must not be served from the cache after a remount"
    );
    Ok(())
}

#[cfg(unix)]
#[test]
fn a_generation_change_across_the_stat_fails_closed() -> TestResult {
    let home = TempDir::new()?;
    let path = write_skill(home.path(), "alpha")?;
    let resolver = Arc::new(CountingResolver::default());
    let cache = DeclaredNameStatCache::with_components(
        resolver.clone(),
        Arc::new(FixedClock::settled_now()),
        Arc::new(TickingWatch::new()),
    );
    let reads = AtomicUsize::new(0);

    // The watch moves its generation between the pre-stat read and the
    // verdict on every lookup, so the stamp may describe the old mount and
    // nothing is ever cached or trusted.
    for _ in 0..2 {
        assert_eq!(
            lookup(&cache, &path, Some("alpha"), &reads).as_deref(),
            Some("alpha")
        );
    }
    assert_eq!(reads.load(Ordering::SeqCst), 2);
    assert_eq!(resolver.calls(), 0, "no verdict may be resolved or kept");
    assert!(cache.settled_stamp(&path).is_none());
    assert!(cache.is_empty());
    Ok(())
}

#[cfg(unix)]
#[test]
fn no_mount_signal_means_no_stamp_vouches_for_its_file() -> TestResult {
    let home = TempDir::new()?;
    let path = write_skill(home.path(), "alpha")?;
    let resolver = Arc::new(CountingResolver::default());
    let watch = Arc::new(FixedWatch::new(None));
    let cache = DeclaredNameStatCache::with_components(
        resolver,
        Arc::new(FixedClock::settled_now()),
        watch,
    );
    let reads = AtomicUsize::new(0);

    assert!(cache.settled_stamp(&path).is_none());
    for _ in 0..2 {
        assert_eq!(
            lookup(&cache, &path, Some("alpha"), &reads).as_deref(),
            Some("alpha")
        );
    }
    assert_eq!(reads.load(Ordering::SeqCst), 2);
    Ok(())
}

#[cfg(unix)]
#[test]
fn an_unreadable_mount_table_is_untrusted_without_caching() {
    let resolver = Arc::new(CountingResolver::default());
    let watch = Arc::new(FixedWatch::new(Some(1)));
    let cache = DeclaredNameStatCache::with_components(
        resolver.clone(),
        Arc::new(FixedClock::settled_now()),
        watch,
    );

    resolver.set_unreadable(true);
    assert!(!cache.device_stamps_trusted(Path::new("/a"), 7, 1));
    assert!(!cache.device_stamps_trusted(Path::new("/a"), 7, 1));
    assert_eq!(resolver.calls(), 2);
    assert_eq!(cache.device_count(), 0);

    // Recovers with no mount change and no clear.
    resolver.set_unreadable(false);
    assert!(cache.device_stamps_trusted(Path::new("/a"), 7, 1));
    assert!(cache.device_stamps_trusted(Path::new("/a"), 7, 1));
    assert_eq!(resolver.calls(), 3);
}

#[cfg(unix)]
#[test]
fn a_mount_change_across_the_stat_is_not_trusted() {
    let resolver = Arc::new(CountingResolver::default());
    let watch = Arc::new(FixedWatch::new(Some(1)));
    let cache = DeclaredNameStatCache::with_components(
        resolver.clone(),
        Arc::new(FixedClock::settled_now()),
        watch.clone(),
    );

    watch.set(Some(2));
    assert!(!cache.device_stamps_trusted(Path::new("/a"), 7, 1));
    assert_eq!(resolver.calls(), 0);
    assert!(cache.device_stamps_trusted(Path::new("/a"), 7, 2));
    assert_eq!(resolver.calls(), 1);
}

#[cfg(unix)]
#[test]
fn skill_records_are_not_served_after_a_mount_change_with_identical_metadata() -> TestResult {
    use std::os::unix::fs::MetadataExt as _;

    let directory = TempDir::new()?;
    let home = HermesHome::new(directory.path(), "default")?;
    let path = write_skill(&home.skills_dir(), "alpha")?;
    let resolver = Arc::new(CountingResolver::default());
    let watch = Arc::new(FixedWatch::new(Some(1)));
    let declared_names = DeclaredNameStatCache::with_components(
        resolver,
        Arc::new(FixedClock::settled_now()),
        watch.clone(),
    );
    let manager =
        SkillManager::with_declared_name_cache(&home, Vec::new(), Arc::new(declared_names));
    let identity = || {
        std::fs::metadata(&path).map(|metadata| {
            (
                metadata.dev(),
                metadata.ino(),
                metadata.mtime(),
                metadata.mtime_nsec(),
                metadata.ctime(),
                metadata.ctime_nsec(),
                metadata.len(),
            )
        })
    };

    assert_eq!(manager.discover()?.len(), 1);
    assert!(matches!(
        manager.load("alpha")?,
        SkillLoadOutcome::Found { .. }
    ));
    assert_eq!(manager.file_cache_stats_for_tests(), (1, 1, 1));
    let before = identity()?;

    watch.set(Some(2));
    let discovered = manager.discover()?;
    assert_eq!(discovered.len(), 1);
    assert_eq!(discovered[0].name, "alpha");
    assert_eq!(
        identity()?,
        before,
        "the test must change only the generation"
    );
    assert_eq!(
        manager.file_cache_stats_for_tests(),
        (1, 1, 2),
        "the cached record must miss despite identical dev, ino, timestamps, and length"
    );
    Ok(())
}

#[cfg(not(target_os = "linux"))]
#[test]
fn the_system_mount_watch_has_no_signal_off_linux() {
    use hermes_skills::stat_cache::ProcMountinfoWatch;

    assert_eq!(ProcMountinfoWatch::new().generation(), None);
}
