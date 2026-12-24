//! Local POSIX filesystem detection and a bounded declared-name stat cache.
//!
//! A skill lookup that checks every `SKILL.md` for its declared `name:` would
//! otherwise read every document on every call. [`DeclaredNameStatCache`] keeps
//! only the bounded frontmatter block and the parsed name for a path while the
//! file's `(device, inode, mtime, ctime, size)` stamp is unchanged, the stamp is
//! settled, and the device is an allowlisted local POSIX filesystem whose
//! `ctime` is stamped by this host's kernel clock.
//!
//! The stamp is always taken before the file is read. A recent change (within
//! [`SETTLE_WINDOW`]) is read again because a same-size rewrite can keep a
//! coarse timestamp tick. Windows, FAT/exFAT, network, FUSE, and unknown
//! filesystems are never trusted, so those paths are always read fresh. Entry
//! and device verdicts expire after [`NAME_STAT_TTL`], and [`clear`] advances a
//! generation so a lookup already in flight cannot republish a stale entry.
//!
//! Filesystem detection reads `/proc/self/mountinfo` on Linux with a bounded
//! reader: no subprocess and no environment input. On every non-Linux target
//! [`filesystem_type`] fails closed to `None` because the Darwin `statfs` FFI
//! would require `unsafe`; [`is_local_posix_filesystem`] still allowlists
//! `apfs`, `hfs`, and `ufs` for injected test or embedder resolvers.
//!
//! [`clear`]: DeclaredNameStatCache::clear

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fmt;
use std::fs::{File, Metadata};
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::frontmatter::{frontmatter_block, may_declare_name};

/// Maximum number of declared-name entries retained by one cache.
pub const NAME_STAT_CACHE_MAX: usize = 4_096;

/// Maximum frontmatter block size retained per cache entry, in bytes.
pub const NAME_BLOCK_MAX_BYTES: usize = 64 * 1024;

/// Minimum age of a file's last change before its stamp may vouch for content.
pub const SETTLE_WINDOW: Duration = Duration::from_secs(2);

/// Maximum age of a declared-name or per-device filesystem verdict.
pub const NAME_STAT_TTL: Duration = Duration::from_secs(300);

/// Maximum bytes read from `/proc/self/mountinfo` on Linux.
pub const MOUNTINFO_MAX_BYTES: u64 = 1024 * 1024;

/// Filesystem names whose timestamps this host's kernel stamps on every write.
///
/// The allowlist is deliberately local-only: FAT/exFAT has no independent
/// `ctime`, and NFS, SMB, and FUSE report server clocks or cached attributes.
pub const LOCAL_POSIX_FILESYSTEMS: &[&str] = &[
    "ext2", "ext3", "ext4", "xfs", "btrfs", "zfs", "tmpfs", "overlay", "apfs", "hfs", "ufs",
];

/// Whether the current target can produce a trusted settled file stamp.
///
/// Only Unix targets support the safe `MetadataExt` stamp fields used here.
/// Windows returns `false`; its `ctime` is creation time and misses
/// same-size, mtime-restoring rewrites.
#[must_use]
pub const fn settled_stamps_supported() -> bool {
    cfg!(unix)
}

/// Whether `fs_type` names an allowlisted local POSIX filesystem.
///
/// The comparison is ASCII case-insensitive so an injected resolver may return
/// a kernel spelling such as `EXT4` or `TmpFS`.
#[must_use]
pub fn is_local_posix_filesystem(fs_type: &str) -> bool {
    LOCAL_POSIX_FILESYSTEMS
        .iter()
        .any(|candidate| fs_type.eq_ignore_ascii_case(candidate))
}

/// Extract Linux `dev_t` major bits from a raw `st_dev` value.
///
/// This is the pure safe bit arithmetic documented by the Linux `makedev`
/// encoding: major bits live in bits 8-19 and 32-63.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub const fn device_major(device: u64) -> u32 {
    (((device >> 8) & 0xfff) | ((device >> 32) & !0xfff)) as u32
}

/// Extract Linux `dev_t` minor bits from a raw `st_dev` value.
///
/// This is the pure safe bit arithmetic documented by the Linux `makedev`
/// encoding: minor bits live in bits 0-7 and 12-31.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub const fn device_minor(device: u64) -> u32 {
    ((device & 0xff) | ((device >> 12) & !0xff)) as u32
}

/// Resolve the kernel filesystem name for a path and its reported `st_dev`.
///
/// Linux reads `/proc/self/mountinfo` with a reader bounded to
/// [`MOUNTINFO_MAX_BYTES`]. A mount table that cannot be read, a device the
/// table does not list, and a non-Linux target all return `None`.
///
/// Non-Linux targets intentionally fail closed to fresh reads: resolving
/// Darwin's `statfs` would require unsafe FFI, which this crate forbids. The
/// allowlist still recognizes `apfs`, `hfs`, and `ufs` when an embedder injects
/// a resolver through [`DeclaredNameStatCache::with_components`].
#[must_use]
pub fn filesystem_type(path: &Path, st_dev: u64) -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        let _ = path;
        let table = read_mountinfo_bounded()?;
        fs_type_from_mountinfo(&table, device_major(st_dev), device_minor(st_dev))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (path, st_dev);
        None
    }
}

/// Return the filesystem type of the first `/proc/self/mountinfo` entry for a
/// `major:minor` device pair.
///
/// A line has the shape `id parent major:minor root mountpoint options
/// [optional...] - type source super`. Bind mounts of one device share its
/// type. A line without the ` - ` separator, a short head, an empty type, or an
/// unknown device yields `None`.
#[must_use]
pub fn fs_type_from_mountinfo(table: &str, major: u32, minor: u32) -> Option<String> {
    let device = format!("{major}:{minor}");
    for line in table.lines() {
        let Some((head, tail)) = line.split_once(" - ") else {
            continue;
        };
        let mut fields = head.split_whitespace();
        let (Some(_id), Some(_parent), Some(found_device)) =
            (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        if found_device != device.as_str() {
            continue;
        }
        let Some(fs_type) = tail.split_whitespace().next() else {
            continue;
        };
        return Some(fs_type.to_lowercase());
    }
    None
}

#[cfg(target_os = "linux")]
fn read_mountinfo_bounded() -> Option<String> {
    let file = File::open("/proc/self/mountinfo").ok()?;
    let mut bytes = Vec::new();
    file.take(MOUNTINFO_MAX_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .ok()?;
    if u64::try_from(bytes.len()).ok()? > MOUNTINFO_MAX_BYTES {
        return None;
    }
    String::from_utf8(bytes).ok()
}

/// A stable file identity and timestamp stamp used for cache validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FileStamp {
    /// Device number reported by the host.
    pub device: u64,
    /// Inode number reported by the host.
    pub inode: u64,
    /// Modification time in nanoseconds since the Unix epoch.
    pub modified_ns: i128,
    /// Status-change time in nanoseconds since the Unix epoch.
    pub changed_ns: i128,
    /// File length in bytes.
    pub len: u64,
}

impl FileStamp {
    /// Build a stamp from metadata, or `None` when this target cannot provide a
    /// trustworthy `ctime`.
    ///
    /// Unix uses `MetadataExt`; Windows and every other target fail closed
    /// because a creation-time `ctime` cannot detect an mtime-restoring
    /// rewrite.
    #[must_use]
    pub fn from_metadata(metadata: &Metadata) -> Option<Self> {
        if !metadata.is_file() {
            return None;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;

            let nanos = |seconds: i64, subsecond: i64| {
                i128::from(seconds) * 1_000_000_000_i128 + i128::from(subsecond)
            };
            Some(Self {
                device: metadata.dev(),
                inode: metadata.ino(),
                modified_ns: nanos(metadata.mtime(), metadata.mtime_nsec()),
                changed_ns: nanos(metadata.ctime(), metadata.ctime_nsec()),
                len: metadata.len(),
            })
        }
        #[cfg(not(unix))]
        {
            let _ = metadata;
            None
        }
    }

    /// Whether this stamp's last change is at least [`SETTLE_WINDOW`] old.
    ///
    /// A future timestamp, a clock before the Unix epoch, and a change inside
    /// the settle window all return `false`.
    #[must_use]
    pub fn is_settled(self, now: SystemTime) -> bool {
        let Ok(elapsed) = now.duration_since(UNIX_EPOCH) else {
            return false;
        };
        let now_ns = i128::try_from(elapsed.as_nanos()).unwrap_or(i128::MAX);
        let last_change = self.modified_ns.max(self.changed_ns);
        let settle_ns = i128::try_from(SETTLE_WINDOW.as_nanos()).unwrap_or(i128::MAX);
        now_ns.saturating_sub(last_change) >= settle_ns
    }
}

/// Injectable wall and monotonic clocks for deterministic cache tests.
pub trait StatClock: Send + Sync {
    /// Wall clock used to judge whether a file stamp is settled.
    fn wall_clock(&self) -> SystemTime;

    /// Monotonic clock used for entry and device-verdict TTLs.
    fn monotonic_now(&self) -> Duration;
}

/// Process clock backed by `SystemTime` and a captured `Instant` origin.
#[derive(Debug)]
pub struct SystemClock {
    origin: Instant,
}

impl Default for SystemClock {
    fn default() -> Self {
        Self {
            origin: Instant::now(),
        }
    }
}

impl SystemClock {
    /// Construct a clock whose monotonic origin is now.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl StatClock for SystemClock {
    fn wall_clock(&self) -> SystemTime {
        SystemTime::now()
    }

    fn monotonic_now(&self) -> Duration {
        self.origin.elapsed()
    }
}

/// Injectable filesystem-type resolver used by [`DeclaredNameStatCache`].
pub trait FilesystemTypeResolver: Send + Sync {
    /// Resolve the filesystem holding `path`, whose stat reported `st_dev`.
    fn filesystem_type(&self, path: &Path, st_dev: u64) -> Option<String>;
}

/// Resolver backed by [`filesystem_type`].
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemFilesystemTypeResolver;

impl SystemFilesystemTypeResolver {
    /// Construct the system resolver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl FilesystemTypeResolver for SystemFilesystemTypeResolver {
    fn filesystem_type(&self, path: &Path, st_dev: u64) -> Option<String> {
        filesystem_type(path, st_dev)
    }
}

impl<F> FilesystemTypeResolver for F
where
    F: Fn(&Path, u64) -> Option<String> + Send + Sync,
{
    fn filesystem_type(&self, path: &Path, st_dev: u64) -> Option<String> {
        self(path, st_dev)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CachedName {
    Unparsed,
    Parsed(Option<String>),
}

#[derive(Debug)]
struct NameStatEntry {
    stamp: FileStamp,
    block: String,
    name: CachedName,
    published_at: Duration,
}

#[derive(Debug, Clone, Copy)]
struct DeviceVerdict {
    trusted: bool,
    resolved_at: Duration,
}

#[derive(Debug, Default)]
struct CacheState {
    generation: u64,
    high_water_wall_ns: Option<i128>,
    entries: HashMap<PathBuf, NameStatEntry>,
    devices: HashMap<u64, DeviceVerdict>,
}

enum CacheAnswer {
    Hit(Option<String>),
    Impossible,
    Miss,
}

/// Bounded, generation-fenced cache of declared skill names keyed by path.
///
/// An entry answers a lookup only while its file stamp is unchanged, the entry
/// is younger than [`NAME_STAT_TTL`], and the frontmatter block can still
/// declare the requested name. Anything else is read fresh. The cache retains
/// at most [`NAME_STAT_CACHE_MAX`] entries; reaching the bound clears the entry
/// map before inserting the next entry.
///
/// Use [`with_components`] to inject a filesystem resolver and clock in tests
/// or embedders. [`clear`] empties both entry and device maps and advances the
/// generation, so a resolution already in flight cannot republish afterward.
///
/// [`clear`]: DeclaredNameStatCache::clear
/// [`with_components`]: DeclaredNameStatCache::with_components
pub struct DeclaredNameStatCache {
    resolver: Arc<dyn FilesystemTypeResolver>,
    clock: Arc<dyn StatClock>,
    state: Mutex<CacheState>,
}

impl fmt::Debug for DeclaredNameStatCache {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DeclaredNameStatCache")
            .field("entries", &self.len())
            .field("devices", &self.device_count())
            .field("generation", &self.generation())
            .finish_non_exhaustive()
    }
}

impl Default for DeclaredNameStatCache {
    fn default() -> Self {
        Self::new()
    }
}

impl DeclaredNameStatCache {
    /// Construct a cache using the system filesystem resolver and clock.
    #[must_use]
    pub fn new() -> Self {
        Self::with_components(
            Arc::new(SystemFilesystemTypeResolver::new()),
            Arc::new(SystemClock::new()),
        )
    }

    /// Construct a cache over an injected resolver and clock.
    #[must_use]
    pub fn with_components(
        resolver: Arc<dyn FilesystemTypeResolver>,
        clock: Arc<dyn StatClock>,
    ) -> Self {
        Self {
            resolver,
            clock,
            state: Mutex::new(CacheState::default()),
        }
    }

    /// Number of declared-name entries retained.
    #[must_use]
    pub fn len(&self) -> usize {
        self.state_lock().entries.len()
    }

    /// Whether no declared-name entry is retained.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of per-device filesystem verdicts retained.
    #[must_use]
    pub fn device_count(&self) -> usize {
        self.state_lock().devices.len()
    }

    /// Current generation, advanced by every [`clear`](Self::clear).
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.state_lock().generation
    }

    /// Drop every entry and device verdict, fencing in-flight resolutions.
    pub fn clear(&self) {
        let mut state = self.state_lock();
        state.entries.clear();
        state.devices.clear();
        state.generation = state.generation.wrapping_add(1);
    }

    /// Whether `st_dev` is an allowlisted local POSIX filesystem.
    ///
    /// The verdict is cached per device for [`NAME_STAT_TTL`]. A resolution
    /// that races [`clear`](Self::clear) returns its own answer but is not
    /// retained, so the next call resolves the device again.
    #[must_use]
    pub fn device_stamps_trusted(&self, path: &Path, st_dev: u64) -> bool {
        let generation = self.generation();
        self.device_stamps_trusted_at_generation(path, st_dev, generation)
    }

    fn device_stamps_trusted_at_generation(
        &self,
        path: &Path,
        st_dev: u64,
        generation: u64,
    ) -> bool {
        let now = self.clock.monotonic_now();
        {
            let state = self.state_lock();
            if state.generation != generation {
                return false;
            }
            if let Some(verdict) = state.devices.get(&st_dev)
                && now.saturating_sub(verdict.resolved_at) <= NAME_STAT_TTL
            {
                return verdict.trusted;
            }
        }
        let trusted = self
            .resolver
            .filesystem_type(path, st_dev)
            .as_deref()
            .is_some_and(is_local_posix_filesystem);
        let mut state = self.state_lock();
        if state.generation == generation {
            state.devices.insert(
                st_dev,
                DeviceVerdict {
                    trusted,
                    resolved_at: now,
                },
            );
        }
        trusted
    }

    /// Return a settled, trusted file stamp for `path`, or `None`.
    ///
    /// `None` means the caller must read the file: the path could not be
    /// statted, this target is Windows or another non-Unix target, the device
    /// filesystem is not an allowlisted local POSIX one, or the last change is
    /// inside [`SETTLE_WINDOW`].
    #[must_use]
    pub fn settled_stamp(&self, path: &Path) -> Option<FileStamp> {
        let generation = self.generation();
        self.settled_stamp_at_generation(path, generation)
    }

    fn settled_stamp_at_generation(&self, path: &Path, generation: u64) -> Option<FileStamp> {
        #[cfg(unix)]
        {
            let now_wall = self.clock.wall_clock();
            if !self.observe_wall_clock(generation, now_wall) {
                return None;
            }
            let metadata = std::fs::metadata(path).ok()?;
            let stamp = FileStamp::from_metadata(&metadata)?;
            if !self.device_stamps_trusted_at_generation(path, stamp.device, generation) {
                return None;
            }
            stamp.is_settled(now_wall).then_some(stamp)
        }
        #[cfg(not(unix))]
        {
            let _ = (self, path, generation);
            None
        }
    }

    #[cfg(unix)]
    fn observe_wall_clock(&self, generation: u64, now_wall: SystemTime) -> bool {
        let Ok(elapsed) = now_wall.duration_since(UNIX_EPOCH) else {
            return false;
        };
        let now_wall_ns = i128::try_from(elapsed.as_nanos()).unwrap_or(i128::MAX);
        let mut state = self.state_lock();
        if state.generation != generation {
            return false;
        }
        if state
            .high_water_wall_ns
            .is_some_and(|high_water| now_wall_ns < high_water)
        {
            state.entries.clear();
            state.devices.clear();
            state.generation = state.generation.wrapping_add(1);
            state.high_water_wall_ns = Some(now_wall_ns);
            return false;
        }
        state.high_water_wall_ns = Some(
            state
                .high_water_wall_ns
                .map_or(now_wall_ns, |high_water| high_water.max(now_wall_ns)),
        );
        true
    }

    /// Resolve a declared name, reading and parsing only when no valid cache
    /// entry can answer.
    ///
    /// `read` returns the complete document text and runs only after the file
    /// stat stamp has been taken. `parse_name` receives that text only when
    /// `wanted` is absent or [`may_declare_name`] says the frontmatter could
    /// declare it. A returned name may differ from `wanted`; callers compare.
    ///
    /// Only a settled stamp on a trusted local POSIX filesystem publishes an
    /// entry, and only a frontmatter block of at most [`NAME_BLOCK_MAX_BYTES`]
    /// is retained. A [`clear`](Self::clear) that lands after the generation
    /// was observed but before publication discards the in-flight entry.
    pub fn lookup_name<R, P>(
        &self,
        path: &Path,
        wanted: Option<&str>,
        read: R,
        parse_name: P,
    ) -> Option<String>
    where
        R: FnOnce(&Path) -> Option<String>,
        P: FnOnce(&str) -> Option<String>,
    {
        let now = self.clock.monotonic_now();
        let generation = self.generation();
        // Stamp before reading: a write racing the read moves the next stamp.
        let stamp = self.settled_stamp_at_generation(path, generation);
        let answer = {
            let state = self.state_lock();
            if state.generation == generation {
                match (stamp, state.entries.get(path)) {
                    (Some(stamp), Some(entry))
                        if entry.stamp == stamp
                            && now.saturating_sub(entry.published_at) <= NAME_STAT_TTL =>
                    {
                        match wanted {
                            Some(wanted) if !may_declare_name(&entry.block, wanted) => {
                                CacheAnswer::Impossible
                            }
                            _ => match &entry.name {
                                CachedName::Parsed(name) => CacheAnswer::Hit(name.clone()),
                                CachedName::Unparsed => CacheAnswer::Miss,
                            },
                        }
                    }
                    _ => CacheAnswer::Miss,
                }
            } else {
                CacheAnswer::Miss
            }
        };

        match answer {
            CacheAnswer::Hit(name) => return name,
            CacheAnswer::Impossible => return None,
            CacheAnswer::Miss => {}
        }

        let text = read(path)?;
        let plausible = wanted.is_none_or(|wanted| may_declare_name(&text, wanted));
        let result = if plausible { parse_name(&text) } else { None };
        let cached_name = if plausible {
            CachedName::Parsed(result.clone())
        } else {
            CachedName::Unparsed
        };

        if let Some(stamp) = stamp {
            let block = frontmatter_block(&text);
            if block.len() <= NAME_BLOCK_MAX_BYTES {
                self.publish_entry(path, stamp, block, &cached_name, now, generation);
            }
        }
        result
    }

    fn publish_entry(
        &self,
        path: &Path,
        stamp: FileStamp,
        block: &str,
        name: &CachedName,
        published_at: Duration,
        generation: u64,
    ) {
        let mut state = self.state_lock();
        if state.generation != generation {
            return;
        }
        if state.entries.len() >= NAME_STAT_CACHE_MAX {
            state.entries.clear();
        }
        state.entries.insert(
            path.to_path_buf(),
            NameStatEntry {
                stamp,
                block: block.to_owned(),
                name: name.clone(),
                published_at,
            },
        );
    }

    /// Resolve a skill document's declared name with the crate's bounded
    /// standard-library reader and frontmatter parser.
    ///
    /// This convenience wrapper reads at most
    /// [`MAX_SKILL_FILE_BYTES`](crate::frontmatter::MAX_SKILL_FILE_BYTES) and
    /// otherwise has the same cache contract as [`lookup_name`](Self::lookup_name).
    #[must_use]
    pub fn declared_name(&self, path: &Path, wanted: Option<&str>) -> Option<String> {
        self.lookup_name(path, wanted, read_declared_name_text, parse_declared_name)
    }

    fn state_lock(&self) -> MutexGuard<'_, CacheState> {
        match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                let mut state = poisoned.into_inner();
                state.entries.clear();
                state.devices.clear();
                state.generation = state.generation.wrapping_add(1);
                self.state.clear_poison();
                state
            }
        }
    }
}

fn read_declared_name_text(path: &Path) -> Option<String> {
    let file = File::open(path).ok()?;
    let metadata = file.metadata().ok()?;
    if !metadata.is_file() {
        return None;
    }
    let max_bytes = u64::try_from(crate::frontmatter::MAX_SKILL_FILE_BYTES).ok()?;
    if metadata.len() > max_bytes {
        return None;
    }
    let mut bytes = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .ok()?;
    if u64::try_from(bytes.len()).ok()? > max_bytes {
        return None;
    }
    String::from_utf8(bytes).ok()
}

fn parse_declared_name(text: &str) -> Option<String> {
    crate::frontmatter::parse_frontmatter_metadata(text)
        .ok()
        .map(|parsed| parsed.frontmatter.name)
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use tempfile::tempdir;

    use super::*;

    type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

    const MOUNTINFO: &str = "\
22 1 259:2 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p2 rw,errors=remount-ro
24 22 0:21 / /proc rw,nosuid,nodev,noexec,relatime shared:12 - proc proc rw
61 22 8:17 / /media/usb rw,relatime shared:30 master:7 - vfat /dev/sdb1 rw,fmask=0022
62 22 0:52 / /mnt/share rw,relatime - nfs4 server:/export rw,vers=4.2
63 22 0:53 / /mnt/My\\040Drive rw - fuse.sshfs host:/ rw,user_id=1000
64 22 259:2 /home /srv/home rw,relatime shared:1 - ext4 /dev/nvme0n1p2 rw
";

    #[derive(Debug)]
    struct TestResolver {
        filesystem: Mutex<Option<String>>,
        calls: AtomicUsize,
    }

    impl TestResolver {
        fn new(filesystem: Option<&str>) -> Self {
            Self {
                filesystem: Mutex::new(filesystem.map(ToOwned::to_owned)),
                calls: AtomicUsize::new(0),
            }
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl FilesystemTypeResolver for TestResolver {
        fn filesystem_type(&self, _path: &Path, _st_dev: u64) -> Option<String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.filesystem
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone()
        }
    }

    #[derive(Debug)]
    struct TestClock {
        wall: Mutex<SystemTime>,
        monotonic: Mutex<Duration>,
    }

    impl TestClock {
        fn new(wall: SystemTime) -> Self {
            Self {
                wall: Mutex::new(wall),
                monotonic: Mutex::new(Duration::ZERO),
            }
        }

        fn advance(&self, delta: Duration) {
            let mut monotonic = self
                .monotonic
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *monotonic = (*monotonic).saturating_add(delta);
        }

        fn set_wall(&self, wall: SystemTime) {
            *self
                .wall
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = wall;
        }
    }

    impl StatClock for TestClock {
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

    fn cache_with(
        filesystem: Option<&str>,
    ) -> (DeclaredNameStatCache, Arc<TestResolver>, Arc<TestClock>) {
        let clock = Arc::new(TestClock::new(SystemTime::now() + Duration::from_secs(60)));
        let resolver = Arc::new(TestResolver::new(filesystem));
        let cache = DeclaredNameStatCache::with_components(resolver.clone(), clock.clone());
        (cache, resolver, clock)
    }

    fn write_skill(directory: &Path, folder: &str, declared: &str) -> TestResult<PathBuf> {
        let skill_dir = directory.join(folder);
        std::fs::create_dir_all(&skill_dir)?;
        let path = skill_dir.join("SKILL.md");
        std::fs::write(
            &path,
            format!("---\nname: {declared}\ndescription: d.\n---\nbody\n"),
        )?;
        Ok(path)
    }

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
                std::fs::read_to_string(candidate).ok()
            },
            parse_declared_name,
        )
    }

    #[test]
    fn mountinfo_lookup_returns_the_first_device_type() {
        assert_eq!(
            fs_type_from_mountinfo(MOUNTINFO, 259, 2).as_deref(),
            Some("ext4")
        );
        assert_eq!(
            fs_type_from_mountinfo(MOUNTINFO, 8, 17).as_deref(),
            Some("vfat")
        );
        assert_eq!(
            fs_type_from_mountinfo(MOUNTINFO, 0, 52).as_deref(),
            Some("nfs4")
        );
        assert_eq!(
            fs_type_from_mountinfo(MOUNTINFO, 0, 53).as_deref(),
            Some("fuse.sshfs")
        );
        assert_eq!(
            fs_type_from_mountinfo(MOUNTINFO, 0, 21).as_deref(),
            Some("proc")
        );
        assert_eq!(fs_type_from_mountinfo(MOUNTINFO, 8, 1), None);
    }

    #[test]
    fn mountinfo_malformed_lines_are_unknown() {
        assert_eq!(
            fs_type_from_mountinfo("22 1 8:1 / / rw\n23 1 8:2 / /x rw - \n", 8, 1),
            None
        );
        assert_eq!(fs_type_from_mountinfo("23 1 8:2 / /x rw - \n", 8, 2), None);
        assert_eq!(fs_type_from_mountinfo("short 8:1", 8, 1), None);
    }

    #[test]
    fn device_encoding_roundtrips_major_and_minor_bits() {
        let encode = |maj: u32, min: u32| -> u64 {
            ((u64::from(maj & 0xfff)) << 8)
                | ((u64::from(maj & !0xfff)) << 32)
                | u64::from(min & 0xff)
                | ((u64::from(min & !0xff)) << 12)
        };
        for (major, minor) in [
            (0x123_u32, 0x45_u32),
            (0x1234, 0x567),
            (0x1234_5678, 0x9abc_def0),
        ] {
            let device = encode(major, minor);
            assert_eq!(device_major(device), major);
            assert_eq!(device_minor(device), minor);
        }
    }

    #[test]
    fn allowlist_matches_local_posix_and_rejects_network_or_foreign_filesystems() {
        for trusted in [
            "ext2", "ext3", "ext4", "xfs", "btrfs", "zfs", "tmpfs", "overlay", "apfs", "hfs", "ufs",
        ] {
            assert!(
                is_local_posix_filesystem(trusted),
                "{trusted} must be local"
            );
            assert!(is_local_posix_filesystem(&trusted.to_uppercase()));
        }
        for untrusted in [
            "vfat",
            "msdos",
            "exfat",
            "fat",
            "nfs",
            "nfs4",
            "cifs",
            "smbfs",
            "smb3",
            "fuse",
            "fuse.sshfs",
            "fuseblk",
            "ntfs3",
            "unknown",
        ] {
            assert!(
                !is_local_posix_filesystem(untrusted),
                "{untrusted} must be read fresh"
            );
        }
    }

    #[test]
    fn settled_stamp_window_is_exactly_two_seconds() {
        let base_ns = 1_500_000_000_i128;
        let stamp = FileStamp {
            device: 1,
            inode: 2,
            modified_ns: 1_000_000_000,
            changed_ns: base_ns,
            len: 8,
        };
        let base = UNIX_EPOCH + Duration::from_millis(1_500);
        assert!(!stamp.is_settled(base + Duration::from_millis(1_999)));
        assert!(stamp.is_settled(base + Duration::from_secs(2)));
        assert!(!stamp.is_settled(UNIX_EPOCH));
    }

    #[cfg(unix)]
    #[test]
    fn settled_stamps_are_supported_on_unix() {
        assert!(settled_stamps_supported());
    }

    #[cfg(not(unix))]
    #[test]
    fn settled_stamps_fail_closed_off_unix() {
        assert!(!settled_stamps_supported());
    }

    #[cfg(unix)]
    #[test]
    fn trusted_local_filesystems_answer_from_the_cache() -> TestResult {
        for filesystem in [
            Some("ext4"),
            Some("apfs"),
            Some("tmpfs"),
            Some("btrfs"),
            Some("overlay"),
            Some("hfs"),
        ] {
            let directory = tempdir()?;
            let path = write_skill(directory.path(), "alias-dir", "alpha")?;
            let (cache, resolver, _clock) = cache_with(filesystem);
            let reads = AtomicUsize::new(0);
            assert_eq!(
                lookup(&cache, &path, Some("alpha"), &reads).as_deref(),
                Some("alpha")
            );
            assert_eq!(
                lookup(&cache, &path, Some("alpha"), &reads).as_deref(),
                Some("alpha")
            );
            assert_eq!(reads.load(Ordering::SeqCst), 1, "{filesystem:?}");
            assert_eq!(resolver.calls(), 1, "{filesystem:?}");
            assert_eq!(cache.len(), 1, "{filesystem:?}");
        }
        Ok(())
    }

    #[test]
    fn untrusted_filesystems_are_read_on_every_lookup() -> TestResult {
        for filesystem in [
            Some("vfat"),
            Some("exfat"),
            Some("nfs4"),
            Some("cifs"),
            Some("fuse.sshfs"),
            Some("unknown"),
            None,
        ] {
            let directory = tempdir()?;
            let path = write_skill(directory.path(), "alias-dir", "alpha")?;
            let (cache, _resolver, _clock) = cache_with(filesystem);
            let reads = AtomicUsize::new(0);
            assert_eq!(
                lookup(&cache, &path, Some("alpha"), &reads).as_deref(),
                Some("alpha")
            );
            assert_eq!(
                lookup(&cache, &path, Some("alpha"), &reads).as_deref(),
                Some("alpha")
            );
            assert_eq!(reads.load(Ordering::SeqCst), 2, "{filesystem:?}");
            assert!(cache.is_empty(), "{filesystem:?}");
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn impossible_frontmatter_is_rejected_without_a_second_read() -> TestResult {
        let directory = tempdir()?;
        let path = write_skill(directory.path(), "alias-dir", "alpha")?;
        let (cache, _resolver, _clock) = cache_with(Some("ext4"));
        let reads = AtomicUsize::new(0);
        assert_eq!(
            lookup(&cache, &path, Some("alpha"), &reads).as_deref(),
            Some("alpha")
        );
        assert_eq!(lookup(&cache, &path, Some("omega"), &reads), None);
        assert_eq!(reads.load(Ordering::SeqCst), 1);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn entries_expire_after_the_ttl() -> TestResult {
        let directory = tempdir()?;
        let path = write_skill(directory.path(), "alias-dir", "alpha")?;
        let (cache, _resolver, clock) = cache_with(Some("ext4"));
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

        clock.advance(NAME_STAT_TTL + Duration::from_nanos(1));
        assert_eq!(
            lookup(&cache, &path, Some("alpha"), &reads).as_deref(),
            Some("alpha")
        );
        assert_eq!(reads.load(Ordering::SeqCst), 2);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn wall_clock_rollback_fails_closed_and_forces_a_fresh_read() -> TestResult {
        let directory = tempdir()?;
        let path = write_skill(directory.path(), "alias-dir", "alpha")?;
        let base = SystemTime::now();
        let file = std::fs::OpenOptions::new().write(true).open(&path)?;
        file.set_modified(base + Duration::from_secs(10))?;
        let clock = Arc::new(TestClock::new(base + Duration::from_secs(100)));
        let resolver = Arc::new(TestResolver::new(Some("ext4")));
        let cache = DeclaredNameStatCache::with_components(resolver, clock.clone());
        let reads = AtomicUsize::new(0);

        assert_eq!(
            lookup(&cache, &path, Some("alpha"), &reads).as_deref(),
            Some("alpha")
        );
        assert_eq!(reads.load(Ordering::SeqCst), 1);
        assert_eq!(cache.len(), 1);
        let generation = cache.generation();

        clock.set_wall(base + Duration::from_secs(50));
        assert_eq!(
            lookup(&cache, &path, Some("alpha"), &reads).as_deref(),
            Some("alpha")
        );
        assert_eq!(reads.load(Ordering::SeqCst), 2);
        assert!(cache.is_empty());
        assert_eq!(cache.device_count(), 0);
        assert_eq!(cache.generation(), generation.wrapping_add(1));
        Ok(())
    }

    #[test]
    fn device_verdict_expires_after_the_ttl() {
        let clock = Arc::new(TestClock::new(SystemTime::now()));
        let resolver = Arc::new(TestResolver::new(Some("ext4")));
        let cache = DeclaredNameStatCache::with_components(resolver.clone(), clock.clone());
        assert!(cache.device_stamps_trusted(Path::new("/a"), 7));
        assert!(cache.device_stamps_trusted(Path::new("/b"), 7));
        assert_eq!(resolver.calls(), 1);
        clock.advance(NAME_STAT_TTL + Duration::from_nanos(1));
        assert!(cache.device_stamps_trusted(Path::new("/a"), 7));
        assert_eq!(resolver.calls(), 2);
    }

    #[test]
    fn clear_advances_the_generation_and_drops_verdicts() {
        let clock = Arc::new(TestClock::new(SystemTime::now()));
        let resolver = Arc::new(TestResolver::new(Some("ext4")));
        let cache = DeclaredNameStatCache::with_components(resolver.clone(), clock);
        assert!(cache.device_stamps_trusted(Path::new("/a"), 7));
        let generation = cache.generation();
        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.device_count(), 0);
        assert_eq!(cache.generation(), generation.wrapping_add(1));
        assert!(cache.device_stamps_trusted(Path::new("/a"), 7));
        assert_eq!(resolver.calls(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn a_lookup_racing_clear_does_not_republish() -> TestResult {
        let directory = tempdir()?;
        let path = write_skill(directory.path(), "alias-dir", "alpha")?;
        let (cache, _resolver, _clock) = cache_with(Some("ext4"));
        let result = cache.lookup_name(
            &path,
            Some("alpha"),
            |candidate| {
                cache.clear();
                std::fs::read_to_string(candidate).ok()
            },
            parse_declared_name,
        );
        assert_eq!(result.as_deref(), Some("alpha"));
        assert!(cache.is_empty());
        assert_eq!(cache.device_count(), 0);
        Ok(())
    }

    #[derive(Debug)]
    struct ClearingResolver {
        cache: Mutex<std::sync::Weak<DeclaredNameStatCache>>,
        calls: AtomicUsize,
    }

    impl ClearingResolver {
        fn new() -> Self {
            Self {
                cache: Mutex::new(std::sync::Weak::new()),
                calls: AtomicUsize::new(0),
            }
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl FilesystemTypeResolver for ClearingResolver {
        fn filesystem_type(&self, _path: &Path, _st_dev: u64) -> Option<String> {
            if self.calls.fetch_add(1, Ordering::SeqCst) == 0
                && let Some(cache) = self
                    .cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .upgrade()
            {
                cache.clear();
            }
            Some("ext4".to_owned())
        }
    }

    #[test]
    fn a_device_resolution_racing_clear_is_not_retained() {
        let clock = Arc::new(TestClock::new(SystemTime::now()));
        let resolver = Arc::new(ClearingResolver::new());
        let cache = Arc::new(DeclaredNameStatCache::with_components(
            resolver.clone(),
            clock,
        ));
        *resolver
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Arc::downgrade(&cache);

        assert!(cache.device_stamps_trusted(Path::new("/a"), 9));
        assert_eq!(cache.device_count(), 0);
        assert!(cache.device_stamps_trusted(Path::new("/a"), 9));
        assert_eq!(resolver.calls(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn a_lookup_whose_device_resolution_races_clear_does_not_publish() -> TestResult {
        let directory = tempdir()?;
        let path = write_skill(directory.path(), "alias-dir", "alpha")?;
        let clock = Arc::new(TestClock::new(SystemTime::now() + Duration::from_secs(60)));
        let resolver = Arc::new(ClearingResolver::new());
        let cache = Arc::new(DeclaredNameStatCache::with_components(
            resolver.clone(),
            clock,
        ));
        *resolver
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Arc::downgrade(&cache);

        let result = cache.lookup_name(
            &path,
            Some("alpha"),
            |candidate| std::fs::read_to_string(candidate).ok(),
            parse_declared_name,
        );
        assert_eq!(result.as_deref(), Some("alpha"));
        assert!(cache.is_empty());
        assert_eq!(cache.device_count(), 0);
        Ok(())
    }

    fn contains_entry(cache: &DeclaredNameStatCache, path: &Path) -> bool {
        cache.state_lock().entries.contains_key(path)
    }

    #[cfg(unix)]
    fn entry_stamp(cache: &DeclaredNameStatCache, path: &Path) -> Option<FileStamp> {
        cache
            .state_lock()
            .entries
            .get(path)
            .map(|entry| entry.stamp)
    }

    #[test]
    fn the_entry_map_stays_bounded_at_four_thousand_ninety_six() {
        let clock = Arc::new(TestClock::new(SystemTime::now()));
        let resolver = Arc::new(TestResolver::new(Some("ext4")));
        let cache = DeclaredNameStatCache::with_components(resolver, clock);
        let generation = cache.generation();
        for index in 0..=NAME_STAT_CACHE_MAX {
            let path = PathBuf::from(format!("/cache/{index}"));
            cache.publish_entry(
                &path,
                FileStamp {
                    device: 1,
                    inode: u64::try_from(index).unwrap_or(u64::MAX),
                    modified_ns: 0,
                    changed_ns: 0,
                    len: 0,
                },
                "",
                &CachedName::Parsed(Some("alpha".to_owned())),
                Duration::ZERO,
                generation,
            );
        }
        assert_eq!(cache.len(), 1);
        assert!(contains_entry(&cache, Path::new("/cache/4096")));
        assert!(!contains_entry(&cache, Path::new("/cache/0")));
    }

    #[test]
    fn oversized_frontmatter_blocks_are_not_retained() -> TestResult {
        let directory = tempdir()?;
        let skill_dir = directory.path().join("alias-dir");
        std::fs::create_dir_all(&skill_dir)?;
        let path = skill_dir.join("SKILL.md");
        let padding = "x".repeat(NAME_BLOCK_MAX_BYTES);
        std::fs::write(
            &path,
            format!("---\nname: alpha\ndescription: d.\npadding: {padding}\n---\nbody\n"),
        )?;
        let (cache, _resolver, _clock) = cache_with(Some("ext4"));
        let result = cache.lookup_name(
            &path,
            Some("alpha"),
            |candidate| std::fs::read_to_string(candidate).ok(),
            |_text| Some("alpha".to_owned()),
        );
        assert_eq!(result.as_deref(), Some("alpha"));
        assert!(cache.is_empty());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn the_stamp_is_taken_before_the_read() -> TestResult {
        let directory = tempdir()?;
        let path = write_skill(directory.path(), "alias-dir", "alpha")?;
        let (cache, _resolver, _clock) = cache_with(Some("ext4"));
        let stamp_before_read = cache.settled_stamp(&path);
        assert!(stamp_before_read.is_some());

        let reads = AtomicUsize::new(0);
        let first = cache.lookup_name(
            &path,
            Some("alpha"),
            |candidate| {
                let text = std::fs::read_to_string(candidate).ok();
                if reads.fetch_add(1, Ordering::SeqCst) == 0
                    && let Some(current) = text.as_deref()
                {
                    std::fs::write(candidate, current.replace("alpha", "omega").as_bytes()).ok();
                }
                text
            },
            parse_declared_name,
        );
        assert_eq!(first.as_deref(), Some("alpha"));
        assert_eq!(
            entry_stamp(&cache, &path),
            stamp_before_read,
            "the published entry must carry the pre-read stamp"
        );

        // Force a visible stamp change even on a coarse filesystem tick so
        // the second lookup cannot be answered from the pre-write entry.
        let file = std::fs::OpenOptions::new().write(true).open(&path)?;
        file.set_modified(SystemTime::now() + Duration::from_secs(120))?;

        let second = lookup(&cache, &path, Some("omega"), &reads);
        assert_eq!(second.as_deref(), Some("omega"));
        assert_eq!(reads.load(Ordering::SeqCst), 2);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_reads_the_real_mount_table() -> TestResult {
        use std::os::unix::fs::MetadataExt as _;

        let metadata = std::fs::metadata("/proc")?;
        assert_eq!(
            filesystem_type(Path::new("/proc"), metadata.dev()).as_deref(),
            Some("proc")
        );
        Ok(())
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn non_linux_filesystem_type_fails_closed() {
        assert_eq!(filesystem_type(Path::new("/"), 0), None);
    }

    #[cfg(not(unix))]
    #[test]
    fn non_unix_metadata_stamps_fail_closed() -> TestResult {
        let directory = tempdir()?;
        let path = directory.path().join("skill.md");
        std::fs::write(&path, "---\nname: alpha\n---\n")?;
        let metadata = std::fs::metadata(path)?;
        assert!(FileStamp::from_metadata(&metadata).is_none());
        Ok(())
    }
}
