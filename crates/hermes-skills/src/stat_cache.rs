//! Local POSIX filesystem detection and a bounded declared-name stat cache.
//!
//! A skill lookup that checks every `SKILL.md` for its declared `name:` would
//! otherwise read every document on every call. [`DeclaredNameStatCache`] keeps
//! only the bounded frontmatter block and the parsed name for a path while the
//! file's `(mount generation, device, inode, mtime, ctime, size)` stamp is
//! unchanged, the stamp is settled, and the device is an allowlisted local
//! POSIX filesystem whose `ctime` is stamped by this host's kernel clock.
//!
//! The stamp is always taken before the file is read. A recent change (within
//! [`SETTLE_WINDOW`]) is read again because a same-size rewrite can keep a
//! coarse timestamp tick. Windows, FAT/exFAT, network, FUSE, and unknown
//! filesystems are never trusted, so those paths are always read fresh.
//! Entries expire after [`NAME_STAT_TTL`], and [`clear`] advances a
//! generation so a lookup already in flight cannot republish a stale entry.
//!
//! An unmount and a new mount can reuse a `st_dev`, so a cached filesystem
//! trust verdict is keyed by `(mount generation, device)`: the generation
//! comes from [`MountTableWatch`], the kernel's own mount-table-change
//! signal, and a mount or unmount retires every verdict. The stamp carries the
//! generation read before its stat, so a name cached on one trusted filesystem
//! is never served after another trusted filesystem replaces it on the same
//! device with identical file metadata. Without a mount-change signal
//! (non-Linux targets, an unreadable mount table) no stamp vouches for its
//! file: every lookup reads it.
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
use std::io::{self, Read as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};

use crate::frontmatter::{frontmatter_block, may_declare_name};

/// Path of the Linux mount table read for filesystem detection and tracking.
const MOUNTINFO_PATH: &str = "/proc/self/mountinfo";

/// Maximum number of declared-name entries retained by one cache.
pub const NAME_STAT_CACHE_MAX: usize = 4_096;

/// Maximum frontmatter block size retained per cache entry, in bytes.
pub const NAME_BLOCK_MAX_BYTES: usize = 64 * 1024;

/// Minimum age of a file's last change before its stamp may vouch for content.
pub const SETTLE_WINDOW: Duration = Duration::from_secs(2);

/// Maximum age of a declared-name entry.
pub const NAME_STAT_TTL: Duration = Duration::from_secs(300);

/// Maximum filesystem trust verdicts retained before the device map is
/// cleared. The bound keeps memory finite when a host churns generations or
/// device numbers.
pub const DEVICE_VERDICTS_MAX: usize = 256;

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
/// [`MOUNTINFO_MAX_BYTES`]. A device the table does not list (a nested btrfs
/// subvolume, a non-directory on an overlay spanning filesystems) and every
/// non-Linux target resolve to `Ok(None)`. A mount table that cannot be read
/// is `Err`: unreadable is not unknown, and a caller must not keep the
/// answer as a verdict.
///
/// Non-Linux targets intentionally fail closed to fresh reads: resolving
/// Darwin's `statfs` would require unsafe FFI, which this crate forbids. The
/// allowlist still recognizes `apfs`, `hfs`, and `ufs` when an embedder injects
/// a resolver through [`DeclaredNameStatCache::with_components`].
///
/// # Errors
///
/// Returns the read error when the Linux mount table cannot be read, is
/// oversized, or is not valid UTF-8.
pub fn filesystem_type(path: &Path, st_dev: u64) -> io::Result<Option<String>> {
    #[cfg(target_os = "linux")]
    {
        let _ = path;
        let table = read_mountinfo_bounded_at(Path::new(MOUNTINFO_PATH))?;
        Ok(fs_type_from_mountinfo(
            &table,
            device_major(st_dev),
            device_minor(st_dev),
        ))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (path, st_dev);
        Ok(None)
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

/// Read the Linux mount table with a bounded reader.
///
/// An open or read failure, a table over [`MOUNTINFO_MAX_BYTES`], and a table
/// that is not valid UTF-8 are all errors: an unreadable table must be treated
/// as untrusted rather than unknown, and never cached as a verdict.
fn read_mountinfo_bounded_at(path: &Path) -> io::Result<String> {
    let file = File::open(path)?;
    let mut bytes = Vec::new();
    file.take(MOUNTINFO_MAX_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MOUNTINFO_MAX_BYTES {
        return Err(io::Error::other(
            "mount table exceeds the bounded read limit",
        ));
    }
    String::from_utf8(bytes).map_err(|_| io::Error::other("mount table is not valid UTF-8"))
}

/// Injectable provider of the host's mount-table change generation.
///
/// The counter must move on every mount or unmount this process can observe
/// and stay stable while the table is unchanged. `None` reports that no
/// mount-change signal exists on this host: nothing derived from the mount
/// table may be reused, so a caller keeping answers must re-derive them on
/// every use instead of trusting a cached one.
pub trait MountTableWatch: Send + Sync {
    /// The current mount-table generation, or `None` without a signal.
    fn generation(&self) -> Option<u64>;
}

/// One transactional snapshot of the mount-table watch.
#[derive(Debug, Default)]
struct MountWatchState {
    /// Full SHA-256 digest of the last table read.
    digest: Option<[u8; 32]>,
    /// Monotonic generation advanced on every table or process change.
    generation: u64,
}

/// Number of independent state slots a fork may rotate through.
const MOUNT_WATCH_SLOTS: usize = 8;

/// Transactional watch over the Linux `/proc/self/mountinfo` table.
///
/// Every [`generation`](MountTableWatch::generation) call reads the table with
/// the bounded reader, digests it, and then compares and updates the digest
/// and generation inside one critical section. A digest change bumps the
/// counter, and the kernel allocates fresh mount IDs for every new mount, so
/// two different mount tables never share a digest while an unchanged table
/// keeps the counter stable. Because the comparison, the digest update, and
/// the increment land together, no caller can observe a new digest paired with
/// an old generation. A table that cannot be read reports `None` (no signal),
/// which callers treat as fail-closed, and non-Linux targets have no `/proc`
/// mount table at all, so they always report `None`.
///
/// A fork inherits every mutex in the parent's locked state, so a child whose
/// PID differs from `owner_pid` never touches the parent's slot. Instead it
/// rotates to a fresh slot claimed with a non-blocking
/// [`try_lock`](Mutex::try_lock), initializes it from the monotonic
/// `latest_generation`, and only then does it read the table. The process id
/// is checked before any lock, so a child can never wedge on a mutex the
/// parent held across `fork()`.
///
/// The watch mutex is recovered after a panic (`PoisonError::into_inner`), so
/// one failed reader cannot disable mount tracking for the whole process.
#[derive(Debug)]
pub struct ProcMountinfoWatch {
    mountinfo_path: PathBuf,
    /// Process that owns the currently active slot.
    owner_pid: AtomicU32,
    /// Index into `slots` of the state this process may lock.
    active_slot: AtomicUsize,
    /// Newest generation published by any slot, monotonic across forks.
    latest_generation: AtomicU64,
    /// Independent state slots; a forked child switches to a fresh one so it
    /// never inherits a mutex the parent held across `fork()`.
    slots: [Mutex<MountWatchState>; MOUNT_WATCH_SLOTS],
    /// Test-only process id override used to simulate a fork deterministically.
    #[cfg(test)]
    pid_override: AtomicU32,
}

static SHARED_PROC_MOUNTINFO_WATCH: LazyLock<Arc<ProcMountinfoWatch>> =
    LazyLock::new(|| Arc::new(ProcMountinfoWatch::new()));

impl Default for ProcMountinfoWatch {
    fn default() -> Self {
        Self::new()
    }
}

impl ProcMountinfoWatch {
    /// Construct a watch over the live Linux mount table.
    #[must_use]
    pub fn new() -> Self {
        let pid = std::process::id();
        Self {
            mountinfo_path: PathBuf::from(MOUNTINFO_PATH),
            owner_pid: AtomicU32::new(pid),
            active_slot: AtomicUsize::new(0),
            latest_generation: AtomicU64::new(0),
            slots: std::array::from_fn(|_| Mutex::new(MountWatchState::default())),
            #[cfg(test)]
            pid_override: AtomicU32::new(pid),
        }
    }

    /// The process id used to detect a fork before any lock is taken.
    #[cfg_attr(not(test), allow(clippy::unused_self))]
    fn current_pid(&self) -> u32 {
        #[cfg(test)]
        {
            self.pid_override.load(Ordering::Acquire)
        }
        #[cfg(not(test))]
        {
            std::process::id()
        }
    }

    /// The process-wide shared watch over the live mount table, so every cache
    /// in this process derives its generations from one reader.
    #[must_use]
    pub fn shared() -> Arc<Self> {
        Arc::clone(&SHARED_PROC_MOUNTINFO_WATCH)
    }

    /// Construct a watch over one mount table file instead of the live one.
    #[cfg(all(test, target_os = "linux"))]
    fn with_mountinfo_path(mountinfo_path: PathBuf) -> Self {
        Self {
            mountinfo_path,
            ..Self::new()
        }
    }

    /// Override the owning and current process ids to model a fork.
    #[cfg(all(test, target_os = "linux"))]
    fn set_pids(&self, owner_pid: u32, current_pid: u32) {
        self.owner_pid.store(owner_pid, Ordering::SeqCst);
        self.pid_override.store(current_pid, Ordering::SeqCst);
    }

    #[cfg(all(test, target_os = "linux"))]
    fn snapshot(&self) -> (Option<[u8; 32]>, u64) {
        let slot = self.active_slot.load(Ordering::Acquire);
        let Some(mutex) = self.slots.get(slot) else {
            return (None, 0);
        };
        let state = mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (state.digest, state.generation)
    }
}

impl MountTableWatch for ProcMountinfoWatch {
    fn generation(&self) -> Option<u64> {
        if !cfg!(target_os = "linux") {
            return None;
        }
        // Read the process id before touching any lock. A forked child that
        // inherited a lock the parent held across `fork()` must not block on
        // it, so the PID check happens first.
        let current_pid = self.current_pid();
        let observed_pid = self.owner_pid.load(Ordering::Acquire);
        if current_pid != observed_pid {
            // This process is a fork child. Advance to a fresh slot instead of
            // ever locking the parent's slot.
            let next_slot = self.active_slot.load(Ordering::Acquire).saturating_add(1);
            if next_slot >= self.slots.len() {
                // Every slot is used: fail closed, never trust a stale stamp.
                return None;
            }
            let next_generation = self
                .latest_generation
                .load(Ordering::Acquire)
                .saturating_add(1);
            // A fresh `try_lock` claims the new slot and fails closed if a
            // strange fork chain ever left it contended.
            let Ok(mut fresh) = self.slots[next_slot].try_lock() else {
                return None;
            };
            fresh.digest = None;
            fresh.generation = next_generation;
            let switched = self
                .owner_pid
                .compare_exchange(
                    observed_pid,
                    current_pid,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok();
            if switched {
                self.active_slot.store(next_slot, Ordering::Release);
            }
            drop(fresh);
            if !switched {
                return None;
            }
        }
        let slot = self.active_slot.load(Ordering::Acquire);
        let mutex = self.slots.get(slot)?;
        // The read and the state update share one lock, so a table snapshot,
        // its digest, and the generation it implies can never be split across
        // two critical sections.
        let mut state = mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let table = read_mountinfo_bounded_at(&self.mountinfo_path).ok()?;
        let digest = mountinfo_digest(table.as_bytes());
        if state.digest != Some(digest) {
            state.digest = Some(digest);
            state.generation = state.generation.wrapping_add(1);
        }
        self.latest_generation
            .store(state.generation, Ordering::Release);
        Some(state.generation)
    }
}

/// Full SHA-256 digest of a mount table.
///
/// The kernel writes a fresh mount ID on every mount, so equal digests mean
/// the same set of mounts: content identity is the change signal.
fn mountinfo_digest(table: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(table);
    let mut bytes = [0_u8; 32];
    bytes.copy_from_slice(digest.as_slice());
    bytes
}

/// A stable file identity and timestamp stamp used for cache validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FileStamp {
    /// Mount-table generation observed before the stat that built this stamp.
    ///
    /// Identical file metadata on a remounted filesystem says nothing about
    /// its contents; only the generation tells two mounts apart.
    pub mount_generation: u64,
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
    /// Build a stamp from metadata and the mount generation observed before
    /// the stat, or `None` when this target cannot provide a trustworthy
    /// `ctime`.
    ///
    /// Unix uses `MetadataExt`; Windows and every other target fail closed
    /// because a creation-time `ctime` cannot detect an mtime-restoring
    /// rewrite.
    #[must_use]
    pub fn from_metadata(metadata: &Metadata, mount_generation: u64) -> Option<Self> {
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
                mount_generation,
                device: metadata.dev(),
                inode: metadata.ino(),
                modified_ns: nanos(metadata.mtime(), metadata.mtime_nsec()),
                changed_ns: nanos(metadata.ctime(), metadata.ctime_nsec()),
                len: metadata.len(),
            })
        }
        #[cfg(not(unix))]
        {
            let _ = mount_generation;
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

    /// Monotonic clock used for declared-name entry TTLs.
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
    ///
    /// `Ok(None)` reports an unknown filesystem (an unsupported target or a
    /// device the mount table does not list); `Err` reports a mount table
    /// that cannot be read, which callers must treat as untrusted without
    /// caching a verdict.
    ///
    /// # Errors
    ///
    /// Returns an error when the mount table backing the resolution cannot
    /// be read.
    fn filesystem_type(&self, path: &Path, st_dev: u64) -> io::Result<Option<String>>;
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
    fn filesystem_type(&self, path: &Path, st_dev: u64) -> io::Result<Option<String>> {
        filesystem_type(path, st_dev)
    }
}

impl<F> FilesystemTypeResolver for F
where
    F: Fn(&Path, u64) -> io::Result<Option<String>> + Send + Sync,
{
    fn filesystem_type(&self, path: &Path, st_dev: u64) -> io::Result<Option<String>> {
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

#[derive(Debug, Default)]
struct CacheState {
    generation: u64,
    high_water_wall_ns: Option<i128>,
    entries: HashMap<PathBuf, NameStatEntry>,
    devices: HashMap<(u64, u64), bool>,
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
    mount_watch: Arc<dyn MountTableWatch>,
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
    /// Construct a cache using the system filesystem resolver, clock, and
    /// shared mount-table watch.
    #[must_use]
    pub fn new() -> Self {
        Self::with_components(
            Arc::new(SystemFilesystemTypeResolver::new()),
            Arc::new(SystemClock::new()),
            ProcMountinfoWatch::shared(),
        )
    }

    /// Construct a cache over an injected resolver, clock, and mount watch.
    #[must_use]
    pub fn with_components(
        resolver: Arc<dyn FilesystemTypeResolver>,
        clock: Arc<dyn StatClock>,
        mount_watch: Arc<dyn MountTableWatch>,
    ) -> Self {
        Self {
            resolver,
            clock,
            mount_watch,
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

    /// Whether `st_dev` (holding `path`) is an allowlisted local POSIX
    /// filesystem.
    ///
    /// `before_stat` is the mount generation observed before the stat that
    /// reported `st_dev`: a change across the stat, or a mount-change signal
    /// that is no longer available, means the stamp may describe the old
    /// mount, so it is not trusted this time. The verdict is cached per
    /// `(mount generation, device)`, so a mount or unmount, which can hand a
    /// device number to another filesystem, retires every verdict; a
    /// resolution that races [`clear`](Self::clear) returns its own answer
    /// but is not retained. An unreadable mount table is untrusted and never
    /// cached.
    #[must_use]
    pub fn device_stamps_trusted(&self, path: &Path, st_dev: u64, before_stat: u64) -> bool {
        self.device_stamps_trusted_at(path, st_dev, before_stat, self.generation())
    }

    fn device_stamps_trusted_at(
        &self,
        path: &Path,
        st_dev: u64,
        before_stat: u64,
        generation: u64,
    ) -> bool {
        let Some(current) = self.mount_watch.generation() else {
            // The signal was lost between the stat and the verdict: nothing
            // vouches for the stamp anymore.
            return false;
        };
        if current != before_stat {
            return false;
        }
        let key = (current, st_dev);
        {
            let state = self.state_lock();
            if state.generation != generation {
                return false;
            }
            if let Some(verdict) = state.devices.get(&key) {
                return *verdict;
            }
        }
        let trusted = match self.resolver.filesystem_type(path, st_dev) {
            Ok(filesystem) => filesystem.as_deref().is_some_and(is_local_posix_filesystem),
            // Unreadable mount table: untrusted now, resolved again next time.
            Err(_) => return false,
        };
        let mut state = self.state_lock();
        if state.generation == generation {
            if state.devices.len() >= DEVICE_VERDICTS_MAX {
                state.devices.clear();
            }
            state.devices.insert(key, trusted);
        }
        trusted
    }

    /// Return a settled, trusted file stamp for `path`, or `None`.
    ///
    /// `None` means the caller must read the file: the path could not be
    /// statted, this target is Windows or another non-Unix target, no
    /// mount-change signal is available (without one, identical metadata on a
    /// remounted filesystem cannot be told from the original, so no stamp
    /// vouches for its file), the device filesystem is not an allowlisted
    /// local POSIX one, or the last change is inside [`SETTLE_WINDOW`].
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
            let before_stat = self.mount_watch.generation()?;
            let metadata = std::fs::metadata(path).ok()?;
            let stamp = FileStamp::from_metadata(&metadata, before_stat)?;
            if !self.device_stamps_trusted_at(path, stamp.device, before_stat, generation) {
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
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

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
        unreadable: AtomicBool,
        calls: AtomicUsize,
    }

    impl TestResolver {
        fn new(filesystem: Option<&str>) -> Self {
            Self {
                filesystem: Mutex::new(filesystem.map(ToOwned::to_owned)),
                unreadable: AtomicBool::new(false),
                calls: AtomicUsize::new(0),
            }
        }

        fn set_filesystem(&self, filesystem: Option<&str>) {
            *self
                .filesystem
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) =
                filesystem.map(ToOwned::to_owned);
        }

        fn set_unreadable(&self, unreadable: bool) {
            self.unreadable.store(unreadable, Ordering::SeqCst);
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl FilesystemTypeResolver for TestResolver {
        fn filesystem_type(&self, _path: &Path, _st_dev: u64) -> io::Result<Option<String>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.unreadable.load(Ordering::SeqCst) {
                return Err(io::Error::other("mount table unreadable"));
            }
            Ok(self
                .filesystem
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone())
        }
    }

    /// The mount-table change generation, driven by the test (a real remount
    /// needs privileges); `None` models a host with no signal at all.
    #[derive(Debug)]
    struct TestWatch {
        value: Mutex<Option<u64>>,
    }

    impl TestWatch {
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

    impl MountTableWatch for TestWatch {
        fn generation(&self) -> Option<u64> {
            *self
                .value
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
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

        #[cfg(unix)]
        fn advance(&self, delta: Duration) {
            let mut monotonic = self
                .monotonic
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *monotonic = (*monotonic).saturating_add(delta);
        }

        #[cfg(unix)]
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
    ) -> (
        DeclaredNameStatCache,
        Arc<TestResolver>,
        Arc<TestClock>,
        Arc<TestWatch>,
    ) {
        let clock = Arc::new(TestClock::new(SystemTime::now() + Duration::from_secs(60)));
        let resolver = Arc::new(TestResolver::new(filesystem));
        let watch = Arc::new(TestWatch::new(Some(1)));
        let cache =
            DeclaredNameStatCache::with_components(resolver.clone(), clock.clone(), watch.clone());
        (cache, resolver, clock, watch)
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
            mount_generation: 0,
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

    #[test]
    fn stamps_from_different_mount_generations_are_not_equal() {
        // Identical file metadata on a remounted filesystem: only the mount
        // generation tells the two mounts apart, so it participates in stamp
        // equality and a cached name from one mount never answers for the
        // other.
        let stamp = |mount_generation| FileStamp {
            mount_generation,
            device: 7,
            inode: 9,
            modified_ns: 1_000_000_000,
            changed_ns: 1_000_000_000,
            len: 3,
        };
        assert_eq!(stamp(1), stamp(1));
        assert_ne!(stamp(1), stamp(2));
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
            let (cache, resolver, _clock, _watch) = cache_with(filesystem);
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
            let (cache, _resolver, _clock, _watch) = cache_with(filesystem);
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
        let (cache, _resolver, _clock, _watch) = cache_with(Some("ext4"));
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
        let (cache, _resolver, clock, _watch) = cache_with(Some("ext4"));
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
        let watch = Arc::new(TestWatch::new(Some(1)));
        let cache = DeclaredNameStatCache::with_components(resolver, clock.clone(), watch);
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
    fn device_verdicts_are_kept_until_the_mount_table_changes() {
        let clock = Arc::new(TestClock::new(SystemTime::now()));
        let resolver = Arc::new(TestResolver::new(Some("ext4")));
        let watch = Arc::new(TestWatch::new(Some(1)));
        let cache = DeclaredNameStatCache::with_components(resolver.clone(), clock, watch.clone());
        let trusted = |generation: u64| cache.device_stamps_trusted(Path::new("/a"), 7, generation);

        assert!(trusted(1));
        assert!(trusted(1));
        assert_eq!(resolver.calls(), 1);
        // Unmounted, then FAT mounted on the same device number: the kernel's
        // mount-change signal, not a clock, retires the verdict, so a FAT
        // mount reusing an ext4 device number is never trusted.
        resolver.set_filesystem(Some("vfat"));
        watch.set(Some(2));
        assert!(!trusted(2));
        assert!(!trusted(2));
        assert_eq!(resolver.calls(), 2);
        // The next local mount on the same device number is trusted again.
        resolver.set_filesystem(Some("ext4"));
        watch.set(Some(3));
        assert!(trusted(3));
        assert_eq!(resolver.calls(), 3);
    }

    #[test]
    fn a_mount_change_across_the_stat_is_not_trusted() {
        let clock = Arc::new(TestClock::new(SystemTime::now()));
        let resolver = Arc::new(TestResolver::new(Some("ext4")));
        let watch = Arc::new(TestWatch::new(Some(1)));
        let cache = DeclaredNameStatCache::with_components(resolver.clone(), clock, watch.clone());
        // The stamp was taken under generation 1 and the table changed before
        // the verdict: it may describe the old mount, so it is not trusted
        // whatever the new mount is.
        watch.set(Some(2));
        assert!(!cache.device_stamps_trusted(Path::new("/a"), 7, 1));
        assert_eq!(resolver.calls(), 0);
        assert!(cache.device_stamps_trusted(Path::new("/a"), 7, 2));
        assert_eq!(resolver.calls(), 1);
    }

    #[test]
    fn an_unreadable_mount_table_is_untrusted_and_not_kept() {
        let (cache, resolver, _clock, _watch) = cache_with(Some("ext4"));
        resolver.set_unreadable(true);
        assert!(!cache.device_stamps_trusted(Path::new("/a"), 7, 1));
        assert!(!cache.device_stamps_trusted(Path::new("/a"), 7, 1));
        assert_eq!(cache.device_count(), 0);
        assert_eq!(resolver.calls(), 2);
        // Recovers with no mount change and no clear.
        resolver.set_unreadable(false);
        assert!(cache.device_stamps_trusted(Path::new("/a"), 7, 1));
        assert!(cache.device_stamps_trusted(Path::new("/a"), 7, 1));
        assert_eq!(resolver.calls(), 3);
    }

    #[test]
    fn a_lost_mount_signal_after_the_stat_is_not_trusted() {
        let (cache, resolver, _clock, watch) = cache_with(Some("ext4"));
        watch.set(None);
        assert!(!cache.device_stamps_trusted(Path::new("/a"), 7, 1));
        assert_eq!(resolver.calls(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn no_mount_signal_vouches_for_no_stamp() -> TestResult {
        let directory = tempdir()?;
        let path = write_skill(directory.path(), "alias-dir", "alpha")?;
        let (cache, _resolver, _clock, watch) = cache_with(Some("ext4"));
        let reads = AtomicUsize::new(0);

        // Without a mount-change signal nothing tells a remounted copy from
        // the original, so no stamp vouches for its file: every lookup reads.
        watch.set(None);
        assert!(cache.settled_stamp(&path).is_none());
        for _ in 0..2 {
            assert_eq!(
                lookup(&cache, &path, Some("alpha"), &reads).as_deref(),
                Some("alpha")
            );
        }
        assert_eq!(reads.load(Ordering::SeqCst), 2);

        // Control: the same file is cached once the signal exists.
        watch.set(Some(1));
        for _ in 0..2 {
            assert_eq!(
                lookup(&cache, &path, Some("alpha"), &reads).as_deref(),
                Some("alpha")
            );
        }
        assert_eq!(reads.load(Ordering::SeqCst), 3);
        Ok(())
    }

    #[test]
    fn clear_advances_the_generation_and_drops_verdicts() {
        let clock = Arc::new(TestClock::new(SystemTime::now()));
        let resolver = Arc::new(TestResolver::new(Some("ext4")));
        let watch = Arc::new(TestWatch::new(Some(1)));
        let cache = DeclaredNameStatCache::with_components(resolver.clone(), clock, watch);
        assert!(cache.device_stamps_trusted(Path::new("/a"), 7, 1));
        let generation = cache.generation();
        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.device_count(), 0);
        assert_eq!(cache.generation(), generation.wrapping_add(1));
        assert!(cache.device_stamps_trusted(Path::new("/a"), 7, 1));
        assert_eq!(resolver.calls(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn a_lookup_racing_clear_does_not_republish() -> TestResult {
        let directory = tempdir()?;
        let path = write_skill(directory.path(), "alias-dir", "alpha")?;
        let (cache, _resolver, _clock, _watch) = cache_with(Some("ext4"));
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
        fn filesystem_type(&self, _path: &Path, _st_dev: u64) -> io::Result<Option<String>> {
            if self.calls.fetch_add(1, Ordering::SeqCst) == 0
                && let Some(cache) = self
                    .cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .upgrade()
            {
                cache.clear();
            }
            Ok(Some("ext4".to_owned()))
        }
    }

    #[test]
    fn a_device_resolution_racing_clear_is_not_retained() {
        let clock = Arc::new(TestClock::new(SystemTime::now()));
        let resolver = Arc::new(ClearingResolver::new());
        let watch = Arc::new(TestWatch::new(Some(1)));
        let cache = Arc::new(DeclaredNameStatCache::with_components(
            resolver.clone(),
            clock,
            watch,
        ));
        *resolver
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Arc::downgrade(&cache);

        assert!(cache.device_stamps_trusted(Path::new("/a"), 9, 1));
        assert_eq!(cache.device_count(), 0);
        assert!(cache.device_stamps_trusted(Path::new("/a"), 9, 1));
        assert_eq!(resolver.calls(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn a_lookup_whose_device_resolution_races_clear_does_not_publish() -> TestResult {
        let directory = tempdir()?;
        let path = write_skill(directory.path(), "alias-dir", "alpha")?;
        let clock = Arc::new(TestClock::new(SystemTime::now() + Duration::from_secs(60)));
        let resolver = Arc::new(ClearingResolver::new());
        let watch = Arc::new(TestWatch::new(Some(1)));
        let cache = Arc::new(DeclaredNameStatCache::with_components(
            resolver.clone(),
            clock,
            watch,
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
        let watch = Arc::new(TestWatch::new(Some(1)));
        let cache = DeclaredNameStatCache::with_components(resolver, clock, watch);
        let generation = cache.generation();
        for index in 0..=NAME_STAT_CACHE_MAX {
            let path = PathBuf::from(format!("/cache/{index}"));
            cache.publish_entry(
                &path,
                FileStamp {
                    mount_generation: 0,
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
        let (cache, _resolver, _clock, _watch) = cache_with(Some("ext4"));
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
        let (cache, _resolver, _clock, _watch) = cache_with(Some("ext4"));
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

    #[cfg(unix)]
    #[test]
    fn a_remount_reusing_the_same_device_is_seen_by_the_next_lookup() -> TestResult {
        // The follow-up to a remount reusing one device number: ext4 replaced
        // by FAT or by another ext4 image on the same st_dev. The skill file
        // itself is untouched between the second and third lookup, so its
        // device, inode, timestamps, and size are all identical: only the
        // mount generation tells the two mounts apart.
        for filesystem in ["vfat", "ext4"] {
            let directory = tempdir()?;
            let path = write_skill(directory.path(), "alias-dir", "alpha")?;
            let (cache, resolver, _clock, watch) = cache_with(Some("ext4"));
            let reads = AtomicUsize::new(0);

            assert_eq!(
                lookup(&cache, &path, Some("alpha"), &reads).as_deref(),
                Some("alpha")
            );
            assert_eq!(
                lookup(&cache, &path, Some("alpha"), &reads).as_deref(),
                Some("alpha")
            );
            assert_eq!(reads.load(Ordering::SeqCst), 1, "{filesystem}");

            resolver.set_filesystem(Some(filesystem));
            watch.set(Some(2));
            assert_eq!(
                lookup(&cache, &path, Some("alpha"), &reads).as_deref(),
                Some("alpha"),
                "{filesystem}"
            );
            assert_eq!(
                reads.load(Ordering::SeqCst),
                2,
                "{filesystem}: identical metadata must not be served from the cache"
            );

            // The replaced skill answers under its new name with no clear.
            std::fs::write(&path, "---\nname: omega\ndescription: d.\n---\nbody\n")?;
            // The third mount replaces the file on the same `st_dev` even
            // though its byte length and coarse-jiffy mtime match, so only the
            // mount generation `2 -> 3` invalidates the settled ext4 entry.
            watch.set(Some(3));
            assert_eq!(
                lookup(&cache, &path, Some("omega"), &reads).as_deref(),
                Some("omega"),
                "{filesystem}"
            );
            assert_eq!(
                reads.load(Ordering::SeqCst),
                3,
                "{filesystem}: the new mount generation must force a fresh read"
            );
            assert_eq!(
                lookup(&cache, &path, Some("alpha"), &reads),
                None,
                "{filesystem}"
            );
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_reads_the_real_mount_table() -> TestResult {
        use std::os::unix::fs::MetadataExt as _;

        let metadata = std::fs::metadata("/proc")?;
        assert_eq!(
            filesystem_type(Path::new("/proc"), metadata.dev())?.as_deref(),
            Some("proc")
        );
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn an_unreadable_mount_table_is_an_error_not_an_unknown_device() -> TestResult {
        let directory = tempdir()?;
        let missing = directory.path().join("missing-mountinfo");
        assert!(read_mountinfo_bounded_at(&missing).is_err());
        // A directory opens but cannot be read as a table.
        assert!(read_mountinfo_bounded_at(directory.path()).is_err());
        Ok(())
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn non_linux_filesystem_type_fails_closed() {
        assert!(matches!(filesystem_type(Path::new("/"), 0), Ok(None)));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn mount_watch_tracks_mountinfo_content_changes() -> TestResult {
        let directory = tempdir()?;
        let table = directory.path().join("mountinfo");
        std::fs::write(&table, "22 1 8:1 / / rw - ext4 /dev/root rw\n")?;
        let watch = ProcMountinfoWatch::with_mountinfo_path(table.clone());

        // The first call gives this process its own generation.
        let first = watch.generation();
        assert_eq!(first, Some(1));
        assert_eq!(watch.generation(), first);

        // A new mount gets fresh mount IDs, so the table text changes.
        std::fs::write(&table, "23 1 8:1 / / rw - ext4 /dev/root rw\n")?;
        let second = watch.generation();
        assert!(second > first);
        // Identical content again: the counter is stable.
        assert_eq!(watch.generation(), second);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn mount_watch_advances_digest_and_generation_together() -> TestResult {
        let directory = tempdir()?;
        let table = directory.path().join("mountinfo");
        let first_table = "22 1 8:1 / / rw - ext4 /dev/root rw\n";
        let second_table = "23 1 8:1 / / rw - ext4 /dev/root rw\n";
        std::fs::write(&table, first_table)?;
        let watch = ProcMountinfoWatch::with_mountinfo_path(table.clone());

        assert_eq!(watch.generation(), Some(1));
        assert_eq!(
            watch.snapshot(),
            (Some(mountinfo_digest(first_table.as_bytes())), 1)
        );

        std::fs::write(&table, second_table)?;
        assert_eq!(watch.generation(), Some(2));
        assert_eq!(
            watch.snapshot(),
            (Some(mountinfo_digest(second_table.as_bytes())), 2)
        );

        // An unchanged table moves neither the digest nor the generation.
        assert_eq!(watch.generation(), Some(2));
        assert_eq!(
            watch.snapshot(),
            (Some(mountinfo_digest(second_table.as_bytes())), 2)
        );
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn concurrent_mount_watch_calls_never_pair_a_new_digest_with_an_old_generation() -> TestResult {
        use std::sync::Barrier;

        let directory = tempdir()?;
        let table = directory.path().join("mountinfo");
        let first_table = "22 1 8:1 / / rw - ext4 /dev/root rw\n";
        let second_table = "23 1 8:1 / / rw - ext4 /dev/root rw\n";
        std::fs::write(&table, first_table)?;
        let watch = Arc::new(ProcMountinfoWatch::with_mountinfo_path(table.clone()));
        assert_eq!(watch.generation(), Some(1));

        std::fs::write(&table, second_table)?;
        let second_digest = mountinfo_digest(second_table.as_bytes());
        let threads = 8;
        let barrier = Arc::new(Barrier::new(threads));
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let watch = Arc::clone(&watch);
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                let observed = watch.generation();
                let (digest, generation) = watch.snapshot();
                (observed, digest, generation)
            }));
        }
        for handle in handles {
            let (observed, digest, generation) =
                handle.join().map_err(|_| "mount watch thread panicked")?;
            assert_eq!(observed, Some(2));
            assert_eq!(digest, Some(second_digest));
            assert_eq!(generation, 2);
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn forked_child_never_blocks_on_a_parent_held_slot() -> TestResult {
        let directory = tempdir()?;
        let table = directory.path().join("mountinfo");
        let first_table = "22 1 8:1 / / rw - ext4 /dev/root rw\n";
        let second_table = "23 1 8:1 / / rw - ext4 /dev/root rw\n";
        std::fs::write(&table, first_table)?;
        let watch = Arc::new(ProcMountinfoWatch::with_mountinfo_path(table.clone()));
        let parent_generation = watch.generation().ok_or("parent generation missing")?;
        assert_eq!(
            watch.snapshot(),
            (
                Some(mountinfo_digest(first_table.as_bytes())),
                parent_generation
            )
        );

        // Simulate a fork at the exact instant a parent thread holds slot 0
        // inside `generation()`.
        watch.set_pids(1_000, 2_000);
        let (locked_tx, locked_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let holder = {
            let watch = Arc::clone(&watch);
            std::thread::spawn(move || {
                let guard = watch.slots[0]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let _ = locked_tx.send(());
                let _ = release_rx.recv();
                drop(guard);
            })
        };
        locked_rx.recv().map_err(|_| "slot holder never locked")?;

        // The child must finish without ever touching the parent's slot.
        let child_generation = watch
            .generation()
            .ok_or("forked child lost its mount signal")?;
        assert!(
            child_generation > parent_generation,
            "child generation {child_generation} must advance past {parent_generation}"
        );

        // The child's later calls stay transactional on its own fresh slot.
        assert_eq!(watch.generation(), Some(child_generation));
        assert_eq!(
            watch.snapshot(),
            (
                Some(mountinfo_digest(first_table.as_bytes())),
                child_generation
            )
        );
        std::fs::write(&table, second_table)?;
        let advanced = watch.generation().ok_or("child mount signal lost")?;
        assert_eq!(advanced, child_generation.wrapping_add(1));
        assert_eq!(
            watch.snapshot(),
            (Some(mountinfo_digest(second_table.as_bytes())), advanced)
        );
        assert_eq!(watch.generation(), Some(advanced));

        let _ = release_tx.send(());
        holder.join().map_err(|_| "slot holder panicked")?;
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn mount_watch_reports_no_signal_without_a_mount_table() {
        let missing =
            ProcMountinfoWatch::with_mountinfo_path(PathBuf::from("/nonexistent-mountinfo-path"));
        assert_eq!(missing.generation(), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn mount_watch_reads_the_real_mount_table() {
        let watch = ProcMountinfoWatch::new();
        let first = watch.generation();
        assert!(first.is_some());
        assert_eq!(watch.generation(), first);
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn mount_watch_has_no_signal_off_linux() {
        assert_eq!(ProcMountinfoWatch::new().generation(), None);
    }

    #[cfg(not(unix))]
    #[test]
    fn non_unix_metadata_stamps_fail_closed() -> TestResult {
        let directory = tempdir()?;
        let path = directory.path().join("skill.md");
        std::fs::write(&path, "---\nname: alpha\n---\n")?;
        let metadata = std::fs::metadata(path)?;
        assert!(FileStamp::from_metadata(&metadata, 0).is_none());
        Ok(())
    }
}
