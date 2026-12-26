//! Per-worker memory bounds and kernel OOM-score isolation for local children.
//!
//! Two invariants keep a long-lived server alive when the work it spawns runs
//! away:
//!
//! * Every worker may use most of the machine's RAM, but never more than the
//!   host can spare ([`effective_worker_memory_max`]): physical RAM minus a
//!   reserve for the rest of the machine, never above a finite cgroup v2
//!   `memory.max` enclosing this process (its own cgroup or any ancestor), and
//!   tightened by [`TERMINAL_LOCAL_MEMORY_MAX_MB`] when configured in the
//!   process environment or the active profile's `.env` scope. The bound is
//!   enforced where workers start: on Linux, when a systemd user manager is
//!   reachable, [`wrap_with_systemd_memory_scope`] places the worker in its
//!   own transient scope with `MemoryAccounting=yes` and
//!   `MemoryMax=<effective_worker_memory_max>`, an exact cgroup v2 limit on
//!   physical memory. A `prlimit --as`/`RLIMIT_AS` address-space cap is not a
//!   substitute: it counts the virtual-memory mappings of Go, JVM and Rust
//!   runtimes, which routinely reserve address space far beyond what they
//!   touch, so a tight cap breaks large builds and test suites long before
//!   any real memory is exhausted. The wrapper is fail-soft and transparent:
//!   the worker's argv is only ever prefixed, never re-interpreted through a
//!   shell, and when `systemd-run` is unavailable the spawn falls back to the
//!   direct argv with the OOM-score marking below still applied.
//! * When the whole host still runs out, the kernel kills the process with the
//!   highest OOM score. Children would otherwise inherit the server's own
//!   score, so a runaway worker could get the server killed in its place:
//!   [`worker_oom_score_policy`] marks every spawned child as the kernel's
//!   preferred victim instead. A server started from inside such a child
//!   inherits the raised score for life, so it returns itself to a service's
//!   score at startup.

#[cfg(target_os = "linux")]
use std::ffi::OsString;
use std::io::Read;
use std::path::Path;
#[cfg(any(target_os = "linux", not(unix)))]
use std::path::PathBuf;

#[cfg(unix)]
use std::os::fd::OwnedFd;

use hermes_core::SecretScope;
#[cfg(unix)]
use rustix::fs::{CWD, Mode, OFlags, openat};

/// Environment key (also a profile `.env` key) holding an explicit per-worker
/// memory limit in MiB. The value can only tighten the computed bound.
pub const TERMINAL_LOCAL_MEMORY_MAX_MB: &str = "TERMINAL_LOCAL_MEMORY_MAX_MB";

/// Smallest per-worker memory limit an override or cgroup value may express.
pub const MIN_WORKER_MEMORY_MAX_BYTES: u64 = 64 * 1024 * 1024;

/// Bound used when neither host RAM nor any cgroup limit can be determined.
pub const DEFAULT_WORKER_MEMORY_MAX_BYTES: u64 = 1024 * 1024 * 1024;

/// RAM a single worker must leave for the rest of the machine before the
/// percentage rule takes over: this much, or 10% of RAM, whichever is larger.
const HOST_MEMORY_RESERVE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Highest kernel OOM preference. Raising a score needs no privilege, and the
/// kernel kills the highest-scoring process first when the host runs out.
pub const CHILD_OOM_SCORE_ADJ: i32 = 1000;

/// Score a long-lived server resets itself to at startup: what a service
/// manager gives a user service (a generated systemd user unit runs at 200),
/// so a server started from inside a marked worker goes back to dying in a
/// service's turn, not the worker's.
pub const SERVICE_OOM_SCORE_ADJ: i32 = 200;

/// Maximum cgroup path components walked below the cgroup v2 root.
///
/// Real hierarchies are a handful of levels deep; the bound keeps a hostile
/// or corrupt `/proc/self/cgroup` from driving an unbounded walk.
const MAX_CGROUP_WALK_DEPTH: usize = 32;

/// Read bound for `/proc/meminfo`: real files are well under 2 KiB, and the
/// value only needs the `MemTotal:` line.
const PROC_MEMINFO_MAX_READ_BYTES: usize = 64 * 1024;

/// Read bound for `/proc/self/cgroup`: one short line per hierarchy.
const PROC_CGROUP_MAX_READ_BYTES: usize = 8 * 1024;

/// Read bound for one cgroup `memory.max` file: a byte count or `max`.
const MEMORY_MAX_FILE_READ_BYTES: usize = 256;

/// Read bound for one `oom_score_adj` file: a number in `-1000..=1000`.
#[cfg(target_os = "linux")]
const OOM_SCORE_FILE_READ_BYTES: usize = 256;

/// How long a systemd-run availability verdict stays trusted before the next
/// spawn re-probes it.
///
/// Both verdicts expire: the user bus can vanish after a `true` (session
/// logout without linger) and reappear after a `false` (linger enabled later),
/// so neither may be trusted for the process's whole life.
#[cfg(target_os = "linux")]
const SYSTEMD_SCOPE_PROBE_TTL: std::time::Duration = std::time::Duration::from_secs(60);

/// Wall-clock budget for one availability probe; bounds the D-Bus connection
/// attempt on hosts where the user manager is unreachable.
#[cfg(target_os = "linux")]
const SYSTEMD_SCOPE_PROBE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(3);

/// Cached `(probed_at, available)` verdict for `systemd-run --user --scope`.
#[cfg(target_os = "linux")]
static SYSTEMD_SCOPE_VERDICT: std::sync::Mutex<Option<(std::time::Instant, bool)>> =
    std::sync::Mutex::new(None);

/// Whether the user manager accepts `--expand-environment=no` (systemd 254+);
/// older systemd-run rejects the option, which the probe detects once.
#[cfg(target_os = "linux")]
static SYSTEMD_RUN_EXPAND_SUPPORTED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(true);

/// Guards the one detached refresh scheduled per staleness window, so a burst
/// of spawns cannot stampede the probe.
#[cfg(target_os = "linux")]
static SYSTEMD_SCOPE_REFRESH_SCHEDULED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Guards the one-per-process warning emitted when a child's OOM score cannot
/// be raised.
#[cfg(target_os = "linux")]
static OOM_RAISE_WARNED: std::sync::OnceLock<()> = std::sync::OnceLock::new();

/// Effective per-worker memory bound for local children.
///
/// The bound is the minimum of the host-RAM-derived value, every finite cgroup
/// v2 `memory.max` enclosing this process, and every valid
/// [`TERMINAL_LOCAL_MEMORY_MAX_MB`] value configured in the process environment
/// or in `profile` (the active profile's `.env` scope, which a multiplexed
/// server keeps out of the process environment). It bounds one worker, not the
/// sum of several, and it is enforced where workers start (see
/// [`wrap_with_systemd_memory_scope`]); what keeps the server alive when the
/// host itself runs out is [`worker_oom_score_policy`].
#[must_use]
pub fn effective_worker_memory_max(profile: Option<&SecretScope>) -> u64 {
    let mut overrides = Vec::new();
    if let Ok(raw) = std::env::var(TERMINAL_LOCAL_MEMORY_MAX_MB) {
        collect_memory_override(&raw, &mut overrides);
    }
    if let Some(scope) = profile
        && let Some(raw) = scope.get(TERMINAL_LOCAL_MEMORY_MAX_MB)
    {
        collect_memory_override(&raw, &mut overrides);
    }
    worker_memory_max(physical_ram_bytes(), &enclosing_cgroup_limits(), &overrides)
}

/// Combine the memory-bound candidates: the host value, any enclosing cgroup
/// limits, and any explicit overrides. Missing inputs fall back to
/// [`DEFAULT_WORKER_MEMORY_MAX_BYTES`]; candidates below
/// [`MIN_WORKER_MEMORY_MAX_BYTES`] are ignored.
fn worker_memory_max(physical_ram: Option<u64>, cgroup_limits: &[u64], overrides: &[u64]) -> u64 {
    let mut bound = physical_ram
        .map(host_ram_worker_bound)
        .into_iter()
        .chain(cgroup_limits.iter().copied())
        .filter(|limit| *limit >= MIN_WORKER_MEMORY_MAX_BYTES)
        .min()
        .unwrap_or(DEFAULT_WORKER_MEMORY_MAX_BYTES);
    if let Some(tightest) = overrides.iter().min() {
        bound = bound.min(*tightest);
    }
    bound
}

/// RAM-derived bound: physical bytes minus a reserve for the rest of the
/// machine.
///
/// The reserve is 2 GiB or 10% of RAM, whichever is larger, but never more
/// than half of RAM, so no host gets less than half its RAM allowed and small
/// hosts keep proportionally more headroom. The result is floored at
/// [`MIN_WORKER_MEMORY_MAX_BYTES`].
fn host_ram_worker_bound(physical_bytes: u64) -> u64 {
    let reserve = (physical_bytes / 2).min(HOST_MEMORY_RESERVE_BYTES.max(physical_bytes / 10));
    MIN_WORKER_MEMORY_MAX_BYTES.max(physical_bytes.saturating_sub(reserve))
}

/// Parse one [`TERMINAL_LOCAL_MEMORY_MAX_MB`] value into bytes.
///
/// The value must be a whole number of MiB worth at least
/// [`MIN_WORKER_MEMORY_MAX_BYTES`]. Invalid, zero, and overflowing values are
/// rejected so an oversized override cannot wrap into a small bound.
fn parse_memory_override_mb(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mebibytes = trimmed.parse::<u64>().ok()?;
    let bytes = mebibytes.checked_mul(1024 * 1024)?;
    (bytes >= MIN_WORKER_MEMORY_MAX_BYTES).then_some(bytes)
}

/// Append `raw` to `overrides` when it parses, warning once when it does not.
///
/// The log deliberately names only the key and the accepted minimum: the raw
/// value is unvalidated caller input and may itself be secret-bearing.
fn collect_memory_override(raw: &str, overrides: &mut Vec<u64>) {
    if let Some(bytes) = parse_memory_override_mb(raw) {
        overrides.push(bytes);
        return;
    }
    if raw.trim().is_empty() {
        return;
    }
    tracing::warn!(
        minimum_mib = MIN_WORKER_MEMORY_MAX_BYTES / (1024 * 1024),
        "ignoring an invalid TERMINAL_LOCAL_MEMORY_MAX_MB value; expected a \
         whole number of MiB of at least the minimum"
    );
}

// --- bounded reads of host pseudo-files ------------------------------------

/// Read a small text file with strict size, regular-file, and no-symlink bounds.
///
/// Every host file this module consults (`/proc/meminfo`,
/// `/proc/self/cgroup`, `oom_score_adj`) is a kernel pseudo-file: tiny,
/// regular, and never a FIFO or symlink. A hostile or corrupt filesystem
/// could otherwise stall the reader on a FIFO - the bound is resolved on the
/// job dispatch path - or redirect it through a symlink. The file is therefore
/// opened non-blocking and without following the final component on Unix, the
/// opened descriptor itself must pass [`read_bounded_regular_text`]'s
/// regular-file check (Linux `/proc` and `/sys/fs/cgroup` pseudo-files report
/// as regular files), and anything longer than `max_bytes` is rejected rather
/// than silently truncated.
fn read_small_text_bounded(path: &Path, max_bytes: usize) -> Option<String> {
    let mut options = std::fs::File::options();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // `O_NONBLOCK` refuses to stall on a FIFO and `O_NOFOLLOW` refuses a
        // symlink planted at the final component, both without `unsafe`.
        let no_stall_no_follow =
            (rustix::fs::OFlags::NONBLOCK | rustix::fs::OFlags::NOFOLLOW).bits();
        options.custom_flags(i32::try_from(no_stall_no_follow).ok()?);
    }
    let file = options.open(path).ok()?;
    read_bounded_regular_text(&file, max_bytes)
}

/// Bound one open descriptor to a small regular text file.
///
/// The descriptor's own metadata decides the file type, so a FIFO or device
/// that slipped through a path race is still refused, and [`Read::take`] reads
/// at most one byte past `max_bytes` so an oversized file is detected and
/// rejected instead of silently truncated.
fn read_bounded_regular_text(file: &std::fs::File, max_bytes: usize) -> Option<String> {
    let file_type = file.metadata().ok()?.file_type();
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileTypeExt;
        if file_type.is_fifo()
            || file_type.is_socket()
            || file_type.is_char_device()
            || file_type.is_block_device()
        {
            return None;
        }
    }
    // Directories, and on non-Unix platforms anything but a regular file.
    if !file_type.is_file() {
        return None;
    }
    let mut text = String::new();
    let mut limited = file.take(max_bytes.saturating_add(1) as u64);
    limited.read_to_string(&mut text).ok()?;
    (text.len() <= max_bytes).then_some(text)
}

// --- host memory bound inputs ----------------------------------------------

/// Total physical RAM of this host, from `/proc/meminfo`.
///
/// Returns `None` wherever the file is absent or not a small bounded regular
/// file (non-Linux hosts included), so the memory bound simply falls back to
/// the cgroup and override candidates.
fn physical_ram_bytes() -> Option<u64> {
    parse_proc_meminfo_total(&read_small_text_bounded(
        Path::new("/proc/meminfo"),
        PROC_MEMINFO_MAX_READ_BYTES,
    )?)
}

/// Extract `MemTotal:` from `/proc/meminfo` content and convert kB to bytes.
fn parse_proc_meminfo_total(content: &str) -> Option<u64> {
    let line = content.lines().find(|line| line.starts_with("MemTotal:"))?;
    let mut fields = line.split_whitespace();
    let _label = fields.next()?;
    let kilobytes = fields.next()?.parse::<u64>().ok()?;
    kilobytes.checked_mul(1024)
}

/// Finite cgroup v2 `memory.max` limits of this process's own cgroup and every
/// ancestor: the limit may sit on a parent slice or a container's root instead
/// of the process's own group.
fn enclosing_cgroup_limits() -> Vec<u64> {
    let Some(content) =
        read_small_text_bounded(Path::new("/proc/self/cgroup"), PROC_CGROUP_MAX_READ_BYTES)
    else {
        return Vec::new();
    };
    let Some(relative) = cgroup_v2_relative_path(&content) else {
        return Vec::new();
    };
    cgroup_memory_limits(Path::new("/sys/fs/cgroup"), relative)
}

/// Extract the cgroup v2 path of this process from `/proc/self/cgroup` content.
///
/// Returns `None` on hosts without a unified (v2) hierarchy.
fn cgroup_v2_relative_path(content: &str) -> Option<&str> {
    content.lines().find_map(|line| line.strip_prefix("0::"))
}

/// Collect finite `memory.max` limits for the cgroup at `relative` and every
/// ancestor, walking strictly downward from `root`.
///
/// On Unix the root is opened exactly once as an `O_NOFOLLOW | O_DIRECTORY`
/// descriptor, and every component below it - each intermediate directory and
/// each final `memory.max` file - is opened relative to that pinned descriptor
/// with `O_NOFOLLOW`. There is no separate metadata check followed by a
/// canonicalization that a concurrent rename could race: no component of the
/// path can be swapped for a symlink between validation and use, so a planted
/// link can never redirect a read outside the cgroup hierarchy. The walk is
/// read-only, visits at most [`MAX_CGROUP_WALK_DEPTH`] components below `root`
/// (the root itself always counts as an enclosing level), and refuses `.`/`..`
/// components outright. Unreadable levels and non-finite (`max`) values
/// contribute nothing; the caller takes the minimum of whatever is found.
#[cfg(unix)]
fn cgroup_memory_limits(root: &Path, relative: &str) -> Vec<u64> {
    let Ok(mut directory) = openat(
        CWD,
        root,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    ) else {
        return Vec::new();
    };
    let mut limits = Vec::new();
    if let Some(limit) = read_cgroup_memory_max_at(&directory) {
        limits.push(limit);
    }
    for component in relative
        .split('/')
        .filter(|component| !component.is_empty())
        .take(MAX_CGROUP_WALK_DEPTH)
    {
        if matches!(component, "." | "..") {
            break;
        }
        let Ok(next) = openat(
            &directory,
            Path::new(component),
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        ) else {
            break;
        };
        directory = next;
        if let Some(limit) = read_cgroup_memory_max_at(&directory) {
            limits.push(limit);
        }
    }
    limits
}

/// Read one `memory.max` from an already pinned cgroup directory descriptor.
///
/// The open is relative to the directory descriptor, non-blocking, and refuses
/// to follow a symlink at the final component. The opened descriptor's own
/// metadata is checked by [`read_bounded_regular_text`], so a FIFO or device
/// swapped in at the final component is refused without stalling or reading it.
#[cfg(unix)]
fn read_cgroup_memory_max_at(directory: &OwnedFd) -> Option<u64> {
    let fd = openat(
        directory,
        "memory.max",
        OFlags::RDONLY | OFlags::NONBLOCK | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .ok()?;
    let file = std::fs::File::from(fd);
    parse_memory_max(&read_bounded_regular_text(
        &file,
        MEMORY_MAX_FILE_READ_BYTES,
    )?)
}

/// Collect finite `memory.max` limits for the cgroup at `relative` and every
/// ancestor, walking strictly downward from `root`.
///
/// Non-Unix hosts have no descriptor-relative `openat` walk, so this fallback
/// pins the root once with [`hermes_security::PathPolicy`] and resolves each
/// level through it. The walk bounds and `.`/`..` refusal match the Unix path.
#[cfg(not(unix))]
fn cgroup_memory_limits(root: &Path, relative: &str) -> Vec<u64> {
    let Ok(policy) = hermes_security::PathPolicy::new(root) else {
        return Vec::new();
    };
    let mut limits = Vec::new();
    let mut prefix = PathBuf::new();
    if let Some(limit) = read_cgroup_memory_max_path(&policy, &prefix.join("memory.max")) {
        limits.push(limit);
    }
    for component in relative
        .split('/')
        .filter(|component| !component.is_empty())
        .take(MAX_CGROUP_WALK_DEPTH)
    {
        if matches!(component, "." | "..") {
            break;
        }
        prefix.push(component);
        if let Some(limit) = read_cgroup_memory_max_path(&policy, &prefix.join("memory.max")) {
            limits.push(limit);
        }
    }
    limits
}

/// Read one cgroup `memory.max` through the pinned cgroup root policy on
/// non-Unix hosts, keeping only finite usable limits.
#[cfg(not(unix))]
fn read_cgroup_memory_max_path(policy: &hermes_security::PathPolicy, path: &Path) -> Option<u64> {
    let file = policy.open_read(path).ok()?;
    parse_memory_max(&read_bounded_regular_text(
        &file,
        MEMORY_MAX_FILE_READ_BYTES,
    )?)
}

/// Parse a `memory.max` value: `max` (or anything unparseable) means
/// unlimited, and finite values below the worker floor are unusable. A
/// leading byte-order mark is tolerated.
fn parse_memory_max(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    let value = trimmed.strip_prefix('\u{feff}').unwrap_or(trimmed);
    let bytes = value.parse::<u64>().ok()?;
    (bytes >= MIN_WORKER_MEMORY_MAX_BYTES).then_some(bytes)
}

// --- kernel OOM-score isolation --------------------------------------------

/// Kernel OOM-score isolation policy for terminal workers.
///
/// Workers spawned by the local backends are marked as the kernel's preferred
/// victim so a runaway worker dies before the long-lived server that spawned
/// it. A server started from inside such a worker inherits the raised score
/// for life, so [`WorkerOomScorePolicy::reset_service_score`] returns it to a
/// service's score at startup.
///
/// Both operations are best effort and fail soft: raising a score needs no
/// privilege, but a hardened or non-Linux host may refuse either write, in
/// which case children simply run with the inherited score.
#[allow(clippy::struct_field_names)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerOomScorePolicy {
    /// Adjustment applied to every spawned worker.
    child_score_adj: i32,
    /// Adjustment a long-lived server resets itself to at startup.
    service_score_adj: i32,
}

impl WorkerOomScorePolicy {
    /// Policy used by the local terminal backends.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            child_score_adj: CHILD_OOM_SCORE_ADJ,
            service_score_adj: SERVICE_OOM_SCORE_ADJ,
        }
    }

    /// Score adjustment applied to spawned workers.
    #[must_use]
    pub const fn child_score_adj(&self) -> i32 {
        self.child_score_adj
    }

    /// Score a long-lived server resets itself to at startup.
    #[must_use]
    pub const fn service_score_adj(&self) -> i32 {
        self.service_score_adj
    }

    /// Mark a just-spawned child as the kernel's preferred OOM victim.
    ///
    /// Intended for children this process spawned and still owns: the child is
    /// unreaped, so its PID cannot have been recycled, and every process the
    /// child starts inherits the raised score. Returns whether the score was
    /// applied; a refusal is logged once per process and the child still runs.
    pub fn raise_child_score(&self, pid: u32) -> bool {
        if pid <= 1 {
            return false;
        }
        #[cfg(target_os = "linux")]
        {
            let path = format!("/proc/{pid}/oom_score_adj");
            match std::fs::write(&path, self.child_score_adj.to_string()) {
                Ok(()) => true,
                Err(error) => {
                    if OOM_RAISE_WARNED.set(()).is_ok() {
                        tracing::warn!(
                            %error,
                            "could not raise the OOM score of a spawned worker; \
                             if this host runs out of memory, the kernel may kill \
                             the server instead of the worker that used it up"
                        );
                    }
                    false
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// Return this process to a service's OOM score at server startup.
    ///
    /// A server started from inside a worker inherits that worker's raised
    /// score and would be killed first for its whole life. The score is only
    /// touched when it still carries exactly the worker mark, so a deliberate
    /// score set by a service manager or operator is preserved. Returns
    /// whether this process is no longer carrying the worker mark; an
    /// unprivileged process that cannot lower its own score keeps it and the
    /// failure is logged at debug level.
    pub fn reset_service_score(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            let path = Path::new("/proc/self/oom_score_adj");
            match read_oom_score_adj(path) {
                Some(current) if current == self.child_score_adj => {
                    match std::fs::write(path, self.service_score_adj.to_string()) {
                        Ok(()) => true,
                        Err(error) => {
                            tracing::debug!(%error, "could not reset the inherited OOM score");
                            false
                        }
                    }
                }
                Some(_) => true,
                None => {
                    tracing::debug!("could not read the current OOM score");
                    false
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }
}

impl Default for WorkerOomScorePolicy {
    fn default() -> Self {
        Self::new()
    }
}

/// OOM-score policy applied to every child the local backends spawn.
#[must_use]
pub fn worker_oom_score_policy() -> WorkerOomScorePolicy {
    WorkerOomScorePolicy::new()
}

/// Read an `oom_score_adj` value, tolerating surrounding whitespace and a
/// leading byte-order mark.
#[cfg(target_os = "linux")]
fn read_oom_score_adj(path: &Path) -> Option<i32> {
    let raw = read_small_text_bounded(path, OOM_SCORE_FILE_READ_BYTES)?;
    let trimmed = raw.trim();
    let value = trimmed.strip_prefix('\u{feff}').unwrap_or(trimmed);
    value.parse::<i32>().ok()
}

// --- systemd user-scope memory enforcement --------------------------------

/// One decided `systemd-run --user --scope` memory scope for a worker spawn.
///
/// Holding this value means the availability probe succeeded: the spawn sites
/// prefix their argv with [`Self::wrapped_argv`] and merge
/// [`Self::env`] into the clean child environment, so the worker runs in its
/// own cgroup with `MemoryAccounting=yes` and
/// `MemoryMax=effective_worker_memory_max`, killed by its own limit instead of
/// exhausting the server's. The worker's own argv is passed through untouched
/// after the `--` separator, never re-interpreted through a shell.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryScopeSpawn {
    /// `systemd-run` argv prefix placed before the worker's own argv.
    argv: Vec<String>,
    /// User-bus variables `systemd-run` needs to reach the user manager.
    env: Vec<(String, String)>,
    /// `MemoryMax` bytes the scope enforces.
    memory_max_bytes: u64,
}

impl MemoryScopeSpawn {
    /// Full argv for running `command_argv` inside the scope.
    #[must_use]
    pub fn wrapped_argv(&self, command_argv: &[String]) -> Vec<String> {
        self.argv
            .iter()
            .chain(command_argv.iter())
            .cloned()
            .collect()
    }

    /// User-bus environment entries to add to the worker spawn environment.
    #[must_use]
    pub fn env(&self) -> &[(String, String)] {
        &self.env
    }

    /// `MemoryMax` bytes the scope enforces for this worker.
    #[must_use]
    pub fn memory_max_bytes(&self) -> u64 {
        self.memory_max_bytes
    }
}

/// Wrap one local worker spawn in a systemd user scope enforcing the memory
/// bound.
///
/// Returns the scope when `systemd-run --user --scope` is available (probed,
/// verdict cached for `SYSTEMD_SCOPE_PROBE_TTL` and re-probed when stale)
/// and the user bus is reachable; `None` means the caller must spawn the
/// direct argv, which is the fail-soft path. The bound enforced inside the
/// scope is [`effective_worker_memory_max`] of `profile`, so the same host,
/// cgroup, and `TERMINAL_LOCAL_MEMORY_MAX_MB` inputs that compute the bound
/// also enforce it. Intended for callers that can `await` the probe, such as
/// the foreground terminal execute path.
pub async fn wrap_with_systemd_memory_scope(
    unit_suffix: &str,
    profile: Option<&SecretScope>,
) -> Option<MemoryScopeSpawn> {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (unit_suffix, profile);
        None
    }
    #[cfg(target_os = "linux")]
    {
        let memory_max_bytes = effective_worker_memory_max(profile);
        if !systemd_run_scope_available().await {
            return None;
        }
        build_memory_scope(unit_suffix, memory_max_bytes)
    }
}

/// Same decision for callers that cannot `await` a probe, such as the
/// background process registry's synchronous spawn path.
///
/// Uses the fresh cached verdict only. When the verdict is stale, this one
/// command runs unwrapped while a detached refresh re-probes on `runtime`, so
/// enforcement resumes with the next spawn without ever blocking the
/// spawning thread; a fresh refusal keeps returning `None` until the verdict
/// expires and is probed again.
pub fn wrap_with_systemd_memory_scope_fresh(
    unit_suffix: &str,
    profile: Option<&SecretScope>,
    runtime: &tokio::runtime::Handle,
) -> Option<MemoryScopeSpawn> {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (unit_suffix, profile, runtime);
        None
    }
    #[cfg(target_os = "linux")]
    {
        let memory_max_bytes = effective_worker_memory_max(profile);
        match cached_systemd_scope_verdict() {
            Some(true) => build_memory_scope(unit_suffix, memory_max_bytes),
            Some(false) => None,
            None => {
                schedule_systemd_scope_refresh(runtime);
                None
            }
        }
    }
}

/// Read the cached verdict if it is still fresh, `None` when absent or stale.
#[cfg(target_os = "linux")]
fn cached_systemd_scope_verdict() -> Option<bool> {
    let guard = SYSTEMD_SCOPE_VERDICT.lock().ok()?;
    let (probed_at, available) = (*guard)?;
    (probed_at.elapsed() <= SYSTEMD_SCOPE_PROBE_TTL).then_some(available)
}

/// Store a probe verdict under the current clock.
#[cfg(target_os = "linux")]
fn store_systemd_scope_verdict(available: bool) {
    if let Ok(mut guard) = SYSTEMD_SCOPE_VERDICT.lock() {
        *guard = Some((std::time::Instant::now(), available));
    }
}

/// Whether `systemd-run --user --scope` can create a scope, probed when the
/// cached verdict is absent or stale.
///
/// A missing binary or user D-Bus bus (common for system services and
/// containers, where every spawn would fail with "Failed to connect to user
/// bus") means `false`, and the caller keeps spawning the direct argv.
#[cfg(target_os = "linux")]
async fn systemd_run_scope_available() -> bool {
    if let Some(verdict) = cached_systemd_scope_verdict() {
        return verdict;
    }
    let verdict = probe_systemd_run_scope().await;
    store_systemd_scope_verdict(verdict);
    verdict
}

/// Schedule one detached refresh of the availability verdict on `runtime`.
///
/// Coalesced through a single in-flight flag so a burst of spawns cannot
/// stampede the probe. Best effort: a runtime that is shutting down simply
/// drops the task.
#[cfg(target_os = "linux")]
fn schedule_systemd_scope_refresh(runtime: &tokio::runtime::Handle) {
    use std::sync::atomic::Ordering;
    if SYSTEMD_SCOPE_REFRESH_SCHEDULED
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return;
    }
    // A runtime that is already shutting down simply drops the task; the
    // flag reset inside it covers the normal case, and a crashed task only
    // costs the next stale spawn one more scheduling attempt.
    runtime.spawn(async {
        let verdict = probe_systemd_run_scope().await;
        store_systemd_scope_verdict(verdict);
        SYSTEMD_SCOPE_REFRESH_SCHEDULED.store(false, Ordering::SeqCst);
    });
}

/// Whether the user manager accepts `--expand-environment=no`.
#[cfg(target_os = "linux")]
fn systemd_run_expand_supported() -> bool {
    use std::sync::atomic::Ordering;
    SYSTEMD_RUN_EXPAND_SUPPORTED.load(Ordering::SeqCst)
}

/// Build the `systemd-run` argv prefix for one scope.
///
/// Matches the upstream wrapper's flags exactly: `--user --scope --quiet`,
/// `--expand-environment=no` where the manager accepts it (systemd 254+,
/// which would otherwise expand `$`-references in the command line itself), a
/// unique `--unit`, `--collect` so the transient scope self-cleans after exit,
/// `MemoryAccounting=yes`, and `MemoryMax=<bytes>`. The worker's argv is
/// passed untouched after `--`, without shell interpretation.
///
/// `binary` is the resolved absolute `systemd-run` path from
/// [`trusted_systemd_run`], so the scope never depends on a `PATH` lookup.
#[cfg(target_os = "linux")]
fn systemd_scope_argv(
    binary: &Path,
    unit_suffix: &str,
    memory_max_bytes: u64,
    expand_environment: bool,
) -> Vec<String> {
    let mut argv = vec![
        binary.to_string_lossy().into_owned(),
        "--user".to_owned(),
        "--scope".to_owned(),
        "--quiet".to_owned(),
    ];
    if expand_environment {
        argv.push("--expand-environment=no".to_owned());
    }
    argv.extend([
        "--unit".to_owned(),
        format!("hermes-worker-{}", sanitize_unit_component(unit_suffix)),
        "--collect".to_owned(),
        "--property".to_owned(),
        "MemoryAccounting=yes".to_owned(),
        "--property".to_owned(),
        format!("MemoryMax={memory_max_bytes}"),
        "--".to_owned(),
    ]);
    argv
}

/// Build the full self-probe argv for one scope.
///
/// `systemd-run` requires a command after the `--` separator; a prefix that
/// ends there exits non-zero with "No command specified" and would report the
/// user manager as unavailable. The probe therefore appends the resolved
/// `systemd-run` binary followed by `--version`, which every installation of
/// the binary provides, needs no other executable on `PATH`, and touches no
/// shell. The first element is the resolved binary, matching the argv shape
/// [`MemoryScopeSpawn::wrapped_argv`] produces for real workers.
#[cfg(target_os = "linux")]
fn systemd_scope_probe_argv(
    binary: &Path,
    unit_suffix: &str,
    memory_max_bytes: u64,
    expand_environment: bool,
) -> Vec<OsString> {
    let mut argv: Vec<OsString> =
        systemd_scope_argv(binary, unit_suffix, memory_max_bytes, expand_environment)
            .into_iter()
            .map(OsString::from)
            .collect();
    argv.push(binary.as_os_str().to_owned());
    argv.push(OsString::from("--version"));
    argv
}

/// Restrict a unit suffix to the characters a systemd unit name allows.
#[cfg(target_os = "linux")]
fn sanitize_unit_component(suffix: &str) -> String {
    suffix
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, ':' | '.' | '_' | '-') {
                character
            } else {
                '-'
            }
        })
        .collect()
}

/// Assemble the scope spawn: the argv prefix plus the user-bus environment.
///
/// The bus environment is derived again at spawn time, not remembered from
/// the probe: the verdict may be minutes old and the session may have ended,
/// in which case this worker runs unwrapped (fail-soft) rather than failing
/// to start at all.
#[cfg(target_os = "linux")]
fn build_memory_scope(unit_suffix: &str, memory_max_bytes: u64) -> Option<MemoryScopeSpawn> {
    let binary = trusted_systemd_run()?;
    let Some((runtime_dir, bus_address)) = systemd_user_bus_env() else {
        tracing::debug!("user D-Bus session is gone; running the worker without a memory scope");
        return None;
    };
    Some(MemoryScopeSpawn {
        argv: systemd_scope_argv(
            &binary,
            unit_suffix,
            memory_max_bytes,
            systemd_run_expand_supported(),
        ),
        env: systemd_probe_environment(&runtime_dir, &bus_address),
        memory_max_bytes,
    })
}

/// Environment a `systemd-run --user` invocation receives.
///
/// Only the two user-bus coordinates are supplied: the user manager is
/// unreachable without them, and nothing else of the server's own environment
/// (credentials included) has any business reaching the wrapper or the
/// command it starts.
#[cfg(target_os = "linux")]
fn systemd_probe_environment(runtime_dir: &str, bus_address: &str) -> Vec<(String, String)> {
    vec![
        ("XDG_RUNTIME_DIR".to_owned(), runtime_dir.to_owned()),
        (
            "DBUS_SESSION_BUS_ADDRESS".to_owned(),
            bus_address.to_owned(),
        ),
    ]
}

/// Probe once whether `systemd-run --user --scope` really works.
///
/// The binary being installed is not enough - system services and containers
/// routinely lack the user D-Bus bus - so the probe actually starts
/// `<systemd-run> --version` inside a real scope, with the computed
/// `MemoryMax` and the same flags a worker spawn would use, and accepts the
/// verdict of that exit status. The probe payload is `systemd-run --version`
/// itself, which every installation of the binary provides, needs no other
/// binaries on `PATH`, and touches no shell. It starts with an empty
/// environment holding only the bus coordinates, so the wrapper and the
/// payload never observe the server's own environment.
#[cfg(target_os = "linux")]
async fn probe_systemd_run_scope() -> bool {
    use std::process::Stdio;

    let Some(binary) = trusted_systemd_run() else {
        return false;
    };
    let Some((runtime_dir, bus_address)) = systemd_user_bus_env() else {
        return false;
    };
    let memory_max_bytes = effective_worker_memory_max(None);
    let mut expand_environment = systemd_run_expand_supported();
    for attempt in 0..2 {
        // A fresh unit name per attempt: the expansion fallback must never
        // collide with a transient unit a previous attempt may have created.
        let unit_suffix = format!(
            "probe-{}-{}-{attempt}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        );
        let argv =
            systemd_scope_probe_argv(&binary, &unit_suffix, memory_max_bytes, expand_environment);
        let Some((program, program_args)) = argv.split_first() else {
            return false;
        };
        let mut command = tokio::process::Command::new(program);
        command
            .args(program_args)
            .env_clear()
            .envs(systemd_probe_environment(&runtime_dir, &bus_address))
            .stdin(Stdio::null())
            .kill_on_drop(true);
        let output = match tokio::time::timeout(SYSTEMD_SCOPE_PROBE_TIMEOUT, command.output()).await
        {
            Ok(Ok(output)) => output,
            Ok(Err(error)) => {
                tracing::debug!(%error, "systemd-run --user --scope probe failed to spawn");
                return false;
            }
            Err(_) => {
                // `kill_on_drop` reaps the timed-out probe child.
                tracing::debug!("systemd-run --user --scope probe timed out");
                return false;
            }
        };
        if output.status.success() {
            return true;
        }
        let stderr = String::from_utf8_lossy(&output.stderr);
        if expand_environment && stderr.contains("expand-environment") {
            // systemd < 254 rejects the option: drop it and probe again.
            SYSTEMD_RUN_EXPAND_SUPPORTED.store(false, std::sync::atomic::Ordering::SeqCst);
            expand_environment = false;
            continue;
        }
        tracing::debug!(
            status = ?output.status.code(),
            "systemd-run --user --scope probe failed"
        );
        return false;
    }
    false
}

/// Installations that may supply the `systemd-run` wrapper.
#[cfg(target_os = "linux")]
const SYSTEMD_RUN_INSTALLATIONS: &[&str] = &[
    "/usr/bin/systemd-run",
    "/bin/systemd-run",
    "/usr/lib/systemd/systemd-run",
];

/// Resolve `systemd-run` from its administrator-owned installations only.
///
/// The ambient `PATH` is never searched. The wrapper precedes every worker
/// spawn, so a writable `PATH` entry could otherwise supply a program of its
/// own that runs in front of each worker with the worker's arguments, and a
/// lookup that depends on `PATH` could change between the availability probe
/// and the spawn it justified. A candidate is accepted only when it is a
/// root-owned executable that neither group nor others can write.
#[cfg(target_os = "linux")]
fn trusted_systemd_run() -> Option<PathBuf> {
    trusted_systemd_run_in(SYSTEMD_RUN_INSTALLATIONS.iter().map(Path::new), |path| {
        crate::local::trusted_absolute_program(path)
    })
}

/// Find the first candidate `path` under `directories` that `trusted` accepts.
#[cfg(target_os = "linux")]
fn trusted_systemd_run_in<'a, F>(
    directories: impl IntoIterator<Item = &'a Path>,
    trusted: F,
) -> Option<PathBuf>
where
    F: Fn(&Path) -> bool,
{
    directories
        .into_iter()
        .find(|candidate| trusted(candidate))
        .map(Path::to_path_buf)
}

/// Derive the user-bus coordinates `systemd-run --user` needs.
///
/// Returns the conventional `(XDG_RUNTIME_DIR, DBUS_SESSION_BUS_ADDRESS)`
/// pair when a runtime directory is an absolute, self-owned, group- and
/// world-unwritable real directory and its `bus` entry is a self-owned socket;
/// `None` otherwise. A configured `XDG_RUNTIME_DIR` is only trusted when it
/// passes the same checks as the conventional `/run/user/<uid>` default.
/// Derived fresh on every call rather than adopted once at startup: linger
/// may be enabled after the server started, so a failed probe's TTL must be
/// able to recover, and a session that ended must not keep validating stale
/// addresses.
#[cfg(target_os = "linux")]
fn systemd_user_bus_env() -> Option<(String, String)> {
    let configured = std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|value| secure_user_runtime_dir(Path::new(value)))
        .map(PathBuf::from);
    let runtime_dir = configured.or_else(|| {
        let uid = rustix::process::getuid().as_raw();
        let default = PathBuf::from("/run/user").join(uid.to_string());
        secure_user_runtime_dir(&default).then_some(default)
    })?;
    let bus = runtime_dir.join("bus");
    let bus_metadata = std::fs::symlink_metadata(&bus).ok()?;
    let owned_socket = {
        use std::os::unix::fs::FileTypeExt;
        use std::os::unix::fs::MetadataExt;
        bus_metadata.file_type().is_socket()
            && bus_metadata.uid() == rustix::process::getuid().as_raw()
    };
    if !owned_socket {
        return None;
    }
    Some((
        runtime_dir.to_string_lossy().into_owned(),
        format!("unix:path={}", bus.to_string_lossy()),
    ))
}

/// Accept only an absolute, self-owned, group/world-unwritable real directory.
#[cfg(target_os = "linux")]
fn secure_user_runtime_dir(path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    use std::os::unix::fs::PermissionsExt;

    if !path.is_absolute() {
        return false;
    }
    let Ok(metadata) = std::fs::symlink_metadata(path) else {
        return false;
    };
    // `symlink_metadata` does not follow links, so a directory here is a real
    // directory, not a symlink to one.
    metadata.file_type().is_dir()
        && metadata.uid() == rustix::process::getuid().as_raw()
        && metadata.permissions().mode() & 0o022 == 0
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::path::{Path, PathBuf};

    use hermes_core::SecretScope;
    use tempfile::tempdir;

    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn write_file(path: &Path, contents: &str) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, contents).unwrap();
    }

    #[test]
    fn memory_bound_scales_with_host_ram_and_never_drops_below_half() {
        for ram_gib in [2_u64, 4, 8, 16, 64, 128] {
            let ram = ram_gib * GIB;
            let bound = worker_memory_max(Some(ram), &[], &[]);
            // Never below the previous hard cap of min(4 GiB, half of RAM)...
            assert!(
                bound >= (4 * GIB).min(ram / 2),
                "{ram_gib} GiB host: {bound}"
            );
            // ...never above the host itself, and never less than half of RAM
            // allowed (the reserve is capped at half of RAM).
            assert!(bound < ram, "{ram_gib} GiB host: {bound}");
            assert!(bound >= ram / 2, "{ram_gib} GiB host: {bound}");
        }
        // The reserve is 2 GiB or 10% of RAM, whichever is larger.
        assert_eq!(worker_memory_max(Some(2 * GIB), &[], &[]), GIB);
        assert_eq!(worker_memory_max(Some(4 * GIB), &[], &[]), 2 * GIB);
        assert_eq!(worker_memory_max(Some(8 * GIB), &[], &[]), 6 * GIB);
        assert_eq!(worker_memory_max(Some(16 * GIB), &[], &[]), 14 * GIB);
        assert_eq!(
            worker_memory_max(Some(64 * GIB), &[], &[]),
            64 * GIB - 64 * GIB / 10
        );
        // Tiny hosts are floored at the worker minimum.
        assert_eq!(
            worker_memory_max(Some(96 * 1024 * 1024), &[], &[]),
            MIN_WORKER_MEMORY_MAX_BYTES
        );
    }

    #[test]
    fn worker_memory_max_combines_all_bounds() {
        // Nothing known: the safe default, which an override can still tighten.
        assert_eq!(
            worker_memory_max(None, &[], &[]),
            DEFAULT_WORKER_MEMORY_MAX_BYTES
        );
        assert_eq!(
            worker_memory_max(None, &[], &[MIN_WORKER_MEMORY_MAX_BYTES]),
            MIN_WORKER_MEMORY_MAX_BYTES
        );
        // A finite cgroup limit bounds the host value, from any ancestor level.
        assert_eq!(
            worker_memory_max(Some(16 * GIB), &[12 * GIB], &[]),
            12 * GIB
        );
        assert_eq!(
            worker_memory_max(Some(16 * GIB), &[20 * GIB, 12 * GIB], &[]),
            12 * GIB
        );
        // Sub-floor cgroup values are ignored, like unreadable ones.
        assert_eq!(
            worker_memory_max(Some(16 * GIB), &[32 * 1024 * 1024], &[]),
            14 * GIB
        );
        // Overrides only tighten: a value above the old 4 GiB cap still applies
        // when the host allows more, but never exceeds a finite cgroup limit.
        assert_eq!(
            worker_memory_max(Some(8 * GIB), &[12 * GIB], &[6 * GIB]),
            6 * GIB
        );
        assert_eq!(
            worker_memory_max(Some(16 * GIB), &[12 * GIB], &[20 * GIB]),
            12 * GIB
        );
        assert_eq!(
            worker_memory_max(Some(16 * GIB), &[], &[8 * GIB, 6 * GIB]),
            6 * GIB
        );
    }

    #[test]
    fn memory_override_parser_rejects_invalid_zero_and_overflow_values() {
        assert_eq!(parse_memory_override_mb("512"), Some(512 * 1024 * 1024));
        assert_eq!(parse_memory_override_mb("  6144 "), Some(6 * GIB));
        assert_eq!(
            parse_memory_override_mb("64"),
            Some(MIN_WORKER_MEMORY_MAX_BYTES)
        );
        for raw in ["", "   ", "abc", "0", "63", "-1", "6.5", "1e3"] {
            assert_eq!(parse_memory_override_mb(raw), None, "{raw:?}");
        }
        // Values that parse but overflow the byte conversion are rejected.
        assert_eq!(parse_memory_override_mb("18446744073709551615"), None);
        // Values beyond u64 entirely do not parse.
        assert_eq!(parse_memory_override_mb("18446744073709551616"), None);
    }

    #[test]
    fn meminfo_parser_reads_total_physical_ram() {
        let content =
            "MemFree:          1 kB\nMemTotal:       16326468 kB\nSwapTotal:           0 kB\n";
        assert_eq!(parse_proc_meminfo_total(content), Some(16_326_468 * 1024));
        assert_eq!(parse_proc_meminfo_total("MemFree: 1 kB\n"), None);
        assert_eq!(parse_proc_meminfo_total("MemTotal:\n"), None);
        assert_eq!(parse_proc_meminfo_total("MemTotal: kB\n"), None);
        assert_eq!(
            parse_proc_meminfo_total("MemTotal: 18446744073709551615 kB\n"),
            None
        );
    }

    #[test]
    fn cgroup_relative_path_finds_the_unified_hierarchy() {
        assert_eq!(
            cgroup_v2_relative_path("0::/a.slice/gateway.service\n"),
            Some("/a.slice/gateway.service")
        );
        assert_eq!(cgroup_v2_relative_path("0::/\n"), Some("/"));
        assert_eq!(
            cgroup_v2_relative_path("2:cpu:/x\n1:name=systemd:/y\n"),
            None
        );
        assert_eq!(cgroup_v2_relative_path(""), None);
    }

    #[test]
    fn memory_max_parser_keeps_only_finite_usable_limits() {
        assert_eq!(parse_memory_max("536870912\n"), Some(536_870_912));
        assert_eq!(parse_memory_max("max\n"), None);
        assert_eq!(parse_memory_max(""), None);
        assert_eq!(parse_memory_max("garbage"), None);
        assert_eq!(parse_memory_max("-1\n"), None);
        assert_eq!(parse_memory_max("67108864\n"), Some(67_108_864));
        // Sub-floor finite values are unusable, and a BOM is tolerated.
        assert_eq!(parse_memory_max("65536\n"), None);
        assert_eq!(parse_memory_max("63\n"), None);
        assert_eq!(parse_memory_max("\u{feff}536870912\n"), Some(536_870_912));
    }

    #[test]
    fn cgroup_walk_collects_limits_from_every_ancestor() {
        let root = tempdir().unwrap();
        write_file(&root.path().join("memory.max"), "max\n");
        write_file(
            &root.path().join("a.slice").join("memory.max"),
            "12884901888\n",
        );
        write_file(
            &root
                .path()
                .join("a.slice")
                .join("gateway.service")
                .join("memory.max"),
            "536870912\n",
        );

        let mut limits = cgroup_memory_limits(root.path(), "/a.slice/gateway.service");
        limits.sort_unstable();
        assert_eq!(limits, vec![536_870_912, 12_884_901_888]);

        // The container-root case: the relative path is just "/".
        assert_eq!(cgroup_memory_limits(root.path(), "/"), Vec::<u64>::new());
        // A hierarchy level without memory.max simply contributes nothing.
        assert_eq!(
            cgroup_memory_limits(root.path(), "/b.slice/worker.service"),
            Vec::<u64>::new()
        );
        // A missing level stops the walk at the last readable ancestor.
        assert_eq!(
            cgroup_memory_limits(root.path(), "/missing.slice/job"),
            Vec::<u64>::new()
        );
    }

    #[cfg(unix)]
    #[test]
    fn cgroup_walk_refuses_symlinked_components() {
        let root = tempdir().unwrap();
        let outside = tempdir().unwrap();
        write_file(&root.path().join("memory.max"), "max\n");
        write_file(
            &root.path().join("a.slice").join("memory.max"),
            "12884901888\n",
        );
        // A symlinked component would let a planted link redirect the walk to
        // a tempting small limit outside the hierarchy.
        write_file(&outside.path().join("memory.max"), "65536\n");
        std::os::unix::fs::symlink(
            outside.path(),
            root.path().join("a.slice").join("linked.slice"),
        )
        .unwrap();

        let limits = cgroup_memory_limits(root.path(), "/a.slice/linked.slice");
        assert_eq!(limits, vec![12_884_901_888]);
    }

    #[cfg(unix)]
    #[test]
    fn cgroup_walk_refuses_symlinked_roots_and_final_memory_max_files() {
        let root = tempdir().unwrap();
        let outside = tempdir().unwrap();
        std::fs::create_dir_all(root.path().join("a.slice")).unwrap();

        // A symlinked hierarchy root is refused outright, before anything is
        // read through it, whatever limits the target directory carries.
        write_file(&outside.path().join("memory.max"), "65536\n");
        std::os::unix::fs::symlink(root.path(), outside.path().join("root-link")).unwrap();
        assert_eq!(
            cgroup_memory_limits(&outside.path().join("root-link"), "/a.slice"),
            Vec::<u64>::new()
        );

        // A symlink planted at the final `memory.max` is refused at the kernel
        // by the pinned-root policy's `O_NOFOLLOW` walk, contributing nothing.
        write_file(&outside.path().join("planted-memory-max"), "65536\n");
        std::os::unix::fs::symlink(
            outside.path().join("planted-memory-max"),
            root.path().join("a.slice").join("memory.max"),
        )
        .unwrap();
        assert_eq!(
            cgroup_memory_limits(root.path(), "/a.slice"),
            Vec::<u64>::new()
        );
    }

    #[test]
    fn cgroup_walk_bounds_depth_and_rejects_traversal_components() {
        use std::fmt::Write as _;

        let root = tempdir().unwrap();
        write_file(&root.path().join("memory.max"), "max\n");
        let mut current: PathBuf = root.path().to_path_buf();
        for index in 0..40 {
            current = current.join(format!("lvl{index}"));
            write_file(&current.join("memory.max"), "1073741824\n");
        }
        let mut relative = String::new();
        for index in 0..40 {
            let _ = write!(relative, "/lvl{index}");
        }

        let limits = cgroup_memory_limits(root.path(), &relative);
        assert_eq!(limits.len(), MAX_CGROUP_WALK_DEPTH);
        assert!(limits.iter().all(|limit| *limit == GIB));

        // Traversal components stop the walk at the cgroup root.
        assert_eq!(
            cgroup_memory_limits(root.path(), "/../etc"),
            Vec::<u64>::new()
        );
        assert_eq!(cgroup_memory_limits(root.path(), "/./x"), Vec::<u64>::new());
    }

    #[test]
    fn effective_bound_is_usable_on_any_host_and_honors_the_profile_scope() {
        let bound = effective_worker_memory_max(None);
        assert!(bound >= MIN_WORKER_MEMORY_MAX_BYTES);

        let mut profile = SecretScope::in_memory();
        profile.set(TERMINAL_LOCAL_MEMORY_MAX_MB, "128").unwrap();
        let limited = effective_worker_memory_max(Some(&profile));
        assert_eq!(limited, bound.min(128 * 1024 * 1024));

        // Invalid profile values are rejected without changing the bound.
        let mut invalid = SecretScope::in_memory();
        invalid
            .set(TERMINAL_LOCAL_MEMORY_MAX_MB, "not-a-number")
            .unwrap();
        assert_eq!(effective_worker_memory_max(Some(&invalid)), bound);
        let mut overflow = SecretScope::in_memory();
        overflow
            .set(TERMINAL_LOCAL_MEMORY_MAX_MB, "18446744073709551615")
            .unwrap();
        assert_eq!(effective_worker_memory_max(Some(&overflow)), bound);
    }

    #[test]
    fn oom_policy_marks_workers_kill_first_and_servers_neutral() {
        let policy = worker_oom_score_policy();
        assert_eq!(policy.child_score_adj(), CHILD_OOM_SCORE_ADJ);
        assert_eq!(policy.service_score_adj(), SERVICE_OOM_SCORE_ADJ);
        assert!((0..=1000).contains(&policy.child_score_adj()));
        assert!(policy.service_score_adj() <= policy.child_score_adj());
        assert_eq!(WorkerOomScorePolicy::default(), policy);
        // Reserved identifiers are never targeted.
        assert!(!policy.raise_child_score(0));
        assert!(!policy.raise_child_score(1));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn raise_child_score_marks_spawned_child_kill_first() {
        let mut child = std::process::Command::new("sh")
            .arg("-c")
            .arg("sleep 1")
            .spawn()
            .unwrap();
        let policy = worker_oom_score_policy();
        assert!(policy.raise_child_score(child.id()));
        let score = read_oom_score_adj(Path::new(&format!("/proc/{}/oom_score_adj", child.id())));
        let _ = child.kill();
        let _ = child.wait();
        assert_eq!(score, Some(policy.child_score_adj()));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn reset_service_score_clears_inherited_worker_mark() {
        let path = Path::new("/proc/self/oom_score_adj");
        let original = read_oom_score_adj(path);
        let policy = worker_oom_score_policy();

        if original != Some(policy.child_score_adj()) {
            // A process that did not inherit the worker mark is left
            // untouched, whatever deliberate score it runs with.
            assert!(policy.reset_service_score());
            assert_eq!(read_oom_score_adj(path), original);

            // A server started from a worker carries the mark for life until
            // the reset returns it to the service score. Lowering the score
            // back needs the same privilege the service manager had, so an
            // unprivileged process keeps the mark and the reset reports it
            // rather than pretending.
            assert!(policy.raise_child_score(std::process::id()));
            assert_eq!(read_oom_score_adj(path), Some(policy.child_score_adj()));
            if policy.reset_service_score() {
                assert_eq!(read_oom_score_adj(path), Some(policy.service_score_adj()));
            } else {
                assert_eq!(read_oom_score_adj(path), Some(policy.child_score_adj()));
            }
            // Best-effort restore of the caller's own score.
            if let Some(score) = original {
                let _ = std::fs::write(path, score.to_string());
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn bounded_reads_reject_fifos_oversized_files_and_symlinks() {
        let directory = tempdir().unwrap();

        // A FIFO must not stall the reader: the non-blocking open succeeds
        // immediately and the regular-file check refuses it.
        let fifo = directory.path().join("fifo");
        let created = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap();
        assert!(created.success());
        assert_eq!(read_small_text_bounded(&fifo, 64), None);

        // Oversized content is rejected, not silently truncated; a file
        // exactly at the bound passes through whole.
        let oversized = directory.path().join("oversized");
        std::fs::write(&oversized, "a".repeat(65)).unwrap();
        assert_eq!(read_small_text_bounded(&oversized, 64), None);
        assert_eq!(
            read_small_text_bounded(&oversized, 65),
            Some("a".repeat(65))
        );

        // A symlink at the final component is refused at the kernel.
        let target = directory.path().join("target");
        std::fs::write(&target, "contents").unwrap();
        let link = directory.path().join("link");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert_eq!(read_small_text_bounded(&link, 64), None);

        // Directories are not small text files.
        assert_eq!(read_small_text_bounded(directory.path(), 64), None);
    }

    #[test]
    fn memory_scope_spawn_prefixes_the_worker_argv() {
        let scope = MemoryScopeSpawn {
            argv: vec!["systemd-run".to_owned(), "--".to_owned()],
            env: vec![("XDG_RUNTIME_DIR".to_owned(), "/run/user/1".to_owned())],
            memory_max_bytes: MIN_WORKER_MEMORY_MAX_BYTES,
        };
        assert_eq!(
            scope.wrapped_argv(&["sh".to_owned(), "-c".to_owned(), "true".to_owned()]),
            vec![
                "systemd-run".to_owned(),
                "--".to_owned(),
                "sh".to_owned(),
                "-c".to_owned(),
                "true".to_owned()
            ]
        );
        assert_eq!(
            scope.env(),
            [("XDG_RUNTIME_DIR".to_owned(), "/run/user/1".to_owned())].as_slice()
        );
        assert_eq!(scope.memory_max_bytes(), MIN_WORKER_MEMORY_MAX_BYTES);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn systemd_scope_argv_matches_the_upstream_wrapper_shape() {
        let binary = Path::new("/usr/bin/systemd-run");
        let argv = systemd_scope_argv(binary, "terminal-7-ab12cd34", 6 * GIB, true);
        assert_eq!(
            argv,
            vec![
                "/usr/bin/systemd-run",
                "--user",
                "--scope",
                "--quiet",
                "--expand-environment=no",
                "--unit",
                "hermes-worker-terminal-7-ab12cd34",
                "--collect",
                "--property",
                "MemoryAccounting=yes",
                "--property",
                "MemoryMax=6442450944",
                "--",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<String>>()
        );
        // systemd < 254 rejects the expansion option: it is dropped, and
        // nothing else about the wrapper changes.
        let legacy = systemd_scope_argv(binary, "bg", 6 * GIB, false);
        assert_eq!(legacy.len(), argv.len() - 1);
        assert!(!legacy.contains(&"--expand-environment=no".to_owned()));
        // A unit suffix with stray characters stays a legal unit name.
        assert!(
            systemd_scope_argv(binary, "weird suffix/x", 6 * GIB, true)
                .contains(&"hermes-worker-weird-suffix-x".to_owned())
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn systemd_run_resolution_returns_the_first_trusted_installation() {
        let first = Path::new("/first/systemd-run");
        let second = Path::new("/second/systemd-run");
        assert_eq!(
            trusted_systemd_run_in([first, second], |path| path == second),
            Some(second.to_path_buf())
        );
        assert_eq!(trusted_systemd_run_in([first, second], |_| false), None);
        // The resolver only ever names one of the system installations.
        if let Some(resolved) = trusted_systemd_run() {
            assert!(
                SYSTEMD_RUN_INSTALLATIONS
                    .iter()
                    .any(|installation| Path::new(installation) == resolved),
                "{resolved:?}"
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn scope_environment_carries_only_the_user_bus_coordinates() {
        assert_eq!(
            systemd_probe_environment("/run/user/1000", "unix:path=/run/user/1000/bus"),
            vec![
                ("XDG_RUNTIME_DIR".to_owned(), "/run/user/1000".to_owned()),
                (
                    "DBUS_SESSION_BUS_ADDRESS".to_owned(),
                    "unix:path=/run/user/1000/bus".to_owned()
                ),
            ]
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn systemd_scope_probe_argv_never_ends_on_the_separator() {
        let binary = Path::new("/usr/lib/systemd/systemd-run");
        let argv = systemd_scope_probe_argv(binary, "probe-1", 6 * GIB, true);
        let separator = argv
            .iter()
            .position(|argument| argument.as_os_str() == std::ffi::OsStr::new("--"))
            .unwrap();
        let probe_payload = [
            binary.as_os_str().to_owned(),
            std::ffi::OsString::from("--version"),
        ];
        // The resolved binary and `--version` are the only arguments after
        // the separator, and the argv therefore never ends on `--`.
        assert_eq!(&argv[separator + 1..], probe_payload.as_slice());
        assert_eq!(argv.len(), separator + 1 + probe_payload.len());
        assert_eq!(
            argv.first().map(OsString::as_os_str),
            Some(binary.as_os_str())
        );
        assert_eq!(
            argv.last().map(OsString::as_os_str),
            Some(std::ffi::OsStr::new("--version"))
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn systemd_scope_probe_argv_without_expand_environment_keeps_the_probe_payload() {
        let binary = Path::new("/usr/lib/systemd/systemd-run");
        let expanded = systemd_scope_probe_argv(binary, "probe-1", 6 * GIB, true);
        let legacy = systemd_scope_probe_argv(binary, "probe-1", 6 * GIB, false);
        assert!(expanded.iter().any(
            |argument| argument.as_os_str() == std::ffi::OsStr::new("--expand-environment=no")
        ));
        // The systemd < 254 fallback drops the expansion control entirely --
        // neither the option nor an `ExpandEnvironment=no` property is passed
        // -- while the self-probe payload stays intact.
        assert!(!legacy.iter().any(|argument| {
            argument.as_os_str() == std::ffi::OsStr::new("--expand-environment=no")
                || argument.to_string_lossy().contains("ExpandEnvironment=no")
        }));
        assert_eq!(legacy.len(), expanded.len() - 1);
        let separator = legacy
            .iter()
            .position(|argument| argument.as_os_str() == std::ffi::OsStr::new("--"))
            .unwrap();
        let probe_payload = [
            binary.as_os_str().to_owned(),
            std::ffi::OsString::from("--version"),
        ];
        assert_eq!(&legacy[separator + 1..], probe_payload.as_slice());
        assert_eq!(
            legacy.last().map(OsString::as_os_str),
            Some(std::ffi::OsStr::new("--version"))
        );
    }
}
