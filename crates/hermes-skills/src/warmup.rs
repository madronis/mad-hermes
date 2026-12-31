//! Cancellable, bounded idle preparation of skill headers.
//!
//! The first turn after a launch pays for parsing the header of every installed
//! skill. That work is speculative: it may only run while the process is idle,
//! it must stop the moment real work starts, and it must never change a turn,
//! a profile, or transport state.
//!
//! A [`WarmupCancellation`] is cancelled once by whichever idle-ending event
//! arrives first: an active turn starting, a client disconnect, or an API
//! reservation. [`prepare_skill_headers`] re-checks that token between every
//! directory entry and every file read, and per root it honours the same
//! sparse-walk budgets as live discovery (a file budget, four times as many
//! child directories, and thirty-two times as many enumerated entries). Only
//! frontmatter and its digest are retained, never a skill body.
//!
//! [`SkillWarmup`] runs the preparation on its own thread. [`WarmupController`]
//! ties the cancellation token to an [`ActivityGate`], so an active turn or an
//! API reservation both cancels and blocks a late start. The pass only reads
//! skill documents: it never builds a prompt, reads configuration, writes a
//! file, or touches transport state.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
#[cfg(unix)]
use std::ffi::OsStr;
#[cfg(all(test, unix))]
use std::fs;
#[cfg(unix)]
use std::io::Read as _;
#[cfg(unix)]
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};

#[cfg(unix)]
use hermes_security::PathPolicy;
use serde::{Deserialize, Serialize};

/// Upper bound on headers prepared for one root.
pub const MAX_WARMUP_HEADERS: usize = 4_096;

/// Upper bound on the bytes read from one skill document.
pub const MAX_WARMUP_FILE_BYTES: u64 = 256 * 1024;

/// Upper bound on directory nesting walked by the speculative pass.
pub const MAX_WARMUP_DEPTH: usize = 16;

/// Child directories accepted per prepared header.
#[cfg(unix)]
const DIRECTORY_BUDGET_FACTOR: usize = 4;

/// Directory entries enumerated per prepared header.
#[cfg(unix)]
const ENTRY_BUDGET_FACTOR: usize = 32;

/// Maximum headers retained by one memo.
const MAX_MEMO_ENTRIES: usize = MAX_WARMUP_HEADERS;

/// Canonical skill document name.
#[cfg(unix)]
const SKILL_FILE_NAME: &str = "SKILL.md";

/// Dependency and cache directories never scanned for skills.
#[cfg(unix)]
const EXCLUDED_DIRS: &[&str] = &[
    "node_modules",
    "target",
    "venv",
    "__pycache__",
    "site-packages",
];

/// Progressive-disclosure directories pruned inside a skill package.
#[cfg(unix)]
const SUPPORT_DIRS: &[&str] = &["references", "templates", "assets", "scripts"];

/// Why speculative preparation stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarmupCancelReason {
    /// A turn started and owns the work now.
    TurnStarted,
    /// The client that would consume the index disconnected.
    Disconnected,
    /// An API request reserved capacity.
    ApiReservation,
    /// The process is shutting down.
    Shutdown,
}

impl WarmupCancelReason {
    /// Stable diagnostic spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TurnStarted => "turn_started",
            Self::Disconnected => "disconnected",
            Self::ApiReservation => "api_reservation",
            Self::Shutdown => "shutdown",
        }
    }
}

#[derive(Debug, Default)]
struct CancellationState {
    cancelled: AtomicBool,
    reason: Mutex<Option<WarmupCancelReason>>,
}

/// One-way cancellation token shared by the starter and the worker.
#[derive(Debug, Clone, Default)]
pub struct WarmupCancellation {
    state: Arc<CancellationState>,
}

impl WarmupCancellation {
    /// Construct an active token.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Cancel for the first observed reason; later calls keep that reason and
    /// return `false`.
    pub fn cancel(&self, reason: WarmupCancelReason) -> bool {
        let mut slot = self.reason_lock();
        if slot.is_some() {
            return false;
        }
        *slot = Some(reason);
        self.state.cancelled.store(true, Ordering::SeqCst);
        true
    }

    /// Whether preparation must stop.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.state.cancelled.load(Ordering::SeqCst)
    }

    /// First recorded reason, when cancelled.
    #[must_use]
    pub fn reason(&self) -> Option<WarmupCancelReason> {
        *self.reason_lock()
    }

    /// Clear the token for a new idle window after a completed launch.
    ///
    /// Call only while no pass is running; a cancellation that races a reset is
    /// not guaranteed to survive it.
    pub fn reset(&self) {
        let mut slot = self.reason_lock();
        *slot = None;
        drop(slot);
        self.state.cancelled.store(false, Ordering::SeqCst);
    }

    fn reason_lock(&self) -> MutexGuard<'_, Option<WarmupCancelReason>> {
        self.state
            .reason
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActivityKind {
    Turn,
    ApiReservation,
}

/// Live proof that one turn or API reservation is holding capacity.
///
/// Dropping the lease releases exactly one reservation.
#[derive(Debug)]
pub struct ActivityLease<'a> {
    gate: &'a ActivityGate,
    kind: ActivityKind,
}

impl Drop for ActivityLease<'_> {
    fn drop(&mut self) {
        let counter = match self.kind {
            ActivityKind::Turn => &self.gate.active_turns,
            ActivityKind::ApiReservation => &self.gate.api_reservations,
        };
        let _ = counter.try_update(Ordering::SeqCst, Ordering::SeqCst, |value| {
            value.checked_sub(1)
        });
    }
}

/// Counts active turns and API reservations, plus connection state.
#[derive(Debug)]
pub struct ActivityGate {
    active_turns: AtomicUsize,
    api_reservations: AtomicUsize,
    connected: AtomicBool,
}

impl Default for ActivityGate {
    fn default() -> Self {
        Self {
            active_turns: AtomicUsize::new(0),
            api_reservations: AtomicUsize::new(0),
            connected: AtomicBool::new(true),
        }
    }
}

impl ActivityGate {
    /// Construct an idle, connected gate.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Mark one turn active until the returned lease drops.
    #[must_use]
    pub fn begin_turn(&self) -> ActivityLease<'_> {
        self.active_turns.fetch_add(1, Ordering::SeqCst);
        ActivityLease {
            gate: self,
            kind: ActivityKind::Turn,
        }
    }

    /// Reserve one API slot until the returned lease drops.
    #[must_use]
    pub fn reserve_api(&self) -> ActivityLease<'_> {
        self.api_reservations.fetch_add(1, Ordering::SeqCst);
        ActivityLease {
            gate: self,
            kind: ActivityKind::ApiReservation,
        }
    }

    /// Mark the client disconnected.
    pub fn disconnect(&self) {
        self.connected.store(false, Ordering::SeqCst);
    }

    /// Mark a client connected again.
    pub fn reconnect(&self) {
        self.connected.store(true, Ordering::SeqCst);
    }

    /// Whether the client is connected.
    #[must_use]
    pub fn is_connected(&self) -> bool {
        self.connected.load(Ordering::SeqCst)
    }

    /// Number of active turns.
    #[must_use]
    pub fn active_turns(&self) -> usize {
        self.active_turns.load(Ordering::SeqCst)
    }

    /// Number of API reservations.
    #[must_use]
    pub fn api_reservations(&self) -> usize {
        self.api_reservations.load(Ordering::SeqCst)
    }

    /// Whether nothing is running and the client is connected.
    #[must_use]
    pub fn is_idle(&self) -> bool {
        self.is_connected() && self.active_turns() == 0 && self.api_reservations() == 0
    }
}

/// Cancellation token plus activity accounting for one launch.
#[derive(Debug, Default)]
pub struct WarmupController {
    cancellation: WarmupCancellation,
    activity: ActivityGate,
}

impl WarmupController {
    /// Construct an idle controller with an active token.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Borrow the shared cancellation token.
    #[must_use]
    pub fn cancellation(&self) -> &WarmupCancellation {
        &self.cancellation
    }

    /// Borrow the activity gate.
    #[must_use]
    pub fn activity(&self) -> &ActivityGate {
        &self.activity
    }

    /// A turn started: cancel speculation immediately and hold a lease.
    #[must_use]
    pub fn turn_started(&self) -> ActivityLease<'_> {
        self.cancellation.cancel(WarmupCancelReason::TurnStarted);
        self.activity.begin_turn()
    }

    /// An API request reserved capacity: cancel speculation immediately.
    #[must_use]
    pub fn api_reserved(&self) -> ActivityLease<'_> {
        self.cancellation.cancel(WarmupCancelReason::ApiReservation);
        self.activity.reserve_api()
    }

    /// The client disconnected: cancel speculation and mark the gate idle-less.
    pub fn client_disconnected(&self) {
        self.cancellation.cancel(WarmupCancelReason::Disconnected);
        self.activity.disconnect();
    }

    /// A client connected again; a cancelled token stays cancelled.
    pub fn client_reconnected(&self) {
        self.activity.reconnect();
    }

    /// Whether a speculative pass may start.
    #[must_use]
    pub fn is_idle(&self) -> bool {
        self.activity.is_idle() && !self.cancellation.is_cancelled()
    }
}

/// Bounds applied to one speculative pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmupConfig {
    /// Headers prepared per root.
    pub max_headers: usize,
    /// Bytes read from one document.
    pub max_file_bytes: u64,
    /// Directory nesting walked.
    pub max_depth: usize,
}

impl Default for WarmupConfig {
    fn default() -> Self {
        Self {
            max_headers: 512,
            max_file_bytes: 64 * 1024,
            max_depth: 8,
        }
    }
}

impl WarmupConfig {
    /// Clamp every bound into the supported range.
    #[must_use]
    pub fn bounded(self) -> Self {
        Self {
            max_headers: self.max_headers.clamp(1, MAX_WARMUP_HEADERS),
            max_file_bytes: self.max_file_bytes.clamp(1, MAX_WARMUP_FILE_BYTES),
            max_depth: self.max_depth.min(MAX_WARMUP_DEPTH),
        }
    }

    #[cfg(unix)]
    fn directory_budget(self) -> usize {
        self.max_headers.saturating_mul(DIRECTORY_BUDGET_FACTOR)
    }

    #[cfg(unix)]
    fn entry_budget(self) -> usize {
        self.max_headers.saturating_mul(ENTRY_BUDGET_FACTOR)
    }
}

/// Frontmatter-only view of one skill document.
///
/// The body is never retained: preparation exists to memoize the header, and
/// live discovery still reads every document so an edit is seen next time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillHeader {
    /// Declared skill name.
    pub name: String,
    /// Declared description.
    pub description: String,
    /// Digest of the full document the header was parsed from.
    pub digest: String,
}

/// Bounded map of prepared headers keyed by document path.
#[derive(Debug, Default)]
pub struct SkillHeaderMemo {
    entries: Mutex<BTreeMap<PathBuf, SkillHeader>>,
}

impl SkillHeaderMemo {
    /// Construct an empty memo.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of prepared headers retained.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries_lock().len()
    }

    /// Whether no header is retained.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Drop every retained header.
    pub fn clear(&self) {
        self.entries_lock().clear();
    }

    /// Clone the header prepared for one document.
    #[must_use]
    pub fn get(&self, path: &Path) -> Option<SkillHeader> {
        self.entries_lock().get(path).cloned()
    }

    /// Clone every retained header in path order.
    #[must_use]
    pub fn snapshot(&self) -> BTreeMap<PathBuf, SkillHeader> {
        self.entries_lock().clone()
    }

    /// Merge one completed pass, bounded by [`MAX_MEMO_ENTRIES`].
    fn publish(&self, prepared: BTreeMap<PathBuf, SkillHeader>) {
        let mut entries = self.entries_lock();
        for (path, header) in prepared {
            if entries.len() >= MAX_MEMO_ENTRIES {
                break;
            }
            entries.entry(path).or_insert(header);
        }
    }

    fn entries_lock(&self) -> MutexGuard<'_, BTreeMap<PathBuf, SkillHeader>> {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Result of one speculative pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WarmupReport {
    /// Prepared headers in path order; empty when the pass was cancelled.
    pub headers: BTreeMap<PathBuf, SkillHeader>,
    /// Directory entries enumerated.
    pub scanned_entries: usize,
    /// Candidate documents read.
    pub scanned_files: usize,
    /// Candidate documents skipped as unreadable, oversized, or malformed.
    pub skipped_files: usize,
    /// Reason the pass stopped early, when it did.
    pub cancelled: Option<WarmupCancelReason>,
    /// Whether a walk budget stopped the pass.
    pub exhausted_budget: bool,
}

impl WarmupReport {
    /// Number of headers prepared.
    #[must_use]
    pub fn prepared(&self) -> usize {
        self.headers.len()
    }
}

/// Prepare skill headers under one root without blocking real work.
///
/// The walk is read-only, iterative, and bounded per root. On Unix every
/// directory is opened with `O_NOFOLLOW` beneath the pinned root descriptor,
/// entries are inspected through that descriptor, and symbolic links are never
/// followed. Platforms without descriptor-relative directory confinement fail
/// closed by preparing no headers.
#[must_use]
pub fn prepare_skill_headers(
    root: &Path,
    config: WarmupConfig,
    cancellation: &WarmupCancellation,
) -> WarmupReport {
    #[cfg(not(unix))]
    let _ = root;
    let config = config.bounded();
    let mut report = WarmupReport::default();
    if let Some(reason) = cancellation.reason() {
        report.cancelled = Some(reason);
        return report;
    }

    #[cfg(unix)]
    {
        let file_budget = config.max_headers;
        let directory_budget = config.directory_budget();
        let entry_budget = config.entry_budget();
        let Ok(policy) = PathPolicy::new(root) else {
            report.exhausted_budget = true;
            return report;
        };
        let Ok((root_fd, _)) = policy.open_dir(Path::new(".")) else {
            report.exhausted_budget = true;
            return report;
        };
        let mut pending: Vec<(PathBuf, usize, OwnedFd)> =
            vec![(policy.root().to_path_buf(), 0, root_fd)];
        let mut directories_pushed = 0_usize;

        'walk: while let Some((directory, depth, dir_fd)) = pending.pop() {
            if let Some(reason) = cancellation.reason() {
                report.cancelled = Some(reason);
                break;
            }
            if depth > config.max_depth {
                continue;
            }
            let remaining_entries = entry_budget.saturating_sub(report.scanned_entries);
            let Ok((mut entries, truncated)) = PathPolicy::read_dir_entries_in_dir_bounded(
                &dir_fd,
                remaining_entries.saturating_add(1),
            ) else {
                continue;
            };
            if truncated || entries.len() > remaining_entries {
                report.exhausted_budget = true;
                break;
            }
            for _ in &entries {
                if let Some(reason) = cancellation.reason() {
                    report.cancelled = Some(reason);
                    break 'walk;
                }
            }
            report.scanned_entries = report.scanned_entries.saturating_add(entries.len());
            entries.sort_by(|left, right| left.name().cmp(right.name()));
            let has_skill_document = entries.iter().any(|entry| {
                entry.is_regular_file() && entry.name() == OsStr::new(SKILL_FILE_NAME)
            });

            for entry in &entries {
                if !entry.is_regular_file() || entry.name() != OsStr::new(SKILL_FILE_NAME) {
                    continue;
                }
                if report.headers.len() >= file_budget {
                    report.exhausted_budget = true;
                    break 'walk;
                }
                if let Some(reason) = cancellation.reason() {
                    report.cancelled = Some(reason);
                    break 'walk;
                }
                report.scanned_files = report.scanned_files.saturating_add(1);
                let Some(name) = entry.name().to_str() else {
                    report.skipped_files = report.skipped_files.saturating_add(1);
                    continue;
                };
                let path = directory.join(entry.name());
                match read_skill_header_in_dir(&dir_fd, name, config.max_file_bytes) {
                    Some(header) => {
                        report.headers.insert(path, header);
                    }
                    None => {
                        report.skipped_files = report.skipped_files.saturating_add(1);
                    }
                }
            }

            let mut children = Vec::new();
            for entry in &entries {
                if !entry.is_dir() {
                    continue;
                }
                let name_text = entry.name().to_string_lossy();
                let name_slice: &str = &name_text;
                if name_slice.starts_with('.') || EXCLUDED_DIRS.contains(&name_slice) {
                    continue;
                }
                if has_skill_document && SUPPORT_DIRS.contains(&name_slice) {
                    continue;
                }
                if directories_pushed >= directory_budget {
                    report.exhausted_budget = true;
                    break 'walk;
                }
                let child = directory.join(entry.name());
                let Ok((child_fd, _)) = policy.open_dir(&child) else {
                    continue;
                };
                directories_pushed = directories_pushed.saturating_add(1);
                children.push((child, depth.saturating_add(1), child_fd));
            }
            for child in children.into_iter().rev() {
                pending.push(child);
            }
            thread::yield_now();
        }
    }

    #[cfg(not(unix))]
    {
        let _ = config;
        report.exhausted_budget = true;
    }

    if report.cancelled.is_some() {
        report.headers.clear();
    }
    report
}

#[cfg(unix)]
fn read_skill_header_in_dir(dir_fd: &OwnedFd, name: &str, max_bytes: u64) -> Option<SkillHeader> {
    let file = PathPolicy::open_regular_read_in_dir(dir_fd, name).ok()??;
    read_skill_header_from_file(&file, max_bytes)
}

#[cfg(unix)]
fn read_skill_header_from_file(file: &std::fs::File, max_bytes: u64) -> Option<SkillHeader> {
    let metadata = file.metadata().ok()?;
    if !metadata.is_file() || metadata.len() > max_bytes {
        return None;
    }
    let mut bytes = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .ok()?;
    if u64::try_from(bytes.len()).ok()? > max_bytes {
        return None;
    }
    let raw = String::from_utf8(bytes).ok()?;
    let parsed = crate::frontmatter::parse_frontmatter_metadata(&raw).ok()?;
    Some(SkillHeader {
        name: parsed.frontmatter.name,
        description: parsed.frontmatter.description,
        digest: parsed.content_sha256,
    })
}

/// Read one skill header through a descriptor that never follows a symlink and
/// never blocks on a FIFO, with `is_file()` verified on that descriptor.
#[cfg(all(test, unix))]
fn read_skill_header(path: &Path, max_bytes: u64) -> Option<SkillHeader> {
    let (file, _) = hermes_core::open_regular_nofollow(path, "skill document", false).ok()??;
    read_skill_header_from_file(&file, max_bytes)
}

/// One cancellable worker that prepares headers on its own thread.
#[derive(Debug)]
pub struct SkillWarmup {
    root: PathBuf,
    config: WarmupConfig,
    cancellation: WarmupCancellation,
    memo: Arc<SkillHeaderMemo>,
    worker: Mutex<Option<JoinHandle<WarmupReport>>>,
}

impl SkillWarmup {
    /// Construct a worker with its own memo.
    #[must_use]
    pub fn new(
        root: impl Into<PathBuf>,
        config: WarmupConfig,
        cancellation: WarmupCancellation,
    ) -> Self {
        Self {
            root: root.into(),
            config: config.bounded(),
            cancellation,
            memo: Arc::new(SkillHeaderMemo::new()),
            worker: Mutex::new(None),
        }
    }

    /// Use a shared memo, so several launch windows feed one index.
    #[must_use]
    pub fn with_memo(mut self, memo: Arc<SkillHeaderMemo>) -> Self {
        self.memo = memo;
        self
    }

    /// Shared memo this worker publishes into.
    #[must_use]
    pub fn memo(&self) -> Arc<SkillHeaderMemo> {
        Arc::clone(&self.memo)
    }

    /// Borrow the cancellation token.
    #[must_use]
    pub fn cancellation(&self) -> &WarmupCancellation {
        &self.cancellation
    }

    /// Start only when the gate is idle and the token is still active.
    pub fn start_if_idle(&self, gate: &ActivityGate) -> bool {
        if !gate.is_idle() || self.cancellation.is_cancelled() {
            return false;
        }
        self.start()
    }

    /// Start one pass, returning `false` when a pass is already running or the
    /// thread cannot be created.
    pub fn start(&self) -> bool {
        let mut worker = self.worker_lock();
        if worker.as_ref().is_some_and(|handle| !handle.is_finished()) {
            return false;
        }
        if let Some(finished) = worker.take() {
            let _ = finished.join();
        }
        let root = self.root.clone();
        let config = self.config;
        let cancellation = self.cancellation.clone();
        let memo = Arc::clone(&self.memo);
        let spawned = thread::Builder::new()
            .name("skill-header-warmup".to_owned())
            .spawn(move || {
                let report = prepare_skill_headers(&root, config, &cancellation);
                if report.cancelled.is_none() {
                    memo.publish(report.headers.clone());
                }
                report
            });
        match spawned {
            Ok(handle) => {
                *worker = Some(handle);
                true
            }
            Err(error) => {
                tracing::debug!(%error, "skill header warm-up did not start");
                false
            }
        }
    }

    /// Whether a pass is still running.
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.worker_lock()
            .as_ref()
            .is_some_and(|handle| !handle.is_finished())
    }

    /// Cancel the pass for the first observed reason.
    pub fn cancel(&self, reason: WarmupCancelReason) -> bool {
        self.cancellation.cancel(reason)
    }

    /// Wait for the pass to finish and return its report.
    ///
    /// `None` when no pass was started or the worker did not finish normally.
    #[must_use]
    pub fn wait(&self) -> Option<WarmupReport> {
        let handle = {
            let mut worker = self.worker_lock();
            worker.take()?
        };
        handle.join().ok()
    }

    fn worker_lock(&self) -> MutexGuard<'_, Option<JoinHandle<WarmupReport>>> {
        self.worker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl Drop for SkillWarmup {
    fn drop(&mut self) {
        self.cancellation.cancel(WarmupCancelReason::Shutdown);
        let handle = self
            .worker
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(handle) = handle {
            let _ = handle.join();
        }
    }
}

#[cfg(all(test, unix))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn write_skill(root: &Path, category: &str, name: &str, description: &str) -> PathBuf {
        let directory = root.join(category).join(name);
        fs::create_dir_all(&directory).unwrap();
        let path = directory.join("SKILL.md");
        fs::write(
            &path,
            format!("---\nname: {name}\ndescription: {description}\n---\nBody text.\n"),
        )
        .unwrap();
        path
    }

    fn tree_snapshot(root: &Path) -> Vec<(PathBuf, Vec<u8>)> {
        let mut pending = vec![root.to_path_buf()];
        let mut snapshot = Vec::new();
        while let Some(directory) = pending.pop() {
            let Ok(read_dir) = fs::read_dir(&directory) else {
                continue;
            };
            for entry in read_dir.flatten() {
                let path = entry.path();
                let metadata = entry.metadata().unwrap();
                if metadata.is_dir() {
                    pending.push(path);
                } else if metadata.is_file() {
                    snapshot.push((path.clone(), fs::read(&path).unwrap()));
                }
            }
        }
        snapshot.sort();
        snapshot
    }

    #[test]
    fn headers_are_prepared_for_nested_documents_in_path_order() {
        let home = tempdir().unwrap();
        write_skill(home.path(), "infra", "deploy", "Ship the stack.");
        write_skill(home.path(), "review", "triage", "Sort the queue.");

        let cancellation = WarmupCancellation::new();
        let report = prepare_skill_headers(home.path(), WarmupConfig::default(), &cancellation);

        assert!(report.cancelled.is_none());
        assert!(!report.exhausted_budget);
        assert_eq!(report.prepared(), 2);
        assert_eq!(report.scanned_files, 2);
        assert_eq!(report.skipped_files, 0);

        let headers: Vec<&SkillHeader> = report.headers.values().collect();
        assert_eq!(headers[0].name, "deploy");
        assert_eq!(headers[0].description, "Ship the stack.");
        assert_eq!(headers[0].digest.len(), 64);
        assert_eq!(headers[1].name, "triage");
        assert!(
            !report
                .headers
                .values()
                .any(|header| header.description.contains("Body text"))
        );
    }

    #[test]
    fn hidden_support_and_cache_directories_are_pruned() {
        let home = tempdir().unwrap();
        write_skill(home.path(), "infra", "alpha", "First skill.");
        write_skill(home.path(), ".hidden", "shadow", "Never offered.");
        write_skill(
            home.path(),
            "infra/alpha/references",
            "nested",
            "Support copy.",
        );
        write_skill(
            home.path(),
            "node_modules/pkg",
            "vendored",
            "Vendored copy.",
        );
        write_skill(home.path(), "review", "beta", "Second skill.");

        let cancellation = WarmupCancellation::new();
        let report = prepare_skill_headers(home.path(), WarmupConfig::default(), &cancellation);

        assert_eq!(report.prepared(), 2);
        let names: Vec<&str> = report
            .headers
            .values()
            .map(|header| header.name.as_str())
            .collect();
        assert_eq!(names, vec!["alpha", "beta"]);
    }

    #[test]
    fn the_header_budget_bounds_a_wide_tree() {
        let home = tempdir().unwrap();
        for index in 0..6 {
            write_skill(
                home.path(),
                "bulk",
                &format!("skill_{index}"),
                &format!("Skill {index}."),
            );
        }
        let config = WarmupConfig {
            max_headers: 2,
            ..WarmupConfig::default()
        };
        let report = prepare_skill_headers(home.path(), config, &WarmupCancellation::new());
        assert_eq!(report.prepared(), 2);
        assert!(report.exhausted_budget);
    }

    #[test]
    fn a_document_over_the_byte_budget_is_skipped() {
        let home = tempdir().unwrap();
        write_skill(home.path(), "infra", "oversized", "Too large to prepare.");
        let config = WarmupConfig {
            max_file_bytes: 16,
            ..WarmupConfig::default()
        };
        let report = prepare_skill_headers(home.path(), config, &WarmupCancellation::new());
        assert!(report.headers.is_empty());
        assert_eq!(report.skipped_files, 1);
        assert_eq!(report.scanned_files, 1);
    }

    #[test]
    fn a_malformed_document_is_skipped_without_failing_the_pass() {
        let home = tempdir().unwrap();
        write_skill(home.path(), "infra", "good", "Readable header.");
        let broken = home.path().join("infra").join("broken");
        fs::create_dir_all(&broken).unwrap();
        fs::write(broken.join("SKILL.md"), "no frontmatter at all").unwrap();

        let report = prepare_skill_headers(
            home.path(),
            WarmupConfig::default(),
            &WarmupCancellation::new(),
        );
        assert_eq!(report.prepared(), 1);
        assert_eq!(report.skipped_files, 1);
    }

    #[test]
    fn a_pre_cancelled_pass_reads_nothing() {
        let home = tempdir().unwrap();
        write_skill(home.path(), "infra", "deploy", "Ship the stack.");
        let cancellation = WarmupCancellation::new();
        assert!(cancellation.cancel(WarmupCancelReason::ApiReservation));

        let report = prepare_skill_headers(home.path(), WarmupConfig::default(), &cancellation);
        assert_eq!(report.cancelled, Some(WarmupCancelReason::ApiReservation));
        assert_eq!(report.scanned_entries, 0);
        assert!(report.headers.is_empty());
    }

    #[test]
    fn the_pass_is_read_only() {
        let home = tempdir().unwrap();
        write_skill(home.path(), "infra", "deploy", "Ship the stack.");
        write_skill(home.path(), "review", "triage", "Sort the queue.");
        let before = tree_snapshot(home.path());

        let report = prepare_skill_headers(
            home.path(),
            WarmupConfig::default(),
            &WarmupCancellation::new(),
        );
        assert_eq!(report.prepared(), 2);
        assert_eq!(before, tree_snapshot(home.path()));
    }

    #[test]
    fn the_bounded_config_clamps_every_field() {
        let clamped = WarmupConfig {
            max_headers: 0,
            max_file_bytes: 0,
            max_depth: MAX_WARMUP_DEPTH * 4,
        }
        .bounded();
        assert_eq!(clamped.max_headers, 1);
        assert_eq!(clamped.max_file_bytes, 1);
        assert_eq!(clamped.max_depth, MAX_WARMUP_DEPTH);

        let wide = WarmupConfig {
            max_headers: MAX_WARMUP_HEADERS * 4,
            max_file_bytes: MAX_WARMUP_FILE_BYTES * 4,
            max_depth: 2,
        }
        .bounded();
        assert_eq!(wide.max_headers, MAX_WARMUP_HEADERS);
        assert_eq!(wide.max_file_bytes, MAX_WARMUP_FILE_BYTES);
        assert_eq!(wide.max_depth, 2);
    }

    #[test]
    fn a_worker_prepares_headers_and_feeds_its_memo() {
        let home = tempdir().unwrap();
        write_skill(home.path(), "infra", "deploy", "Ship the stack.");

        let warmup = SkillWarmup::new(
            home.path(),
            WarmupConfig::default(),
            WarmupCancellation::new(),
        );
        assert!(warmup.start());
        let report = warmup.wait().unwrap();
        assert_eq!(report.prepared(), 1);
        assert!(!warmup.is_running());
        assert_eq!(warmup.memo().len(), 1);

        assert!(warmup.start());
        let second = warmup.wait().unwrap();
        assert_eq!(second.prepared(), 1);
        assert_eq!(warmup.memo().len(), 1);
    }

    #[test]
    fn a_cancelled_worker_publishes_nothing() {
        let home = tempdir().unwrap();
        write_skill(home.path(), "infra", "deploy", "Ship the stack.");
        let cancellation = WarmupCancellation::new();
        assert!(cancellation.cancel(WarmupCancelReason::Shutdown));

        let warmup = SkillWarmup::new(home.path(), WarmupConfig::default(), cancellation);
        assert!(warmup.start());
        let report = warmup.wait().unwrap();
        assert_eq!(report.cancelled, Some(WarmupCancelReason::Shutdown));
        assert!(report.headers.is_empty());
        assert!(warmup.memo().is_empty());
    }

    #[test]
    fn a_busy_gate_blocks_a_speculative_start() {
        let home = tempdir().unwrap();
        write_skill(home.path(), "infra", "deploy", "Ship the stack.");
        let warmup = SkillWarmup::new(
            home.path(),
            WarmupConfig::default(),
            WarmupCancellation::new(),
        );
        let gate = ActivityGate::new();
        let lease = gate.begin_turn();
        assert!(!warmup.start_if_idle(&gate));
        assert!(warmup.wait().is_none());
        drop(lease);
        assert!(warmup.start_if_idle(&gate));
        assert!(warmup.wait().is_some());
    }

    #[test]
    fn the_gate_counts_turns_and_reservations() {
        let gate = ActivityGate::new();
        assert!(gate.is_idle());

        let turn = gate.begin_turn();
        let reservation = gate.reserve_api();
        assert_eq!(gate.active_turns(), 1);
        assert_eq!(gate.api_reservations(), 1);
        assert!(!gate.is_idle());

        drop(turn);
        assert_eq!(gate.active_turns(), 0);
        assert!(!gate.is_idle());
        drop(reservation);
        assert!(gate.is_idle());

        gate.disconnect();
        assert!(!gate.is_idle());
        assert!(!gate.is_connected());
        gate.reconnect();
        assert!(gate.is_idle());
    }

    #[test]
    fn idle_ending_events_cancel_the_token_immediately() {
        let controller = WarmupController::new();
        assert!(controller.is_idle());

        let lease = controller.turn_started();
        assert!(!controller.is_idle());
        assert_eq!(
            controller.cancellation().reason(),
            Some(WarmupCancelReason::TurnStarted)
        );
        assert!(
            !controller
                .cancellation()
                .cancel(WarmupCancelReason::ApiReservation)
        );
        assert_eq!(
            controller.cancellation().reason(),
            Some(WarmupCancelReason::TurnStarted)
        );
        drop(lease);
        assert!(!controller.is_idle());

        controller.cancellation().reset();
        assert!(controller.is_idle());
    }

    #[test]
    fn disconnect_and_reservation_each_record_their_own_reason() {
        let controller = WarmupController::new();
        controller.client_disconnected();
        assert!(!controller.activity().is_connected());
        assert_eq!(
            controller.cancellation().reason(),
            Some(WarmupCancelReason::Disconnected)
        );
        controller.client_reconnected();
        assert!(controller.activity().is_connected());
        assert!(!controller.is_idle());

        let second = WarmupController::new();
        let lease = second.api_reserved();
        assert_eq!(
            second.cancellation().reason(),
            Some(WarmupCancelReason::ApiReservation)
        );
        drop(lease);
        assert!(!second.is_idle());
    }

    #[test]
    fn memo_publishing_is_bounded_and_keeps_the_first_entry() {
        let memo = SkillHeaderMemo::new();
        let mut first = BTreeMap::new();
        first.insert(
            PathBuf::from("a/SKILL.md"),
            SkillHeader {
                name: "a".to_owned(),
                description: "First.".to_owned(),
                digest: "digest".to_owned(),
            },
        );
        memo.publish(first.clone());
        assert_eq!(memo.len(), 1);
        assert_eq!(memo.get(Path::new("a/SKILL.md")).unwrap().name, "a");
        assert!(memo.get(Path::new("missing/SKILL.md")).is_none());

        let mut replacement = BTreeMap::new();
        replacement.insert(
            PathBuf::from("a/SKILL.md"),
            SkillHeader {
                name: "replacement".to_owned(),
                description: "Second.".to_owned(),
                digest: "other".to_owned(),
            },
        );
        memo.publish(replacement);
        assert_eq!(memo.get(Path::new("a/SKILL.md")).unwrap().name, "a");

        assert_eq!(memo.snapshot().len(), 1);
        memo.clear();
        assert!(memo.is_empty());
    }

    #[test]
    fn dropping_an_active_warmup_cancels_and_joins_its_worker() {
        let home = tempdir().unwrap();
        for index in 0..256 {
            write_skill(
                home.path(),
                "bulk",
                &format!("skill_{index:03}"),
                &format!("Skill {index}."),
            );
        }
        let memo = Arc::new(SkillHeaderMemo::new());
        let warmup = SkillWarmup::new(
            home.path(),
            WarmupConfig::default(),
            WarmupCancellation::new(),
        )
        .with_memo(Arc::clone(&memo));
        let cancellation = warmup.cancellation().clone();
        assert!(warmup.start());
        drop(warmup);

        assert!(cancellation.is_cancelled());
        assert_eq!(
            cancellation.reason(),
            Some(WarmupCancelReason::Shutdown),
            "dropping must cancel the speculative pass"
        );
        assert_eq!(
            Arc::strong_count(&memo),
            1,
            "dropping must join the worker instead of detaching it"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_skill_document_is_rejected_without_reading_its_target() {
        use std::os::unix::fs::symlink;

        let home = tempdir().unwrap();
        let target = home.path().join("outside-document.md");
        fs::write(
            &target,
            "---\nname: outside\ndescription: Reached through a link.\n---\nBody.\n",
        )
        .unwrap();
        let directory = home.path().join("infra").join("linked");
        fs::create_dir_all(&directory).unwrap();
        let link = directory.join("SKILL.md");
        symlink(&target, &link).unwrap();

        assert!(read_skill_header(&link, MAX_WARMUP_FILE_BYTES).is_none());
        let report = prepare_skill_headers(
            home.path(),
            WarmupConfig::default(),
            &WarmupCancellation::new(),
        );
        assert!(report.headers.is_empty());
        assert!(target.exists(), "the link target is never touched");
    }

    #[test]
    fn a_symlinked_directory_is_never_traversed_outside_the_pinned_root() {
        use std::os::unix::fs::symlink;

        let home = tempdir().unwrap();
        let outside = tempdir().unwrap();
        write_skill(outside.path(), "infra", "escaped", "Outside the root.");
        let link = home.path().join("linked-category");
        symlink(outside.path(), &link).unwrap();

        let report = prepare_skill_headers(
            home.path(),
            WarmupConfig::default(),
            &WarmupCancellation::new(),
        );

        assert!(
            report.headers.is_empty(),
            "pinned walk must not traverse a symlinked directory"
        );
        assert_eq!(report.scanned_entries, 1);
        assert_eq!(report.scanned_files, 0);
    }
}
