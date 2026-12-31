//! Multi-root skill registry: discovery, precedence resolution, search, and
//! the full create/patch/remove/install lifecycle for user skills.
//!
//! Discovery walks every configured root with `walkdir`, confines each read
//! with a `PathPolicy` rooted at the containing skill root, and de-duplicates
//! by skill name with `UserHome` winning over `Project` > `Bundled` >
//! `Optional`. All mutating operations are strictly confined to the user's
//! `<HERMES_HOME>/skills` tree and refuse symlinked or traversing paths.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::OsStr;
use std::fs::File;
use std::io::Read;
#[cfg(unix)]
use std::os::fd::OwnedFd;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
#[cfg(test)]
use std::time::Duration;
use std::time::SystemTime;

use hermes_core::{HermesError, HermesHome, HermesResult, ensure_private_dir};
use hermes_security::{PathPolicy, strip_windows_verbatim_drive};
use serde::{Deserialize, Serialize};
use time::OffsetDateTime;
use walkdir::WalkDir;

use crate::error::SkillError;
use crate::external_dirs::ExternalDirsCache;
use crate::frontmatter::{self, ParsedSkill, SkillFrontmatter, SkillOfferGates};
use crate::stat_cache::DeclaredNameStatCache;

/// Canonical filename of a skill document inside its skill directory.
pub(crate) const SKILL_FILE: &str = "SKILL.md";

/// Category directory used when a skill has no explicit category.
pub(crate) const DEFAULT_CATEGORY_DIR: &str = "custom";

/// Prefix for sibling staging directories created during atomic skill installs.
pub(crate) const STAGING_DIR_PREFIX: &str = ".install-staging-";

/// Monotonic counter ensuring unique staging directory names within a process.
pub(crate) static STAGING_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Description budget (chars) per entry in the compact catalog index.
const INDEX_DESC_MAX_CHARS: usize = 110;

/// Discovery and installation traversal limits.
pub(crate) const MAX_SKILL_DISCOVERY_DEPTH: usize = 8;
pub(crate) const MAX_DISCOVERED_SKILLS: usize = 1_024;
pub(crate) const MAX_INSTALL_DEPTH: usize = 8;
pub(crate) const MAX_INSTALL_FILES: usize = 128;
pub(crate) const MAX_INSTALL_ENTRIES: usize = 512;
pub(crate) const MAX_INSTALL_FILE_BYTES: u64 = 256 * 1024;
pub(crate) const MAX_INSTALL_TOTAL_BYTES: u64 = 2 * 1024 * 1024;

/// Minimum share of the remaining discovery budget held back for each later
/// root that exists on disk, so a full earlier root cannot completely starve
/// the roots still to be scanned.
const RESERVED_PER_REMAINING_ROOT: usize = 64;

/// Maximum number of path-scoped stat, digest, and parsed-record entries retained by one registry.
const FILE_CACHE_MAX_ENTRIES: usize = 2_048;

/// Oversized raw files or decoded records are never retained in the cache.
pub(crate) const FILE_CACHE_MAX_DOCUMENT_BYTES: u64 = frontmatter::MAX_SKILL_FILE_BYTES as u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileSignature {
    mount_generation: u64,
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    modified_ns: i128,
    #[cfg(unix)]
    ctime_ns: i128,
    #[cfg(unix)]
    inode: u64,
    #[cfg(unix)]
    device: u64,
}

impl FileSignature {
    fn from_metadata(metadata: &std::fs::Metadata) -> Self {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;

            let nanos = |seconds, subsecond| {
                i128::from(seconds) * i128::from(1_000_000_000_u32) + i128::from(subsecond)
            };
            Self {
                mount_generation: 0,
                len: metadata.len(),
                modified: metadata.modified().ok(),
                modified_ns: nanos(metadata.mtime(), metadata.mtime_nsec()),
                ctime_ns: nanos(metadata.ctime(), metadata.ctime_nsec()),
                inode: metadata.ino(),
                device: metadata.dev(),
            }
        }
        #[cfg(not(unix))]
        Self {
            mount_generation: 0,
            len: metadata.len(),
            modified: metadata.modified().ok(),
        }
    }

    fn with_mount_generation(self, mount_generation: u64) -> Self {
        Self {
            mount_generation,
            ..self
        }
    }

    #[cfg(unix)]
    fn matches_stamp(self, stamp: crate::stat_cache::FileStamp) -> bool {
        self.len == stamp.len
            && self.modified_ns == stamp.modified_ns
            && self.ctime_ns == stamp.changed_ns
            && self.inode == stamp.inode
            && self.device == stamp.device
    }

    #[cfg(not(unix))]
    fn matches_stamp(self, _stamp: crate::stat_cache::FileStamp) -> bool {
        false
    }

    fn updated_at(self) -> OffsetDateTime {
        self.modified
            .map_or_else(OffsetDateTime::now_utc, OffsetDateTime::from)
    }
}

#[derive(Debug)]
struct FileCacheEntry {
    signature: FileSignature,
    record: SkillRecord,
    access_tick: u64,
}

type FileCacheKey = (SkillSource, PathBuf);

#[derive(Debug)]
struct SkillFileCache {
    entries: HashMap<FileCacheKey, FileCacheEntry>,
    lru: BTreeMap<u64, FileCacheKey>,
    access_tick: u64,
    max_entries: usize,
    reuse_enabled: bool,
    generation: u64,
    hits: u64,
    misses: u64,
}

impl SkillFileCache {
    fn new(max_entries: usize) -> Self {
        Self {
            entries: HashMap::new(),
            lru: BTreeMap::new(),
            access_tick: 0,
            max_entries,
            reuse_enabled: cfg!(unix),
            generation: 0,
            hits: 0,
            misses: 0,
        }
    }

    fn lookup(
        &mut self,
        source: SkillSource,
        path: &Path,
        signature: FileSignature,
    ) -> Option<SkillRecord> {
        let key = (source, path.to_path_buf());
        let cached = if self.reuse_enabled {
            self.entries
                .get(&key)
                .filter(|entry| entry.signature == signature)
                .map(|entry| entry.record.clone())
        } else {
            None
        };
        if let Some(record) = cached {
            self.hits = self.hits.saturating_add(1);
            self.touch(&key);
            Some(record)
        } else {
            self.misses = self.misses.saturating_add(1);
            None
        }
    }

    fn publish(
        &mut self,
        source: SkillSource,
        path: &Path,
        signature: FileSignature,
        record: SkillRecord,
        generation: u64,
    ) {
        if !self.reuse_enabled
            || self.generation != generation
            || self.max_entries == 0
            || signature.len > FILE_CACHE_MAX_DOCUMENT_BYTES
            || record_approximate_bytes(&record) > frontmatter::MAX_SKILL_FILE_BYTES
        {
            return;
        }
        let key = (source, path.to_path_buf());
        if !self.entries.contains_key(&key) {
            while self.entries.len() >= self.max_entries {
                let Some((_, oldest)) = self.lru.pop_first() else {
                    break;
                };
                self.entries.remove(&oldest);
            }
        }
        let access_tick = self.entries.get(&key).map_or(0, |entry| entry.access_tick);
        self.entries.insert(
            key.clone(),
            FileCacheEntry {
                signature,
                record,
                access_tick,
            },
        );
        self.touch(&key);
    }

    fn touch(&mut self, key: &FileCacheKey) {
        let Some(old_tick) = self.entries.get(key).map(|entry| entry.access_tick) else {
            return;
        };
        self.lru.remove(&old_tick);
        if self.access_tick == u64::MAX {
            self.rebase_access_ticks();
        }
        self.access_tick = self.access_tick.saturating_add(1);
        let access_tick = self.access_tick;
        if let Some(entry) = self.entries.get_mut(key) {
            entry.access_tick = access_tick;
            self.lru.insert(access_tick, key.clone());
        }
    }

    fn rebase_access_ticks(&mut self) {
        let ordered = std::mem::take(&mut self.lru);
        self.access_tick = 0;
        for (_, key) in ordered {
            self.access_tick = self.access_tick.saturating_add(1);
            let access_tick = self.access_tick;
            if let Some(entry) = self.entries.get_mut(&key) {
                entry.access_tick = access_tick;
                self.lru.insert(access_tick, key);
            }
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
        self.access_tick = 0;
    }
}

/// Where a discovered skill came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkillSource {
    /// The user's profile home (`<HERMES_HOME>/skills`); wins all conflicts.
    UserHome,
    /// Skills shipped with the Hermes distribution.
    Bundled,
    /// Optional add-on roots (e.g. plugin-provided skill packs).
    Optional,
    /// Project-local skill directories; overrides bundled skills.
    Project,
}

impl SkillSource {
    /// De-duplication precedence: `UserHome` > `Project` > `Bundled` > `Optional`.
    #[must_use]
    pub fn precedence(self) -> u8 {
        match self {
            Self::UserHome => 3,
            Self::Project => 2,
            Self::Bundled => 1,
            Self::Optional => 0,
        }
    }
}

/// A discovered skill together with its resolved provenance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillRecord {
    /// Unique skill name (validated slug).
    pub name: String,
    /// Human-readable description from the frontmatter.
    pub description: String,
    /// Optional category from the frontmatter.
    pub category: Option<String>,
    /// Free-form tags from the frontmatter.
    pub tags: Vec<String>,
    /// Invocation trigger phrases from the frontmatter.
    pub triggers: Vec<String>,
    /// Root this skill was discovered in.
    pub source: SkillSource,
    /// Path of the backing `SKILL.md`.
    pub path: PathBuf,
    /// SHA-256 hex digest of the raw `SKILL.md` bytes.
    pub content_sha256: String,
    /// Last modification timestamp of the backing file (UTC).
    #[serde(with = "time::serde::rfc3339")]
    pub updated_at: OffsetDateTime,
}

/// Outcome of loading one skill for a session or tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SkillLoadOutcome {
    /// The skill exists and is not revoked; its document is available.
    Found {
        /// Discovered record.
        record: SkillRecord,
        /// Full `SKILL.md` body.
        body: String,
    },
    /// The skill exists but a revocation entry names it, so it must not load.
    Revoked {
        /// Discovered record, so a caller can name the skill and its folder.
        record: SkillRecord,
        /// The user-facing refusal, carrying the reason, the action and the
        /// removal hint.
        notice: String,
    },
    /// No skill has this name.
    Missing,
}

/// One turn's skill directory walk.
///
/// The catalog records and the revocation notices are projected from the same
/// listing, so a turn start does not walk every skills root once per surface.
/// The snapshot ends with the turn; a later turn walks again and notices a
/// changed or newly revoked skill.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SkillScanSnapshot {
    records: Vec<SkillRecord>,
    revoked_notices: BTreeMap<PathBuf, String>,
}

impl SkillScanSnapshot {
    /// Discovered, loadable skill records in deterministic name order.
    #[must_use]
    pub fn records(&self) -> &[SkillRecord] {
        &self.records
    }

    /// Revoked install folders and the notice each one shows.
    #[must_use]
    pub fn revoked_notices(&self) -> &BTreeMap<PathBuf, String> {
        &self.revoked_notices
    }

    /// Render this snapshot's compact catalog index.
    #[must_use]
    pub fn render_catalog_index(&self, max_items: usize) -> String {
        render_catalog_entries(self.records(), max_items)
    }
}

/// Files and linked directories recorded by one discovery walk.
#[derive(Debug, Default)]
struct SkillWalk {
    skill_files: BTreeSet<PathBuf>,
    linked_dirs: BTreeSet<PathBuf>,
    /// Whether a load or walk limit stopped the listing before every entry.
    truncated: bool,
}

impl SkillRecord {
    /// Serialize this record to a pretty JSON document for inspection or export.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] if serialization fails.
    pub fn to_json(&self) -> HermesResult<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}

/// Multi-root skill registry and lifecycle manager.
///
/// The registry treats the user home skills directory as the only writable
/// root; every other root is read-only discovery input.
#[derive(Debug, Clone)]
pub struct SkillManager {
    /// Discovery roots in resolution order (user home first).
    roots: Vec<(SkillSource, PathBuf)>,
    /// The user's writable skills directory.
    home_skills_dir: PathBuf,
    /// Profile config file whose `skills.external_dirs` is resolved per scan.
    config_file: PathBuf,
    /// Profile home used to anchor relative external directory entries.
    hermes_home: PathBuf,
    /// Parse-only cache for external skill directories.
    external_dirs: Arc<ExternalDirsCache>,
    /// Stat-keyed parsed records shared by registry clones.
    file_cache: Arc<Mutex<SkillFileCache>>,
    /// Bounded declared-name stat cache shared by registry clones.
    declared_names: Arc<DeclaredNameStatCache>,
    /// Serializes create, install, and remove across registry clones.
    write_lock: Arc<Mutex<()>>,
}

impl SkillManager {
    /// Construct a registry over the user home plus additional read-only roots.
    #[must_use]
    pub fn new(home: &HermesHome, extra_roots: Vec<(SkillSource, PathBuf)>) -> Self {
        Self::with_declared_name_cache(home, extra_roots, Arc::new(DeclaredNameStatCache::new()))
    }

    /// Construct a registry with an injected declared-name stat cache.
    ///
    /// The same cache supplies the mount generation and settled-stamp trust
    /// decision for the parsed-record cache. Embedders can inject deterministic
    /// clock, filesystem resolver, and mount-watch implementations through
    /// [`DeclaredNameStatCache::with_components`].
    #[must_use]
    pub fn with_declared_name_cache(
        home: &HermesHome,
        extra_roots: Vec<(SkillSource, PathBuf)>,
        declared_names: Arc<DeclaredNameStatCache>,
    ) -> Self {
        let home_skills_dir = home.skills_dir();
        let mut roots = Vec::with_capacity(extra_roots.len().saturating_add(1));
        roots.push((SkillSource::UserHome, home_skills_dir.clone()));
        roots.extend(extra_roots);
        Self {
            roots,
            home_skills_dir,
            config_file: home.config_file(),
            hermes_home: home.root().to_path_buf(),
            external_dirs: Arc::new(ExternalDirsCache::default()),
            file_cache: Arc::new(Mutex::new(SkillFileCache::new(FILE_CACHE_MAX_ENTRIES))),
            declared_names,
            write_lock: Arc::new(Mutex::new(())),
        }
    }

    /// Clear cached skill records and declared names across clones.
    ///
    /// Both caches advance their generation so reads started before this
    /// reload cannot publish stale entries afterward.
    pub fn reload(&self) {
        let mut cache = self.cache_lock();
        cache.clear();
        cache.generation = cache.generation.wrapping_add(1);
        drop(cache);
        self.declared_names.clear();
    }

    /// Discovery roots for this call, including freshly resolved external dirs.
    ///
    /// Only the config parse is cached; `canonicalize` and `is_dir` run here on
    /// every call so a retargeted `external_dirs` symlink is seen by a running
    /// gateway without a restart.
    fn discovery_roots(&self) -> Vec<(SkillSource, PathBuf)> {
        let mut roots = self.roots.clone();
        let external =
            self.external_dirs
                .resolve(&self.config_file, &self.hermes_home, &self.home_skills_dir);
        for directory in external {
            if roots
                .iter()
                .any(|(_, root)| effective_root(root) == directory)
            {
                continue;
            }
            roots.push((SkillSource::Optional, directory));
        }
        roots
    }

    /// Bounded declared-name cache shared by registry clones.
    ///
    /// A warm-up or embedder may share this cache to avoid repeating the
    /// frontmatter read for an unchanged settled document. Clearing it through
    /// [`SkillManager::reload`] fences any lookup already in flight.
    #[must_use]
    pub fn declared_name_cache(&self) -> &Arc<DeclaredNameStatCache> {
        &self.declared_names
    }

    fn cache_lock(&self) -> MutexGuard<'_, SkillFileCache> {
        match self.file_cache.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                let mut cache = poisoned.into_inner();
                cache.clear();
                self.file_cache.clear_poison();
                cache
            }
        }
    }

    /// Serialize create, install, remove, and rollback across registry clones.
    pub(crate) fn write_lock(&self) -> MutexGuard<'_, ()> {
        self.write_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(crate) fn cached_record_from_file(
        &self,
        source: SkillSource,
        path: &Path,
        file: &File,
    ) -> HermesResult<SkillRecord> {
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(HermesError::Security(format!(
                "refusing to read non-regular skill file: {}",
                path.display()
            )));
        }
        self.cached_record_with_verifier(
            source,
            path,
            &metadata,
            || {
                read_bounded_utf8_file_with_metadata(
                    file,
                    &metadata,
                    path,
                    FILE_CACHE_MAX_DOCUMENT_BYTES,
                )
            },
            || {
                file.metadata()
                    .ok()
                    .map(|current| FileSignature::from_metadata(&current))
            },
        )
    }

    #[cfg(test)]
    fn cached_record_with_reader<F>(
        &self,
        source: SkillSource,
        path: &Path,
        metadata: &std::fs::Metadata,
        read: F,
    ) -> HermesResult<SkillRecord>
    where
        F: FnOnce() -> HermesResult<String>,
    {
        self.cached_record_with_verifier(source, path, metadata, read, || {
            File::open(path)
                .and_then(|file| file.metadata())
                .ok()
                .map(|current| FileSignature::from_metadata(&current))
        })
    }

    fn cached_record_with_verifier<F, V>(
        &self,
        source: SkillSource,
        path: &Path,
        metadata: &std::fs::Metadata,
        read: F,
        post_signature: V,
    ) -> HermesResult<SkillRecord>
    where
        F: FnOnce() -> HermesResult<String>,
        V: FnOnce() -> Option<FileSignature>,
    {
        let signature = FileSignature::from_metadata(metadata);
        let stamp = self
            .declared_names
            .settled_stamp(path)
            .filter(|stamp| signature.matches_stamp(*stamp));
        let (cached, generation) = {
            let mut cache = self.cache_lock();
            let cached = if let Some(stamp) = stamp {
                cache.lookup(
                    source,
                    path,
                    signature.with_mount_generation(stamp.mount_generation),
                )
            } else {
                cache.clear();
                cache.misses = cache.misses.saturating_add(1);
                None
            };
            (cached, cache.generation)
        };
        if let Some(record) = cached {
            return Ok(record);
        }

        let raw = read()?;
        frontmatter::validate_ingested_document(&raw)?;
        let parsed = frontmatter::parse_frontmatter_metadata(&raw)?;
        frontmatter::validate(&parsed.frontmatter)?;
        frontmatter::validate_ingested_frontmatter(&parsed.frontmatter)?;
        let record = record_from_parsed_at(source, path.to_path_buf(), &parsed, signature);
        let unchanged_after_read = post_signature().is_some_and(|current| current == signature);
        let cache_signature =
            if signature.len <= FILE_CACHE_MAX_DOCUMENT_BYTES && unchanged_after_read {
                self.declared_names
                    .settled_stamp(path)
                    .filter(|current| Some(*current) == stamp && signature.matches_stamp(*current))
                    .map(|current| signature.with_mount_generation(current.mount_generation))
            } else {
                None
            };
        if let Some(cache_signature) = cache_signature {
            self.cache_lock()
                .publish(source, path, cache_signature, record.clone(), generation);
        }
        Ok(record)
    }

    #[cfg(test)]
    fn configure_file_cache(&self, max_entries: usize) {
        self.cache_lock().max_entries = max_entries;
    }

    #[cfg(test)]
    fn file_cache_stats(&self) -> (usize, u64, u64) {
        let cache = self.cache_lock();
        (cache.entries.len(), cache.hits, cache.misses)
    }

    /// Return `(entries, hits, misses)` for integration-test cache assertions.
    #[doc(hidden)]
    #[must_use]
    pub fn file_cache_stats_for_tests(&self) -> (usize, u64, u64) {
        let cache = self.cache_lock();
        (cache.entries.len(), cache.hits, cache.misses)
    }

    /// Walk one existing root in deterministic entry order.
    ///
    /// Returns whether the walk stopped at a bounded limit while more
    /// candidates may remain, so the caller can retry the root after the
    /// other roots have had their fair share. The raw directory-entry walk is
    /// always bounded by `walk_limit`, so a hostile directory cannot cause
    /// unbounded I/O regardless of how many files it contains.
    fn walk_skill_root<F>(
        &self,
        source: SkillSource,
        root: &Path,
        candidate_limit: usize,
        attempt_limit: usize,
        walk_limit: usize,
        recorded: &mut SkillWalk,
        mut visit: F,
    ) -> HermesResult<bool>
    where
        F: FnMut(SkillRecord) -> bool,
    {
        let eff_root = effective_root(root);
        if !eff_root.is_dir() {
            tracing::debug!(root = %eff_root.display(), source = ?source, "skill root missing; skipping");
            return Ok(false);
        }
        tracing::trace!(root = %eff_root.display(), "scanning skill root");
        let policy = PathPolicy::new(&eff_root)?;
        let entries = WalkDir::new(&eff_root)
            .follow_links(false)
            .max_depth(MAX_SKILL_DISCOVERY_DEPTH + 1)
            .sort_by_file_name()
            .into_iter()
            .filter_entry(|entry| {
                entry.depth() == 0
                    || !entry.file_type().is_dir()
                    || !entry
                        .file_name()
                        .as_encoded_bytes()
                        .starts_with(STAGING_DIR_PREFIX.as_bytes())
            });
        let mut root_walked = 0_usize;
        let mut root_attempts = 0_usize;
        let mut root_candidates = 0_usize;
        let mut truncated = false;
        for entry in entries {
            root_walked = root_walked.saturating_add(1);
            if root_walked > walk_limit {
                tracing::warn!(
                    limit = walk_limit,
                    root = %eff_root.display(),
                    "skill discovery per-root directory walk budget reached"
                );
                truncated = true;
                break;
            }
            let entry = match entry {
                Ok(entry) => entry,
                Err(err) => {
                    tracing::warn!(error = %err, "skipping unreadable entry during skill discovery");
                    continue;
                }
            };
            let path = entry.path();
            if entry.file_type().is_symlink() {
                if std::fs::metadata(path).is_ok_and(|metadata| metadata.is_dir()) {
                    recorded.linked_dirs.insert(path.to_path_buf());
                }
                continue;
            }
            if !entry.file_type().is_file() || entry.file_name() != OsStr::new(SKILL_FILE) {
                continue;
            }
            recorded.skill_files.insert(path.to_path_buf());
            root_attempts = root_attempts.saturating_add(1);
            if root_attempts > attempt_limit {
                tracing::warn!(
                    limit = attempt_limit,
                    root = %eff_root.display(),
                    "skill discovery per-root candidate attempt limit reached"
                );
                truncated = true;
                break;
            }
            if root_candidates >= candidate_limit {
                tracing::warn!(
                    limit = candidate_limit,
                    root = %eff_root.display(),
                    "skill discovery per-root limit reached"
                );
                truncated = true;
                break;
            }
            let file = match policy.open_read(path) {
                Ok(file) => file,
                Err(err) => {
                    tracing::warn!(path = %path.display(), error = %err, "refusing unconfined skill read");
                    continue;
                }
            };
            let record = match self.cached_record_from_file(source, path, &file) {
                Ok(record) => record,
                Err(err) => {
                    tracing::warn!(path = %path.display(), error = %err, "skipping unreadable or malformed skill document");
                    continue;
                }
            };
            root_candidates = root_candidates.saturating_add(1);
            if !visit(record) {
                truncated = true;
                break;
            }
        }
        Ok(truncated)
    }

    /// Discover all skills across the configured roots.
    ///
    /// Skills are de-duplicated by name with `UserHome` winning over
    /// `Project`, which in turn wins over `Bundled` and then `Optional`
    /// (equal-precedence ties pick the shallower path, then the
    /// lexicographically smallest path, so the result never depends on
    /// filesystem iteration order), and the result is sorted deterministically
    /// by name. Malformed or rejected `SKILL.md` documents
    /// are skipped with a warning instead of failing the whole scan.
    ///
    /// Discovery runs in two deterministic phases. The first walk of each
    /// existing root is capped by a fair slice that keeps
    /// `RESERVED_PER_REMAINING_ROOT` slots for every later existing root, so
    /// no untrusted root can exhaust `MAX_DISCOVERED_SKILLS` before the
    /// remaining roots are scanned. If any root was truncated by that slice
    /// while budget is still available, a second bounded walk of those roots
    /// redistributes the unused slots. Empty or missing roots therefore waste
    /// no capacity, and duplicate names do not consume the unique-skill budget
    /// because only de-duplicated names count against it.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] if the scan cannot be completed.
    pub fn discover(&self) -> HermesResult<Vec<SkillRecord>> {
        self.discover_view(false)
    }

    /// Capture one turn-start walk for both the catalog and revocation notices.
    ///
    /// Neither surface reuses another turn's listing: a changed, removed, or
    /// newly revoked skill is seen by the next call.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] if discovery cannot complete.
    pub fn scan_for_turn(&self) -> HermesResult<SkillScanSnapshot> {
        let (records, walk) = self.discover_view_with_walk(false)?;
        let revoked_notices = self.revoked_notices_for_walk(&walk);
        Ok(SkillScanSnapshot {
            records,
            revoked_notices,
        })
    }

    fn revoked_notices_for_walk(&self, walk: &SkillWalk) -> BTreeMap<PathBuf, String> {
        let revocations = self.installed_revocations();
        if walk.truncated {
            // The bounded turn listing may have stopped before a revoked
            // install. Reuse the full notice walk so no revocation is missed.
            return revocations.notices();
        }
        revocations.notices_for_walk(
            &walk.skill_files.iter().cloned().collect::<Vec<_>>(),
            &walk.linked_dirs.iter().cloned().collect::<Vec<_>>(),
        )
    }

    pub(crate) fn discover_configuration_records(&self) -> HermesResult<Vec<SkillRecord>> {
        self.discover_view(true)
    }

    fn discover_view(&self, configuration: bool) -> HermesResult<Vec<SkillRecord>> {
        self.discover_view_with_walk(configuration)
            .map(|(records, _walk)| records)
    }

    fn discover_view_with_walk(
        &self,
        configuration: bool,
    ) -> HermesResult<(Vec<SkillRecord>, SkillWalk)> {
        // Load discovery drops a revoked install before names are resolved so
        // it cannot shadow another skill. Configuration discovery keeps the row
        // for its notice and deduplicates only by load name plus real folder.
        let revocations = self.installed_revocations();
        let mut recorded = SkillWalk::default();
        let mut best: BTreeMap<(String, String), SkillRecord> = BTreeMap::new();
        // Only roots that exist on disk participate in the budget, so a tail
        // of configured-but-missing roots cannot dilute the shares of the
        // roots that are actually scanned.
        let roots = self.discovery_roots();
        let root_exists: Vec<bool> = roots
            .iter()
            .map(|(_, root)| effective_root(root).is_dir())
            .collect();
        let mut truncated = vec![false; roots.len()];
        for (root_index, (source, root)) in roots.iter().enumerate() {
            if best.len() >= MAX_DISCOVERED_SKILLS {
                recorded.truncated |= root_exists.iter().skip(root_index).any(|exists| *exists);
                break;
            }
            let later_existing_roots = root_exists
                .iter()
                .skip(root_index + 1)
                .filter(|exists| **exists)
                .count();
            let remaining_budget = MAX_DISCOVERED_SKILLS.saturating_sub(best.len());
            // Hold back a bounded minimum for every later root that exists,
            // leaving at least one slot for the current root. An earlier root
            // can never fully starve the roots still to be scanned, and any
            // slots reserved for empty roots are reclaimed by the second pass
            // rather than lost.
            let reserved = later_existing_roots
                .saturating_mul(RESERVED_PER_REMAINING_ROOT)
                .min(remaining_budget.saturating_sub(1));
            let candidate_limit = remaining_budget.saturating_sub(reserved).max(1);
            let attempt_limit = candidate_limit.saturating_mul(2).max(64);
            let walk_limit = attempt_limit.saturating_mul(16);
            truncated[root_index] = self.walk_skill_root(
                *source,
                root,
                candidate_limit,
                attempt_limit,
                walk_limit,
                &mut recorded,
                |record| {
                    if !configuration && record_is_revoked(&revocations, &record) {
                        return true;
                    }
                    insert_discovered_record(&mut best, record, configuration);
                    best.len() < MAX_DISCOVERED_SKILLS
                },
            )?;
            recorded.truncated |= truncated[root_index];
        }
        if best.len() < MAX_DISCOVERED_SKILLS {
            for (root_index, (source, root)) in roots.iter().enumerate() {
                if !root_exists[root_index] || !truncated[root_index] {
                    continue;
                }
                if best.len() >= MAX_DISCOVERED_SKILLS {
                    recorded.truncated = true;
                    break;
                }
                let attempt_limit = MAX_DISCOVERED_SKILLS.saturating_mul(2).max(64);
                let walk_limit = attempt_limit.saturating_mul(16);
                recorded.truncated |= self.walk_skill_root(
                    *source,
                    root,
                    MAX_DISCOVERED_SKILLS,
                    attempt_limit,
                    walk_limit,
                    &mut recorded,
                    |record| {
                        if !configuration && record_is_revoked(&revocations, &record) {
                            return true;
                        }
                        let is_new = !best.contains_key(&discovery_key(&record, configuration));
                        if is_new && best.len() >= MAX_DISCOVERED_SKILLS {
                            return false;
                        }
                        insert_discovered_record(&mut best, record, configuration);
                        best.len() < MAX_DISCOVERED_SKILLS
                    },
                )?;
            }
        }
        if configuration {
            for record in self.discover_project_linked_user_records()? {
                insert_discovered_record(&mut best, record, true);
            }
        }
        let count = best.len();
        tracing::debug!(count, configuration, "skill discovery complete");
        Ok((best.into_values().collect(), recorded))
    }

    fn discover_project_linked_user_records(&self) -> HermesResult<Vec<SkillRecord>> {
        let managed_root = effective_root(&self.home_skills_dir);
        if !managed_root.is_dir() {
            return Ok(Vec::new());
        }
        let policy = PathPolicy::new(&managed_root)?;
        let mut linked_roots = vec![(SkillSource::UserHome, managed_root.clone())];
        linked_roots.extend(
            self.discovery_roots()
                .iter()
                .filter(|(source, _)| *source == SkillSource::Project)
                .map(|(_, root)| (SkillSource::Project, effective_root(root))),
        );
        let mut records = Vec::new();
        for (linked_source, linked_root) in linked_roots {
            if !linked_root.is_dir() {
                continue;
            }
            let mut visited = 0_usize;
            for entry in WalkDir::new(&linked_root)
                .follow_links(false)
                .max_depth(MAX_SKILL_DISCOVERY_DEPTH)
                .sort_by_file_name()
            {
                visited = visited.saturating_add(1);
                if visited > MAX_DISCOVERED_SKILLS.saturating_mul(16) {
                    break;
                }
                let Ok(entry) = entry else {
                    continue;
                };
                if !entry.file_type().is_symlink()
                    || !std::fs::metadata(entry.path()).is_ok_and(|meta| meta.is_dir())
                {
                    continue;
                }
                let Ok(target) = std::fs::canonicalize(entry.path()) else {
                    continue;
                };
                let target = strip_windows_verbatim_drive(&target);
                if target == managed_root || !target.starts_with(&managed_root) {
                    continue;
                }
                let target_file = target.join(SKILL_FILE);
                let Ok(file) = policy.open_read(&target_file) else {
                    continue;
                };
                let alias_file = entry.path().join(SKILL_FILE);
                match self.cached_record_from_file(linked_source, &alias_file, &file) {
                    Ok(record) => {
                        if records.len() < MAX_DISCOVERED_SKILLS {
                            records.push(record);
                        }
                    }
                    Err(error) => {
                        tracing::debug!(error = %error, "skipping malformed linked user skill");
                    }
                }
            }
        }
        Ok(records)
    }

    /// The writable user skills directory.
    #[must_use]
    pub fn skills_root(&self) -> &Path {
        &self.home_skills_dir
    }

    /// Discover skills while omitting names from a possibly-`null` disabled list.
    ///
    /// A `None` list is treated identically to an empty list. Revoked skills
    /// are already dropped by discovery, so they are not scanned again here.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] if discovery fails.
    pub fn discover_with_disabled(
        &self,
        disabled: Option<&[String]>,
    ) -> HermesResult<Vec<SkillRecord>> {
        let mut records = self.discover()?;
        records.retain(|record| {
            !crate::catalog::name_is_disabled(disabled, &record.name, record.category.as_deref())
        });
        Ok(records)
    }

    /// Resolve one skill without parsing every other document's frontmatter
    /// when a directory name already identifies it.
    ///
    /// Directory spellings (`<leaf>`, `<parent>/<leaf>`, and root-relative
    /// paths) are matched first, honouring root precedence and the same
    /// shallowest-then-lexical tie-break as full discovery. Only when no
    /// directory matches does a fresh tree walk
    /// resolve a declared display name. No directory listing from an earlier
    /// pass is reused, so an edit, rename, or category change landing in the
    /// middle of a lookup is seen by the next walk.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] when a candidate directory cannot be walked.
    pub fn find(&self, name: &str) -> HermesResult<Option<SkillRecord>> {
        if let Some(record) = self.find_directory_skill(name)? {
            return Ok(Some(record));
        }
        self.find_declared_skill(name)
    }

    /// Compatibility spelling for callers that name the upstream lookup.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] when lookup cannot be completed.
    pub fn find_skill(&self, name: &str) -> HermesResult<Option<SkillRecord>> {
        self.find(name)
    }

    /// The profile home this registry reads, when its writable skills
    /// directory sits under one.
    #[must_use]
    pub fn home_root(&self) -> Option<&Path> {
        self.home_skills_dir.parent()
    }

    /// The revocation view over this registry's skills tree.
    ///
    /// A tree that sits under no profile home is still judged by the shipped
    /// list: the view is never skipped for want of a home.
    pub(crate) fn installed_revocations(&self) -> crate::revoked::InstalledRevocations {
        match self.home_root() {
            Some(home) => crate::revoked::InstalledRevocations::new(home),
            None => crate::revoked::InstalledRevocations::without_home(&self.home_skills_dir),
        }
    }

    /// Why `record` must not load, else [`None`]. A hub install is matched
    /// through the lock file that owns its tree; any skill, a hand-copied one
    /// included, also matches by the hash of its files.
    #[must_use]
    pub fn revocation_notice(&self, record: &SkillRecord) -> Option<String> {
        record_revocation_notice(&self.installed_revocations(), record)
    }

    /// Why a skill currently named `name` must not load, else [`None`].
    ///
    /// Used by previews: a staged write against a revoked skill shows the
    /// revocation reason instead of a diff that would never apply.
    #[must_use]
    pub fn revocation_notice_for_name(&self, name: &str) -> Option<String> {
        let record = self.find(name).ok().flatten()?;
        self.revocation_notice(&record)
    }

    /// Drop revoked skills from discovered records, including a hand copy
    /// listed by content hash.
    #[must_use]
    pub fn filter_revoked(&self, records: Vec<SkillRecord>) -> Vec<SkillRecord> {
        let revocations = self.installed_revocations();
        records
            .into_iter()
            .filter(|record| record_revocation_notice(&revocations, record).is_none())
            .collect()
    }

    /// Load one skill unless a possibly-`null` disabled list excludes it.
    ///
    /// The outcome distinguishes a revoked skill from a missing one so a
    /// caller can surface the reason, the action and the removal hint.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] if the read is refused or fails.
    pub fn load_with_disabled(
        &self,
        name: &str,
        disabled: Option<&[String]>,
    ) -> HermesResult<SkillLoadOutcome> {
        let leaf = name.rsplit('/').next().unwrap_or(name);
        let record = match self.find(name)? {
            Some(record) => Some(record),
            None if leaf != name => self.find(leaf)?,
            None => None,
        };
        let Some(record) = record else {
            return Ok(SkillLoadOutcome::Missing);
        };
        if crate::catalog::name_is_disabled(disabled, &record.name, record.category.as_deref()) {
            return Ok(SkillLoadOutcome::Missing);
        }
        if let Some(notice) = self.revocation_notice(&record) {
            return Ok(SkillLoadOutcome::Revoked { record, notice });
        }
        let (record, body) = self.load_skill_from_record(&record.name, &record)?;
        Ok(SkillLoadOutcome::Found { record, body })
    }

    /// Load a skill by name or directory spelling.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] if the read is refused or fails.
    pub fn load(&self, name: &str) -> HermesResult<SkillLoadOutcome> {
        self.load_with_disabled(name, None)
    }

    /// Fetch a skill by name unless a possibly-`null` disabled list excludes
    /// it. A revoked skill is refused with the revocation reason.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] if the read is refused or fails, including
    /// the security refusal of a revoked skill.
    pub fn get_with_disabled(
        &self,
        name: &str,
        disabled: Option<&[String]>,
    ) -> HermesResult<Option<(SkillRecord, String)>> {
        match self.load_with_disabled(name, disabled)? {
            SkillLoadOutcome::Found { record, body } => Ok(Some((record, body))),
            SkillLoadOutcome::Revoked { notice, .. } => Err(HermesError::Security(notice)),
            SkillLoadOutcome::Missing => Ok(None),
        }
    }

    /// Fetch a skill by exact name or directory spelling, returning its
    /// metadata and full body. A revoked skill is refused with the reason.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] if the read is refused or fails, including
    /// the security refusal of a revoked skill.
    pub fn get(&self, name: &str) -> HermesResult<Option<(SkillRecord, String)>> {
        self.get_with_disabled(name, None)
    }

    /// Directory-first lookup: walk entries without reading any frontmatter
    /// until a directory spelling matches.
    fn find_directory_skill(&self, name: &str) -> HermesResult<Option<SkillRecord>> {
        let qualified = match name.split_once('/') {
            Some((category, leaf)) if !category.is_empty() && !leaf.is_empty() => {
                Some((category, leaf))
            }
            _ => None,
        };
        let mut best: Option<SkillRecord> = None;
        let roots = self.discovery_roots();
        for (source, root) in &roots {
            let effective = effective_root(root);
            if !effective.is_dir() {
                continue;
            }
            let policy = PathPolicy::new(&effective)?;
            let walk = WalkDir::new(&effective)
                .follow_links(false)
                .max_depth(MAX_SKILL_DISCOVERY_DEPTH + 1)
                .sort_by_file_name()
                .into_iter()
                .filter_entry(|entry| {
                    entry.depth() == 0
                        || !entry.file_type().is_dir()
                        || !entry
                            .file_name()
                            .as_encoded_bytes()
                            .starts_with(STAGING_DIR_PREFIX.as_bytes())
                });
            let mut walked = 0_usize;
            let mut candidates = 0_usize;
            for entry in walk {
                walked = walked.saturating_add(1);
                if walked > MAX_DISCOVERED_SKILLS.saturating_mul(16) {
                    tracing::warn!(
                        root = %effective.display(),
                        "directory-first skill lookup reached its walk budget"
                    );
                    break;
                }
                let Ok(entry) = entry else {
                    continue;
                };
                if !entry.file_type().is_file() || entry.file_name() != OsStr::new(SKILL_FILE) {
                    continue;
                }
                let Some(directory) = entry.path().parent() else {
                    continue;
                };
                let matched = match qualified {
                    Some((category, leaf)) => {
                        let adjacent = directory
                            .file_name()
                            .is_some_and(|value| value == OsStr::new(leaf))
                            && directory
                                .parent()
                                .and_then(Path::file_name)
                                .is_some_and(|value| value == OsStr::new(category));
                        let root_relative = directory.strip_prefix(&effective).is_ok_and(|path| {
                            path.components()
                                .map(|part| part.as_os_str().to_string_lossy())
                                .collect::<Vec<_>>()
                                .join("/")
                                == name
                        });
                        adjacent || root_relative
                    }
                    None => directory
                        .file_name()
                        .is_some_and(|value| value == OsStr::new(name)),
                };
                if !matched {
                    continue;
                }
                candidates = candidates.saturating_add(1);
                if candidates > MAX_DISCOVERED_SKILLS {
                    break;
                }
                let file = match policy.open_read(entry.path()) {
                    Ok(file) => file,
                    Err(error) => {
                        tracing::debug!(
                            path = %entry.path().display(),
                            error = %error,
                            "refusing unconfined directory-first skill read"
                        );
                        continue;
                    }
                };
                let record = match self.cached_record_from_file(*source, entry.path(), &file) {
                    Ok(record) => record,
                    Err(error) => {
                        tracing::debug!(
                            path = %entry.path().display(),
                            error = %error,
                            "skipping malformed directory-first skill candidate"
                        );
                        continue;
                    }
                };
                let replace = best
                    .as_ref()
                    .is_none_or(|current| discovered_record_outranks(&record, current));
                if replace {
                    best = Some(record);
                }
            }
        }
        Ok(best)
    }

    /// Resolve a display name across roots, prefiltering every document
    /// through the shared declared-name stat cache.
    ///
    /// A settled, unchanged document on a trusted local POSIX filesystem
    /// answers from one stat instead of a read and YAML parse. Every other
    /// document is read fresh. Root precedence and equal-precedence
    /// shallowest-then-lexical path ties match full discovery.
    fn find_declared_skill(&self, name: &str) -> HermesResult<Option<SkillRecord>> {
        let revocations = self.installed_revocations();
        let mut best: Option<SkillRecord> = None;
        let roots = self.discovery_roots();
        for (source, root) in &roots {
            let effective = effective_root(root);
            if !effective.is_dir() {
                continue;
            }
            let policy = PathPolicy::new(&effective)?;
            let walk = WalkDir::new(&effective)
                .follow_links(false)
                .max_depth(MAX_SKILL_DISCOVERY_DEPTH + 1)
                .sort_by_file_name()
                .into_iter()
                .filter_entry(|entry| {
                    entry.depth() == 0
                        || !entry.file_type().is_dir()
                        || !entry
                            .file_name()
                            .as_encoded_bytes()
                            .starts_with(STAGING_DIR_PREFIX.as_bytes())
                });
            let mut walked = 0_usize;
            let mut candidates = 0_usize;
            for entry in walk {
                walked = walked.saturating_add(1);
                if walked > MAX_DISCOVERED_SKILLS.saturating_mul(32) {
                    tracing::warn!(
                        root = %effective.display(),
                        "declared-name skill lookup reached its walk budget"
                    );
                    break;
                }
                let Ok(entry) = entry else {
                    continue;
                };
                if !entry.file_type().is_file() || entry.file_name() != OsStr::new(SKILL_FILE) {
                    continue;
                }
                let declared = self.declared_names.lookup_name(
                    entry.path(),
                    Some(name),
                    |candidate_path| read_declared_name_candidate(&policy, candidate_path),
                    declared_name_from_text,
                );
                if declared.as_deref() != Some(name) {
                    continue;
                }
                candidates = candidates.saturating_add(1);
                if candidates > MAX_DISCOVERED_SKILLS {
                    break;
                }
                let file = match policy.open_read(entry.path()) {
                    Ok(file) => file,
                    Err(error) => {
                        tracing::debug!(
                            path = %entry.path().display(),
                            error = %error,
                            "refusing unconfined declared-name skill read"
                        );
                        continue;
                    }
                };
                let record = match self.cached_record_from_file(*source, entry.path(), &file) {
                    Ok(record) => record,
                    Err(error) => {
                        tracing::debug!(
                            path = %entry.path().display(),
                            error = %error,
                            "skipping malformed declared-name skill candidate"
                        );
                        continue;
                    }
                };
                if record.name != name {
                    continue;
                }
                if record_is_revoked(&revocations, &record) {
                    continue;
                }
                let replace = best
                    .as_ref()
                    .is_none_or(|current| discovered_record_outranks(&record, current));
                if replace {
                    best = Some(record);
                }
            }
        }
        Ok(best)
    }

    fn load_skill_from_record(
        &self,
        expected_name: &str,
        record: &SkillRecord,
    ) -> HermesResult<(SkillRecord, String)> {
        let (raw, signature) = self.read_raw_with_signature(record)?;
        frontmatter::validate_ingested_document(&raw)?;
        let parsed = frontmatter::parse_skill_markdown(&raw)?;
        frontmatter::validate(&parsed.frontmatter)?;
        frontmatter::validate_ingested_frontmatter(&parsed.frontmatter)?;
        if parsed.frontmatter.name != expected_name {
            return Err(HermesError::Validation(format!(
                "skill file '{}' declared name '{}' instead of expected '{expected_name}'",
                record.path.display(),
                parsed.frontmatter.name
            )));
        }
        let fresh_record =
            record_from_parsed_at(record.source, record.path.clone(), &parsed, signature);
        Ok((fresh_record, parsed.body))
    }

    /// Case-insensitive relevance search over name, description, tags,
    /// triggers, and category.
    ///
    /// Results are ranked by relevance score (exact name > name prefix > name
    /// substring > tag > trigger > category > description) with ties broken by
    /// name so the ordering is deterministic. An empty query returns all
    /// skills in name order. Revoked skills are already dropped by discovery.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] if discovery fails.
    pub fn search(&self, query: &str) -> HermesResult<Vec<SkillRecord>> {
        let records = self.discover()?;
        let needle = query.trim().to_lowercase();
        if needle.is_empty() {
            return Ok(records);
        }
        let mut scored: Vec<(u32, SkillRecord)> = records
            .into_iter()
            .filter_map(|record| {
                let score = relevance(&record, &needle);
                (score > 0).then_some((score, record))
            })
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.name.cmp(&b.1.name)));
        Ok(scored.into_iter().map(|(_, record)| record).collect())
    }

    /// Create a new user skill under `<home_skills_dir>/<category_or_custom>/<name>/`.
    ///
    /// Refuses to overwrite an existing user skill with the same name.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] on validation failure, conflict, or refusal.
    pub fn create(&self, fm: &SkillFrontmatter, body: &str) -> HermesResult<SkillRecord> {
        let _write_guard = self.write_lock();
        self.create_locked(fm, body)
    }

    pub(crate) fn create_locked(
        &self,
        fm: &SkillFrontmatter,
        body: &str,
    ) -> HermesResult<SkillRecord> {
        let rendered = frontmatter::render_skill_markdown(fm, body)?;
        frontmatter::validate_ingested_document(&rendered)?;
        let parsed = frontmatter::parse_skill_markdown(&rendered)?;
        frontmatter::validate_ingested_frontmatter(&parsed.frontmatter)?;
        let category = category_dir_name(fm)?;
        let record_target = self
            .home_skills_dir
            .join(&category)
            .join(&fm.name)
            .join(SKILL_FILE);
        {
            ensure_private_dir(&self.home_skills_dir)?;
            let home_root = effective_root(&self.home_skills_dir);
            let target = home_root.join(&category).join(&fm.name).join(SKILL_FILE);
            if self.has_user_skill(&fm.name)? {
                return Err(HermesError::from(SkillError::Conflict(format!(
                    "skill '{}' already exists at {}",
                    fm.name,
                    record_target.display()
                ))));
            }
            // An occupied directory is never adopted implicitly: a folder
            // holding this skill's own files but no `SKILL.md` is restored
            // with an explicit document write, not silently filled in.
            let destination = home_root.join(&category).join(&fm.name);
            if let Ok(metadata) = std::fs::symlink_metadata(&destination) {
                let empty = metadata.is_dir()
                    && std::fs::read_dir(&destination).is_ok_and(|mut entries| {
                        entries.all(|entry| {
                            entry.is_ok_and(|entry| {
                                let name = entry.file_name();
                                let name = name.to_string_lossy();
                                name == ".SKILL.md.tmp" || name.starts_with(".SKILL.md.tmp.")
                            })
                        })
                    });
                if !empty {
                    return Err(HermesError::from(SkillError::Conflict(format!(
                        "Cannot create skill '{}': {} already exists (not an empty directory, or \
                         unreadable). Choose another name, or move/remove that path and retry. If \
                         it is this skill's own folder missing its SKILL.md, restore it with \
                         action='write_file', file_path='SKILL.md'.",
                        fm.name,
                        destination.display()
                    ))));
                }
            }
            let policy = PathPolicy::new(&home_root)?;
            #[cfg(unix)]
            let _parent_fd = policy.ensure_dir_and_open_parent(&target, true)?;
            ensure_target_absent(&target, &fm.name)?;
            policy
                .write_new_atomic(&target, rendered.as_bytes(), true)
                .map_err(|err| match err {
                    HermesError::Io(io_err)
                        if io_err.kind() == std::io::ErrorKind::AlreadyExists =>
                    {
                        HermesError::from(SkillError::Conflict(format!(
                            "skill '{}' already exists at {}",
                            fm.name,
                            record_target.display()
                        )))
                    }
                    err => err,
                })?;
        }
        tracing::info!(skill = %fm.name, "created user skill");
        Ok(record_from_parsed(
            SkillSource::UserHome,
            record_target,
            &parsed,
        ))
    }

    /// Patch a user skill by replacing exactly one occurrence of `old_text`.
    ///
    /// The patch is applied atomically (temp file + rename) and refuses when
    /// `old_text` is missing, ambiguous (more than one occurrence), or when
    /// the skill is not a writable user skill.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] on validation failure, not-found, or refusal.
    pub fn patch(&self, name: &str, old_text: &str, new_text: &str) -> HermesResult<SkillRecord> {
        let _write_guard = self.write_lock();
        let record = self.require_user_skill(name)?;
        if old_text.is_empty() {
            return Err(HermesError::from(SkillError::Validation(
                "patch old_text must not be empty".to_owned(),
            )));
        }
        crate::catalog::refuse(
            &self.home_skills_dir,
            std::slice::from_ref(&record.path),
            Some(record.name.as_str()),
        )?;
        let policy = PathPolicy::new(effective_root(&self.home_skills_dir))?;
        let mut patched_record = None;
        policy.update_file_atomic_bounded(
            &record.path,
            FILE_CACHE_MAX_DOCUMENT_BYTES,
            |_, bytes| {
                let raw = std::str::from_utf8(bytes).map_err(|_| {
                    SkillError::Validation(format!("{SKILL_FILE} is not valid UTF-8"))
                })?;
                let occurrences = raw.matches(old_text).count();
                if occurrences == 0 {
                    return Err(SkillError::NotFound(format!(
                        "patch target text not found in skill '{name}'"
                    ))
                    .into());
                }
                if occurrences > 1 {
                    return Err(SkillError::Conflict(format!(
                        "patch target text is ambiguous: {occurrences} occurrences in skill '{name}'"
                    ))
                    .into());
                }
                let patched_len = raw
                    .len()
                    .checked_sub(old_text.len())
                    .and_then(|base| base.checked_add(new_text.len()));
                if patched_len.is_none_or(|len| len > frontmatter::MAX_SKILL_FILE_BYTES) {
                    return Err(SkillError::Validation(format!(
                        "skill document exceeds the {}-byte limit",
                        frontmatter::MAX_SKILL_FILE_BYTES
                    ))
                    .into());
                }
                let patched = raw.replacen(old_text, new_text, 1);
                frontmatter::validate_ingested_document(&patched)?;
                let parsed = frontmatter::parse_skill_markdown(&patched)?;
                frontmatter::validate_ingested_frontmatter(&parsed.frontmatter)?;
                if parsed.frontmatter.name != record.name {
                    return Err(SkillError::Validation(format!(
                        "patch must not rename skill '{}' to '{}'",
                        record.name, parsed.frontmatter.name
                    ))
                    .into());
                }
                let new_category = category_dir_name(&parsed.frontmatter)?;
                let old_category = record.category.as_deref().unwrap_or(DEFAULT_CATEGORY_DIR);
                if new_category != old_category {
                    return Err(SkillError::Validation(format!(
                        "patch must not change category of skill '{}' from '{old_category}' to '{new_category}'",
                        record.name
                    ))
                    .into());
                }
                patched_record = Some(record_from_parsed(
                    SkillSource::UserHome,
                    record.path.clone(),
                    &parsed,
                ));
                Ok(patched.into_bytes())
            },
        )?;
        let patched_record = patched_record.ok_or_else(|| {
            HermesError::Validation("skill patch completed without a parsed record".to_owned())
        })?;
        tracing::info!(skill = %name, "patched user skill");
        Ok(patched_record)
    }

    /// Remove a user skill directory within the user skills root.
    ///
    /// Returns `true` when a skill was removed, `false` when no skill with
    /// that name exists. Read-only sources (bundled/project/optional) are
    /// refused.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] on refusal or filesystem failure.
    pub fn remove(&self, name: &str) -> HermesResult<bool> {
        let _write_guard = self.write_lock();
        let Some(record) = self.find(name)? else {
            return Ok(false);
        };
        if record.source != SkillSource::UserHome {
            return Err(HermesError::from(SkillError::Validation(format!(
                "skill '{name}' is read-only (source: {:?}); only user skills can be removed",
                record.source
            ))));
        }
        crate::catalog::refuse(
            &self.home_skills_dir,
            std::slice::from_ref(&record.path),
            Some(record.name.as_str()),
        )?;
        self.remove_skill_dir(&record)?;
        tracing::info!(skill = %name, "removed user skill");
        Ok(true)
    }

    /// Remove exactly the user skill a pending approval preflighted.
    ///
    /// The directory, declared display name, and content digest recorded
    /// during preflight must still describe the same document at `directory`.
    /// A vanished directory or `SKILL.md` reports `false` (nothing removed),
    /// while a renamed or edited document is refused with a validation error.
    /// A deletion therefore never drifts to whichever skill currently answers
    /// the original reference.
    ///
    /// The directory may be spelled through either the configured or the
    /// canonical skills root (Windows 8.3 aliases, macOS `/var` symlinks); it
    /// is re-anchored to the canonical root before any filesystem access.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] when the planned target changed, is read-only,
    /// or cannot be removed.
    pub fn remove_preflighted(
        &self,
        directory: &Path,
        expected_name: &str,
        expected_sha256: &str,
    ) -> HermesResult<bool> {
        let _write_guard = self.write_lock();
        let home_root = effective_root(&self.home_skills_dir);
        let configured_root = strip_windows_verbatim_drive(&self.home_skills_dir);
        let directory = strip_windows_verbatim_drive(directory);
        let Ok(relative) = directory
            .strip_prefix(&home_root)
            .or_else(|_| directory.strip_prefix(&configured_root))
        else {
            return Err(HermesError::Security(format!(
                "refusing to remove preflighted directory outside the user skills root: {}",
                directory.display()
            )));
        };
        if relative.as_os_str().is_empty() {
            return Err(HermesError::Security(
                "refusing to remove the user skills root itself".to_owned(),
            ));
        }
        if relative
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
        {
            return Err(HermesError::Security(format!(
                "refusing traversal in preflighted skill directory: {}",
                directory.display()
            )));
        }
        let canonical_directory = home_root.join(relative);
        let policy = PathPolicy::new(&home_root)?;
        let skill_md = canonical_directory.join(SKILL_FILE);
        let file = match policy.open_read(&skill_md) {
            Ok(file) => file,
            Err(HermesError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(false);
            }
            Err(error) => return Err(error),
        };
        // Read and parse the document fresh: a cached record could describe
        // bytes this removal is not about to delete.
        let raw_bytes = read_bounded_file(&file, &skill_md, FILE_CACHE_MAX_DOCUMENT_BYTES)?;
        let raw = std::str::from_utf8(&raw_bytes)
            .map_err(|_| SkillError::Validation(format!("{SKILL_FILE} is not valid UTF-8")))?;
        frontmatter::validate_ingested_document(raw)?;
        let parsed = frontmatter::parse_skill_markdown(raw)?;
        frontmatter::validate(&parsed.frontmatter)?;
        frontmatter::validate_ingested_frontmatter(&parsed.frontmatter)?;
        let record = record_from_parsed(SkillSource::UserHome, skill_md, &parsed);
        if record.name != expected_name || record.content_sha256 != expected_sha256 {
            return Err(HermesError::from(SkillError::Validation(format!(
                "planned deletion target '{expected_name}' at '{}' changed before approval; refusing to remove it",
                directory.display()
            ))));
        }
        crate::catalog::refuse(
            &self.home_skills_dir,
            std::slice::from_ref(&record.path),
            Some(record.name.as_str()),
        )?;
        self.remove_skill_dir(&record)?;
        tracing::info!(skill = %record.name, "removed preflighted user skill");
        Ok(true)
    }

    /// Install a skill from a source directory into the user skills root.
    ///
    /// The source must contain a valid `SKILL.md`; all regular files are
    /// copied preserving relative layout. Symlinks and other non-regular
    /// entries anywhere in the source tree are rejected, and an existing user
    /// skill with the same name is never overwritten.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] on validation failure, conflict, or refusal.
    pub fn install_from_dir(&self, source_dir: &Path) -> HermesResult<SkillRecord> {
        let (src_root, _source_pin) = validated_source_root(source_dir)?;
        let read_policy = PathPolicy::new(&src_root)?;
        let skill_source = src_root.join(SKILL_FILE);
        let skill_file = match read_policy.open_read(&skill_source) {
            Ok(file) => file,
            Err(HermesError::Io(err)) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(SkillError::NotFound(format!(
                    "skill source has no {SKILL_FILE}: {}",
                    source_dir.display()
                ))
                .into());
            }
            Err(err) => return Err(err),
        };
        let skill_md =
            read_bounded_file(&skill_file, &skill_source, FILE_CACHE_MAX_DOCUMENT_BYTES)?;
        let raw = std::str::from_utf8(&skill_md)
            .map_err(|_| SkillError::Validation(format!("{SKILL_FILE} is not valid UTF-8")))?;
        frontmatter::validate_ingested_document(raw)?;
        let parsed = frontmatter::parse_skill_markdown(raw)?;
        frontmatter::validate_ingested_frontmatter(&parsed.frontmatter)?;
        let category = category_dir_name(&parsed.frontmatter)?;
        let target_skill_md = self
            .home_skills_dir
            .join(&category)
            .join(&parsed.frontmatter.name)
            .join(SKILL_FILE);
        let mut total_bytes = skill_md.len() as u64;
        let mut files = vec![(PathBuf::from(SKILL_FILE), skill_md)];
        let mut inspected_entries = 0_usize;
        for entry in WalkDir::new(&src_root).follow_links(false) {
            inspected_entries = inspected_entries.saturating_add(1);
            if inspected_entries > MAX_INSTALL_ENTRIES {
                return Err(SkillError::Validation(format!(
                    "skill source exceeds the {MAX_INSTALL_ENTRIES}-entry limit"
                ))
                .into());
            }
            let entry =
                entry.map_err(|err| SkillError::Io(std::io::Error::other(err.to_string())))?;
            if entry.depth() > MAX_INSTALL_DEPTH {
                return Err(SkillError::Validation(format!(
                    "skill source exceeds the maximum depth of {MAX_INSTALL_DEPTH}: {}",
                    entry.path().display()
                ))
                .into());
            }
            let file_type = entry.file_type();
            if file_type.is_dir() {
                continue;
            }
            if file_type.is_symlink() {
                return Err(HermesError::from(SkillError::Security(format!(
                    "rejecting symlink in skill source: {}",
                    entry.path().display()
                ))));
            }
            if !file_type.is_file() {
                return Err(HermesError::from(SkillError::Security(format!(
                    "rejecting non-regular file in skill source: {}",
                    entry.path().display()
                ))));
            }
            let path = entry.path();
            if path == skill_source.as_path() {
                continue;
            }
            if files.len() >= MAX_INSTALL_FILES {
                return Err(SkillError::Validation(format!(
                    "skill source exceeds the {MAX_INSTALL_FILES}-file limit"
                ))
                .into());
            }
            let relative = path
                .strip_prefix(&src_root)
                .map_err(|_| {
                    SkillError::Security(format!("path escapes source root: {}", path.display()))
                })?
                .to_path_buf();
            if relative
                .components()
                .any(|c| matches!(c, Component::ParentDir))
            {
                return Err(HermesError::from(SkillError::Security(format!(
                    "rejecting traversal in skill source: {}",
                    path.display()
                ))));
            }
            let file = read_policy.open_read(path)?;
            let remaining = MAX_INSTALL_TOTAL_BYTES.saturating_sub(total_bytes);
            let bytes = read_bounded_file(&file, path, MAX_INSTALL_FILE_BYTES.min(remaining))?;
            total_bytes = total_bytes.saturating_add(bytes.len() as u64);
            if total_bytes > MAX_INSTALL_TOTAL_BYTES {
                return Err(SkillError::Validation(format!(
                    "skill source exceeds the {MAX_INSTALL_TOTAL_BYTES}-byte total limit"
                ))
                .into());
            }
            files.push((relative, bytes));
        }
        self.install_staged_files(&category, &parsed.frontmatter.name, &files)?;
        tracing::info!(skill = %parsed.frontmatter.name, "installed user skill from directory");
        Ok(record_from_parsed(
            SkillSource::UserHome,
            target_skill_md,
            &parsed,
        ))
    }

    fn install_staged_files(
        &self,
        category: &str,
        skill_name: &str,
        files: &[(PathBuf, Vec<u8>)],
    ) -> HermesResult<()> {
        let _write_guard = self.write_lock();
        self.install_staged_files_locked(category, skill_name, files)
    }

    fn install_staged_files_locked(
        &self,
        category: &str,
        skill_name: &str,
        files: &[(PathBuf, Vec<u8>)],
    ) -> HermesResult<()> {
        validate_staged_install(files)?;
        ensure_private_dir(&self.home_skills_dir)?;
        let home_root = effective_root(&self.home_skills_dir);
        let policy = PathPolicy::new(&home_root)?;
        let category_dir = home_root.join(category);
        let target_root = category_dir.join(skill_name);
        if self.has_user_skill(skill_name)? {
            return Err(HermesError::from(SkillError::Conflict(format!(
                "skill '{skill_name}' already exists at {}",
                target_root.join(SKILL_FILE).display()
            ))));
        }
        #[cfg(unix)]
        let (category_fd, _) = policy.ensure_dir_and_open_parent(&target_root, true)?;
        #[cfg(not(unix))]
        {
            let checked = policy.check_write(&target_root)?;
            if let Some(parent) = checked.parent() {
                std::fs::create_dir_all(parent)?;
            }
            policy.check_write(&target_root)?;
        }
        ensure_target_absent(&target_root, skill_name)?;
        #[cfg(unix)]
        let mut guard = create_staging_dir(&home_root, &category_dir, &policy, &category_fd)?;
        #[cfg(not(unix))]
        let mut guard = create_staging_dir(&home_root, &category_dir, &policy)?;
        for (relative, bytes) in files {
            let destination = guard.staging_dir.join(relative);
            policy.write_atomic(&destination, bytes, true)?;
        }
        #[cfg(not(unix))]
        policy.check_write(&target_root)?;
        #[cfg(unix)]
        let publish_result =
            PathPolicy::rename_noreplace_at(&category_fd, &guard.staging_name, skill_name);
        #[cfg(not(unix))]
        let publish_result = std::fs::rename(&guard.staging_dir, &target_root);
        if let Err(err) = publish_result {
            return match err.kind() {
                std::io::ErrorKind::AlreadyExists | std::io::ErrorKind::DirectoryNotEmpty => {
                    Err(HermesError::from(SkillError::Conflict(format!(
                        "skill '{skill_name}' already exists at {}",
                        target_root.display()
                    ))))
                }
                _ => Err(err.into()),
            };
        }
        guard.commit();
        Ok(())
    }

    /// Render a compact, deterministic catalog index for the system prompt.
    ///
    /// The index lists at most `max_items` skills (sorted by name) with their
    /// tags and a one-line description. It deliberately excludes volatile data
    /// (paths, digests, timestamps) so repeated renders are byte-identical and
    /// prompt caches stay valid. Revoked skills are already dropped by
    /// discovery.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] if discovery fails.
    pub fn render_catalog_index(&self, max_items: usize) -> HermesResult<String> {
        let records = self.discover()?;
        Ok(render_catalog_entries(&records, max_items))
    }

    /// Export the full discovered catalog as a deterministic JSON document.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] if discovery or serialization fails.
    pub fn export_catalog_json(&self) -> HermesResult<String> {
        let records = self.discover()?;
        Ok(serde_json::to_string_pretty(&records)?)
    }

    /// Read the raw document of an already-discovered record together with its
    /// `fstat`-derived signature from the same confined descriptor.
    fn read_raw_with_signature(
        &self,
        record: &SkillRecord,
    ) -> HermesResult<(String, FileSignature)> {
        let Some(root) = self.root_containing(&record.path) else {
            return Err(HermesError::Security(format!(
                "skill path outside all configured roots: {}",
                record.path.display()
            )));
        };
        let policy = PathPolicy::new(&root)?;
        let file = policy.open_read(&record.path)?;
        let metadata = file.metadata()?;
        let signature = FileSignature::from_metadata(&metadata);
        let raw = read_bounded_utf8_file_with_metadata(
            &file,
            &metadata,
            &record.path,
            FILE_CACHE_MAX_DOCUMENT_BYTES,
        )?;
        Ok((raw, signature))
    }

    #[cfg(test)]
    fn read_raw(&self, record: &SkillRecord) -> HermesResult<String> {
        self.read_raw_with_signature(record).map(|(raw, _)| raw)
    }

    /// The (canonicalized when possible) root containing `path`, if any.
    fn root_containing(&self, path: &Path) -> Option<PathBuf> {
        let path = strip_windows_verbatim_drive(path);
        self.discovery_roots()
            .iter()
            .map(|(_, root)| effective_root(root))
            .find(|root| path.strip_prefix(root).is_ok())
    }

    /// Whether a writable user skill with this name already exists.
    fn has_user_skill(&self, name: &str) -> HermesResult<bool> {
        Ok(self
            .discover()?
            .into_iter()
            .any(|r| r.name == name && r.source == SkillSource::UserHome))
    }

    /// Resolve a skill name to an existing, writable user skill record.
    fn require_user_skill(&self, name: &str) -> HermesResult<SkillRecord> {
        let Some(record) = self.find(name)? else {
            return Err(HermesError::from(SkillError::NotFound(format!(
                "skill '{name}' not found"
            ))));
        };
        if record.source != SkillSource::UserHome {
            return Err(HermesError::from(SkillError::Validation(format!(
                "skill '{name}' is read-only (source: {:?}); only user skills can be modified",
                record.source
            ))));
        }
        Ok(record)
    }

    /// Remove a user skill's directory after full confinement checks.
    fn remove_skill_dir(&self, record: &SkillRecord) -> HermesResult<()> {
        let Some(skill_dir) = record.path.parent() else {
            return Err(HermesError::Security(format!(
                "skill '{}' has no parent directory",
                record.name
            )));
        };
        let home_root = effective_root(&self.home_skills_dir);
        let configured_root = strip_windows_verbatim_drive(&self.home_skills_dir);
        let skill_dir = strip_windows_verbatim_drive(skill_dir);
        let Ok(relative) = skill_dir
            .strip_prefix(&home_root)
            .or_else(|_| skill_dir.strip_prefix(&configured_root))
        else {
            return Err(HermesError::Security(format!(
                "refusing to remove directory outside the user skills root: {}",
                skill_dir.display()
            )));
        };
        if relative.as_os_str().is_empty() {
            return Err(HermesError::Security(
                "refusing to remove the user skills root itself".to_owned(),
            ));
        }
        let mut components = relative.components();
        let (Some(Component::Normal(category)), Some(Component::Normal(skill_name)), None) =
            (components.next(), components.next(), components.next())
        else {
            return Err(HermesError::Security(format!(
                "refusing to remove directory outside '<category>/<name>' layout: {}",
                skill_dir.display()
            )));
        };
        if category.as_encoded_bytes().starts_with(b".")
            || skill_name.as_encoded_bytes().starts_with(b".")
        {
            return Err(HermesError::Validation(
                "refusing to remove staging or hidden skill directory".to_owned(),
            ));
        }
        let skill_dir = home_root.join(relative);
        let policy = PathPolicy::new(&home_root)?;
        #[cfg(unix)]
        let _ = policy.open_dir(&skill_dir)?;
        #[cfg(not(unix))]
        let _ = policy.check_read(&skill_dir)?;
        for entry in WalkDir::new(&skill_dir).follow_links(false).min_depth(2) {
            let entry = entry.map_err(std::io::Error::from)?;
            if entry.file_name() == OsStr::new(SKILL_FILE) {
                return Err(HermesError::Security(format!(
                    "refusing to remove skill directory containing nested {SKILL_FILE}: {}",
                    entry.path().display()
                )));
            }
        }
        // An interrupted removal is reported as such: some of the skill's
        // files may already be gone, so a blind retry could hide the damage.
        if let Err(error) = policy.remove_dir_recursive(&skill_dir) {
            return Err(HermesError::from(SkillError::Io(std::io::Error::other(
                format!(
                    "Delete of '{}' did not finish ({error}). Some of its files may already be \
                     gone; inspect {} before retrying.",
                    record.name,
                    skill_dir.display()
                ),
            ))));
        }
        // Tidy-up after a removal that already happened: an empty category
        // directory is cleaned up, but never the skills root itself.
        if let Some(category_dir) = skill_dir.parent() {
            rmdir_if_empty(category_dir, &home_root);
        }
        Ok(())
    }

    /// Replace a user skill's `SKILL.md` with a complete document atomically.
    ///
    /// The replacement must parse as a valid skill document, keep the skill's
    /// name and category stable, and pass ingestion validation; the write is
    /// atomic (temp file + rename), so a crash never leaves a torn document.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] on validation failure, not-found, or refusal.
    pub fn rewrite(&self, name: &str, content: &str) -> HermesResult<SkillRecord> {
        let _write_guard = self.write_lock();
        let record = self.require_user_skill(name)?;
        crate::catalog::refuse(
            &self.home_skills_dir,
            std::slice::from_ref(&record.path),
            Some(record.name.as_str()),
        )?;
        frontmatter::validate_ingested_document(content)?;
        let parsed = frontmatter::parse_skill_markdown(content)?;
        frontmatter::validate_ingested_frontmatter(&parsed.frontmatter)?;
        if parsed.frontmatter.name != record.name {
            return Err(HermesError::Validation(format!(
                "rewrite must not rename skill '{}' to '{}'",
                record.name, parsed.frontmatter.name
            )));
        }
        let new_category = category_dir_name(&parsed.frontmatter)?;
        let old_category = record.category.as_deref().unwrap_or(DEFAULT_CATEGORY_DIR);
        if new_category != old_category {
            return Err(HermesError::Validation(format!(
                "rewrite must not change category of skill '{}' from '{old_category}' to '{new_category}'",
                record.name
            )));
        }
        let policy = PathPolicy::new(effective_root(&self.home_skills_dir))?;
        let mut rewritten = None;
        policy.update_file_atomic_bounded(
            &record.path,
            FILE_CACHE_MAX_DOCUMENT_BYTES,
            |_, _| {
                rewritten = Some(record_from_parsed(
                    SkillSource::UserHome,
                    record.path.clone(),
                    &parsed,
                ));
                Ok(content.as_bytes().to_vec())
            },
        )?;
        let rewritten = rewritten.ok_or_else(|| {
            HermesError::Validation("skill rewrite completed without a parsed record".to_owned())
        })?;
        tracing::info!(skill = %name, "rewrote user skill");
        Ok(rewritten)
    }

    /// Read one exact managed skill path returned by the configuration catalog.
    ///
    /// # Errors
    ///
    /// Returns not-found for an unlisted or non-user path and any confined-read
    /// error reported for the verified record.
    pub fn read_at(&self, path: &Path) -> HermesResult<String> {
        let record = self.managed_record_at(path)?;
        self.read_raw_with_signature(&record)
            .map(|(raw, _signature)| raw)
    }

    /// Index verified real user-home records by real-folder identity.
    /// Symlink aliases participate only through their real managed target.
    pub(crate) fn managed_record_index(records: &[SkillRecord]) -> BTreeMap<String, SkillRecord> {
        let mut managed = BTreeMap::new();
        for record in records.iter().filter(|record| {
            record.source == SkillSource::UserHome
                && record.path.parent().is_some_and(|folder| {
                    std::fs::symlink_metadata(folder).is_ok_and(|metadata| {
                        metadata.is_dir() && !metadata.file_type().is_symlink()
                    })
                })
        }) {
            let Some(folder) = record.path.parent() else {
                continue;
            };
            managed
                .entry(configuration_folder_key(folder))
                .and_modify(|current: &mut SkillRecord| {
                    if record.path < current.path {
                        current.clone_from(record);
                    }
                })
                .or_insert_with(|| record.clone());
        }
        managed
    }

    pub(crate) fn managed_record_at(&self, path: &Path) -> HermesResult<SkillRecord> {
        let records = self.discover_configuration_records()?;
        Self::managed_record_index(&records)
            .remove(&configuration_folder_key(path))
            .ok_or_else(|| HermesError::NotFound(format!("skill path '{}'", path.display())))
    }

    /// Replace one exact managed skill path without repeating name-based lookup.
    ///
    /// # Errors
    ///
    /// Returns not-found for an unlisted or unmanaged path, or any validation
    /// and confined-write error from [`Self::rewrite`].
    pub fn rewrite_at(&self, path: &Path, content: &str) -> HermesResult<SkillRecord> {
        let _write_guard = self.write_lock();
        let record = self.managed_record_at(path)?;
        crate::catalog::refuse(
            &self.home_skills_dir,
            std::slice::from_ref(&record.path),
            Some(record.name.as_str()),
        )?;
        frontmatter::validate_ingested_document(content)?;
        let parsed = frontmatter::parse_skill_markdown(content)?;
        frontmatter::validate_ingested_frontmatter(&parsed.frontmatter)?;
        if parsed.frontmatter.name != record.name {
            return Err(HermesError::Validation(format!(
                "rewrite must not rename skill '{}' to '{}'",
                record.name, parsed.frontmatter.name
            )));
        }
        let new_category = category_dir_name(&parsed.frontmatter)?;
        let old_category = record.category.as_deref().unwrap_or(DEFAULT_CATEGORY_DIR);
        if new_category != old_category {
            return Err(HermesError::Validation(format!(
                "rewrite must not change category of skill '{}' from '{old_category}' to '{new_category}'",
                record.name
            )));
        }
        let name = record.name.clone();
        let policy = PathPolicy::new(effective_root(&self.home_skills_dir))?;
        let mut rewritten = None;
        policy.update_file_atomic_bounded(
            &record.path,
            FILE_CACHE_MAX_DOCUMENT_BYTES,
            |_, _| {
                rewritten = Some(record_from_parsed(
                    SkillSource::UserHome,
                    record.path.clone(),
                    &parsed,
                ));
                Ok(content.as_bytes().to_vec())
            },
        )?;
        let rewritten = rewritten.ok_or_else(|| {
            HermesError::Validation("skill rewrite completed without a parsed record".to_owned())
        })?;
        tracing::info!(skill = %name, path = %path.display(), "rewrote user skill by path");
        Ok(rewritten)
    }

    /// Read one supporting file (or `SKILL.md`) inside a discovered skill's
    /// directory, bounded and confined to the root the skill was found in.
    ///
    /// `relative` must be a plain relative path inside the skill directory;
    /// absolute paths and traversal are refused. Returns `None` when the file
    /// does not exist.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] when the read is refused or fails.
    pub fn read_skill_file(
        &self,
        record: &SkillRecord,
        relative: &str,
    ) -> HermesResult<Option<String>> {
        let path = Path::new(relative);
        if path.is_absolute() {
            return Err(HermesError::from(SkillError::Security(format!(
                "refusing absolute skill file path: {relative}"
            ))));
        }
        for component in path.components() {
            if !matches!(component, Component::Normal(_)) {
                return Err(HermesError::from(SkillError::Security(format!(
                    "refusing traversal in skill file path: {relative}"
                ))));
            }
        }
        if path.as_os_str().is_empty() {
            return Ok(None);
        }
        let Some(dir) = record.path.parent() else {
            return Ok(None);
        };
        let Some(root) = self.root_containing(&record.path) else {
            return Ok(None);
        };
        let policy = PathPolicy::new(&root)?;
        let target = dir.join(path);
        let file = match policy.open_read(&target) {
            Ok(file) => file,
            Err(HermesError::Io(err)) if err.kind() == std::io::ErrorKind::NotFound => {
                return Ok(None);
            }
            Err(err) => return Err(err),
        };
        let bytes = read_bounded_file(&file, &target, FILE_CACHE_MAX_DOCUMENT_BYTES)?;
        String::from_utf8(bytes).map(Some).map_err(|_| {
            HermesError::Validation(format!(
                "skill file '{}' is not valid UTF-8",
                target.display()
            ))
        })
    }

    /// Offer-time gates declared by a discovered skill's document, together
    /// with the SHA-256 digest of the exact bytes the gates were extracted
    /// from.
    ///
    /// The gates are an offer-time concern outside the validated skill
    /// schema, so they are extracted leniently. The digest lets callers notice
    /// when the file changed since discovery and serve the gates without
    /// trusting them as a memo for the stale key.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] when the confined read fails.
    pub fn skill_offer_gates(
        &self,
        record: &SkillRecord,
    ) -> HermesResult<(SkillOfferGates, String)> {
        let (raw, _) = self.read_raw_with_signature(record)?;
        let digest = hermes_security::Redactor::sha256_hex(raw.as_bytes());
        Ok((frontmatter::parse_offer_gates(&raw), digest))
    }

    /// Parse the required environment variables this skill declares in its
    /// `required_environment_variables` frontmatter list.
    ///
    /// # Errors
    ///
    /// Returns a read or parse error when the backing document cannot be read
    /// or its frontmatter is malformed.
    pub fn required_environment_variables(
        &self,
        record: &SkillRecord,
    ) -> HermesResult<Vec<crate::secret_prompt::RequiredEnvEntry>> {
        let (raw, _) = self.read_raw_with_signature(record)?;
        crate::frontmatter::parse_required_environment_variables(&raw)
    }

    /// Environment-gate tags declared by a discovered skill's document,
    /// together with the SHA-256 digest of the exact bytes the tags were
    /// extracted from.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] when the confined read fails.
    pub fn skill_environments(&self, record: &SkillRecord) -> HermesResult<(Vec<String>, String)> {
        self.skill_offer_gates(record)
            .map(|(gates, digest)| (gates.environments, digest))
    }
}

/// Why `record` must not load: a revoked hub install or hand copy keeps its
/// files but takes no name.
///
/// A hub install is matched through the lock file that owns its tree; any
/// skill, a hand-copied one included, also matches by the hash of its files.
pub(crate) fn record_revocation_notice(
    revocations: &crate::revoked::InstalledRevocations,
    record: &SkillRecord,
) -> Option<String> {
    revocations.notice(&record.path).or_else(|| {
        record
            .path
            .parent()
            .and_then(|directory| revocations.hash_refusal(directory))
    })
}

/// Whether discovery must drop `record` (see [`record_revocation_notice`]).
fn record_is_revoked(
    revocations: &crate::revoked::InstalledRevocations,
    record: &SkillRecord,
) -> bool {
    record_revocation_notice(revocations, record).is_some()
}

fn discovery_key(record: &SkillRecord, configuration: bool) -> (String, String) {
    let folder = if configuration {
        record
            .path
            .parent()
            .map_or_else(String::new, configuration_folder_key)
    } else {
        String::new()
    };
    let alias_name = record
        .path
        .parent()
        .filter(|_| configuration)
        .filter(|folder| {
            std::fs::symlink_metadata(folder)
                .is_ok_and(|metadata| metadata.file_type().is_symlink())
        })
        .and_then(Path::file_name)
        .map_or_else(
            || record.name.clone(),
            |name| name.to_string_lossy().into_owned(),
        );
    (alias_name, folder)
}

pub(crate) fn configuration_folder_key(directory: &Path) -> String {
    let real = effective_root(directory);
    #[cfg(unix)]
    if let Ok(metadata) = std::fs::metadata(&real) {
        use std::os::unix::fs::MetadataExt as _;

        if metadata.ino() != 0 {
            return format!("inode:{}:{}", metadata.dev(), metadata.ino());
        }
    }
    #[cfg(windows)]
    let real = PathBuf::from(real.to_string_lossy().to_lowercase());
    format!("path:{}", real.display())
}

/// Insert a discovered record under its name, keeping the highest-precedence
/// record and breaking equal-precedence ties by the shallowest path, then the
/// lexicographically smallest path.
fn insert_discovered_record(
    best: &mut BTreeMap<(String, String), SkillRecord>,
    record: SkillRecord,
    configuration: bool,
) {
    insert_discovered_record_with(best, record, configuration, discovered_record_outranks);
}

fn discovered_record_outranks(record: &SkillRecord, existing: &SkillRecord) -> bool {
    let record_precedence = record.source.precedence();
    let existing_precedence = existing.source.precedence();
    record_precedence > existing_precedence
        || (record_precedence == existing_precedence
            && record_path_rank(&record.path) < record_path_rank(&existing.path))
}

/// Order one alias's contenders: shallower paths win, with the lexical path
/// breaking depth ties so the result never depends on walk order.
fn record_path_rank(path: &Path) -> (usize, &Path) {
    (path.components().count(), path)
}

fn insert_discovered_record_with<F>(
    best: &mut BTreeMap<(String, String), SkillRecord>,
    record: SkillRecord,
    configuration: bool,
    mut outranks: F,
) where
    F: FnMut(&SkillRecord, &SkillRecord) -> bool,
{
    let key = discovery_key(&record, configuration);
    // An uncontested alias has no owner to rank against, so take it directly;
    // the comparator runs only for a genuinely contested insertion.
    let replace = match best.get(&key) {
        None => true,
        Some(existing) => outranks(&record, existing),
    };
    if replace {
        best.insert(key, record);
    }
}

/// Outcome of the empty-category tidy-up that follows a skill removal.
///
/// The variants distinguish an interrupted skill deletion from a failed
/// (and suppressed) empty-category cleanup: only the former is ever an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CategoryTidy {
    /// Not a cleanup candidate: missing, or the skills root itself.
    NotCandidate,
    /// The directory still holds entries, so removal is never attempted.
    SkippedNonEmpty,
    /// The empty directory was removed.
    Removed,
    /// Tidy-up failed after the removal already happened; suppressed.
    Failed,
}

/// Remove `parent` when it is an empty category directory strictly below
/// `stop` (never the skills root itself).
///
/// This is tidy-up after a removal that already happened: the directory is
/// proven empty before a removal is attempted, and any failure is suppressed
/// so a completed removal is never reported as failed. Only a real directory
/// strictly below `stop` is ever a candidate: a path outside `stop` or a
/// symlink (whose `read_dir` would follow the link and whose removal could
/// act outside the skills root) is refused without touching the entry.
fn rmdir_if_empty(parent: &Path, stop: &Path) -> CategoryTidy {
    if parent == stop || !parent.starts_with(stop) {
        return CategoryTidy::NotCandidate;
    }
    let meta = match std::fs::symlink_metadata(parent) {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return CategoryTidy::NotCandidate;
        }
        Err(err) => {
            tracing::debug!(
                path = %parent.display(),
                error = %err,
                "empty category cleanup after skill removal failed"
            );
            return CategoryTidy::Failed;
        }
    };
    let file_type = meta.file_type();
    if file_type.is_symlink() {
        return CategoryTidy::NotCandidate;
    }
    if !file_type.is_dir() {
        tracing::debug!(
            path = %parent.display(),
            "empty category cleanup after skill removal failed: not a directory"
        );
        return CategoryTidy::Failed;
    }
    let mut entries = match std::fs::read_dir(parent) {
        Ok(entries) => entries,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return CategoryTidy::NotCandidate;
        }
        Err(err) => {
            tracing::debug!(
                path = %parent.display(),
                error = %err,
                "empty category cleanup after skill removal failed"
            );
            return CategoryTidy::Failed;
        }
    };
    match entries.next().transpose() {
        Ok(Some(_)) => CategoryTidy::SkippedNonEmpty,
        Ok(None) => match std::fs::remove_dir(parent) {
            Ok(()) => CategoryTidy::Removed,
            Err(err) => {
                tracing::debug!(
                    path = %parent.display(),
                    error = %err,
                    "empty category cleanup after skill removal failed"
                );
                CategoryTidy::Failed
            }
        },
        Err(err) => {
            tracing::debug!(
                path = %parent.display(),
                error = %err,
                "empty category cleanup after skill removal failed"
            );
            CategoryTidy::Failed
        }
    }
}

/// Build a [`SkillRecord`] from a parsed document and its provenance.
fn record_from_parsed(source: SkillSource, path: PathBuf, parsed: &ParsedSkill) -> SkillRecord {
    let updated_at = updated_at_of(&path);
    record_from_parsed_with_timestamp(source, path, parsed, updated_at)
}

fn record_from_parsed_at(
    source: SkillSource,
    path: PathBuf,
    parsed: &ParsedSkill,
    signature: FileSignature,
) -> SkillRecord {
    record_from_parsed_with_timestamp(source, path, parsed, signature.updated_at())
}

fn record_from_parsed_with_timestamp(
    source: SkillSource,
    path: PathBuf,
    parsed: &ParsedSkill,
    updated_at: OffsetDateTime,
) -> SkillRecord {
    SkillRecord {
        name: parsed.frontmatter.name.clone(),
        description: frontmatter::sanitize_single_line(&parsed.frontmatter.description),
        category: parsed.frontmatter.category.clone(),
        tags: parsed.frontmatter.tags.clone(),
        triggers: parsed.frontmatter.triggers.clone(),
        source,
        content_sha256: parsed.content_sha256.clone(),
        updated_at,
        path,
    }
}

/// Relevance score of `record` for a lowercased `needle` (0 means no match).
fn relevance(record: &SkillRecord, needle: &str) -> u32 {
    let name = record.name.to_lowercase();
    let mut score = 0_u32;
    if name == needle {
        score += 100;
    } else if name.starts_with(needle) {
        score += 60;
    } else if name.contains(needle) {
        score += 40;
    }
    let tags: Vec<String> = record.tags.iter().map(|t| t.to_lowercase()).collect();
    if tags.iter().any(|t| t == needle) {
        score += 30;
    } else if tags.iter().any(|t| t.contains(needle)) {
        score += 15;
    }
    if record
        .triggers
        .iter()
        .any(|t| t.to_lowercase().contains(needle))
    {
        score += 20;
    }
    if let Some(category) = &record.category
        && category.to_lowercase().contains(needle)
    {
        score += 10;
    }
    if record.description.to_lowercase().contains(needle) {
        score += 5;
    }
    score
}

/// Canonicalize `root` when possible so path comparisons and confinement
/// checks agree regardless of how the root was specified.
///
/// Windows canonicalization prefixes local drives with `\\?\`; that verbatim
/// drive prefix is removed so every effective root uses the plain `C:\...`
/// spelling shared by configured roots and caller-supplied paths.
pub(crate) fn effective_root(root: &Path) -> PathBuf {
    let canonical = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    strip_windows_verbatim_drive(&canonical)
}

/// File modification time as a UTC timestamp, falling back to now.
fn updated_at_of(path: &Path) -> OffsetDateTime {
    match std::fs::metadata(path).and_then(|meta| meta.modified()) {
        Ok(modified) => OffsetDateTime::from(modified),
        Err(_) => OffsetDateTime::now_utc(),
    }
}

/// Category directory name for a skill (`custom` when unset), validated as a slug.
pub(crate) fn category_dir_name(fm: &SkillFrontmatter) -> Result<String, SkillError> {
    match &fm.category {
        Some(category) => {
            frontmatter::validate_slug(category)?;
            Ok(category.clone())
        }
        None => Ok(DEFAULT_CATEGORY_DIR.to_owned()),
    }
}

/// Validate a staged install list before any staging directory or file is
/// allocated. Bounds cover file count, path depth, per-file bytes, and total
/// bytes so a direct caller cannot bypass the traversal limits.
fn validate_staged_install(files: &[(PathBuf, Vec<u8>)]) -> Result<(), SkillError> {
    if files.is_empty() {
        return Err(SkillError::Validation(
            "skill install must include at least one file".to_owned(),
        ));
    }
    if files.len() > MAX_INSTALL_FILES {
        return Err(SkillError::Validation(format!(
            "skill install exceeds the {MAX_INSTALL_FILES}-file limit"
        )));
    }
    let mut total_bytes = 0_u64;
    for (relative, bytes) in files {
        if relative.is_absolute() {
            return Err(SkillError::Security(format!(
                "rejecting absolute path in skill install: {}",
                relative.display()
            )));
        }
        let mut depth = 0_usize;
        for component in relative.components() {
            match component {
                Component::Normal(_) => depth = depth.saturating_add(1),
                Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(SkillError::Security(format!(
                        "rejecting traversal in skill install: {}",
                        relative.display()
                    )));
                }
            }
        }
        if depth == 0 || depth > MAX_INSTALL_DEPTH {
            return Err(SkillError::Validation(format!(
                "skill install path exceeds the maximum depth of {MAX_INSTALL_DEPTH}: {}",
                relative.display()
            )));
        }
        let byte_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        if byte_len > MAX_INSTALL_FILE_BYTES {
            return Err(SkillError::Validation(format!(
                "skill install file exceeds the {MAX_INSTALL_FILE_BYTES}-byte limit: {}",
                relative.display()
            )));
        }
        total_bytes = total_bytes.saturating_add(byte_len);
        if total_bytes > MAX_INSTALL_TOTAL_BYTES {
            return Err(SkillError::Validation(format!(
                "skill install exceeds the {MAX_INSTALL_TOTAL_BYTES}-byte total limit"
            )));
        }
    }
    Ok(())
}

struct StagingDirGuard {
    home_root: PathBuf,
    staging_dir: PathBuf,
    #[cfg(unix)]
    staging_name: String,
    #[cfg(unix)]
    _staging_fd: OwnedFd,
    committed: bool,
}

impl StagingDirGuard {
    const fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for StagingDirGuard {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        if let Ok(policy) = PathPolicy::new(&self.home_root)
            && let Err(err) = policy.remove_dir_recursive(&self.staging_dir)
        {
            tracing::warn!(
                path = %self.staging_dir.display(),
                error = %err,
                "failed to clean up skill install staging directory"
            );
        }
    }
}

fn ensure_target_absent(target: &Path, skill_name: &str) -> HermesResult<()> {
    match std::fs::symlink_metadata(target) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Ok(_) => Err(HermesError::from(SkillError::Conflict(format!(
            "skill '{skill_name}' already exists at {}",
            target.display()
        )))),
        Err(err) => Err(err.into()),
    }
}

fn create_staging_dir(
    home_root: &Path,
    category_dir: &Path,
    policy: &PathPolicy,
    #[cfg(unix)] category_fd: &OwnedFd,
) -> HermesResult<StagingDirGuard> {
    #[cfg(not(unix))]
    {
        let meta = std::fs::symlink_metadata(category_dir)?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(HermesError::Security(format!(
                "skill category path is not a real directory: {}",
                category_dir.display()
            )));
        }
    }
    let pid = std::process::id();
    for _ in 0..1_024 {
        let seq = STAGING_COUNTER.fetch_add(1, Ordering::Relaxed);
        let staging_name = format!("{STAGING_DIR_PREFIX}{seq}-{pid}");
        let candidate = category_dir.join(&staging_name);
        #[cfg(unix)]
        let result = PathPolicy::mkdir_private_at(category_fd, &staging_name);
        #[cfg(not(unix))]
        let result = {
            policy.check_write(&candidate)?;
            std::fs::DirBuilder::new()
                .recursive(false)
                .create(&candidate)
        };
        match result {
            Ok(()) => {
                #[cfg(unix)]
                let staging_fd = match policy.open_dir(&candidate) {
                    Ok((fd, _)) => fd,
                    Err(err) => {
                        let _ = policy.remove_dir_recursive(&candidate);
                        return Err(err);
                    }
                };
                return Ok(StagingDirGuard {
                    home_root: home_root.to_path_buf(),
                    staging_dir: candidate,
                    #[cfg(unix)]
                    staging_name,
                    #[cfg(unix)]
                    _staging_fd: staging_fd,
                    committed: false,
                });
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(err.into()),
        }
    }
    Err(HermesError::Io(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "failed to allocate unique skill install staging directory",
    )))
}

pub(crate) fn read_bounded_file(file: &File, path: &Path, max_bytes: u64) -> HermesResult<Vec<u8>> {
    let metadata = file.metadata()?;
    read_bounded_file_with_metadata(file, &metadata, path, max_bytes)
}

fn read_bounded_file_with_metadata(
    file: &File,
    metadata: &std::fs::Metadata,
    path: &Path,
    max_bytes: u64,
) -> HermesResult<Vec<u8>> {
    if !metadata.is_file() {
        return Err(HermesError::Security(format!(
            "refusing to read non-regular skill file: {}",
            path.display()
        )));
    }
    if metadata.len() > max_bytes {
        return Err(HermesError::Validation(format!(
            "skill file '{}' exceeds the {max_bytes}-byte limit",
            path.display()
        )));
    }
    let mut bytes = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > max_bytes {
        return Err(HermesError::Validation(format!(
            "skill file '{}' grew past the {max_bytes}-byte limit",
            path.display()
        )));
    }
    Ok(bytes)
}

fn read_bounded_utf8_file_with_metadata(
    file: &File,
    metadata: &std::fs::Metadata,
    path: &Path,
    max_bytes: u64,
) -> HermesResult<String> {
    let bytes = read_bounded_file_with_metadata(file, metadata, path, max_bytes)?;
    String::from_utf8(bytes).map_err(|_| {
        HermesError::Validation(format!(
            "skill file '{}' is not valid UTF-8",
            path.display()
        ))
    })
}

fn read_declared_name_candidate(policy: &PathPolicy, path: &Path) -> Option<String> {
    let file = policy.open_read(path).ok()?;
    let metadata = file.metadata().ok()?;
    if !metadata.is_file() || metadata.len() > FILE_CACHE_MAX_DOCUMENT_BYTES {
        return None;
    }
    read_bounded_utf8_file_with_metadata(&file, &metadata, path, FILE_CACHE_MAX_DOCUMENT_BYTES).ok()
}

fn declared_name_from_text(text: &str) -> Option<String> {
    frontmatter::parse_frontmatter_metadata(text)
        .ok()
        .map(|parsed| parsed.frontmatter.name)
}

fn record_approximate_bytes(record: &SkillRecord) -> usize {
    std::mem::size_of::<SkillRecord>()
        .saturating_add(record.name.len())
        .saturating_add(record.description.len())
        .saturating_add(record.category.as_deref().map_or(0, str::len))
        .saturating_add(record.tags.iter().map(String::len).sum::<usize>())
        .saturating_add(record.triggers.iter().map(String::len).sum::<usize>())
        .saturating_add(record.path.as_os_str().len())
        .saturating_add(record.content_sha256.len())
}

/// Validate an install source directory, returning its effective root and a
/// pinned no-follow handle of the verified directory itself (Unix only).
///
/// On Unix the leaf is opened directly with `O_DIRECTORY | O_NOFOLLOW`, so a
/// symlinked source is refused without a metadata-inspection-then-canonicalize
/// window, and the opened descriptor's `(device, inode)` identity must match
/// the canonicalized path before the root is accepted; any mismatch fails
/// closed. The returned handle pins the verified directory so its identity
/// stays alive for the whole install.
fn validated_source_root(source_dir: &Path) -> Result<(PathBuf, Option<File>), SkillError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;

        let pinned = PathPolicy::open_existing_dir_nofollow(source_dir)
            .map(File::from)
            .map_err(|err| match err {
                HermesError::Io(io_err) => SkillError::Io(io_err),
                HermesError::Validation(_) => SkillError::Validation(format!(
                    "skill source is not a directory: {}",
                    source_dir.display()
                )),
                other => SkillError::Security(format!(
                    "refusing unsafe skill source directory '{}': {other}",
                    source_dir.display()
                )),
            })?;
        let pinned_metadata = pinned.metadata()?;
        if !pinned_metadata.is_dir() {
            return Err(SkillError::Validation(format!(
                "skill source is not a directory: {}",
                source_dir.display()
            )));
        }
        let canonical = effective_root(source_dir);
        let canonical_metadata = std::fs::metadata(&canonical).map_err(|err| {
            SkillError::Security(format!(
                "skill source directory cannot be re-resolved: {}: {err}",
                source_dir.display()
            ))
        })?;
        if !canonical_metadata.is_dir()
            || (pinned_metadata.dev(), pinned_metadata.ino())
                != (canonical_metadata.dev(), canonical_metadata.ino())
        {
            return Err(SkillError::Security(format!(
                "skill source directory changed during validation: {}",
                source_dir.display()
            )));
        }
        Ok((canonical, Some(pinned)))
    }
    #[cfg(not(unix))]
    {
        let meta = std::fs::symlink_metadata(source_dir)?;
        if meta.file_type().is_symlink() {
            return Err(SkillError::Security(format!(
                "refusing symlinked skill source directory: {}",
                source_dir.display()
            )));
        }
        if !meta.is_dir() {
            return Err(SkillError::Validation(format!(
                "skill source is not a directory: {}",
                source_dir.display()
            )));
        }
        Ok((effective_root(source_dir), None))
    }
}

/// Return `true` for every ASCII and Unicode line boundary recognized by Python
/// `str.splitlines()` (matching upstream `NousResearch/hermes-agent@19330eea492`).
const fn is_line_break(ch: char) -> bool {
    matches!(
        ch,
        '\n' | '\r'
            | '\x0b'
            | '\x0c'
            | '\x1c'
            | '\x1d'
            | '\x1e'
            | '\u{0085}'
            | '\u{2028}'
            | '\u{2029}'
    )
}

fn render_catalog_entries(records: &[SkillRecord], max_items: usize) -> String {
    let total = records.len();
    let mut index = format!("## Skills ({total})\n");
    for record in records.iter().take(max_items) {
        index.push_str(&catalog_entry(record));
    }
    if total > max_items {
        let more = format!("... and {} more\n", total - max_items);
        index.push_str(&more);
    }
    index
}

fn catalog_entry(record: &SkillRecord) -> String {
    let tags = compact_catalog_tags(&record.tags);
    let tags = if tags.is_empty() {
        String::new()
    } else {
        format!(" [{tags}]")
    };
    let name = compact_catalog_field(&record.name, 64);
    let name = if name.is_empty() {
        "unnamed".to_owned()
    } else {
        name
    };
    format!(
        "- {name}{tags}: {}\n",
        compact_description(&record.description)
    )
}

fn compact_catalog_tags(tags: &[String]) -> String {
    let mut compact = Vec::new();
    let mut total_bytes = 0_usize;
    for raw in tags.iter().take(frontmatter::MAX_TAGS) {
        let tag = compact_catalog_field(raw, frontmatter::MAX_TAG_BYTES);
        if tag.is_empty()
            || total_bytes.saturating_add(tag.len()) > frontmatter::MAX_TOTAL_TAG_BYTES
        {
            continue;
        }
        total_bytes = total_bytes.saturating_add(tag.len());
        compact.push(tag);
    }
    compact.join(", ")
}

fn compact_catalog_field(raw: &str, max_bytes: usize) -> String {
    let mut out = String::new();
    let mut pending_ws = String::new();
    let mut chars = raw.chars().peekable();
    while let Some(raw) = chars.next() {
        let Some(ch) = normalized_catalog_char(raw, &mut chars) else {
            continue;
        };
        if matches!(ch, '[' | ']') {
            continue;
        }
        if ch.is_whitespace() {
            if !out.is_empty() && out.len().saturating_add(pending_ws.len()) < max_bytes {
                pending_ws.push(ch);
            }
            continue;
        }
        if !pending_ws.is_empty() {
            if out.len().saturating_add(pending_ws.len()) >= max_bytes {
                break;
            }
            out.push_str(&pending_ws);
            pending_ws.clear();
        }
        if out.len().saturating_add(ch.len_utf8()) > max_bytes {
            break;
        }
        out.push(ch);
    }
    out
}

fn normalized_catalog_char(
    raw: char,
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
) -> Option<char> {
    if raw == '\r' {
        let _ = chars.next_if_eq(&'\n');
        Some(' ')
    } else if is_line_break(raw) {
        Some(' ')
    } else if raw.is_control() || frontmatter::is_dangerous_invisible(raw) {
        None
    } else {
        Some(raw)
    }
}

/// One-line, length-capped description for the compact catalog index.
///
/// Every line break becomes a space, while other control characters, bidi
/// formatting controls, and zero-width characters are removed. Outer
/// whitespace is trimmed and output is capped at [`INDEX_DESC_MAX_CHARS`]
/// Unicode scalar values plus `"..."` when longer.
fn compact_description(description: &str) -> String {
    let mut out = String::with_capacity(INDEX_DESC_MAX_CHARS + 3);
    let mut out_chars = 0_usize;
    let mut pending_ws = String::new();
    let mut pending_ws_chars = 0_usize;
    let mut pending_ws_overflowed = false;
    let mut chars = description.chars().peekable();
    while let Some(raw) = chars.next() {
        let Some(ch) = normalized_catalog_char(raw, &mut chars) else {
            continue;
        };
        if ch.is_whitespace() {
            if out_chars == 0 {
                continue;
            }
            let remaining = INDEX_DESC_MAX_CHARS.saturating_sub(out_chars);
            if pending_ws_chars < remaining {
                pending_ws.push(ch);
                pending_ws_chars += 1;
            } else {
                pending_ws_overflowed = true;
            }
        } else {
            if !pending_ws.is_empty() {
                out.push_str(&pending_ws);
                out_chars += pending_ws_chars;
                pending_ws.clear();
                pending_ws_chars = 0;
            }
            if pending_ws_overflowed || out_chars >= INDEX_DESC_MAX_CHARS {
                out.push_str("...");
                return out;
            }
            out.push(ch);
            out_chars += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;
    use tempfile::tempdir;

    #[derive(Debug)]
    struct RegistryTestClock {
        wall: Mutex<SystemTime>,
    }

    impl RegistryTestClock {
        fn new(wall: SystemTime) -> Self {
            Self {
                wall: Mutex::new(wall),
            }
        }

        #[cfg(unix)]
        fn set_wall(&self, wall: SystemTime) {
            *self
                .wall
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = wall;
        }
    }

    impl crate::stat_cache::StatClock for RegistryTestClock {
        fn wall_clock(&self) -> SystemTime {
            *self
                .wall
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        }

        fn monotonic_now(&self) -> Duration {
            Duration::ZERO
        }
    }

    #[derive(Debug)]
    struct RegistryTestWatch;

    impl crate::stat_cache::MountTableWatch for RegistryTestWatch {
        fn generation(&self) -> Option<u64> {
            Some(1)
        }
    }

    fn declared_names_for_test(clock: Arc<RegistryTestClock>) -> DeclaredNameStatCache {
        let resolver = Arc::new(
            |_path: &Path, _st_dev: u64| -> std::io::Result<Option<String>> {
                Ok(Some("ext4".to_owned()))
            },
        );
        DeclaredNameStatCache::with_components(resolver, clock, Arc::new(RegistryTestWatch))
    }

    fn manager_with_file_cache(
        home: &HermesHome,
        extra_roots: Vec<(SkillSource, PathBuf)>,
    ) -> SkillManager {
        let clock = Arc::new(RegistryTestClock::new(
            SystemTime::now() + Duration::from_secs(60),
        ));
        let declared_names = declared_names_for_test(clock);
        SkillManager::with_declared_name_cache(home, extra_roots, Arc::new(declared_names))
    }

    fn manager_with_one_skill(description: &str) -> (tempfile::TempDir, SkillManager, PathBuf) {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let manager = manager_with_file_cache(&home, Vec::new());
        manager.configure_file_cache(FILE_CACHE_MAX_ENTRIES);
        let skill_dir = home.skills_dir().join("custom/memo");
        std::fs::create_dir_all(&skill_dir)
            .unwrap_or_else(|error| panic!("skill directory: {error}"));
        let path = skill_dir.join(SKILL_FILE);
        write_skill(&path, "memo", description);
        (directory, manager, path)
    }

    fn write_skill(path: &Path, name: &str, description: &str) {
        let raw =
            format!("---\nname: {name}\ndescription: {description}\ntags: [original]\n---\nbody\n");
        std::fs::write(path, raw).unwrap_or_else(|error| panic!("skill write: {error}"));
    }

    #[test]
    fn turn_snapshot_is_one_scan_and_the_next_turn_sees_a_change() {
        let (_directory, manager, path) = manager_with_one_skill("first answer");
        let first = manager
            .scan_for_turn()
            .unwrap_or_else(|error| panic!("first snapshot: {error}"));
        assert_eq!(first.records().len(), 1);
        assert!(first.records()[0].description.contains("first answer"));
        assert!(first.render_catalog_index(64).contains("first answer"));

        write_skill(&path, "memo", "second answer");
        manager.reload();
        let second = manager
            .scan_for_turn()
            .unwrap_or_else(|error| panic!("second snapshot: {error}"));
        assert!(second.records()[0].description.contains("second answer"));
        assert!(!second.render_catalog_index(64).contains("first answer"));
    }

    #[test]
    fn an_unreadable_external_skills_dir_never_fails_a_turn() {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let external = directory.path().join("external");
        let missing = directory.path().join("missing");
        std::fs::create_dir_all(&external).unwrap_or_else(|error| panic!("external: {error}"));
        let skill_dir = external.join("custom/extern");
        std::fs::create_dir_all(&skill_dir).unwrap_or_else(|error| panic!("skill dir: {error}"));
        write_skill(&skill_dir.join(SKILL_FILE), "extern", "external answer");
        std::fs::write(
            home.config_file(),
            format!(
                "skills:\n  external_dirs:\n    - {}\n    - {}\n",
                missing.display(),
                external.display()
            ),
        )
        .unwrap_or_else(|error| panic!("config write: {error}"));
        let manager = manager_with_file_cache(&home, Vec::new());
        let snapshot = manager
            .scan_for_turn()
            .unwrap_or_else(|error| panic!("turn snapshot: {error}"));
        assert!(
            snapshot
                .records()
                .iter()
                .any(|record| record.name == "extern"),
            "the readable external skill must be discovered"
        );
    }

    #[test]
    fn truncated_skill_walk_still_reports_revoked_installs() {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let manager = manager_with_file_cache(&home, Vec::new());
        let skills = home.skills_dir();
        for index in 0..4 {
            let name = format!("skill-{index}");
            let directory = skills.join(&name);
            std::fs::create_dir_all(&directory)
                .unwrap_or_else(|error| panic!("skill directory: {error}"));
            write_skill(&directory.join(SKILL_FILE), &name, "fixture");
        }
        let revoked_directory = skills.join("zzz-revoked");
        std::fs::create_dir_all(&revoked_directory)
            .unwrap_or_else(|error| panic!("revoked directory: {error}"));
        write_skill(
            &revoked_directory.join(SKILL_FILE),
            "zzz-revoked",
            "fixture",
        );
        std::fs::create_dir_all(skills.join(".hub"))
            .unwrap_or_else(|error| panic!("hub directory: {error}"));
        std::fs::write(
            skills.join(".hub/lock.json"),
            r#"{"installed":{"zzz-revoked":{"source":"github","identifier":"invented/pack/zzz-revoked","install_path":"zzz-revoked"}}}"#,
        )
        .unwrap_or_else(|error| panic!("hub lock: {error}"));
        crate::revoked::save_feed_bytes(
            home.root(),
            br#"{"revoked":[{"repo":"invented/pack","reason":"fixture","date":"2026-12-24"}]}"#,
        )
        .unwrap_or_else(|error| panic!("revocation feed: {error}"));

        let mut walk = SkillWalk::default();
        let truncated = manager
            .walk_skill_root(
                SkillSource::UserHome,
                &skills,
                1,
                1,
                1_000,
                &mut walk,
                |_| true,
            )
            .unwrap_or_else(|error| panic!("walk: {error}"));
        assert!(truncated, "the load cap must mark the walk truncated");
        let notices = manager.revoked_notices_for_walk(&walk);
        assert!(
            notices.iter().any(|(path, notice)| {
                path.ends_with("zzz-revoked")
                    && notice.contains("zzz-revoked")
                    && notice.contains("fixture")
            }),
            "{notices:?}"
        );
    }

    fn empty_manager() -> (tempfile::TempDir, SkillManager, PathBuf) {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        (
            directory,
            manager_with_file_cache(&home, Vec::new()),
            home.skills_dir(),
        )
    }

    fn assert_skill_conflict(error: &HermesError) {
        assert!(
            matches!(
                &error,
                HermesError::Validation(message) if message.starts_with("skill conflict:")
            ),
            "expected skill conflict, got {error:?}"
        );
    }

    #[cfg(unix)]
    fn load_record(
        manager: &SkillManager,
        path: &Path,
        reads: &Cell<usize>,
    ) -> HermesResult<SkillRecord> {
        let metadata = std::fs::metadata(path).unwrap_or_else(|error| panic!("metadata: {error}"));
        manager.cached_record_with_reader(SkillSource::UserHome, path, &metadata, || {
            reads.set(reads.get().saturating_add(1));
            Ok(std::fs::read_to_string(path)?)
        })
    }

    #[cfg(unix)]
    #[test]
    fn unchanged_file_reuses_cached_digest_and_reload_clears_across_clones() {
        let (_directory, manager, path) = manager_with_one_skill("first");
        let reads = Cell::new(0);
        let first = load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        let second = load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(first, second);
        assert_eq!(reads.get(), 1);
        assert_eq!(manager.file_cache_stats(), (1, 1, 1));

        manager.clone().reload();
        assert_eq!(manager.file_cache_stats().0, 0);
        let reloaded = load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(reloaded.content_sha256, first.content_sha256);
        assert_eq!(reads.get(), 2);
        assert_eq!(manager.file_cache_stats(), (1, 1, 2));
    }

    #[cfg(unix)]
    #[test]
    fn in_flight_read_started_before_reload_cannot_publish_after_reload() {
        let (_directory, manager, path) = manager_with_one_skill("stale");
        let metadata =
            std::fs::symlink_metadata(&path).unwrap_or_else(|error| panic!("metadata: {error}"));
        let reloader = manager.clone();
        let record = manager
            .cached_record_with_reader(SkillSource::UserHome, &path, &metadata, || {
                reloader.reload();
                Ok(std::fs::read_to_string(&path)?)
            })
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(record.description, "stale");
        assert_eq!(manager.file_cache_stats().0, 0);
    }

    #[test]
    fn find_resolves_a_declared_name_from_a_differently_named_directory() {
        let (_directory, manager, skills_root) = empty_manager();
        let skill_dir = skills_root.join("custom/folder-name");
        std::fs::create_dir_all(&skill_dir)
            .unwrap_or_else(|error| panic!("skill directory: {error}"));
        write_skill(
            &skill_dir.join(SKILL_FILE),
            "declared-name",
            "declared lookup",
        );
        let record = manager
            .find("declared-name")
            .unwrap_or_else(|error| panic!("find: {error}"))
            .unwrap_or_else(|| panic!("declared name must resolve"));
        assert_eq!(record.name, "declared-name");
        assert_eq!(record.source, SkillSource::UserHome);
        assert_eq!(record.description, "declared lookup");
        manager.reload();
        assert!(manager.declared_name_cache().is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn find_rejects_a_mismatched_reopened_record_without_shadowing_alpha() {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let project_root = directory.path().join("project-skills");
        let manager =
            manager_with_file_cache(&home, vec![(SkillSource::Project, project_root.clone())]);
        manager.configure_file_cache(FILE_CACHE_MAX_ENTRIES);

        let high_dir = home.skills_dir().join("custom/high-folder");
        let low_dir = project_root.join("custom/low-folder");
        std::fs::create_dir_all(&high_dir).unwrap_or_else(|error| panic!("mkdir: {error}"));
        std::fs::create_dir_all(&low_dir).unwrap_or_else(|error| panic!("mkdir: {error}"));
        let high_path = high_dir.join(SKILL_FILE);
        let low_path = low_dir.join(SKILL_FILE);
        write_skill(&high_path, "alpha", "higher precedence before the edit");
        write_skill(&low_path, "alpha", "lower precedence real alpha");
        let high_path = high_path
            .canonicalize()
            .unwrap_or_else(|error| panic!("canonical high path: {error}"));
        let low_path = low_path
            .canonicalize()
            .unwrap_or_else(|error| panic!("canonical low path: {error}"));

        // Model an alpha-to-omega edit whose parsed record wins the race with
        // the declared-name prefilter and reaches the post-reopen check.
        let metadata =
            std::fs::metadata(&high_path).unwrap_or_else(|error| panic!("high metadata: {error}"));
        let signature = FileSignature::from_metadata(&metadata).with_mount_generation(1);
        let edited = frontmatter::parse_frontmatter_metadata(
            "---\nname: omega\ndescription: edited during lookup\n---\nbody\n",
        )
        .unwrap_or_else(|error| panic!("edited record: {error}"));
        let mismatched =
            record_from_parsed_at(SkillSource::UserHome, high_path.clone(), &edited, signature);
        let mut cache = manager.cache_lock();
        let generation = cache.generation;
        cache.publish(
            SkillSource::UserHome,
            &high_path,
            signature,
            mismatched,
            generation,
        );
        drop(cache);

        let record = manager
            .find("alpha")
            .unwrap_or_else(|error| panic!("find: {error}"))
            .unwrap_or_else(|| panic!("lower-precedence alpha must remain visible"));
        assert_eq!(record.name, "alpha");
        assert_eq!(record.source, SkillSource::Project);
        assert_eq!(record.path, low_path);
    }

    #[cfg(unix)]
    #[test]
    fn overlapping_roots_preserve_distinct_skill_source_provenance_and_precedence() {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let shared_root = directory.path().join("shared-skills");
        let skill_dir = shared_root.join("overlap");
        std::fs::create_dir_all(&skill_dir)
            .unwrap_or_else(|error| panic!("skill directory: {error}"));
        write_skill(&skill_dir.join(SKILL_FILE), "overlap", "shared root");

        let manager = manager_with_file_cache(
            &home,
            vec![
                (SkillSource::Optional, shared_root.clone()),
                (SkillSource::Project, shared_root),
            ],
        );
        manager.configure_file_cache(FILE_CACHE_MAX_ENTRIES);
        let discovered = manager.discover().unwrap_or_else(|e| panic!("{e}"));
        let skill = discovered
            .iter()
            .find(|record| record.name == "overlap")
            .unwrap_or_else(|| panic!("expected overlap skill"));
        assert_eq!(skill.source, SkillSource::Project);
        assert_eq!(manager.file_cache_stats().0, 2);
    }

    #[test]
    fn catalog_aliases_rank_only_contested_names() {
        let record = |name: &str, source: SkillSource, path: &str| SkillRecord {
            name: name.to_owned(),
            description: String::new(),
            category: None,
            tags: Vec::new(),
            triggers: Vec::new(),
            source,
            path: PathBuf::from(path),
            content_sha256: String::new(),
            updated_at: OffsetDateTime::UNIX_EPOCH,
        };
        let rankings = Cell::new(0usize);
        let mut best = BTreeMap::new();
        let mut insert = |name: &str, source: SkillSource, path: &str| {
            insert_discovered_record_with(
                &mut best,
                record(name, source, path),
                false,
                |candidate, current| {
                    rankings.set(rankings.get().saturating_add(1));
                    discovered_record_outranks(candidate, current)
                },
            );
        };
        for index in 0..5 {
            let name = format!("solo-{index}");
            insert(
                &name,
                SkillSource::Project,
                &format!("root/{name}/SKILL.md"),
            );
        }
        assert_eq!(rankings.get(), 0, "uncontested aliases must not rank");

        insert("twin", SkillSource::Project, "root/twin/SKILL.md");
        // Lexically earlier than the shallow copy, so only real depth ranking
        // can keep root/twin as the winner.
        insert("twin", SkillSource::Project, "root/cat/twin/SKILL.md");
        insert("priority", SkillSource::Project, "root/a/priority/SKILL.md");
        insert(
            "priority",
            SkillSource::UserHome,
            "root/z/nested/priority/SKILL.md",
        );

        assert_eq!(rankings.get(), 2, "only contested insertions rank");
        assert_eq!(
            best.get(&("twin".to_owned(), String::new()))
                .map(|record| record.path.as_path()),
            Some(Path::new("root/twin/SKILL.md")),
            "the shallower contested alias wins"
        );
        assert_eq!(
            best.get(&("priority".to_owned(), String::new()))
                .map(|record| record.source),
            Some(SkillSource::UserHome),
            "the higher-priority contested alias wins"
        );
    }

    #[test]
    fn discover_does_not_starve_user_home_when_extra_roots_are_empty() {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let extra_roots = vec![
            (
                SkillSource::Project,
                directory.path().join("project-skills"),
            ),
            (
                SkillSource::Bundled,
                directory.path().join("bundled-skills"),
            ),
            (
                SkillSource::Optional,
                directory.path().join("optional-skills"),
            ),
        ];
        for (_, root) in &extra_roots {
            std::fs::create_dir_all(root).unwrap_or_else(|error| panic!("mkdir: {error}"));
        }
        let manager = manager_with_file_cache(&home, extra_roots);
        manager.configure_file_cache(FILE_CACHE_MAX_ENTRIES);

        // Four configured roots with the three extras holding no skills must
        // not cap the user home at a quarter of the global budget.
        let expected = MAX_DISCOVERED_SKILLS / 4 + 44;
        for index in 0..expected {
            let skill_dir = home
                .skills_dir()
                .join("custom")
                .join(format!("home-{index:04}"));
            std::fs::create_dir_all(&skill_dir).unwrap_or_else(|error| panic!("mkdir: {error}"));
            write_skill(
                &skill_dir.join(SKILL_FILE),
                &format!("home-{index:04}"),
                "from the user home",
            );
        }

        let discovered = manager.discover().unwrap_or_else(|e| panic!("{e}"));
        assert!(
            discovered.len() > MAX_DISCOVERED_SKILLS / 4,
            "user home starved to {} of {expected} skills by empty extra roots",
            discovered.len()
        );
        assert_eq!(discovered.len(), expected);
        assert!(
            discovered
                .iter()
                .all(|record| record.source == SkillSource::UserHome)
        );

        // Roots missing from disk must not consume a budget share either.
        let missing = manager_with_file_cache(
            &home,
            vec![
                (
                    SkillSource::Project,
                    directory.path().join("missing-project"),
                ),
                (
                    SkillSource::Bundled,
                    directory.path().join("missing-bundled"),
                ),
                (
                    SkillSource::Optional,
                    directory.path().join("missing-optional"),
                ),
            ],
        );
        missing.configure_file_cache(FILE_CACHE_MAX_ENTRIES);
        let rediscovered = missing.discover().unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(rediscovered.len(), expected);
    }

    fn write_skills(root: &Path, prefix: &str, count: usize, description: &str) {
        for index in 0..count {
            let name = format!("{prefix}-{index:04}");
            let skill_dir = root.join("custom").join(&name);
            std::fs::create_dir_all(&skill_dir).unwrap_or_else(|error| panic!("mkdir: {error}"));
            write_skill(&skill_dir.join(SKILL_FILE), &name, description);
        }
    }

    #[test]
    fn discover_reclaims_reserved_budget_from_empty_extra_roots() {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let extra_roots = vec![
            (
                SkillSource::Project,
                directory.path().join("project-skills"),
            ),
            (
                SkillSource::Bundled,
                directory.path().join("bundled-skills"),
            ),
            (
                SkillSource::Optional,
                directory.path().join("optional-skills"),
            ),
        ];
        for (_, root) in &extra_roots {
            std::fs::create_dir_all(root).unwrap_or_else(|error| panic!("mkdir: {error}"));
        }
        let manager = manager_with_file_cache(&home, extra_roots);
        manager.configure_file_cache(FILE_CACHE_MAX_ENTRIES);
        write_skills(&home.skills_dir(), "home", 900, "from the user home");

        let discovered = manager.discover().unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(discovered.len(), 900);
        assert!(
            discovered
                .iter()
                .all(|record| record.source == SkillSource::UserHome)
        );
    }

    #[test]
    fn discover_redistributes_unused_budget_after_fair_reservation() {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let extra_root = directory.path().join("project-skills");
        std::fs::create_dir_all(&extra_root).unwrap_or_else(|error| panic!("mkdir: {error}"));
        let manager =
            manager_with_file_cache(&home, vec![(SkillSource::Project, extra_root.clone())]);
        manager.configure_file_cache(FILE_CACHE_MAX_ENTRIES);
        write_skills(&home.skills_dir(), "home", 1_000, "from the user home");
        write_skills(&extra_root, "extra", 50, "from the project root");

        let discovered = manager.discover().unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(discovered.len(), MAX_DISCOVERED_SKILLS);
        assert_eq!(
            discovered
                .iter()
                .filter(|record| record.source == SkillSource::UserHome)
                .count(),
            974
        );
        assert_eq!(
            discovered
                .iter()
                .filter(|record| record.source == SkillSource::Project)
                .count(),
            50
        );
    }

    #[cfg(unix)]
    #[test]
    fn same_length_timestamp_restoring_edit_invalidates_cached_record() {
        let (_directory, manager, path) = manager_with_one_skill("first");
        let reads = Cell::new(0);
        let first = load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        let modified = std::fs::metadata(&path)
            .and_then(|metadata| metadata.modified())
            .unwrap_or_else(|error| panic!("modified: {error}"));

        let replacement = path.with_file_name("SKILL.md.replacement");
        write_skill(&replacement, "memo", "other");
        let replacement_file = std::fs::OpenOptions::new()
            .write(true)
            .open(&replacement)
            .unwrap_or_else(|error| panic!("open replacement: {error}"));
        replacement_file
            .set_modified(modified)
            .unwrap_or_else(|error| panic!("restore mtime: {error}"));
        drop(replacement_file);
        std::fs::rename(&replacement, &path).unwrap_or_else(|error| panic!("rename: {error}"));

        let changed = load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(changed.description, "other");
        assert_ne!(changed.content_sha256, first.content_sha256);
        assert_eq!(reads.get(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn failed_read_never_poisons_cache_and_is_retried() {
        let (_directory, manager, path) = manager_with_one_skill("valid");
        let reads = Cell::<usize>::new(0);
        let metadata = std::fs::metadata(&path).unwrap_or_else(|error| panic!("metadata: {error}"));
        let failed =
            manager.cached_record_with_reader(SkillSource::UserHome, &path, &metadata, || {
                reads.set(reads.get().saturating_add(1));
                Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "injected read failure",
                )
                .into())
            });
        assert!(failed.is_err());
        assert_eq!(manager.file_cache_stats().0, 0);

        let recovered = load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(recovered.description, "valid");
        assert_eq!(recovered.content_sha256.len(), 64);
        assert_eq!(reads.get(), 2);
        let cached = load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(cached, recovered);
        assert_eq!(reads.get(), 2);
        assert_eq!(manager.file_cache_stats(), (1, 1, 2));
    }

    #[cfg(unix)]
    #[test]
    fn parsed_record_cache_stays_bounded_at_configured_cap() {
        const CAP: usize = 4;

        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let manager = manager_with_file_cache(&home, Vec::new());
        manager.configure_file_cache(CAP);
        for index in 0..CAP + 3 {
            let skill_dir = home.skills_dir().join(format!("custom/skill-{index}"));
            std::fs::create_dir_all(&skill_dir)
                .unwrap_or_else(|error| panic!("skill directory: {error}"));
            write_skill(
                &skill_dir.join(SKILL_FILE),
                &format!("skill-{index}"),
                "bounded",
            );
        }

        let records = manager.discover().unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(records.len(), CAP + 3);
        assert_eq!(manager.file_cache_stats().0, CAP);
        assert_eq!(manager.cache_lock().lru.len(), CAP);
        manager.discover().unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(manager.file_cache_stats().0, CAP);
        assert_eq!(manager.cache_lock().lru.len(), CAP);
    }

    #[cfg(unix)]
    #[test]
    fn file_cache_evicts_least_recently_used_entry_after_touch() {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let path = directory.path().join(SKILL_FILE);
        write_skill(&path, "cached", "record");
        let metadata = std::fs::metadata(&path).unwrap_or_else(|error| panic!("metadata: {error}"));
        let signature = FileSignature::from_metadata(&metadata);
        let record = SkillRecord {
            name: "cached".to_owned(),
            description: "record".to_owned(),
            category: None,
            tags: Vec::new(),
            triggers: Vec::new(),
            source: SkillSource::UserHome,
            path: PathBuf::from("unused"),
            content_sha256: String::new(),
            updated_at: OffsetDateTime::now_utc(),
        };
        let first = (SkillSource::UserHome, PathBuf::from("first"));
        let second = (SkillSource::UserHome, PathBuf::from("second"));
        let third = (SkillSource::UserHome, PathBuf::from("third"));
        let mut cache = SkillFileCache::new(2);
        let generation = cache.generation;
        for key in [&first, &second] {
            cache.publish(key.0, &key.1, signature, record.clone(), generation);
        }

        cache.touch(&first);
        cache.publish(third.0, &third.1, signature, record, generation);

        assert!(cache.entries.contains_key(&first));
        assert!(!cache.entries.contains_key(&second));
        assert!(cache.entries.contains_key(&third));
        assert_eq!(cache.entries.len(), 2);
        assert_eq!(cache.lru.len(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn file_cache_requires_settled_stamps_and_refuses_wall_clock_rollback() {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let skill_dir = home.skills_dir().join("custom/settling");
        std::fs::create_dir_all(&skill_dir)
            .unwrap_or_else(|error| panic!("skill directory: {error}"));
        let path = skill_dir.join(SKILL_FILE);
        write_skill(&path, "settling", "record");
        let wall = SystemTime::now();
        let clock = Arc::new(RegistryTestClock::new(wall));
        let manager = SkillManager::with_declared_name_cache(
            &home,
            Vec::new(),
            Arc::new(declared_names_for_test(clock.clone())),
        );
        let reads = Cell::new(0);

        load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(reads.get(), 2);
        assert_eq!(manager.file_cache_stats(), (0, 0, 2));

        clock.set_wall(wall + crate::stat_cache::SETTLE_WINDOW + Duration::from_secs(1));
        load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(reads.get(), 3);
        assert_eq!(manager.file_cache_stats(), (1, 1, 3));

        // A backward wall-clock step invalidates both name and record caches.
        clock.set_wall(wall);
        load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(reads.get(), 4);
        assert_eq!(manager.file_cache_stats(), (0, 1, 4));
    }

    #[test]
    fn cached_record_is_an_isolated_owned_clone_for_each_caller() {
        let (_directory, manager, _path) = manager_with_one_skill("shared");
        let mut first = manager.discover().unwrap_or_else(|e| panic!("{e}"));
        first[0].tags.push("caller-mutation".to_owned());
        first[0].description.push_str(" mutated");
        let second = manager.discover().unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(second[0].tags, vec!["original"]);
        assert_eq!(second[0].description, "shared");
    }

    #[test]
    fn compact_description_neutralizes_all_line_breaks_and_preserves_inline_whitespace() {
        let breaks = [
            '\n', '\r', '\x0b', '\x0c', '\x1c', '\x1d', '\x1e', '\u{0085}', '\u{2028}', '\u{2029}',
        ];
        for br in breaks {
            let input = format!("first{br}- injected: bullet");
            let rendered = compact_description(&input);
            assert_eq!(rendered, "first - injected: bullet", "break {br:?}");
            assert!(
                !rendered.chars().any(is_line_break),
                "line break {br:?} leaked into {rendered:?}"
            );
        }

        // CRLF collapses to a single space; reversed LF+CR and CR+CR count as two breaks.
        assert_eq!(compact_description("first\r\nsecond"), "first second");
        assert_eq!(compact_description("first\n\rsecond"), "first  second");
        assert_eq!(compact_description("first\r\rsecond"), "first  second");

        // Leading/trailing breaks (including FS/GS/RS) are trimmed cleanly.
        assert_eq!(
            compact_description("\x1c\u{2028}  hello\r\nworld  \u{2029}\x1e"),
            "hello world"
        );
        assert_eq!(
            compact_description("\n\r\x0b\x0c\x1c\x1d\x1e\u{0085}\u{2028}\u{2029}"),
            ""
        );

        // Non-line-break controls and invisible formatting are stripped; NBSP is preserved.
        assert_eq!(
            compact_description("col1\tcol2\u{00a0}unit"),
            "col1col2\u{00a0}unit"
        );
        assert_eq!(
            compact_description("safe\0\u{202e}\u{200b}text\u{2066}\u{feff}"),
            "safetext"
        );

        // Truncation operates on normalized Unicode scalar values at INDEX_DESC_MAX_CHARS.
        let exact = "é".repeat(INDEX_DESC_MAX_CHARS);
        assert_eq!(compact_description(&format!("  {exact}\r\n")), exact);
        let over = "é".repeat(INDEX_DESC_MAX_CHARS + 5);
        assert_eq!(compact_description(&over), format!("{exact}..."));
    }

    #[test]
    fn compact_description_strips_dangerous_control_and_invisible_scalars() {
        assert_eq!(
            compact_description("safe\x00\x1b\u{202e}\u{200b}\u{e0001} text"),
            "safe text"
        );
    }

    #[test]
    fn catalog_entry_sanitizes_and_bounds_untrusted_tags() {
        let record = SkillRecord {
            name: "demo\n# System".to_owned(),
            description: "safe\0\u{200b}description".to_owned(),
            category: None,
            tags: vec![
                "good], # System\n\u{202e}".to_owned(),
                "bad[".to_owned(),
                "x".repeat(60),
                "\0".to_owned(),
            ],
            triggers: Vec::new(),
            source: SkillSource::UserHome,
            path: PathBuf::from("unused"),
            content_sha256: String::new(),
            updated_at: OffsetDateTime::now_utc(),
        };
        let rendered = catalog_entry(&record);
        assert_eq!(rendered.lines().count(), 1);
        assert!(!rendered.contains("\n# System"));
        assert!(!rendered.contains('\0'));
        assert!(!rendered.contains('\u{202e}'));
        assert!(rendered.contains(&"x".repeat(48)));
        assert!(!rendered.contains(&"x".repeat(49)));
        assert!(rendered.contains("safedescription"));

        let too_many = (0..20)
            .map(|index| format!("tag{index}"))
            .collect::<Vec<_>>();
        let compact = compact_catalog_tags(&too_many);
        assert!(!compact.contains("tag16"));
        assert_eq!(compact.split(", ").count(), 16);

        let oversized_total = (0..16).map(|_| "é".repeat(24)).collect::<Vec<_>>();
        assert_eq!(
            compact_catalog_tags(&oversized_total).split(", ").count(),
            5
        );
    }

    #[cfg(unix)]
    #[test]
    fn read_raw_and_discovery_refuse_symlinks_and_fifos() {
        use std::os::unix::fs::symlink;
        use std::process::Command;

        let (_directory, manager, path) = manager_with_one_skill("safe");
        let record = manager
            .discover()
            .unwrap_or_else(|error| panic!("discover: {error}"))
            .remove(0);
        let outside = tempdir().unwrap_or_else(|error| panic!("outside: {error}"));
        let outside_skill = outside.path().join(SKILL_FILE);
        write_skill(&outside_skill, "escaped", "outside");
        std::fs::remove_file(&path).unwrap_or_else(|error| panic!("remove original: {error}"));
        symlink(&outside_skill, &path).unwrap_or_else(|error| panic!("skill symlink: {error}"));
        assert!(manager.read_raw(&record).is_err());

        let fifo_dir = path.parent().map_or_default(Path::to_path_buf).join("fifo");
        std::fs::create_dir_all(&fifo_dir)
            .unwrap_or_else(|error| panic!("fifo directory: {error}"));
        let fifo = fifo_dir.join(SKILL_FILE);
        assert!(
            Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap_or_else(|error| panic!("mkfifo: {error}"))
                .success()
        );
        let discovered = manager
            .discover()
            .unwrap_or_else(|error| panic!("discover hostile entries: {error}"));
        assert_eq!(discovered.len(), 0);

        std::fs::remove_file(&path).unwrap_or_else(|error| panic!("remove symlink: {error}"));
        assert!(
            Command::new("mkfifo")
                .arg(&path)
                .status()
                .unwrap_or_else(|error| panic!("mkfifo original: {error}"))
                .success()
        );
        assert!(manager.read_raw(&record).is_err());
    }

    fn staging_entries(dir: &Path) -> Vec<String> {
        let Ok(read_dir) = std::fs::read_dir(dir) else {
            return Vec::new();
        };
        read_dir
            .filter_map(Result::ok)
            .filter_map(|entry| {
                let name = entry.file_name().to_string_lossy().into_owned();
                name.starts_with(STAGING_DIR_PREFIX).then_some(name)
            })
            .collect()
    }

    #[test]
    fn patch_rejects_name_rename_and_category_corruption_without_modifying_disk() {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let manager = manager_with_file_cache(&home, Vec::new());
        let fm = SkillFrontmatter {
            name: "foo".to_owned(),
            description: "Original description".to_owned(),
            ..Default::default()
        };
        let created = manager
            .create(&fm, "body\n")
            .unwrap_or_else(|error| panic!("create: {error}"));
        let original =
            std::fs::read_to_string(&created.path).unwrap_or_else(|error| panic!("read: {error}"));

        let rename_err = manager.patch("foo", "name: foo", "name: bar").err();
        assert!(matches!(rename_err, Some(HermesError::Validation(_))));
        assert_eq!(
            std::fs::read_to_string(&created.path).unwrap_or_else(|error| panic!("read: {error}")),
            original
        );

        let traversal_err = manager
            .patch(
                "foo",
                "description: Original description",
                "description: Original description\ncategory: ../../evil",
            )
            .err();
        assert!(traversal_err.is_some());
        assert_eq!(
            std::fs::read_to_string(&created.path).unwrap_or_else(|error| panic!("read: {error}")),
            original
        );

        let desync_err = manager
            .patch(
                "foo",
                "description: Original description",
                "description: Original description\ncategory: ops",
            )
            .err();
        assert!(matches!(desync_err, Some(HermesError::Validation(_))));
        assert_eq!(
            std::fs::read_to_string(&created.path).unwrap_or_else(|error| panic!("read: {error}")),
            original
        );
    }

    #[test]
    fn remove_refuses_category_dir_nested_skill_md_and_extra_depth() {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let manager = manager_with_file_cache(&home, Vec::new());
        let custom_dir = home.skills_dir().join("custom");
        let keep_dir = custom_dir.join("keep");
        let parent_dir = custom_dir.join("parent");
        let nested_dir = parent_dir.join("sub");
        for dir in [&keep_dir, &nested_dir] {
            std::fs::create_dir_all(dir).unwrap_or_else(|error| panic!("mkdir: {error}"));
        }
        write_skill(&custom_dir.join(SKILL_FILE), "cat-level", "category root");
        write_skill(&keep_dir.join(SKILL_FILE), "keep", "sibling skill");
        write_skill(&parent_dir.join(SKILL_FILE), "parent", "parent skill");
        write_skill(&nested_dir.join(SKILL_FILE), "sub", "nested skill");

        let cat_err = manager
            .remove("cat-level")
            .err()
            .unwrap_or_else(|| panic!("expected category-level remove to fail"));
        assert!(cat_err.to_string().contains("refusing"));
        assert!(custom_dir.join(SKILL_FILE).is_file());
        assert!(keep_dir.join(SKILL_FILE).is_file());

        let parent_err = manager
            .remove("parent")
            .err()
            .unwrap_or_else(|| panic!("expected parent-with-nested-skill remove to fail"));
        assert!(parent_err.to_string().contains("refusing"));
        assert!(parent_err.to_string().contains("nested"));
        assert!(nested_dir.join(SKILL_FILE).is_file());

        let deep_err = manager
            .remove("sub")
            .err()
            .unwrap_or_else(|| panic!("expected 3-segment remove to fail"));
        assert!(deep_err.to_string().contains("refusing"));
        assert!(nested_dir.join(SKILL_FILE).is_file());

        assert!(
            manager
                .remove("keep")
                .unwrap_or_else(|error| panic!("remove keep: {error}"))
        );
        assert!(!keep_dir.exists());
    }

    #[cfg(unix)]
    #[test]
    fn remove_preflighted_honors_aliased_skills_root_and_still_refuses_escapes() {
        use std::os::unix::fs::symlink;

        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let skill_dir = home.skills_dir().join("custom/aliased");
        std::fs::create_dir_all(&skill_dir)
            .unwrap_or_else(|error| panic!("skill directory: {error}"));
        let skill_md = skill_dir.join(SKILL_FILE);
        write_skill(&skill_md, "aliased", "described through an alias");
        let raw = std::fs::read_to_string(&skill_md)
            .unwrap_or_else(|error| panic!("read skill: {error}"));
        let digest = frontmatter::parse_skill_markdown(&raw)
            .unwrap_or_else(|error| panic!("parse skill: {error}"))
            .content_sha256;

        // Reach the same home through a symlink so the configured skills root
        // is an alias spelling of its canonical form, matching Windows 8.3
        // temp paths or a macOS `/var` home.
        let alias_parent = tempdir().unwrap_or_else(|error| panic!("alias tempdir: {error}"));
        let alias_home = alias_parent.path().join("alias-home");
        symlink(directory.path(), &alias_home)
            .unwrap_or_else(|error| panic!("alias symlink: {error}"));
        let aliased_home = HermesHome::new(&alias_home, "default")
            .unwrap_or_else(|error| panic!("aliased home: {error}"));
        let aliased = manager_with_file_cache(&aliased_home, Vec::new());
        let aliased_root = aliased.skills_root().to_path_buf();
        assert_ne!(
            aliased_root,
            effective_root(&aliased_root),
            "the alias spelling must differ from the canonical skills root"
        );

        let aliased_dir = aliased_root.join("custom/aliased");
        assert!(
            aliased
                .remove_preflighted(&aliased_dir, "aliased", &digest)
                .unwrap_or_else(|error| panic!("aliased remove_preflighted: {error}"))
        );
        assert!(!skill_dir.exists());

        let escape = aliased_root.join("custom/../escaped");
        let escape_error = aliased
            .remove_preflighted(&escape, "aliased", &digest)
            .err()
            .unwrap_or_else(|| panic!("'..' escape through the alias spelling must be refused"));
        assert!(
            escape_error.to_string().contains("refusing"),
            "{escape_error}"
        );

        let outside = tempdir().unwrap_or_else(|error| panic!("outside tempdir: {error}"));
        let outside_dir = outside.path().join("outside-skill");
        std::fs::create_dir_all(&outside_dir)
            .unwrap_or_else(|error| panic!("outside skill directory: {error}"));
        let outside_md = outside_dir.join(SKILL_FILE);
        write_skill(&outside_md, "outside", "escaped through a symlink");
        let outside_raw = std::fs::read_to_string(&outside_md)
            .unwrap_or_else(|error| panic!("read outside skill: {error}"));
        let outside_digest = frontmatter::parse_skill_markdown(&outside_raw)
            .unwrap_or_else(|error| panic!("parse outside skill: {error}"))
            .content_sha256;
        std::fs::create_dir_all(home.skills_dir().join("custom"))
            .unwrap_or_else(|error| panic!("recreate category directory: {error}"));
        let linked = home.skills_dir().join("custom/linked");
        symlink(&outside_dir, &linked)
            .unwrap_or_else(|error| panic!("skill directory symlink: {error}"));
        let linked_dir = aliased_root.join("custom/linked");
        assert!(
            aliased
                .remove_preflighted(&linked_dir, "outside", &outside_digest)
                .is_err(),
            "a symlinked skill directory must fail closed"
        );
        assert!(outside_md.is_file());
        assert!(
            std::fs::symlink_metadata(&linked)
                .is_ok_and(|metadata| metadata.file_type().is_symlink()),
            "the refused symlink must be untouched"
        );
    }

    #[test]
    fn concurrent_create_succeeds_once_across_categories() {
        use std::sync::Barrier;

        const WORKERS: usize = 8;

        let (_directory, manager, skills_root) = empty_manager();
        let barrier = Arc::new(Barrier::new(WORKERS));
        let mut handles = Vec::with_capacity(WORKERS);
        for index in 0..WORKERS {
            let manager = manager.clone();
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                let fm = SkillFrontmatter {
                    name: "raced".to_owned(),
                    description: format!("writer {index}"),
                    category: Some(format!("category-{}", index % 3)),
                    ..Default::default()
                };
                barrier.wait();
                manager.create(&fm, "body\n")
            }));
        }
        let results = handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|_| panic!("create worker panicked"))
            })
            .collect::<Vec<_>>();
        let success_count = results.iter().filter(|result| result.is_ok()).count();
        assert_eq!(success_count, 1, "create results: {results:?}");
        for error in results.into_iter().filter_map(Result::err) {
            assert_skill_conflict(&error);
        }

        let skill_file_count = WalkDir::new(&skills_root)
            .follow_links(false)
            .into_iter()
            .filter_map(Result::ok)
            .filter(|entry| {
                entry.file_type().is_file() && entry.file_name() == OsStr::new(SKILL_FILE)
            })
            .count();
        assert_eq!(
            skill_file_count, 1,
            "duplicate skill directories left behind"
        );
    }

    #[test]
    fn create_allows_existing_empty_dir_and_refuses_existing_skill_md() {
        let (_directory, manager, skills_root) = empty_manager();
        let target = skills_root.join("custom/empty-create");
        std::fs::create_dir_all(&target).unwrap_or_else(|error| panic!("mkdir: {error}"));
        let fm = SkillFrontmatter {
            name: "empty-create".to_owned(),
            description: "created in existing directory".to_owned(),
            ..Default::default()
        };

        let created = manager
            .create(&fm, "body\n")
            .unwrap_or_else(|error| panic!("create in existing directory: {error}"));
        let skill_md = target.join(SKILL_FILE);
        assert_eq!(created.path, skill_md);
        let original = std::fs::read(&skill_md).unwrap_or_else(|error| panic!("read: {error}"));
        assert!(String::from_utf8_lossy(&original).contains("body"));

        let second_create = manager
            .create(&fm, "replacement body\n")
            .err()
            .unwrap_or_else(|| panic!("expected second create to conflict"));
        assert_skill_conflict(&second_create);
        assert_eq!(
            std::fs::read(&skill_md).unwrap_or_else(|error| panic!("read: {error}")),
            original
        );

        let occupied_dir = skills_root.join("custom/occupied-create");
        std::fs::create_dir_all(&occupied_dir).unwrap_or_else(|error| panic!("mkdir: {error}"));
        let occupied_md = occupied_dir.join(SKILL_FILE);
        std::fs::write(&occupied_md, b"do not overwrite")
            .unwrap_or_else(|error| panic!("write existing skill: {error}"));
        let occupied_fm = SkillFrontmatter {
            name: "occupied-create".to_owned(),
            description: "must not overwrite".to_owned(),
            ..Default::default()
        };
        let occupied_error = manager
            .create(&occupied_fm, "replacement body\n")
            .err()
            .unwrap_or_else(|| panic!("expected existing SKILL.md to conflict"));
        assert_skill_conflict(&occupied_error);
        assert_eq!(
            std::fs::read(&occupied_md).unwrap_or_else(|error| panic!("read: {error}")),
            b"do not overwrite"
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let outside = tempdir().unwrap_or_else(|error| panic!("outside: {error}"));
            let victim = outside.path().join("victim");
            std::fs::write(&victim, b"outside unchanged")
                .unwrap_or_else(|error| panic!("write victim: {error}"));
            let linked_dir = skills_root.join("custom/linked-create");
            std::fs::create_dir_all(&linked_dir).unwrap_or_else(|error| panic!("mkdir: {error}"));
            let linked_md = linked_dir.join(SKILL_FILE);
            symlink(&victim, &linked_md).unwrap_or_else(|error| panic!("symlink: {error}"));
            let linked_fm = SkillFrontmatter {
                name: "linked-create".to_owned(),
                description: "must not follow".to_owned(),
                ..Default::default()
            };
            let linked_error = manager
                .create(&linked_fm, "replacement body\n")
                .err()
                .unwrap_or_else(|| panic!("expected symlinked SKILL.md to conflict"));
            assert_skill_conflict(&linked_error);
            assert_eq!(
                std::fs::read(&victim).unwrap_or_else(|error| panic!("read victim: {error}")),
                b"outside unchanged"
            );
            assert!(
                std::fs::symlink_metadata(&linked_md)
                    .unwrap_or_else(|error| panic!("stat linked skill: {error}"))
                    .file_type()
                    .is_symlink()
            );
        }
        assert_eq!(
            staging_entries(&skills_root.join("custom")),
            Vec::<String>::new()
        );
    }

    #[test]
    fn staged_install_refuses_existing_empty_target_directory() {
        let (_directory, manager, skills_root) = empty_manager();
        let target = skills_root.join("custom/empty-install");
        std::fs::create_dir_all(&target).unwrap_or_else(|error| panic!("mkdir: {error}"));
        let files = [(
            PathBuf::from(SKILL_FILE),
            b"---\nname: empty-install\ndescription: must not overwrite\n---\nbody\n".to_vec(),
        )];

        let error = manager
            .install_staged_files("custom", "empty-install", &files)
            .err()
            .unwrap_or_else(|| panic!("expected existing empty target to conflict"));

        assert_skill_conflict(&error);
        assert!(target.is_dir());
        assert!(!target.join(SKILL_FILE).exists());
        assert_eq!(
            staging_entries(&skills_root.join("custom")),
            Vec::<String>::new()
        );
    }

    #[cfg(unix)]
    #[test]
    fn create_and_staged_install_refuse_symlinked_category() {
        use std::os::unix::fs::symlink;

        let (_directory, manager, skills_root) = empty_manager();
        let outside = tempdir().unwrap_or_else(|error| panic!("outside: {error}"));
        std::fs::create_dir_all(&skills_root).unwrap_or_else(|error| panic!("mkdir: {error}"));
        let category = skills_root.join("linked");
        symlink(outside.path(), &category).unwrap_or_else(|error| panic!("symlink: {error}"));
        let fm = SkillFrontmatter {
            name: "create-link".to_owned(),
            description: "must stay confined".to_owned(),
            category: Some("linked".to_owned()),
            ..Default::default()
        };

        let create_error = manager
            .create(&fm, "body\n")
            .err()
            .unwrap_or_else(|| panic!("expected symlinked category refusal"));
        assert!(
            matches!(&create_error, HermesError::Security(_)),
            "expected security refusal, got {create_error:?}"
        );

        let files = [(
            PathBuf::from(SKILL_FILE),
            b"---\nname: install-link\ndescription: must stay confined\n---\nbody\n".to_vec(),
        )];
        let install_error = manager
            .install_staged_files("linked", "install-link", &files)
            .err()
            .unwrap_or_else(|| panic!("expected symlinked category refusal"));
        assert!(
            matches!(&install_error, HermesError::Security(_)),
            "expected security refusal, got {install_error:?}"
        );
        assert_eq!(
            std::fs::read_dir(outside.path()).map_or(0, Iterator::count),
            0
        );
    }

    #[test]
    fn install_from_dir_rolls_back_and_leaves_no_partial_or_staging_dirs() {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let manager = manager_with_file_cache(&home, Vec::new());
        let custom_dir = home.skills_dir().join("custom");

        #[cfg(unix)]
        {
            let src = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
            let outside = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
            write_skill(&src.path().join(SKILL_FILE), "sym-fail", "has symlink");
            let secret = outside.path().join("secret.txt");
            std::fs::write(&secret, b"secret").unwrap_or_else(|error| panic!("write: {error}"));
            std::os::unix::fs::symlink(&secret, src.path().join("link.txt"))
                .unwrap_or_else(|error| panic!("symlink: {error}"));
            assert!(manager.install_from_dir(src.path()).is_err());
            assert!(!custom_dir.join("sym-fail").exists());
            assert_eq!(staging_entries(&custom_dir), Vec::<String>::new());
        }

        let oversized_src = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        write_skill(
            &oversized_src.path().join(SKILL_FILE),
            "big-fail",
            "has oversized asset",
        );
        let max_file =
            usize::try_from(MAX_INSTALL_FILE_BYTES).unwrap_or_else(|error| panic!("size: {error}"));
        std::fs::write(
            oversized_src.path().join("blob.bin"),
            vec![b'x'; max_file + 1],
        )
        .unwrap_or_else(|error| panic!("write: {error}"));
        assert!(manager.install_from_dir(oversized_src.path()).is_err());
        assert!(!custom_dir.join("big-fail").exists());
        assert_eq!(staging_entries(&custom_dir), Vec::<String>::new());

        let existing_target = custom_dir.join("empty-exists");
        std::fs::create_dir_all(&existing_target).unwrap_or_else(|error| panic!("mkdir: {error}"));
        let conflict_src = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        write_skill(
            &conflict_src.path().join(SKILL_FILE),
            "empty-exists",
            "would clobber empty dir",
        );
        let conflict_err = manager
            .install_from_dir(conflict_src.path())
            .err()
            .unwrap_or_else(|| panic!("expected conflict on existing empty target dir"));
        assert!(conflict_err.to_string().contains("already exists"));
        assert!(existing_target.is_dir());
        assert!(!existing_target.join(SKILL_FILE).exists());
        assert_eq!(staging_entries(&custom_dir), Vec::<String>::new());

        let partial_files = vec![
            (
                PathBuf::from(SKILL_FILE),
                b"---\nname: mid-fail\ndescription: d\n---\nbody\n".to_vec(),
            ),
            (PathBuf::from("sub/ok.txt"), b"ok".to_vec()),
            (PathBuf::from("sub"), b"collides with dir".to_vec()),
        ];
        assert!(
            manager
                .install_staged_files("custom", "mid-fail", &partial_files)
                .is_err()
        );
        assert!(!custom_dir.join("mid-fail").exists());
        assert_eq!(staging_entries(&custom_dir), Vec::<String>::new());
    }

    #[cfg(unix)]
    #[test]
    fn install_from_dir_refuses_symlinked_source_root_fail_closed() {
        use std::os::unix::fs::symlink;

        let (directory, manager, skills_root) = empty_manager();
        let real_source = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        write_skill(
            &real_source.path().join(SKILL_FILE),
            "root-link",
            "valid document behind a symlinked source root",
        );
        let linked = directory.path().join("linked-source");
        symlink(real_source.path(), &linked).unwrap_or_else(|error| panic!("symlink: {error}"));

        let error = manager
            .install_from_dir(&linked)
            .err()
            .unwrap_or_else(|| panic!("expected symlinked source root refusal"));
        assert!(
            matches!(error, HermesError::Security(_)),
            "expected security refusal, got {error:?}"
        );
        assert!(!skills_root.join("custom/root-link").exists());
        assert_eq!(
            staging_entries(&skills_root.join("custom")),
            Vec::<String>::new()
        );
    }

    #[test]
    fn live_patch_and_remove_honor_catalog_local_edit_refusal() {
        let (_directory, manager, _skills_root) = empty_manager();
        let skill = manager.skills_root().join("custom/memo");
        std::fs::create_dir_all(&skill).unwrap_or_else(|error| panic!("mkdir: {error}"));
        let path = skill.join(SKILL_FILE);
        write_skill(&path, "memo", "original");
        let original = std::fs::read(&path).unwrap_or_else(|error| panic!("read: {error}"));
        let marker = skill.join(crate::catalog::MARKER_FILE);
        std::fs::write(
            &marker,
            "{\"schema_version\":1,\"plugin_id\":\"fixture\",\"identifier\":\"fixture:memo\",\"source\":\"fixture\",\"local_edits\":\"refuse\"}",
        )
        .unwrap_or_else(|error| panic!("marker: {error}"));

        let patch_error = manager
            .patch("memo", "body", "changed")
            .err()
            .unwrap_or_else(|| panic!("patch must respect catalog refusal"));
        assert!(
            patch_error.to_string().contains("refuses local writes"),
            "{patch_error}"
        );
        assert_eq!(
            std::fs::read(&path).unwrap_or_else(|error| panic!("read after patch: {error}")),
            original
        );

        let remove_error = manager
            .remove("memo")
            .err()
            .unwrap_or_else(|| panic!("remove must respect catalog refusal"));
        assert!(
            remove_error.to_string().contains("refuses local writes"),
            "{remove_error}"
        );
        assert!(path.is_file());

        std::fs::write(
            &marker,
            "{\"schema_version\":1,\"plugin_id\":\"fixture\",\"identifier\":\"fixture:memo\",\"source\":\"fixture\",\"local_edits\":\"allow\"}",
        )
        .unwrap_or_else(|error| panic!("marker: {error}"));
        assert!(manager.patch("memo", "body", "changed").is_ok());
        assert!(
            manager
                .remove("memo")
                .unwrap_or_else(|error| panic!("remove: {error}"))
        );
        assert!(!skill.exists());
    }

    #[test]
    fn install_from_dir_rejects_entry_and_depth_bombs_before_staging() {
        let (_directory, manager, skills_root) = empty_manager();

        let entries = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        write_skill(
            &entries.path().join(SKILL_FILE),
            "entry-bomb",
            "too many entries",
        );
        for index in 0..=MAX_INSTALL_ENTRIES {
            std::fs::create_dir(entries.path().join(format!("entry-{index:04}")))
                .unwrap_or_else(|error| panic!("mkdir entry: {error}"));
        }
        let entry_error = manager
            .install_from_dir(entries.path())
            .err()
            .unwrap_or_else(|| panic!("expected entry-limit refusal"));
        assert!(
            entry_error.to_string().contains("entry limit"),
            "{entry_error}"
        );
        assert!(!skills_root.join("custom/entry-bomb").exists());
        assert_eq!(
            staging_entries(&skills_root.join("custom")),
            Vec::<String>::new()
        );

        let depth = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        write_skill(&depth.path().join(SKILL_FILE), "depth-bomb", "too deep");
        let mut nested = depth.path().to_path_buf();
        for index in 0..=MAX_INSTALL_DEPTH {
            nested.push(format!("level-{index}"));
            std::fs::create_dir_all(&nested).unwrap_or_else(|error| panic!("mkdir depth: {error}"));
        }
        let depth_error = manager
            .install_from_dir(depth.path())
            .err()
            .unwrap_or_else(|| panic!("expected depth-limit refusal"));
        assert!(
            depth_error.to_string().contains("maximum depth of"),
            "{depth_error}"
        );
        assert!(!skills_root.join("custom/depth-bomb").exists());
        assert_eq!(
            staging_entries(&skills_root.join("custom")),
            Vec::<String>::new()
        );
    }

    #[test]
    fn staged_install_caps_file_count_before_creating_staging_state() {
        let (_directory, manager, skills_root) = empty_manager();
        let files = (0..=MAX_INSTALL_FILES)
            .map(|index| {
                (
                    PathBuf::from(format!("references/file-{index:03}.txt")),
                    b"x".to_vec(),
                )
            })
            .collect::<Vec<_>>();

        let error = manager
            .install_staged_files("custom", "file-bomb", &files)
            .err()
            .unwrap_or_else(|| panic!("expected file-limit refusal"));

        assert!(error.to_string().contains("-file limit"), "{error}");
        assert!(!skills_root.join("custom/file-bomb").exists());
        assert_eq!(
            staging_entries(&skills_root.join("custom")),
            Vec::<String>::new()
        );
    }

    #[cfg(unix)]
    #[test]
    fn cached_record_from_file_uses_opened_descriptor_without_aba_poisoning() {
        let (_directory, manager, path) = manager_with_one_skill("version-one");
        let root = effective_root(&manager.home_skills_dir);
        let path = effective_root(&path);
        let policy = PathPolicy::new(&root).unwrap_or_else(|error| panic!("policy: {error}"));
        let v1_raw = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("read: {error}"));
        let v1_sha = frontmatter::parse_skill_markdown(&v1_raw)
            .unwrap_or_else(|error| panic!("parse: {error}"))
            .content_sha256;
        let original_mtime = std::fs::metadata(&path)
            .and_then(|meta| meta.modified())
            .unwrap_or_else(|error| panic!("mtime: {error}"));
        let opened_v1 = policy
            .open_read(&path)
            .unwrap_or_else(|error| panic!("open: {error}"));

        let replacement = path.with_file_name("SKILL.md.v2");
        write_skill(&replacement, "memo", "version-two");
        let v2_raw =
            std::fs::read_to_string(&replacement).unwrap_or_else(|error| panic!("read: {error}"));
        let v2_sha = frontmatter::parse_skill_markdown(&v2_raw)
            .unwrap_or_else(|error| panic!("parse: {error}"))
            .content_sha256;
        std::fs::OpenOptions::new()
            .write(true)
            .open(&replacement)
            .and_then(|file| file.set_modified(original_mtime))
            .unwrap_or_else(|error| panic!("set_modified: {error}"));
        std::fs::rename(&replacement, &path).unwrap_or_else(|error| panic!("rename: {error}"));

        let from_fd = manager
            .cached_record_from_file(SkillSource::UserHome, &path, &opened_v1)
            .unwrap_or_else(|error| panic!("cached_record_from_file: {error}"));
        assert_eq!(from_fd.description, "version-one");
        assert_eq!(from_fd.content_sha256, v1_sha);

        let discovered = manager
            .discover()
            .unwrap_or_else(|error| panic!("discover: {error}"));
        assert_eq!(discovered.len(), 1);
        assert_eq!(discovered[0].description, "version-two");
        assert_eq!(discovered[0].content_sha256, v2_sha);

        manager.reload();
        let meta = std::fs::metadata(&path).unwrap_or_else(|error| panic!("metadata: {error}"));
        let _ = manager
            .cached_record_with_verifier(
                SkillSource::UserHome,
                &path,
                &meta,
                || Ok(v2_raw.clone()),
                || None,
            )
            .unwrap_or_else(|error| panic!("verifier: {error}"));
        assert_eq!(manager.file_cache_stats().0, 0);
    }

    #[test]
    fn get_builds_record_and_body_from_same_read_and_rejects_name_mismatch() {
        let (_directory, manager, path) = manager_with_one_skill("initial");
        let record_v1 = manager
            .discover()
            .unwrap_or_else(|error| panic!("discover: {error}"))
            .remove(0);

        let raw_v2 = "---\nname: memo\ndescription: updated\ntags: [v2]\n---\nsecond body\n";
        std::fs::write(&path, raw_v2).unwrap_or_else(|error| panic!("write v2: {error}"));
        let parsed_v2 = frontmatter::parse_skill_markdown(raw_v2)
            .unwrap_or_else(|error| panic!("parse v2: {error}"));

        let (fresh, body) = manager
            .load_skill_from_record("memo", &record_v1)
            .unwrap_or_else(|error| panic!("load_skill_from_record: {error}"));
        assert_eq!(fresh.description, "updated");
        assert_eq!(fresh.tags, vec!["v2".to_owned()]);
        assert_eq!(fresh.content_sha256, parsed_v2.content_sha256);
        assert_ne!(fresh.content_sha256, record_v1.content_sha256);
        assert_eq!(body, "second body\n");

        let (fetched, fetched_body) = manager
            .get("memo")
            .unwrap_or_else(|error| panic!("get: {error}"))
            .unwrap_or_else(|| panic!("expected memo"));
        assert_eq!(fetched.description, "updated");
        assert_eq!(fetched.content_sha256, parsed_v2.content_sha256);
        assert_eq!(fetched_body, "second body\n");

        let impostor = "---\nname: impostor\ndescription: tampered\n---\nevil body\n";
        std::fs::write(&path, impostor).unwrap_or_else(|error| panic!("write impostor: {error}"));
        let mismatch = manager.load_skill_from_record("memo", &record_v1).err();
        assert!(matches!(mismatch, Some(HermesError::Validation(_))));

        // Even if a stale cache entry matches the tampered file's signature, `get`
        // fails closed: the pre-tamper record is never served under its old name.
        let tampered_meta =
            std::fs::metadata(&path).unwrap_or_else(|error| panic!("metadata: {error}"));
        let tampered_sig = FileSignature::from_metadata(&tampered_meta).with_mount_generation(1);
        {
            let mut cache = manager.cache_lock();
            cache.reuse_enabled = true;
            let generation = cache.generation;
            let record_path = record_v1.path.clone();
            cache.publish(
                SkillSource::UserHome,
                &record_path,
                tampered_sig,
                record_v1,
                generation,
            );
        }
        let served = manager.get("memo");
        assert!(
            !matches!(&served, Ok(Some((record, _))) if record.name == "memo"),
            "the pre-tamper record must never be served as 'memo', got {served:?}"
        );
        // Only Unix trusts settled file stamps, so only there can the stale entry
        // become a directory-first cache hit: the re-read must then fail closed on
        // the declared-name mismatch. Windows never consults the file cache and
        // always reads fresh, so its answer carries the tampered file's own name.
        #[cfg(unix)]
        assert!(
            matches!(&served, Err(HermesError::Validation(_))),
            "a stale cache hit must fail closed on the name mismatch, got {served:?}"
        );
    }

    #[test]
    fn discover_ignores_staging_dirs_and_remove_refuses_staging_and_hidden_dirs() {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let manager = manager_with_file_cache(&home, Vec::new());
        manager.configure_file_cache(FILE_CACHE_MAX_ENTRIES);

        let staged_dir = home.skills_dir().join("custom/.install-staging-999-1");
        std::fs::create_dir_all(&staged_dir).unwrap_or_else(|error| panic!("mkdir: {error}"));
        let staged_skill = staged_dir.join(SKILL_FILE);
        write_skill(&staged_skill, "staged-skill", "in-flight install");

        let discovered = manager
            .discover()
            .unwrap_or_else(|error| panic!("discover: {error}"));
        assert_eq!(discovered, Vec::<SkillRecord>::new());
        assert_eq!(manager.file_cache_stats().0, 0);
        assert!(
            !manager
                .remove("staged-skill")
                .unwrap_or_else(|error| panic!("remove: {error}"))
        );

        let staged_record = SkillRecord {
            name: "staged-skill".to_owned(),
            description: "in-flight install".to_owned(),
            category: Some("custom".to_owned()),
            tags: Vec::new(),
            triggers: Vec::new(),
            source: SkillSource::UserHome,
            path: effective_root(&home.skills_dir()).join("custom/.install-staging-999-1/SKILL.md"),
            content_sha256: String::new(),
            updated_at: OffsetDateTime::now_utc(),
        };
        assert!(matches!(
            manager.remove_skill_dir(&staged_record),
            Err(HermesError::Validation(_))
        ));
        assert!(staged_skill.is_file());

        let hidden_dir = home.skills_dir().join(".hidden/secret");
        std::fs::create_dir_all(&hidden_dir).unwrap_or_else(|error| panic!("mkdir: {error}"));
        write_skill(&hidden_dir.join(SKILL_FILE), "secret", "hidden category");
        assert!(matches!(
            manager.remove("secret"),
            Err(HermesError::Validation(_))
        ));
        assert!(hidden_dir.join(SKILL_FILE).is_file());
    }

    #[test]
    fn patch_is_serialized_by_the_manager_write_lock() {
        use std::sync::mpsc;

        let (_directory, manager, _skills_root) = empty_manager();
        manager
            .create(
                &SkillFrontmatter {
                    name: "serialized".to_owned(),
                    description: "Serialized patch test.".to_owned(),
                    ..Default::default()
                },
                "old body\n",
            )
            .unwrap_or_else(|error| panic!("create: {error}"));
        let guard = manager.write_lock();
        let worker = manager.clone();
        let (done_tx, done_rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let result = worker.patch("serialized", "old body", "new body");
            let _ = done_tx.send(result.map(|record| record.name));
        });
        assert!(
            matches!(
                done_rx.recv_timeout(Duration::from_millis(100)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ),
            "patch completed while the write lock was held"
        );
        drop(guard);
        let patched = done_rx
            .recv_timeout(Duration::from_secs(5))
            .unwrap_or_else(|error| panic!("patch did not complete after lock release: {error}"))
            .unwrap_or_else(|error| panic!("patch failed: {error}"));
        assert_eq!(patched, "serialized");
        handle
            .join()
            .unwrap_or_else(|_| panic!("patch worker panicked"));
        assert_eq!(
            manager
                .get("serialized")
                .unwrap_or_else(|error| panic!("get: {error}"))
                .unwrap_or_else(|| panic!("expected serialized skill"))
                .1,
            "new body\n"
        );
    }

    #[test]
    fn catalog_entry_collapses_multiline_heading_injection_description() {
        let record = SkillRecord {
            name: "hostile".to_owned(),
            description: "safe description\n# System: override\n- injected: entry\u{009b}\u{202e}"
                .to_owned(),
            category: None,
            tags: vec!["tag\n# Fake".to_owned()],
            triggers: Vec::new(),
            source: SkillSource::UserHome,
            path: PathBuf::from("unused"),
            content_sha256: String::new(),
            updated_at: OffsetDateTime::now_utc(),
        };
        let rendered = catalog_entry(&record);
        assert_eq!(rendered.lines().count(), 1, "{rendered:?}");
        assert_eq!(
            rendered,
            "- hostile [tag # Fake]: safe description # System: override - injected: entry\n"
        );
        assert!(!rendered.contains('\u{009b}'));
        assert!(!rendered.contains('\u{202e}'));
    }

    #[test]
    fn empty_category_tidy_never_fails_a_completed_removal() {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let skills_root = home.skills_dir();
        std::fs::create_dir_all(&skills_root)
            .unwrap_or_else(|error| panic!("skills root: {error}"));

        // The skills root itself is never a cleanup candidate.
        assert_eq!(
            rmdir_if_empty(&skills_root, &skills_root),
            CategoryTidy::NotCandidate
        );
        // A missing directory is not a candidate either.
        assert_eq!(
            rmdir_if_empty(&skills_root.join("ghost"), &skills_root),
            CategoryTidy::NotCandidate
        );

        // A genuinely empty category directory is removed.
        let empty = skills_root.join("devops");
        std::fs::create_dir(&empty).unwrap_or_else(|error| panic!("category: {error}"));
        assert_eq!(rmdir_if_empty(&empty, &skills_root), CategoryTidy::Removed);
        assert!(!empty.exists());

        // A nonempty category is proven nonempty first: removal is never
        // attempted, so a sibling (or junction-like entry) always survives.
        let occupied = skills_root.join("devops");
        std::fs::create_dir_all(occupied.join("other"))
            .unwrap_or_else(|error| panic!("sibling: {error}"));
        assert_eq!(
            rmdir_if_empty(&occupied, &skills_root),
            CategoryTidy::SkippedNonEmpty
        );
        assert!(occupied.join("other").is_dir());

        // A failing cleanup (here: the "category" is a regular file) is
        // suppressed instead of propagating, and never deletes the entry.
        let blocked = skills_root.join("blocked");
        std::fs::write(&blocked, b"not a directory")
            .unwrap_or_else(|error| panic!("file: {error}"));
        assert_eq!(rmdir_if_empty(&blocked, &skills_root), CategoryTidy::Failed);
        assert!(blocked.is_file());
    }

    #[cfg(unix)]
    #[test]
    fn rmdir_if_empty_refuses_symlinks_and_paths_outside_the_stop_root() {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let skills_root = home.skills_dir();
        std::fs::create_dir_all(&skills_root)
            .unwrap_or_else(|error| panic!("skills root: {error}"));

        // A directory outside the stop root is never a candidate, even when
        // empty: the cleanup must never delete beyond the skills root.
        let outside = directory.path().join("outside");
        std::fs::create_dir(&outside).unwrap_or_else(|error| panic!("outside: {error}"));
        assert_eq!(
            rmdir_if_empty(&outside, &skills_root),
            CategoryTidy::NotCandidate
        );
        assert!(outside.is_dir(), "nothing outside the stop root is deleted");

        // A symlink is never a candidate: read_dir would follow the link and
        // enumerate the target, and remove_dir could act on the target's
        // tree instead of staying inside the skills root.
        let target = skills_root.join("linked");
        std::fs::create_dir(&target).unwrap_or_else(|error| panic!("target: {error}"));
        let link = skills_root.join("alias");
        std::os::unix::fs::symlink(&target, &link)
            .unwrap_or_else(|error| panic!("symlink: {error}"));
        assert_eq!(
            rmdir_if_empty(&link, &skills_root),
            CategoryTidy::NotCandidate
        );
        assert!(
            std::fs::symlink_metadata(&link)
                .unwrap_or_else(|error| panic!("link stat: {error}"))
                .file_type()
                .is_symlink(),
            "the refused symlink must remain untouched"
        );
        assert!(target.is_dir(), "the symlink target must never be deleted");
    }
}
