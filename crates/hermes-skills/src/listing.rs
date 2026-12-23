//! Environment-gated skill listings with a verdict-validated cache.
//!
//! Discovery results are filtered by `environments:` frontmatter tags before
//! they are offered. Those verdicts can change without any file changing (a
//! selected toolset comes and goes), so a cached listing is served only while
//! every detector it was filtered with still answers the same: an environment
//! change takes effect on the very next listing, with no stale cache leak.
//!
//! One listing pass evaluates each distinct tag at most once through a shared
//! answers memo, so an environment change mid-pass cannot show one gated skill
//! while hiding another that declares an equivalent gate.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use hermes_core::HermesResult;
use serde::{Deserialize, Serialize};

use crate::frontmatter::{SkillConditions, SkillOfferGates};
use crate::registry::{SkillManager, SkillRecord};

/// Time a cached listing stays fresh while its signature and environment
/// verdicts still hold.
const DEFAULT_LISTING_TTL: Duration = Duration::from_secs(30);

/// Bound on offer-gate extractions memoized by one listing cache.
const MAX_ENVIRONMENTS_MEMO: usize = 2_048;

/// Bound on cached listing views.
const MAX_LISTING_VIEWS: usize = 64;

/// A detector answering whether one environment tag is currently active.
pub type EnvironmentDetector = Arc<dyn Fn() -> bool + Send + Sync>;

/// A detector answering whether one required application is available.
pub type AppDetector = Arc<dyn Fn() -> bool + Send + Sync>;

/// Host platform matcher used by offer-time `platforms:` gates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlatformGate {
    host: String,
}

impl PlatformGate {
    /// A matcher for the current operating system.
    #[must_use]
    pub fn new() -> Self {
        Self::for_host(host_platform())
    }

    /// A matcher pinned to an explicit host tag (useful for deterministic
    /// tests and cross-host snapshot validation).
    #[must_use]
    pub fn for_host(host: impl Into<String>) -> Self {
        Self {
            host: host.into().trim().to_lowercase(),
        }
    }

    /// The host tag this matcher compares against.
    #[must_use]
    pub fn host(&self) -> &str {
        &self.host
    }

    /// Whether any declared platform tag applies to this host.
    ///
    /// A missing or empty list matches every host. A blank entry matches every
    /// host too, mirroring the matcher's prefix comparison. Structured or
    /// scalar values that do not name this host stay hidden on every start.
    #[must_use]
    pub fn matches(&self, platforms: &[String]) -> bool {
        if platforms.is_empty() {
            return true;
        }
        platforms.iter().any(|platform| {
            let normalized = platform.trim().to_lowercase();
            let mapped = match normalized.as_str() {
                "macos" => "darwin",
                "windows" => "win32",
                other => other,
            };
            self.host.starts_with(mapped)
        })
    }
}

impl Default for PlatformGate {
    fn default() -> Self {
        Self::new()
    }
}

fn host_platform() -> &'static str {
    if cfg!(target_os = "linux") {
        "linux"
    } else if cfg!(target_os = "macos") {
        "darwin"
    } else if cfg!(target_os = "windows") {
        "win32"
    } else {
        std::env::consts::OS
    }
}

/// Registered environment/app detectors and the host facts used to evaluate
/// offer-time gates.
///
/// A recorded answer is served without consulting its detector (mirroring the
/// process-level detector cache), and an environment tag with neither a
/// recorded answer nor a detector is fail-open: treated as active, so an
/// unknown gate never hides a skill. Required applications fail closed: an
/// app that is not known to be available hides the skill.
#[derive(Default)]
pub struct EnvironmentGates {
    detectors: BTreeMap<String, EnvironmentDetector>,
    known_answers: BTreeMap<String, bool>,
    app_detectors: BTreeMap<String, AppDetector>,
    known_app_answers: BTreeMap<String, bool>,
    platform: PlatformGate,
    available_tools: Option<BTreeSet<String>>,
    available_toolsets: Option<BTreeSet<String>>,
    session_platform: Option<String>,
}

impl EnvironmentGates {
    /// Empty gates: every environment tag without a detector or recorded
    /// answer is fail-open (active), and the current host platform applies.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pin the host tag used by `platforms:` gates.
    #[must_use]
    pub fn with_platform_host(mut self, host: impl Into<String>) -> Self {
        self.platform = PlatformGate::for_host(host);
        self
    }

    /// Alias for [`Self::with_platform_host`].
    #[must_use]
    pub fn with_platform(self, host: impl Into<String>) -> Self {
        self.with_platform_host(host)
    }

    /// Replace the host tag used by `platforms:` gates.
    pub fn set_platform_host(&mut self, host: impl Into<String>) {
        self.platform = PlatformGate::for_host(host);
    }

    /// Alias for [`Self::set_platform_host`].
    pub fn set_platform(&mut self, host: impl Into<String>) {
        self.set_platform_host(host);
    }

    /// Borrow the active platform matcher.
    #[must_use]
    pub fn platform(&self) -> &PlatformGate {
        &self.platform
    }

    /// Register the detector for one environment tag (normalized to lowercase
    /// and trimmed).
    pub fn register_detector(&mut self, tag: &str, detector: EnvironmentDetector) {
        self.detectors.insert(normalize_tag(tag), detector);
    }

    /// Record the environment answer for one tag; it is served without
    /// consulting any detector.
    pub fn record_answer(&mut self, tag: &str, active: bool) {
        self.known_answers.insert(normalize_tag(tag), active);
    }

    /// Register the detector for one required application.
    pub fn register_app_detector(&mut self, app: &str, detector: AppDetector) {
        self.app_detectors.insert(normalize_tag(app), detector);
    }

    /// Record an application availability answer; it is served without
    /// consulting any detector.
    pub fn record_app_answer(&mut self, app: &str, available: bool) {
        self.known_app_answers.insert(normalize_tag(app), available);
    }

    /// Set the tool/toolset context used by `metadata.hermes` conditions.
    ///
    /// `None` means the host did not report that family, so tool conditions
    /// fail open exactly as they do when no tool context is known.
    pub fn set_tool_context(
        &mut self,
        available_tools: Option<BTreeSet<String>>,
        available_toolsets: Option<BTreeSet<String>>,
    ) {
        self.available_tools = available_tools;
        self.available_toolsets = available_toolsets;
    }

    /// Set the gateway channel used by `session_platforms` conditions.
    pub fn set_session_platform(&mut self, session_platform: Option<String>) {
        self.session_platform = session_platform
            .map(|platform| normalize_tag(&platform))
            .filter(|platform| !platform.is_empty());
    }

    /// Verdict for one normalized environment tag: a recorded answer first,
    /// then the registered detector (memoized per listing pass in
    /// `EnvironmentVerdicts`), then fail-open.
    fn detect(&mut self, tag: &str) -> bool {
        if let Some(active) = self.known_answers.get(tag) {
            return *active;
        }
        let Some(detector) = self.detectors.get(tag) else {
            return true;
        };
        detector()
    }

    fn app_available(&mut self, app: &str) -> bool {
        let normalized = normalize_tag(app);
        if let Some(available) = self.known_app_answers.get(&normalized) {
            return *available;
        }
        self.app_detectors
            .get(&normalized)
            .is_some_and(|detector| detector())
    }

    /// Whether a skill declaring `environments` is offered: true when ANY
    /// declared tag is active (absent means all). A non-empty declaration that
    /// names only blank tags stays hidden.
    ///
    /// Verdicts are memoized in `answers`, so each distinct tag is evaluated
    /// at most once per listing pass and equivalent gates can never split
    /// within one pass.
    pub fn matches(&mut self, environments: &[String], answers: &mut EnvironmentVerdicts) -> bool {
        if environments.is_empty() {
            return true;
        }
        for tag in environments {
            let tag = normalize_tag(tag);
            if tag.is_empty() {
                continue;
            }
            let active = if let Some(active) = answers.entries.get(&tag) {
                *active
            } else {
                let active = self.detect(&tag);
                answers.entries.insert(tag, active);
                active
            };
            if active {
                return true;
            }
        }
        false
    }

    /// Whether every offer-time gate on one skill applies on this host.
    ///
    /// Platform tags, environment tags, required apps, and conditional tool
    /// rules are evaluated independently, so an environment verdict can never
    /// be reused as a platform verdict (or the other way around).
    pub fn matches_offer(
        &mut self,
        gates: &SkillOfferGates,
        answers: &mut EnvironmentVerdicts,
    ) -> bool {
        if !self.platform.matches(&gates.platforms) {
            return false;
        }
        if !self.matches(&gates.environments, answers) {
            return false;
        }
        for app in &gates.requires_apps {
            if !self.app_available(app) {
                return false;
            }
        }
        self.matches_conditions(&gates.conditions)
    }

    fn matches_conditions(&self, conditions: &SkillConditions) -> bool {
        if !conditions.session_platforms.is_empty()
            && let Some(session_platform) = self.session_platform.as_deref()
            && !conditions
                .session_platforms
                .iter()
                .any(|platform| normalize_tag(platform) == session_platform)
        {
            return false;
        }
        // Each family fails open when the host did not report it. A known
        // toolsets list with an unknown tools list must not make tool-only
        // rules look unmet just because the tool set is absent, and the
        // reverse holds symmetrically.
        if let Some(toolsets) = self.available_toolsets.as_ref()
            && (conditions
                .fallback_for_toolsets
                .iter()
                .any(|toolset| toolsets.contains(toolset))
                || conditions
                    .requires_toolsets
                    .iter()
                    .any(|toolset| !toolsets.contains(toolset)))
        {
            return false;
        }
        if let Some(tools) = self.available_tools.as_ref()
            && (conditions
                .fallback_for_tools
                .iter()
                .any(|tool| tools.contains(tool))
                || conditions
                    .requires_tools
                    .iter()
                    .any(|tool| !tools.contains(tool)))
        {
            return false;
        }
        true
    }
}

fn normalize_tag(tag: &str) -> String {
    tag.trim().to_lowercase()
}

/// Per-pass memo of normalized tag to verdict, shared by every skill of one
/// listing pass.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct EnvironmentVerdicts {
    pub(crate) entries: BTreeMap<String, bool>,
}

/// One cached listing view together with the offer verdicts it was filtered
/// with.
#[derive(Debug, Clone)]
struct CachedListing {
    signature: u64,
    stored_at: Instant,
    records: Vec<SkillRecord>,
    environment_verdicts: Vec<(String, bool)>,
    platform_host: String,
}

/// Key identifying one listing view: the case-normalized disabled set.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Ord, PartialOrd)]
struct ListingKey(BTreeSet<String>);

/// Cache of offer-gated skill listings.
///
/// The cache stores each view's records together with the environment
/// verdicts it was filtered with, and serves it only while the discovery
/// signature is unchanged, the TTL is fresh, the platform host is unchanged,
/// and every recorded verdict still re-evaluates the same.
///
/// A view containing an app or context-dependent condition gate is returned
/// but never cached: those host facts can change without any skill file
/// changing, just like a context-dependent environment.
#[derive(Debug)]
pub struct SkillListingCache {
    entries: BTreeMap<ListingKey, CachedListing>,
    gates: HashMap<(PathBuf, String), SkillOfferGates>,
    ttl: Duration,
}

impl SkillListingCache {
    /// A cache with the default freshness window.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            gates: HashMap::new(),
            ttl: DEFAULT_LISTING_TTL,
        }
    }

    /// A cache with an explicit freshness window.
    #[must_use]
    pub fn with_ttl(ttl: Duration) -> Self {
        Self {
            entries: BTreeMap::new(),
            gates: HashMap::new(),
            ttl,
        }
    }

    /// Drop every cached listing view (the offer-gate memo is kept).
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Number of cached listing views.
    #[must_use]
    pub fn cached_views(&self) -> usize {
        self.entries.len()
    }

    /// The offer-gated listing of skills, served from cache only while every
    /// detector verdict it was filtered with still answers the same.
    ///
    /// # Errors
    ///
    /// Returns a [`hermes_core::HermesError`] when discovery fails.
    pub fn listing(
        &mut self,
        manager: &SkillManager,
        gates: &mut EnvironmentGates,
        disabled: Option<&[String]>,
    ) -> HermesResult<Vec<SkillRecord>> {
        let key = ListingKey(
            disabled
                .unwrap_or(&[])
                .iter()
                .map(|name| name.to_lowercase())
                .collect(),
        );
        // The signature is derived before the offer-filtered scan: a write
        // racing the scan changes the signature, so the next call re-scans
        // instead of serving a torn result.
        let discovered = manager.discover_with_disabled(disabled)?;
        let signature = listing_signature(&discovered);
        let now = Instant::now();
        let mut answers = EnvironmentVerdicts::default();
        if let Some(cached) = self.entries.get(&key) {
            let fresh = now.duration_since(cached.stored_at) < self.ttl;
            let verdicts_hold = cached.environment_verdicts.iter().all(|(tag, active)| {
                gates.matches(std::slice::from_ref(tag), &mut answers) == *active
            });
            if cached.signature == signature
                && fresh
                && cached.platform_host.as_str() == gates.platform.host()
                && verdicts_hold
            {
                // Owned clones per caller: mutating a returned record never
                // poisons the cached view.
                return Ok(cached.records.clone());
            }
        }
        let mut visible = Vec::with_capacity(discovered.len());
        let mut cacheable = true;
        for record in discovered {
            let (offer_gates, read_matched) = self.gates_of(manager, &record);
            if !read_matched || offer_gates.has_context_dependent_gate() {
                cacheable = false;
            }
            if gates.matches_offer(&offer_gates, &mut answers) {
                visible.push(record);
            }
        }
        // Bound the view cache: expired views go first, then the oldest
        // remaining view by storage time, so the cache never grows past one
        // view per distinct disabled set up to the bound.
        self.entries
            .retain(|_, view| now.duration_since(view.stored_at) < self.ttl);
        if !cacheable {
            self.entries.remove(&key);
            return Ok(visible);
        }
        while self.entries.len() >= MAX_LISTING_VIEWS {
            let oldest = self
                .entries
                .iter()
                .min_by_key(|(_, view)| view.stored_at)
                .map(|(key, _)| key.clone());
            match oldest {
                Some(key) => {
                    self.entries.remove(&key);
                }
                None => break,
            }
        }
        self.entries.insert(
            key,
            CachedListing {
                signature,
                stored_at: now,
                records: visible.clone(),
                environment_verdicts: answers.entries.into_iter().collect(),
                platform_host: gates.platform.host().to_owned(),
            },
        );
        Ok(visible)
    }

    /// Offer gates of one record plus whether the bytes read matched the
    /// listing's digest.
    ///
    /// The gates are only memoized when the bytes just read still hash to the
    /// record's `content_sha256`; a document that changed since discovery
    /// still yields the gates that were read, but never poisons the memo under
    /// the record's stale digest - a later pass over the restored bytes
    /// re-extracts instead of serving the raced read. A raced or failed read
    /// also forbids caching the rendered view.
    fn gates_of(
        &mut self,
        manager: &SkillManager,
        record: &SkillRecord,
    ) -> (SkillOfferGates, bool) {
        let key = (record.path.clone(), record.content_sha256.clone());
        if let Some(gates) = self.gates.get(&key) {
            return (gates.clone(), true);
        }
        match manager.skill_offer_gates(record) {
            Ok((gates, digest)) => {
                let matched = digest == record.content_sha256;
                if matched {
                    if self.gates.len() >= MAX_ENVIRONMENTS_MEMO {
                        self.gates.clear();
                    }
                    self.gates.insert(key, gates.clone());
                }
                (gates, matched)
            }
            Err(error) => {
                tracing::debug!(
                    path = %record.path.display(),
                    error = %error,
                    "skill offer gates could not be read; treating the skill as ungated"
                );
                (SkillOfferGates::default(), false)
            }
        }
    }
}

impl Default for SkillListingCache {
    fn default() -> Self {
        Self::new()
    }
}

/// Content-addressed signature of a listing: records are already sorted by
/// name, so the digest is deterministic for the same discovered set.
fn listing_signature(records: &[SkillRecord]) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for record in records {
        record.name.hash(&mut hasher);
        record.path.hash(&mut hasher);
        record.content_sha256.hash(&mut hasher);
        record.source.hash(&mut hasher);
        record.category.hash(&mut hasher);
    }
    hasher.finish()
}

/// Whether `value` is exactly 64 lowercase ASCII hexadecimal characters.
fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// Current on-disk skill index snapshot schema.
pub const SKILL_INDEX_SNAPSHOT_VERSION: u32 = 1;

/// Typed signature of one listed skill document.
///
/// A scan records either the digest of the bytes it actually read or the
/// error that prevented the read. Keeping the two states distinct means a
/// missing or dangling link can never be cached as an empty successful read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "state", content = "value")]
pub enum SkillManifestSignature {
    /// The listed document was read and hashed.
    Digest {
        /// SHA-256 hex digest of the bytes read.
        sha256: String,
    },
    /// The listed document could not be read.
    ReadError {
        /// Stable error class recorded by the scan.
        kind: String,
    },
}

impl SkillManifestSignature {
    /// The successful read digest, when the document was read.
    #[must_use]
    pub fn digest(&self) -> Option<&str> {
        match self {
            Self::Digest { sha256 } => Some(sha256.as_str()),
            Self::ReadError { .. } => None,
        }
    }

    /// Whether this signature is structurally valid.
    ///
    /// A digest must be exactly 64 lowercase ASCII hexadecimal characters.
    /// Read-error rows carry a stable error class and are valid as recorded.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        match self {
            Self::Digest { sha256 } => is_sha256_hex(sha256),
            Self::ReadError { .. } => true,
        }
    }
}

/// One listed document and the signature of the scan that read it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillManifestEntry {
    /// Path as listed by the scan, compared lexically rather than canonicalized.
    pub path: PathBuf,
    /// Digest or read-error signature of that exact listed path.
    pub signature: SkillManifestSignature,
}

/// One snapshot entry: catalog metadata plus the offer gates read with it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillIndexEntry {
    /// Discovered catalog record.
    pub record: SkillRecord,
    /// Platform, environment, app, and conditional gates.
    pub gates: SkillOfferGates,
}

/// Serialisable skill index snapshot.
///
/// Platform gates and environment gates are stored as separate fields and are
/// re-evaluated when the snapshot is rendered. The snapshot never stores a
/// visible/invisible verdict, so a runtime environment change takes effect on
/// the next render without rewriting the snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillIndexSnapshot {
    /// Snapshot schema version.
    pub version: u32,
    /// Entries in discovered-name order.
    pub entries: Vec<SkillIndexEntry>,
    /// Signatures of the exact listed documents the scan used.
    pub manifest: Vec<SkillManifestEntry>,
}

impl SkillIndexSnapshot {
    /// Capture the current catalog and offer gates from `manager`.
    ///
    /// # Errors
    ///
    /// Returns a [`hermes_core::HermesError`] when discovery or a gate read
    /// fails.
    pub fn capture(manager: &SkillManager, disabled: Option<&[String]>) -> HermesResult<Self> {
        let records = manager.discover_with_disabled(disabled)?;
        let mut entries = Vec::with_capacity(records.len());
        let mut manifest = Vec::with_capacity(records.len());
        for record in records {
            let (gates, digest) = manager.skill_offer_gates(&record)?;
            let signature = if digest == record.content_sha256 {
                SkillManifestSignature::Digest { sha256: digest }
            } else {
                SkillManifestSignature::ReadError {
                    kind: "document_changed_during_snapshot".to_owned(),
                }
            };
            manifest.push(SkillManifestEntry {
                path: record.path.clone(),
                signature,
            });
            entries.push(SkillIndexEntry { record, gates });
        }
        Ok(Self {
            version: SKILL_INDEX_SNAPSHOT_VERSION,
            entries,
            manifest,
        })
    }

    /// Render the snapshot under live host gates.
    ///
    /// Every platform, environment, app, and conditional verdict is evaluated
    /// fresh, so a snapshot written by one process is safe to render in
    /// another with a different host context.
    #[must_use]
    pub fn visible(&self, gates: &mut EnvironmentGates) -> Vec<SkillRecord> {
        let mut answers = EnvironmentVerdicts::default();
        self.entries
            .iter()
            .filter(|entry| gates.matches_offer(&entry.gates, &mut answers))
            .map(|entry| entry.record.clone())
            .collect()
    }

    /// Serialize the snapshot as deterministic pretty JSON.
    ///
    /// # Errors
    ///
    /// Returns a [`hermes_core::HermesError`] when serialization fails.
    pub fn to_json(&self) -> HermesResult<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Parse a snapshot, rejecting an unsupported schema version instead of
    /// reading missing gate fields as ungated, and rejecting a manifest that
    /// does not cover exactly the listed documents with well-formed digests.
    ///
    /// # Errors
    ///
    /// Returns a [`hermes_core::HermesError`] when the document is malformed,
    /// its version is not supported, or its manifest is inconsistent.
    pub fn from_json(raw: &str) -> HermesResult<Self> {
        // A published snapshot may start with a UTF-8 BOM; parse the document
        // without it instead of refusing an otherwise usable snapshot.
        let snapshot: Self =
            serde_json::from_slice(crate::revoked::strip_utf8_bom(raw.as_bytes()))?;
        if snapshot.version != SKILL_INDEX_SNAPSHOT_VERSION {
            return Err(hermes_core::HermesError::Validation(format!(
                "unsupported skill index snapshot version {}",
                snapshot.version
            )));
        }
        snapshot
            .validate_manifest()
            .map_err(hermes_core::HermesError::Validation)?;
        Ok(snapshot)
    }

    /// Validate that the manifest is a complete, well-formed record of the
    /// indexed entries.
    ///
    /// Every listed document needs exactly one manifest row for the same
    /// lexical path, duplicate rows are refused, and every digest row must be
    /// 64 lowercase ASCII hexadecimal characters. An empty or partial manifest
    /// over non-empty entries is therefore never accepted as a reusable scan.
    fn validate_manifest(&self) -> Result<(), String> {
        let mut manifest_paths = BTreeSet::new();
        for entry in &self.manifest {
            if !manifest_paths.insert(entry.path.as_path()) {
                return Err(format!(
                    "duplicate skill manifest path: {}",
                    entry.path.display()
                ));
            }
            if let SkillManifestSignature::Digest { sha256 } = &entry.signature
                && !is_sha256_hex(sha256)
            {
                return Err(format!(
                    "skill manifest digest for '{}' must be 64 lowercase hexadecimal characters",
                    entry.path.display()
                ));
            }
        }
        if self.manifest.len() != self.entries.len() {
            return Err("skill manifest must cover exactly one row per listed document".to_owned());
        }
        let mut entry_paths = BTreeSet::new();
        for entry in &self.entries {
            if !entry_paths.insert(entry.record.path.as_path()) {
                return Err(format!(
                    "duplicate listed skill path: {}",
                    entry.record.path.display()
                ));
            }
            if !manifest_paths.contains(entry.record.path.as_path()) {
                return Err(format!(
                    "skill manifest is missing listed path: {}",
                    entry.record.path.display()
                ));
            }
        }
        Ok(())
    }

    /// Whether the recorded manifest has exactly one signature per listed
    /// path, covers every indexed entry, and carries only well-formed digests.
    #[must_use]
    pub fn manifest_is_consistent(&self) -> bool {
        self.validate_manifest().is_ok()
    }

    /// Whether this snapshot can be reused: every listed path has a unique,
    /// well-formed signature and every listed document was read and hashed.
    #[must_use]
    pub fn is_cacheable(&self) -> bool {
        self.manifest_is_consistent()
            && self
                .manifest
                .iter()
                .all(|entry| entry.signature.is_valid() && entry.signature.digest().is_some())
    }

    /// Whether a scan's read map covers exactly the listed paths.
    ///
    /// Paths compare as listed, never canonicalized, so two links to one
    /// target remain two distinct rows. A path the scan did not read, an
    /// extra path it read, or a changed digest/read error all reject reuse.
    #[must_use]
    pub fn matches_read(&self, read: &BTreeMap<PathBuf, SkillManifestSignature>) -> bool {
        if !self.manifest_is_consistent() || read.len() != self.manifest.len() {
            return false;
        }
        self.manifest
            .iter()
            .all(|entry| read.get(&entry.path) == Some(&entry.signature))
    }
}
