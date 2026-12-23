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

use crate::registry::{SkillManager, SkillRecord};

/// Time a cached listing stays fresh while its signature and environment
/// verdicts still hold.
const DEFAULT_LISTING_TTL: Duration = Duration::from_secs(30);

/// Bound on environment-tag extractions memoized by one listing cache.
const MAX_ENVIRONMENTS_MEMO: usize = 2_048;

/// Bound on cached listing views.
const MAX_LISTING_VIEWS: usize = 64;

/// A detector answering whether one environment tag is currently active.
pub type EnvironmentDetector = Arc<dyn Fn() -> bool + Send + Sync>;
/// Registered environment detectors and their recorded answers.
///
/// A recorded answer is served without consulting its detector (mirroring the
/// process-level detector cache), and a tag with neither a recorded answer
/// nor a detector is fail-open: treated as active, so an unknown gate never
/// hides a skill.
#[derive(Default)]
pub struct EnvironmentGates {
    detectors: BTreeMap<String, EnvironmentDetector>,
    known_answers: BTreeMap<String, bool>,
}

impl EnvironmentGates {
    /// Empty gates: every tag without a detector or recorded answer is
    /// fail-open (active).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register the detector for one tag (normalized to lowercase and trimmed).
    pub fn register_detector(&mut self, tag: &str, detector: EnvironmentDetector) {
        self.detectors.insert(normalize_tag(tag), detector);
    }

    /// Record the answer for one tag; it is served without consulting any
    /// detector.
    pub fn record_answer(&mut self, tag: &str, active: bool) {
        self.known_answers.insert(normalize_tag(tag), active);
    }

    /// Verdict for one normalized tag: a recorded answer first, then the
    /// registered detector (memoized per listing pass in `EnvironmentVerdicts`),
    /// then fail-open.
    fn detect(&mut self, tag: &str) -> bool {
        if let Some(active) = self.known_answers.get(tag) {
            return *active;
        }
        let Some(detector) = self.detectors.get(tag) else {
            return true;
        };
        detector()
    }

    /// Whether a skill declaring `environments` is offered: true when ANY
    /// declared tag is active (absent means all).
    ///
    /// Verdicts are memoized in `answers`, so each distinct tag is evaluated
    /// at most once per listing pass and equivalent gates can never split
    /// within one pass.
    pub fn matches(&mut self, environments: &[String], answers: &mut EnvironmentVerdicts) -> bool {
        if environments.is_empty() {
            return true;
        }
        for tag in environments {
            let active = if let Some(active) = answers.entries.get(tag) {
                *active
            } else {
                let active = self.detect(tag);
                answers.entries.insert(tag.clone(), active);
                active
            };
            if active {
                return true;
            }
        }
        false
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

/// One cached listing view together with the environment verdicts it was
/// filtered with.
#[derive(Debug, Clone)]
struct CachedListing {
    signature: u64,
    stored_at: Instant,
    records: Vec<SkillRecord>,
    environment_verdicts: Vec<(String, bool)>,
}

/// Key identifying one listing view: the case-normalized disabled set.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Ord, PartialOrd)]
struct ListingKey(BTreeSet<String>);

/// Cache of environment-gated skill listings.
///
/// The cache stores each view's records together with the environment
/// verdicts it was filtered with, and serves it only while the discovery
/// signature is unchanged, the TTL is fresh, and every recorded verdict still
/// re-evaluates the same.
#[derive(Debug)]
pub struct SkillListingCache {
    entries: BTreeMap<ListingKey, CachedListing>,
    environments: HashMap<(PathBuf, String), Vec<String>>,
    ttl: Duration,
}

impl SkillListingCache {
    /// A cache with the default freshness window.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            environments: HashMap::new(),
            ttl: DEFAULT_LISTING_TTL,
        }
    }

    /// A cache with an explicit freshness window.
    #[must_use]
    pub fn with_ttl(ttl: Duration) -> Self {
        Self {
            entries: BTreeMap::new(),
            environments: HashMap::new(),
            ttl,
        }
    }

    /// Drop every cached listing view (the environment memo is kept).
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Number of cached listing views.
    #[must_use]
    pub fn cached_views(&self) -> usize {
        self.entries.len()
    }

    /// The environment-gated listing of skills, served from cache only while
    /// every detector verdict it was filtered with still answers the same.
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
        // The signature is derived before the environment-filtered scan: a
        // write racing the scan changes the signature, so the next call
        // re-scans instead of serving a torn result.
        let discovered = manager.discover_with_disabled(disabled)?;
        let signature = listing_signature(&discovered);
        let now = Instant::now();
        let mut answers = EnvironmentVerdicts::default();
        if let Some(cached) = self.entries.get(&key) {
            let fresh = now.duration_since(cached.stored_at) < self.ttl;
            let verdicts_hold = cached.environment_verdicts.iter().all(|(tag, active)| {
                gates.matches(std::slice::from_ref(tag), &mut answers) == *active
            });
            if cached.signature == signature && fresh && verdicts_hold {
                // Owned clones per caller: mutating a returned record never
                // poisons the cached view.
                return Ok(cached.records.clone());
            }
        }
        let mut visible = Vec::with_capacity(discovered.len());
        for record in discovered {
            let environments = self.environments_of(manager, &record);
            if gates.matches(&environments, &mut answers) {
                visible.push(record);
            }
        }
        // Bound the view cache: expired views go first, then the oldest
        // remaining view by storage time, so the cache never grows past one
        // view per distinct disabled set up to the bound.
        self.entries
            .retain(|_, view| now.duration_since(view.stored_at) < self.ttl);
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
            },
        );
        Ok(visible)
    }

    /// Environment tags of one record, memoized by path and content digest so
    /// repeated passes do not re-read unchanged documents.
    ///
    /// The tags are only memoized when the bytes just read still hash to the
    /// record's `content_sha256`; a document that changed since discovery
    /// still yields the tags that were read, but never poisons the memo under
    /// the record's stale digest - a later pass over the restored bytes
    /// re-extracts instead of serving the raced read.
    fn environments_of(&mut self, manager: &SkillManager, record: &SkillRecord) -> Vec<String> {
        let key = (record.path.clone(), record.content_sha256.clone());
        if let Some(tags) = self.environments.get(&key) {
            return tags.clone();
        }
        match manager.skill_environments(record) {
            Ok((tags, digest)) => {
                if digest == record.content_sha256 {
                    if self.environments.len() >= MAX_ENVIRONMENTS_MEMO {
                        self.environments.clear();
                    }
                    self.environments.insert(key, tags.clone());
                }
                tags
            }
            Err(error) => {
                tracing::debug!(
                    path = %record.path.display(),
                    error = %error,
                    "skill environments could not be read; treating the skill as ungated"
                );
                Vec::new()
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
