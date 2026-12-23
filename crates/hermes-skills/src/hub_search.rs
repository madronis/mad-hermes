//! Skills Hub search: the excluded-registry policy, the parallel fan-out,
//! and the trust-ranked dedupe.
//!
//! Hermes never sources skills from skills.sh or ClawHub. The table of
//! excluded registries ([`UNSEARCHED_REGISTRIES`]) is the one place that
//! policy lives: [`parallel_search_sources`] drops those adapters and their
//! cached rows, [`lookup_sources`] refuses identifiers that name one, and
//! every other surface asks the helpers below. Installed copies stay local
//! and are left unchanged. Plain `owner/repo/skill` identifiers resolve
//! through the GitHub source instead.
//!
//! The fan-out records each finished source's results and merges them in the
//! configured source order, not completion order: the dedupe keeps the first
//! copy of an identifier on a trust tie, which must not depend on which
//! source answered first. Timed-out sources contribute nothing, and progress
//! callbacks still fire as sources finish.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

/// Registries Hermes never sources skills from, because neither vets what it
/// lists: `(source id, display label, identifier form for older notices)`.
pub const UNSEARCHED_REGISTRIES: [(&str, &str, &str); 2] = [
    ("skills-sh", "skills.sh", "skills-sh/<owner>/<repo>/<skill>"),
    ("clawhub", "ClawHub", "clawhub/<slug>"),
];

/// Spellings of the skills.sh source id accepted in source filters and
/// identifier prefixes.
const SKILLS_SH_ID_ALIASES: [&str; 6] = [
    "skills-sh",
    "skills.sh",
    "skills_sh",
    "skillssh",
    "skils-sh",
    "skils.sh",
];

/// External API sources the centralized index already covers (coverage only,
/// not policy: see [`UNSEARCHED_REGISTRIES`]); skipped when the index is
/// available and no source filter is active.
pub const API_SOURCE_IDS: [&str; 3] = ["github", "lobehub", "well-known"];

/// Registries consulted after the index stood in for them and found nothing.
const INDEX_MISS_FALLBACK_IDS: [&str; 2] = ["lobehub", "well-known"];

/// Cap on the fallback pass, so a slow registry cannot turn an instant index
/// miss into a full overall-timeout stall.
const INDEX_MISS_FALLBACK_BUDGET: Duration = Duration::from_secs(8);

/// Results requested from one source when no per-source limit is set.
const DEFAULT_PER_SOURCE_LIMIT: usize = 50;

/// Concurrent search workers, however many sources are active.
const MAX_FAN_OUT_WORKERS: usize = 8;

/// Source id of the centralized Hermes skills index.
const HERMES_INDEX_ID: &str = "hermes-index";

/// Source id of the bundled official catalog.
const OFFICIAL_ID: &str = "official";

/// Trust levels assigned to hub identifiers; a higher rank outranks a lower
/// one, and the dedupe keeps the first copy on a tie.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HubTrustLevel {
    /// Vouched-for by the agent itself.
    Builtin,
    /// Vouched-for by a trusted catalog.
    Trusted,
    /// Published by a community registry.
    Community,
}

impl HubTrustLevel {
    /// Rank used to compare trust levels; higher outranks lower.
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::Builtin => 2,
            Self::Trusted => 1,
            Self::Community => 0,
        }
    }

    /// Parse the wire spelling; unknown spellings rank as community.
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        match raw {
            "builtin" => Self::Builtin,
            "trusted" => Self::Trusted,
            _ => Self::Community,
        }
    }
}

/// Minimal metadata returned by hub search results.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubSkillMeta {
    /// Display name of the skill.
    pub name: String,
    /// Human-readable summary.
    pub description: String,
    /// Source id of the registry that served the row (e.g. `official`).
    pub source: String,
    /// Source-specific identifier unique to the skill (e.g.
    /// `openai/skills/skill-creator`).
    pub identifier: String,
    /// Trust level of the identifier's source.
    pub trust_level: HubTrustLevel,
}

/// The registry an identifier names by its prefix, or by being a web
/// address.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IdentifierRegistry {
    /// The bundled official catalog (`official/...`).
    Official,
    /// ClawHub (`clawhub/...`).
    ClawHub,
    /// LobeHub (`lobehub/...`).
    LobeHub,
    /// browse.sh (`browse-sh/...`).
    BrowseSh,
    /// skills.sh (`skills-sh/...` and its spellings).
    SkillsSh,
    /// A well-known agent-skills endpoint (`well-known:...`).
    WellKnown,
    /// A plain web address (`http://` or `https://`).
    Url,
    /// The identifier names no registry.
    Unresolved,
}

impl IdentifierRegistry {
    /// Source id of the named registry, or `unresolved`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Official => "official",
            Self::ClawHub => "clawhub",
            Self::LobeHub => "lobehub",
            Self::BrowseSh => "browse-sh",
            Self::SkillsSh => "skills-sh",
            Self::WellKnown => "well-known",
            Self::Url => "url",
            Self::Unresolved => "unresolved",
        }
    }
}

/// One Skills Hub search source adapter.
pub trait HubSearchSource: Send + Sync {
    /// Unique source id of this adapter (e.g. `github`, `clawhub`).
    fn source_id(&self) -> &str;

    /// Search for skills matching a query string. Failures surface as an
    /// empty result: the fan-out swallows per-source errors so one broken
    /// registry cannot blank a search.
    fn search(&self, query: &str, limit: usize) -> Vec<HubSkillMeta>;

    /// Whether this source currently answers (the centralized index).
    fn is_available(&self) -> bool {
        false
    }
}

/// Shared source adapter handle.
pub type SharedHubSearchSource = Arc<dyn HubSearchSource>;

/// Display name of the registry `source` names when Hermes does not source
/// skills from it, else [`None`].
#[must_use]
pub fn unsearched_registry(source: &str) -> Option<&'static str> {
    unsearched_entry(source).map(|(label, _)| label)
}

/// The notice every excluded-registry surface prints.
fn excluded_source_notice(label: &str) -> String {
    format!(
        "Hermes no longer sources skills from {label}. Existing installed copies are left \
         unchanged."
    )
}

/// What to tell a user who asked to search or update `source`; [`None`] when
/// Hermes still sources skills from it.
#[must_use]
pub fn unsearched_source_notice(source: &str) -> Option<String> {
    unsearched_entry(source).map(|(label, _)| excluded_source_notice(label))
}

/// Why Hermes will not source `identifier` at all; [`None`] when it may.
///
/// `source_id` is the source a filter or a lock entry pins. An excluded pin
/// is refused before the identifier is examined, so a filter can never
/// widen access to a registry the policy has retired. Without one, a
/// `clawhub/...` or `skills-sh/...` prefix, an `@owner/slug` ClawHub
/// spelling, and a skills.sh or ClawHub web address are all refused.
#[must_use]
pub fn source_refusal_notice(identifier: &str, source_id: &str) -> Option<String> {
    if let Some(label) = unsearched_registry(source_id) {
        return Some(excluded_source_notice(label));
    }
    let trimmed = trimmed_identifier(identifier);
    if trimmed.starts_with('@') {
        return Some(excluded_source_notice("ClawHub"));
    }
    let lowered = trimmed.to_ascii_lowercase();
    if lowered.starts_with("http://") || lowered.starts_with("https://") {
        let label = match web_host(trimmed).as_deref() {
            Some("skills.sh") => "skills.sh",
            Some("clawhub.ai") => "ClawHub",
            _ => return None,
        };
        return Some(excluded_source_notice(label));
    }
    unsearched_registry(registry_from_identifier(trimmed).as_str()).map(excluded_source_notice)
}

/// Lowercase host of a plain HTTP(S) address, without `www.` or a port.
fn web_host(address: &str) -> Option<String> {
    let (scheme, rest) = address.trim().split_once("://")?;
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return None;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or(rest);
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    let host = host_port.strip_prefix('[').map_or_else(
        || host_port.split(':').next().unwrap_or(host_port),
        |tail| tail.split_once(']').map_or(host_port, |(inside, _)| inside),
    );
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    Some(host.strip_prefix("www.").unwrap_or(&host).to_owned())
}

/// Why a short name may not resolve to `meta`; [`None`] when it may.
///
/// A cached index can still list skills from an excluded registry. Those
/// rows are never surfaced, and a short name never becomes an implicit
/// choice to source one.
#[must_use]
pub fn short_name_refusal(meta: &HubSkillMeta) -> Option<String> {
    unsearched_source_notice(&meta.source)
}

/// Notice when a short name exactly matches only a cached excluded-registry
/// row, so callers can explain the policy instead of a bare "not found".
#[must_use]
pub fn unsearched_short_name_refusal(
    query: &str,
    sources: &[SharedHubSearchSource],
) -> Option<String> {
    let needle = trimmed_identifier(query).to_ascii_lowercase();
    if needle.is_empty() {
        return None;
    }
    for source in sources
        .iter()
        .filter(|source| source.source_id() == HERMES_INDEX_ID)
    {
        for row in source.search(query, 20) {
            let name_matches = row.name.trim().eq_ignore_ascii_case(&needle);
            let slug_matches = row
                .identifier
                .trim_end_matches('/')
                .rsplit('/')
                .next()
                .is_some_and(|slug| slug.eq_ignore_ascii_case(&needle));
            if (name_matches || slug_matches)
                && let Some(notice) = short_name_refusal(&row)
            {
                return Some(notice);
            }
        }
    }
    None
}

/// The sources Hermes searches: every source whose id names no excluded
/// registry.
#[must_use]
pub fn searched_sources(sources: &[SharedHubSearchSource]) -> Vec<SharedHubSearchSource> {
    sources
        .iter()
        .filter(|source| unsearched_registry(source.source_id()).is_none())
        .cloned()
        .collect()
}

/// Identifier prefixes each registry accepts, so a fetch no adapter answered
/// still names the registry it was meant for. Bare `owner/repo/path` stays
/// unresolved, `github/<repo>/<skill>` included: `github` is a GitHub
/// account there.
const IDENTIFIER_PREFIXES: [(&str, IdentifierRegistry); 14] = [
    ("official/", IdentifierRegistry::Official),
    ("clawhub/", IdentifierRegistry::ClawHub),
    ("claw_hub/", IdentifierRegistry::ClawHub),
    ("lobehub/", IdentifierRegistry::LobeHub),
    ("browse-sh/", IdentifierRegistry::BrowseSh),
    ("skills-sh/", IdentifierRegistry::SkillsSh),
    ("skills.sh/", IdentifierRegistry::SkillsSh),
    ("skills_sh/", IdentifierRegistry::SkillsSh),
    ("skillssh/", IdentifierRegistry::SkillsSh),
    ("skils-sh/", IdentifierRegistry::SkillsSh),
    ("skils.sh/", IdentifierRegistry::SkillsSh),
    ("well-known:", IdentifierRegistry::WellKnown),
    ("http://", IdentifierRegistry::Url),
    ("https://", IdentifierRegistry::Url),
];

/// Id of the source `identifier` names by its prefix or by being a web
/// address, else [`IdentifierRegistry::Unresolved`].
///
/// Bare `owner/repo/path` stays unresolved, `github/<repo>/<skill>`
/// included: `github` is a GitHub account there.
#[must_use]
pub fn registry_from_identifier(identifier: &str) -> IdentifierRegistry {
    let lowered = identifier.to_ascii_lowercase();
    if (lowered.starts_with("http://") || lowered.starts_with("https://"))
        && lowered.contains("/.well-known/skills/")
    {
        return IdentifierRegistry::WellKnown;
    }
    IDENTIFIER_PREFIXES
        .iter()
        .find(|(prefix, _)| lowered.starts_with(prefix))
        .map_or(IdentifierRegistry::Unresolved, |(_, registry)| *registry)
}

/// Trim the padding a stray slash or whitespace adds to an identifier.
#[must_use]
pub fn trimmed_identifier(identifier: &str) -> &str {
    identifier.trim_matches(|ch: char| matches!(ch, '/' | ' ' | '\t' | '\r' | '\n'))
}

/// `my-skill`, also written `my-skill/` or `/my-skill`: a stray slash adds
/// no owner or source.
#[must_use]
pub fn is_short_name(identifier: &str) -> bool {
    !trimmed_identifier(identifier).contains('/')
}

/// The adapters that may inspect or fetch `identifier` as the user gave it.
///
/// A short name is a search, so it never resolves through an excluded
/// adapter. An identifier that names an excluded registry is refused
/// outright, a plain `owner/repo/skill` (including `github/...`) reaches the
/// searched GitHub source, and any other source-qualified identifier reaches
/// only the adapter it names.
#[must_use]
pub fn lookup_sources(
    sources: &[SharedHubSearchSource],
    identifier: &str,
) -> Vec<SharedHubSearchSource> {
    if is_short_name(identifier) {
        return searched_sources(sources);
    }
    let trimmed = trimmed_identifier(identifier);
    if source_refusal_notice(trimmed, "").is_some() {
        return Vec::new();
    }
    let named = registry_from_identifier(trimmed);
    // LobeHub serves lobehub/<agent>; lobehub/<repo>/<skill> is its GitHub
    // account, which the GitHub source resolves.
    if named == IdentifierRegistry::Unresolved
        || (named == IdentifierRegistry::LobeHub && trimmed.matches('/').count() > 1)
    {
        return searched_sources(sources);
    }
    let named = named.as_str();
    sources
        .iter()
        .filter(|source| {
            source.source_id() == named && unsearched_registry(source.source_id()).is_none()
        })
        .cloned()
        .collect()
}

/// The rows [`dedupe_by_trust`] keeps: indices into `metas`, in kept order.
///
/// The higher-trust row's index replaces the first-seen position, and the
/// first row wins a trust tie.
#[must_use]
pub fn dedupe_indices_by_trust(metas: &[HubSkillMeta]) -> Vec<usize> {
    let mut kept: Vec<usize> = Vec::new();
    let mut slot_of: BTreeMap<String, usize> = BTreeMap::new();
    for (position, meta) in metas.iter().enumerate() {
        if let Some(&slot) = slot_of.get(&meta.identifier) {
            if meta.trust_level.rank() > metas[kept[slot]].trust_level.rank() {
                kept[slot] = position;
            }
        } else {
            slot_of.insert(meta.identifier.clone(), kept.len());
            kept.push(position);
        }
    }
    kept
}

/// Dedupe by identifier, keeping the higher-trust copy (first wins on ties).
///
/// The identifier is unique per skill; the name is not - two taps can
/// publish same-named skills, and browse.sh reuses task names across sites.
#[must_use]
pub fn dedupe_by_trust(results: &[HubSkillMeta]) -> Vec<HubSkillMeta> {
    dedupe_indices_by_trust(results)
        .into_iter()
        .map(|index| results[index].clone())
        .collect()
}

/// The `(label, identifier form)` entry of the excluded-registry table for
/// `source`, accepting the `skills.sh` spellings.
fn unsearched_entry(source: &str) -> Option<(&'static str, &'static str)> {
    let source_id = source.trim().to_ascii_lowercase();
    let source_id = if SKILLS_SH_ID_ALIASES.contains(&source_id.as_str()) {
        "skills-sh"
    } else if source_id.as_str() == "claw_hub" {
        "clawhub"
    } else {
        source_id.as_str()
    };
    UNSEARCHED_REGISTRIES
        .iter()
        .find(|(id, _, _)| *id == source_id)
        .map(|(_, label, identifier)| (*label, *identifier))
}

/// Sources to query for `source_filter`: the named source, with `official`
/// always queried alongside an explicit filter. An excluded registry is
/// never selected; asking for one selects nothing.
fn select_active_sources(
    sources: &[SharedHubSearchSource],
    source_filter: Option<&str>,
) -> Vec<SharedHubSearchSource> {
    if source_filter.is_some_and(|filter| unsearched_registry(filter).is_some()) {
        return Vec::new();
    }
    let filter_all = source_filter.is_none_or(|filter| filter.is_empty() || filter == "all");
    let index_available = filter_all
        && sources
            .iter()
            .any(|source| source.source_id() == HERMES_INDEX_ID && source.is_available());
    let mut active = Vec::new();
    for source in sources {
        let source_id = source.source_id();
        if !filter_all
            && let Some(filter) = source_filter
            && source_id != filter
            && source_id != OFFICIAL_ID
        {
            continue;
        }
        if index_available && API_SOURCE_IDS.contains(&source_id) {
            continue;
        }
        active.push(Arc::clone(source));
    }
    active
}

/// Registries to consult after the index stood in for them and found
/// nothing: empty when there is no query, when the index was not consulted,
/// when it returned matches, or when it did not answer at all.
fn index_miss_fallback_sources(
    sources: &[SharedHubSearchSource],
    active: &[SharedHubSearchSource],
    query: &str,
    source_counts: &BTreeMap<String, usize>,
) -> Vec<SharedHubSearchSource> {
    if query.trim().is_empty() || !active.iter().any(|s| s.source_id() == HERMES_INDEX_ID) {
        return Vec::new();
    }
    if source_counts.get(HERMES_INDEX_ID) != Some(&0) {
        return Vec::new();
    }
    sources
        .iter()
        .filter(|source| {
            INDEX_MISS_FALLBACK_IDS.contains(&source.source_id())
                && !active.iter().any(|chosen| Arc::ptr_eq(chosen, source))
        })
        .cloned()
        .collect()
}

/// Outcome of one parallel search.
#[derive(Debug, Default)]
pub struct ParallelSearchOutcome {
    /// Every match from every source, in configured source order.
    pub results: Vec<HubSkillMeta>,
    /// Result count per source id, as the sources finished.
    pub source_counts: BTreeMap<String, usize>,
    /// Source ids that had not finished when the overall timeout expired.
    pub timed_out_ids: Vec<String>,
}

/// Progress callback fired as each source's results are collected:
/// `(source id, result count)`.
type OnSourceDone<'a> = Option<&'a dyn Fn(&str, usize)>;

/// Options for one parallel search.
pub struct ParallelSearchOptions<'a> {
    query: &'a str,
    per_source_limits: BTreeMap<String, usize>,
    source_filter: Option<&'a str>,
    overall_timeout: Duration,
    on_source_done: OnSourceDone<'a>,
}

impl<'a> ParallelSearchOptions<'a> {
    /// Options for `query` with the defaults: every searched source, a 30 s
    /// overall timeout, and no progress callback.
    #[must_use]
    pub fn new(query: &'a str) -> Self {
        Self {
            query,
            per_source_limits: BTreeMap::new(),
            source_filter: None,
            overall_timeout: Duration::from_secs(30),
            on_source_done: None,
        }
    }

    /// Restrict the search to one source id (the official catalog is always
    /// queried alongside); selecting an excluded registry selects nothing.
    #[must_use]
    pub fn with_source_filter(mut self, filter: &'a str) -> Self {
        self.source_filter = Some(filter);
        self
    }

    /// Override the overall timeout shared by both search passes.
    #[must_use]
    pub const fn with_overall_timeout(mut self, timeout: Duration) -> Self {
        self.overall_timeout = timeout;
        self
    }

    /// Attach the `(source id, count)` progress callback, fired as each
    /// source's results are collected.
    #[must_use]
    pub const fn with_on_source_done(mut self, callback: &'a dyn Fn(&str, usize)) -> Self {
        self.on_source_done = Some(callback);
        self
    }

    /// Override the result limit for one source id.
    #[must_use]
    pub fn with_per_source_limit(mut self, source_id: &str, limit: usize) -> Self {
        self.per_source_limits.insert(source_id.to_owned(), limit);
        self
    }
}

/// Search all sources in parallel with an overall timeout.
///
/// Unsearched registries are dropped once, before both passes, and rows a
/// cached index still carries for them are filtered from each result set.
/// Results are merged in the configured source order, not completion order,
/// so the dedupe's first-seen copy of a tied identifier never depends on
/// which source answered first. When the centralized index stood in for the
/// external registries and found nothing for a non-empty query, those
/// registries are queried within the same overall timeout, capped at
/// [`INDEX_MISS_FALLBACK_BUDGET`].
pub fn parallel_search_sources(
    sources: &[SharedHubSearchSource],
    options: ParallelSearchOptions<'_>,
) -> ParallelSearchOutcome {
    let ParallelSearchOptions {
        query,
        per_source_limits,
        source_filter,
        overall_timeout,
        on_source_done,
    } = options;
    // Once, for both passes: the table alone decides.
    let sources = searched_sources(sources);
    let mut outcome = ParallelSearchOutcome::default();
    let active = select_active_sources(&sources, source_filter);
    if active.is_empty() {
        return outcome;
    }
    let deadline = Instant::now()
        .checked_add(overall_timeout)
        .unwrap_or_else(Instant::now);
    fan_out(
        &active,
        query,
        &per_source_limits,
        deadline,
        on_source_done,
        &mut outcome,
    );
    let fallback = index_miss_fallback_sources(&sources, &active, query, &outcome.source_counts);
    if !fallback.is_empty() {
        let capped = Instant::now()
            .checked_add(INDEX_MISS_FALLBACK_BUDGET)
            .map_or(deadline, |cap| deadline.min(cap));
        fan_out(
            &fallback,
            query,
            &per_source_limits,
            capped,
            on_source_done,
            &mut outcome,
        );
    }
    outcome
}

/// Search all sources (in parallel) and merge results: deduped by identifier,
/// stable-sorted by trust, truncated to `limit`.
#[must_use]
pub fn unified_search(
    sources: &[SharedHubSearchSource],
    query: &str,
    source_filter: Option<&str>,
    limit: usize,
) -> Vec<HubSkillMeta> {
    let mut options = ParallelSearchOptions::new(query);
    if let Some(filter) = source_filter {
        options = options.with_source_filter(filter);
    }
    let outcome = parallel_search_sources(sources, options);
    let mut deduped = dedupe_by_trust(&outcome.results);
    // Stable-sort by trust before truncating so the limit cut never drops a
    // builtin/official entry because a high-volume community source
    // finished first; insertion order is preserved within each rank.
    deduped.sort_by_key(|meta| std::cmp::Reverse(meta.trust_level.rank()));
    deduped.truncate(limit);
    deduped
}

/// Query `active` in parallel until `deadline`, merging into the
/// accumulators.
///
/// Workers are detached: a source that outlives the deadline must not block
/// the merge (or the caller) the way a joined worker would.
fn fan_out(
    active: &[SharedHubSearchSource],
    query: &str,
    per_source_limits: &BTreeMap<String, usize>,
    deadline: Instant,
    on_source_done: OnSourceDone<'_>,
    outcome: &mut ParallelSearchOutcome,
) {
    let remaining = deadline
        .checked_duration_since(Instant::now())
        .filter(|remaining| !remaining.is_zero());
    if remaining.is_none() {
        outcome
            .timed_out_ids
            .extend(active.iter().map(|source| source.source_id().to_owned()));
        return;
    }
    let (sender, receiver) = mpsc::channel::<(usize, Vec<HubSkillMeta>)>();
    let gate = Arc::new(WorkerGate::new(active.len().min(MAX_FAN_OUT_WORKERS)));
    for (index, source) in active.iter().enumerate() {
        let source_id = source.source_id().to_owned();
        let source = Arc::clone(source);
        let sender = sender.clone();
        let gate = Arc::clone(&gate);
        let query = query.to_owned();
        let limit = per_source_limits
            .get(source_id.as_str())
            .copied()
            .unwrap_or(DEFAULT_PER_SOURCE_LIMIT);
        let worker = move || {
            // Cap concurrent workers so a wide fan-out cannot exhaust
            // threads; the permit releases when the search returns.
            let _permit = gate.acquire();
            let mut results = source.search(&query, limit);
            // Cached indexes can predate registry exclusion: never surface
            // rows claiming an excluded source, even if an adapter returns
            // them anyway.
            results.retain(|row| unsearched_registry(&row.source).is_none());
            let _ = sender.send((index, results));
        };
        if std::thread::Builder::new()
            .name(format!("skills-hub-search-{source_id}"))
            .spawn(worker)
            .is_err()
        {
            tracing::debug!(
                source = source_id.as_str(),
                "failed to spawn skills hub search worker"
            );
        }
    }
    drop(sender);
    // Merged in source order, not completion order: the dedupe keeps the
    // first copy of an identifier on a trust tie, which must not depend on
    // which source answered first.
    let mut finished: Vec<Option<Vec<HubSkillMeta>>> = vec![None; active.len()];
    let mut collected = vec![false; active.len()];
    let timed_out = loop {
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .unwrap_or(Duration::ZERO);
        match receiver.recv_timeout(remaining) {
            Ok((index, results)) => {
                let count = results.len();
                finished[index] = Some(results);
                collected[index] = true;
                if let Some(on_source_done) = on_source_done {
                    on_source_done(active[index].source_id(), count);
                }
                if collected.iter().all(|done| *done) {
                    break false;
                }
            }
            Err(RecvTimeoutError::Timeout) => break true,
            Err(RecvTimeoutError::Disconnected) => break false,
        }
    };
    if timed_out {
        outcome.timed_out_ids.extend(
            active
                .iter()
                .zip(collected.iter())
                .filter(|(_, done)| !**done)
                .map(|(source, _)| source.source_id().to_owned()),
        );
    }
    for (slot, source) in finished.into_iter().zip(active.iter()) {
        if let Some(results) = slot {
            outcome
                .source_counts
                .insert(source.source_id().to_owned(), results.len());
            outcome.results.extend(results);
        }
    }
}

/// Counting gate capping concurrent fan-out workers.
struct WorkerGate {
    slots: Mutex<usize>,
    free: Condvar,
}

impl WorkerGate {
    fn new(cap: usize) -> Self {
        Self {
            slots: Mutex::new(cap),
            free: Condvar::new(),
        }
    }

    fn acquire(self: &Arc<Self>) -> WorkerPermit {
        let mut slots = self.lock();
        while *slots == 0 {
            slots = self
                .free
                .wait(slots)
                .unwrap_or_else(PoisonError::into_inner);
        }
        *slots -= 1;
        WorkerPermit {
            gate: Arc::clone(self),
        }
    }

    fn lock(&self) -> MutexGuard<'_, usize> {
        self.slots.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// One held [`WorkerGate`] slot; released on drop.
struct WorkerPermit {
    gate: Arc<WorkerGate>,
}

impl Drop for WorkerPermit {
    fn drop(&mut self) {
        let mut slots = self.gate.lock();
        *slots += 1;
        self.gate.free.notify_one();
    }
}
