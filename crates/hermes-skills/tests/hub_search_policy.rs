//! Deterministic integration tests for the Skills Hub source policy and
//! fan-out.
//!
//! Mirrors the upstream regression suites: the fan-out merges results in the
//! configured source order (not completion order) so a trust tie keeps the
//! earlier source's copy; skills.sh and ClawHub adapters and cached rows are
//! dropped once, before both search passes; explicit identifiers, source
//! filters, short names, and web addresses naming either are refused; and
//! plain `owner/repo/skill` identifiers still resolve through GitHub.

#![forbid(unsafe_code)]
#![allow(clippy::assert_is_empty)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

use hermes_skills::hub_search::{
    HubSearchSource, HubSkillMeta, HubTrustLevel, IdentifierRegistry, ParallelSearchOptions,
    SharedHubSearchSource, dedupe_by_trust, is_short_name, lookup_sources, parallel_search_sources,
    registry_from_identifier, searched_sources, short_name_refusal, source_refusal_notice,
    trimmed_identifier, unified_search, unsearched_registry, unsearched_short_name_refusal,
    unsearched_source_notice,
};

fn meta(source: &str, description: &str) -> HubSkillMeta {
    HubSkillMeta {
        name: "skill".to_owned(),
        description: description.to_owned(),
        source: source.to_owned(),
        identifier: "shared/skill".to_owned(),
        trust_level: HubTrustLevel::Community,
    }
}

/// A scripted source: one result row, optionally released only after another
/// source's results were collected (the collector's own progress callback).
struct ScriptedSource {
    id: &'static str,
    description: &'static str,
    release: Option<Arc<(Mutex<bool>, Condvar)>>,
    searches: AtomicUsize,
}

impl ScriptedSource {
    fn new(id: &'static str, description: &'static str) -> Arc<Self> {
        Arc::new(Self {
            id,
            description,
            release: None,
            searches: AtomicUsize::new(0),
        })
    }

    fn released_by(
        id: &'static str,
        description: &'static str,
        release: Arc<(Mutex<bool>, Condvar)>,
    ) -> Arc<Self> {
        Arc::new(Self {
            id,
            description,
            release: Some(release),
            searches: AtomicUsize::new(0),
        })
    }
}

impl HubSearchSource for ScriptedSource {
    fn source_id(&self) -> &str {
        self.id
    }

    fn search(&self, _query: &str, _limit: usize) -> Vec<HubSkillMeta> {
        self.searches.fetch_add(1, Ordering::SeqCst);
        if let Some(release) = &self.release {
            let mut ready = release
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while !*ready {
                ready = release
                    .1
                    .wait(ready)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }
        vec![meta(self.id, self.description)]
    }
}

/// A source whose every query answers with the rows it was given, recording
/// how many searches it served.
struct CatalogSource {
    id: &'static str,
    rows: Vec<HubSkillMeta>,
    available: bool,
    searches: AtomicUsize,
}

impl CatalogSource {
    fn new(id: &'static str, rows: Vec<HubSkillMeta>) -> Arc<Self> {
        Arc::new(Self {
            id,
            rows,
            available: false,
            searches: AtomicUsize::new(0),
        })
    }

    fn available(id: &'static str, rows: Vec<HubSkillMeta>) -> Arc<Self> {
        Arc::new(Self {
            id,
            rows,
            available: true,
            searches: AtomicUsize::new(0),
        })
    }

    fn count(self: &Arc<Self>) -> usize {
        self.searches.load(Ordering::SeqCst)
    }
}

impl HubSearchSource for CatalogSource {
    fn source_id(&self) -> &str {
        self.id
    }

    fn search(&self, query: &str, limit: usize) -> Vec<HubSkillMeta> {
        self.searches.fetch_add(1, Ordering::SeqCst);
        let needle = query.to_ascii_lowercase();
        self.rows
            .iter()
            .filter(|row| {
                needle.is_empty()
                    || row.name.to_ascii_lowercase().contains(&needle)
                    || row.description.to_ascii_lowercase().contains(&needle)
            })
            .take(limit)
            .cloned()
            .collect()
    }

    fn is_available(&self) -> bool {
        self.available
    }
}

/// The earlier source's copy of a tied skill is kept even when it answers
/// last: `a` is released only once the collector has taken `b`'s results,
/// yet the merged order is the configured source order.
#[test]
fn equal_trust_tie_keeps_the_earlier_source_even_when_it_answers_last() {
    let b_collected = Arc::new((Mutex::new(false), Condvar::new()));
    let sources: Vec<SharedHubSearchSource> = vec![
        ScriptedSource::released_by("a", "from A", Arc::clone(&b_collected)),
        ScriptedSource::new("b", "from B"),
    ];
    let progress = Mutex::new(Vec::new());
    let on_done = |source_id: &str, count: usize| {
        if source_id == "b" {
            let mut ready = b_collected
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *ready = true;
            b_collected.1.notify_all();
        }
        progress
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((source_id.to_owned(), count));
    };
    let outcome = parallel_search_sources(
        &sources,
        ParallelSearchOptions::new("skill").with_on_source_done(&on_done),
    );

    assert_eq!(outcome.source_counts.get("a"), Some(&1));
    assert_eq!(outcome.source_counts.get("b"), Some(&1));
    assert!(outcome.timed_out_ids.is_empty());
    assert_eq!(
        outcome
            .results
            .iter()
            .map(|row| row.description.as_str())
            .collect::<Vec<_>>(),
        vec!["from A", "from B"]
    );
    let deduped = dedupe_by_trust(&outcome.results);
    assert_eq!(
        deduped
            .iter()
            .map(|row| row.description.as_str())
            .collect::<Vec<_>>(),
        vec!["from A"]
    );
    // Progress callbacks fired as sources finished (b before a).
    let progress = progress
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(progress.first().map(|(id, _)| id.as_str()), Some("b"));
    assert_eq!(progress.len(), 2);
}

/// A source that outlives the overall timeout contributes nothing and is
/// reported as timed out; the fast source's results still merge.
#[test]
fn timed_out_sources_contribute_nothing() {
    struct SlowSource;
    impl HubSearchSource for SlowSource {
        fn source_id(&self) -> &'static str {
            "slow"
        }
        fn search(&self, _query: &str, _limit: usize) -> Vec<HubSkillMeta> {
            std::thread::sleep(Duration::from_millis(2_000));
            vec![meta("slow", "from slow")]
        }
    }
    let sources: Vec<SharedHubSearchSource> = vec![
        Arc::new(SlowSource),
        ScriptedSource::new("fast", "from fast"),
    ];
    let outcome = parallel_search_sources(
        &sources,
        ParallelSearchOptions::new("skill").with_overall_timeout(Duration::from_millis(200)),
    );
    assert_eq!(outcome.timed_out_ids, vec!["slow".to_owned()]);
    assert_eq!(outcome.source_counts.get("fast"), Some(&1));
    assert!(!outcome.source_counts.contains_key("slow"));
    assert_eq!(
        outcome
            .results
            .iter()
            .map(|row| row.description.as_str())
            .collect::<Vec<_>>(),
        vec!["from fast"]
    );
}

/// Neither registry is asked on an ordinary search, on either pass: they are
/// dropped once, before both, and the index-miss fallback consults only the
/// registries it is allowed to.
#[test]
fn unsearched_registries_are_dropped_once_before_both_passes() {
    let index = CatalogSource::available("hermes-index", Vec::new());
    let lobehub = CatalogSource::new("lobehub", vec![meta("lobehub", "notes from lobehub")]);
    let well_known = CatalogSource::new(
        "well-known",
        vec![meta("well-known", "notes from well-known")],
    );
    let skills_sh =
        CatalogSource::new("skills-sh", vec![meta("skills-sh", "notes from skills.sh")]);
    let clawhub = CatalogSource::new("clawhub", vec![meta("clawhub", "notes from clawhub")]);
    let sources: Vec<SharedHubSearchSource> = vec![
        index.clone(),
        lobehub.clone(),
        well_known.clone(),
        skills_sh.clone(),
        clawhub.clone(),
    ];
    let outcome = parallel_search_sources(&sources, ParallelSearchOptions::new("notes"));
    assert_eq!(
        outcome
            .results
            .iter()
            .map(|row| row.description.as_str())
            .collect::<Vec<_>>(),
        vec!["notes from lobehub", "notes from well-known"]
    );
    assert_eq!(
        outcome.source_counts.get("hermes-index"),
        Some(&0),
        "the available index answered the non-empty query with nothing"
    );
    assert_eq!(index.count(), 1);
    assert_eq!(lobehub.count(), 1);
    assert_eq!(well_known.count(), 1);
    assert_eq!(skills_sh.count(), 0);
    assert_eq!(clawhub.count(), 0);
}

/// A cached index can still carry rows for an excluded registry. Those rows
/// are filtered before counting and before the trust-ranked merge.
#[test]
fn cached_index_rows_from_excluded_registries_are_dropped() {
    let index = CatalogSource::available(
        "hermes-index",
        vec![
            meta("clawhub", "notes from clawhub"),
            meta("skills-sh", "notes from skills.sh"),
            meta("github", "notes from github"),
        ],
    );
    let sources: Vec<SharedHubSearchSource> = vec![index];
    let outcome = parallel_search_sources(&sources, ParallelSearchOptions::new("notes"));
    assert_eq!(outcome.source_counts.get("hermes-index"), Some(&1));
    assert_eq!(
        outcome
            .results
            .iter()
            .map(|row| row.source.as_str())
            .collect::<Vec<_>>(),
        vec!["github"]
    );

    let results = unified_search(&sources, "notes", None, 10);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].source, "github");
}

/// The index standing in for a source is not re-asked after its miss, and a
/// matched query needs no fallback pass at all.
#[test]
fn index_hits_skip_the_fallback_pass() {
    let index = CatalogSource::available(
        "hermes-index",
        vec![meta("hermes-index", "notes from index")],
    );
    let lobehub = CatalogSource::new("lobehub", vec![meta("lobehub", "notes from lobehub")]);
    let sources: Vec<SharedHubSearchSource> = vec![index.clone(), lobehub.clone()];
    let outcome = parallel_search_sources(&sources, ParallelSearchOptions::new("notes"));
    assert_eq!(index.count(), 1);
    assert_eq!(lobehub.count(), 0);
    assert_eq!(
        outcome
            .results
            .iter()
            .map(|row| row.description.as_str())
            .collect::<Vec<_>>(),
        vec!["notes from index"]
    );
}

/// Asking for an unsearched registry selects nothing, and the official
/// catalog is always queried alongside an explicit source filter.
#[test]
fn selecting_an_unsearched_registry_selects_nothing() {
    let official = CatalogSource::new("official", vec![meta("official", "from official")]);
    let sources: Vec<SharedHubSearchSource> = vec![official.clone()];
    for filter in ["skills-sh", "skills.sh", "clawhub"] {
        let outcome = parallel_search_sources(
            &sources,
            ParallelSearchOptions::new("notes").with_source_filter(filter),
        );
        assert!(outcome.results.is_empty(), "{filter}");
        assert!(outcome.source_counts.is_empty(), "{filter}");
        assert!(outcome.timed_out_ids.is_empty(), "{filter}");
    }
    assert_eq!(official.count(), 0);

    let github = CatalogSource::new("github", vec![meta("github", "from github")]);
    let sources: Vec<SharedHubSearchSource> = vec![official.clone(), github.clone()];
    let outcome = parallel_search_sources(
        &sources,
        ParallelSearchOptions::new("notes").with_source_filter("github"),
    );
    assert_eq!(official.count(), 1);
    assert_eq!(github.count(), 1);
    assert_eq!(outcome.source_counts.len(), 2);
}

/// A short name searches only searched adapters; plain `owner/repo/skill`
/// reaches the searched GitHub source; source-qualified identifiers reach
/// only the searched adapter they name; excluded identifiers reach nothing.
#[test]
fn lookup_sources_enforces_the_exclusion_policy() {
    let official = CatalogSource::new("official", Vec::new());
    let github = CatalogSource::new("github", Vec::new());
    let skills_sh = CatalogSource::new("skills-sh", Vec::new());
    let clawhub = CatalogSource::new("clawhub", Vec::new());
    let lobehub = CatalogSource::new("lobehub", Vec::new());
    let sources: Vec<SharedHubSearchSource> = vec![
        official.clone(),
        github.clone(),
        skills_sh.clone(),
        clawhub.clone(),
        lobehub.clone(),
    ];
    let ids = |sources: &[SharedHubSearchSource]| -> Vec<String> {
        sources
            .iter()
            .map(|source| source.source_id().to_owned())
            .collect()
    };
    // A short name is a search.
    assert_eq!(
        ids(&lookup_sources(&sources, "acme-notes")),
        vec!["official", "github", "lobehub"]
    );
    // Stray slashes do not turn a short name into an identifier.
    for written in ["acme-notes/", "/acme-notes"] {
        assert_eq!(
            ids(&lookup_sources(&sources, written)),
            vec!["official", "github", "lobehub"],
            "{written}"
        );
    }
    // Every explicit spelling of an excluded registry is refused.
    for written in [
        "clawhub/acme-notes",
        "clawhub/@acme/acme-notes",
        "skills-sh/acme/skills/acme-notes",
        "skills.sh/acme/skills/acme-notes",
        "@acme/acme-notes",
        "https://skills.sh/acme-notes/SKILL.md",
        "https://clawhub.ai/acme-notes/SKILL.md",
    ] {
        assert_eq!(
            ids(&lookup_sources(&sources, written)),
            Vec::<String>::new(),
            "{written}"
        );
    }
    // A supported source-qualified identifier asks only its own adapter.
    assert_eq!(
        ids(&lookup_sources(&sources, "official/acme/acme-notes")),
        vec!["official"]
    );
    assert_eq!(
        ids(&lookup_sources(&sources, "lobehub/lobe-notes")),
        vec!["lobehub"]
    );
    // Plain GitHub shorthand reaches the searched adapters, GitHub included:
    // `lobehub/<repo>/<skill>` is a GitHub account, not the LobeHub source.
    for written in [
        "lobehub/acme-kit/acme-notes",
        "acme/skills/acme-notes",
        "github/acme-kit/acme-notes",
    ] {
        assert_eq!(
            ids(&lookup_sources(&sources, written)),
            vec!["official", "github", "lobehub"],
            "{written}"
        );
    }
    // A web address is fetched directly, never looked up through a registry.
    assert_eq!(
        ids(&lookup_sources(
            &sources,
            "https://files.example/acme-notes/SKILL.md"
        )),
        Vec::<String>::new()
    );
    // A source with no adapter in this set resolves nowhere.
    assert_eq!(
        ids(&lookup_sources(
            &sources,
            "browse-sh/shop.example/acme-notes"
        )),
        Vec::<String>::new()
    );
}

#[test]
fn dedupe_by_trust_keeps_higher_trust_and_first_on_ties() {
    let rows = vec![
        meta("github", "from github community"),
        HubSkillMeta {
            trust_level: HubTrustLevel::Trusted,
            ..meta("skills-sh", "from skills.sh")
        },
        meta("github", "from github again"),
        HubSkillMeta {
            identifier: "official/other".to_owned(),
            ..meta("official", "unrelated")
        },
    ];
    let kept = dedupe_by_trust(&rows);
    // The trusted copy replaced the community one in place; the same-trust
    // later copy lost the tie; the distinct identifier kept its own row.
    assert_eq!(
        kept.iter()
            .map(|row| row.description.as_str())
            .collect::<Vec<_>>(),
        vec!["from skills.sh", "unrelated"]
    );
    assert_eq!(kept[0].source, "skills-sh");
    let tied = vec![meta("a", "first"), meta("b", "second")];
    let kept = dedupe_by_trust(&tied);
    assert_eq!(
        kept.iter()
            .map(|row| row.description.as_str())
            .collect::<Vec<_>>(),
        vec!["first"]
    );
    assert_eq!(kept[0].source, "a");
}

#[test]
fn unified_search_orders_by_trust_and_truncates() {
    let community = (0..4)
        .map(|index| HubSkillMeta {
            name: format!("c{index}"),
            identifier: format!("community/c{index}"),
            ..meta("github", "community")
        })
        .collect::<Vec<_>>();
    let official_row = HubSkillMeta {
        name: "anchor".to_owned(),
        identifier: "official/anchor".to_owned(),
        trust_level: HubTrustLevel::Builtin,
        ..meta("official", "official")
    };
    let sources: Vec<SharedHubSearchSource> = vec![
        CatalogSource::new("github", community),
        CatalogSource::new("official", vec![official_row]),
    ];
    let results = unified_search(&sources, "", None, 3);
    assert_eq!(results.len(), 3);
    assert_eq!(results[0].identifier, "official/anchor");
    assert!(
        results[1..]
            .iter()
            .all(|row| row.trust_level == HubTrustLevel::Community)
    );
}

#[test]
fn unsearched_registry_labels_accept_the_skills_sh_spellings() {
    assert_eq!(unsearched_registry("skills-sh"), Some("skills.sh"));
    assert_eq!(unsearched_registry("skills.sh"), Some("skills.sh"));
    assert_eq!(unsearched_registry("skills_sh"), Some("skills.sh"));
    assert_eq!(unsearched_registry("skillssh"), Some("skills.sh"));
    assert_eq!(unsearched_registry("skils-sh"), Some("skills.sh"));
    assert_eq!(unsearched_registry("skils.sh"), Some("skills.sh"));
    assert_eq!(unsearched_registry(" SKILLS-SH "), Some("skills.sh"));
    assert_eq!(unsearched_registry("clawhub"), Some("ClawHub"));
    assert_eq!(unsearched_registry("claw_hub"), Some("ClawHub"));
    assert_eq!(unsearched_registry(" ClawHub "), Some("ClawHub"));
    assert_eq!(unsearched_registry("official"), None);
    assert_eq!(unsearched_registry("github"), None);
    assert_eq!(unsearched_registry(""), None);
    assert_eq!(
        unsearched_source_notice("skills-sh").as_deref(),
        Some(
            "Hermes no longer sources skills from skills.sh. Existing installed copies are left \
             unchanged."
        )
    );
    assert_eq!(
        unsearched_source_notice("clawhub").as_deref(),
        Some(
            "Hermes no longer sources skills from ClawHub. Existing installed copies are left \
             unchanged."
        )
    );
    assert_eq!(unsearched_source_notice("github"), None);
}

#[test]
fn source_refusal_notice_covers_identifiers_filters_and_hosts() {
    let skills_sh = "Hermes no longer sources skills from skills.sh. Existing installed copies are \
                     left unchanged.";
    let clawhub = "Hermes no longer sources skills from ClawHub. Existing installed copies are left \
                   unchanged.";
    for source in ["clawhub", " ClawHub ", "claw_hub"] {
        assert_eq!(
            source_refusal_notice("anything", source).as_deref(),
            Some(clawhub),
            "{source}"
        );
    }
    for source in [
        "skills-sh",
        "skills.sh",
        "skills_sh",
        "skillssh",
        "skils-sh",
        "skils.sh",
    ] {
        assert_eq!(
            source_refusal_notice("anything", source).as_deref(),
            Some(skills_sh),
            "{source}"
        );
    }
    for identifier in [
        "clawhub/acme-notes",
        "clawhub/@acme/acme-notes",
        "@acme/acme-notes",
        "//clawhub/acme-notes",
        "/@acme/acme-notes",
        "https://clawhub.ai/acme-notes/SKILL.md",
        " HTTPS://WWW.CLAWHUB.AI/acme-notes/SKILL.md",
        "https://clawhub.ai:443/acme-notes?a=1",
    ] {
        assert_eq!(
            source_refusal_notice(identifier, "").as_deref(),
            Some(clawhub),
            "{identifier}"
        );
    }
    for identifier in [
        "skills-sh/acme/skills/acme-notes",
        "skills.sh/acme/skills/acme-notes",
        "skills_sh/acme/skills/acme-notes",
        "skillssh/acme/skills/acme-notes",
        "skils-sh/acme/skills/acme-notes",
        "skils.sh/acme/skills/acme-notes",
        "/skills-sh/acme/skills/acme-notes",
        "  /skils.sh/acme/skills/acme-notes ",
        "https://skills.sh/acme-notes/SKILL.md",
        " https://www.skills.sh/acme-notes/SKILL.md ",
        "http://skills.sh/acme-notes/SKILL.md",
        "https://skills.sh",
    ] {
        assert_eq!(
            source_refusal_notice(identifier, "").as_deref(),
            Some(skills_sh),
            "{identifier}"
        );
    }
    for identifier in [
        "official/acme/acme-notes",
        "acme/skills/acme-notes",
        "github/acme-kit/acme-notes",
        "https://files.example/acme/SKILL.md",
        "https://skills.sh.example/acme/SKILL.md",
        "clawhub-adjacent/repo",
        "https://evil-skills.sh/x",
        "https://skills.sh.evil.com/x",
        "https://sub.skills.sh/x",
        "https://www.www.skills.sh/x",
        "http://[",
        "skills-sh/",
        "clawhub",
    ] {
        assert_eq!(source_refusal_notice(identifier, ""), None, "{identifier}");
    }
    assert_eq!(source_refusal_notice("acme-notes", "github"), None);
}

#[test]
fn short_name_refusal_and_cached_row_refusal_share_the_notice() {
    let row = HubSkillMeta {
        name: "acme-notes".to_owned(),
        source: "clawhub".to_owned(),
        identifier: "clawhub/acme-notes".to_owned(),
        ..meta("clawhub", "Take notes.")
    };
    let expected = "Hermes no longer sources skills from ClawHub. Existing installed copies are left unchanged.";
    assert_eq!(short_name_refusal(&row).as_deref(), Some(expected));
    let searchable = HubSkillMeta {
        name: "acme-notes".to_owned(),
        source: "official".to_owned(),
        identifier: "official/acme-notes".to_owned(),
        ..meta("official", "Take notes.")
    };
    assert_eq!(short_name_refusal(&searchable), None);

    let index = CatalogSource::new("hermes-index", vec![row.clone(), searchable]);
    let sources: Vec<SharedHubSearchSource> = vec![index];
    assert_eq!(
        unsearched_short_name_refusal("acme-notes", &sources).as_deref(),
        Some(expected)
    );
    assert_eq!(
        unsearched_short_name_refusal("missing-skill", &sources),
        None
    );

    let unrelated = CatalogSource::new("github", vec![row]);
    let sources: Vec<SharedHubSearchSource> = vec![unrelated];
    assert_eq!(unsearched_short_name_refusal("acme-notes", &sources), None);
}

#[test]
fn registry_from_identifier_covers_the_prefix_table() {
    assert_eq!(
        registry_from_identifier("official/acme/acme-notes"),
        IdentifierRegistry::Official
    );
    assert_eq!(
        registry_from_identifier("CLAWHUB/acme-notes"),
        IdentifierRegistry::ClawHub
    );
    assert_eq!(
        registry_from_identifier("claw_hub/acme-notes"),
        IdentifierRegistry::ClawHub
    );
    assert_eq!(
        registry_from_identifier("lobehub/lobe-notes"),
        IdentifierRegistry::LobeHub
    );
    assert_eq!(
        registry_from_identifier("browse-sh/shop.example/acme-notes"),
        IdentifierRegistry::BrowseSh
    );
    for prefix in [
        "skills-sh/",
        "skills.sh/",
        "skills_sh/",
        "skils-sh/",
        "skils.sh/",
    ] {
        assert_eq!(
            registry_from_identifier(&format!("{prefix}acme/skills/acme-notes")),
            IdentifierRegistry::SkillsSh,
            "{prefix}"
        );
    }
    assert_eq!(
        registry_from_identifier("well-known:https://site.example/.well-known/skills/acme"),
        IdentifierRegistry::WellKnown
    );
    assert_eq!(
        registry_from_identifier("https://site.example/.well-known/skills/acme"),
        IdentifierRegistry::WellKnown
    );
    assert_eq!(
        registry_from_identifier("https://files.example/acme/SKILL.md"),
        IdentifierRegistry::Url
    );
    assert_eq!(
        registry_from_identifier("http://files.example/acme/SKILL.md"),
        IdentifierRegistry::Url
    );
    // `github` is a GitHub account here, not a source.
    assert_eq!(
        registry_from_identifier("github/acme-kit/acme-notes"),
        IdentifierRegistry::Unresolved
    );
    assert_eq!(
        registry_from_identifier("acme/skills/acme-notes"),
        IdentifierRegistry::Unresolved
    );
    assert_eq!(
        registry_from_identifier("acme-notes"),
        IdentifierRegistry::Unresolved
    );
}

#[test]
fn short_names_ignore_stray_slashes() {
    assert!(is_short_name("acme-notes"));
    assert!(is_short_name("acme-notes/"));
    assert!(is_short_name("/acme-notes"));
    assert!(is_short_name(" /acme-notes/ "));
    assert!(!is_short_name("clawhub/acme-notes"));
    assert!(!is_short_name("acme/skills/acme-notes"));
    assert_eq!(trimmed_identifier(" /acme-notes/\t"), "acme-notes");
}

#[test]
fn searched_sources_drops_only_the_unsearched_registries() {
    let sources: Vec<SharedHubSearchSource> = vec![
        CatalogSource::new("official", Vec::new()),
        CatalogSource::new("skills-sh", Vec::new()),
        CatalogSource::new("clawhub", Vec::new()),
        CatalogSource::new("github", Vec::new()),
    ];
    let searched = searched_sources(&sources);
    assert_eq!(
        searched
            .iter()
            .map(|source| source.source_id())
            .collect::<Vec<_>>(),
        vec!["official", "github"]
    );
}
