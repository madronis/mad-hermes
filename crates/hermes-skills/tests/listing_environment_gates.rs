//! Deterministic integration tests for environment-gated skill listings.
//!
//! `environments:` verdicts change without any file changing, so a cached
//! listing must be re-validated against every detector it was filtered with
//! before it is served, and one listing pass must give equivalent gates a
//! single consistent verdict.

#![forbid(unsafe_code)]

use std::error::Error;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hermes_core::HermesHome;
use hermes_skills::{EnvironmentGates, SkillListingCache, SkillManager, SkillRecord, SkillSource};
use tempfile::TempDir;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

/// The state a flipping detector reads: it answers the current selection and,
/// when armed, flips the selection right after the first reading.
#[derive(Debug, Default)]
struct FlipState {
    on: bool,
    flip: bool,
}

fn lock<T>(value: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    value
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn gated_home() -> TestResult<(TempDir, HermesHome)> {
    let home = TempDir::new()?;
    let hermes = HermesHome::new(home.path(), "default")?;
    Ok((home, hermes))
}

fn write_skill(directory: &Path, name: &str, body: &str) -> TestResult {
    fs::create_dir_all(directory)?;
    fs::write(
        directory.join("SKILL.md"),
        format!("---\nname: {name}\ndescription: gated fixture\n---\n{body}"),
    )?;
    Ok(())
}
fn write_named_skill(directory: &Path, raw: &str) -> TestResult {
    fs::create_dir_all(directory)?;
    fs::write(directory.join("SKILL.md"), raw)?;
    Ok(())
}

fn skill_document(frontmatter_name: &str, environments: &str) -> String {
    format!(
        "---\nname: {frontmatter_name}\ndescription: d\nenvironments: {environments}\n---\nbody\n"
    )
}

fn listed_names(
    manager: &SkillManager,
    gates: &mut EnvironmentGates,
    cache: &mut SkillListingCache,
) -> TestResult<Vec<String>> {
    let records = cache
        .listing(manager, gates, None)
        .map_err(|error| format!("listing failed: {error}"))?;
    let mut names: Vec<String> = records.into_iter().map(|record| record.name).collect();
    names.sort();
    Ok(names)
}

/// A Kanban-gated skill must appear and disappear with the selection without
/// any cache clear, on the local tier and on an external tier alike.
#[test]
fn cached_listing_follows_kanban_selection_on_every_tier() -> TestResult {
    let (home, hermes) = gated_home()?;
    let external = TempDir::new()?;
    write_named_skill(
        &home.path().join("skills/review/local-task"),
        &skill_document("local-task", "[kanban]"),
    )?;
    write_named_skill(
        &external.path().join("review/ext-task"),
        &skill_document("ext-task", "[kanban]"),
    )?;
    let manager = SkillManager::new(
        &hermes,
        vec![(SkillSource::Optional, external.path().to_path_buf())],
    );

    let selection = Arc::new(Mutex::new(false));
    let mut gates = EnvironmentGates::new();
    gates.register_detector(
        "kanban",
        Arc::new({
            let selection = Arc::clone(&selection);
            move || *lock(&selection)
        }),
    );
    let mut cache = SkillListingCache::new();

    let off = listed_names(&manager, &mut gates, &mut cache)?;
    assert_eq!(off, Vec::<String>::new());
    *lock(&selection) = true;
    let on = listed_names(&manager, &mut gates, &mut cache)?;
    assert_eq!(on, vec!["ext-task".to_owned(), "local-task".to_owned()]);
    *lock(&selection) = false;
    let again = listed_names(&manager, &mut gates, &mut cache)?;
    assert_eq!(again, Vec::<String>::new());

    // The same view is revalidated in place, not duplicated per verdict flip.
    assert_eq!(cache.cached_views(), 1);
    Ok(())
}

/// A Kanban change in the middle of building (or revalidating) a listing must
/// not show one Kanban-gated skill and hide another; the next call then
/// follows the new state.
#[test]
fn one_listing_gives_equivalent_kanban_gates_one_answer() -> TestResult {
    for before in [false, true] {
        let (home, hermes) = gated_home()?;
        let gate_list = [
            ("mixed", "[kanban, s6]"),
            ("plain", "[kanban]"),
            ("scalar", "' Kanban '"),
        ];
        for (name, gate) in gate_list {
            write_named_skill(
                &home.path().join("skills/review").join(name),
                &skill_document(name, gate),
            )?;
        }
        let manager = SkillManager::new(&hermes, Vec::new());

        let state = Arc::new(Mutex::new(FlipState {
            on: before,
            flip: true,
        }));
        let mut gates = EnvironmentGates::new();
        gates.record_answer("s6", false);
        gates.register_detector(
            "kanban",
            Arc::new({
                let state = Arc::clone(&state);
                move || {
                    let mut state = lock(&state);
                    let answer = state.on;
                    if state.flip {
                        state.on = !answer;
                        state.flip = false;
                    }
                    answer
                }
            }),
        );
        let mut cache = SkillListingCache::new();
        let all: Vec<String> = gate_list
            .iter()
            .map(|(name, _)| (*name).to_owned())
            .collect();
        let expected = |on: bool| -> Vec<String> { if on { all.clone() } else { Vec::new() } };

        assert_eq!(
            listed_names(&manager, &mut gates, &mut cache)?,
            expected(before),
            "flips mid-build"
        );
        lock(&state).flip = true;
        assert_eq!(
            listed_names(&manager, &mut gates, &mut cache)?,
            expected(!before),
            "flips back mid-revalidation"
        );
        assert_eq!(
            listed_names(&manager, &mut gates, &mut cache)?,
            expected(before)
        );
    }
    Ok(())
}

/// Disabled views cache separately, and a returned listing is an owned copy:
/// caller mutations never poison the cached view.
#[test]
fn disabled_views_cache_separately_and_returns_owned_copies() -> TestResult {
    let (home, hermes) = gated_home()?;
    write_skill(
        &home.path().join("skills/custom/skill-one"),
        "skill-one",
        "body",
    )?;
    write_skill(
        &home.path().join("skills/custom/skill-two"),
        "skill-two",
        "body",
    )?;
    let manager = SkillManager::new(&hermes, Vec::new());
    let mut gates = EnvironmentGates::new();
    let mut cache = SkillListingCache::new();

    let disabled = vec!["skill-two".to_owned()];
    let filtered = cache.listing(&manager, &mut gates, Some(&disabled))?;
    let everything = cache.listing(&manager, &mut gates, None)?;
    let names = |records: &[SkillRecord]| -> Vec<String> {
        records.iter().map(|record| record.name.clone()).collect()
    };
    assert_eq!(names(&filtered), vec!["skill-one".to_owned()]);
    assert_eq!(
        names(&everything),
        vec!["skill-one".to_owned(), "skill-two".to_owned()]
    );

    let mut mutated = cache.listing(&manager, &mut gates, None)?;
    mutated[0].description.push_str(" mutated by caller");
    let again = cache.listing(&manager, &mut gates, None)?;
    assert_eq!(again[0].description, "gated fixture");
    Ok(())
}

/// Gates fail open: skills with unknown tags or no environments stay visible,
/// while a recorded answer hides a skill without consulting any detector.
#[test]
fn environment_gates_fail_open_for_unknown_tags() -> TestResult {
    let (home, hermes) = gated_home()?;
    write_named_skill(
        &home.path().join("skills/custom/unknown-tag"),
        &skill_document("unknown-tag", "[does-not-exist]"),
    )?;
    write_named_skill(
        &home.path().join("skills/custom/recorded-off"),
        &skill_document("recorded-off", "[s6]"),
    )?;
    write_skill(
        &home.path().join("skills/custom/ungated"),
        "ungated",
        "body",
    )?;
    let manager = SkillManager::new(&hermes, Vec::new());

    let mut gates = EnvironmentGates::new();
    gates.record_answer("s6", false);
    let mut cache = SkillListingCache::new();
    let names = listed_names(&manager, &mut gates, &mut cache)?;
    assert_eq!(names, vec!["ungated".to_owned(), "unknown-tag".to_owned()]);
    Ok(())
}

/// A document that changed between discovery and the environments read still
/// yields the tags that were just read, but never poisons the memo under the
/// record's stale digest: once the original bytes are back, the next pass
/// re-extracts the tags from them instead of serving the raced read.
#[test]
fn raced_environment_read_never_poisons_the_memo() -> TestResult {
    let (home, hermes) = gated_home()?;
    let skill_two_md = home.path().join("skills/custom/skill-two/SKILL.md");
    let gated_doc = skill_document("skill-two", "[s6]");
    let ungated_doc = skill_document("skill-two", "[]");
    write_named_skill(
        &home.path().join("skills/custom/skill-one"),
        &skill_document("skill-one", "[flip]"),
    )?;
    write_named_skill(&home.path().join("skills/custom/skill-two"), &gated_doc)?;
    let manager = SkillManager::new(&hermes, Vec::new());

    // The 'flip' detector rewrites skill-two's document the first time it is
    // consulted - mid-listing, after discovery already hashed the gated
    // document.
    let armed = Arc::new(Mutex::new(true));
    let mut gates = EnvironmentGates::new();
    gates.register_detector(
        "flip",
        Arc::new({
            let armed = Arc::clone(&armed);
            let target = skill_two_md.clone();
            move || {
                let mut armed = lock(&armed);
                if *armed {
                    *armed = false;
                    let _ = fs::write(&target, ungated_doc.as_bytes());
                }
                true
            }
        }),
    );
    gates.record_answer("s6", false);
    // A zero TTL forces every pass to re-scan, so the second pass goes through
    // the environment memo instead of a cached view.
    let mut cache = SkillListingCache::with_ttl(Duration::ZERO);

    // The raced read still yields the tags that were just read, so the
    // transiently ungated document is served for this pass.
    let raced = listed_names(&manager, &mut gates, &mut cache)?;
    assert_eq!(
        raced,
        vec!["skill-one".to_owned(), "skill-two".to_owned()],
        "{raced:?}"
    );
    assert_eq!(
        cache.cached_views(),
        0,
        "a view whose gate read raced the listing must not be cached"
    );

    // With the original gated document back, the next pass re-extracts the
    // tags from those bytes instead of serving the raced read.
    fs::write(&skill_two_md, gated_doc.as_bytes())?;
    let recovered = listed_names(&manager, &mut gates, &mut cache)?;
    assert_eq!(recovered, vec!["skill-one".to_owned()], "{recovered:?}");
    Ok(())
}
