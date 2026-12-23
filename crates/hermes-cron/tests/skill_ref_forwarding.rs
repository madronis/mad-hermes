//! Curator forwarding of scheduled skill references.
//!
//! Consolidated names map to their umbrella target without duplication,
//! pruned names are dropped, order is preserved, and persistence failures
//! leave the in-memory jobs untouched so an approver can be warned.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::error::Error;

use hermes_cron::{
    CronJobRecord, CronStore, normalize_skill_refs, rewrite_skill_refs, rewrite_skill_refs_with,
};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

fn consolidated(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(source, destination)| ((*source).to_owned(), (*destination).to_owned()))
        .collect()
}

/// Consolidation and pruning rewrite only the affected job, preserve order,
/// avoid duplicates, and realign the legacy single-skill field.
#[test]
fn rewrite_maps_and_prunes_without_duplicating_targets() {
    let mut jobs = vec![
        CronJobRecord::new("job-1", "Alpha").with_skills(["bg-skill", "other", "guide"]),
        CronJobRecord::new("job-2", "Beta").with_skills(["other"]),
    ];
    let mut expected = jobs.clone();

    let report = rewrite_skill_refs(
        &mut jobs,
        &consolidated(&[("bg-skill", "guide")]),
        &["other".to_owned()],
    );

    assert_eq!(report.jobs_scanned, 2);
    assert_eq!(report.jobs_updated, 2);
    assert_eq!(
        report.rewrites[0].before,
        vec!["bg-skill", "other", "guide"]
    );
    assert_eq!(report.rewrites[0].after, vec!["guide"]);
    assert_eq!(
        report.rewrites[0]
            .mapped
            .get("bg-skill")
            .map(String::as_str),
        Some("guide")
    );
    assert_eq!(report.rewrites[0].dropped, vec!["other"]);
    assert_eq!(jobs[0].skills, vec!["guide"]);
    assert_eq!(jobs[0].skill.as_deref(), Some("guide"));

    assert_eq!(report.rewrites[1].after, Vec::<String>::new());
    assert_eq!(jobs[1].skills, Vec::<String>::new());
    assert_eq!(jobs[1].skill, None);

    expected[0].skills = vec!["guide".to_owned()];
    expected[0].skill = Some("guide".to_owned());
    expected[1].skills.clear();
    expected[1].skill = None;
    assert_eq!(jobs, expected);
}

/// A name present in both inputs wins as consolidated because it has a usable
/// destination.
#[test]
fn consolidated_wins_over_pruned_for_the_same_name() {
    let mut jobs = vec![CronJobRecord::new("job", "Job").with_skills(["source"])];
    let report = rewrite_skill_refs(
        &mut jobs,
        &consolidated(&[("source", "umbrella")]),
        &["source".to_owned()],
    );
    assert_eq!(report.rewrites.len(), 1);
    assert_eq!(jobs[0].skills, vec!["umbrella"]);
    assert_eq!(report.rewrites[0].dropped, Vec::<String>::new());
}

/// Persistence runs only when something changed and a failure leaves every
/// job untouched.
#[test]
fn persistence_failure_leaves_jobs_unchanged() {
    let mut jobs = vec![CronJobRecord::new("job", "Job").with_skills(["source", "keep"])];
    let before = jobs.clone();
    let result = rewrite_skill_refs_with(
        &mut jobs,
        &consolidated(&[("source", "umbrella")]),
        &[],
        |_| Err("scheduled store unavailable".to_owned()),
    );
    assert!(result.is_err());
    assert_eq!(jobs, before);
}

/// No-op rewrites never invoke the persistence callback.
#[test]
fn unchanged_jobs_skip_persistence() -> TestResult {
    let mut jobs = vec![CronJobRecord::new("job", "Job").with_skills(["keep"])];
    let before = jobs.clone();
    let mut persisted = false;
    let report = rewrite_skill_refs_with(
        &mut jobs,
        &consolidated(&[("absent", "umbrella")]),
        &[],
        |_| {
            persisted = true;
            Ok(())
        },
    )?;
    assert!(report.is_empty(), "{report:?}");
    assert!(!persisted);
    assert_eq!(jobs, before);
    Ok(())
}

/// The in-memory store exposes the same rewrite and persistence semantics.
#[test]
fn store_rewrite_is_transactional() {
    let mut store =
        CronStore::with_jobs([CronJobRecord::new("job", "Job").with_skills(["source", "keep"])]);
    let before = store.clone();
    assert!(
        store
            .rewrite_skill_refs_with(&consolidated(&[("source", "umbrella")]), &[], |_| Err(
                "disk full".to_owned()
            ),)
            .is_err()
    );
    assert_eq!(store, before);

    let report = store.rewrite_skill_refs(&consolidated(&[("source", "umbrella")]), &[]);
    assert_eq!(report.jobs_updated, 1);
    assert_eq!(store.jobs()[0].skills, vec!["umbrella", "keep"]);
}

/// Legacy records with only the single `skill` field normalize and rewrite
/// through the canonical list.
#[test]
fn legacy_single_skill_record_is_forwarded() -> TestResult {
    let mut job: CronJobRecord = serde_json::from_str(
        r#"{"id":"legacy","name":"Legacy","prompt":"run","schedule":"* * * * *","skill":"old"}"#,
    )?;
    assert_eq!(job.normalized_skill_refs(), vec!["old"]);
    let report = rewrite_skill_refs(
        std::slice::from_mut(&mut job),
        &consolidated(&[("old", "new")]),
        &[],
    );
    assert_eq!(report.jobs_updated, 1);
    assert_eq!(job.skill.as_deref(), Some("new"));
    assert_eq!(job.skills, vec!["new"]);
    assert_eq!(
        normalize_skill_refs(
            Some("ignored"),
            Some(&["one".to_owned(), " one ".to_owned()])
        ),
        vec!["one"]
    );
    Ok(())
}
