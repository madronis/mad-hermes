//! Pending approvals forward consolidated skill names only after commit.
//!
//! A curated deletion may still be waiting for approval when the curator's
//! report is produced. Approval therefore forwards the flattened source-to-
//! destination names, and a forwarding failure warns the approver without
//! replaying the committed deletion.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::path::Path;

use hermes_core::HermesHome;
use hermes_skills::{PendingAction, PendingSkillOp, SkillManager, SkillPendingStore};
use tempfile::TempDir;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

fn home() -> TestResult<(TempDir, HermesHome)> {
    let directory = TempDir::new()?;
    let home = HermesHome::new(directory.path(), "default")?;
    Ok((directory, home))
}

fn write_skill(root: &Path, name: &str) -> TestResult {
    write_skill_declaring(root, name, name)
}

fn write_skill_declaring(root: &Path, folder: &str, declared_name: &str) -> TestResult {
    let directory = root.join("review").join(folder);
    fs::create_dir_all(&directory)?;
    fs::write(
        directory.join("SKILL.md"),
        format!("---\nname: {declared_name}\ndescription: fixture\n---\nbody\n"),
    )?;
    Ok(())
}

/// A committed consolidation forwards its flattened names. A forwarding
/// failure yields a warning but never keeps the already-applied record
/// pending for a second delete.
#[test]
fn approved_deletion_forwards_names_and_warns_on_failure() -> TestResult {
    let (directory, hermes) = home()?;
    let skills = directory.path().join("skills");
    write_skill(&skills, "leaf")?;
    write_skill(&skills, "guide")?;
    let manager = SkillManager::new(&hermes, Vec::new());
    let mut store = SkillPendingStore::new();
    let id = store
        .stage(PendingSkillOp::new(PendingAction::Delete, "leaf").with_absorbed_into("guide"))?;
    let mut forwarded: Option<BTreeMap<String, String>> = None;

    let outcome = store
        .approve_with_forwarding(&manager, &id, |consolidated| {
            forwarded = Some(consolidated.clone());
            Err("scheduled store unavailable".to_owned())
        })
        .ok_or("approval did not run")?;

    let forwarded = forwarded.ok_or("forwarding did not run")?;
    assert_eq!(forwarded.get("leaf").map(String::as_str), Some("guide"));
    assert!(outcome.success, "{outcome:?}");
    assert!(outcome.warning.is_some(), "{outcome:?}");
    assert!(
        outcome
            .warning
            .as_deref()
            .is_some_and(|warning| warning.contains("Check scheduled jobs")),
        "{outcome:?}"
    );
    assert!(
        store.get_pending(&id).is_none(),
        "the committed delete stays consumed"
    );
    assert!(!skills.join("review/leaf").exists());
    Ok(())
}

/// Successful forwarding leaves no approver warning.
#[test]
fn approved_deletion_with_successful_forwarding_has_no_warning() -> TestResult {
    let (directory, hermes) = home()?;
    let skills = directory.path().join("skills");
    write_skill(&skills, "leaf")?;
    write_skill(&skills, "guide")?;
    let manager = SkillManager::new(&hermes, Vec::new());
    let mut store = SkillPendingStore::new();
    let id = store
        .stage(PendingSkillOp::new(PendingAction::Delete, "leaf").with_absorbed_into("guide"))?;
    let mut forwarded = false;

    let outcome = store
        .approve_with_forwarding(&manager, &id, |consolidated| {
            forwarded = consolidated.get("leaf").is_some();
            Ok(())
        })
        .ok_or("approval did not run")?;

    assert!(forwarded);
    assert!(outcome.success, "{outcome:?}");
    assert_eq!(outcome.warning, None);
    Ok(())
}

/// An ordinary approval does not forward anything; forwarding is an explicit
/// curator-path decision.
#[test]
fn ordinary_approval_does_not_forward() -> TestResult {
    let (directory, hermes) = home()?;
    let skills = directory.path().join("skills");
    write_skill(&skills, "leaf")?;
    let manager = SkillManager::new(&hermes, Vec::new());
    let mut store = SkillPendingStore::new();
    let id = store
        .stage(PendingSkillOp::new(PendingAction::Delete, "leaf").with_absorbed_into("guide"))?;

    let outcome = store.approve(&manager, &id).ok_or("approval did not run")?;
    assert!(outcome.success, "{outcome:?}");
    assert_eq!(outcome.warning, None);
    Ok(())
}

/// `approve_all` must offer the same forwarding hook as a single approval, so
/// attaching a forwarder is never silently ignored for queued records.
#[test]
fn approve_all_forwards_every_consolidated_deletion() -> TestResult {
    let (directory, hermes) = home()?;
    let skills = directory.path().join("skills");
    write_skill(&skills, "leaf-one")?;
    write_skill(&skills, "leaf-two")?;
    write_skill(&skills, "guide")?;
    let manager = SkillManager::new(&hermes, Vec::new());
    let mut store = SkillPendingStore::new();
    store.stage(
        PendingSkillOp::new(PendingAction::Delete, "leaf-one").with_absorbed_into("guide"),
    )?;
    store.stage(
        PendingSkillOp::new(PendingAction::Delete, "leaf-two").with_absorbed_into("guide"),
    )?;
    let mut forwarded = Vec::new();

    let outcomes = store.approve_all_with_forwarding(&manager, |consolidated| {
        forwarded.push(consolidated.clone());
        Ok(())
    });

    assert_eq!(outcomes.len(), 2, "{outcomes:?}");
    assert!(
        outcomes.iter().all(|outcome| outcome.success),
        "{outcomes:?}"
    );
    assert_eq!(forwarded.len(), 2, "every committed delete must forward");
    let mut sources: Vec<&str> = forwarded
        .iter()
        .flat_map(|consolidated| consolidated.keys().map(String::as_str))
        .collect();
    sources.sort_unstable();
    assert_eq!(sources, vec!["leaf-one", "leaf-two"]);
    assert!(forwarded.iter().all(|consolidated| {
        consolidated
            .values()
            .all(|destination| destination == "guide")
    }));
    assert!(!skills.join("review/leaf-one").exists());
    assert!(!skills.join("review/leaf-two").exists());
    Ok(())
}

/// A reference that spells one skill's directory while another skill declares
/// that same text as its display name resolves directory-first everywhere:
/// the preflighted directory is deleted and forwarding names the exact
/// deleted skill rather than the ambiguous reference.
#[test]
fn swapped_directory_and_display_names_delete_the_preflighted_target() -> TestResult {
    let (directory, hermes) = home()?;
    let skills = directory.path().join("skills");
    write_skill_declaring(&skills, "alpha", "beta")?;
    write_skill_declaring(&skills, "beta", "alpha")?;
    write_skill(&skills, "guide")?;
    let manager = SkillManager::new(&hermes, Vec::new());

    let planned = manager
        .find("alpha")?
        .ok_or("directory alias did not resolve")?;
    assert_eq!(planned.name, "beta");
    assert!(
        planned.path.ends_with("review/alpha/SKILL.md"),
        "directory spelling must win: {}",
        planned.path.display()
    );

    let mut store = SkillPendingStore::new();
    let id = store
        .stage(PendingSkillOp::new(PendingAction::Delete, "alpha").with_absorbed_into("guide"))?;
    let mut forwarded: Option<BTreeMap<String, String>> = None;
    let outcome = store
        .approve_with_forwarding(&manager, &id, |consolidated| {
            forwarded = Some(consolidated.clone());
            Ok(())
        })
        .ok_or("approval did not run")?;

    assert!(outcome.success, "{outcome:?}");
    assert!(
        !skills.join("review/alpha").exists(),
        "the preflighted directory must be the deleted one"
    );
    assert!(
        skills.join("review/beta").exists(),
        "an aliased display name must not redirect the deletion"
    );
    let forwarded = forwarded.ok_or("forwarding did not run")?;
    assert_eq!(
        forwarded.get("beta").map(String::as_str),
        Some("guide"),
        "forwarding must name the exact deleted skill: {forwarded:?}"
    );
    assert!(
        !forwarded.contains_key("alpha"),
        "the ambiguous directory spelling must not be forwarded: {forwarded:?}"
    );
    Ok(())
}

/// The preflighted deletion target is re-verified at removal time: an edited
/// document is refused, and a vanished directory reports nothing to remove
/// instead of deleting whichever skill now answers the old reference.
#[test]
fn preflighted_deletion_refuses_a_changed_or_vanished_target() -> TestResult {
    let (directory, hermes) = home()?;
    let skills = directory.path().join("skills");
    write_skill(&skills, "target")?;
    let manager = SkillManager::new(&hermes, Vec::new());
    let record = manager.find("target")?.ok_or("target skill missing")?;
    let planned_dir = record
        .path
        .parent()
        .ok_or("target has no directory")?
        .to_path_buf();

    fs::write(
        &record.path,
        "---\nname: renamed\ndescription: fixture\n---\nbody\n",
    )?;
    assert!(
        manager
            .remove_preflighted(&planned_dir, &record.name, &record.content_sha256)
            .is_err(),
        "a target changed after preflight must be refused"
    );
    assert!(planned_dir.exists(), "a refused deletion removes nothing");

    fs::remove_dir_all(&planned_dir)?;
    assert!(
        !manager.remove_preflighted(&planned_dir, &record.name, &record.content_sha256)?,
        "a vanished target reports nothing to remove"
    );
    Ok(())
}
