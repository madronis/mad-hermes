//! Batch rollback and alias safety.
//!
//! A destructive batch operation must not write the same real file twice
//! through two spellings of one skill, and a batch must not edit a skill whose
//! pre-edit directory could not be copied for undo. Failed batches leave no
//! history revision behind.

#![cfg(unix)]
#![forbid(unsafe_code)]

use std::error::Error;
use std::fs;
use std::path::Path;

use hermes_core::HermesHome;
use hermes_skills::{SkillBatchOp, SkillLedger, SkillManager};
use tempfile::TempDir;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

fn manager() -> TestResult<(TempDir, SkillManager)> {
    let directory = TempDir::new()?;
    let home = HermesHome::new(directory.path(), "default")?;
    Ok((directory, SkillManager::new(&home, Vec::new())))
}

fn write_skill(root: &Path, folder: &str, declared_name: &str) -> TestResult {
    let directory = root.join("work").join(folder);
    fs::create_dir_all(&directory)?;
    fs::write(
        directory.join("SKILL.md"),
        format!("---\nname: {declared_name}\ndescription: fixture\n---\nbody\n"),
    )?;
    Ok(())
}

/// Writing one supporting file through the folder spelling and then through
/// the display-name spelling is refused before either write is applied.
#[test]
fn destructive_write_through_an_alias_is_refused() -> TestResult {
    let (_directory, manager) = manager()?;
    let skills = manager.skills_root().to_path_buf();
    write_skill(&skills, "sample", "display")?;
    let target = skills.join("work/sample/references/a.md");

    let outcome = manager.apply_batch(&[
        SkillBatchOp::write_file("sample", "references/a.md", "first"),
        SkillBatchOp::write_file("display", "references/a.md", "last"),
    ]);

    assert!(!outcome.success, "{outcome:?}");
    assert_eq!(outcome.failed_index, Some(1), "{outcome:?}");
    assert_eq!(outcome.operations_applied, 0, "{outcome:?}");
    assert!(
        outcome
            .error
            .as_deref()
            .is_some_and(|error| error.contains("silently discard")),
        "{outcome:?}"
    );
    assert!(!target.exists(), "no destructive write may survive");
    Ok(())
}

/// A targeted patch after a destructive write is additive and stays legal.
#[test]
fn patch_after_write_through_an_alias_is_allowed() -> TestResult {
    let (_directory, manager) = manager()?;
    let skills = manager.skills_root().to_path_buf();
    write_skill(&skills, "sample", "display")?;
    let target = skills.join("work/sample/references/a.md");

    let mut patch = SkillBatchOp::patch("display", "first", "second");
    patch.file_path = Some("references/a.md".to_owned());
    let outcome = manager.apply_batch(&[
        SkillBatchOp::write_file("sample", "references/a.md", "first"),
        patch,
    ]);

    assert!(outcome.success, "{outcome:?}");
    assert_eq!(fs::read_to_string(target)?, "second");
    Ok(())
}

/// A pre-existing skill whose directory cannot be copied for undo is refused
/// before the first edit, and a failed batch leaves no ledger revision.
#[test]
fn batch_refuses_edits_without_an_undo_copy_and_records_no_history() -> TestResult {
    let (directory, manager) = manager()?;
    let skills = manager.skills_root().to_path_buf();
    write_skill(&skills, "managed", "managed")?;
    let original = fs::read(skills.join("work/managed/SKILL.md"))?;
    let outside = directory.path().join("outside.txt");
    fs::write(&outside, "outside")?;
    std::os::unix::fs::symlink(&outside, skills.join("work/managed/outside.txt"))?;
    let ledger = SkillLedger::open(directory.path().join("ledger"))?;

    let outcome = manager.apply_batch(&[SkillBatchOp::patch("managed", "body", "changed")]);

    assert!(!outcome.success, "{outcome:?}");
    assert_eq!(outcome.operations_applied, 0, "{outcome:?}");
    assert!(
        outcome
            .error
            .as_deref()
            .is_some_and(|error| error.contains("snapshot")),
        "{outcome:?}"
    );
    assert_eq!(fs::read(skills.join("work/managed/SKILL.md"))?, original);
    assert!(
        ledger.history("managed")?.is_empty(),
        "a rolled-back edit must not appear in history"
    );
    Ok(())
}

/// Two skills that declare the same display name are not guessed between;
/// the folder spelling still resolves the intended one.
#[test]
fn ambiguous_display_name_is_refused_while_folder_name_resolves() -> TestResult {
    let (_directory, manager) = manager()?;
    let skills = manager.skills_root().to_path_buf();
    write_skill(&skills, "alpha", "shared")?;
    write_skill(&skills, "beta", "shared")?;

    let refused = manager.apply_batch(&[SkillBatchOp::write_file(
        "shared",
        "references/a.md",
        "data",
    )]);
    assert!(!refused.success, "{refused:?}");
    assert_eq!(refused.operations_applied, 0, "{refused:?}");
    assert!(!skills.join("work/alpha/references/a.md").exists());
    assert!(!skills.join("work/beta/references/a.md").exists());

    let resolved =
        manager.apply_batch(&[SkillBatchOp::write_file("alpha", "references/a.md", "data")]);
    assert!(resolved.success, "{resolved:?}");
    assert_eq!(
        fs::read_to_string(skills.join("work/alpha/references/a.md"))?,
        "data"
    );
    Ok(())
}
