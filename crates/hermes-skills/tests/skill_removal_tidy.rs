//! Deterministic integration tests for skill removal and directory tidy-up.
//!
//! A completed removal must survive a denied (or failing) category cleanup,
//! a nonempty category directory must never be a removal candidate, and an
//! interrupted deletion must be reported as such so a blind retry cannot hide
//! partially removed files.

#![forbid(unsafe_code)]

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use hermes_core::HermesHome;
#[cfg(unix)]
use hermes_skills::SkillBatchOp;
use hermes_skills::{SkillFrontmatter, SkillManager};
use tempfile::TempDir;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

fn manager() -> TestResult<(TempDir, SkillManager)> {
    let home = TempDir::new()?;
    let hermes = HermesHome::new(home.path(), "default")?;
    Ok((home, SkillManager::new(&hermes, Vec::new())))
}

fn frontmatter(name: &str, category: Option<&str>) -> SkillFrontmatter {
    SkillFrontmatter {
        name: name.to_owned(),
        description: format!("{name} skill."),
        category: category.map(str::to_owned),
        ..SkillFrontmatter::default()
    }
}

fn write_skill(directory: &Path, name: &str) -> TestResult {
    fs::create_dir_all(directory)?;
    fs::write(
        directory.join("SKILL.md"),
        format!("---\nname: {name}\ndescription: {name} skill.\n---\nbody\n"),
    )?;
    Ok(())
}

/// A completed removal survives the category cleanup that follows it: the
/// skill is gone, the empty category is tidied away, and the skills root
/// itself always remains.
#[test]
fn completed_removal_tidies_the_empty_category_but_never_the_root() -> TestResult {
    let (home, manager) = manager()?;
    let record = manager.create(&frontmatter("devops-tool", Some("devops")), "body")?;
    let skill_dir = record
        .path
        .parent()
        .ok_or("no skill directory")?
        .to_path_buf();

    assert!(manager.remove("devops-tool")?);
    assert!(!skill_dir.exists());
    assert!(
        !home.path().join("skills/devops").exists(),
        "empty category tidied"
    );
    assert!(
        home.path().join("skills").is_dir(),
        "the skills root survives"
    );
    // Removal stays idempotent after the tidy.
    assert!(!manager.remove("devops-tool")?);
    Ok(())
}

/// A category directory that still holds a sibling is never a removal
/// candidate: the sibling survives the cleanup untouched.
#[test]
fn cleanup_never_attempts_to_remove_a_nonempty_category() -> TestResult {
    let (home, manager) = manager()?;
    let record = manager.create(&frontmatter("my-skill", Some("devops")), "body")?;
    let sibling = home.path().join("skills/devops/other");
    fs::create_dir_all(&sibling)?;

    assert!(manager.remove("my-skill")?);
    assert!(!record.path.exists());
    assert!(sibling.is_dir(), "the sibling must never be removed");
    assert!(home.path().join("skills/devops").is_dir());
    Ok(())
}

/// A removal interrupted partway is reported as such: the delete did not
/// finish, some files may already be gone, and the operator must inspect
/// before retrying instead of blindly re-running.
#[test]
fn interrupted_deletion_reports_partial_result() -> TestResult {
    let (home, manager) = manager()?;
    let skill_dir: PathBuf = home.path().join("skills/custom/deep-fail");
    write_skill(&skill_dir, "deep-fail")?;
    // A directory chain under a pruned support directory that is deeper
    // than the confined removal walk allows (256 levels) while keeping the
    // full path under macOS PATH_MAX (1024 bytes): the recursive removal
    // fails partway through the tree on every platform.
    let mut chain = skill_dir.join("references");
    for _ in 0..265 {
        chain.push("a");
    }
    fs::create_dir_all(&chain)?;
    fs::write(chain.join("b"), "deep")?;

    let error = manager
        .remove("deep-fail")
        .err()
        .ok_or("expected a failure")?;
    let message = error.to_string();
    assert!(message.contains("did not finish"), "{message}");
    assert!(message.contains("before retrying"), "{message}");
    assert!(message.contains("deep-fail"), "{message}");
    assert!(
        skill_dir.is_dir(),
        "an interrupted removal must leave the directory"
    );
    // The category tidy-up never runs for an interrupted removal.
    assert!(home.path().join("skills/custom").is_dir());
    // Unwind the deep chain iteratively before TempDir drops so platforms
    // with small default thread stacks (such as Windows) do not recurse
    // through 265 nested directories during test teardown.
    let _ = fs::remove_file(chain.join("b"));
    let mut cursor = chain.as_path();
    while cursor.starts_with(&skill_dir) {
        let _ = fs::remove_dir(cursor);
        let Some(parent) = cursor.parent() else {
            break;
        };
        cursor = parent;
    }
    Ok(())
}

/// Removing a supporting file tidies the directory it emptied, strictly
/// inside the skill; the skill itself (still holding its `SKILL.md`)
/// always survives.
#[cfg(unix)]
#[test]
fn completed_file_removal_survives_the_parent_cleanup() -> TestResult {
    let (_home, manager) = manager()?;
    let record = manager.create(&frontmatter("my-skill", Some("devops")), "body")?;
    let skill_dir = record
        .path
        .parent()
        .ok_or("no skill directory")?
        .to_path_buf();
    fs::create_dir_all(skill_dir.join("references"))?;
    fs::write(skill_dir.join("references/api.md"), "test")?;

    let outcome =
        manager.apply_batch(&[SkillBatchOp::remove_file("my-skill", "references/api.md")]);
    assert!(outcome.success, "{outcome:?}");
    assert!(!skill_dir.join("references/api.md").exists());
    assert!(
        !skill_dir.join("references").exists(),
        "emptied parent tidied"
    );
    assert!(skill_dir.join("SKILL.md").is_file(), "the skill survives");
    assert!(skill_dir.is_dir());
    Ok(())
}

/// A supporting-file removal whose parent directory still holds entries
/// never tidies that parent.
#[cfg(unix)]
#[test]
fn file_removal_keeps_a_nonempty_parent_directory() -> TestResult {
    let (_home, manager) = manager()?;
    let record = manager.create(&frontmatter("my-skill", Some("devops")), "body")?;
    let skill_dir = record
        .path
        .parent()
        .ok_or("no skill directory")?
        .to_path_buf();
    fs::create_dir_all(skill_dir.join("references"))?;
    fs::write(skill_dir.join("references/api.md"), "test")?;
    fs::write(skill_dir.join("references/keep.txt"), "kept")?;

    let outcome =
        manager.apply_batch(&[SkillBatchOp::remove_file("my-skill", "references/api.md")]);
    assert!(outcome.success, "{outcome:?}");
    assert!(!skill_dir.join("references/api.md").exists());
    assert!(
        skill_dir.join("references/keep.txt").is_file(),
        "a nonempty directory must never be a tidy candidate"
    );
    assert!(skill_dir.join("references").is_dir());
    Ok(())
}
