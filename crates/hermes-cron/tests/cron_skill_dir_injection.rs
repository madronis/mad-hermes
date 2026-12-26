#![forbid(unsafe_code)]

//! Cron skill prompts must carry each skill's resolved directory.
//!
//! External skills (from `skills.external_dirs`) do not live under the
//! profile's skills root. Without the absolute directory, cron agents guess
//! `<HERMES_HOME>/skills/<category>/<name>` and fail to run bundled scripts.

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use hermes_cron::{CronSkillPromptEntry, SKILL_DIR_NOTE, render_cron_skill_parts};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const DIRECTORY_MARKER: &str = "[Skill directory: ";

/// The body of the skill called `name`, as its `SKILL.md` carries it.
fn skill_body(name: &str) -> String {
    format!("Body of {name}: run scripts/write.py.")
}

/// Plant `communication/<name>/SKILL.md` with a script beside it and return
/// the directory of the new skill.
fn plant(root: &Path, name: &str) -> TestResult<PathBuf> {
    let skill_dir = root.join("communication").join(name);
    fs::create_dir_all(skill_dir.join("scripts"))?;
    let text = format!(
        "---\nname: {name}\ndescription: test skill\n---\n\n{}\n",
        skill_body(name)
    );
    fs::write(skill_dir.join("SKILL.md"), text)?;
    fs::write(skill_dir.join("scripts").join("write.py"), "print('ok')\n")?;
    Ok(skill_dir)
}

/// The rendered entry of the loaded skill called `name`.
fn entry(name: &str, skill_dir: Option<&Path>) -> CronSkillPromptEntry {
    CronSkillPromptEntry {
        skill_name: name.to_owned(),
        content: skill_body(name),
        skill_dir: skill_dir.map(Path::to_path_buf),
    }
}

/// Two skills on one job, one from an external root and one from the profile's
/// skills root, are each followed by their own resolved directory.
#[test]
fn each_attached_skill_is_followed_by_its_own_directory() -> TestResult {
    let home = tempfile::tempdir()?;
    let external = tempfile::tempdir()?;
    let local = home.path().join("skills");
    fs::create_dir_all(&local)?;
    let external_dir = plant(external.path(), "ext-writer")?;
    let local_dir = plant(&local, "local-writer")?;

    let parts = render_cron_skill_parts(&[
        entry("ext-writer", Some(&external_dir)),
        entry("local-writer", Some(&local_dir)),
    ])?;
    let prompt = parts.join("\n");

    let (_, after_external) = prompt
        .split_once("Body of ext-writer")
        .ok_or("the external skill body is missing")?;
    let (external_block, local_block) = after_external
        .split_once("Body of local-writer")
        .ok_or("the local skill body is missing")?;
    for (block, skill_dir) in [
        (external_block, external_dir.as_path()),
        (local_block, local_dir.as_path()),
    ] {
        assert_eq!(block.matches(DIRECTORY_MARKER).count(), 1);
        let expected = format!(
            "[Skill directory: {}]\n{SKILL_DIR_NOTE}",
            skill_dir.display()
        );
        assert!(block.contains(expected.as_str()));
    }
    Ok(())
}

/// A flat `<name>.md` skill has no directory of its own, so it passes `None`
/// and claims no directory.
#[test]
fn no_directory_is_claimed_for_a_skill_without_one() {
    let parts = render_cron_skill_parts(&[entry("flat-writer", None)])
        .unwrap_or_else(|error| panic!("expected rendered parts, got {error}"));
    let prompt = parts.join("\n");

    assert!(prompt.contains("Body of flat-writer"));
    assert_eq!(prompt.matches(DIRECTORY_MARKER).count(), 0);
    assert_eq!(prompt.matches(SKILL_DIR_NOTE).count(), 0);
}
