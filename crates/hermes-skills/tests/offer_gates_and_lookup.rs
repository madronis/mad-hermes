//! Offer-time gate fidelity across cold listings and persisted snapshots.
//!
//! Platform tags, runtime environment tags, required applications, and
//! conditional tool rules are separate host facts. A malformed value in one
//! skill must never hide or fail its siblings, and the same document must
//! receive the same verdict on a cold scan and after a snapshot round trip.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use hermes_core::HermesHome;
use hermes_skills::{
    EnvironmentGates, SKILL_INDEX_SNAPSHOT_VERSION, SkillIndexSnapshot, SkillListingCache,
    SkillManager, SkillManifestSignature,
};
use tempfile::TempDir;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

fn home() -> TestResult<(TempDir, HermesHome)> {
    let directory = TempDir::new()?;
    let home = HermesHome::new(directory.path(), "default")?;
    Ok((directory, home))
}

fn write_skill(root: &Path, name: &str, extra: &str) -> TestResult {
    let directory = root.join("review").join(name);
    fs::create_dir_all(&directory)?;
    fs::write(
        directory.join("SKILL.md"),
        format!("---\nname: {name}\ndescription: fixture\n{extra}---\nbody\n"),
    )?;
    Ok(())
}

fn listed_names(
    manager: &SkillManager,
    gates: &mut EnvironmentGates,
    cache: &mut SkillListingCache,
) -> TestResult<Vec<String>> {
    let records = cache.listing(manager, gates, None)?;
    Ok(records.into_iter().map(|record| record.name).collect())
}

/// Malformed `platforms:` values reach the same verdict on a cold listing and
/// after a snapshot round trip. A platform snapshot is not an environment
/// snapshot: storing it must not make the environment verdict disappear.
#[test]
fn platform_gates_are_consistent_across_cold_and_snapshot_paths() -> TestResult {
    let (directory, hermes) = home()?;
    let skills = directory.path().join("skills");
    write_skill(&skills, "no-platform", "")?;
    write_skill(&skills, "host-platform", "platforms: [linux]\n")?;
    write_skill(&skills, "mapped-platform", "platforms: {linux: true}\n")?;
    write_skill(&skills, "number-platform", "platforms: 5\n")?;
    write_skill(&skills, "blank-platform", "platforms: [plan9, '']\n")?;
    let manager = SkillManager::new(&hermes, Vec::new());
    let mut gates = EnvironmentGates::new().with_platform_host("linux");
    let mut cache = SkillListingCache::new();

    let expected = vec![
        "blank-platform".to_owned(),
        "host-platform".to_owned(),
        "no-platform".to_owned(),
    ];
    assert_eq!(listed_names(&manager, &mut gates, &mut cache)?, expected);
    assert_eq!(
        listed_names(&manager, &mut gates, &mut cache)?,
        expected,
        "the cached view must keep the same platform verdict"
    );

    let snapshot = SkillIndexSnapshot::capture(&manager, None)?;
    let restored = SkillIndexSnapshot::from_json(&snapshot.to_json()?)?;
    let mut fresh_gates = EnvironmentGates::new().with_platform_host("linux");
    let from_snapshot = restored
        .visible(&mut fresh_gates)
        .into_iter()
        .map(|record| record.name)
        .collect::<Vec<_>>();
    assert_eq!(from_snapshot, expected);
    Ok(())
}

/// A non-empty environment declaration that names only a blank tag is hidden,
/// exactly like it is on every start; an absent declaration stays visible.
#[test]
fn blank_environment_tag_stays_hidden_through_a_snapshot() -> TestResult {
    let (directory, hermes) = home()?;
    let skills = directory.path().join("skills");
    write_skill(&skills, "blank-environment", "environments: ['']\n")?;
    write_skill(&skills, "plain", "")?;
    let manager = SkillManager::new(&hermes, Vec::new());
    let mut gates = EnvironmentGates::new();
    let mut cache = SkillListingCache::new();

    assert_eq!(
        listed_names(&manager, &mut gates, &mut cache)?,
        vec!["plain"]
    );
    let snapshot = SkillIndexSnapshot::capture(&manager, None)?;
    let mut fresh = EnvironmentGates::new();
    let names = snapshot
        .visible(&mut fresh)
        .into_iter()
        .map(|record| record.name)
        .collect::<Vec<_>>();
    assert_eq!(names, vec!["plain"]);
    Ok(())
}

/// App and conditional gates are context-dependent, so a changed verdict is
/// honored on the next listing without clearing the cache.
#[test]
fn context_dependent_gates_are_reevaluated() -> TestResult {
    let (directory, hermes) = home()?;
    let skills = directory.path().join("skills");
    write_skill(&skills, "plain", "")?;
    write_skill(&skills, "needs-app", "requires_apps: [demo-app]\n")?;
    let manager = SkillManager::new(&hermes, Vec::new());
    let mut gates = EnvironmentGates::new();
    let mut cache = SkillListingCache::new();

    assert_eq!(
        listed_names(&manager, &mut gates, &mut cache)?,
        vec!["plain"]
    );
    gates.record_app_answer("demo-app", true);
    assert_eq!(
        listed_names(&manager, &mut gates, &mut cache)?,
        vec!["needs-app", "plain"]
    );
    gates.record_app_answer("demo-app", false);
    assert_eq!(
        listed_names(&manager, &mut gates, &mut cache)?,
        vec!["plain"]
    );
    Ok(())
}

/// One odd condition is ignored while a real unmet requirement still hides
/// only its own skill. Required applications fail closed when no detector is
/// registered.
#[test]
fn odd_conditions_never_empty_the_rest_of_the_list() -> TestResult {
    let (directory, hermes) = home()?;
    let skills = directory.path().join("skills");
    write_skill(&skills, "plain", "")?;
    write_skill(
        &skills,
        "odd-number",
        "metadata:\n  hermes:\n    requires_tools: 5\n",
    )?;
    write_skill(
        &skills,
        "odd-boolean",
        "metadata:\n  hermes:\n    requires_tools: true\n",
    )?;
    write_skill(
        &skills,
        "needs-missing-tool",
        "metadata:\n  hermes:\n    requires_tools: no-such-tool\n",
    )?;
    write_skill(
        &skills,
        "needs-known-tool",
        "metadata:\n  hermes:\n    requires_tools: demo-tool\n",
    )?;
    write_skill(
        &skills,
        "needs-missing-app",
        "requires_apps: [no-such-app]\n",
    )?;
    let manager = SkillManager::new(&hermes, Vec::new());
    let mut gates = EnvironmentGates::new();
    gates.set_tool_context(
        Some(BTreeSet::from(["demo-tool".to_owned()])),
        Some(BTreeSet::new()),
    );
    let mut cache = SkillListingCache::new();

    assert_eq!(
        listed_names(&manager, &mut gates, &mut cache)?,
        vec![
            "needs-known-tool".to_owned(),
            "odd-boolean".to_owned(),
            "odd-number".to_owned(),
            "plain".to_owned(),
        ]
    );
    Ok(())
}

/// A directory spelling resolves without depending on an unrelated malformed
/// document, and the returned record still carries its declared display name.
#[test]
fn directory_first_lookup_returns_the_requested_folder_alias() -> TestResult {
    let (directory, hermes) = home()?;
    let skills = directory.path().join("skills");
    write_skill(&skills, "target-folder", "")?;
    let target = skills.join("review/target-folder/SKILL.md");
    fs::write(
        &target,
        "---\nname: display-name\ndescription: fixture\n---\nbody from target\n",
    )?;
    let malformed = skills.join("review/other/SKILL.md");
    fs::create_dir_all(malformed.parent().ok_or("malformed parent")?)?;
    fs::write(&malformed, "---\nname: [unterminated\n---\n")?;
    let manager = SkillManager::new(&hermes, Vec::new());

    let found = manager.find("target-folder")?;
    let found = found.ok_or("directory alias did not resolve")?;
    assert_eq!(found.name, "display-name");
    let (record, body) = manager.get("target-folder")?.ok_or("get failed")?;
    assert_eq!(record.name, "display-name");
    assert_eq!(body, "body from target\n");
    Ok(())
}

/// A snapshot written by an incompatible schema is refused instead of being
/// read with missing gate fields as ungated.
#[test]
fn unknown_snapshot_version_is_rejected() -> TestResult {
    let (directory, hermes) = home()?;
    write_skill(&directory.path().join("skills"), "plain", "")?;
    let manager = SkillManager::new(&hermes, Vec::new());
    let snapshot = SkillIndexSnapshot::capture(&manager, None)?;
    let mut value: serde_json::Value = serde_json::from_str(&snapshot.to_json()?)?;
    value["version"] = serde_json::json!(SKILL_INDEX_SNAPSHOT_VERSION + 1);
    assert!(SkillIndexSnapshot::from_json(&value.to_string()).is_err());
    Ok(())
}

/// The manifest compares scans by listed path, not canonical target. An
/// unread alias path is a distinct row, and an extra or changed row rejects
/// reuse.
#[test]
fn manifest_compares_reads_by_listed_path() -> TestResult {
    let (directory, hermes) = home()?;
    write_skill(&directory.path().join("skills"), "plain", "")?;
    let manager = SkillManager::new(&hermes, Vec::new());
    let snapshot = SkillIndexSnapshot::capture(&manager, None)?;
    let mut read: BTreeMap<PathBuf, SkillManifestSignature> = snapshot
        .manifest
        .iter()
        .map(|entry| (entry.path.clone(), entry.signature.clone()))
        .collect();
    assert!(snapshot.matches_read(&read));
    assert!(snapshot.is_cacheable());

    let listed = snapshot
        .manifest
        .first()
        .ok_or("snapshot manifest is empty")?
        .path
        .clone();
    let alias = listed.with_file_name("alias.md");
    read.insert(
        alias,
        SkillManifestSignature::ReadError {
            kind: "not_found".to_owned(),
        },
    );
    assert!(
        !snapshot.matches_read(&read),
        "an extra read row rejects reuse"
    );

    read.remove(&listed);
    assert!(
        !snapshot.matches_read(&read),
        "an unread listed row rejects reuse"
    );
    Ok(())
}

/// An empty manifest over listed entries is a stale or partial snapshot, not a
/// reusable one: it must fail consistency, cacheability, and even an empty read
/// comparison, and loading it must be refused.
#[test]
fn empty_manifest_over_listed_entries_is_refused() -> TestResult {
    let (directory, hermes) = home()?;
    write_skill(&directory.path().join("skills"), "plain", "")?;
    let manager = SkillManager::new(&hermes, Vec::new());
    let snapshot = SkillIndexSnapshot::capture(&manager, None)?;
    assert!(!snapshot.entries.is_empty(), "fixture must list a skill");

    let mut value: serde_json::Value = serde_json::from_str(&snapshot.to_json()?)?;
    value["manifest"] = serde_json::json!([]);
    let raw = value.to_string();
    assert!(
        SkillIndexSnapshot::from_json(&raw).is_err(),
        "an empty manifest must not load over listed entries"
    );
    let decoded: SkillIndexSnapshot = serde_json::from_str(&raw)?;
    assert!(!decoded.manifest_is_consistent());
    assert!(!decoded.is_cacheable());
    assert!(
        !decoded.matches_read(&BTreeMap::new()),
        "an empty read map must not match a listing with entries"
    );
    Ok(())
}

/// Every digest row must be 64 lowercase ASCII hexadecimal characters; empty,
/// short, oversized, uppercase, and non-hex values are all refused.
#[test]
fn malformed_manifest_digests_are_refused() -> TestResult {
    let (directory, hermes) = home()?;
    write_skill(&directory.path().join("skills"), "plain", "")?;
    let manager = SkillManager::new(&hermes, Vec::new());
    let snapshot = SkillIndexSnapshot::capture(&manager, None)?;
    let base: serde_json::Value = serde_json::from_str(&snapshot.to_json()?)?;
    let valid = "a".repeat(64);
    let malformed = [
        String::new(),
        "abc".to_owned(),
        "g".repeat(64),
        "A".repeat(64),
        "a".repeat(63),
        format!("{valid}b"),
    ];

    for digest in malformed {
        let mut value = base.clone();
        value["manifest"][0]["signature"]["value"]["sha256"] = serde_json::json!(digest.as_str());
        let raw = value.to_string();
        assert!(
            SkillIndexSnapshot::from_json(&raw).is_err(),
            "malformed digest must not load: {digest:?}"
        );
        let decoded: SkillIndexSnapshot = serde_json::from_str(&raw)?;
        assert!(
            !decoded.manifest_is_consistent(),
            "malformed digest must fail consistency: {digest:?}"
        );
        assert!(
            !decoded.is_cacheable(),
            "malformed digest must not be cacheable: {digest:?}"
        );
        assert!(
            !decoded
                .manifest
                .first()
                .ok_or("manifest row missing")?
                .signature
                .is_valid(),
            "malformed digest must fail signature validation: {digest:?}"
        );
    }
    Ok(())
}

/// A known toolsets context with an unknown tools context must fail open for
/// tool-only rules while still evaluating toolset rules.
#[test]
fn unknown_tools_fail_open_while_toolsets_are_evaluated() -> TestResult {
    let (directory, hermes) = home()?;
    let skills = directory.path().join("skills");
    write_skill(&skills, "plain", "")?;
    write_skill(
        &skills,
        "needs-missing-tool",
        "metadata:\n  hermes:\n    requires_tools: [absent-tool]\n",
    )?;
    write_skill(
        &skills,
        "falls-back-for-known-tool",
        "metadata:\n  hermes:\n    fallback_for_tools: [demo-tool]\n",
    )?;
    write_skill(
        &skills,
        "needs-missing-toolset",
        "metadata:\n  hermes:\n    requires_toolsets: [absent-toolset]\n",
    )?;
    write_skill(
        &skills,
        "falls-back-for-known-toolset",
        "metadata:\n  hermes:\n    fallback_for_toolsets: [demo-toolset]\n",
    )?;
    let manager = SkillManager::new(&hermes, Vec::new());
    let mut gates = EnvironmentGates::new();
    gates.set_tool_context(None, Some(BTreeSet::from(["demo-toolset".to_owned()])));
    let mut cache = SkillListingCache::new();
    let mut names = listed_names(&manager, &mut gates, &mut cache)?;
    names.sort();

    assert_eq!(
        names,
        vec![
            "falls-back-for-known-tool".to_owned(),
            "needs-missing-tool".to_owned(),
            "plain".to_owned(),
        ],
        "unknown tools fail open; known toolsets still gate"
    );
    Ok(())
}

/// A known tools context with an unknown toolsets context is the symmetric
/// case: toolset-only rules fail open while tool rules are still evaluated.
#[test]
fn unknown_toolsets_fail_open_while_tools_are_evaluated() -> TestResult {
    let (directory, hermes) = home()?;
    let skills = directory.path().join("skills");
    write_skill(&skills, "plain", "")?;
    write_skill(
        &skills,
        "needs-missing-tool",
        "metadata:\n  hermes:\n    requires_tools: [absent-tool]\n",
    )?;
    write_skill(
        &skills,
        "falls-back-for-known-tool",
        "metadata:\n  hermes:\n    fallback_for_tools: [demo-tool]\n",
    )?;
    write_skill(
        &skills,
        "needs-missing-toolset",
        "metadata:\n  hermes:\n    requires_toolsets: [absent-toolset]\n",
    )?;
    write_skill(
        &skills,
        "falls-back-for-known-toolset",
        "metadata:\n  hermes:\n    fallback_for_toolsets: [demo-toolset]\n",
    )?;
    let manager = SkillManager::new(&hermes, Vec::new());
    let mut gates = EnvironmentGates::new();
    gates.set_tool_context(Some(BTreeSet::from(["demo-tool".to_owned()])), None);
    let mut cache = SkillListingCache::new();
    let mut names = listed_names(&manager, &mut gates, &mut cache)?;
    names.sort();

    assert_eq!(
        names,
        vec![
            "falls-back-for-known-toolset".to_owned(),
            "needs-missing-toolset".to_owned(),
            "plain".to_owned(),
        ],
        "unknown toolsets fail open; known tools still gate"
    );
    Ok(())
}
