//! Follow-up regression coverage for revocation-aware configuration and pickers.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_lines)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use hermes_core::HermesHome;
use hermes_security::strip_windows_verbatim_drive;
use hermes_skills::revoked::{self, Revocation, RevocationList};
use hermes_skills::{
    EnvironmentGates, InstalledRevocations, SkillConfigCatalog, SkillConfigEntry, SkillLookupError,
    SkillManager, SkillRecord, SkillSource,
};
use serde_json::{Value, json};
use tempfile::tempdir;
use time::OffsetDateTime;

const REASON: &str = "Listed by the December 2026 campaign review";
const ACTION: &str = "Rotate any credentials this skill could have read.";

fn manager(home: &Path) -> SkillManager {
    SkillManager::new(&HermesHome::new(home, "default").unwrap(), Vec::new())
}

/// Canonical spelling discovery records for a folder.
///
/// Windows canonicalization resolves an 8.3 short tempdir name to its long
/// form and adds a `\\?\` local-drive prefix that discovery strips, so
/// catalog paths must be compared through this helper instead of the lexical
/// path a test built.
fn canonical(path: &Path) -> PathBuf {
    let canonical = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    strip_windows_verbatim_drive(&canonical)
}

fn write_skill(
    root: &Path,
    relative: &str,
    name: &str,
    environments: Option<&str>,
    body: &str,
) -> PathBuf {
    let folder = root.join(relative);
    fs::create_dir_all(&folder).unwrap();
    let path = folder.join("SKILL.md");
    let environments =
        environments.map_or_else(String::new, |tags| format!("environments: [{tags}]\n"));
    fs::write(
        &path,
        format!("---\nname: {name}\ndescription: test description\n{environments}---\n{body}\n"),
    )
    .unwrap();
    path
}

fn revoke(home: &Path, repo: &str) {
    let feed = json!({"revoked": [{
        "repo": repo,
        "reason": REASON,
        "date": "2026-12-23",
        "action": ACTION,
    }]});
    revoked::save_feed_bytes(home, &serde_json::to_vec(&feed).unwrap()).unwrap();
}

#[allow(clippy::needless_pass_by_value)]
fn hub_lock(home: &Path, installs: Value) {
    let directory = home.join("skills/.hub");
    fs::create_dir_all(&directory).unwrap();
    fs::write(
        directory.join("lock.json"),
        serde_json::to_vec(&json!({"installed": installs})).unwrap(),
    )
    .unwrap();
}

#[test]
fn percent_encoded_repository_segments_match_case_insensitively_in_sources_and_locks() {
    let identifiers = [
        "https://raw.githubusercontent.com/%45vil/pack/main/helper/SKILL.md",
        "https://raw.githubusercontent.com/evil/%50ack/main/helper/SKILL.md",
        "https://github.com/%45vil/%50ack/raw/main/helper/SKILL.md",
        "https://cdn.jsdelivr.net/%47h/%45vil/%50ack@1.0/SKILL.md",
        "https://api.github.com/%52epos/%45vil/%50ack/contents/helper/SKILL.md",
        "well-known:https://evil.github.io/%50ack/.well-known/skills/helper",
        "https://github.com/evil/pack.%47IT",
    ];
    let listed = RevocationList::from_entries(vec![Revocation {
        reason: REASON.to_owned(),
        date: "2026-12-23".to_owned(),
        repo: "evil/pack".to_owned(),
        hash: String::new(),
        action: ACTION.to_owned(),
    }]);
    for identifier in identifiers {
        for use_metadata in [false, true] {
            let mut metadata = BTreeMap::new();
            if use_metadata {
                metadata.insert(
                    "source_url".to_owned(),
                    identifier
                        .strip_prefix("well-known:")
                        .unwrap_or(identifier)
                        .to_owned(),
                );
            }
            let requested = if use_metadata {
                "https://example.com/placeholder/SKILL.md"
            } else {
                identifier
            };
            let repos = revoked::source_repos(requested, "github", Some(&metadata));
            assert!(
                repos.contains("evil/pack"),
                "{use_metadata}: {identifier} -> {repos:?}"
            );
            assert!(
                listed
                    .refuse_install(requested, "github", Some(&metadata), "")
                    .is_err()
            );
            let record = revoked::LockRecord {
                name: "helper".to_owned(),
                identifier: identifier.to_owned(),
                source: "github".to_owned(),
                metadata: metadata.clone(),
                content_hash: String::new(),
                install_path: Some("helper".to_owned()),
            };
            assert!(listed.match_installed(&record).is_some(), "{identifier}");
            if use_metadata {
                let metadata_record = revoked::LockRecord {
                    identifier: "https://example.com/placeholder/SKILL.md".to_owned(),
                    ..record
                };
                assert!(
                    listed.match_installed(&metadata_record).is_some(),
                    "{identifier}"
                );
            }
        }
        assert_eq!(
            revoked::source_repos(
                "https://raw.githubusercontent.com/%47ood/pack/main/helper/SKILL.md",
                "",
                None,
            ),
            BTreeSet::from(["good/pack".to_owned()])
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn distinct_case_differing_real_folders_do_not_claim_each_others_revocations() {
    let home = tempdir().unwrap();
    let skills = home.path().join("skills");
    let revoked_file = write_skill(&skills, "hub/helper", "helper", None, "REVOKED");
    let clean_file = write_skill(&skills, "hub/HELPER", "HELPER", None, "CLEAN");
    hub_lock(
        home.path(),
        json!({"helper": {
            "identifier": "evil/pack/helper",
            "source": "github",
            "install_path": "hub/helper",
        }}),
    );
    revoke(home.path(), "evil/pack");
    let resolver = InstalledRevocations::new(home.path());
    assert!(resolver.notice(&revoked_file).is_some());
    assert!(resolver.notice(&clean_file).is_none());
    assert!(resolver.notice(&skills.join("missing/SKILL.md")).is_none());
}

#[cfg(unix)]
#[test]
fn symlink_aliases_match_revocation_by_real_folder_identity() {
    let home = tempdir().unwrap();
    let skills = home.path().join("skills");
    let revoked_file = write_skill(&skills, "hub/helper", "helper", None, "REVOKED");
    hub_lock(
        home.path(),
        json!({"helper": {
            "identifier": "evil/pack/helper",
            "source": "github",
            "install_path": "hub/helper",
        }}),
    );
    revoke(home.path(), "evil/pack");
    let alias = skills.join("alias-helper");
    std::os::unix::fs::symlink(revoked_file.parent().unwrap(), &alias).unwrap();
    let notice = InstalledRevocations::new(home.path())
        .notice(&alias.join("SKILL.md"))
        .expect("the real revoked folder owns the alias");
    assert!(notice.contains(REASON));
}

#[test]
fn environment_hidden_revoked_rows_remain_config_notices_but_never_picker_choices() {
    let home = tempdir().unwrap();
    let skills = home.path().join("skills");
    let evil = write_skill(&skills, "evil/helper", "helper", Some("s6"), "REVOKED");
    write_skill(&skills, "clean/helper", "helper", None, "CLEAN");
    write_skill(
        &skills,
        "clean/hidden",
        "hidden",
        Some("s6"),
        "HIDDEN CLEAN",
    );
    hub_lock(
        home.path(),
        json!({"helper": {
            "identifier": "evil/pack/helper",
            "source": "github",
            "install_path": "evil/helper",
        }}),
    );
    revoke(home.path(), "evil/pack");
    let manager = manager(home.path());
    let mut gates = EnvironmentGates::new();
    gates.record_answer("s6", false);
    let catalog = manager.configuration_catalog(&mut gates, true).unwrap();

    let helper: Vec<_> = catalog
        .entries()
        .iter()
        .filter(|entry| entry.load_name == "helper")
        .collect();
    assert_eq!(helper.len(), 2, "{:?}", catalog.entries());
    let revoked_row = helper.iter().find(|entry| entry.revoked.is_some()).unwrap();
    assert!(!revoked_row.visible);
    assert_eq!(revoked_row.record.path, canonical(&evil));
    assert!(revoked_row.revoked.as_deref().unwrap().contains(REASON));
    assert!(revoked_row.revoked.as_deref().unwrap().contains(ACTION));
    assert!(
        !catalog
            .entries()
            .iter()
            .any(|entry| entry.record.name == "hidden")
    );
    assert!(
        !manager
            .discover()
            .unwrap()
            .iter()
            .any(|record| record.path == canonical(&evil))
    );

    let selected: Vec<_> = catalog
        .picker_rows()
        .into_iter()
        .map(|entry| entry.load_name.as_str())
        .collect();
    assert_eq!(selected, ["helper"]);
    assert_eq!(catalog.revocation_notices().len(), 1);
    assert!(
        !manager
            .configuration_catalog(&mut gates, false)
            .unwrap()
            .entries()
            .iter()
            .any(|entry| entry.revoked.is_some())
    );

    let disabled = BTreeSet::from([
        "ghost".to_owned(),
        "revoked-hidden".to_owned(),
        "helper".to_owned(),
    ]);
    let merged = catalog.merge_disabled_selection(&disabled, &BTreeSet::new());
    assert_eq!(
        merged,
        BTreeSet::from([
            "ghost".to_owned(),
            "revoked-hidden".to_owned(),
            "helper".to_owned()
        ])
    );
    assert_eq!(catalog.selection_counts(&merged), (0, 1));
    let kept = catalog.merge_disabled_selection(&disabled, &BTreeSet::from(["helper".to_owned()]));
    assert_eq!(
        kept,
        BTreeSet::from(["ghost".to_owned(), "revoked-hidden".to_owned()])
    );
    assert_eq!(catalog.selection_counts(&kept), (1, 0));
}

#[test]
fn path_targets_clean_duplicate_and_all_name_forms_reject_ambiguous_management() {
    let home = tempdir().unwrap();
    let skills = home.path().join("skills");
    let evil = write_skill(&skills, "helper", "old-helper", None, "REVOKED");
    let clean = write_skill(&skills, "other", "helper", None, "CLEAN");
    hub_lock(
        home.path(),
        json!({"helper": {
            "identifier": "evil/pack/helper",
            "source": "github",
            "install_path": "helper",
        }}),
    );
    revoke(home.path(), "evil/pack");
    let manager = manager(home.path());
    let mut gates = EnvironmentGates::new();
    let catalog = manager.configuration_catalog(&mut gates, true).unwrap();
    let clean_dir = clean.parent().unwrap();
    assert!(matches!(
        catalog.resolve_managed_skill(&manager, "helper", None, Some(&skills)),
        Err(SkillLookupError::Ambiguous { .. })
    ));
    for bad_path in ["", "/etc/passwd"] {
        assert!(matches!(
            catalog.resolve_managed_skill(&manager, "helper", Some(bad_path), Some(&skills)),
            Err(SkillLookupError::Missing { .. })
        ));
    }
    let selected = catalog
        .resolve_managed_skill(&manager, "helper", clean_dir.to_str(), Some(&skills))
        .unwrap();
    assert_eq!(selected, canonical(clean_dir));
    assert!(manager.read_at(&selected).unwrap().contains("CLEAN"));
    manager
        .rewrite_at(
            &selected,
            "---\nname: helper\ndescription: test description\n---\nUPDATED CLEAN\n",
        )
        .unwrap();
    assert!(
        fs::read_to_string(&clean)
            .unwrap()
            .contains("UPDATED CLEAN")
    );
    assert!(fs::read_to_string(&evil).unwrap().contains("REVOKED"));
    manager.set_skill_locked("other", true).unwrap();
    assert!(manager.locked_skill_names().contains("other"));
    assert!(!manager.locked_skill_names().contains("helper"));

    let relative_record = SkillRecord {
        name: "cat/sub".to_owned(),
        description: "relative".to_owned(),
        category: Some("cat".to_owned()),
        tags: Vec::new(),
        triggers: Vec::new(),
        source: SkillSource::UserHome,
        path: skills.join("cat/sub/SKILL.md"),
        content_sha256: "0".repeat(64),
        updated_at: OffsetDateTime::UNIX_EPOCH,
    };
    let crossed = SkillConfigCatalog::from_entries(vec![
        SkillConfigEntry {
            record: relative_record.clone(),
            managed_record: None,
            load_name: "sub".to_owned(),
            revoked: Some("revoked relative".to_owned()),
            visible: true,
            relative_path: Some("cat/sub".to_owned()),
        },
        SkillConfigEntry {
            record: SkillRecord {
                name: "different".to_owned(),
                path: skills.join("other-cat/sub/SKILL.md"),
                ..relative_record
            },
            managed_record: None,
            load_name: "cat/sub".to_owned(),
            revoked: None,
            visible: true,
            relative_path: Some("other-cat/sub".to_owned()),
        },
    ]);
    assert!(matches!(
        crossed.reject_ambiguous("cat/sub", Some(&skills)),
        Err(SkillLookupError::Ambiguous { .. })
    ));
}

#[test]
fn two_component_nested_names_reject_revoked_ambiguity_and_only_clean_folders_resolve() {
    let home = tempdir().unwrap();
    let skills = home.path().join("skills");
    let evil = write_skill(&skills, "a/x/helper", "old-helper", None, "REVOKED");
    let clean = write_skill(&skills, "z/x/helper", "clean-helper", None, "CLEAN");
    hub_lock(
        home.path(),
        json!({"helper": {
            "identifier": "evil/pack/helper",
            "source": "github",
            "install_path": "a/x/helper",
        }}),
    );
    revoke(home.path(), "evil/pack");
    let manager = manager(home.path());
    let catalog = manager
        .configuration_catalog(&mut EnvironmentGates::new(), true)
        .unwrap();
    assert_eq!(catalog.entries().len(), 2);

    assert!(matches!(
        catalog.reject_ambiguous("x/helper", Some(&skills)),
        Err(SkillLookupError::Ambiguous { .. })
    ));
    assert!(matches!(
        catalog.resolve_managed_skill(&manager, "x/helper", None, Some(&skills)),
        Err(SkillLookupError::Ambiguous { .. })
    ));

    // The revoked row stays a notice in the catalog.
    assert!(
        catalog
            .entries()
            .iter()
            .any(|entry| entry.record.path == canonical(&evil) && entry.revoked.is_some())
    );

    // Lookup still finds the revoked folder so a load can report why it is
    // refused; only the clean folder resolves as a management target.
    let outcome = catalog.resolve_managed_skill(&manager, "a/x/helper", None, Some(&skills));
    assert!(
        matches!(outcome, Err(SkillLookupError::Missing { .. })),
        "a revoked install is never a management target: {outcome:?}"
    );

    let found = manager.find("z/x/helper").unwrap().unwrap();
    assert_eq!(found.path, canonical(&clean));
    let resolved_dir = catalog
        .resolve_managed_skill(&manager, "z/x/helper", None, Some(&skills))
        .unwrap();
    assert_eq!(resolved_dir, canonical(clean.parent().unwrap()));
}

#[test]
fn overlapping_roots_dedup_real_folders_but_distinct_duplicate_names_stay_ambiguous() {
    let home = tempdir().unwrap();
    let skills = home.path().join("skills");
    write_skill(&skills, "one", "twin", None, "ONE");
    let manager = SkillManager::new(
        &HermesHome::new(home.path(), "default").unwrap(),
        vec![(SkillSource::Optional, skills.clone())],
    );
    let mut gates = EnvironmentGates::new();
    assert_eq!(
        manager
            .configuration_catalog(&mut gates, true)
            .unwrap()
            .entries()
            .len(),
        1
    );
    assert_eq!(
        manager
            .configuration_catalog(&mut gates, true)
            .unwrap()
            .entries()[0]
            .record
            .source,
        SkillSource::UserHome
    );

    write_skill(&skills, "two", "twin", None, "TWO");
    let catalog = manager.configuration_catalog(&mut gates, true).unwrap();
    assert_eq!(catalog.entries().len(), 2);
    assert!(matches!(
        catalog.reject_ambiguous("twin", Some(&skills)),
        Err(SkillLookupError::Ambiguous { .. })
    ));
}

#[cfg(unix)]
#[test]
fn linked_aliases_keep_distinct_load_names_and_project_links_resolve_to_managed_folder() {
    let home = tempdir().unwrap();
    let skills = home.path().join("skills");
    write_skill(&skills, "real", "shared", None, "SHARED");
    std::os::unix::fs::symlink(skills.join("real"), skills.join("alias")).unwrap();
    write_skill(&skills, "mine", "mine", None, "ORIGINAL");
    let project = tempdir().unwrap();
    let project_skills = project.path().join(".hermes/skills");
    fs::create_dir_all(&project_skills).unwrap();
    std::os::unix::fs::symlink(skills.join("mine"), project_skills.join("mine")).unwrap();
    let shared_alias = project_skills.join("alias-shared");
    std::os::unix::fs::symlink(skills.join("real"), &shared_alias).unwrap();
    let manager = SkillManager::new(
        &HermesHome::new(home.path(), "default").unwrap(),
        vec![(SkillSource::Project, project_skills.clone())],
    );
    let mut gates = EnvironmentGates::new();
    let catalog = manager.configuration_catalog(&mut gates, true).unwrap();
    let names: BTreeSet<&str> = catalog
        .entries()
        .iter()
        .map(|entry| entry.load_name.as_str())
        .collect();
    assert!(names.contains("shared"));
    assert!(names.contains("alias"));
    let shared_entry = catalog.find_by_path(&shared_alias).unwrap();
    let shared_managed = shared_entry.managed_record.as_ref().unwrap();
    assert_eq!(shared_managed.name, "shared");
    assert_eq!(
        shared_managed.path,
        canonical(&skills.join("real/SKILL.md"))
    );
    let resolved = catalog
        .resolve_managed_skill(
            &manager,
            "alias-shared",
            shared_alias.to_str(),
            Some(&skills),
        )
        .unwrap();
    assert_eq!(resolved, canonical(&skills.join("real")));

    let linked = project_skills.join("mine");
    let resolved = catalog
        .resolve_managed_skill(&manager, "mine", linked.to_str(), Some(&skills))
        .unwrap();
    assert_eq!(resolved, canonical(&skills.join("mine")));
    manager
        .rewrite_at(
            &resolved,
            "---\nname: mine\ndescription: test description\n---\nEDITED\n",
        )
        .unwrap();
    assert!(
        fs::read_to_string(skills.join("mine/SKILL.md"))
            .unwrap()
            .contains("EDITED")
    );

    let outside = tempdir().unwrap();
    let outside_skill = write_skill(outside.path(), "escape", "escape", None, "OUTSIDE");
    std::os::unix::fs::symlink(
        outside_skill.parent().unwrap(),
        project_skills.join("escape"),
    )
    .unwrap();
    let catalog = manager.configuration_catalog(&mut gates, true).unwrap();
    for path in [
        project_skills.join("escape"),
        outside_skill.parent().unwrap().to_path_buf(),
    ] {
        assert!(matches!(
            catalog.resolve_managed_skill(&manager, "escape", path.to_str(), Some(&skills)),
            Err(SkillLookupError::Missing { .. })
        ));
    }
}

#[cfg(unix)]
#[test]
fn name_only_alias_resolution_uses_the_real_managed_folder_and_fails_closed() {
    let home = tempdir().unwrap();
    let skills = home.path().join("skills");
    let target_file = write_skill(&skills, "mine", "shared", None, "MANAGED");
    let target_dir = target_file.parent().unwrap();
    std::os::unix::fs::symlink(target_dir, skills.join("alias")).unwrap();
    let manager = manager(home.path());
    let mut gates = EnvironmentGates::new();
    let catalog = manager.configuration_catalog(&mut gates, true).unwrap();
    let resolved = catalog
        .resolve_managed_skill(&manager, "alias", None, Some(&skills))
        .unwrap();
    assert_eq!(resolved, canonical(target_dir));
    assert!(manager.read_at(&resolved).unwrap().contains("MANAGED"));
    assert_eq!(
        manager.set_skill_locked_at(&resolved, true).unwrap(),
        "mine"
    );
    assert_eq!(
        manager.locked_skill_names(),
        BTreeSet::from(["mine".to_owned()])
    );

    write_skill(&skills, "second", "other", None, "SECOND");
    let project = tempdir().unwrap();
    let project_skills = project.path().join(".hermes/skills");
    fs::create_dir_all(&project_skills).unwrap();
    std::os::unix::fs::symlink(skills.join("second"), project_skills.join("alias")).unwrap();
    let manager = SkillManager::new(
        &HermesHome::new(home.path(), "default").unwrap(),
        vec![(SkillSource::Project, project_skills)],
    );
    let catalog = manager.configuration_catalog(&mut gates, true).unwrap();
    assert!(matches!(
        catalog.resolve_managed_skill(&manager, "alias", None, Some(&skills)),
        Err(SkillLookupError::Ambiguous { .. })
    ));

    let ghost = SkillRecord {
        name: "ghost".to_owned(),
        description: "unmanaged".to_owned(),
        category: None,
        tags: Vec::new(),
        triggers: Vec::new(),
        source: SkillSource::Optional,
        path: skills.join("ghost/SKILL.md"),
        content_sha256: "0".repeat(64),
        updated_at: OffsetDateTime::UNIX_EPOCH,
    };
    let unmanaged = SkillConfigCatalog::from_entries(vec![SkillConfigEntry {
        record: ghost,
        managed_record: None,
        load_name: "ghost-alias".to_owned(),
        revoked: None,
        visible: true,
        relative_path: None,
    }]);
    assert!(matches!(
        unmanaged.resolve_managed_skill(&manager, "ghost-alias", None, Some(&skills)),
        Err(SkillLookupError::Missing { .. })
    ));
}

#[test]
fn read_only_and_unmanaged_alias_paths_cannot_lock_a_managed_leaf() {
    let home = tempdir().unwrap();
    let skills = home.path().join("skills");
    let victim_file = write_skill(&skills, "victim", "managed-victim", None, "MANAGED");
    let optional = tempdir().unwrap();
    let optional_file = write_skill(optional.path(), "victim", "optional-copy", None, "OPTIONAL");
    let optional_dir = optional_file.parent().unwrap();
    let manager = SkillManager::new(
        &HermesHome::new(home.path(), "default").unwrap(),
        vec![(SkillSource::Optional, optional.path().to_path_buf())],
    );
    let catalog = manager
        .configuration_catalog(&mut EnvironmentGates::new(), true)
        .unwrap();
    assert!(matches!(
        catalog.resolve_managed_skill(
            &manager,
            "optional-copy",
            optional_dir.to_str(),
            Some(&skills),
        ),
        Err(SkillLookupError::Missing { .. })
    ));
    assert!(manager.set_skill_locked_at(optional_dir, true).is_err());
    assert_eq!(manager.locked_skill_names().len(), 0);

    #[cfg(unix)]
    {
        let alias = skills.join("outside-link");
        std::os::unix::fs::symlink(optional_dir, &alias).unwrap();
        assert!(manager.set_skill_locked_at(&alias, true).is_err());
        assert_eq!(manager.locked_skill_names().len(), 0);
    }

    let key = manager
        .set_skill_locked_at(victim_file.parent().unwrap(), true)
        .unwrap();
    assert_eq!(key, "victim");
    assert_eq!(manager.locked_skill_names(), BTreeSet::from([key]));
}

#[test]
fn a_unique_hand_copy_matching_only_a_hash_is_revoked_everywhere() {
    let home = tempdir().unwrap();
    let skills = home.path().join("skills");
    let skill_md = write_skill(&skills, "single/unique", "unique", None, "HAND COPY");
    let directory = skill_md.parent().unwrap();
    let digest = revoked::content_hash(directory).unwrap();
    let feed = json!({"revoked": [{
        "hash": digest,
        "reason": REASON,
        "date": "2026-12-23",
        "action": ACTION,
    }]});
    revoked::save_feed_bytes(home.path(), &serde_json::to_vec(&feed).unwrap()).unwrap();
    let manager = manager(home.path());

    assert_eq!(manager.discover().unwrap().len(), 0);
    let discovered = manager.find("unique").unwrap().unwrap();
    assert_eq!(manager.filter_revoked(vec![discovered]).len(), 0);
    assert_eq!(manager.search("unique").unwrap().len(), 0);
    match manager.load("unique").unwrap() {
        hermes_skills::SkillLoadOutcome::Revoked { notice, .. } => {
            assert!(notice.contains(REASON));
            assert!(notice.contains(ACTION));
        }
        other => panic!("expected a hash-only revocation, got {other:?}"),
    }

    let catalog = manager
        .configuration_catalog(&mut EnvironmentGates::new(), true)
        .unwrap();
    assert_eq!(catalog.entries().len(), 1);
    let entry = &catalog.entries()[0];
    let notice = entry.revoked.as_deref().unwrap();
    assert!(notice.contains(REASON));
    assert!(notice.contains(ACTION));
    assert_eq!(catalog.picker_rows().len(), 0);
    assert_eq!(catalog.revocation_notices(), [notice]);
}

#[test]
fn resolve_managed_skill_refuses_revoked_targets_by_name_and_path() {
    let home = tempdir().unwrap();
    let skills = home.path().join("skills");
    let revoked_file = write_skill(&skills, "hub/helper", "helper", None, "REVOKED");
    hub_lock(
        home.path(),
        json!({"helper": {
            "identifier": "evil/pack/helper",
            "source": "github",
            "install_path": "hub/helper",
        }}),
    );
    let manager = manager(home.path());
    let catalog = manager
        .configuration_catalog(&mut EnvironmentGates::new(), true)
        .unwrap();
    assert!(
        catalog
            .entries()
            .iter()
            .any(|entry| entry.record.path == canonical(&revoked_file) && entry.revoked.is_none()),
        "the row is clean until the listing names its source"
    );

    // The listing lands after the catalog was built: the target is checked
    // again when it is resolved, so a stale catalog cannot hand out the skill.
    revoke(home.path(), "evil/pack");
    assert_eq!(
        manager.find("helper").unwrap().unwrap().path,
        canonical(&revoked_file),
        "lookup still locates the folder so a load can report the refusal"
    );
    for name in ["helper", "hub/helper"] {
        let outcome = catalog.resolve_managed_skill(&manager, name, None, Some(&skills));
        assert!(
            matches!(outcome, Err(SkillLookupError::Missing { .. })),
            "{name} must not resolve to a revoked install: {outcome:?}"
        );
    }
    let by_path = catalog.resolve_managed_skill(
        &manager,
        "helper",
        Some(revoked_file.parent().unwrap().to_str().unwrap()),
        Some(&skills),
    );
    assert!(
        matches!(by_path, Err(SkillLookupError::Missing { .. })),
        "an exact revoked path selects no target: {by_path:?}"
    );

    // A catalog built after the listing carries the notice and refuses too.
    let fresh = manager
        .configuration_catalog(&mut EnvironmentGates::new(), true)
        .unwrap();
    assert!(
        fresh
            .entries()
            .iter()
            .any(|entry| entry.record.path == canonical(&revoked_file) && entry.revoked.is_some())
    );
    assert!(matches!(
        fresh.resolve_managed_skill(&manager, "helper", None, Some(&skills)),
        Err(SkillLookupError::Missing { .. })
    ));
    assert_eq!(fresh.picker_rows(), Vec::<&SkillConfigEntry>::new());
    assert!(
        fs::read_to_string(&revoked_file)
            .unwrap()
            .contains("REVOKED")
    );
}

#[test]
fn resolve_managed_skill_refuses_an_unmanaged_skill_that_lookup_finds() {
    let home = tempdir().unwrap();
    let skills = home.path().join("skills");
    fs::create_dir_all(&skills).unwrap();
    let optional = tempdir().unwrap();
    let optional_file = write_skill(optional.path(), "ghost", "ghost", None, "OPTIONAL");
    let manager = SkillManager::new(
        &HermesHome::new(home.path(), "default").unwrap(),
        vec![(SkillSource::Optional, canonical(optional.path()))],
    );
    let catalog = manager
        .configuration_catalog(&mut EnvironmentGates::new(), true)
        .unwrap();
    assert!(
        catalog
            .entries()
            .iter()
            .any(|entry| entry.record.path == canonical(&optional_file))
    );
    assert!(
        manager.find("ghost").unwrap().is_some(),
        "lookup answers for the read-only copy"
    );
    for path in [
        None,
        Some(optional_file.parent().unwrap().to_str().unwrap()),
    ] {
        let outcome = catalog.resolve_managed_skill(&manager, "ghost", path, Some(&skills));
        assert!(
            matches!(outcome, Err(SkillLookupError::Missing { .. })),
            "a read-only copy is never a management target: {outcome:?}"
        );
    }

    // Once a managed copy exists under the user's tree it resolves instead,
    // and the optional copy stays untouched.
    let managed_file = write_skill(&skills, "custom/ghost", "ghost", None, "MANAGED");
    let catalog = manager
        .configuration_catalog(&mut EnvironmentGates::new(), true)
        .unwrap();
    let resolved = catalog
        .resolve_managed_skill(&manager, "ghost", None, Some(&skills))
        .unwrap();
    assert_eq!(resolved, canonical(managed_file.parent().unwrap()));
    assert_eq!(
        fs::read_to_string(&optional_file).unwrap(),
        "---\nname: ghost\ndescription: test description\n---\nOPTIONAL\n"
    );
}
