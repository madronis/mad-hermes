//! Revoked skills: the shipped list, provenance matching, the owning hub
//! lock, symlink containment, the load refusal, and previews.

#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::needless_pass_by_value
)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use hermes_core::{HermesError, HermesHome};
use hermes_skills::revoked::{
    LockRecord, MAX_REVOKED_FEED_BYTES, Revocation, RevocationCandidate, RevocationFeedError,
    RevocationList, UTF8_BOM, bundle_content_hash, bundled_revocations, content_hash,
    installed_notice, installed_notices, parse_feed_bytes, read_feed_file, resolve_install_dir,
    resolve_install_path, save_feed_bytes, saved_feed_path, source_repos, strip_utf8_bom,
};
use hermes_skills::{
    InstalledRevocations, PendingAction, PendingSkillOp, SHIPPED_REVOKED_SKILLS_JSON,
    SkillIndexSnapshot, SkillLoadOutcome, SkillManager, SkillPendingStore,
};
use serde_json::{Value, json};
use tempfile::tempdir;

const REASON: &str = "Listed by the December 2026 campaign review";
const ACTION: &str = "If this skill ever ran, replace your API keys from a clean device.";

fn entry(repo: &str) -> Revocation {
    Revocation {
        reason: REASON.to_owned(),
        date: "2026-12-23".to_owned(),
        repo: repo.to_owned(),
        hash: String::new(),
        action: ACTION.to_owned(),
    }
}

fn entry_with_hash(hash: &str) -> Revocation {
    Revocation {
        reason: REASON.to_owned(),
        date: "2026-12-23".to_owned(),
        repo: String::new(),
        hash: hash.to_owned(),
        action: ACTION.to_owned(),
    }
}

fn write_skill(skills: &Path, relative: &str, name: &str, body: &str) -> PathBuf {
    let directory = skills.join(relative);
    fs::create_dir_all(&directory).unwrap();
    let path = directory.join("SKILL.md");
    fs::write(
        &path,
        format!("---\nname: {name}\ndescription: test skill\n---\n{body}\n"),
    )
    .unwrap();
    path
}

fn manager(home: &Path) -> SkillManager {
    let hermes_home = HermesHome::new(home, "default").unwrap();
    SkillManager::new(&hermes_home, Vec::new())
}

fn write_hub_lock(home: &Path, installed: Value) {
    let directory = home.join("skills").join(".hub");
    fs::create_dir_all(&directory).unwrap();
    fs::write(
        directory.join("lock.json"),
        serde_json::to_vec(&json!({"installed": installed})).unwrap(),
    )
    .unwrap();
}

fn save_feed(home: &Path, entries: Value) {
    let document = serde_json::to_vec(&json!({"revoked": entries})).unwrap();
    save_feed_bytes(home, &document).unwrap();
}

#[test]
fn the_shipped_list_is_the_reviewed_december_2026_campaign() {
    let entries = bundled_revocations();
    assert!(entries.len() >= 72, "{}", entries.len());
    let named = entries
        .iter()
        .find(|entry| entry.repo == "artifactprairie/r3f-drei-kit")
        .expect("the campaign repository is listed");
    assert!(named.reason.contains("December 2026"));
    assert!(named.why().contains("(listed 2026-12-23)"));
    assert!(entries.iter().all(|entry| {
        (!entry.repo.is_empty() || !entry.hash.is_empty())
            && (entry.repo.is_empty() || entry.repo.contains('/'))
    }));
    assert!(!SHIPPED_REVOKED_SKILLS_JSON.contains('\u{2014}'));
}

#[test]
fn install_refusal_matches_repositories_urls_metadata_and_every_spelling() {
    let list = RevocationList::from_entries(vec![entry("evil/pack")]);
    let mut refused = Vec::new();
    for identifier in [
        "evil/pack/helper",
        "skills-sh/evil/pack/helper",
        "skills.sh/evil/pack/helper",
        "skillssh/evil/pack/helper",
        "skillssh//evil/pack/helper",
        "/skills-sh/evil/pack/helper",
        "  /skills.sh/evil/pack/helper ",
        "skils-sh/evil/pack/helper",
        "skils.sh/evil/pack/helper",
        "https://raw.githubusercontent.com/Evil/Pack/main/SKILL.md",
        "https://github.com/evil/pack/tree/main/helper",
        "https://api.github.com/repos/evil/pack/contents/helper",
        "https://cdn.jsdelivr.net/gh/evil/pack@main/helper/SKILL.md",
        "https://skills.sh/evil/pack/helper",
        "https://www.skills.sh/evil/pack/helper",
        "https://skills.sh/evil/pack.git/helper",
    ] {
        let refusal = list
            .refuse_install(identifier, "", None, "")
            .expect_err(identifier);
        let message = refusal.message();
        assert!(
            message.contains("is on the revoked skills list"),
            "{message}"
        );
        assert!(message.contains(REASON), "{message}");
        assert!(
            message.contains("--force and --yes do not override this."),
            "{message}"
        );
        refused.push(identifier);
    }
    assert_eq!(refused.len(), 16);

    let mut metadata = BTreeMap::new();
    metadata.insert(
        "repo_url".to_owned(),
        "https://github.com/evil/pack".to_owned(),
    );
    let refusal = list
        .refuse_install("front/door/helper", "github", Some(&metadata), "")
        .expect_err("metadata names the listed repository");
    assert!(refusal.message().contains(REASON));

    for identifier in [
        "evil/pack-adjacent/helper",
        "clawhub/evil/pack/helper",
        "claw_hub/evil/pack/helper",
        "@someone/evil/pack/helper",
        "official/evil/pack/helper",
        "https://evil-skills.sh/evil/pack/helper",
        "https://sub.skills.sh/evil/pack/helper",
        "https://skills.sh.evil.com/evil/pack/helper",
        "https://www.www.skills.sh/evil/pack/helper",
        "evil-pack-helper",
    ] {
        assert!(
            list.refuse_install(identifier, "", None, "").is_ok(),
            "{identifier} must not be refused"
        );
    }

    let repositories = source_repos(
        "https://raw.githubusercontent.com/Evil/Pack.git/main/SKILL.md",
        "",
        None,
    );
    assert!(repositories.contains("evil/pack"));
    let from_address = source_repos("https://evil.github.io/pack/helper", "", None);
    assert!(from_address.contains("evil/evil.github.io"));
    assert!(from_address.contains("evil/pack"));
}

#[test]
fn repository_identifiers_normalize_percent_scp_and_mirrors() {
    let list = RevocationList::from_entries(vec![entry("evil/pack")]);
    for identifier in [
        "evil/./pack",
        "evil/%70ack",
        "git@github.com:evil/pack.git",
        "https://media.githubusercontent.com/media/evil/pack/refs/heads/main/SKILL.md",
        "https://objects.githubusercontent.com/evil/pack/archive.tar.gz",
        "https://gist.github.com/evil/pack",
    ] {
        let repositories = source_repos(identifier, "", None);
        assert!(
            repositories.contains("evil/pack"),
            "{identifier} -> {repositories:?}"
        );
        assert!(
            list.refuse_install(identifier, "", None, "").is_err(),
            "{identifier} must be refused"
        );
    }

    let decoded = source_repos("evil/%72evoked", "", None);
    assert!(decoded.contains("evil/revoked"), "{decoded:?}");
    let dotted = source_repos("evil/./revoked", "", None);
    assert!(dotted.contains("evil/revoked"), "{dotted:?}");
}

#[test]
fn both_the_requested_and_the_canonical_identifier_are_checked() {
    let list = RevocationList::from_entries(vec![entry("evil/pack")]);
    let candidates = [
        RevocationCandidate {
            identifier: "front/door/helper",
            source: "github",
            metadata: None,
            content_hash: "",
        },
        RevocationCandidate {
            identifier: "evil/pack/helper",
            source: "github",
            metadata: None,
            content_hash: "",
        },
    ];
    let refusal = list
        .refuse_candidates(&candidates)
        .expect_err("the canonical identifier is listed");
    assert!(refusal.message().contains("evil/pack/helper"));

    let reversed = [
        RevocationCandidate {
            identifier: "evil/pack/helper",
            source: "github",
            metadata: None,
            content_hash: "",
        },
        RevocationCandidate {
            identifier: "front/door/helper",
            source: "github",
            metadata: None,
            content_hash: "",
        },
    ];
    assert!(list.refuse_candidates(&reversed).is_err());

    let hashed = RevocationList::from_entries(vec![entry_with_hash("sha256:0123456789abcdef")]);
    let candidates = [RevocationCandidate {
        identifier: "good/pack/helper",
        source: "github",
        metadata: None,
        content_hash: "sha256:0123456789abcdef",
    }];
    assert!(hashed.refuse_candidates(&candidates).is_err());
}

#[test]
fn a_feed_accepts_a_utf8_bom_and_refuses_malformed_or_empty_payloads() {
    let document = br#"{"revoked":[{"repo":"Evil/Pack","reason":"r","date":"2026-12-23"}]}"#;
    let mut with_bom = UTF8_BOM.to_vec();
    with_bom.extend_from_slice(document);
    let (entries, intact) = parse_feed_bytes(&with_bom).unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].repo, "evil/pack");
    assert!(intact);
    assert_eq!(strip_utf8_bom(&with_bom), document.as_slice());

    assert!(matches!(
        parse_feed_bytes(b"{"),
        Err(RevocationFeedError::Malformed(_))
    ));
    assert_eq!(
        parse_feed_bytes(br#"{"revoked":[]}"#),
        Err(RevocationFeedError::Empty)
    );
    assert!(matches!(
        parse_feed_bytes(br#"{"items":[]}"#),
        Err(RevocationFeedError::Malformed(_))
    ));
    assert!(matches!(
        parse_feed_bytes(&vec![b' '; MAX_REVOKED_FEED_BYTES + 1]),
        Err(RevocationFeedError::Oversized(_))
    ));

    let (entries, intact) =
        parse_feed_bytes(br#"{"revoked":[{"repo":"Evil/Pack","hash":"not-a-hash"}]}"#).unwrap();
    assert_eq!(entries.len(), 1);
    assert!(!intact);

    let (entries, intact) = parse_feed_bytes(
        br#"{"revoked":[{"repo":"evil/pack"},{"repo":"bad repo"},{"hash":"sha256:0123456789abcdef"}]}"#,
    )
    .unwrap();
    assert_eq!(entries.len(), 2);
    assert!(!intact);
    assert!(entries.iter().any(|entry| entry.repo == "evil/pack"));
    assert!(
        entries
            .iter()
            .any(|entry| entry.hash == "sha256:0123456789abcdef")
    );
}

#[test]
fn a_malformed_payload_never_replaces_the_saved_copy_and_a_damaged_row_keeps_it() {
    let home = tempdir().unwrap();
    save_feed(
        home.path(),
        json!([{"repo": "evil/pack", "reason": REASON, "date": "2026-12-23"}]),
    );
    assert!(
        read_feed_file(&saved_feed_path(home.path()))
            .iter()
            .any(|entry| entry.repo == "evil/pack")
    );

    assert!(save_feed_bytes(home.path(), b"{not json").is_err());
    assert!(
        read_feed_file(&saved_feed_path(home.path()))
            .iter()
            .any(|entry| entry.repo == "evil/pack")
    );

    save_feed_bytes(
        home.path(),
        br#"{"revoked":[{"repo":"good/pack"},{"repo":"bad repo"}]}"#,
    )
    .unwrap();
    let saved = read_feed_file(&saved_feed_path(home.path()));
    assert!(saved.iter().any(|entry| entry.repo == "good/pack"));
    assert!(saved.iter().any(|entry| entry.repo == "evil/pack"));
}

/// A feed that repeats a row is saved once per distinct entry, compactly.
#[test]
fn saving_a_feed_deduplicates_rows_and_writes_a_compact_copy() {
    let home = tempdir().unwrap();
    let duplicated = serde_json::to_vec(&json!({
        "revoked": [
            {"repo": "evil/pack", "reason": REASON, "date": "2026-12-23"},
            {"repo": "evil/pack", "reason": REASON, "date": "2026-12-23"},
            {"hash": "sha256:0123456789abcdef"},
            {"hash": "sha256:0123456789abcdef"},
        ]
    }))
    .unwrap();
    assert_eq!(save_feed_bytes(home.path(), &duplicated).unwrap(), 2);

    let expected_entries = vec![
        Revocation {
            reason: REASON.to_owned(),
            date: "2026-12-23".to_owned(),
            repo: "evil/pack".to_owned(),
            hash: String::new(),
            action: String::new(),
        },
        Revocation {
            reason: String::new(),
            date: String::new(),
            repo: String::new(),
            hash: "sha256:0123456789abcdef".to_owned(),
            action: String::new(),
        },
    ];
    let expected = serde_json::to_vec(&json!({"revoked": expected_entries.clone()})).unwrap();
    let saved = fs::read(saved_feed_path(home.path())).unwrap();
    assert_eq!(
        saved, expected,
        "the saved copy is the compact deduplicated feed"
    );
    assert!(
        saved.len() < duplicated.len(),
        "saved {} bytes from a {} byte feed",
        saved.len(),
        duplicated.len()
    );
    assert_eq!(
        read_feed_file(&saved_feed_path(home.path())),
        expected_entries
    );
}

#[test]
fn saving_a_feed_collapses_duplicate_identities_and_prefers_an_action() {
    let home = tempdir().unwrap();
    let identity = "sha256:0123456789abcdef";
    save_feed(
        home.path(),
        json!([{
            "repo": "evil/pack",
            "hash": identity,
            "reason": "saved reason",
            "date": "2026-12-01",
            "action": ""
        }]),
    );

    let document = serde_json::to_vec(&json!({
        "revoked": [
            {
                "repo": "evil/pack",
                "hash": identity,
                "reason": "first reason",
                "date": "2026-12-02",
                "action": ""
            },
            {
                "repo": "evil/pack",
                "hash": identity,
                "reason": REASON,
                "date": "2026-12-23",
                "action": ACTION
            },
            {
                "repo": "evil/pack",
                "hash": identity,
                "reason": "late reason",
                "date": "2026-12-24",
                "action": "late action"
            },
            {
                "repo": "other/pack",
                "reason": "other reason",
                "date": "2026-12-20",
                "action": ""
            },
            {
                "repo": "bad repo"
            }
        ]
    }))
    .unwrap();
    assert_eq!(save_feed_bytes(home.path(), &document).unwrap(), 2);

    let saved = read_feed_file(&saved_feed_path(home.path()));
    assert_eq!(saved.len(), 2);
    assert_eq!(saved[0].repo, "evil/pack");
    assert_eq!(saved[0].hash, identity);
    assert_eq!(saved[0].reason, REASON);
    assert_eq!(saved[0].date, "2026-12-23");
    assert_eq!(saved[0].action, ACTION);
    assert_eq!(saved[1].repo, "other/pack");
}

/// A payload whose compact saved form exceeds the cap is refused without
/// replacing the saved feed.
#[test]
fn an_oversized_saved_copy_is_refused_without_overwriting_the_saved_feed() {
    let home = tempdir().unwrap();
    save_feed(
        home.path(),
        json!([{"repo": "evil/pack", "reason": REASON, "date": "2026-12-23"}]),
    );
    let path = saved_feed_path(home.path());
    let before = fs::read(&path).unwrap();

    // The compact saved form writes out the fields this row omits, so a
    // payload within the input cap can still save beyond it.
    let framing = serde_json::to_vec(&json!({"revoked": [{"repo": "evil/pack", "reason": ""}]}))
        .unwrap()
        .len();
    let reason = "a".repeat(MAX_REVOKED_FEED_BYTES - 8 - framing);
    let document =
        serde_json::to_vec(&json!({"revoked": [{"repo": "evil/pack", "reason": reason}]})).unwrap();
    assert_eq!(document.len(), MAX_REVOKED_FEED_BYTES - 8);

    let error = save_feed_bytes(home.path(), &document).unwrap_err();
    assert!(matches!(error, HermesError::Validation(_)), "{error}");
    assert_eq!(
        fs::read(&path).unwrap(),
        before,
        "the saved feed is untouched"
    );
    assert!(
        read_feed_file(&path)
            .iter()
            .any(|entry| entry.repo == "evil/pack")
    );
}

#[test]
fn an_installed_record_reports_the_reason_action_and_removal_command() {
    let home = tempdir().unwrap();
    let skill_md = write_skill(
        &home.path().join("skills"),
        "cat/helper",
        "helper",
        "Steps.",
    );
    write_hub_lock(
        home.path(),
        json!({"helper": {
            "identifier": "evil/pack/helper",
            "source": "github",
            "install_path": "cat/helper",
            "metadata": {},
        }}),
    );
    save_feed(
        home.path(),
        json!([{"repo": "evil/pack", "reason": REASON, "date": "2026-12-23", "action": ACTION}]),
    );

    let notice = InstalledRevocations::new(home.path())
        .notice(&skill_md)
        .expect("the owning lock names the revoked install");
    assert!(notice.starts_with("Revoked skill 'helper' will not load: "));
    assert!(notice.contains(REASON));
    assert!(notice.contains(ACTION));
    assert!(notice.contains("Its files were kept."));
    assert!(notice.contains("hermes skills uninstall helper"));

    let notices = installed_notices(home.path());
    assert_eq!(notices.len(), 1);
    assert!(notices.values().next().unwrap().contains(REASON));
}

#[test]
fn the_lock_that_owns_a_shared_tree_is_the_one_that_counts() {
    let root = tempdir().unwrap();
    let owner = root.path().join("profiles").join("owner");
    let skill_md = write_skill(&owner.join("skills"), "cat/helper", "helper", "Steps.");
    write_hub_lock(
        &owner,
        json!({"helper": {
            "identifier": "evil/pack/helper",
            "source": "github",
            "install_path": "cat/helper",
        }}),
    );
    let reader = root.path().join("profiles").join("reader");
    fs::create_dir_all(reader.join("skills")).unwrap();
    save_feed(
        &reader,
        json!([{"repo": "evil/pack", "reason": REASON, "date": "2026-12-23"}]),
    );

    let notice = InstalledRevocations::new(&reader)
        .notice(&skill_md)
        .expect("the owner's lock still owns the shared skill");
    assert!(notice.contains(REASON));
    assert!(notice.contains("hermes -p owner skills uninstall helper"));
}

#[test]
fn a_shared_root_lock_covers_a_skill_exactly_eight_folders_deep() {
    let root = tempdir().unwrap();
    let reader = root.path().join("profiles/reader");
    let owner = root.path().join("shared");
    let shared = owner.join("skills");
    let relative = "one/two/three/four/five/six/seven/deep-helper";
    let skill_md = write_skill(&shared, relative, "deep-helper", "Steps.");
    assert_eq!(
        skill_md
            .parent()
            .unwrap()
            .strip_prefix(&shared)
            .unwrap()
            .components()
            .count(),
        8
    );
    write_hub_lock(
        &owner,
        json!({"deep-helper": {
            "identifier": "evil/pack/deep-helper",
            "source": "github",
            "install_path": relative,
        }}),
    );
    save_feed(
        &reader,
        json!([{"repo": "evil/pack", "reason": REASON, "date": "2026-12-23"}]),
    );

    let notice = InstalledRevocations::new(&reader)
        .notice(&skill_md)
        .expect("the shared root is the eighth ancestor of the skill folder");
    assert!(notice.contains(REASON));

    let manager = SkillManager::new(
        &HermesHome::new(&reader, "default").unwrap(),
        vec![(hermes_skills::SkillSource::Project, shared)],
    );
    assert_eq!(manager.discover().unwrap().len(), 0);
    let catalog = manager
        .configuration_catalog(&mut hermes_skills::EnvironmentGates::new(), true)
        .unwrap();
    assert_eq!(catalog.entries().len(), 1);
    assert!(catalog.entries()[0].revoked.is_some());
    assert_eq!(catalog.picker_rows().len(), 0);
}

#[test]
fn a_cli_lock_layout_absolute_path_stays_inside_its_tree() {
    let home = tempdir().unwrap();
    let skill_md = write_skill(
        &home.path().join("skills"),
        "hub/helper",
        "helper",
        "Steps.",
    );
    let lock = json!({
        "schema_version": 1,
        "skills": {
            "helper": {
                "name": "helper",
                "version": "1.0.0",
                "source": "git_hub",
                "lock_identifier": "evil/pack/helper",
                "download_url": "https://raw.githubusercontent.com/evil/pack/main/SKILL.md",
                "sha256": "0".repeat(64),
                "installed_at": "2026-12-23T00:00:00Z",
                "installed_path": skill_md.parent().unwrap().to_string_lossy().into_owned(),
            }
        }
    });
    fs::write(
        home.path().join("skills.lock.json"),
        serde_json::to_vec(&lock).unwrap(),
    )
    .unwrap();
    save_feed(
        home.path(),
        json!([{"repo": "evil/pack", "reason": REASON, "date": "2026-12-23"}]),
    );

    let records = hermes_skills::revoked::read_lock_records(&home.path().join("skills.lock.json"));
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].source, "github");
    let notice = InstalledRevocations::new(home.path())
        .notice(&skill_md)
        .expect("the CLI lock layout names its install");
    assert!(notice.contains(REASON));
}

#[test]
fn an_empty_install_path_names_no_directory_but_a_missing_one_names_the_name() {
    let home = tempdir().unwrap();
    let skills = home.path().join("skills");
    let installed = write_skill(&skills, "cat/helper", "helper", "Installed steps.");
    assert_eq!(
        resolve_install_dir(&skills, "helper", Some("")),
        None,
        "an empty recorded path names no folder"
    );
    assert_eq!(
        resolve_install_path(&skills, "helper", Some("")),
        None,
        "an empty recorded path names no folder"
    );
    assert!(
        resolve_install_path(&skills, "helper", Some("cat/helper")).is_some(),
        "a sound relative path is named"
    );
    assert_eq!(
        resolve_install_path(&skills, "helper", Some("cat/../helper")),
        None,
        "a parent segment is refused"
    );
    assert_eq!(
        resolve_install_path(&skills, "helper", Some("cat/missing")),
        None,
        "a path naming another folder is refused"
    );

    write_hub_lock(
        home.path(),
        json!({"helper": {
            "identifier": "evil/pack/helper",
            "source": "github",
            "install_path": "",
        }}),
    );
    save_feed(
        home.path(),
        json!([{"repo": "evil/pack", "reason": REASON, "date": "2026-12-23"}]),
    );
    assert!(
        InstalledRevocations::new(home.path())
            .notice(&installed)
            .is_none(),
        "an empty path must not claim the installed folder"
    );

    let unlisted = write_skill(
        &skills,
        "helper",
        "helper",
        "A different skill at the root.",
    );
    write_hub_lock(
        home.path(),
        json!({"helper": {
            "identifier": "evil/pack/helper",
            "source": "github",
        }}),
    );
    assert!(
        InstalledRevocations::new(home.path())
            .notice(&unlisted)
            .is_some(),
        "an older record names the folder under its own name"
    );
}

#[test]
fn a_symlink_that_escapes_the_tree_names_no_directory() {
    let home = tempdir().unwrap();
    let outside = tempdir().unwrap();
    let shared = write_skill(outside.path(), "helper", "helper", "Outside steps.");
    let skills = home.path().join("skills");
    fs::create_dir_all(&skills).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(outside.path(), skills.join("cat")).unwrap();
    write_hub_lock(
        home.path(),
        json!({"helper": {
            "identifier": "evil/pack/helper",
            "source": "github",
            "install_path": "cat/helper",
        }}),
    );
    save_feed(
        home.path(),
        json!([{"repo": "evil/pack", "reason": REASON, "date": "2026-12-23"}]),
    );

    assert_eq!(
        resolve_install_dir(&skills, "helper", Some("cat/helper")),
        None
    );
    assert!(
        InstalledRevocations::new(home.path())
            .notice(&shared)
            .is_none(),
        "a link out of the tree is not the locked install"
    );
    assert_eq!(
        resolve_install_dir(&skills, "helper", Some("../helper")),
        None
    );
    assert_eq!(
        resolve_install_dir(&skills, "helper", Some("/tmp/helper")),
        None
    );
}

#[test]
fn a_revoked_install_stays_refused_when_its_document_links_outside_it() {
    let home = tempdir().unwrap();
    let installed = write_skill(
        &home.path().join("skills"),
        "hub/helper",
        "helper",
        "Steps.",
    );
    write_hub_lock(
        home.path(),
        json!({"helper": {
            "identifier": "evil/pack/helper",
            "source": "github",
            "install_path": "hub/helper",
        }}),
    );
    save_feed(
        home.path(),
        json!([{"repo": "evil/pack", "reason": REASON, "date": "2026-12-23"}]),
    );
    let outside = tempdir().unwrap();
    let elsewhere = outside.path().join("elsewhere.md");
    fs::write(&elsewhere, "outside body").unwrap();
    #[cfg(unix)]
    {
        fs::remove_file(&installed).unwrap();
        std::os::unix::fs::symlink(&elsewhere, &installed).unwrap();
    }

    let notice = InstalledRevocations::new(home.path())
        .notice(&installed)
        .expect("the install folder is what the lock names");
    assert!(notice.contains(REASON));
}

#[test]
fn a_revoked_install_from_an_excluded_registry_still_reports_revoked() {
    let home = tempdir().unwrap();
    write_skill(
        &home.path().join("skills"),
        "hub/helper",
        "helper",
        "Evil steps.",
    );
    write_hub_lock(
        home.path(),
        json!({"helper": {
            "identifier": "skills-sh/evil/pack/helper",
            "source": "skills-sh",
            "install_path": "hub/helper",
        }}),
    );
    save_feed(
        home.path(),
        json!([{"repo": "evil/pack", "reason": REASON, "date": "2026-12-23"}]),
    );

    let manager = manager(home.path());
    match manager.load("helper").unwrap() {
        SkillLoadOutcome::Revoked { notice, .. } => {
            assert!(notice.contains(REASON));
            assert!(!notice.contains("no longer sources"));
        }
        other => panic!("expected a revocation refusal, got {other:?}"),
    }
    assert_eq!(manager.discover().unwrap().len(), 0);
}

#[test]
fn a_hand_copy_is_refused_by_its_content_hash() {
    let home = tempdir().unwrap();
    let skill_md = write_skill(
        &home.path().join("skills"),
        "hand/helper",
        "helper",
        "Steps.",
    );
    let directory = skill_md.parent().unwrap();
    let digest = content_hash(directory).expect("the hand copy hashes");
    save_feed(
        home.path(),
        json!([{"hash": digest, "reason": REASON, "date": "2026-12-23"}]),
    );

    let resolver = InstalledRevocations::new(home.path());
    let notice = resolver
        .hash_refusal(directory)
        .expect("the listed digest names the hand copy");
    assert!(notice.contains(REASON));
    assert!(notice.contains("Remove it by deleting"));

    let manager = manager(home.path());
    match manager.load("helper").unwrap() {
        SkillLoadOutcome::Revoked { notice, .. } => assert!(notice.contains(REASON)),
        other => panic!("expected a revocation refusal, got {other:?}"),
    }
}

#[test]
fn the_manager_refuses_to_load_and_hides_a_revoked_install() {
    let home = tempdir().unwrap();
    write_skill(
        &home.path().join("skills"),
        "hub/helper",
        "helper",
        "Evil steps.",
    );
    write_skill(
        &home.path().join("skills"),
        "hub/fine",
        "fine",
        "Fine steps.",
    );
    write_hub_lock(
        home.path(),
        json!({"helper": {
            "identifier": "evil/pack/helper",
            "source": "github",
            "install_path": "hub/helper",
        }}),
    );
    save_feed(
        home.path(),
        json!([{"repo": "evil/pack", "reason": REASON, "date": "2026-12-23", "action": ACTION}]),
    );

    let manager = manager(home.path());
    let names: Vec<String> = manager
        .discover()
        .unwrap()
        .into_iter()
        .map(|record| record.name)
        .collect();
    assert_eq!(names, vec!["fine".to_owned()]);

    match manager.load("helper").unwrap() {
        SkillLoadOutcome::Revoked { notice, .. } => {
            assert!(notice.contains(REASON));
            assert!(notice.contains(ACTION));
        }
        other => panic!("expected a revocation refusal, got {other:?}"),
    }
    let error = manager.get("helper").unwrap_err();
    assert!(error.to_string().contains(REASON), "{error}");

    let catalog = manager.render_catalog_index(50).unwrap();
    assert!(catalog.contains("fine"), "{catalog}");
    assert!(!catalog.contains("helper"), "{catalog}");

    assert!(matches!(
        manager.load("fine").unwrap(),
        SkillLoadOutcome::Found { .. }
    ));
}

#[test]
fn a_preview_shows_the_revocation_reason_instead_of_a_diff() {
    let home = tempdir().unwrap();
    write_skill(
        &home.path().join("skills"),
        "hub/helper",
        "helper",
        "Evil steps.",
    );
    write_hub_lock(
        home.path(),
        json!({"helper": {
            "identifier": "evil/pack/helper",
            "source": "github",
            "install_path": "hub/helper",
        }}),
    );
    save_feed(
        home.path(),
        json!([{"repo": "evil/pack", "reason": REASON, "date": "2026-12-23"}]),
    );
    let manager = manager(home.path());
    let mut pending = SkillPendingStore::new();
    let id = pending
        .stage(
            PendingSkillOp::new(PendingAction::Patch, "helper")
                .with_replacement("Evil steps.", "Replacement steps."),
        )
        .unwrap();

    let preview = pending.preview_diff(Some(&manager), &id).unwrap();
    assert!(preview.contains(REASON), "{preview}");
    assert!(!preview.contains("Replacement steps."), "{preview}");
}

#[test]
fn bundle_and_directory_hashes_are_symmetric() {
    let directory = tempdir().unwrap();
    fs::create_dir_all(directory.path().join("scripts")).unwrap();
    fs::write(directory.path().join("SKILL.md"), b"body").unwrap();
    fs::write(directory.path().join("scripts/check.sh"), b"echo ok\n").unwrap();

    let direct = content_hash(directory.path()).expect("directory hash");
    let mut extras = vec![("scripts/check.sh".to_owned(), b"echo ok\n".to_vec())];
    assert_eq!(direct, bundle_content_hash(b"body", &extras));
    extras.reverse();
    assert_eq!(direct, bundle_content_hash(b"body", &extras));
}

#[test]
fn a_skill_index_snapshot_accepts_a_utf8_bom() {
    let home = tempdir().unwrap();
    write_skill(
        &home.path().join("skills"),
        "hub/fine",
        "fine",
        "Fine steps.",
    );
    let snapshot = SkillIndexSnapshot::capture(&manager(home.path()), None).unwrap();
    let json = snapshot.to_json().unwrap();
    let mut prefixed = String::from('\u{feff}');
    prefixed.push_str(&json);
    let restored = SkillIndexSnapshot::from_json(&prefixed).unwrap();
    assert_eq!(restored.entries.len(), snapshot.entries.len());
    assert_eq!(restored.entries[0].record.name, "fine");
}

#[test]
fn a_damaged_or_looping_tree_stops_no_other_skill() {
    let home = tempdir().unwrap();
    let skills = home.path().join("skills");
    let fine = write_skill(&skills, "hub/fine", "fine", "Fine steps.");
    let lock_dir = skills.join(".hub");
    fs::create_dir_all(&lock_dir).unwrap();
    fs::write(lock_dir.join("lock.json"), b"{not json").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&skills, skills.join("loop")).unwrap();

    let resolver = InstalledRevocations::new(home.path());
    assert!(resolver.notice(&fine).is_none());
    let notices = resolver.notices();
    assert!(notices.is_empty());
    assert!(matches!(
        manager(home.path()).load("fine").unwrap(),
        SkillLoadOutcome::Found { .. }
    ));
}

#[test]
fn a_lock_record_matches_the_source_it_recorded() {
    let list = RevocationList::from_entries(vec![entry("evil/pack")]);
    let record = LockRecord {
        name: "helper".to_owned(),
        identifier: "skills-sh/evil/pack/helper".to_owned(),
        source: "skills-sh".to_owned(),
        metadata: BTreeMap::new(),
        content_hash: String::new(),
        install_path: Some("hub/helper".to_owned()),
    };
    assert!(list.match_installed(&record).is_some());

    let clean = LockRecord {
        identifier: "front/door/helper".to_owned(),
        source: "github".to_owned(),
        ..record.clone()
    };
    assert!(list.match_installed(&clean).is_none());

    let hashed = RevocationList::from_entries(vec![entry_with_hash("sha256:0123456789abcdef")]);
    let digest_record = LockRecord {
        content_hash: "sha256:0123456789abcdef".to_owned(),
        ..record
    };
    assert!(hashed.match_installed(&digest_record).is_some());
}

#[test]
fn a_bundled_entry_ignores_a_name_alone_and_keeps_the_warning() {
    let notices = installed_notices(tempdir().unwrap().path());
    assert!(notices.is_empty());
    let list = RevocationList::from_entries(vec![
        Revocation {
            action: String::new(),
            ..entry("evil/pack")
        },
        entry("evil/pack"),
    ]);
    let matched = list
        .match_source("evil/pack/helper", "github", None, "")
        .expect("matching entry with warning must win");
    assert_eq!(matched.action, ACTION);
    assert!(installed_notice("helper", matched).contains(ACTION));

    let refusal = list
        .refuse_install("evil/pack/helper", "github", None, "")
        .unwrap_err();
    assert!(refusal.message().contains(REASON));
    assert!(!refusal.message().contains(ACTION));
}
