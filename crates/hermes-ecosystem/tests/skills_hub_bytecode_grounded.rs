//! Grounded Skills Hub ingest tests for shipped Python bytecode filtering.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::path::Path;

use axum::Router;
use axum::routing::get;
use hermes_core::HermesError;
use hermes_ecosystem::{
    SkillHubEntry, SkillHubFile, SkillHubSource, SkillLockFile, SkillsHubClient,
};
use hermes_security::Redactor;
use tempfile::tempdir;
use walkdir::WalkDir;

const SKILL_BODY: &str = "# Bytecode filter fixture\n\nUse the reviewed Python source.\n";
const BYTECODE_BODY: &[u8] = b"\x7fELF\x00forged bytecode that the scanner must never see";
const PYTHON_BODY: &[u8] = b"def run():\n    return 'reviewed'\n";
const README_BODY: &[u8] = b"# Reviewed companion\n";
const JSON_BODY: &[u8] = b"{\"enabled\":true}\n";

const BYTECODE_PATHS: &[&str] = &[
    "scripts/__pycache__/helper.cpython-314.pyc",
    r"scripts\legacy.pyc",
    ".pyc",
    ".PYO",
    "evil.pyc",
    "evil.PYO",
    "evil.pyc.",
    "evil.pyc.. ",
    "scripts/__pycache__./helper.py",
    "  ./scripts//__PYCACHE__. /helper.txt  ",
    "__pycache__/plain-text-is-still-cache.txt",
];

const BENIGN_FILES: &[(&str, &[u8])] = &[
    ("scripts/helper.py", PYTHON_BODY),
    ("README.md", README_BODY),
    ("data/config.json", JSON_BODY),
    ("scripts/__pycache__notes/helper.py", PYTHON_BODY),
    ("helper.pyc.txt", README_BODY),
    ("archive.pyo.md", README_BODY),
];

async fn serve(app: Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

fn hub_file(base: &str, path: &str, route_index: usize, body: &[u8]) -> SkillHubFile {
    SkillHubFile {
        relative_path: path.to_owned(),
        download_url: format!("{base}/files/{route_index}"),
        sha256: Redactor::sha256_hex(body),
    }
}

fn expected_extra_hashes() -> BTreeMap<String, String> {
    BENIGN_FILES
        .iter()
        .map(|(path, body)| ((*path).to_owned(), Redactor::sha256_hex(body)))
        .collect()
}

fn assert_only_reviewed_files(installed_dir: &Path) {
    let mut actual: Vec<String> = WalkDir::new(installed_dir)
        .follow_links(false)
        .into_iter()
        .filter_map(|entry| {
            let entry = entry.unwrap();
            if !entry.file_type().is_file() {
                return None;
            }
            let relative = entry.path().strip_prefix(installed_dir).unwrap();
            Some(relative.to_string_lossy().replace('\\', "/"))
        })
        .collect();
    actual.sort();

    let mut expected: Vec<String> = BENIGN_FILES
        .iter()
        .map(|(path, _)| (*path).to_owned())
        .collect();
    expected.push("SKILL.md".to_owned());
    expected.sort();
    assert_eq!(actual, expected);
}

#[allow(clippy::too_many_lines)]
#[tokio::test]
async fn remote_ingest_drops_bytecode_before_content_hash_scan_lock_and_disk() {
    let mut app = Router::new().route("/SKILL.md", get(|| async { SKILL_BODY }));
    let downloads: Vec<(&str, &[u8])> = BYTECODE_PATHS
        .iter()
        .map(|path| (*path, BYTECODE_BODY))
        .chain(BENIGN_FILES.iter().copied())
        .collect();
    for (index, (_, body)) in downloads.iter().enumerate() {
        let body = body.to_vec();
        app = app.route(
            &format!("/files/{index}"),
            get(move || async move { body.clone() }),
        );
    }
    let base = serve(app).await;
    let extra_files = downloads
        .iter()
        .enumerate()
        .map(|(index, (path, body))| hub_file(&base, path, index, body))
        .collect();
    let entry = SkillHubEntry {
        name: "bytecode-filter".to_owned(),
        version: "1.0.0".to_owned(),
        description: "Grounded bytecode filtering fixture".to_owned(),
        source: SkillHubSource::Official,
        download_url: format!("{base}/SKILL.md"),
        sha256: Redactor::sha256_hex(SKILL_BODY.as_bytes()),
        category: Some("testing".to_owned()),
        tags: Vec::new(),
        author: None,
        identifier: None,
        extra_files,
    };
    let client = SkillsHubClient::new().with_allow_private(true);
    let dir = tempdir().unwrap();

    // Dropped remote bytes still authenticate against their individual index digest. Only
    // logical bundle construction and subsequent processing omit them.
    let mut bad_transport_digest = entry.clone();
    bad_transport_digest.extra_files[0].sha256 = "0".repeat(64);
    let rejected_skills = dir.path().join("rejected-skills");
    let error = client
        .install(
            &bad_transport_digest,
            &rejected_skills,
            &dir.path().join("rejected.lock.json"),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(
            &error,
            HermesError::Security(message) if message.contains("SHA-256 digest mismatch")
        ),
        "{error:?}"
    );
    assert!(!rejected_skills.exists());

    let preview = client.preview(&entry, dir.path()).await.unwrap();
    assert!(preview.audit_report.is_passed());
    let reviewed_extras: Vec<(String, Vec<u8>)> = BENIGN_FILES
        .iter()
        .map(|(path, body)| ((*path).to_owned(), body.to_vec()))
        .collect();
    assert_eq!(
        preview.content_hash,
        hermes_skills::revoked::bundle_content_hash(SKILL_BODY.as_bytes(), &reviewed_extras)
    );

    let skills_dir = dir.path().join("skills");
    let lock_path = dir.path().join("skills.lock.json");
    let installed = client
        .install(&entry, &skills_dir, &lock_path)
        .await
        .unwrap();
    assert!(installed.audit_report.is_passed());
    assert_eq!(
        installed.lock_entry.extra_files_sha256,
        expected_extra_hashes()
    );
    assert_only_reviewed_files(&installed.installed_dir);

    // Simulate a lock and install created before filtering was introduced. A same-version
    // forced refresh ignores only the obsolete bytecode lock entry and removes it from disk.
    let mut legacy_lock = SkillLockFile::load(&lock_path).unwrap();
    let mut legacy_entry = legacy_lock.get("bytecode-filter").cloned().unwrap();
    legacy_entry
        .extra_files_sha256
        .insert("legacy.pyc".to_owned(), Redactor::sha256_hex(BYTECODE_BODY));
    legacy_lock.upsert(legacy_entry);
    legacy_lock.save_atomic(&lock_path).unwrap();
    std::fs::write(installed.installed_dir.join("legacy.pyc"), BYTECODE_BODY).unwrap();

    let reinstalled = client
        .with_force_replace(true)
        .install(&entry, &skills_dir, &lock_path)
        .await
        .unwrap();
    assert_eq!(
        reinstalled.lock_entry.extra_files_sha256,
        expected_extra_hashes()
    );
    assert_only_reviewed_files(&reinstalled.installed_dir);
}

#[tokio::test]
async fn local_official_ingest_drops_bytecode_before_hashing_scan_and_disk() {
    let dir = tempdir().unwrap();
    let optional = dir.path().join("optional-skills");
    let skill_dir = optional.join("testing/local-bytecode");
    std::fs::create_dir_all(&skill_dir).unwrap();
    std::fs::write(
        skill_dir.join("SKILL.md"),
        "---\nname: local-bytecode\ndescription: Local bytecode filtering fixture\nversion: 1.0.0\nmetadata:\n  hermes:\n    category: testing\n---\n\n# Local bytecode filter\n",
    )
    .unwrap();

    for relative in [
        "scripts/__pycache__/helper.cpython-314.pyc",
        "scripts/__pycache__./helper.py",
        "evil.PYO",
    ] {
        let path = skill_dir.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, BYTECODE_BODY).unwrap();
    }
    #[cfg(unix)]
    {
        // Unix can represent both the backslash spelling and trailing ASCII suffixes verbatim.
        for relative in [r"scripts\legacy.pyc", "evil.pyc.. "] {
            std::fs::write(skill_dir.join(relative), BYTECODE_BODY).unwrap();
        }
    }
    for &(relative, body) in BENIGN_FILES {
        let path = skill_dir.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, body).unwrap();
    }

    let client = SkillsHubClient::new()
        .without_optional_skills_dir()
        .with_optional_skills_dir(&optional);
    let entry = client
        .search("local-bytecode", Some(SkillHubSource::Official))
        .await
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
    let installed = client
        .install(
            &entry,
            &dir.path().join("skills"),
            &dir.path().join("skills.lock.json"),
        )
        .await
        .unwrap();

    assert!(installed.audit_report.is_passed());
    assert_eq!(
        installed.lock_entry.extra_files_sha256,
        expected_extra_hashes()
    );
    assert_only_reviewed_files(&installed.installed_dir);
}
