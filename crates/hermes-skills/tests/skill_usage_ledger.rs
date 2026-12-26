//! Integration tests for the usage-counter sidecar ledger.
//!
//! Recording a skill view and its use must land both counters in one durable
//! atomic write of the `.usage.json` sidecar, keyed by skill directory name,
//! preserving the owner-only mode and every neighboring record (a lock flag
//! is user data the counters must never erase). Malformed counter values
//! recover as zero, names are confined to one directory component, and
//! concurrent bumps serialize through the sidecar lock without losing an
//! update.

#![forbid(unsafe_code)]

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};

use hermes_core::HermesHome;
use hermes_skills::SkillManager;
use hermes_skills::ledger::SkillUsageLedger;
use serde_json::Value;
use tempfile::TempDir;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

fn skills_root(home: &TempDir) -> PathBuf {
    home.path().join("skills")
}

fn sidecar_path(root: &Path) -> PathBuf {
    root.join(".usage.json")
}

fn read_sidecar(root: &Path) -> TestResult<Value> {
    let text = fs::read_to_string(sidecar_path(root))?;
    Ok(serde_json::from_str(&text)?)
}

fn record<'a>(sidecar: &'a Value, name: &str) -> &'a Value {
    sidecar
        .get(name)
        .unwrap_or_else(|| panic!("record '{name}' must exist"))
}

fn counter(record: &Value, key: &str) -> Option<u64> {
    record.get(key).and_then(Value::as_u64)
}

#[test]
fn one_view_and_use_call_lands_both_counters_together() -> TestResult {
    let home = TempDir::new()?;
    let root = skills_root(&home);
    fs::create_dir_all(&root)?;
    let ledger = SkillUsageLedger::open(&root)?;

    let facts = ledger.record_view_and_use("seen")?;
    assert_eq!((facts.view_count, facts.use_count), (1, 1));
    assert_eq!((facts.reused, facts.reuse_after_patch), (false, false));

    let sidecar = read_sidecar(&root)?;
    let seen = record(&sidecar, "seen");
    assert_eq!(counter(seen, "view_count"), Some(1));
    assert_eq!(counter(seen, "use_count"), Some(1));
    assert!(
        seen.get("last_viewed_at")
            .and_then(Value::as_str)
            .is_some_and(|stamp| !stamp.is_empty())
    );
    assert!(
        seen.get("last_used_at")
            .and_then(Value::as_str)
            .is_some_and(|stamp| !stamp.is_empty())
    );

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        let mode = fs::symlink_metadata(sidecar_path(&root))?
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
    }
    Ok(())
}

#[test]
fn view_and_use_preserve_neighbors_and_locked_flags() -> TestResult {
    let home = TempDir::new()?;
    let root = skills_root(&home);
    fs::create_dir_all(&root)?;
    fs::write(
        sidecar_path(&root),
        r#"{"neighbor": {"locked": true, "use_count": 4}}"#,
    )?;
    let ledger = SkillUsageLedger::open(&root)?;

    ledger.record_view_and_use("seen")?;
    let sidecar = read_sidecar(&root)?;
    let seen = record(&sidecar, "seen");
    assert_eq!(counter(seen, "view_count"), Some(1));
    assert_eq!(counter(seen, "use_count"), Some(1));
    let neighbor = record(&sidecar, "neighbor");
    assert_eq!(neighbor.get("locked").and_then(Value::as_bool), Some(true));
    assert_eq!(counter(neighbor, "use_count"), Some(4));
    Ok(())
}

#[test]
fn malformed_counters_recover_without_losing_neighbors() -> TestResult {
    let home = TempDir::new()?;
    let root = skills_root(&home);
    fs::create_dir_all(&root)?;
    fs::write(
        sidecar_path(&root),
        concat!(
            r#"{"neighbor": {"locked": true},"#,
            r#""seen": {"view_count": -3, "use_count": 2.5, "patch_generation": true,"#,
            r#""last_reused_patch_generation": 9}}"#
        ),
    )?;
    let ledger = SkillUsageLedger::open(&root)?;

    let facts = ledger.record_view_and_use("seen")?;
    assert_eq!((facts.view_count, facts.use_count), (1, 1));
    let sidecar = read_sidecar(&root)?;
    let seen = record(&sidecar, "seen");
    assert_eq!(counter(seen, "view_count"), Some(1));
    assert_eq!(counter(seen, "use_count"), Some(1));
    assert_eq!(counter(seen, "patch_generation"), Some(0));
    assert_eq!(counter(seen, "last_reused_patch_generation"), Some(0));
    assert_eq!(
        record(&sidecar, "neighbor")
            .get("locked")
            .and_then(Value::as_bool),
        Some(true)
    );
    Ok(())
}

#[test]
fn invalid_names_are_refused_without_touching_the_sidecar() -> TestResult {
    let home = TempDir::new()?;
    let root = skills_root(&home);
    fs::create_dir_all(&root)?;
    let original = br#"{"kept":{"locked":true}}"#;
    fs::write(sidecar_path(&root), original)?;
    let ledger = SkillUsageLedger::open(&root)?;
    let oversized = "k".repeat(256);

    for bad in [
        "",
        ".",
        "..",
        "a/b",
        "a\\b",
        "nul\0key",
        "line\nkey",
        "bidi\u{202e}key",
        "zero-width\u{200b}key",
        oversized.as_str(),
    ] {
        assert!(
            matches!(
                ledger.record_view_and_use(bad),
                Err(hermes_core::HermesError::Validation(_))
            ),
            "name {bad:?} must be refused"
        );
    }
    assert_eq!(fs::read(sidecar_path(&root))?, original);
    assert_eq!(ledger.completed_writes(), 0);
    Ok(())
}

#[test]
fn oversized_usage_writes_are_rejected_before_clobbering_the_sidecar() -> TestResult {
    const MAX_USAGE_BYTES: usize = 1024 * 1024;

    let home = TempDir::new()?;
    let root = skills_root(&home);
    fs::create_dir_all(&root)?;
    let base = std::collections::BTreeMap::from([(
        "seen".to_owned(),
        serde_json::json!({"padding": "", "view_count": 0}),
    )]);
    let base_len = serde_json::to_vec_pretty(&base)?.len().saturating_add(1);
    let padding_len = MAX_USAGE_BYTES.saturating_sub(base_len).saturating_sub(1);
    let records = std::collections::BTreeMap::from([(
        "seen".to_owned(),
        serde_json::json!({"padding": "x".repeat(padding_len), "view_count": 0}),
    )]);
    let mut original = serde_json::to_vec_pretty(&records)?;
    original.push(b'\n');
    assert_eq!(original.len(), MAX_USAGE_BYTES - 1);
    fs::write(sidecar_path(&root), &original)?;
    let ledger = SkillUsageLedger::open(&root)?;

    assert!(matches!(
        ledger.record_view("seen"),
        Err(hermes_core::HermesError::Validation(_))
    ));
    assert_eq!(fs::read(sidecar_path(&root))?, original);
    assert_eq!(ledger.completed_writes(), 0);
    Ok(())
}

#[test]
fn usage_record_cap_allows_updates_but_rejects_new_keys() -> TestResult {
    const MAX_USAGE_RECORDS: usize = 4_096;

    let home = TempDir::new()?;
    let hermes_home = HermesHome::new(home.path(), "default")?;
    let root = hermes_home.skills_dir();
    fs::create_dir_all(&root)?;
    let records = (0..MAX_USAGE_RECORDS)
        .map(|index| (format!("skill-{index:04}"), serde_json::json!({})))
        .collect::<std::collections::BTreeMap<_, _>>();
    fs::write(sidecar_path(&root), serde_json::to_vec_pretty(&records)?)?;
    let ledger = SkillUsageLedger::open(&root)?;
    ledger.record_view("skill-0000")?;
    let before_rejection = fs::read(sidecar_path(&root))?;

    assert!(matches!(
        ledger.record_view("overflow"),
        Err(hermes_core::HermesError::Validation(_))
    ));
    let manager = SkillManager::new(&hermes_home, Vec::new());
    assert!(matches!(
        manager.set_skill_locked("also-overflow", true),
        Err(hermes_core::HermesError::Validation(_))
    ));
    assert_eq!(fs::read(sidecar_path(&root))?, before_rejection);
    Ok(())
}

#[test]
fn utf8_bom_is_accepted_when_reading_the_usage_sidecar() -> TestResult {
    let home = TempDir::new()?;
    let root = skills_root(&home);
    fs::create_dir_all(&root)?;
    let mut bytes = b"\xEF\xBB\xBF".to_vec();
    bytes.extend_from_slice(br#"{"neighbor":{"locked":true}}"#);
    fs::write(sidecar_path(&root), bytes)?;
    let ledger = SkillUsageLedger::open(&root)?;

    ledger.record_view("seen")?;
    let sidecar = read_sidecar(&root)?;
    assert_eq!(counter(record(&sidecar, "seen"), "view_count"), Some(1));
    assert_eq!(
        record(&sidecar, "neighbor")
            .get("locked")
            .and_then(Value::as_bool),
        Some(true)
    );
    Ok(())
}

#[cfg(unix)]
#[test]
fn symlinked_root_fails_before_creating_the_usage_lock() -> TestResult {
    use std::os::unix::fs::symlink;

    let home = TempDir::new()?;
    let root = skills_root(&home);
    let ledger = SkillUsageLedger::open(&root)?;
    fs::remove_dir(&root)?;
    let outside = home.path().join("outside");
    fs::create_dir(&outside)?;
    symlink(&outside, &root)?;

    assert!(matches!(
        ledger.record_view("seen"),
        Err(hermes_core::HermesError::Security(_))
    ));
    assert!(!outside.join(".usage.json.lock").exists());
    assert!(!outside.join(".usage.json").exists());
    Ok(())
}

#[cfg(unix)]
#[test]
fn symlinked_usage_target_is_refused_without_touching_its_target() -> TestResult {
    use std::os::unix::fs::symlink;

    let home = TempDir::new()?;
    let root = skills_root(&home);
    let ledger = SkillUsageLedger::open(&root)?;
    let victim = home.path().join("victim.json");
    fs::write(&victim, b"untouched")?;
    symlink(&victim, sidecar_path(&root))?;

    assert!(matches!(
        ledger.record_view("seen"),
        Err(hermes_core::HermesError::Security(_))
    ));
    assert_eq!(fs::read(&victim)?, b"untouched");
    Ok(())
}

#[test]
fn concurrent_view_and_use_bumps_do_not_lose_updates() -> TestResult {
    let home = TempDir::new()?;
    let root = skills_root(&home);
    fs::create_dir_all(&root)?;
    let ledger = Arc::new(SkillUsageLedger::open(&root)?);

    let threads = 4;
    let per_thread = 25;
    let barrier = Arc::new(Barrier::new(threads));
    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let ledger = Arc::clone(&ledger);
        let barrier = Arc::clone(&barrier);
        // The bump failure must panic inside the thread: the thread's return
        // type has to stay `Send`, which a boxed error is not.
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            for _ in 0..per_thread {
                if let Err(error) = ledger.record_view_and_use("shared") {
                    panic!("usage bump failed: {error}");
                }
            }
        }));
    }
    for handle in handles {
        handle.join().map_err(|_| "bump thread panicked")?;
    }
    let sidecar = read_sidecar(&root)?;
    let shared = record(&sidecar, "shared");
    let expected = u64::try_from(threads * per_thread).unwrap_or(u64::MAX);
    assert_eq!(counter(shared, "view_count"), Some(expected));
    assert_eq!(counter(shared, "use_count"), Some(expected));
    Ok(())
}

#[test]
fn concurrent_lock_flags_and_usage_bumps_share_one_sidecar_lock() -> TestResult {
    let home = TempDir::new()?;
    let hermes_home = HermesHome::new(home.path(), "default")?;
    let root = hermes_home.skills_dir();
    fs::create_dir_all(&root)?;
    let manager = Arc::new(SkillManager::new(&hermes_home, Vec::new()));
    let ledger = Arc::new(SkillUsageLedger::open(&root)?);

    let bump_threads = 3;
    let lock_threads = 3;
    let threads = bump_threads + lock_threads;
    let per_thread = 20;
    let barrier = Arc::new(Barrier::new(threads));
    let mut handles = Vec::with_capacity(threads);
    for _ in 0..bump_threads {
        let ledger = Arc::clone(&ledger);
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            for _ in 0..per_thread {
                if let Err(error) = ledger.record_view_and_use("shared") {
                    panic!("usage bump failed: {error}");
                }
            }
        }));
    }
    for _ in 0..lock_threads {
        let manager = Arc::clone(&manager);
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            for _ in 0..per_thread {
                if let Err(error) = manager.set_skill_locked("shared", true) {
                    panic!("lock flag update failed: {error}");
                }
            }
        }));
    }
    for handle in handles {
        handle.join().map_err(|_| "sidecar thread panicked")?;
    }

    let sidecar = read_sidecar(&root)?;
    let shared = record(&sidecar, "shared");
    let expected = u64::try_from(bump_threads * per_thread).unwrap_or(u64::MAX);
    assert_eq!(
        shared.get("locked").and_then(Value::as_bool),
        Some(true),
        "a concurrent usage bump must not erase the locked flag"
    );
    assert_eq!(counter(shared, "view_count"), Some(expected));
    assert_eq!(counter(shared, "use_count"), Some(expected));
    Ok(())
}
