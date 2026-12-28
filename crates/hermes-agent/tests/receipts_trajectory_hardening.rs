#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Adversarial regression coverage for durable dispatch receipts and
//! multi-turn trajectory persistence.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hermes_agent::dispatch_receipts::{
    ClaimOutcome, DispatchReceipt, DispatchReceipts, ReceiptOwner, payload_digest,
};
use hermes_agent::trajectory::{TrajectoryReader, TrajectoryTurn, TrajectoryWriter};
use hermes_core::{HermesError, Message, SecretScope, SessionId, TokenUsage};
use hermes_security::Redactor;
use serde_json::{Value, json};
use tempfile::tempdir;

/// The stale window a corrupt or unreclaimable receipt must exceed, restated
/// here so the tests pin the contract instead of the implementation's private
/// constant.
const STALE_WINDOW: Duration = Duration::from_hours(24);

/// Age well past [`STALE_WINDOW`] so every stale-age gate must accept the file.
fn stale_age() -> Duration {
    STALE_WINDOW.saturating_add(Duration::from_hours(24))
}

fn owner(value: &str) -> ReceiptOwner {
    ReceiptOwner::new(value)
}

fn payload(prompt: &str) -> Value {
    json!({"role": "review", "prompt": prompt, "max_iterations": 4})
}

fn receipts_dir(home: &Path) -> PathBuf {
    home.join("delegation").join("dispatch_receipts")
}

fn receipt_paths(home: &Path) -> Vec<PathBuf> {
    files_with_extension(home, "json")
}

fn files_with_extension(home: &Path, wanted: &str) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(receipts_dir(home)) else {
        return Vec::new();
    };
    entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().and_then(|extension| extension.to_str()) == Some(wanted))
        .collect()
}

fn only_receipt_path(home: &Path) -> PathBuf {
    let mut paths = receipt_paths(home);
    assert_eq!(paths.len(), 1, "expected exactly one durable receipt");
    paths.pop().expect("one receipt path")
}

fn read_record(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).expect("read receipt")).expect("receipt json")
}

fn write_record(path: &Path, record: &Value) {
    fs::write(path, serde_json::to_vec(record).expect("encode receipt")).expect("write receipt");
}

fn read_all_receipt_bytes(home: &Path) -> Vec<u8> {
    let mut bytes = Vec::new();
    for path in receipt_paths(home) {
        bytes.extend_from_slice(&fs::read(path).expect("read receipt"));
    }
    bytes
}

/// Backdate a file so a stale-age gate sees it as abandoned.
fn set_age(path: &Path, age: Duration) {
    let file = fs::OpenOptions::new()
        .write(true)
        .open(path)
        .expect("open receipt to backdate");
    let modified = SystemTime::now().checked_sub(age).unwrap_or(UNIX_EPOCH);
    file.set_times(fs::FileTimes::new().set_modified(modified))
        .expect("backdate receipt");
}

/// Durable key an earlier release wrote for one request: the literal
/// `owner:v1:<owner>` identity, a NUL separator, then the request id, hashed and
/// truncated exactly like the HEAD-era implementation.
fn head_era_receipt_key(owner_value: &str, request_id: &str) -> String {
    let mut canonical = format!("owner:v1:{owner_value}");
    canonical.push('\u{0}');
    canonical.push_str(request_id);
    Redactor::sha256_hex(canonical.as_bytes())
        .chars()
        .take(32)
        .collect()
}

/// A receipt record in the exact on-disk shape the HEAD-era release wrote.
fn head_era_record(owner_value: &str, state: &str, child: Option<&str>) -> Value {
    let mut record = json!({
        "owner": format!("owner:v1:{owner_value}"),
        "payload": payload_digest(&payload("goal")).expect("payload digest"),
        "state": state,
        "pid": 0,
        "claim_token": "head-era-claim-token",
        "at": 0,
    });
    if let Some(child) = child {
        record["delegation_id"] = json!(child);
        record["receipt"] = json!({
            "child_session_id": child,
            "ok": true,
            "summary": "head-era result",
            "replayed": false,
        });
    }
    record
}

fn sample_trajectory_turn(session: &str, number: usize, response: &str) -> TrajectoryTurn {
    TrajectoryTurn::new(
        SessionId(session.to_owned()),
        number,
        false,
        TokenUsage::default(),
        response.to_owned(),
        vec![Message::user(format!("request {number}"))],
    )
}

#[test]
fn another_store_cannot_reclaim_a_live_active_claim() {
    let home = tempdir().unwrap();
    let first = DispatchReceipts::with_home(home.path());
    let second = DispatchReceipts::with_home(home.path());
    let owner = owner("root");
    let value = payload("goal");
    let admission = match first.claim(&owner, Some("call-live"), &value).unwrap() {
        ClaimOutcome::Held(admission) => admission,
        other => panic!("expected a held claim, got {other:?}"),
    };

    assert!(!second.reclaim_stale_claim(&owner, "call-live").unwrap());
    admission
        .settle(DispatchReceipt::new("child-live", true, "done"))
        .unwrap();
    match second.claim(&owner, Some("call-live"), &value).unwrap() {
        ClaimOutcome::Replayed(replayed) => assert_eq!(replayed.child_session_id, "child-live"),
        other => panic!("expected a replay, got {other:?}"),
    }
}

#[test]
fn a_live_foreign_pid_is_never_reclaimed() {
    #[cfg(not(windows))]
    if std::process::id() == 1 {
        return;
    }
    #[cfg(target_os = "linux")]
    if !Path::new("/proc/1").exists() {
        return;
    }
    #[cfg(windows)]
    struct ChildGuard(std::process::Child);
    #[cfg(windows)]
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    #[cfg(windows)]
    let foreign_child = ChildGuard(
        std::process::Command::new("cmd")
            .args(["/C", "ping", "-n", "30", "127.0.0.1"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap(),
    );
    #[cfg(windows)]
    let foreign_pid = foreign_child.0.id();
    #[cfg(not(windows))]
    let foreign_pid = 1_u32;

    let home = tempdir().unwrap();
    let first = DispatchReceipts::with_home(home.path());
    let second = DispatchReceipts::with_home(home.path());
    let owner = owner("root");
    let value = payload("goal");
    let admission = match first.claim(&owner, Some("call-peer"), &value).unwrap() {
        ClaimOutcome::Held(admission) => admission,
        other => panic!("expected a held claim, got {other:?}"),
    };
    let path = only_receipt_path(home.path());
    let mut record = read_record(&path);
    record["pid"] = json!(foreign_pid);
    write_record(&path, &record);
    drop(admission);

    assert!(
        !second.reclaim_stale_claim(&owner, "call-peer").unwrap(),
        "a live peer PID must never be treated as abandoned"
    );
    assert!(path.exists());
}

#[cfg(target_os = "linux")]
#[test]
fn a_verified_dead_pid_is_reclaimed() {
    let home = tempdir().unwrap();
    let first = DispatchReceipts::with_home(home.path());
    let second = DispatchReceipts::with_home(home.path());
    let owner = owner("root");
    let value = payload("goal");
    let admission = match first.claim(&owner, Some("call-dead"), &value).unwrap() {
        ClaimOutcome::Held(admission) => admission,
        other => panic!("expected a held claim, got {other:?}"),
    };
    let path = only_receipt_path(home.path());
    let mut record = read_record(&path);
    record["pid"] = json!(u32::MAX);
    write_record(&path, &record);
    drop(admission);

    assert!(second.reclaim_stale_claim(&owner, "call-dead").unwrap());
    assert!(!path.exists());
}

#[test]
fn an_unknown_pid_is_reclaimed_only_after_the_stale_age() {
    let home = tempdir().unwrap();
    let first = DispatchReceipts::with_home(home.path());
    let second = DispatchReceipts::with_home(home.path());
    let owner = owner("root");
    let value = payload("goal");
    let admission = match first.claim(&owner, Some("call-stale"), &value).unwrap() {
        ClaimOutcome::Held(admission) => admission,
        other => panic!("expected a held claim, got {other:?}"),
    };
    let path = only_receipt_path(home.path());
    let mut record = read_record(&path);
    record["pid"] = json!(0);
    write_record(&path, &record);
    drop(admission);
    assert!(!second.reclaim_stale_claim(&owner, "call-stale").unwrap());

    let mut record = read_record(&path);
    record["at"] = json!(0);
    write_record(&path, &record);
    assert!(second.reclaim_stale_claim(&owner, "call-stale").unwrap());
    assert!(!path.exists());
}

#[test]
fn settlement_refuses_to_overwrite_a_foreign_claim_token() {
    let home = tempdir().unwrap();
    let store = DispatchReceipts::with_home(home.path());
    let owner = owner("root");
    let admission = match store
        .claim(&owner, Some("call-settle"), &payload("goal"))
        .unwrap()
    {
        ClaimOutcome::Held(admission) => admission,
        other => panic!("expected a held claim, got {other:?}"),
    };
    let path = only_receipt_path(home.path());
    let mut record = read_record(&path);
    record["claim_token"] = json!("foreign-token");
    write_record(&path, &record);

    let error = admission
        .settle(DispatchReceipt::new("child-1", true, "done"))
        .expect_err("settlement must refuse a changed claim");
    assert!(error.to_string().contains("changed"), "{error}");
    let stored = read_record(&path);
    assert_eq!(stored["claim_token"], "foreign-token");
    assert_eq!(stored["state"], "admitting");
}

#[test]
fn release_refuses_to_remove_a_foreign_claim_token() {
    let home = tempdir().unwrap();
    let store = DispatchReceipts::with_home(home.path());
    let owner = owner("root");
    let admission = match store
        .claim(&owner, Some("call-release"), &payload("goal"))
        .unwrap()
    {
        ClaimOutcome::Held(admission) => admission,
        other => panic!("expected a held claim, got {other:?}"),
    };
    let path = only_receipt_path(home.path());
    let mut record = read_record(&path);
    record["claim_token"] = json!("foreign-token");
    write_record(&path, &record);

    let error = admission
        .release()
        .expect_err("release must refuse a changed claim");
    assert!(error.to_string().contains("changed"), "{error}");
    assert!(path.exists());
}

#[test]
fn a_corrupt_record_is_quarantined_once_it_is_provably_stale() {
    let home = tempdir().unwrap();
    let store = DispatchReceipts::with_home(home.path());
    let owner = owner("root");
    let value = payload("goal");
    match store.claim(&owner, Some("call-corrupt"), &value).unwrap() {
        ClaimOutcome::Held(admission) => admission
            .settle(DispatchReceipt::new("child-old", true, "done"))
            .unwrap(),
        other => panic!("expected a held claim, got {other:?}"),
    }
    let path = only_receipt_path(home.path());
    fs::write(&path, b"{truncated").unwrap();
    set_age(&path, stale_age());

    let reopened = DispatchReceipts::with_home(home.path());
    let admission = match reopened
        .claim(&owner, Some("call-corrupt"), &value)
        .unwrap()
    {
        ClaimOutcome::Held(admission) => admission,
        other => panic!("expected the key to be claimable again, got {other:?}"),
    };
    assert_eq!(receipt_paths(home.path()).len(), 1);
    assert_eq!(files_with_extension(home.path(), "quarantine").len(), 1);
    admission.release().unwrap();
}

#[test]
fn a_fresh_corrupt_record_is_never_quarantined_but_a_stale_one_is() {
    let home = tempdir().unwrap();
    let store = DispatchReceipts::with_home(home.path());
    let owner = owner("root");
    let value = payload("goal");
    match store
        .claim(&owner, Some("call-corrupt-age"), &value)
        .unwrap()
    {
        ClaimOutcome::Held(admission) => admission
            .settle(DispatchReceipt::new("child-old", true, "done"))
            .unwrap(),
        other => panic!("expected a held claim, got {other:?}"),
    }
    let path = only_receipt_path(home.path());
    // A damaged record written moments ago may still belong to a live peer that
    // is mid-write and whose PID and token are unreadable: it must be left alone.
    fs::write(&path, b"{truncated").unwrap();

    let reopened = DispatchReceipts::with_home(home.path());
    match reopened
        .claim(&owner, Some("call-corrupt-age"), &value)
        .unwrap()
    {
        ClaimOutcome::Refused(reason) => assert!(reason.contains("unreadable"), "{reason}"),
        other => panic!("expected an unreadable-record refusal, got {other:?}"),
    }
    assert!(
        path.exists(),
        "a fresh corrupt record must never be displaced"
    );
    assert!(
        files_with_extension(home.path(), "quarantine").is_empty(),
        "a fresh corrupt record must not be quarantined"
    );
    assert!(
        !reopened
            .reclaim_stale_claim(&owner, "call-corrupt-age")
            .unwrap(),
        "reclaiming a fresh corrupt record must fail closed"
    );
    assert!(path.exists());

    // Past the stale window the record provably belongs to no live writer, so it
    // is quarantined and the identity becomes claimable again.
    set_age(&path, stale_age());
    assert_eq!(
        reopened.prune(u64::MAX),
        0,
        "prune must not drop it silently"
    );
    assert!(path.exists());
    assert!(
        reopened
            .reclaim_stale_claim(&owner, "call-corrupt-age")
            .unwrap()
    );
    assert!(!path.exists());
    assert_eq!(files_with_extension(home.path(), "quarantine").len(), 1);
}

#[test]
fn owner_and_child_identifiers_are_never_persisted_in_plaintext() {
    let home = tempdir().unwrap();
    let store = DispatchReceipts::with_home(home.path());
    let owner_name = "owner-plaintext-24680";
    let owner = owner(owner_name);
    let secret = "child-session-secret-13579";
    let mut scope = SecretScope::in_memory();
    scope.set("CHILD_SESSION_SECRET", secret).unwrap();
    let value = payload("goal");
    let admission = match store.claim(&owner, Some("call-secret"), &value).unwrap() {
        ClaimOutcome::Held(admission) => admission,
        other => panic!("expected a held claim, got {other:?}"),
    };
    admission
        .settle(DispatchReceipt::redacted(
            &format!("child-{secret}"),
            true,
            "done",
            Some(&scope),
        ))
        .unwrap();

    let stored = String::from_utf8(read_all_receipt_bytes(home.path())).unwrap();
    assert!(!stored.contains(owner_name), "{stored}");
    assert!(!stored.contains(secret), "{stored}");
    assert!(stored.contains("sha256:v1:"));
    assert!(stored.contains("[REDACTED]"));
}

#[test]
fn nul_byte_owner_request_tuples_do_not_share_a_receipt_key() {
    let home = tempdir().unwrap();
    let store = DispatchReceipts::with_home(home.path());
    let first_owner = owner("A\0B");
    let second_owner = owner("A");
    let value = payload("goal");

    let first = match store.claim(&first_owner, Some("C"), &value).unwrap() {
        ClaimOutcome::Held(admission) => admission,
        other => panic!("expected the first tuple to be held, got {other:?}"),
    };
    first
        .settle(DispatchReceipt::new("child-first", true, "done"))
        .unwrap();
    let second = match store.claim(&second_owner, Some("B\0C"), &value).unwrap() {
        ClaimOutcome::Held(admission) => admission,
        other => panic!("expected the second tuple to be held, got {other:?}"),
    };
    second
        .settle(DispatchReceipt::new("child-second", true, "done"))
        .unwrap();

    assert_eq!(receipt_paths(home.path()).len(), 2);
    match store.claim(&first_owner, Some("C"), &value).unwrap() {
        ClaimOutcome::Replayed(replayed) => assert_eq!(replayed.child_session_id, "child-first"),
        other => panic!("expected the first replay, got {other:?}"),
    }
    match store.claim(&second_owner, Some("B\0C"), &value).unwrap() {
        ClaimOutcome::Replayed(replayed) => assert_eq!(replayed.child_session_id, "child-second"),
        other => panic!("expected the second replay, got {other:?}"),
    }
}

#[test]
fn a_head_era_receipt_is_adopted_instead_of_running_a_second_child() {
    let home = tempdir().unwrap();
    let owner = owner("root");
    let request = "call-head-era";
    let value = payload("goal");
    let directory = receipts_dir(home.path());
    fs::create_dir_all(&directory).unwrap();
    let legacy_path = directory.join(format!("{}.json", head_era_receipt_key("root", request)));
    write_record(
        &legacy_path,
        &head_era_record("root", "admitted", Some("child-head-era")),
    );

    let store = DispatchReceipts::with_home(home.path());
    match store.claim(&owner, Some(request), &value).unwrap() {
        ClaimOutcome::Replayed(replayed) => {
            assert!(replayed.replayed);
            assert_eq!(replayed.child_session_id, "child-head-era");
            assert_eq!(replayed.summary, "head-era result");
        }
        other => panic!("a HEAD-era receipt must be replayed, got {other:?}"),
    }
    // The record is adopted under the canonical key: no second child, no second
    // durable record, and no secret-bearing HEAD-era name left behind.
    assert_eq!(receipt_paths(home.path()).len(), 1);
    let surviving = only_receipt_path(home.path());
    assert_ne!(surviving, legacy_path);
    assert!(!legacy_path.exists());

    // A restart answers from the adopted record as well.
    let reopened = DispatchReceipts::with_home(home.path());
    match reopened.claim(&owner, Some(request), &value).unwrap() {
        ClaimOutcome::Replayed(replayed) => {
            assert_eq!(replayed.child_session_id, "child-head-era");
        }
        other => panic!("expected a durable replay, got {other:?}"),
    }
    assert_eq!(receipt_paths(home.path()).len(), 1);
}

#[test]
fn an_unsettled_head_era_claim_blocks_a_duplicate_until_it_is_reclaimed() {
    let home = tempdir().unwrap();
    let owner = owner("root");
    let request = "call-head-era-pending";
    let value = payload("goal");
    let directory = receipts_dir(home.path());
    fs::create_dir_all(&directory).unwrap();
    let legacy_path = directory.join(format!("{}.json", head_era_receipt_key("root", request)));
    write_record(&legacy_path, &head_era_record("root", "admitting", None));

    let store = DispatchReceipts::with_home(home.path());
    match store.claim(&owner, Some(request), &value).unwrap() {
        ClaimOutcome::Refused(reason) => assert!(reason.contains("has not settled"), "{reason}"),
        other => panic!("an unsettled HEAD-era claim must refuse a resend, got {other:?}"),
    }
    assert!(legacy_path.exists());
    assert_eq!(receipt_paths(home.path()).len(), 1);

    // The abandoned HEAD-era claim is reclaimable through the same legacy key.
    assert!(store.reclaim_stale_claim(&owner, request).unwrap());
    assert!(!legacy_path.exists());
    let admission = match store.claim(&owner, Some(request), &value).unwrap() {
        ClaimOutcome::Held(admission) => admission,
        other => panic!("expected a fresh claim, got {other:?}"),
    };
    admission.release().unwrap();
}

#[test]
fn a_lexical_home_alias_shares_the_process_wide_active_claim_registry() {
    let home = tempdir().unwrap();
    let first = DispatchReceipts::with_home(home.path());
    let alias = DispatchReceipts::with_home(home.path().join("."));
    assert_eq!(
        first.home(),
        alias.home(),
        "lexical aliases must resolve to one normalized home"
    );

    let owner = owner("root");
    let value = payload("goal");
    let admission = match first.claim(&owner, Some("call-alias"), &value).unwrap() {
        ClaimOutcome::Held(admission) => admission,
        other => panic!("expected a held claim, got {other:?}"),
    };
    // Same process, same record, no local guard in `alias`: only the normalized
    // registry key can prove the admission is still live.
    assert!(!alias.reclaim_stale_claim(&owner, "call-alias").unwrap());
    admission
        .settle(DispatchReceipt::new("child-alias", true, "done"))
        .unwrap();
    match alias.claim(&owner, Some("call-alias"), &value).unwrap() {
        ClaimOutcome::Replayed(replayed) => assert_eq!(replayed.child_session_id, "child-alias"),
        other => panic!("expected a replay through the alias, got {other:?}"),
    }

    // Even a damaged record - aged past every stale window - cannot be
    // quarantined while the aliased store still holds the live guard. A second
    // home keeps the damaged key as the only record under it.
    let damaged_home = tempdir().unwrap();
    let damaged_first = DispatchReceipts::with_home(damaged_home.path());
    let damaged_alias = DispatchReceipts::with_home(damaged_home.path().join("."));
    let live = match damaged_first
        .claim(&owner, Some("call-alias-live"), &value)
        .unwrap()
    {
        ClaimOutcome::Held(admission) => admission,
        other => panic!("expected a held claim, got {other:?}"),
    };
    let path = only_receipt_path(damaged_home.path());
    fs::write(&path, b"{truncated").unwrap();
    set_age(&path, stale_age());
    assert!(
        !damaged_alias
            .reclaim_stale_claim(&owner, "call-alias-live")
            .unwrap()
    );
    assert!(path.exists(), "a live guard's corrupt record must stay put");
    assert_eq!(
        files_with_extension(damaged_home.path(), "quarantine"),
        Vec::<std::path::PathBuf>::new()
    );

    // The same aliased store may quarantine it once the guard is gone: the
    // registry key, not the lexical spelling, was the only protection.
    drop(live);
    assert!(
        damaged_alias
            .reclaim_stale_claim(&owner, "call-alias-live")
            .unwrap()
    );
    assert!(!path.exists());
    assert_eq!(
        files_with_extension(damaged_home.path(), "quarantine").len(),
        1
    );
}

#[test]
fn receipt_lock_files_follow_the_platform_unlink_policy() {
    let home = tempdir().unwrap();
    let store = DispatchReceipts::with_home(home.path());
    let owner = owner("root");
    let value = payload("goal");
    match store.claim(&owner, Some("call-lock"), &value).unwrap() {
        ClaimOutcome::Held(admission) => admission.release().unwrap(),
        other => panic!("expected a held claim, got {other:?}"),
    }
    let directory = receipts_dir(home.path());
    let stray = directory.join(".stray.reclaim.lock");
    fs::write(&stray, b"").unwrap();
    let removed = store.prune(u64::MAX);
    assert_eq!(removed, 0, "no settled receipt is past retention yet");

    // Unix verifies the locked file's identity before unlinking, so an unlocked
    // lock file is swept. Everywhere else identity cannot be verified: unlinking
    // would let two waiters lock different objects at one path, so the file is
    // persistent and reused by every waiter.
    #[cfg(unix)]
    assert!(!stray.exists(), "an unlocked lock file is swept on unix");
    #[cfg(not(unix))]
    assert!(
        stray.exists(),
        "lock files must stay persistent where file identity cannot be verified"
    );
}

#[test]
fn trajectory_rows_append_across_turns_and_the_filename_hides_the_session() {
    let dir = tempdir().unwrap();
    let root = dir.path().join("trajectories");
    let writer = TrajectoryWriter::new(&root);
    let secrets = SecretScope::in_memory();
    let session = "session-secret-24680";
    for number in 1..=3 {
        let turn = sample_trajectory_turn(session, number, &format!("response {number}"));
        writer.write(&turn, &secrets).unwrap();
    }

    let path = writer.path_for(&SessionId(session.to_owned()));
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .expect("trajectory filename");
    assert!(!name.contains(session), "{name}");
    let digest = name
        .strip_prefix("trajectory-")
        .and_then(|rest| rest.strip_suffix(".json"))
        .expect("hashed trajectory filename");
    assert_eq!(digest.len(), 64);
    assert!(
        digest
            .chars()
            .all(|character| character.is_ascii_hexdigit())
    );

    let raw = fs::read_to_string(&path).unwrap();
    assert_eq!(raw.lines().count(), 3);
    let loaded = TrajectoryReader::read_session(&root, session).unwrap();
    assert_eq!(loaded.len(), 3);
    let numbers: Vec<usize> = loaded.iter().map(|turn| turn.turn).collect();
    assert_eq!(numbers, vec![1, 2, 3]);
}

#[test]
fn trajectory_appends_to_a_legacy_single_object_file() {
    let dir = tempdir().unwrap();
    let root = dir.path().join("trajectories");
    let writer = TrajectoryWriter::new(&root);
    let secrets = SecretScope::in_memory();
    let session = "legacy-session";
    fs::create_dir_all(&root).unwrap();
    let path = writer.path_for(&SessionId(session.to_owned()));
    let first = sample_trajectory_turn(session, 1, "first");
    fs::write(&path, serde_json::to_vec(&first).unwrap()).unwrap();

    let second = sample_trajectory_turn(session, 2, "second");
    writer.write(&second, &secrets).unwrap();
    let loaded = TrajectoryReader::read_session(&root, session).unwrap();
    assert_eq!(loaded.len(), 2);
    assert_eq!(loaded[0].final_response, "first");
    assert_eq!(loaded[1].final_response, "second");
}

#[test]
fn a_head_era_trajectory_file_is_read_and_migrated_without_losing_turns() {
    let dir = tempdir().unwrap();
    let root = dir.path().join("trajectories");
    fs::create_dir_all(&root).unwrap();
    let session = "head-era-session-13579";
    let legacy = root.join(format!("trajectory-{session}.json"));
    let first = sample_trajectory_turn(session, 1, "first");
    fs::write(&legacy, serde_json::to_vec(&first).unwrap()).unwrap();

    // The old filename is still read when no digest-named file exists yet.
    let loaded = TrajectoryReader::read_session(&root, session).unwrap();
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].final_response, "first");

    let writer = TrajectoryWriter::new(&root);
    let second = sample_trajectory_turn(session, 2, "second");
    let path = writer.write(&second, &SecretScope::in_memory()).unwrap();
    assert_ne!(path, legacy);
    assert!(
        !legacy.exists(),
        "the secret-bearing HEAD-era filename must be retired"
    );
    assert_eq!(fs::read_to_string(&path).unwrap().lines().count(), 2);

    let loaded = TrajectoryReader::read_session(&root, session).unwrap();
    assert_eq!(loaded.len(), 2);
    assert_eq!(loaded[0].final_response, "first");
    assert_eq!(loaded[1].final_response, "second");
}

#[cfg(unix)]
#[test]
fn a_symlinked_head_era_trajectory_file_is_never_read_or_inherited() {
    let dir = tempdir().unwrap();
    let root = dir.path().join("trajectories");
    fs::create_dir_all(&root).unwrap();
    let session = "linked-head-era";
    let target = dir.path().join("outside.json");
    let outside = sample_trajectory_turn(session, 1, "outside");
    let outside_bytes = serde_json::to_vec(&outside).unwrap();
    fs::write(&target, &outside_bytes).unwrap();
    let link = root.join(format!("trajectory-{session}.json"));
    std::os::unix::fs::symlink(&target, &link).unwrap();

    let error = TrajectoryReader::read_session(&root, session).unwrap_err();
    assert!(
        matches!(error, HermesError::NotFound(_)),
        "a symlinked legacy file must not be read: {error:?}"
    );

    let writer = TrajectoryWriter::new(&root);
    let second = sample_trajectory_turn(session, 2, "second");
    let path = writer.write(&second, &SecretScope::in_memory()).unwrap();
    assert_eq!(fs::read_to_string(&path).unwrap().lines().count(), 1);
    assert_eq!(
        fs::read(&target).unwrap(),
        outside_bytes,
        "the symlink target must be untouched"
    );
    let loaded = TrajectoryReader::read_session(&root, session).unwrap();
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].final_response, "second");
}

#[test]
fn concurrent_trajectory_writes_preserve_every_turn() {
    let dir = tempdir().unwrap();
    let root = dir.path().join("trajectories");
    let writer = TrajectoryWriter::new(&root);
    let session = "concurrent-session";
    let mut handles = Vec::new();
    for number in 1..=8 {
        let writer = writer.clone();
        let session = session.to_owned();
        handles.push(std::thread::spawn(move || {
            let secrets = SecretScope::in_memory();
            let turn = sample_trajectory_turn(&session, number, &format!("response {number}"));
            writer.write(&turn, &secrets).unwrap();
        }));
    }
    for handle in handles {
        handle.join().unwrap();
    }

    let loaded = TrajectoryReader::read_session(&root, session).unwrap();
    assert_eq!(loaded.len(), 8);
    let numbers: BTreeSet<usize> = loaded.iter().map(|turn| turn.turn).collect();
    let expected: BTreeSet<usize> = (1..=8).collect();
    assert_eq!(numbers, expected);
}

#[test]
fn trajectory_reader_accepts_crlf_jsonl_lines() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("crlf.json");
    let first = serde_json::to_string(&sample_trajectory_turn("crlf", 1, "first")).unwrap();
    let second = serde_json::to_string(&sample_trajectory_turn("crlf", 2, "second")).unwrap();
    fs::write(&path, format!("{first}\r\n{second}\r\n")).unwrap();

    let loaded = TrajectoryReader::read_file(&path).unwrap();
    assert_eq!(loaded.len(), 2);
    assert_eq!(loaded[0].turn, 1);
    assert_eq!(loaded[1].turn, 2);
}

#[test]
fn trajectory_lock_files_follow_the_platform_unlink_policy() {
    let dir = tempdir().unwrap();
    let root = dir.path().join("trajectories");
    let writer = TrajectoryWriter::new(&root);
    let path = writer
        .write(
            &sample_trajectory_turn("lock-session", 1, "first"),
            &SecretScope::in_memory(),
        )
        .unwrap();
    let name = path.file_name().and_then(|name| name.to_str()).unwrap();
    let lock = root.join(format!(".{name}.lock"));

    // Unix unlinks the lock file while still holding the advisory lock and
    // retries any waiter that lost the inode race. Other platforms cannot verify
    // the inode, so the lock file is persistent and every waiter re-locks it.
    #[cfg(unix)]
    assert!(!lock.exists(), "unix releases unlink the trajectory lock");
    #[cfg(not(unix))]
    assert!(
        lock.exists(),
        "lock files must stay persistent where file identity cannot be verified"
    );

    // A second write through the same lock still appends cleanly.
    writer
        .write(
            &sample_trajectory_turn("lock-session", 2, "second"),
            &SecretScope::in_memory(),
        )
        .unwrap();
    let loaded = TrajectoryReader::read_session(&root, "lock-session").unwrap();
    assert_eq!(loaded.len(), 2);
}

#[test]
fn settlement_redacts_a_scoped_secret_recorded_before_the_receipt() {
    let home = tempdir().unwrap();
    let store = DispatchReceipts::with_home(home.path());
    let owner = owner("root");
    let secret = "scoped-delegation-value-97531";
    let mut scope = SecretScope::in_memory();
    scope.set("DELEGATION_SCOPED", secret).unwrap();
    let value = payload("goal");
    let mut admission = match store
        .claim(&owner, Some("call-delegation"), &value)
        .unwrap()
    {
        ClaimOutcome::Held(admission) => admission,
        other => panic!("expected a held claim, got {other:?}"),
    };
    admission
        .note_delegation(&format!("delegation-{secret}"))
        .unwrap();
    let before = String::from_utf8(read_all_receipt_bytes(home.path())).unwrap();
    assert!(
        before.contains(secret),
        "the fixture must persist the secret before settlement: {before}"
    );

    admission
        .settle(DispatchReceipt::redacted(
            &format!("child-{secret}"),
            true,
            "done",
            Some(&scope),
        ))
        .unwrap();

    let stored = String::from_utf8(read_all_receipt_bytes(home.path())).unwrap();
    assert!(!stored.contains(secret), "{stored}");
    let record = read_record(&only_receipt_path(home.path()));
    assert_eq!(record["delegation_id"], "child-[REDACTED]");
    assert_eq!(record["receipt"]["child_session_id"], "child-[REDACTED]");
    assert_eq!(record["receipt"]["summary"], "done");
}

#[test]
fn a_scoped_delegation_note_can_be_redacted_before_it_is_persisted() {
    let home = tempdir().unwrap();
    let store = DispatchReceipts::with_home(home.path());
    let owner = owner("root");
    let secret = "scoped-note-value-86420";
    let mut scope = SecretScope::in_memory();
    scope.set("DELEGATION_SCOPED", secret).unwrap();
    let mut admission = match store
        .claim(&owner, Some("call-note"), &payload("goal"))
        .unwrap()
    {
        ClaimOutcome::Held(admission) => admission,
        other => panic!("expected a held claim, got {other:?}"),
    };
    admission
        .note_delegation_redacted(&format!("delegation-{secret}"), Some(&scope))
        .unwrap();
    assert_eq!(admission.delegation_id(), Some("delegation-[REDACTED]"));

    let stored = String::from_utf8(read_all_receipt_bytes(home.path())).unwrap();
    assert!(!stored.contains(secret), "{stored}");
    admission.release().unwrap();
}

#[cfg(unix)]
#[test]
fn trajectory_writer_refuses_a_symlinked_root_before_creating_through_it() {
    let dir = tempdir().unwrap();
    let real = dir.path().join("real");
    fs::create_dir(&real).unwrap();
    let link = dir.path().join("link");
    std::os::unix::fs::symlink(&real, &link).unwrap();

    let writer = TrajectoryWriter::new(&link);
    let error = writer
        .write(
            &sample_trajectory_turn("linked", 1, "ok"),
            &SecretScope::in_memory(),
        )
        .expect_err("a symlinked root must be refused");
    assert!(matches!(error, HermesError::Security(_)), "{error:?}");
    assert_eq!(fs::read_dir(&real).unwrap().count(), 0);
}
