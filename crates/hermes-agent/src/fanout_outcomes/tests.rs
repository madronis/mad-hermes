use super::*;
use crate::delegate_waves::FanoutTerminal;

fn identity(index: usize, key: &str) -> FanoutTaskIdentity {
    FanoutTaskIdentity::recovered(
        index,
        Some(key.to_owned()),
        format!("group-{}", index / 2),
        "identical sibling goal".to_owned(),
    )
}

fn completed(identity: &FanoutTaskIdentity, text: &str) -> FanoutTaskOutcome {
    FanoutTaskOutcome::from_terminal(
        identity,
        FanoutTerminal::Completed(text.to_owned()),
        125,
        false,
    )
}

fn recovered(index: Option<usize>, status: FanoutTaskStatus) -> RecoveredFanoutEntry {
    RecoveredFanoutEntry {
        task_index: index,
        status,
        summary: Some("recovered".to_owned()),
        error: None,
        spend_micros: 10,
        not_started: false,
    }
}

#[test]
fn same_goal_recovery_uses_only_explicit_indexes_and_retains_keys() {
    let identities = vec![identity(0, "alpha"), identity(1, "beta")];
    let serialized = serde_json::to_vec(&identities).unwrap();
    let reloaded: Vec<FanoutTaskIdentity> = serde_json::from_slice(&serialized).unwrap();
    let recovered = recover_fanout_unit(
        &reloaded,
        &[
            recovered(None, FanoutTaskStatus::Failed),
            recovered(Some(1), FanoutTaskStatus::Completed),
            recovered(Some(1), FanoutTaskStatus::Failed),
        ],
    );
    assert_eq!(recovered.len(), 2);
    assert_eq!(recovered[0].task_index, 0);
    assert_eq!(recovered[0].key.as_deref(), Some("alpha"));
    assert_eq!(recovered[0].status, FanoutTaskStatus::Unknown);
    assert!(
        recovered[0]
            .error
            .as_deref()
            .unwrap()
            .contains("task_index")
    );
    assert_eq!(recovered[1].task_index, 1);
    assert_eq!(recovered[1].key.as_deref(), Some("beta"));
    assert_eq!(recovered[1].status, FanoutTaskStatus::Completed);
    assert_eq!(recovered[1].summary.as_deref(), Some("recovered"));
}

#[test]
fn settled_cards_survive_rotation_and_never_publish_partial_outcomes() {
    let temp = tempfile::tempdir().unwrap();
    let owner = ReceiptOwner::for_session("segment-a", Some("lineage-root"));
    let cards = FanoutDispatchCards::with_home(temp.path());
    let tasks = vec![identity(0, "alpha"), identity(1, "beta")];
    cards
        .accept(&owner, "before-rotation", "segment-a", &tasks)
        .unwrap();
    assert!(
        cards
            .settle(&owner, "before-rotation", &completed(&tasks[0], "first"))
            .unwrap()
    );
    let partial = cards.cards_for_lineage(&owner, ["segment-a"]).unwrap();
    assert_eq!(partial.len(), 1);
    assert!(partial[0].durable_outcome.is_none());
    assert_eq!(partial[0].settled.len(), 1);
    assert!(
        !cards
            .settle(
                &owner,
                "before-rotation",
                &FanoutTaskOutcome::from_terminal(
                    &tasks[0],
                    FanoutTerminal::Failed("duplicate overwrite".to_owned()),
                    999,
                    false,
                ),
            )
            .unwrap()
    );
    cards
        .settle(&owner, "before-rotation", &completed(&tasks[1], "second"))
        .unwrap();
    let after = vec![identity(0, "after")];
    cards
        .accept(&owner, "after-rotation", "segment-b", &after)
        .unwrap();
    cards
        .settle(
            &owner,
            "after-rotation",
            &completed(&after[0], "new segment"),
        )
        .unwrap();
    let reloaded = FanoutDispatchCards::with_home(temp.path());
    let lineage = reloaded
        .cards_for_lineage(&owner, ["segment-b", "segment-a"])
        .unwrap();
    assert_eq!(lineage.len(), 2);
    let before = lineage
        .iter()
        .find(|card| card.call_id == "before-rotation")
        .unwrap();
    let durable = before.durable_outcome.as_ref().unwrap();
    assert_eq!(durable.len(), 2);
    assert_eq!(durable[0].summary.as_deref(), Some("first"));
    assert_eq!(durable[0].spend_micros, 125);
    assert_eq!(durable[0].key.as_deref(), Some("alpha"));
    assert_eq!(durable[1].key.as_deref(), Some("beta"));
    let current_only = reloaded.cards_for_lineage(&owner, ["segment-b"]).unwrap();
    assert_eq!(current_only.len(), 1);
    assert_eq!(current_only[0].call_id, "after-rotation");
    assert_eq!(
        reloaded.cards_for_lineage(&owner, ["unrelated"]).unwrap(),
        Vec::new()
    );
}

#[test]
fn a_truncated_call_is_withheld_whole() {
    let owner = ReceiptOwner::for_session("segment-a", Some("lineage-root"));
    let cards = FanoutDispatchCards::new();
    let tasks = vec![identity(0, "alpha"), identity(1, "beta")];
    cards
        .accept(&owner, "truncated", "segment-a", &tasks)
        .unwrap();
    cards
        .settle(&owner, "truncated", &completed(&tasks[0], "only one"))
        .unwrap();
    assert_eq!(
        cards
            .cards_for_lineage(&owner, ["segment-a"])
            .unwrap()
            .len(),
        1
    );
    for record in cards.records_lock().values_mut() {
        record.running.clear();
    }
    assert_eq!(
        cards.cards_for_lineage(&owner, ["segment-a"]).unwrap(),
        Vec::new()
    );
}

#[test]
fn settlement_rejects_unaccepted_indexes_and_unknown_calls() {
    let owner = ReceiptOwner::new("owner");
    let cards = FanoutDispatchCards::new();
    assert!(
        cards
            .settle(&owner, "missing", &completed(&identity(0, "alpha"), "bad"))
            .is_err()
    );
    let tasks = vec![identity(0, "alpha")];
    cards
        .accept(&owner, "accepted", "segment-a", &tasks)
        .unwrap();
    let mut outside = completed(&tasks[0], "outside");
    outside.task_index = 1;
    assert!(cards.settle(&owner, "accepted", &outside).is_err());
    assert!(
        cards
            .accept(&owner, "accepted", "segment-a", &tasks)
            .is_err()
    );
}

fn stored_call(call_id: &str, updated_at: u64, running: BTreeSet<usize>) -> StoredFanoutCall {
    StoredFanoutCall {
        schema_version: SCHEMA_VERSION,
        owner: "sha256:v1:crafted".to_owned(),
        call_id: call_id.to_owned(),
        parent_session_id: "segment-a".to_owned(),
        task_identities: Vec::new(),
        outcomes: BTreeMap::new(),
        running,
        updated_at,
    }
}

fn json_card_count(directory: &Path) -> usize {
    fs::read_dir(directory)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|entry| entry.path().extension().and_then(|value| value.to_str()) == Some("json"))
        .count()
}

#[test]
fn memory_eviction_unlinks_the_evicted_card_file() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path();
    let directory = fanout_cards_dir(home);
    ensure_card_directory(&directory).unwrap();
    let mut records = BTreeMap::new();
    for index in 0..MAX_STORED_CARDS {
        let key = format!("key-{index:04}");
        let record = stored_call(&format!("call-{index}"), index as u64, BTreeSet::new());
        fs::write(card_path(home, &key), serde_json::to_vec(&record).unwrap()).unwrap();
        records.insert(key, record);
    }
    make_card_room(Some(home), &mut records).unwrap();
    records.insert(
        "key-new".to_owned(),
        stored_call("call-new", MAX_STORED_CARDS as u64, BTreeSet::new()),
    );
    assert_eq!(records.len(), MAX_STORED_CARDS);
    assert!(
        !card_path(home, "key-0000").exists(),
        "the evicted oldest card must be unlinked from disk"
    );
    assert!(card_path(home, "key-0001").exists());
    assert_eq!(json_card_count(&directory), MAX_STORED_CARDS - 1);
}

#[test]
fn capacity_pruning_unlinks_the_oldest_settled_cards_in_order() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path();
    let directory = fanout_cards_dir(home);
    ensure_card_directory(&directory).unwrap();
    for index in 0..6_usize {
        let mut running = BTreeSet::new();
        if index == 5 {
            running.insert(0);
        }
        let record = stored_call(&format!("call-{index}"), index as u64, running);
        write_card(home, &format!("key-{index:02}"), &record, true).unwrap();
    }
    let (paths, truncated) = bounded_card_paths(&directory, 3).unwrap();
    assert!(!truncated);
    assert_eq!(paths.len(), 2);
    assert_eq!(json_card_count(&directory), 2);
    for index in 0..4_usize {
        assert!(
            !directory.join(format!("key-{index:02}.json")).exists(),
            "key-{index:02} is among the oldest settled cards and must be unlinked"
        );
    }
    assert!(directory.join("key-04.json").exists());
    assert!(
        directory.join("key-05.json").exists(),
        "an ongoing call must never be evicted"
    );
    unlink_card_file(home, "key-00").unwrap();
    unlink_card_file(home, "missing-key").unwrap();
}

#[test]
fn accept_prunes_oldest_on_disk_cards_after_a_restart() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path();
    let directory = fanout_cards_dir(home);
    ensure_card_directory(&directory).unwrap();
    let owner = ReceiptOwner::for_session("segment-a", Some("lineage-root"));
    let tasks = vec![identity(0, "alpha")];
    for index in 0..MAX_STORED_CARDS {
        let record = stored_call(&format!("call-{index}"), index as u64, BTreeSet::new());
        fs::write(
            card_path(home, &fanout_key(&owner, &format!("call-{index}"))),
            serde_json::to_vec(&record).unwrap(),
        )
        .unwrap();
    }
    assert_eq!(json_card_count(&directory), MAX_STORED_CARDS);
    let restarted = FanoutDispatchCards::with_home(home);
    restarted
        .accept(&owner, "call-new", "segment-a", &tasks)
        .unwrap();
    assert_eq!(json_card_count(&directory), MAX_STORED_CARDS);
    assert!(
        card_path(home, &fanout_key(&owner, "call-new")).exists(),
        "the newly accepted card must be on disk"
    );
    assert!(
        !card_path(home, &fanout_key(&owner, "call-0")).exists(),
        "the oldest on-disk card must be pruned to make room"
    );
    assert!(card_path(home, &fanout_key(&owner, "call-1")).exists());
    assert!(
        restarted
            .settle(&owner, "call-new", &completed(&tasks[0], "done"))
            .unwrap()
    );
    let snapshot = restarted.snapshot_records().unwrap();
    assert_eq!(snapshot.len(), MAX_STORED_CARDS);
    assert!(snapshot.contains_key(&fanout_key(&owner, "call-new")));
    assert!(!snapshot.contains_key(&fanout_key(&owner, "call-0")));
}

#[test]
fn snapshot_prunes_oldest_cards_instead_of_failing_at_the_read_bound() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path();
    let directory = fanout_cards_dir(home);
    ensure_card_directory(&directory).unwrap();
    let total = MAX_FANOUT_RECORD_FILES + 1;
    for index in 0..total {
        let record = stored_call(&format!("call-{index}"), index as u64, BTreeSet::new());
        fs::write(
            directory.join(format!("key-{index:05}.json")),
            serde_json::to_vec(&record).unwrap(),
        )
        .unwrap();
    }
    let cards = FanoutDispatchCards::with_home(home);
    let snapshot = cards.snapshot_records().unwrap();
    assert_eq!(snapshot.len(), MAX_FANOUT_RECORD_FILES - 1);
    assert_eq!(json_card_count(&directory), MAX_FANOUT_RECORD_FILES - 1);
    assert!(
        directory
            .join(format!("key-{:05}.json", total - 1))
            .exists(),
        "the newest card must survive the prune"
    );
}
