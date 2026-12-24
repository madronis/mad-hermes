//! Durable whole-call fan-out cards and fail-closed recovery by task index.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

use hermes_core::{
    HermesError, HermesResult, MAX_FANOUT_TASKS, ensure_private_dir, open_regular_nofollow,
};
use hermes_security::Redactor;
use serde::{Deserialize, Serialize};

use crate::delegate_waves::{
    FanoutCallOutcome, FanoutTaskIdentity, FanoutTaskOutcome, FanoutTaskStatus,
    MAX_FANOUT_IDENTIFIER_BYTES, MAX_FANOUT_TEXT_CHARS,
};
use crate::dispatch_receipts::ReceiptOwner;

const MAX_FANOUT_RECORD_BYTES: u64 = 1024 * 1024;
const MAX_FANOUT_RECORD_FILES: usize = 2_048;
const MAX_STORED_CARDS: usize = 1_024;

/// Maximum ongoing (unsettled) cards one owner may hold.
///
/// Ongoing cards cannot be evicted, so without a per-owner bound one owner
/// could fill the global store with unsettled calls and make every accept by
/// another owner fail. Settled cards stay evictable and are not counted.
const MAX_CARDS_PER_OWNER: usize = 64;

/// Fixed number of lock buckets in the card directory.
///
/// Lock files are named by bucket, so the directory can never accumulate more
/// than this many `.lock` inodes however many distinct call IDs are accepted,
/// settled, or evicted.
const CARD_LOCK_BUCKETS: u64 = 64;

const MAX_PARENT_ID_BYTES: usize = 512;
const MAX_STORED_GOAL_CHARS: usize = 1_024;
const SCHEMA_VERSION: u16 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredFanoutCall {
    schema_version: u16,
    owner: String,
    call_id: String,
    parent_session_id: String,
    task_identities: Vec<FanoutTaskIdentity>,
    outcomes: BTreeMap<usize, FanoutTaskOutcome>,
    running: BTreeSet<usize>,
    updated_at: u64,
}

impl StoredFanoutCall {
    fn accepted(
        owner: &ReceiptOwner,
        call_id: &str,
        parent_session_id: &str,
        task_identities: &[FanoutTaskIdentity],
    ) -> Self {
        let running = task_identities.iter().map(|task| task.task_index).collect();
        Self {
            schema_version: SCHEMA_VERSION,
            owner: owner_digest(owner),
            call_id: call_id.to_owned(),
            parent_session_id: safe_parent_id(parent_session_id),
            task_identities: task_identities.iter().map(sanitize_identity).collect(),
            outcomes: BTreeMap::new(),
            running,
            updated_at: epoch_secs_now(),
        }
    }
}

/// A reload-safe dispatch card with no truncated durable outcome.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FanoutDispatchCard {
    /// Stable call identity.
    pub call_id: String,
    /// Stored parent segment at dispatch time.
    pub parent_session_id: String,
    /// Manifest identities in explicit index order.
    pub task_identities: Vec<FanoutTaskIdentity>,
    /// Currently settled task results in explicit index order.
    pub settled: Vec<FanoutTaskOutcome>,
    /// Complete results only when every accepted task has settled.
    pub durable_outcome: Option<Vec<FanoutTaskOutcome>>,
}

/// Entry recovered from a batch unit, retaining only its optional explicit index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveredFanoutEntry {
    /// Explicit source index. `None` is unreadable and never means zero.
    pub task_index: Option<usize>,
    /// Recovered status.
    pub status: FanoutTaskStatus,
    /// Optional recovered summary.
    pub summary: Option<String>,
    /// Optional recovered error.
    pub error: Option<String>,
    /// Recovered cumulative spend.
    pub spend_micros: u64,
    /// Whether the recovered task never started.
    pub not_started: bool,
}

const STORE_LOCK_KEY: &str = "fanout-card-store";

/// Durable fan-out cards, optionally persisted below one profile home.
#[derive(Debug, Default)]
pub struct FanoutDispatchCards {
    home: Option<PathBuf>,
    records: Mutex<BTreeMap<String, StoredFanoutCall>>,
}

impl FanoutDispatchCards {
    /// Create an in-memory card store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Persist cards under `<home>/delegation/fanout_outcomes/`.
    #[must_use]
    pub fn with_home(home: impl Into<PathBuf>) -> Self {
        let home = home.into();
        let home = fs::canonicalize(&home).unwrap_or(home);
        Self {
            home: Some(home),
            ..Self::default()
        }
    }

    /// Accept one manifest before any task starts. Existing call IDs conflict.
    pub fn accept(
        &self,
        owner: &ReceiptOwner,
        call_id: &str,
        parent_session_id: &str,
        task_identities: &[FanoutTaskIdentity],
    ) -> HermesResult<()> {
        validate_acceptance(owner, call_id, task_identities)?;
        let key = fanout_key(owner, call_id);
        let record = StoredFanoutCall::accepted(owner, call_id, parent_session_id, task_identities);
        let mut records = self.records_lock();
        if let Some(home) = self.home.as_deref() {
            let directory = fanout_cards_dir(home);
            ensure_card_directory(&directory)?;
            let _store_lock = acquire_card_lock(&directory, STORE_LOCK_KEY)?;
            self.refresh_records(&mut records)?;
            if records.contains_key(&key) {
                return Err(HermesError::Conflict(
                    "fan-out call ID has already been accepted".to_owned(),
                ));
            }
            enforce_owner_ongoing_quota(&records, owner)?;
            if read_card(home, &key)?.is_some() {
                return Err(HermesError::Conflict(
                    "fan-out call ID has already been accepted".to_owned(),
                ));
            }
            make_card_room(Some(home), &mut records)?;
            enforce_card_directory_bound(&directory)?;
            write_card(home, &key, &record, true)?;
            let _ = records.insert(key, record);
            return Ok(());
        }
        if records.contains_key(&key) {
            return Err(HermesError::Conflict(
                "fan-out call ID has already been accepted".to_owned(),
            ));
        }
        enforce_owner_ongoing_quota(&records, owner)?;
        make_memory_card_room(&mut records)?;
        let _ = records.insert(key, record);
        Ok(())
    }

    /// Settle one accepted task first-write-wins. `false` is a duplicate report.
    pub fn settle(
        &self,
        owner: &ReceiptOwner,
        call_id: &str,
        outcome: &FanoutTaskOutcome,
    ) -> HermesResult<bool> {
        validate_card_id(call_id)?;
        let key = fanout_key(owner, call_id);
        let mut records = self.records_lock();
        let _store_lock = if let Some(home) = self.home.as_deref() {
            let directory = fanout_cards_dir(home);
            ensure_card_directory(&directory)?;
            if read_card(home, &key)?.is_none() {
                return Err(HermesError::NotFound(format!(
                    "fan-out call {call_id} was not accepted"
                )));
            }
            let store_lock = acquire_card_lock(&directory, STORE_LOCK_KEY)?;
            self.refresh_records(&mut records)?;
            Some(store_lock)
        } else {
            None
        };
        let Some(record) = records.get_mut(&key) else {
            return Err(HermesError::NotFound(format!(
                "fan-out call {call_id} was not accepted"
            )));
        };
        if record.owner != owner_digest(owner) {
            return Err(HermesError::Conflict(
                "fan-out call belongs to another owner".to_owned(),
            ));
        }
        let Some(identity) = record
            .task_identities
            .iter()
            .find(|task| task.task_index == outcome.task_index)
            .cloned()
        else {
            return Err(HermesError::Validation(
                "fan-out settlement has an index outside its manifest".to_owned(),
            ));
        };
        if record.outcomes.contains_key(&outcome.task_index) {
            return Ok(false);
        }
        let outcome = canonical_outcome(&identity, outcome);
        let _ = record.outcomes.insert(outcome.task_index, outcome);
        let _ = record.running.remove(&identity.task_index);
        record.updated_at = epoch_secs_now();
        if let Some(home) = self.home.as_deref() {
            write_card(home, &key, record, false)?;
        }
        Ok(true)
    }

    /// Persist a scheduler-produced complete call in manifest order.
    pub fn record_call(
        &self,
        owner: &ReceiptOwner,
        parent_session_id: &str,
        outcome: &FanoutCallOutcome,
    ) -> HermesResult<()> {
        let results = outcome.durable_results().ok_or_else(|| {
            HermesError::Conflict("partial fan-out results are not a durable outcome".to_owned())
        })?;
        self.accept(
            owner,
            &outcome.call_id,
            parent_session_id,
            &outcome.task_identities,
        )?;
        for result in results {
            let _ = self.settle(owner, &outcome.call_id, result)?;
        }
        Ok(())
    }

    /// Read whole or ongoing cards for a trusted compression lineage.
    ///
    /// The lineage IDs are evidence supplied by the caller's session store, not
    /// untrusted request parameters. Missing settled work must still be marked
    /// running, otherwise the entire card is withheld as truncated.
    pub fn cards_for_lineage<I, S>(
        &self,
        owner: &ReceiptOwner,
        trusted_session_ids: I,
    ) -> HermesResult<Vec<FanoutDispatchCard>>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let trusted: BTreeSet<String> = trusted_session_ids
            .into_iter()
            .map(|id| safe_parent_id(id.as_ref()))
            .collect();
        let records = self.snapshot_records()?;
        let owner = owner_digest(owner);
        let mut cards = Vec::new();
        for record in records.into_values() {
            if record.owner == owner
                && trusted.contains(&record.parent_session_id)
                && let Some(card) = whole_card(record)
            {
                cards.push(card);
            }
        }
        cards.sort_by(|left, right| left.call_id.cmp(&right.call_id));
        Ok(cards)
    }

    /// Number of cards currently cached in memory.
    #[must_use]
    pub fn len(&self) -> usize {
        self.records_lock().len()
    }

    /// Whether no cards are currently cached in memory.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Replace the cache with the current persisted cards.
    ///
    /// Every persisted accept and settle reconciles again while holding the
    /// shared store lock, so quota and capacity decisions include writes and
    /// settlements from other processes. Pruning keeps at most
    /// [`MAX_STORED_CARDS`] files, making disk authoritative for both eviction
    /// and the corresponding in-memory keys.
    fn refresh_records(
        &self,
        records: &mut BTreeMap<String, StoredFanoutCall>,
    ) -> HermesResult<()> {
        let Some(home) = self.home.as_deref() else {
            return Ok(());
        };
        records.clear();
        let directory = fanout_cards_dir(home);
        ensure_card_directory(&directory)?;
        let (paths, truncated) =
            bounded_card_paths(&directory, MAX_STORED_CARDS.saturating_add(1))?;
        if truncated || paths.len() > MAX_STORED_CARDS {
            return Err(HermesError::Validation(
                "fan-out card directory cannot be pruned to its card bound".to_owned(),
            ));
        }
        for path in paths {
            let Some(key) = path.file_stem().and_then(|value| value.to_str()) else {
                return Err(HermesError::Validation(
                    "fan-out card filename is not valid UTF-8".to_owned(),
                ));
            };
            if let Some(record) = read_card(home, key)? {
                let _ = records.insert(key.to_owned(), record);
            }
        }
        Ok(())
    }

    fn snapshot_records(&self) -> HermesResult<BTreeMap<String, StoredFanoutCall>> {
        let mut records = self.records_lock().clone();
        let Some(home) = self.home.as_deref() else {
            return Ok(records);
        };
        let directory = fanout_cards_dir(home);
        let (paths, truncated) = bounded_card_paths(&directory, MAX_FANOUT_RECORD_FILES)?;
        if truncated {
            return Err(HermesError::Validation(
                "fan-out card directory exceeds its read bound".to_owned(),
            ));
        }
        for path in paths {
            let Some(key) = path.file_stem().and_then(|value| value.to_str()) else {
                return Err(HermesError::Validation(
                    "fan-out card filename is not valid UTF-8".to_owned(),
                ));
            };
            if let Some(record) = read_card(home, key)? {
                let _ = records.insert(key.to_owned(), record);
            }
        }
        Ok(records)
    }

    fn records_lock(&self) -> MutexGuard<'_, BTreeMap<String, StoredFanoutCall>> {
        self.records
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Recover a terminal unit without assigning an unindexed entry to task zero.
#[must_use]
pub fn recover_fanout_unit(
    identities: &[FanoutTaskIdentity],
    entries: &[RecoveredFanoutEntry],
) -> Vec<FanoutTaskOutcome> {
    let mut recovered = BTreeMap::new();
    for entry in entries {
        let Some(index) = entry.task_index else {
            continue;
        };
        let Some(identity) = identities.iter().find(|task| task.task_index == index) else {
            continue;
        };
        if recovered.contains_key(&index) {
            continue;
        }
        let _ = recovered.insert(
            index,
            FanoutTaskOutcome {
                task_index: index,
                child_id: identity.child_id.clone(),
                key: identity.key.clone(),
                group: identity.group.clone(),
                status: entry.status,
                summary: entry.summary.clone(),
                error: entry.error.clone(),
                spend_micros: entry.spend_micros,
                not_started: entry.not_started,
                cancel_requested_by: None,
                waiting_on_resume: false,
            },
        );
    }
    for identity in identities {
        recovered.entry(identity.task_index).or_insert_with(|| {
            FanoutTaskOutcome::never_started(
                identity,
                FanoutTaskStatus::Unknown,
                "its result entry was unreadable or had no valid task_index",
            )
        });
    }
    recovered.into_values().collect()
}

fn validate_acceptance(
    owner: &ReceiptOwner,
    call_id: &str,
    tasks: &[FanoutTaskIdentity],
) -> HermesResult<()> {
    if owner.is_empty() {
        return Err(HermesError::Validation(
            "fan-out owner must not be empty".to_owned(),
        ));
    }
    validate_card_id(call_id)?;
    if tasks.is_empty() || tasks.len() > MAX_FANOUT_TASKS {
        return Err(HermesError::Validation(format!(
            "fan-out card requires 1..={MAX_FANOUT_TASKS} task identities"
        )));
    }
    let mut indexes = BTreeSet::new();
    let mut keys = BTreeSet::new();
    for task in tasks {
        if !indexes.insert(task.task_index) {
            return Err(HermesError::Validation(
                "fan-out card task indexes must be unique".to_owned(),
            ));
        }
        if let Some(key) = task.key.as_ref()
            && !keys.insert(key)
        {
            return Err(HermesError::Validation(
                "fan-out card task keys must be unique".to_owned(),
            ));
        }
    }
    Ok(())
}

/// Validate a call ID exactly as supplied, rejecting untrimmed padding.
///
/// The card key and the stored `call_id` must name the same string. Accepting a
/// padded ID after validating its trimmed form would store one value while
/// later lookups use another, so a padded ID is rejected rather than normalized.
fn validate_card_id(call_id: &str) -> HermesResult<()> {
    if call_id.is_empty()
        || call_id.len() > MAX_FANOUT_IDENTIFIER_BYTES
        || call_id.trim() != call_id
        || call_id.chars().any(char::is_control)
    {
        return Err(HermesError::Validation(
            "fan-out call ID is empty, oversized, whitespace-padded, or contains controls"
                .to_owned(),
        ));
    }
    Ok(())
}

/// Reject a new card when one owner already holds its ongoing-card quota.
///
/// Ongoing cards cannot be evicted, so without this bound one owner could fill
/// the global store with unsettled calls and starve every other owner. Settled
/// cards remain evictable and are deliberately not counted.
fn enforce_owner_ongoing_quota(
    records: &BTreeMap<String, StoredFanoutCall>,
    owner: &ReceiptOwner,
) -> HermesResult<()> {
    let owner = owner_digest(owner);
    let ongoing = records
        .values()
        .filter(|record| record.owner == owner && !record.running.is_empty())
        .count();
    if ongoing >= MAX_CARDS_PER_OWNER {
        return Err(HermesError::Validation(format!(
            "fan-out owner has reached its {MAX_CARDS_PER_OWNER}-card ongoing quota"
        )));
    }
    Ok(())
}

fn canonical_outcome(
    identity: &FanoutTaskIdentity,
    outcome: &FanoutTaskOutcome,
) -> FanoutTaskOutcome {
    FanoutTaskOutcome {
        task_index: outcome.task_index,
        child_id: identity.child_id.clone(),
        key: identity.key.clone(),
        group: identity.group.clone(),
        status: outcome.status,
        summary: outcome.summary.as_deref().map(redacted_text),
        error: outcome.error.as_deref().map(redacted_text),
        spend_micros: outcome.spend_micros,
        not_started: outcome.not_started,
        cancel_requested_by: outcome.cancel_requested_by,
        waiting_on_resume: outcome.waiting_on_resume,
    }
}

fn sanitize_identity(identity: &FanoutTaskIdentity) -> FanoutTaskIdentity {
    let mut identity = identity.clone();
    identity.goal = redacted_text(&identity.goal)
        .chars()
        .take(MAX_STORED_GOAL_CHARS)
        .collect();
    identity
}

fn redacted_text(text: &str) -> String {
    Redactor::redact_file_content(text, None)
        .chars()
        .take(MAX_FANOUT_TEXT_CHARS)
        .collect()
}

fn safe_parent_id(value: &str) -> String {
    Redactor::redact_file_content(value.trim(), None)
        .chars()
        .take(MAX_PARENT_ID_BYTES)
        .map(|character| {
            if character.is_control() {
                '_'
            } else {
                character
            }
        })
        .collect()
}

fn whole_card(record: StoredFanoutCall) -> Option<FanoutDispatchCard> {
    let expected: BTreeSet<usize> = record
        .task_identities
        .iter()
        .map(|task| task.task_index)
        .collect();
    let settled: BTreeSet<usize> = record.outcomes.keys().copied().collect();
    let missing: BTreeSet<usize> = expected.difference(&settled).copied().collect();
    if !missing.is_empty() && !missing.is_subset(&record.running) {
        return None;
    }
    let durable_outcome = missing
        .is_empty()
        .then(|| record.outcomes.values().cloned().collect::<Vec<_>>());
    Some(FanoutDispatchCard {
        call_id: record.call_id,
        parent_session_id: record.parent_session_id,
        task_identities: record.task_identities,
        settled: record.outcomes.into_values().collect(),
        durable_outcome,
    })
}

fn fanout_key(owner: &ReceiptOwner, call_id: &str) -> String {
    let owner = owner_digest(owner);
    let owner_len = owner.len();
    let call_len = call_id.len();
    let canonical = format!("{owner_len}:{owner}:{call_len}:{call_id}");
    Redactor::sha256_hex(canonical.as_bytes())
        .chars()
        .take(32)
        .collect()
}

fn owner_digest(owner: &ReceiptOwner) -> String {
    let digest = Redactor::sha256_hex(owner.as_str().as_bytes());
    format!("sha256:v1:{digest}")
}

fn fanout_cards_dir(home: &Path) -> PathBuf {
    home.join("delegation").join("fanout_outcomes")
}

fn card_path(home: &Path, key: &str) -> PathBuf {
    fanout_cards_dir(home).join(format!("{key}.json"))
}

fn read_card(home: &Path, key: &str) -> HermesResult<Option<StoredFanoutCall>> {
    let path = card_path(home, key);
    let Some((file, metadata)) = open_regular_nofollow(&path, "fan-out card", false)? else {
        return Ok(None);
    };
    if metadata.len() > MAX_FANOUT_RECORD_BYTES {
        return Err(HermesError::Validation(
            "fan-out card exceeds its byte bound".to_owned(),
        ));
    }
    let mut bytes = Vec::new();
    file.take(MAX_FANOUT_RECORD_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_FANOUT_RECORD_BYTES {
        return Err(HermesError::Validation(
            "fan-out card exceeds its byte bound".to_owned(),
        ));
    }
    let record: StoredFanoutCall = serde_json::from_slice(&bytes)?;
    if record.schema_version != SCHEMA_VERSION {
        return Err(HermesError::Validation(
            "fan-out card schema version is unsupported".to_owned(),
        ));
    }
    Ok(Some(record))
}

fn write_card(
    home: &Path,
    key: &str,
    record: &StoredFanoutCall,
    create_only: bool,
) -> HermesResult<()> {
    let directory = fanout_cards_dir(home);
    ensure_card_directory(&directory)?;
    let bytes = serde_json::to_vec(record)?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_FANOUT_RECORD_BYTES {
        return Err(HermesError::Validation(
            "fan-out card exceeds its byte bound".to_owned(),
        ));
    }
    if create_only && card_path(home, key).exists() {
        return Err(HermesError::Conflict(
            "fan-out call ID has already been accepted".to_owned(),
        ));
    }
    let stage_id = uuid::Uuid::new_v4();
    let temporary = directory.join(format!(".{key}.{stage_id}.tmp"));
    let mut guard = TemporaryCard(temporary.clone());
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temporary)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    drop(file);
    fs::rename(&temporary, card_path(home, key))?;
    guard.0.clear();
    sync_card_directory(&directory)
}

#[derive(Debug)]
struct TemporaryCard(PathBuf);

impl Drop for TemporaryCard {
    fn drop(&mut self) {
        if !self.0.as_os_str().is_empty() {
            let _ = fs::remove_file(&self.0);
        }
    }
}

fn ensure_card_directory(directory: &Path) -> HermesResult<()> {
    ensure_private_dir(directory)?;
    let metadata = fs::symlink_metadata(directory)?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(HermesError::Security(format!(
            "refusing unsafe fan-out card directory: {}",
            directory.display()
        )));
    }
    Ok(())
}

/// Acquire the fixed bucket lock covering `key`.
///
/// A per-key lock file would leave one inode behind for every accepted,
/// settled, or merely probed call ID. Hashing into a fixed bucket pool bounds
/// the directory at [`CARD_LOCK_BUCKETS`] lock files regardless of call count.
fn acquire_card_lock(directory: &Path, key: &str) -> HermesResult<fs::File> {
    let bucket = card_lock_bucket(key);
    let path = directory.join(format!(".bucket_{bucket:02x}.lock"));
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path)?;
    let named = fs::symlink_metadata(&path)?;
    if named.file_type().is_symlink() || !named.is_file() || !file.metadata()?.is_file() {
        return Err(HermesError::Security(
            "fan-out card lock is not a regular file".to_owned(),
        ));
    }
    file.lock()?;
    if !path_names_opened_file(&path, &file)? {
        return Err(HermesError::Conflict(
            "fan-out card lock changed while it was acquired".to_owned(),
        ));
    }
    Ok(file)
}

/// Deterministic FNV-1a bucket for one scheduler-generated card key.
fn card_lock_bucket(key: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in key.bytes() {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3_u64);
    }
    hash % CARD_LOCK_BUCKETS
}

fn path_names_opened_file(path: &Path, file: &fs::File) -> HermesResult<bool> {
    let named = fs::symlink_metadata(path)?;
    let opened = file.metadata()?;
    if named.file_type().is_symlink() || !named.is_file() || !opened.is_file() {
        return Ok(false);
    }
    #[cfg(unix)]
    let same_file = {
        use std::os::unix::fs::MetadataExt;
        (named.dev(), named.ino()) == (opened.dev(), opened.ino())
    };
    #[cfg(not(unix))]
    let same_file = {
        let _ = opened;
        true
    };
    Ok(same_file)
}

fn make_card_room(
    home: Option<&Path>,
    records: &mut BTreeMap<String, StoredFanoutCall>,
) -> HermesResult<()> {
    while records.len() >= MAX_STORED_CARDS {
        evict_oldest_card(home, records)?;
    }
    Ok(())
}

fn make_memory_card_room(records: &mut BTreeMap<String, StoredFanoutCall>) -> HermesResult<()> {
    make_card_room(None, records)
}

fn evict_oldest_card(
    home: Option<&Path>,
    records: &mut BTreeMap<String, StoredFanoutCall>,
) -> HermesResult<()> {
    let oldest = records
        .iter()
        .filter(|(_, record)| record.running.is_empty())
        .min_by_key(|(_, record)| record.updated_at)
        .map(|(key, _)| key.clone())
        .ok_or_else(|| {
            HermesError::Validation("fan-out card store is full of ongoing calls".to_owned())
        })?;
    let _ = records.remove(&oldest);
    if let Some(home) = home {
        unlink_card_file(home, &oldest)?;
    }
    Ok(())
}

/// Unlink one card file under the confined card directory.
///
/// This is the same safe confined check the dispatch receipts use: the card
/// directory must still be a real directory, the key is scheduler-generated so
/// the joined path cannot escape it, and an already vanished file is as good as
/// unlinked.
fn unlink_card_file(home: &Path, key: &str) -> HermesResult<()> {
    let directory = fanout_cards_dir(home);
    let metadata = fs::symlink_metadata(&directory)?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(HermesError::Security(format!(
            "refusing unsafe fan-out card directory: {}",
            directory.display()
        )));
    }
    match fs::remove_file(card_path(home, key)) {
        Ok(()) => sync_card_directory(&directory),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// Keep the durable card directory within `limit` `.json` files.
///
/// Oldest settled cards are unlinked first, mirroring the in-memory eviction in
/// [`evict_oldest_card`], so a restarted process cannot grow the directory
/// without bound and `snapshot_records` cannot permanently fail at its read
/// bound. A directory that cannot be brought under the bound fails closed
/// instead of discarding proof that ongoing calls may exist.
fn enforce_card_directory_bound(directory: &Path) -> HermesResult<()> {
    let (paths, truncated) = bounded_card_paths(directory, MAX_STORED_CARDS)?;
    if truncated || paths.len() >= MAX_STORED_CARDS {
        return Err(HermesError::Validation(
            "fan-out card directory is at its card bound; retry after pruning".to_owned(),
        ));
    }
    Ok(())
}

/// Scan the card directory within its read bound, pruning oldest settled cards
/// when the `limit` is exceeded.
///
/// Returns the `.json` paths plus whether the directory is still provably over
/// its read bound. A truncated scan prunes once and re-scans, so a store that
/// only slightly overflowed heals inside one call.
fn bounded_card_paths(directory: &Path, limit: usize) -> HermesResult<(Vec<PathBuf>, bool)> {
    let (paths, truncated) = scan_card_paths(directory, MAX_FANOUT_RECORD_FILES)?;
    if paths.len() < limit && !truncated {
        return Ok((paths, false));
    }
    unlink_oldest_settled_cards(&paths, limit, truncated);
    scan_card_paths(directory, MAX_FANOUT_RECORD_FILES)
}

/// Bounded scan of the card directory's `.json` entries.
///
/// `truncated` reports that the bound stopped the scan, so at least one more
/// `.json` entry exists beyond the returned paths.
fn scan_card_paths(directory: &Path, bound: usize) -> HermesResult<(Vec<PathBuf>, bool)> {
    let entries = match fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok((Vec::new(), false));
        }
        Err(error) => return Err(error.into()),
    };
    let mut paths = Vec::new();
    for entry in entries {
        let path = entry?.path();
        if path.extension().and_then(|value| value.to_str()) != Some("json") {
            continue;
        }
        if paths.len() >= bound {
            return Ok((paths, true));
        }
        paths.push(path);
    }
    Ok((paths, false))
}

/// Unlink the oldest settled card files until the directory fits `limit`.
///
/// Only settled cards are evicted; ongoing calls, unreadable files, and planted
/// entries are never removed. A truncated scan saw fewer files than exist, so
/// one removal is reserved for the unseen remainder to guarantee progress.
fn unlink_oldest_settled_cards(paths: &[PathBuf], limit: usize, truncated: bool) {
    let mut evictable = Vec::new();
    for path in paths {
        if let Some(record) = read_card_lenient(path)
            && record.running.is_empty()
        {
            evictable.push((record.updated_at, path.clone()));
        }
    }
    evictable.sort_by(|left, right| left.0.cmp(&right.0).then_with(|| left.1.cmp(&right.1)));
    let mut remaining = paths.len().saturating_add(usize::from(truncated));
    for (_, path) in evictable {
        if remaining < limit {
            break;
        }
        if fs::remove_file(path).is_ok() {
            remaining = remaining.saturating_sub(1);
        }
    }
}

/// Best-effort bounded read used by capacity pruning; a planted symlink,
/// oversized file, or unsupported schema version is skipped rather than
/// followed or evicted.
fn read_card_lenient(path: &Path) -> Option<StoredFanoutCall> {
    let (file, metadata) = open_regular_nofollow(path, "fan-out card", false).ok()??;
    if metadata.len() > MAX_FANOUT_RECORD_BYTES {
        return None;
    }
    let mut bytes = Vec::new();
    file.take(MAX_FANOUT_RECORD_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .ok()?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_FANOUT_RECORD_BYTES {
        return None;
    }
    let record: StoredFanoutCall = serde_json::from_slice(&bytes).ok()?;
    (record.schema_version == SCHEMA_VERSION).then_some(record)
}

fn sync_card_directory(directory: &Path) -> HermesResult<()> {
    #[cfg(unix)]
    {
        let directory = fs::File::open(directory)?;
        if let Err(error) = directory.sync_all()
            && !matches!(
                error.kind(),
                std::io::ErrorKind::InvalidInput | std::io::ErrorKind::Unsupported
            )
        {
            return Err(error.into());
        }
    }
    #[cfg(not(unix))]
    let _ = directory;
    Ok(())
}

fn epoch_secs_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
