//! Durable dispatch receipts and child-write fencing for delegated runs.
//!
//! A delegated run's reply can be lost after its children were admitted: a
//! crash or restart before the result persisted, or a caller retrying the same
//! call. Resending that call must not start a second run. The request identity
//! is the id the caller already has for the call; nothing is ever deduplicated
//! by goal, so a new call with an identical goal has a new id and runs.
//!
//! One durable record per request binds the id to its owner, a digest of the
//! spawn payload and, once admitted, the original receipt. Only digests of the
//! id and payload are stored. On a resend:
//!
//! * same owner and payload: the original receipt returns, marked replayed;
//! * another payload: refused, and the receipt is not shown;
//! * another owner: its own key space, so a fork or another conversation never
//!   replays this run;
//! * the original is still being admitted: refused, since this process cannot
//!   wait on a claim it already observed;
//! * the original's admission never settled: refused as unconfirmed, naming the
//!   delegation when it was known, because its children may be running.
//!
//! Before an automatic resume, [`prepare_auto_resume`] reconciles the saved
//! transcript against [`EffectFence`]: every mutating call with no result that
//! no readback proved absent is fenced, an identical repeat is refused with a
//! `blocked` receipt, and a policy that refuses uncertainty blocks the resume
//! instead of asking the child to continue.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hermes_core::{
    EffectFence, FenceStatus, FencedOperation, HermesError, HermesResult, MAX_EFFECT_FENCE_OPS,
    RecoveryMessage, SecretScope, fence_note,
};
use hermes_security::{Redactor, Sha256Writer};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Maximum serialized byte length of one spawn payload accepted for a digest.
pub const MAX_RECEIPT_PAYLOAD_BYTES: usize = 256 * 1024;

/// Maximum JSON nesting depth accepted for one spawn payload.
pub const MAX_RECEIPT_PAYLOAD_DEPTH: usize = 64;

/// Maximum number of receipt records retained in memory by one store.
pub const MAX_IN_MEMORY_RECEIPTS: usize = 1_024;

/// Maximum number of durable receipt files retained under one profile home.
pub const MAX_DURABLE_RECEIPTS: usize = 2_048;

/// Maximum number of durable receipt files inspected by one prune pass.
pub const MAX_DISPATCH_RECEIPT_FILES: usize = 2_048;

/// How long an admitted receipt stays readable before a prune may drop it.
pub const RECEIPT_RETENTION: Duration = Duration::from_hours(168);

/// Maximum number of characters of a child summary stored in a receipt.
pub const MAX_RECEIPT_SUMMARY_CHARS: usize = 4_000;

/// Maximum number of tool calls inspected while collecting held request ids.
pub const MAX_SCANNED_TOOL_CALLS: usize = 512;

const MAX_RECEIPT_FILE_BYTES: u64 = 1024 * 1024;
const MAX_OWNER_BYTES: usize = 512;
const MAX_REQUEST_ID_BYTES: usize = 1_024;
const MAX_DELEGATION_ID_BYTES: usize = 512;
const MAX_CHILD_SESSION_ID_BYTES: usize = 512;
const RECEIPT_KEY_BYTES: usize = 32;
const MAX_RESUME_NOTE_BYTES: usize = 4_096;
const MAX_FENCED_TOOL_BYTES: usize = 128;
const MAX_FENCED_OPERATION_BYTES: usize = 128;
const MAX_REFUSAL_TOOLS: usize = 8;
const OWNER_LITERAL_PREFIX: &str = "owner:v1:";
const OWNER_DIGEST_PREFIX: &str = "sha256:v1:";

/// Monotonic counter that keeps staged receipt names unique within a process.
static TEMP_RECEIPT_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Sentence a replayed receipt carries.
const REPLAY_NOTE: &str = "This exact request was already admitted; this is its original receipt and no new child was started. Results of a background run re-enter the conversation once, as their own message.";

/// Stable identity of the session family that owns a receipt.
///
/// A compressed session keeps the root of its lineage, so a resend after a
/// rotation still matches; a fork or another conversation is a distinct owner
/// with its own key space. The full identifier is retained; only the stored
/// identity is bounded, and an owner longer than the 512-byte limit is
/// represented by the SHA-256 digest of its complete untruncated value. Two
/// long owners that share a prefix therefore remain distinct identities.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ReceiptOwner(String);

impl ReceiptOwner {
    /// Construct an owner from a root or session identifier.
    #[must_use]
    pub fn new(value: &str) -> Self {
        Self(value.trim().to_owned())
    }

    /// Prefer the lineage root; fall back to the session itself when no root is
    /// known, so an isolated session still has a stable identity.
    #[must_use]
    pub fn for_session(session_id: &str, lineage_root: Option<&str>) -> Self {
        match lineage_root.map(str::trim).filter(|root| !root.is_empty()) {
            Some(root) => Self::new(root),
            None => Self::new(session_id),
        }
    }

    /// Borrow the complete, untruncated owner identifier.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Whether the owner carries no identifier.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Bounded storage identity; distinct complete owners never share one.
    fn identity(&self) -> String {
        owner_identity(&self.0)
    }
}

/// The bounded receipt a completed dispatch stores and replays.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DispatchReceipt {
    /// Child session the dispatch created.
    pub child_session_id: String,
    /// Whether the child completed successfully.
    pub ok: bool,
    /// Bounded, already-redacted summary of the child's result.
    pub summary: String,
    /// Whether this value is a replay of an earlier admission.
    #[serde(default)]
    pub replayed: bool,
}

impl DispatchReceipt {
    /// Build a receipt, bounding every stored field.
    ///
    /// `summary` must already be redacted; use [`Self::redacted`] when it came
    /// from a child and may contain secrets.
    #[must_use]
    pub fn new(child_session_id: &str, ok: bool, summary: &str) -> Self {
        Self {
            child_session_id: bounded_text(child_session_id, MAX_CHILD_SESSION_ID_BYTES),
            ok,
            summary: bounded_chars(summary, MAX_RECEIPT_SUMMARY_CHARS),
            replayed: false,
        }
    }

    /// Build a receipt after redacting the summary with an explicit secret
    /// scope, so no scoped value can reach durable storage or a replay.
    #[must_use]
    pub fn redacted(
        child_session_id: &str,
        ok: bool,
        summary: &str,
        secrets: Option<&SecretScope>,
    ) -> Self {
        Self::new(
            child_session_id,
            ok,
            &Redactor::redact_text(summary, secrets),
        )
    }

    /// Mark this value as a replay of the original admission.
    #[must_use]
    pub fn into_replay(mut self) -> Self {
        self.replayed = true;
        self
    }

    /// Note explaining a replay, when this value is one.
    #[must_use]
    pub fn replay_note(&self) -> Option<&'static str> {
        self.replayed.then_some(REPLAY_NOTE)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ReceiptState {
    Admitting,
    Admitted,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct StoredRecord {
    owner: String,
    payload: String,
    state: ReceiptState,
    #[serde(default)]
    pid: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    delegation_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    receipt: Option<DispatchReceipt>,
    #[serde(default)]
    at: u64,
}

impl StoredRecord {
    fn admitting(owner: &ReceiptOwner, payload: &str) -> Self {
        Self {
            owner: owner.identity(),
            payload: payload.to_owned(),
            state: ReceiptState::Admitting,
            pid: std::process::id(),
            delegation_id: None,
            receipt: None,
            at: epoch_secs_now(),
        }
    }
}

/// Result of claiming one request identity.
#[derive(Debug)]
pub enum ClaimOutcome<'a> {
    /// No request id was supplied: every call runs, as an internal caller did.
    Unclaimed,
    /// This caller holds the claim and must [`Admission::settle`] or release it.
    Held(Admission<'a>),
    /// The identical request was already admitted; this is its original receipt.
    Replayed(DispatchReceipt),
    /// The request is refused and nothing may start.
    Refused(String),
}

/// A held claim on one request identity.
///
/// Dropping it without settling leaves an unconfirmed admission in place, so a
/// resend is refused rather than starting a second run.
#[derive(Debug)]
pub struct Admission<'a> {
    store: &'a DispatchReceipts,
    key: String,
    record: StoredRecord,
    active: bool,
}

impl Admission<'_> {
    /// Remove this guard from the live set exactly once.
    fn deactivate(&mut self) {
        if self.active {
            self.active = false;
            self.store.deactivate(&self.key);
        }
    }

    /// Delegation recorded for this admission, when already known.
    #[must_use]
    pub fn delegation_id(&self) -> Option<&str> {
        self.record.delegation_id.as_deref()
    }

    /// Record the delegation id as soon as children may exist.
    ///
    /// # Errors
    ///
    /// Returns an error when the durable record cannot be rewritten.
    pub fn note_delegation(&mut self, delegation_id: &str) -> HermesResult<()> {
        let delegation_id = bounded_text(delegation_id.trim(), MAX_DELEGATION_ID_BYTES);
        if delegation_id.is_empty() {
            return Ok(());
        }
        self.record.delegation_id = Some(delegation_id);
        self.store.stash(&self.key, &self.record);
        self.store.persist_delegation(&self.key, &self.record)
    }

    /// Bind the original receipt to this claim and admit it.
    ///
    /// # Errors
    ///
    /// Returns an error when the durable record cannot be rewritten.
    pub fn settle(mut self, receipt: DispatchReceipt) -> HermesResult<()> {
        if self.record.delegation_id.is_none() && !receipt.child_session_id.is_empty() {
            self.record.delegation_id = Some(receipt.child_session_id.clone());
        }
        self.record.state = ReceiptState::Admitted;
        self.record.receipt = Some(receipt);
        self.record.at = epoch_secs_now();
        self.store.stash(&self.key, &self.record);
        let result = self.store.persist(&self.key, &self.record);
        self.deactivate();
        result
    }

    /// Release a claim whose admission demonstrably started nothing.
    ///
    /// # Errors
    ///
    /// Returns an error when the durable record cannot be removed.
    pub fn release(mut self) -> HermesResult<()> {
        self.store.forget(&self.key);
        let result = self.store.remove_file(&self.key);
        self.deactivate();
        result
    }
}

impl Drop for Admission<'_> {
    fn drop(&mut self) {
        // A guard that is dropped without settling or releasing must still
        // stop counting as live, but its durable claim stays unconfirmed.
        self.deactivate();
    }
}

/// Store of dispatch receipts, optionally durable under one profile home.
///
/// Every method takes `&self`, so one store can be shared by concurrent
/// dispatches; the record map is internally synchronized and no lock is held
/// across a spawn.
#[derive(Debug, Default)]
pub struct DispatchReceipts {
    home: Option<PathBuf>,
    records: Mutex<BTreeMap<String, StoredRecord>>,
    active_admissions: Mutex<BTreeSet<String>>,
}

impl DispatchReceipts {
    /// Create an in-memory store with no durable records.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a store whose records persist under
    /// `<home>/delegation/dispatch_receipts/`.
    #[must_use]
    pub fn with_home(home: impl Into<PathBuf>) -> Self {
        Self {
            home: Some(home.into()),
            ..Self::default()
        }
    }

    /// Claim one request identity before any child is built.
    ///
    /// # Errors
    ///
    /// Returns an error for an empty owner, an oversized identity or payload, or
    /// a durable record that cannot be read or written.
    pub fn claim(
        &self,
        owner: &ReceiptOwner,
        request_id: Option<&str>,
        payload: &Value,
    ) -> HermesResult<ClaimOutcome<'_>> {
        let Some(request_id) = request_id
            .map(str::trim)
            .filter(|request_id| !request_id.is_empty())
        else {
            return Ok(ClaimOutcome::Unclaimed);
        };
        if owner.is_empty() {
            return Err(HermesError::Validation(
                "dispatch receipt owner must not be empty".to_owned(),
            ));
        }
        if request_id.len() > MAX_REQUEST_ID_BYTES {
            return Err(HermesError::Validation(format!(
                "dispatch receipt request id exceeds the {MAX_REQUEST_ID_BYTES}-byte limit"
            )));
        }
        let key = receipt_key(owner, request_id);
        let payload = payload_digest(payload)?;
        let mut records = self.records_lock();
        if let Some(cached) = records.get(&key).cloned() {
            if cached.state == ReceiptState::Admitting
                && let Some(home) = self.home.as_deref()
            {
                // An unsettled record in this cache may have been settled or
                // released by another instance. Answer from the durable record
                // under the same key, never from a stale `Admitting` cache.
                match load_record(home, &key)? {
                    Some(existing) => {
                        let answer = answer_existing(&existing, owner, &payload);
                        let _ = insert_bounded(&mut records, key, existing, MAX_IN_MEMORY_RECEIPTS);
                        return Ok(answer);
                    }
                    None if self.admissions_active(&key) => {
                        return Ok(ClaimOutcome::Refused(
                            "an earlier admission of this exact request is still active in this process; no new child was started.".to_owned(),
                        ));
                    }
                    None => {
                        let _ = records.remove(&key);
                    }
                }
            } else {
                return Ok(answer_existing(&cached, owner, &payload));
            }
        }
        if let Some(home) = self.home.as_deref()
            && let Some(existing) = load_record(home, &key)?
        {
            let answer = answer_existing(&existing, owner, &payload);
            let _ = insert_bounded(&mut records, key, existing, MAX_IN_MEMORY_RECEIPTS);
            return Ok(answer);
        }
        // Reserve a cache slot before creating the durable record: the oldest
        // settled receipt is evicted, while a store full of unsettled claims
        // refuses the new claim instead of growing without bound.
        if !make_room(&mut records, MAX_IN_MEMORY_RECEIPTS) {
            return Ok(ClaimOutcome::Refused(
                "the dispatch receipt store is full of unsettled claims; retry after one settles or is reclaimed.".to_owned(),
            ));
        }
        let record = StoredRecord::admitting(owner, &payload);
        if let Some(home) = self.home.as_deref()
            && !create_record(home, &key, &record)?
        {
            // Another process claimed the identity between the load and the
            // create. Answer from whatever it wrote; never start a second run.
            return Ok(match load_record(home, &key)? {
                Some(existing) => {
                    let answer = answer_existing(&existing, owner, &payload);
                    let _ = insert_bounded(&mut records, key, existing, MAX_IN_MEMORY_RECEIPTS);
                    answer
                }
                None => ClaimOutcome::Refused(
                    "another admission of this request is being claimed; retry later.".to_owned(),
                ),
            });
        }
        records.insert(key.clone(), record.clone());
        self.activate(&key);
        drop(records);
        Ok(ClaimOutcome::Held(Admission {
            store: self,
            key,
            record,
            active: true,
        }))
    }

    /// Drop a stale claim that provably started nothing.
    ///
    /// A claim that recorded a delegation id may have children running and is
    /// never reclaimed. A claim whose [`Admission`] guard is still alive in this
    /// process is never reclaimed either. The final read-check-unlink holds the
    /// same per-key lock as a settlement write, so a settled record can never be
    /// unlinked by another process; a caller must only ask once it knows the
    /// earlier attempt never dispatched anything.
    ///
    /// # Errors
    ///
    /// Returns an error when the durable record cannot be removed.
    pub fn reclaim_stale_claim(
        &self,
        owner: &ReceiptOwner,
        request_id: &str,
    ) -> HermesResult<bool> {
        let request_id = request_id.trim();
        if owner.is_empty() || request_id.is_empty() {
            return Ok(false);
        }
        let key = receipt_key(owner, request_id);
        let identity = owner.identity();
        let mut records = self.records_lock();
        if self.admissions_active(&key) {
            return Ok(false);
        }
        if !records.contains_key(&key)
            && let Some(home) = self.home.as_deref()
            && let Some(existing) = load_record(home, &key)?
        {
            let _ = insert_bounded(&mut records, key.clone(), existing, MAX_IN_MEMORY_RECEIPTS);
        }
        let Some(existing) = records.get(&key).cloned() else {
            return Ok(false);
        };
        if !is_reclaimable(&existing, &identity) {
            return Ok(false);
        }
        let Some(home) = self.home.as_deref() else {
            let _ = records.remove(&key);
            return Ok(true);
        };
        // Re-read and unlink under one per-key lock. A concurrent settle writes
        // through the same lock, so it either lands before this check (and the
        // claim is kept) or after the stale record is gone.
        let _lock = acquire_receipt_lock(home, &key)?;
        let Some(durable) = load_record(home, &key)? else {
            let _ = records.remove(&key);
            return Ok(false);
        };
        if !is_reclaimable(&durable, &identity) {
            let _ = insert_bounded(&mut records, key, durable, MAX_IN_MEMORY_RECEIPTS);
            return Ok(false);
        }
        let _ = records.remove(&key);
        remove_record(home, &key)?;
        Ok(true)
    }

    /// Request ids already holding a receipt for `owner`.
    ///
    /// Only calls whose function name equals `call_name` are considered. The
    /// returned ids extend the emission-time uniqueness window, so a fresh call
    /// is renamed away from a request whose original left the visible history.
    #[must_use]
    pub fn held_request_ids(
        &self,
        owner: &ReceiptOwner,
        tool_calls: &[Value],
        call_name: &str,
    ) -> BTreeSet<String> {
        let mut held = BTreeSet::new();
        if owner.is_empty() || call_name.is_empty() {
            return held;
        }
        let records = self.records_lock();
        let directory = self.home.as_deref().map(receipts_dir);
        for call in tool_calls.iter().take(MAX_SCANNED_TOOL_CALLS) {
            if tool_call_name(call) != Some(call_name) {
                continue;
            }
            let Some(request_id) = tool_call_id(call) else {
                continue;
            };
            if request_id.is_empty() || request_id.len() > MAX_REQUEST_ID_BYTES {
                continue;
            }
            let key = receipt_key(owner, request_id);
            let in_memory = records.contains_key(&key);
            let on_disk = directory
                .as_deref()
                .is_some_and(|directory| directory.join(format!("{key}.json")).is_file());
            if in_memory || on_disk {
                held.insert(request_id.to_owned());
            }
        }
        held
    }

    /// Number of receipt records currently cached in memory.
    #[must_use]
    pub fn len(&self) -> usize {
        self.records_lock().len()
    }

    /// Whether no receipt record is cached in memory.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Drop settled records older than [`RECEIPT_RETENTION`], returning how
    /// many were removed. Unsettled claims are never aged out, because their
    /// children may still exist. Pruning is bounded and best effort.
    pub fn prune(&self, now_epoch_secs: u64) -> usize {
        let cutoff = now_epoch_secs.saturating_sub(RECEIPT_RETENTION.as_secs());
        let mut removed = 0;
        {
            let mut records = self.records_lock();
            let before = records.len();
            // An unsettled claim may still have a running child: only a
            // settled receipt may age out of either retention window.
            records
                .retain(|_, record| record.state != ReceiptState::Admitted || record.at >= cutoff);
            removed += before.saturating_sub(records.len());
        }
        let Some(home) = self.home.as_deref() else {
            return removed;
        };
        let directory = receipts_dir(home);
        if !is_real_directory(&directory) {
            return removed;
        }
        let Ok(entries) = fs::read_dir(&directory) else {
            return removed;
        };
        for entry in entries.flatten().take(MAX_DISPATCH_RECEIPT_FILES) {
            let path = entry.path();
            if path.extension().and_then(|extension| extension.to_str()) != Some("json") {
                continue;
            }
            let Some(record) = read_record_lenient(&path) else {
                continue;
            };
            if record.state == ReceiptState::Admitted
                && record.at < cutoff
                && fs::remove_file(&path).is_ok()
            {
                removed = removed.saturating_add(1);
            }
        }
        removed
    }

    fn records_lock(&self) -> MutexGuard<'_, BTreeMap<String, StoredRecord>> {
        self.records
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn active_admissions_lock(&self) -> MutexGuard<'_, BTreeSet<String>> {
        self.active_admissions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn activate(&self, key: &str) {
        let _ = self.active_admissions_lock().insert(key.to_owned());
    }

    fn deactivate(&self, key: &str) {
        let _ = self.active_admissions_lock().remove(key);
    }

    fn admissions_active(&self, key: &str) -> bool {
        self.active_admissions_lock().contains(key)
    }

    fn stash(&self, key: &str, record: &StoredRecord) {
        let mut records = self.records_lock();
        let _ = insert_bounded(
            &mut records,
            key.to_owned(),
            record.clone(),
            MAX_IN_MEMORY_RECEIPTS,
        );
    }

    fn forget(&self, key: &str) {
        let _ = self.records_lock().remove(key);
    }

    fn persist(&self, key: &str, record: &StoredRecord) -> HermesResult<()> {
        match self.home.as_deref() {
            Some(home) => write_record(home, key, record),
            None => Ok(()),
        }
    }

    fn persist_delegation(&self, key: &str, record: &StoredRecord) -> HermesResult<()> {
        match self.home.as_deref() {
            Some(home) => update_delegation_locked(home, key, record),
            None => Ok(()),
        }
    }

    fn remove_file(&self, key: &str) -> HermesResult<()> {
        match self.home.as_deref() {
            Some(home) => remove_record(home, key),
            None => Ok(()),
        }
    }
}

/// Policy applied when an automatic resume finds fenced writes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum AutoResumePolicy {
    /// Resume with the fence armed: identical repeats are refused, reads run.
    #[default]
    FenceAndContinue,
    /// Refuse the automatic resume until a readback or approval lifts the fence.
    RefuseWhenFenced,
}

/// One fenced operation, reduced to its redacted identity for a receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FencedSummary {
    /// Occurrence-scoped operation identity.
    pub operation: String,
    /// Underlying tool name.
    pub tool: String,
    /// Lifecycle status that keeps the fence armed.
    pub status: String,
}

/// Outcome of preparing an automatic resume.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutoResumeVerdict {
    /// Whether the caller may resume automatically.
    pub resume: bool,
    /// Sentence to append to the resume message (empty when nothing is fenced).
    pub fence_note: String,
    /// Fenced operations in deterministic operation order.
    pub fenced: Vec<FencedSummary>,
    /// Why the resume was refused, when `resume` is false.
    pub refusal: Option<String>,
}

impl AutoResumeVerdict {
    /// Whether any uncertain write is fenced.
    #[must_use]
    pub fn is_fenced(&self) -> bool {
        !self.fenced.is_empty()
    }

    /// Deterministic, bounded receipt of this decision.
    #[must_use]
    pub fn receipt(&self) -> AutoResumeReceipt {
        AutoResumeReceipt {
            resume: self.resume,
            fenced: self.fenced.clone(),
            refusal: self.refusal.clone(),
        }
    }
}

/// Deterministic record of one automatic-resume decision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoResumeReceipt {
    /// Whether the resume was allowed.
    pub resume: bool,
    /// Fenced operations, sorted by identity.
    pub fenced: Vec<FencedSummary>,
    /// Refusal text, when the resume was blocked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal: Option<String>,
}

/// Reconcile a child's uncertain writes before an automatic resume.
///
/// Every mutating call with no result that the readback cannot prove absent is
/// fenced on `session_id`; an identical repeat then receives a `blocked`
/// receipt from [`EffectFence::refusal`]. The verdict is derived from the
/// post-merge durable fence record, so an operation another instance merged
/// during reconciliation also blocks the resume. `policy` decides whether the
/// resume continues with the fence armed or is refused outright.
///
/// # Errors
///
/// Returns an error when the fence record cannot be read or written, or when
/// the history exceeds its bounded window.
pub fn prepare_auto_resume<F>(
    fence: &mut EffectFence,
    policy: AutoResumePolicy,
    child_id: &str,
    owner: &str,
    session_id: &str,
    history: &[RecoveryMessage],
    readback: F,
) -> HermesResult<AutoResumeVerdict>
where
    F: FnMut(&str, &Map<String, Value>) -> FenceStatus,
{
    let fenced = fence.reconcile(child_id, owner, session_id, history, readback)?;
    let summary = summarize_fenced(&fenced);
    if summary.is_empty() {
        return Ok(AutoResumeVerdict {
            resume: true,
            fence_note: String::new(),
            fenced: Vec::new(),
            refusal: None,
        });
    }
    match policy {
        AutoResumePolicy::FenceAndContinue => Ok(AutoResumeVerdict {
            resume: true,
            fence_note: bounded_text(&fence_note(&fenced), MAX_RESUME_NOTE_BYTES),
            fenced: summary,
            refusal: None,
        }),
        AutoResumePolicy::RefuseWhenFenced => Ok(AutoResumeVerdict {
            resume: false,
            fence_note: String::new(),
            refusal: Some(refusal_reason(&summary)),
            fenced: summary,
        }),
    }
}

fn summarize_fenced(fenced: &[FencedOperation]) -> Vec<FencedSummary> {
    fenced
        .iter()
        .take(MAX_EFFECT_FENCE_OPS)
        .map(|operation| FencedSummary {
            operation: bounded_text(&operation.operation, MAX_FENCED_OPERATION_BYTES),
            tool: bounded_text(&operation.tool, MAX_FENCED_TOOL_BYTES),
            status: operation.status.as_str().to_owned(),
        })
        .collect()
}

fn refusal_reason(fenced: &[FencedSummary]) -> String {
    let names = fenced
        .iter()
        .take(MAX_REFUSAL_TOOLS)
        .map(|entry| entry.tool.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    let hidden = fenced
        .len()
        .saturating_sub(fenced.len().min(MAX_REFUSAL_TOOLS));
    let extra = if hidden == 0 {
        String::new()
    } else {
        format!(", and {hidden} more")
    };
    bounded_text(
        &format!(
            "automatic resume refused: {} uncertain write(s) may already have taken effect and no readback proved them absent ({names}{extra}). Verify each effect with a read or approve it before resuming.",
            fenced.len()
        ),
        MAX_RESUME_NOTE_BYTES,
    )
}

fn answer_existing<'a>(
    record: &StoredRecord,
    owner: &ReceiptOwner,
    payload: &str,
) -> ClaimOutcome<'a> {
    let identity = owner.identity();
    if record.owner != identity {
        return ClaimOutcome::Refused(
            "this request id belongs to another conversation.".to_owned(),
        );
    }
    if record.payload != payload {
        return ClaimOutcome::Refused(
            "this request id was already used with different arguments.".to_owned(),
        );
    }
    match record.state {
        ReceiptState::Admitted => match record.receipt.clone() {
            Some(receipt) => ClaimOutcome::Replayed(receipt.into_replay()),
            None => ClaimOutcome::Refused(
                "this request id was admitted without a readable receipt.".to_owned(),
            ),
        },
        ReceiptState::Admitting => {
            if record.pid == std::process::id() {
                return ClaimOutcome::Refused(
                    "an earlier admission of this exact request has not settled in this process; no new child was started. Check the running children before dispatching again with a new call.".to_owned(),
                );
            }
            let reason = match record.delegation_id.as_deref() {
                Some(delegation) => format!(
                    "an earlier admission of this exact request did not confirm (delegation {delegation}; its children may be running). Check the running children before dispatching again with a new call."
                ),
                None => "an earlier admission of this exact request did not confirm. Check the running children before dispatching again with a new call.".to_owned(),
            };
            ClaimOutcome::Refused(reason)
        }
    }
}

/// Stable identity of one spawn's arguments (canonical JSON; never stored raw).
///
/// The payload is streamed into a bounded SHA-256 writer, and its nesting depth
/// is checked iteratively before serialization, so an oversized or deeply
/// nested value is refused without ever building a full string copy.
///
/// # Errors
///
/// Returns an error when the payload nests deeper than
/// [`MAX_RECEIPT_PAYLOAD_DEPTH`], cannot be serialized, or exceeds
/// [`MAX_RECEIPT_PAYLOAD_BYTES`].
pub fn payload_digest(payload: &Value) -> HermesResult<String> {
    if !json_depth_within(payload, MAX_RECEIPT_PAYLOAD_DEPTH) {
        return Err(HermesError::Validation(format!(
            "dispatch receipt payload nests deeper than the {MAX_RECEIPT_PAYLOAD_DEPTH}-level limit"
        )));
    }
    let mut writer = Sha256Writer::new(MAX_RECEIPT_PAYLOAD_BYTES);
    if let Err(error) = serde_json::to_writer(&mut writer, payload) {
        if writer.exceeded() {
            return Err(HermesError::Validation(format!(
                "dispatch receipt payload exceeds the {MAX_RECEIPT_PAYLOAD_BYTES}-byte limit"
            )));
        }
        return Err(error.into());
    }
    Ok(writer.finish())
}

fn json_depth_within(value: &Value, max_depth: usize) -> bool {
    let mut pending = vec![(value, 1_usize)];
    while let Some((node, depth)) = pending.pop() {
        if depth > max_depth {
            return false;
        }
        let next_depth = depth.saturating_add(1);
        match node {
            Value::Array(items) => {
                pending.extend(items.iter().map(|item| (item, next_depth)));
            }
            Value::Object(map) => {
                pending.extend(map.values().map(|item| (item, next_depth)));
            }
            Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {}
        }
    }
    true
}

fn receipt_key(owner: &ReceiptOwner, request_id: &str) -> String {
    let identity = owner.identity();
    let mut canonical = String::with_capacity(identity.len() + request_id.len() + 1);
    canonical.push_str(&identity);
    canonical.push('\u{0}');
    canonical.push_str(request_id);
    Redactor::sha256_hex(canonical.as_bytes())
        .chars()
        .take(RECEIPT_KEY_BYTES)
        .collect()
}

fn receipts_dir(home: &Path) -> PathBuf {
    home.join("delegation").join("dispatch_receipts")
}

fn record_path(home: &Path, key: &str) -> PathBuf {
    receipts_dir(home).join(format!("{key}.json"))
}

fn load_record(home: &Path, key: &str) -> HermesResult<Option<StoredRecord>> {
    let path = record_path(home, key);
    let Some((file, metadata)) =
        hermes_core::open_regular_nofollow(&path, "dispatch receipt", false)?
    else {
        return Ok(None);
    };
    if metadata.len() > MAX_RECEIPT_FILE_BYTES {
        return Ok(None);
    }
    let Some(bytes) = read_bounded_bytes(file)? else {
        return Ok(None);
    };
    Ok(serde_json::from_slice::<StoredRecord>(&bytes).ok())
}

fn create_record(home: &Path, key: &str, record: &StoredRecord) -> HermesResult<bool> {
    let directory = receipts_dir(home);
    hermes_core::ensure_private_dir(&directory)?;
    ensure_real_directory(&directory)?;
    enforce_durable_capacity(&directory, MAX_DURABLE_RECEIPTS)?;
    let path = directory.join(format!("{key}.json"));
    let bytes = serde_json::to_vec(record)?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_RECEIPT_FILE_BYTES {
        return Err(HermesError::Validation(format!(
            "dispatch receipt exceeds the {MAX_RECEIPT_FILE_BYTES}-byte limit"
        )));
    }
    match open_new_private_file(&path) {
        Ok(mut file) => {
            if let Err(error) = file.write_all(&bytes).and_then(|()| file.sync_all()) {
                remove_if_unchanged(&file, &path);
                return Err(error.into());
            }
            Ok(true)
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
        Err(error) => Err(error.into()),
    }
}

fn write_record(home: &Path, key: &str, record: &StoredRecord) -> HermesResult<()> {
    let directory = receipts_dir(home);
    hermes_core::ensure_private_dir(&directory)?;
    ensure_real_directory(&directory)?;
    let _lock = acquire_receipt_lock(home, key)?;
    write_record_unlocked(home, key, record)
}

/// Write one record while the caller already holds the per-key lock.
fn write_record_unlocked(home: &Path, key: &str, record: &StoredRecord) -> HermesResult<()> {
    let directory = receipts_dir(home);
    let bytes = serde_json::to_vec(record)?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_RECEIPT_FILE_BYTES {
        return Err(HermesError::Validation(format!(
            "dispatch receipt exceeds the {MAX_RECEIPT_FILE_BYTES}-byte limit"
        )));
    }
    let target = directory.join(format!("{key}.json"));
    let temporary = unique_temporary_path(&directory, key);
    let mut staged = TemporaryRecord::new(temporary.clone());
    let mut file = open_new_private_file(&temporary)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    ensure_real_directory(&directory)?;
    ensure_staged_path(&file, &temporary)?;
    fs::rename(&temporary, target)?;
    staged.disarm();
    Ok(())
}

/// Attach a delegation id only to the still-unsettled durable claim it belongs
/// to.
///
/// The re-read under the per-key lock prevents a reclaim or settlement that won
/// the race from being overwritten by a late delegation write, so a child only
/// starts after its claim is durably marked.
fn update_delegation_locked(home: &Path, key: &str, record: &StoredRecord) -> HermesResult<()> {
    let directory = receipts_dir(home);
    hermes_core::ensure_private_dir(&directory)?;
    ensure_real_directory(&directory)?;
    let _lock = acquire_receipt_lock(home, key)?;
    let Some(mut existing) = load_record(home, key)? else {
        return Err(HermesError::Conflict(
            "dispatch claim disappeared before its delegation was recorded".to_owned(),
        ));
    };
    if existing.owner != record.owner
        || existing.payload != record.payload
        || existing.pid != record.pid
        || existing.state != ReceiptState::Admitting
    {
        return Err(HermesError::Conflict(
            "dispatch claim changed before its delegation was recorded".to_owned(),
        ));
    }
    if existing.delegation_id == record.delegation_id {
        return Ok(());
    }
    if existing.delegation_id.is_some() {
        return Err(HermesError::Conflict(
            "dispatch claim already recorded a different delegation".to_owned(),
        ));
    }
    existing.delegation_id.clone_from(&record.delegation_id);
    write_record_unlocked(home, key, &existing)
}

/// A staged receipt file removed on drop unless the rename succeeded.
#[derive(Debug)]
struct TemporaryRecord {
    path: PathBuf,
    armed: bool,
}

impl TemporaryRecord {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TemporaryRecord {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Stage path carrying a monotonic counter, the process id, and the current
/// sub-second clock, so no other writer can predict or reuse it.
fn unique_temporary_path(directory: &Path, key: &str) -> PathBuf {
    let sequence = TEMP_RECEIPT_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.subsec_nanos());
    directory.join(format!(
        ".{key}.{}.{nanos}.{sequence}.tmp",
        std::process::id()
    ))
}

/// Open a new owner-only file without following a symlink planted at `path`.
fn open_new_private_file(path: &Path) -> std::io::Result<fs::File> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options
            .mode(0o600)
            .custom_flags(crate::checkpoints::unix_o_nofollow());
    }
    options.open(path)
}

/// Whether `path` itself is a real directory, never a symlink to one.
fn is_real_directory(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .is_ok_and(|metadata| metadata.is_dir() && !metadata.file_type().is_symlink())
}

fn ensure_real_directory(path: &Path) -> HermesResult<()> {
    let metadata = fs::symlink_metadata(path)?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(HermesError::Security(format!(
            "refusing unsafe dispatch receipt directory: {}",
            path.display()
        )));
    }
    Ok(())
}

/// Verify the stage path still names the open regular file written to it.
fn ensure_staged_path(file: &fs::File, path: &Path) -> HermesResult<()> {
    let staged = fs::symlink_metadata(path)?;
    let opened = file.metadata()?;
    if staged.file_type().is_symlink() || !staged.is_file() || !opened.is_file() {
        return Err(HermesError::Security(format!(
            "refusing unsafe staged dispatch receipt: {}",
            path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;

        if (staged.dev(), staged.ino()) != (opened.dev(), opened.ino()) {
            return Err(HermesError::Security(format!(
                "staged dispatch receipt changed while writing: {}",
                path.display()
            )));
        }
    }
    Ok(())
}

/// Remove `path` only while it still names the exact file opened as `file`.
fn remove_if_unchanged(file: &fs::File, path: &Path) {
    let Ok(opened) = file.metadata() else {
        return;
    };
    let Ok(current) = fs::symlink_metadata(path) else {
        return;
    };
    if current.file_type().is_symlink() || !current.is_file() {
        return;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;

        if (opened.dev(), opened.ino()) != (current.dev(), current.ino()) {
            return;
        }
    }
    #[cfg(not(unix))]
    let _ = &opened;
    let _ = fs::remove_file(path);
}

/// Read at most [`MAX_RECEIPT_FILE_BYTES`] from an already verified descriptor.
fn read_bounded_bytes(file: fs::File) -> HermesResult<Option<Vec<u8>>> {
    let mut bytes = Vec::new();
    file.take(MAX_RECEIPT_FILE_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_RECEIPT_FILE_BYTES {
        return Ok(None);
    }
    Ok(Some(bytes))
}

/// Best-effort bounded read used by prune and capacity eviction; a planted
/// symlink or non-regular entry is skipped rather than followed.
fn read_record_lenient(path: &Path) -> Option<StoredRecord> {
    let (file, metadata) =
        hermes_core::open_regular_nofollow(path, "dispatch receipt", false).ok()??;
    if metadata.len() > MAX_RECEIPT_FILE_BYTES {
        return None;
    }
    let bytes = read_bounded_bytes(file).ok()??;
    serde_json::from_slice(&bytes).ok()
}

/// Keep the durable receipt directory within `limit` files.
///
/// Only settled records are evicted, oldest first. When every file is still an
/// unsettled claim the store refuses the new claim instead of discarding proof
/// that a child may exist.
fn enforce_durable_capacity(directory: &Path, limit: usize) -> HermesResult<()> {
    let Ok(entries) = fs::read_dir(directory) else {
        return Ok(());
    };
    let mut paths = Vec::new();
    let mut scan_truncated = false;
    for entry in entries.flatten() {
        if paths.len() >= MAX_DISPATCH_RECEIPT_FILES {
            scan_truncated = true;
            break;
        }
        let path = entry.path();
        if path.extension().and_then(|extension| extension.to_str()) == Some("json") {
            paths.push(path);
        }
    }
    if paths.len() < limit && !scan_truncated {
        return Ok(());
    }
    let mut evictable = Vec::new();
    for path in &paths {
        if let Some(record) = read_record_lenient(path)
            && record.state == ReceiptState::Admitted
        {
            evictable.push((record.at, path.clone()));
        }
    }
    evictable.sort_by(|left, right| left.0.cmp(&right.0).then_with(|| left.1.cmp(&right.1)));
    let mut remaining = paths.len();
    for (_, path) in evictable {
        if remaining < limit {
            break;
        }
        if fs::remove_file(&path).is_ok() {
            remaining = remaining.saturating_sub(1);
        }
    }
    if remaining >= limit || scan_truncated {
        return Err(HermesError::Validation(format!(
            "durable dispatch receipt store is at its {limit}-record bound; retry after pruning"
        )));
    }
    Ok(())
}

/// Free exactly one slot by evicting the oldest settled record, if any.
fn make_room(records: &mut BTreeMap<String, StoredRecord>, limit: usize) -> bool {
    if records.len() < limit {
        return true;
    }
    let oldest = records
        .iter()
        .filter(|(_, record)| record.state == ReceiptState::Admitted)
        .min_by_key(|(_, record)| record.at)
        .map(|(key, _)| key.clone());
    match oldest {
        Some(key) => {
            let _ = records.remove(&key);
            true
        }
        None => false,
    }
}

fn insert_bounded(
    records: &mut BTreeMap<String, StoredRecord>,
    key: String,
    record: StoredRecord,
    limit: usize,
) -> bool {
    if !records.contains_key(&key) && !make_room(records, limit) {
        return false;
    }
    let _ = records.insert(key, record);
    true
}

fn owner_identity(value: &str) -> String {
    if value.len() <= MAX_OWNER_BYTES {
        let mut identity = String::with_capacity(OWNER_LITERAL_PREFIX.len() + value.len());
        identity.push_str(OWNER_LITERAL_PREFIX);
        identity.push_str(value);
        identity
    } else {
        format!(
            "{OWNER_DIGEST_PREFIX}{}",
            Redactor::sha256_hex(value.as_bytes())
        )
    }
}

/// Whether a record still names an abandoned claim that provably started
/// nothing.
fn is_reclaimable(record: &StoredRecord, identity: &str) -> bool {
    record.owner == identity
        && record.state == ReceiptState::Admitting
        && record.delegation_id.is_none()
}

/// Acquire the exclusive per-key lock that serializes settlement writes with
/// stale-claim reclamation across processes.
///
/// The lock file is created `O_CREAT | O_EXCL | O_NOFOLLOW` with mode `0o600`
/// and re-opened without following a symlink. The lock releases when the
/// returned file is dropped.
fn acquire_receipt_lock(home: &Path, key: &str) -> HermesResult<fs::File> {
    let directory = receipts_dir(home);
    hermes_core::ensure_private_dir(&directory)?;
    ensure_real_directory(&directory)?;
    let lock_path = directory.join(format!(".{key}.reclaim.lock"));
    let file = match open_new_private_file(&lock_path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            open_existing_private_file(&lock_path)?
        }
        Err(error) => return Err(error.into()),
    };
    if !file.metadata()?.is_file() {
        return Err(HermesError::Security(
            "dispatch receipt lock path must be a regular file".to_owned(),
        ));
    }
    file.lock()?;
    Ok(file)
}

fn open_existing_private_file(path: &Path) -> std::io::Result<fs::File> {
    let mut options = fs::OpenOptions::new();
    options.read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(crate::checkpoints::unix_o_nofollow());
    }
    options.open(path)
}

fn remove_record(home: &Path, key: &str) -> HermesResult<()> {
    let directory = receipts_dir(home);
    if !is_real_directory(&directory) {
        // A missing or symlinked receipt directory holds nothing this store
        // created; removal must never be redirected through a planted link.
        return Ok(());
    }
    match fs::remove_file(directory.join(format!("{key}.json"))) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn tool_call_name(call: &Value) -> Option<&str> {
    call.get("function")
        .and_then(|function| function.get("name"))
        .and_then(Value::as_str)
        .or_else(|| call.get("name").and_then(Value::as_str))
}

fn tool_call_id(call: &Value) -> Option<&str> {
    ["id", "call_id", "tool_call_id"]
        .iter()
        .find_map(|field| call.get(*field).and_then(Value::as_str))
}

fn epoch_secs_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

fn bounded_text(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_owned()
}

fn bounded_chars(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use hermes_core::RecoveryToolCall;
    use serde_json::json;
    use tempfile::tempdir;

    fn owner(value: &str) -> ReceiptOwner {
        ReceiptOwner::new(value)
    }

    fn payload(prompt: &str) -> Value {
        json!({"role": "review", "prompt": prompt, "max_iterations": 4})
    }

    fn receipt(id: &str, summary: &str) -> DispatchReceipt {
        DispatchReceipt::new(id, true, summary)
    }

    fn assistant_write(call_id: &str, path: &str) -> RecoveryMessage {
        RecoveryMessage {
            role: "assistant".to_owned(),
            tool_calls: vec![RecoveryToolCall {
                id: Some(call_id.to_owned()),
                name: Some("write_file".to_owned()),
                arguments: Some(json!({"path": path, "content": "replacement"})),
                ..RecoveryToolCall::default()
            }],
            ..RecoveryMessage::default()
        }
    }

    fn write_arguments(path: &str) -> Map<String, Value> {
        json!({"path": path, "content": "replacement"})
            .as_object()
            .unwrap()
            .clone()
    }

    fn json_record_count(directory: &Path) -> usize {
        let Ok(entries) = fs::read_dir(directory) else {
            return 0;
        };
        entries
            .flatten()
            .filter(|entry| {
                entry
                    .path()
                    .extension()
                    .and_then(|extension| extension.to_str())
                    == Some("json")
            })
            .count()
    }

    #[test]
    fn payload_digest_is_canonical_and_never_echoes_the_payload() {
        let first = payload_digest(&json!({"a": 1, "b": "super-secret-value"})).unwrap();
        let second = payload_digest(&json!({"b": "super-secret-value", "a": 1})).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.len(), 64);
        assert!(!first.contains("super-secret-value"));
    }

    #[test]
    fn an_oversized_payload_is_refused() {
        let payload = json!({"prompt": "x".repeat(MAX_RECEIPT_PAYLOAD_BYTES + 1)});
        assert!(payload_digest(&payload).is_err());
    }

    #[test]
    fn an_owner_prefers_its_lineage_root_and_a_replay_is_marked() {
        assert_eq!(
            ReceiptOwner::for_session("session-2", Some("root-1")).as_str(),
            "root-1"
        );
        assert_eq!(
            ReceiptOwner::for_session("session-2", Some("   ")).as_str(),
            "session-2"
        );
        assert_eq!(
            ReceiptOwner::for_session(" session-2 ", None).as_str(),
            "session-2"
        );
        assert!(owner("  ").is_empty());

        let original = receipt("child-1", "done");
        assert!(original.replay_note().is_none());
        let replay = original.into_replay();
        assert!(replay.replayed);
        assert!(replay.replay_note().unwrap().contains("already admitted"));
    }

    #[test]
    fn an_empty_owner_is_refused() {
        let store = DispatchReceipts::new();
        let error = store
            .claim(&owner("   "), Some("call-1"), &payload("goal"))
            .unwrap_err();
        assert!(error.to_string().contains("owner must not be empty"));
    }

    #[test]
    fn a_request_without_an_identity_is_always_unclaimed() {
        let store = DispatchReceipts::new();
        let candidates: [Option<&str>; 3] = [None, Some(""), Some("   ")];
        for absent in candidates {
            assert!(matches!(
                store
                    .claim(&owner("root"), absent, &payload("goal"))
                    .unwrap(),
                ClaimOutcome::Unclaimed
            ));
        }
        assert!(store.is_empty());
    }

    #[test]
    fn an_admitted_request_replays_its_original_receipt() {
        let store = DispatchReceipts::new();
        let owner = owner("root");
        let value = payload("goal");
        let admission = match store.claim(&owner, Some("call-1"), &value).unwrap() {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a held claim, got {other:?}"),
        };
        admission
            .settle(receipt("child-1", "finished the review"))
            .unwrap();

        match store.claim(&owner, Some("call-1"), &value).unwrap() {
            ClaimOutcome::Replayed(replayed) => {
                assert!(replayed.replayed);
                assert_eq!(replayed.child_session_id, "child-1");
                assert_eq!(replayed.summary, "finished the review");
                assert!(replayed.replay_note().unwrap().contains("already admitted"));
            }
            other => panic!("expected a replay, got {other:?}"),
        }
        assert_eq!(store.len(), 1);
    }

    #[test]
    fn another_payload_is_refused_without_disclosing_the_receipt() {
        let store = DispatchReceipts::new();
        let owner = owner("root");
        match store
            .claim(&owner, Some("call-1"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Held(admission) => {
                admission.settle(receipt("child-1", "done")).unwrap();
            }
            other => panic!("expected a held claim, got {other:?}"),
        }

        match store
            .claim(&owner, Some("call-1"), &payload("other goal"))
            .unwrap()
        {
            ClaimOutcome::Refused(reason) => {
                assert!(reason.contains("different arguments"));
                assert!(!reason.contains("child-1"));
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn another_owner_has_its_own_key_space() {
        let store = DispatchReceipts::new();
        let first_owner = owner("root");
        match store
            .claim(&first_owner, Some("call-1"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Held(admission) => {
                admission.settle(receipt("child-1", "done")).unwrap();
            }
            other => panic!("expected a held claim, got {other:?}"),
        }

        // A fork or another conversation is a distinct owner: its identical
        // request id names its own claim rather than replaying another run.
        let second_owner = owner("another");
        match store
            .claim(&second_owner, Some("call-1"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Held(admission) => {
                admission.settle(receipt("child-2", "done too")).unwrap();
            }
            other => panic!("expected an owner-scoped claim, got {other:?}"),
        }
        match store
            .claim(&second_owner, Some("call-1"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Replayed(replayed) => {
                assert_eq!(replayed.child_session_id, "child-2");
                assert!(!replayed.summary.contains("child-1"));
            }
            other => panic!("expected its own replay, got {other:?}"),
        }
        match store
            .claim(&first_owner, Some("call-1"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Replayed(replayed) => {
                assert_eq!(replayed.child_session_id, "child-1");
            }
            other => panic!("expected the first owner's replay, got {other:?}"),
        }
    }

    #[test]
    fn a_second_admission_in_this_process_is_refused_as_in_flight() {
        let store = DispatchReceipts::new();
        let owner = owner("root");
        let value = payload("goal");
        let first = match store.claim(&owner, Some("call-1"), &value).unwrap() {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a held claim, got {other:?}"),
        };
        assert!(first.delegation_id().is_none());
        match store.claim(&owner, Some("call-1"), &value).unwrap() {
            ClaimOutcome::Refused(reason) => assert!(reason.contains("has not settled")),
            other => panic!("expected a refusal, got {other:?}"),
        }
        first.release().unwrap();
        assert!(matches!(
            store.claim(&owner, Some("call-1"), &value).unwrap(),
            ClaimOutcome::Held(_)
        ));
    }

    #[test]
    fn a_stale_claim_that_started_nothing_is_reclaimed() {
        let store = DispatchReceipts::new();
        let owner = owner("root");
        let value = payload("goal");
        let held = match store.claim(&owner, Some("call-1"), &value).unwrap() {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a held claim, got {other:?}"),
        };
        // A live guard is authoritative: its claim cannot be reclaimed even
        // though the durable record is still unsettled.
        assert!(!store.reclaim_stale_claim(&owner, "call-1").unwrap());
        drop(held);
        assert!(store.reclaim_stale_claim(&owner, "call-1").unwrap());
        assert!(!store.reclaim_stale_claim(&owner, "call-1").unwrap());

        let held = match store.claim(&owner, Some("call-1"), &value).unwrap() {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a reclaimed claim, got {other:?}"),
        };
        held.settle(receipt("child-1", "done")).unwrap();
        assert!(!store.reclaim_stale_claim(&owner, "call-1").unwrap());
        assert!(
            !store
                .reclaim_stale_claim(&self::owner("another"), "call-1")
                .unwrap()
        );
    }

    #[test]
    fn an_active_admission_cannot_be_reclaimed_while_its_guard_lives() {
        let home = tempdir().unwrap();
        let store = DispatchReceipts::with_home(home.path());
        let owner = owner("root");
        let held = match store
            .claim(&owner, Some("call-live"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a held claim, got {other:?}"),
        };
        assert!(!store.reclaim_stale_claim(&owner, "call-live").unwrap());
        assert!(record_path(home.path(), &receipt_key(&owner, "call-live")).exists());
        drop(held);
        assert!(store.reclaim_stale_claim(&owner, "call-live").unwrap());
        assert!(!record_path(home.path(), &receipt_key(&owner, "call-live")).exists());
    }

    #[test]
    fn an_expired_admitting_claim_survives_memory_and_disk_pruning() {
        let home = tempdir().unwrap();
        let store = DispatchReceipts::with_home(home.path());
        let owner = owner("root");
        let held = match store
            .claim(&owner, Some("call-pending"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a held claim, got {other:?}"),
        };
        let path = record_path(home.path(), &receipt_key(&owner, "call-pending"));
        assert!(path.exists());
        assert_eq!(store.len(), 1);

        // `u64::MAX` puts every current timestamp before the retention cutoff.
        assert_eq!(store.prune(u64::MAX), 0);
        assert_eq!(store.len(), 1);
        assert!(path.exists());

        // The unconfirmed claim still refuses a resend instead of starting a
        // second child, and dropping its guard never makes it pruneable.
        match store
            .claim(&owner, Some("call-pending"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Refused(reason) => assert!(reason.contains("has not settled")),
            other => panic!("expected an in-flight refusal, got {other:?}"),
        }
        drop(held);
        assert_eq!(store.prune(u64::MAX), 0);
        assert_eq!(store.len(), 1);
        let decoded: StoredRecord =
            serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(decoded.state, ReceiptState::Admitting);
    }

    #[test]
    fn a_cached_admitting_record_refreshes_from_durable_storage() {
        let home = tempdir().unwrap();
        let first = DispatchReceipts::with_home(home.path());
        let second = DispatchReceipts::with_home(home.path());
        let owner = owner("root");
        let value = payload("goal");
        let admission = match first.claim(&owner, Some("call-shared"), &value).unwrap() {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a held claim, got {other:?}"),
        };
        match second.claim(&owner, Some("call-shared"), &value).unwrap() {
            ClaimOutcome::Refused(reason) => assert!(reason.contains("has not settled")),
            other => panic!("expected an in-flight refusal, got {other:?}"),
        }

        admission
            .settle(receipt("child-shared", "settled by its owner"))
            .unwrap();

        // The second store cached the unsettled record. It must re-read the
        // durable record before answering and now replay the settled receipt.
        match second.claim(&owner, Some("call-shared"), &value).unwrap() {
            ClaimOutcome::Replayed(replayed) => {
                assert!(replayed.replayed);
                assert_eq!(replayed.child_session_id, "child-shared");
                assert_eq!(replayed.summary, "settled by its owner");
            }
            other => panic!("expected a durable replay, got {other:?}"),
        }
    }

    #[test]
    fn a_stale_cache_cannot_unlink_a_record_settled_by_another_instance() {
        let home = tempdir().unwrap();
        let first = DispatchReceipts::with_home(home.path());
        let second = DispatchReceipts::with_home(home.path());
        let owner = owner("root");
        let value = payload("goal");
        let admission = match first.claim(&owner, Some("call-race"), &value).unwrap() {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a held claim, got {other:?}"),
        };
        // The second instance caches the durable unsettled record.
        match second.claim(&owner, Some("call-race"), &value).unwrap() {
            ClaimOutcome::Refused(reason) => assert!(reason.contains("has not settled")),
            other => panic!("expected an in-flight refusal, got {other:?}"),
        }

        // An empty child id keeps `delegation_id` unset, so the stale cached
        // view still looks reclaimable; only the re-read under the per-key lock
        // can see that the record settled.
        admission.settle(receipt("", "done")).unwrap();
        assert!(!second.reclaim_stale_claim(&owner, "call-race").unwrap());
        let path = record_path(home.path(), &receipt_key(&owner, "call-race"));
        let decoded: StoredRecord =
            serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(decoded.state, ReceiptState::Admitted);
    }

    #[test]
    fn a_late_delegation_note_never_resurrects_a_reclaimed_claim() {
        let home = tempdir().unwrap();
        let first = DispatchReceipts::with_home(home.path());
        let second = DispatchReceipts::with_home(home.path());
        let owner = owner("root");
        let mut held = match first
            .claim(&owner, Some("call-late"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a held claim, got {other:?}"),
        };
        // A separate instance reclaims the abandoned-looking claim; this
        // instance's guard is invisible to it.
        assert!(second.reclaim_stale_claim(&owner, "call-late").unwrap());
        let error = held.note_delegation("delegation-late").unwrap_err();
        assert!(error.to_string().contains("disappeared"), "{error}");
        assert!(!record_path(home.path(), &receipt_key(&owner, "call-late")).exists());

        // Once the stale guard is gone, a fresh claim can proceed because the
        // durable record is authoritatively absent.
        drop(held);
        match first
            .claim(&owner, Some("call-late"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Held(_) => {}
            other => panic!("expected a fresh claim, got {other:?}"),
        }
    }

    #[test]
    fn a_claim_that_recorded_a_delegation_is_never_reclaimed() {
        let store = DispatchReceipts::new();
        let owner = owner("root");
        let mut held = match store
            .claim(&owner, Some("call-1"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a held claim, got {other:?}"),
        };
        held.note_delegation("delegation-1").unwrap();
        assert_eq!(held.delegation_id(), Some("delegation-1"));
        assert!(!store.reclaim_stale_claim(&owner, "call-1").unwrap());
    }

    #[test]
    fn durable_records_store_digests_only_and_replay_across_instances() {
        let home = tempdir().unwrap();
        let store = DispatchReceipts::with_home(home.path());
        let owner = owner("root");
        let value = json!({"prompt": "super-secret-value", "role": "review"});
        let summary = "s".repeat(MAX_RECEIPT_SUMMARY_CHARS * 2);
        match store.claim(&owner, Some("call-1"), &value).unwrap() {
            ClaimOutcome::Held(admission) => {
                admission.settle(receipt("child-1", &summary)).unwrap();
            }
            other => panic!("expected a held claim, got {other:?}"),
        }

        let key = receipt_key(&owner, "call-1");
        let path = record_path(home.path(), &key);
        let stored = fs::read_to_string(&path).unwrap();
        assert!(!stored.contains("super-secret-value"));
        assert!(stored.contains("admitted"));
        assert!(stored.contains("child-1"));
        assert!(u64::try_from(stored.len()).unwrap() <= MAX_RECEIPT_FILE_BYTES);
        let decoded: StoredRecord = serde_json::from_str(&stored).unwrap();
        assert_eq!(
            decoded.receipt.unwrap().summary.chars().count(),
            MAX_RECEIPT_SUMMARY_CHARS
        );

        drop(store);
        let reopened = DispatchReceipts::with_home(home.path());
        match reopened.claim(&owner, Some("call-1"), &value).unwrap() {
            ClaimOutcome::Replayed(replayed) => {
                assert!(replayed.replayed);
                assert_eq!(replayed.child_session_id, "child-1");
            }
            other => panic!("expected a replay after restart, got {other:?}"),
        }
    }

    #[test]
    fn prune_drops_durable_records_past_retention() {
        let home = tempdir().unwrap();
        let store = DispatchReceipts::with_home(home.path());
        let owner = owner("root");
        match store
            .claim(&owner, Some("call-1"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Held(admission) => {
                admission.settle(receipt("child-1", "done")).unwrap();
            }
            other => panic!("expected a held claim, got {other:?}"),
        }
        assert_eq!(store.len(), 1);
        assert!(store.prune(u64::MAX) >= 1);
        assert!(store.is_empty());
        assert!(!record_path(home.path(), &receipt_key(&owner, "call-1")).exists());
        assert_eq!(store.prune(u64::MAX), 0);
    }

    #[test]
    fn held_request_ids_include_only_recorded_calls_of_the_named_function() {
        let home = tempdir().unwrap();
        let store = DispatchReceipts::with_home(home.path());
        let owner = owner("root");
        match store
            .claim(&owner, Some("call-1"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Held(admission) => {
                admission.settle(receipt("child-1", "done")).unwrap();
            }
            other => panic!("expected a held claim, got {other:?}"),
        }
        drop(store);

        let reopened = DispatchReceipts::with_home(home.path());
        let calls = vec![
            json!({"id": "call-1", "function": {"name": "dispatch_child"}}),
            json!({"id": "call-2", "function": {"name": "read_file"}}),
            json!({"id": "call-3", "function": {"name": "dispatch_child"}}),
            json!({"call_id": "call-1", "name": "dispatch_child"}),
        ];
        let held = reopened.held_request_ids(&owner, &calls, "dispatch_child");
        let expected: BTreeSet<String> = ["call-1".to_owned()].into_iter().collect();
        assert_eq!(held, expected);
        assert_eq!(
            reopened
                .held_request_ids(&self::owner("another"), &calls, "dispatch_child")
                .len(),
            0
        );
        assert_eq!(
            reopened.held_request_ids(&owner, &calls, "read_file").len(),
            0
        );
    }

    #[test]
    fn uncertainty_is_fenced_and_an_identical_repeat_is_blocked() {
        let mut fence = EffectFence::new();
        let history = [assistant_write("call-1", "notes.txt")];
        let verdict = prepare_auto_resume(
            &mut fence,
            AutoResumePolicy::FenceAndContinue,
            "child-1",
            "parent-1",
            "session-1",
            &history,
            |_tool, _arguments| FenceStatus::Unresolved,
        )
        .unwrap();

        assert!(verdict.resume);
        assert!(verdict.is_fenced());
        assert_eq!(verdict.fenced.len(), 1);
        assert_eq!(verdict.fenced[0].tool, "write_file");
        assert_eq!(verdict.fenced[0].status, "unresolved");
        assert!(verdict.fence_note.contains("write_file"));
        assert!(verdict.refusal.is_none());

        let receipt = fence
            .refusal(
                Some("session-1"),
                "write_file",
                &write_arguments("notes.txt"),
            )
            .unwrap()
            .expect("an identical repeat must be blocked");
        assert!(receipt.contains("blocked"));
        assert!(receipt.contains("write_file"));
        assert!(
            fence
                .refusal(
                    Some("session-1"),
                    "write_file",
                    &write_arguments("other.txt"),
                )
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn refusing_policy_blocks_the_automatic_resume() {
        let mut fence = EffectFence::new();
        let verdict = prepare_auto_resume(
            &mut fence,
            AutoResumePolicy::RefuseWhenFenced,
            "child-1",
            "parent-1",
            "session-1",
            &[assistant_write("call-1", "notes.txt")],
            |_tool, _arguments| FenceStatus::Unresolved,
        )
        .unwrap();

        assert!(!verdict.resume);
        assert!(verdict.is_fenced());
        assert_eq!(verdict.fence_note, "");
        let refusal = verdict.refusal.unwrap();
        assert!(refusal.contains("automatic resume refused"));
        assert!(refusal.len() <= MAX_RESUME_NOTE_BYTES);
    }

    #[test]
    fn an_absent_readback_allows_the_resume() {
        let mut fence = EffectFence::new();
        let verdict = prepare_auto_resume(
            &mut fence,
            AutoResumePolicy::RefuseWhenFenced,
            "child-1",
            "parent-1",
            "session-1",
            &[assistant_write("call-1", "notes.txt")],
            |_tool, _arguments| FenceStatus::Absent,
        )
        .unwrap();

        assert!(verdict.resume);
        assert!(!verdict.is_fenced());
        assert_eq!(verdict.fence_note, "");
        assert!(verdict.refusal.is_none());
        assert!(
            fence
                .refusal(
                    Some("session-1"),
                    "write_file",
                    &write_arguments("notes.txt"),
                )
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn an_owner_approval_lifts_the_fence_on_the_next_resume() {
        let mut fence = EffectFence::new();
        let history = [assistant_write("call-1", "notes.txt")];
        let first = prepare_auto_resume(
            &mut fence,
            AutoResumePolicy::FenceAndContinue,
            "child-1",
            "parent-1",
            "session-1",
            &history,
            |_tool, _arguments| FenceStatus::Unresolved,
        )
        .unwrap();
        let operation = first.fenced[0].operation.clone();
        assert!(fence.approve("child-1", "parent-1", &operation).unwrap());

        let second = prepare_auto_resume(
            &mut fence,
            AutoResumePolicy::RefuseWhenFenced,
            "child-1",
            "parent-1",
            "session-1",
            &history,
            |_tool, _arguments| FenceStatus::Unresolved,
        )
        .unwrap();
        assert!(second.resume);
        assert!(!second.is_fenced());
    }

    #[test]
    fn a_fence_survives_a_second_resume_instance() {
        let home = tempdir().unwrap();
        let history = [assistant_write("call-1", "notes.txt")];
        {
            let mut fence = EffectFence::with_home(home.path());
            let verdict = prepare_auto_resume(
                &mut fence,
                AutoResumePolicy::FenceAndContinue,
                "child-1",
                "parent-1",
                "session-1",
                &history,
                |_tool, _arguments| FenceStatus::Unresolved,
            )
            .unwrap();
            assert!(verdict.is_fenced());
        }

        // A fresh fence reads the durable record, so a second resume still
        // refuses the operation instead of trusting a clean in-memory state.
        let mut reopened = EffectFence::with_home(home.path());
        let verdict = prepare_auto_resume(
            &mut reopened,
            AutoResumePolicy::RefuseWhenFenced,
            "child-1",
            "parent-1",
            "session-1",
            &history,
            |_tool, _arguments| FenceStatus::Present,
        )
        .unwrap();
        assert!(!verdict.resume);
        assert!(verdict.is_fenced());
        assert!(
            reopened
                .refusal(
                    Some("session-1"),
                    "write_file",
                    &write_arguments("notes.txt"),
                )
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn a_sibling_unresolved_operation_merged_during_reconcile_refuses_resume() {
        let home = tempdir().unwrap();
        let history = [assistant_write("call-1", "notes.txt")];
        let sibling_history = [assistant_write("call-2", "other.txt")];
        let mut first = EffectFence::with_home(home.path());
        let initial = prepare_auto_resume(
            &mut first,
            AutoResumePolicy::FenceAndContinue,
            "child-1",
            "parent-1",
            "session-1",
            &history,
            |_tool, _arguments| FenceStatus::Absent,
        )
        .unwrap();
        assert!(initial.resume);
        assert!(!initial.is_fenced());

        // A second instance adds an unresolved operation to the same record
        // after the first one cached its own settled view.
        let mut sibling = EffectFence::with_home(home.path());
        let sibling_verdict = prepare_auto_resume(
            &mut sibling,
            AutoResumePolicy::FenceAndContinue,
            "child-1",
            "parent-1",
            "session-1",
            &sibling_history,
            |_tool, _arguments| FenceStatus::Unresolved,
        )
        .unwrap();
        assert!(sibling_verdict.is_fenced());

        // Reconcile merges the durable operation during its write. The refusal
        // policy must see that post-merge operation, not only the local one.
        let verdict = prepare_auto_resume(
            &mut first,
            AutoResumePolicy::RefuseWhenFenced,
            "child-1",
            "parent-1",
            "session-1",
            &history,
            |_tool, _arguments| FenceStatus::Absent,
        )
        .unwrap();
        assert!(!verdict.resume);
        assert!(verdict.is_fenced());
        assert!(
            verdict
                .fenced
                .iter()
                .any(|operation| operation.tool == "write_file" && operation.status == "unresolved"),
            "{:?}",
            verdict.fenced
        );
        assert!(verdict.refusal.is_some());
    }

    #[test]
    fn the_resume_receipt_is_deterministic_and_bounded() {
        let mut fence = EffectFence::new();
        let verdict = prepare_auto_resume(
            &mut fence,
            AutoResumePolicy::FenceAndContinue,
            "child-1",
            "parent-1",
            "session-1",
            &[assistant_write("call-1", "notes.txt")],
            |_tool, _arguments| FenceStatus::Unresolved,
        )
        .unwrap();

        let receipt = verdict.receipt();
        let first = serde_json::to_string(&receipt).unwrap();
        let second = serde_json::to_string(&receipt).unwrap();
        assert_eq!(first, second);
        assert!(first.contains("\"resume\":true"));
        assert!(first.contains("write_file"));
        assert!(first.len() <= MAX_RESUME_NOTE_BYTES * 4);

        let decoded: AutoResumeReceipt = serde_json::from_str(&first).unwrap();
        assert_eq!(decoded, receipt);
        assert!(decoded.refusal.is_none());
    }

    #[test]
    fn an_empty_history_resumes_without_a_fence() {
        let mut fence = EffectFence::new();
        let verdict = prepare_auto_resume(
            &mut fence,
            AutoResumePolicy::RefuseWhenFenced,
            "child-1",
            "parent-1",
            "session-1",
            &[],
            |_tool, _arguments| FenceStatus::Unresolved,
        )
        .unwrap();
        assert!(verdict.resume);
        assert_eq!(verdict.fence_note, fence_note(&[]));
        assert_eq!(verdict.fence_note, "");
    }

    #[test]
    fn long_owners_sharing_a_prefix_keep_separate_receipts() {
        let home = tempdir().unwrap();
        let store = DispatchReceipts::with_home(home.path());
        let prefix = "p".repeat(MAX_OWNER_BYTES);
        let first = owner(&format!("{prefix}-first"));
        let second = owner(&format!("{prefix}-second"));
        assert_eq!(first.as_str().len(), MAX_OWNER_BYTES + 6);
        assert_ne!(first.as_str(), second.as_str());
        assert_ne!(
            receipt_key(&first, "call-1"),
            receipt_key(&second, "call-1")
        );

        for (current, child) in [(&first, "child-first"), (&second, "child-second")] {
            match store
                .claim(current, Some("call-1"), &payload("goal"))
                .unwrap()
            {
                ClaimOutcome::Held(admission) => {
                    admission.settle(receipt(child, "done")).unwrap();
                }
                other => panic!("expected a held claim, got {other:?}"),
            }
        }
        for (current, child) in [(&first, "child-first"), (&second, "child-second")] {
            match store
                .claim(current, Some("call-1"), &payload("goal"))
                .unwrap()
            {
                ClaimOutcome::Replayed(replayed) => {
                    assert_eq!(replayed.child_session_id, child);
                }
                other => panic!("expected its own replay, got {other:?}"),
            }
        }
        assert_eq!(json_record_count(&receipts_dir(home.path())), 2);

        drop(store);
        let reopened = DispatchReceipts::with_home(home.path());
        for (current, child) in [(&first, "child-first"), (&second, "child-second")] {
            match reopened
                .claim(current, Some("call-1"), &payload("goal"))
                .unwrap()
            {
                ClaimOutcome::Replayed(replayed) => {
                    assert_eq!(replayed.child_session_id, child);
                }
                other => panic!("expected a durable replay, got {other:?}"),
            }
        }
    }

    #[test]
    fn receipt_memory_is_bounded_and_refuses_when_every_claim_is_unsettled() {
        let store = DispatchReceipts::new();
        let root = owner("root");
        let mut held = Vec::new();
        for index in 0..MAX_IN_MEMORY_RECEIPTS {
            let request_id = format!("call-{index}");
            match store
                .claim(&root, Some(&request_id), &payload("goal"))
                .unwrap()
            {
                ClaimOutcome::Held(admission) => held.push(admission),
                other => panic!("expected a held claim, got {other:?}"),
            }
        }
        assert_eq!(store.len(), MAX_IN_MEMORY_RECEIPTS);

        match store
            .claim(&root, Some("call-overflow"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Refused(reason) => assert!(reason.contains("full")),
            other => panic!("expected a capacity refusal, got {other:?}"),
        }

        let released = held.pop().unwrap();
        released.release().unwrap();
        assert_eq!(store.len(), MAX_IN_MEMORY_RECEIPTS - 1);
        assert!(matches!(
            store
                .claim(&root, Some("call-overflow"), &payload("goal"))
                .unwrap(),
            ClaimOutcome::Held(_)
        ));
    }

    #[test]
    fn durable_receipt_capacity_evicts_only_settled_records() {
        let home = tempdir().unwrap();
        let directory = receipts_dir(home.path());
        hermes_core::ensure_private_dir(&directory).unwrap();
        for index in 0..3_u64 {
            let mut record = StoredRecord::admitting(&owner("root"), "digest");
            record.state = ReceiptState::Admitted;
            record.at = index;
            record.receipt = Some(receipt(&format!("child-{index}"), "done"));
            assert!(
                create_record(home.path(), &format!("settled{index}"), &record).unwrap(),
                "each settled record is created"
            );
        }
        assert_eq!(json_record_count(&directory), 3);

        enforce_durable_capacity(&directory, 2).unwrap();
        assert_eq!(json_record_count(&directory), 1);
        assert!(!record_path(home.path(), "settled0").exists());
        assert!(!record_path(home.path(), "settled1").exists());
        assert!(record_path(home.path(), "settled2").exists());

        let pending_home = tempdir().unwrap();
        let pending_directory = receipts_dir(pending_home.path());
        hermes_core::ensure_private_dir(&pending_directory).unwrap();
        for index in 0..2_u64 {
            let mut record = StoredRecord::admitting(&owner("root"), "digest");
            record.at = index;
            assert!(
                create_record(pending_home.path(), &format!("pending{index}"), &record).unwrap()
            );
        }
        assert!(enforce_durable_capacity(&pending_directory, 2).is_err());
        assert_eq!(json_record_count(&pending_directory), 2);
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_at_a_receipt_path_is_refused_without_reading_its_target() {
        use std::os::unix::fs::symlink;

        let home = tempdir().unwrap();
        let directory = receipts_dir(home.path());
        hermes_core::ensure_private_dir(&directory).unwrap();
        let victim = home.path().join("victim.txt");
        fs::write(&victim, b"original contents").unwrap();

        let root = owner("root");
        let key = receipt_key(&root, "call-1");
        symlink(&victim, record_path(home.path(), &key)).unwrap();

        let store = DispatchReceipts::with_home(home.path());
        assert!(
            store
                .claim(&root, Some("call-1"), &payload("goal"))
                .is_err()
        );
        assert_eq!(fs::read(&victim).unwrap(), b"original contents");

        let record = StoredRecord::admitting(&root, "digest");
        assert!(!create_record(home.path(), &key, &record).unwrap_or(false));
        assert_eq!(fs::read(&victim).unwrap(), b"original contents");
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_at_a_staged_receipt_path_is_refused_without_clobbering_it() {
        use std::os::unix::fs::symlink;

        let home = tempdir().unwrap();
        let directory = receipts_dir(home.path());
        hermes_core::ensure_private_dir(&directory).unwrap();
        let victim = home.path().join("staged-victim.txt");
        fs::write(&victim, b"original contents").unwrap();

        let staged = unique_temporary_path(&directory, "key");
        symlink(&victim, &staged).unwrap();
        assert!(open_new_private_file(&staged).is_err());
        assert_eq!(fs::read(&victim).unwrap(), b"original contents");
    }

    #[test]
    fn a_deeply_nested_payload_is_refused_before_serialization() {
        let mut nested = json!(null);
        for _ in 0..(MAX_RECEIPT_PAYLOAD_DEPTH - 1) {
            nested = json!([nested]);
        }
        assert!(payload_digest(&nested).is_ok());

        let too_deep = json!([nested]);
        let message = payload_digest(&too_deep).unwrap_err().to_string();
        assert!(message.contains("nests deeper"), "{message}");
    }

    #[test]
    fn a_receipt_redacts_a_scoped_secret_before_storage() {
        let mut scope = SecretScope::in_memory();
        let secret = "dispatch-receipt-scoped-secret-13579";
        scope.set("RECEIPT_SECRET", secret).unwrap();

        let value = DispatchReceipt::redacted(
            "child-1",
            true,
            &format!("the child reported token={secret}"),
            Some(&scope),
        );
        assert!(!value.summary.contains(secret), "{}", value.summary);
        assert!(value.summary.contains("[REDACTED]"), "{}", value.summary);
    }
}
