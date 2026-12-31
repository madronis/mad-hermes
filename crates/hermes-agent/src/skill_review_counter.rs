//! Per-conversation skill-review count, persisted across chat leave and resume.
//!
//! The count of model calls toward the next skill review lived only on the agent object serving a
//! chat. Leaving a CLI chat drops that agent, so a chat resumed for short turns restarted at zero
//! every time and never reached the interval: its skills were never reviewed. A gateway restart or
//! an agent settings change lost the count the same way.
//!
//! [`SkillReviewCounter`] therefore also keeps the count as one integer per conversation in a
//! [`SkillCountStore`], keyed by the compression root: a compacted chat keeps its count, a new or
//! branched one starts at zero. It is written at every turn exit, and the reset is written before
//! the review starts, so reopening the chat does not run it twice. Nothing is read or written
//! when reviews are off, or for forks, subagents, cron and one-shot runs. The row goes when its
//! session is deleted.
//!
//! Saving is best-effort and never holds a finished reply ([`SaveOutcome`]): when the store's
//! writer lock is busy the save is deferred at once, the count stays in this process, and the
//! next turn saves it.
//!
//! The memory count needs no copy: it is rebuilt from the history.
//!
//! The row key ends in the conversation's compression root, an untrusted string, so the root is
//! bounded and allowlisted before it becomes a key ([`skill_count_metadata_key`]); anything else
//! fails closed, and the conversation's count is then not tracked at all.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::{LazyLock, Mutex, TryLockError};

use hermes_core::{HermesError, SessionId};
use hermes_security::Redactor;
use regex::Regex;
use serde_json::{Map, Value};

use crate::compaction::row_kinds::{RowKind, classify_row, is_real_user_row};

/// Prefix of the per-conversation row; the row is retired with its session.
pub const SKILL_COUNT_METADATA_PREFIX: &str = "skill_review.count.v1.";

/// Message count under which a conversation counts as short for review cadence.
///
/// A short conversation often ends before the memory trigger, which counts user turns, so its
/// skill review may also look at memory (see [`MemoryReviewGate`]).
pub const SHORT_CONVERSATION_MESSAGES: usize = 80;

/// Longest compression root that may become part of a row key.
pub const MAX_COMPRESSION_ROOT_LEN: usize = 128;

/// Punctuation a compression root may hold beyond ASCII alphanumerics: what a UUID, a derived
/// session id, or a plain name is built from. No whitespace, no path separator, nothing that
/// could move the key to another row.
const KEY_SAFE_PUNCTUATION: [u8; 4] = *b"-_.:";

/// Rendered storage errors that mean the writer lock is held elsewhere (`SQLITE_BUSY`,
/// `SQLITE_LOCKED` and their extended variants).
const LOCK_MARKERS: [&str; 6] = [
    "database is locked",
    "database table is locked",
    "database schema is locked",
    "database is busy",
    "sqlite_busy",
    "sqlite_locked",
];

/// Why a conversation's compression root cannot name a stored count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SkillCountKeyError {
    /// The root is empty.
    Empty,
    /// The root is longer than [`MAX_COMPRESSION_ROOT_LEN`].
    TooLong,
    /// The root holds a character outside the allowlist: whitespace, a path separator, a control
    /// character, or a non-ASCII character.
    UnsafeCharacter,
}

impl fmt::Display for SkillCountKeyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => formatter.write_str("compression root must not be empty"),
            Self::TooLong => write!(
                formatter,
                "compression root must be at most {MAX_COMPRESSION_ROOT_LEN} bytes long"
            ),
            Self::UnsafeCharacter => formatter.write_str(
                "compression root must be built from ASCII letters, digits, '-', '_', '.', and ':'",
            ),
        }
    }
}

impl std::error::Error for SkillCountKeyError {}

/// The row key of one conversation's skill-review count.
///
/// The compression root is an untrusted string and becomes the tail of a storage key, so it is
/// bounded ([`MAX_COMPRESSION_ROOT_LEN`]) and built only from ASCII alphanumerics and the four
/// punctuation characters `-`, `_`, `.`, and `:`. Anything else fails closed: no key is built
/// for it, so no unbounded or path-like value is ever concatenated into one.
///
/// # Errors
///
/// [`SkillCountKeyError`] when the root is empty, too long, or holds a character outside the
/// allowlist.
pub fn skill_count_metadata_key(compression_root: &str) -> Result<String, SkillCountKeyError> {
    if compression_root.is_empty() {
        return Err(SkillCountKeyError::Empty);
    }
    if compression_root.len() > MAX_COMPRESSION_ROOT_LEN {
        return Err(SkillCountKeyError::TooLong);
    }
    let safe = |byte: u8| byte.is_ascii_alphanumeric() || KEY_SAFE_PUNCTUATION.contains(&byte);
    if !compression_root.bytes().all(safe) {
        return Err(SkillCountKeyError::UnsafeCharacter);
    }
    Ok(format!("{SKILL_COUNT_METADATA_PREFIX}{compression_root}"))
}

/// Whether this agent's skill count can lead to a review.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SkillCountPolicy {
    /// Tool-calling iterations between two skill reviews; `0` turns reviews off.
    pub interval: u32,
    /// Whether this agent persists state (a one-shot run stores nothing).
    pub persistence_enabled: bool,
    /// Whether a due automatic review would actually run (not cron, not a delegated child).
    pub background_review_enabled: bool,
    /// Whether the agent can manage skills at all (`skill_manage` is an available tool).
    pub skill_tool_available: bool,
}

impl SkillCountPolicy {
    /// Off, forks, children, cron and one-shot turns store nothing.
    #[must_use]
    pub const fn keeps_count(&self) -> bool {
        self.interval > 0
            && self.persistence_enabled
            && self.background_review_enabled
            && self.skill_tool_available
    }
}

/// Why a store access did not complete.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SkillCountStoreError {
    /// The store's writer lock is held elsewhere: a `WouldBlock` lock, or a busy/locked store.
    Busy,
    /// The conversation's compression root cannot name a row, so nothing was accessed.
    InvalidKey(SkillCountKeyError),
    /// Any other failure, rendered as text.
    Unavailable(String),
}

impl From<HermesError> for SkillCountStoreError {
    fn from(error: HermesError) -> Self {
        if is_busy_store_error(&error) {
            Self::Busy
        } else {
            Self::Unavailable(error.to_string())
        }
    }
}

/// Whether a storage error was caused by transient writer-lock contention.
///
/// [`HermesError::Storage`] carries only the store's rendered message, so the texts emitted for a
/// busy or locked database are recognized here.
#[must_use]
pub fn is_busy_store_error(error: &HermesError) -> bool {
    let HermesError::Storage(message) = error else {
        return false;
    };
    let message = message.to_ascii_lowercase();
    LOCK_MARKERS.iter().any(|marker| message.contains(marker))
}

/// Per-conversation integer rows for the skill-review count.
///
/// A save must never wait on a busy writer: a contention failure is reported as
/// [`SkillCountStoreError::Busy`] for the caller to defer.
pub trait SkillCountStore: Send + Sync {
    /// Read the count stored under `key`; `Ok(None)` when no row exists.
    ///
    /// # Errors
    ///
    /// [`SkillCountStoreError::Busy`] when the store is busy, [`SkillCountStoreError::Unavailable`]
    /// for any other failure.
    fn load(&self, key: &str) -> Result<Option<u64>, SkillCountStoreError>;

    /// Write `value` under `key`.
    ///
    /// # Errors
    ///
    /// [`SkillCountStoreError::Busy`] when the store is busy, [`SkillCountStoreError::Unavailable`]
    /// for any other failure.
    fn save(&self, key: &str, value: u64) -> Result<(), SkillCountStoreError>;

    /// Remove the row under `key`.
    ///
    /// # Errors
    ///
    /// [`SkillCountStoreError::Busy`] when the store is busy, [`SkillCountStoreError::Unavailable`]
    /// for any other failure.
    fn remove(&self, key: &str) -> Result<(), SkillCountStoreError>;
}

/// In-process rows behind one writer lock.
///
/// Every access takes the lock without waiting, so a caller that finds it held learns that the
/// store is busy instead of blocking behind it.
#[derive(Debug, Default)]
pub struct MemorySkillCountStore {
    rows: Mutex<BTreeMap<String, u64>>,
}

impl MemorySkillCountStore {
    /// Build an empty store.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            rows: Mutex::new(BTreeMap::new()),
        }
    }

    /// Number of rows stored, or `None` while the writer lock is held elsewhere.
    ///
    /// A busy store answers `None`, never a count that would read as empty.
    #[must_use]
    pub fn len(&self) -> Option<usize> {
        let rows = self.rows.try_lock();
        match rows {
            Ok(rows) => Some(rows.len()),
            Err(TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner().len()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// Whether no row is stored, or `None` while the writer lock is held elsewhere.
    ///
    /// A busy store answers `None`, never `true`.
    #[must_use]
    pub fn is_empty(&self) -> Option<bool> {
        self.len().map(|len| len == 0)
    }

    fn with_rows<T>(
        &self,
        body: impl FnOnce(&mut BTreeMap<String, u64>) -> T,
    ) -> Result<T, SkillCountStoreError> {
        let mut rows = match self.rows.try_lock() {
            Ok(rows) => rows,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return Err(SkillCountStoreError::Busy),
        };
        Ok(body(&mut rows))
    }

    /// Hold the writer lock as another process would, until the guard is dropped.
    #[cfg(test)]
    fn hold_writer(&self) -> std::sync::MutexGuard<'_, BTreeMap<String, u64>> {
        self.rows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl SkillCountStore for MemorySkillCountStore {
    fn load(&self, key: &str) -> Result<Option<u64>, SkillCountStoreError> {
        self.with_rows(|rows| rows.get(key).copied())
    }

    fn save(&self, key: &str, value: u64) -> Result<(), SkillCountStoreError> {
        self.with_rows(|rows| rows.insert(key.to_owned(), value))
            .map(|_| ())
    }

    fn remove(&self, key: &str) -> Result<(), SkillCountStoreError> {
        self.with_rows(|rows| rows.remove(key)).map(|_| ())
    }
}

/// How a save of the skill-review count ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SaveOutcome {
    /// The row now holds the count.
    Saved,
    /// The row already held the count; nothing was written.
    Unchanged,
    /// The store was busy; the count stays in this process until the next save.
    DeferredBusy,
    /// This agent keeps no stored count (reviews off, fork, child, cron or a one-shot run).
    NotTracked,
    /// The write failed for a reason other than contention; the count stays in this process.
    Unavailable,
}

/// How reading the stored count at turn start ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RestoreOutcome {
    /// The stored count was adopted.
    Restored(u64),
    /// No row exists for this conversation: the count starts at zero.
    Restarted,
    /// This agent already serves this conversation's row; the in-process count stands.
    Serving,
    /// This agent keeps no stored count.
    NotTracked,
    /// The store was busy; the in-process count stands until the next turn start.
    Busy,
    /// The store could not be read; the in-process count stands until the next turn start.
    Unavailable,
    /// The conversation's compression root cannot name a row (it is empty, too long, or holds a
    /// character outside the key's allowlist); nothing is tracked for it.
    InvalidKey,
}

/// The conversation whose count this agent is serving, and what its row last held.
#[derive(Debug, Clone, PartialEq, Eq)]
struct CountRow {
    session_id: SessionId,
    key: String,
    saved: Option<u64>,
}

/// Whether a skill review is due and whether a cheap user-message question should precede it.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SkillReviewDecision {
    /// The cadence and evidence triggers request a review.
    pub due: bool,
    /// The only trigger is a follow-up without tool-level evidence.
    pub ask_first: bool,
}

/// The count of tool-calling iterations toward the next skill review, kept per conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillReviewCounter {
    policy: SkillCountPolicy,
    count: u64,
    row: Option<CountRow>,
}

impl SkillReviewCounter {
    /// Build a counter starting at zero under `policy`.
    #[must_use]
    pub const fn new(policy: SkillCountPolicy) -> Self {
        Self {
            policy,
            count: 0,
            row: None,
        }
    }

    /// The policy this counter counts under.
    #[must_use]
    pub const fn policy(&self) -> &SkillCountPolicy {
        &self.policy
    }

    /// Tool-calling iterations counted since the last skill review.
    #[must_use]
    pub const fn count(&self) -> u64 {
        self.count
    }

    /// Count `calls` tool-calling iterations toward the next review.
    pub fn increment(&mut self, calls: u64) {
        self.count = self.count.saturating_add(calls);
    }

    /// The skill-review trigger: enough iterations since the last review, and the agent can
    /// manage skills at all.
    #[must_use]
    pub fn is_due(&self) -> bool {
        self.policy.interval > 0
            && self.count >= u64::from(self.policy.interval)
            && self.policy.skill_tool_available
    }

    /// Decide a review from both cadence and evidence in the last real user turn.
    ///
    /// Short conversations review early for a correction or recovery, after half an interval once
    /// somebody followed up, and at the ordinary interval. Long conversations need evidence at the
    /// ordinary interval, or wait through four quiet intervals. Generated `/goal` steps and synthetic
    /// comparison rows do not count as user follow-ups.
    #[must_use]
    pub fn review_decision_for(&self, messages: &[Value]) -> SkillReviewDecision {
        const QUIET_INTERVAL_FACTOR: u64 = 4;

        let interval = u64::from(self.policy.interval);
        if interval == 0 || self.count == 0 || !self.policy.skill_tool_available {
            return SkillReviewDecision::default();
        }
        let short = messages.len() <= SHORT_CONVERSATION_MESSAGES;
        let cadence = if short {
            interval
        } else {
            interval.saturating_mul(QUIET_INTERVAL_FACTOR)
        };
        if self.count >= cadence {
            return SkillReviewDecision {
                due: true,
                ask_first: false,
            };
        }
        if !short && self.count < interval {
            return SkillReviewDecision::default();
        }
        if !learnable_evidence(messages, short).is_empty() {
            return SkillReviewDecision {
                due: true,
                ask_first: false,
            };
        }
        if !short {
            return SkillReviewDecision::default();
        }
        let due = self.count.saturating_mul(2) >= interval
            && messages
                .iter()
                .filter(|message| user_wrote(message))
                .count()
                > 1;
        SkillReviewDecision {
            due,
            ask_first: due,
        }
    }

    /// Whether this conversation's skill review is due.
    #[must_use]
    pub fn is_due_for(&self, messages: &[Value]) -> bool {
        self.review_decision_for(messages).due
    }

    /// `(memory, skills)` to review at the end of this turn.
    ///
    /// `memory_due` is the memory trigger's own verdict, decided before this call so memory
    /// joining a skill review cannot push back memory's own, fuller review. A short chat's due
    /// skill review joins memory work to it under `gate`; a long chat never does.
    #[must_use]
    pub fn reviews_due(
        &self,
        gate: &MemoryReviewGate,
        messages: &[Value],
        memory_due: bool,
    ) -> (bool, bool) {
        let (memory, skills, _) = self.reviews_due_with_question(gate, messages, memory_due);
        (memory, skills)
    }

    /// `(memory, skills, ask first)` to review at the end of this turn.
    ///
    /// The question is reserved for a short chat whose only trigger is a user
    /// follow-up without tool-level learning evidence. Cadence and evidence
    /// triggers already justify the full review and never pay for the question.
    #[must_use]
    pub fn reviews_due_with_question(
        &self,
        gate: &MemoryReviewGate,
        messages: &[Value],
        memory_due: bool,
    ) -> (bool, bool, bool) {
        let decision = self.review_decision_for(messages);
        let memory = memory_due || (decision.due && gate.memory_joins_skill_review(messages));
        (memory, decision.due, decision.ask_first)
    }

    /// A skill write reviews the library's shape itself: the count restarts at the write.
    pub fn note_skill_write(&mut self) {
        self.count = 0;
    }

    /// At turn start, continue the conversation's stored count when this agent has not served
    /// it yet.
    ///
    /// The row is keyed by the compression root: a compacted chat keeps its count, a new or
    /// branched one starts at zero. A busy or failed read leaves the in-process count in place
    /// and is logged; nothing here can fail a turn. A root that cannot name a row fails
    /// closed: nothing is stored for the conversation while it stays invalid.
    pub fn attach(
        &mut self,
        store: &dyn SkillCountStore,
        session_id: &SessionId,
        compression_root: &SessionId,
    ) -> RestoreOutcome {
        if !self.policy.keeps_count() {
            self.row = None;
            return RestoreOutcome::NotTracked;
        }
        let Ok(key) = skill_count_metadata_key(compression_root.as_str()) else {
            // Fail closed: the conversation is never stored under an unbounded or path-like key,
            // whatever this agent served before.
            self.row = None;
            tracing::debug!(
                session_id = Redactor::redact_text(session_id.as_str(), None),
                "skill review count is not tracked: the compression root cannot name a row"
            );
            return RestoreOutcome::InvalidKey;
        };
        if let Some(row) = &self.row
            && row.session_id == *session_id
        {
            return RestoreOutcome::Serving;
        }
        let previous = self.row.take();
        let same_conversation = previous.as_ref().is_some_and(|row| row.key == key);
        let outcome = if same_conversation {
            // Same conversation under another session id: the in-process count already is its count.
            RestoreOutcome::Serving
        } else {
            match store.load(&key) {
                Ok(Some(stored)) => {
                    self.count = stored;
                    RestoreOutcome::Restored(stored)
                }
                Ok(None) => {
                    if previous.is_some() {
                        self.count = 0;
                    }
                    RestoreOutcome::Restarted
                }
                Err(error) => {
                    log_store_failure(
                        "skill review count read failed",
                        session_id.as_str(),
                        &error,
                    );
                    return match error {
                        SkillCountStoreError::Busy => RestoreOutcome::Busy,
                        SkillCountStoreError::InvalidKey(_) => RestoreOutcome::InvalidKey,
                        SkillCountStoreError::Unavailable(_) => RestoreOutcome::Unavailable,
                    };
                }
            }
        };
        self.row = Some(CountRow {
            session_id: session_id.clone(),
            key,
            saved: None,
        });
        outcome
    }

    /// Store the count this turn ended on, without ever holding the finished reply.
    ///
    /// Best-effort: a busy store is given up on at once and the count stays in this process
    /// until the next save; a failed write is logged and leaves the count in place too. A count
    /// the row already holds is not written again.
    pub fn save_best_effort(&mut self, store: &dyn SkillCountStore) -> SaveOutcome {
        let Some(row) = self.row.as_ref() else {
            return SaveOutcome::NotTracked;
        };
        if !self.policy.keeps_count() {
            return SaveOutcome::NotTracked;
        }
        if row.saved == Some(self.count) {
            return SaveOutcome::Unchanged;
        }
        let key = row.key.as_str();
        let result = store.save(key, self.count);
        if result.is_ok()
            && let Some(row) = self.row.as_mut()
        {
            row.saved = Some(self.count);
        }
        match result {
            Ok(()) => SaveOutcome::Saved,
            Err(SkillCountStoreError::Busy) => {
                tracing::debug!(
                    session_id = Redactor::redact_text(self.row_session_id(), None),
                    "skill review count save deferred: the store is busy"
                );
                SaveOutcome::DeferredBusy
            }
            Err(error) => {
                log_store_failure(
                    "skill review count write failed",
                    self.row_session_id(),
                    &error,
                );
                SaveOutcome::Unavailable
            }
        }
    }

    /// Called BEFORE a due review starts, so a chat reopened while it runs does not start it
    /// again. The reset is saved without holding the reply; an unsaved reset stays in this
    /// process and the next turn saves it.
    pub fn restart(&mut self, store: &dyn SkillCountStore) -> SaveOutcome {
        self.count = 0;
        self.save_best_effort(store)
    }

    /// Remove the row of a deleted conversation: the row goes when its session is deleted.
    ///
    /// # Errors
    ///
    /// [`SkillCountStoreError::InvalidKey`] when the root cannot name a row (nothing is removed),
    /// and otherwise the store's failure, busy or otherwise; a caller that cannot retry logs it.
    pub fn retire(
        store: &dyn SkillCountStore,
        compression_root: &SessionId,
    ) -> Result<(), SkillCountStoreError> {
        let key = skill_count_metadata_key(compression_root.as_str())
            .map_err(SkillCountStoreError::InvalidKey)?;
        store.remove(&key)
    }

    fn row_session_id(&self) -> &str {
        self.row.as_ref().map_or("", |row| row.session_id.as_str())
    }
}

/// Agent-side facts that decide whether a short chat's skill review also saves a plain fact.
///
/// Memory has its own background review, but only after `memory_nudge_interval` user turns, so a
/// fact mentioned in a shorter chat (a new price, who handles what) was never saved. When a skill
/// review is due before that point, it may also save one plain user fact. It runs with the skill
/// review instructions unchanged plus that one exception: with the combined instructions, smaller
/// models put work conventions in memory and stopped writing skills. Memory's own review keeps its
/// schedule and its full instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct MemoryReviewGate {
    /// The session was started without memory (`--ignore-rules` still builds the store).
    pub skip_memory: bool,
    /// The session runs no background reviews at all.
    pub skip_background_review: bool,
    /// User turns the conversation has counted so far.
    pub user_turn_count: usize,
    /// User turns between two memory reviews; `0` turns memory reviews off.
    pub memory_nudge_interval: u32,
    /// The `memory` tool is available to the agent.
    pub memory_tool_available: bool,
    /// A memory store is attached.
    pub memory_store_present: bool,
    /// `MEMORY.md` is enabled: without it a saved fact would land in the user profile.
    pub memory_enabled: bool,
}

impl MemoryReviewGate {
    /// The conversation has fewer user turns than memory's own review waits for, so that one
    /// cannot have run.
    #[must_use]
    pub fn before_memory_trigger(&self) -> bool {
        self.memory_nudge_interval > 0
            && self.user_turn_count
                < usize::try_from(self.memory_nudge_interval).unwrap_or(usize::MAX)
    }

    /// Whether the skill review of a short conversation also looks at memory.
    ///
    /// Not for a session started without memory, without reviews, or without `MEMORY.md`; not
    /// after a compaction, where a resumed chat counts only the user turns that are left, so a
    /// summary carrier in the transcript disqualifies it.
    #[must_use]
    pub fn memory_joins_skill_review(&self, messages: &[Value]) -> bool {
        messages.len() <= SHORT_CONVERSATION_MESSAGES
            && !self.skip_memory
            && !self.skip_background_review
            && self.before_memory_trigger()
            && self.memory_tool_available
            && self.memory_store_present
            && self.memory_enabled
            && !messages
                .iter()
                .any(|message| classify_row(message) == RowKind::ContextSummary)
    }
}

fn log_store_failure(event: &str, session_id: &str, error: &SkillCountStoreError) {
    let error = match error {
        SkillCountStoreError::Busy => "the store is busy".to_owned(),
        SkillCountStoreError::InvalidKey(reason) => reason.to_string(),
        SkillCountStoreError::Unavailable(message) => message.clone(),
    };
    tracing::debug!(
        session_id = Redactor::redact_text(session_id, None),
        error = Redactor::redact_text(&error, None),
        "{event}"
    );
}

const GOAL_STEP: &str = "[Continuing toward your standing goal";
const CODE_CHARS: usize = 20_000;
const RECOVERY_FAILURES: usize = 2;
const CODEX_HERMES_TOOLS: &str = "mcp.hermes-tools.";

static PATCH_HEADER: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?m)^\*\*\*\s*(?:Update|Add)\s+File:\s*(.+)$").ok());
static WRITES: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(concat!(
        r#"['"][wa]b?['"]|\.write|write_|dump\("#,
        r"|\btee\b|\bsed\s+(?:-\w+\s+)*(?:-\w*i|--in-place)|\bcp\b|\bmv\b",
        r"|\bto_(?:csv|excel|feather|html|json|latex|markdown|parquet|pickle|sql|string|xml|yaml)\(",
    ))
    .ok()
});
static REDIRECTION: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?:^|[^<>=-])>{1,2}[ \t]*([^ \t;&|]+)").ok());
static TOKEN: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(r"[\w~./\\-]+").ok());
static FILE_NAME: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"^[\w-][\w.-]*\.[A-Za-z]\w{0,5}$").ok());

/// Cheap, language-neutral evidence that the last turn contains something worth learning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReviewEvidence {
    /// At least two attempts failed before the same tool succeeded.
    Recovery,
    /// A real user turn rewrote a file which an earlier turn also wrote.
    Redo,
    /// A non-review tool failed after this turn loaded a skill.
    SkillTrouble,
}

impl ReviewEvidence {
    /// Stable machine-readable evidence label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Recovery => "recovery",
            Self::Redo => "redo",
            Self::SkillTrouble => "skill_trouble",
        }
    }
}

/// Whether a user-role row is text a person sent, rather than a generated `/goal` step.
#[must_use]
pub fn user_wrote(message: &Value) -> bool {
    if !is_real_user_row(message) {
        return false;
    }
    let text = review_message_text(message.get("content"));
    !text
        .chars()
        .take(200)
        .collect::<String>()
        .contains(GOAL_STEP)
}

struct ToolInvocation {
    id: String,
    name: String,
    arguments: Value,
}

fn review_message_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(Value::as_object)
            .filter_map(|part| {
                part.get("text")
                    .or_else(|| part.get("content"))
                    .and_then(Value::as_str)
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn calls(message: &Value) -> Vec<ToolInvocation> {
    if message.get("role").and_then(Value::as_str) != Some("assistant") {
        return Vec::new();
    }
    message
        .get("tool_calls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|call| {
            let function = call.get("function").unwrap_or(call);
            let raw_name = function
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let name = raw_name
                .strip_prefix(CODEX_HERMES_TOOLS)
                .unwrap_or(raw_name);
            let name = match name {
                "exec_command" => "terminal",
                "apply_patch" => "patch",
                other => other,
            };
            let arguments = match function.get("arguments") {
                Some(Value::String(raw)) => {
                    serde_json::from_str(raw).unwrap_or_else(|_| Value::Object(Map::new()))
                }
                Some(value @ Value::Object(_)) => value.clone(),
                _ => Value::Object(Map::new()),
            };
            ToolInvocation {
                id: call
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                name: name.to_owned(),
                arguments,
            }
        })
        .collect()
}

fn base_file_name(path: &str) -> String {
    path.trim()
        .replace('\\', "/")
        .rsplit('/')
        .next()
        .unwrap_or_default()
        .to_owned()
}

fn written_files(messages: &[Value], code_writes: bool) -> BTreeSet<String> {
    let mut files = BTreeSet::new();
    for call in messages.iter().flat_map(calls) {
        if matches!(call.name.as_str(), "write_file" | "patch") {
            let changes = call
                .arguments
                .get("changes")
                .and_then(Value::as_array)
                .map_or_else(|| vec![&call.arguments], |changes| changes.iter().collect());
            files.extend(changes.into_iter().filter_map(|change| {
                change
                    .get("path")
                    .and_then(Value::as_str)
                    .map(base_file_name)
            }));
            if let (Some(pattern), Some(patch)) = (
                PATCH_HEADER.as_ref(),
                call.arguments.get("patch").and_then(Value::as_str),
            ) {
                files.extend(pattern.captures_iter(patch).filter_map(|captures| {
                    captures.get(1).map(|path| base_file_name(path.as_str()))
                }));
            }
        } else if code_writes {
            collect_code_writes(&call, &mut files);
        }
    }
    files.remove("");
    files
}

fn collect_code_writes(call: &ToolInvocation, files: &mut BTreeSet<String>) {
    let argument = match call.name.as_str() {
        "terminal" => "command",
        "execute_code" => "code",
        _ => return,
    };
    let Some(source) = call.arguments.get(argument).and_then(Value::as_str) else {
        return;
    };
    let source: String = source.chars().take(CODE_CHARS).collect();
    let parts: Vec<&str> = if call.name == "terminal" {
        source.lines().collect()
    } else {
        vec![source.as_str()]
    };
    for part in parts {
        if WRITES
            .as_ref()
            .is_none_or(|pattern| !pattern.is_match(part))
            && !has_file_redirection(part)
        {
            continue;
        }
        let candidates = TOKEN.as_ref().into_iter().flat_map(|pattern| {
            pattern
                .find_iter(part)
                .map(|token| base_file_name(token.as_str()))
        });
        files.extend(candidates.filter(|candidate| {
            FILE_NAME
                .as_ref()
                .is_some_and(|pattern| pattern.is_match(candidate))
        }));
    }
}

fn has_file_redirection(source: &str) -> bool {
    let literal = literal_positions(source);
    REDIRECTION
        .as_ref()
        .into_iter()
        .flat_map(|pattern| pattern.captures_iter(source))
        .filter(|captures| {
            captures.get(0).is_some_and(|whole| {
                whole
                    .as_str()
                    .find('>')
                    .is_some_and(|offset| !literal[whole.start() + offset])
            })
        })
        .filter_map(|captures| captures.get(1))
        .any(|target| {
            let target = target.as_str();
            target != "/dev/null" && target.parse::<f64>().is_err()
        })
}

/// Mark every byte of a shell line that the shell reads as literal text rather than
/// syntax: inside a single- or double-quoted string, or escaped outside single quotes.
/// A `>` at such a position is an `awk '$3 > 10'` comparison, not a redirection.
fn literal_positions(source: &str) -> Vec<bool> {
    let mut literal = vec![false; source.len()];
    let (mut single, mut double, mut escaped) = (false, false, false);
    for (index, character) in source.char_indices() {
        literal[index] = single || double || escaped;
        if escaped {
            escaped = false;
        } else if single {
            single = character != '\'';
        } else if double {
            match character {
                '"' => double = false,
                '\\' => escaped = true,
                _ => {}
            }
        } else {
            match character {
                '\'' => single = true,
                '"' => double = true,
                '\\' => escaped = true,
                _ => {}
            }
        }
    }
    literal
}

/// Return evidence in the last real user turn, without persisting transcript paths or contents.
#[must_use]
pub fn learnable_evidence(messages: &[Value], code_writes: bool) -> Vec<ReviewEvidence> {
    let Some(start) = messages.iter().rposition(is_real_user_row) else {
        return Vec::new();
    };
    let turn = &messages[start..];
    let mut found = BTreeSet::new();
    let written = written_files(turn, code_writes);
    if !written.is_empty()
        && user_wrote(&messages[start])
        && !written.is_disjoint(&written_files(&messages[..start], code_writes))
    {
        found.insert(ReviewEvidence::Redo);
    }
    collect_recovery_evidence(turn, &mut found);
    found.into_iter().collect()
}

fn collect_recovery_evidence(turn: &[Value], found: &mut BTreeSet<ReviewEvidence>) {
    let mut names: BTreeMap<String, String> = BTreeMap::new();
    let mut failures: BTreeMap<String, usize> = BTreeMap::new();
    let mut skill_loaded = false;
    for message in turn {
        for call in calls(message) {
            skill_loaded |= call.name == "skill_view";
            names.insert(call.id, call.name);
        }
        if message.get("role").and_then(Value::as_str) != Some("tool") {
            continue;
        }
        let id = message
            .get("tool_call_id")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let Some(name) = names.get(id) else {
            continue;
        };
        if matches!(
            name.as_str(),
            "skill_view" | "skill_manage" | "skills_list" | "memory"
        ) {
            continue;
        }
        if tool_failed(message.get("content")) {
            *failures.entry(name.clone()).or_default() += 1;
            if skill_loaded {
                found.insert(ReviewEvidence::SkillTrouble);
            }
        } else if failures.get(name).copied().unwrap_or_default() >= RECOVERY_FAILURES {
            found.insert(ReviewEvidence::Recovery);
        }
    }
}

fn tool_failed(content: Option<&Value>) -> bool {
    let Some(content) = content else {
        return false;
    };
    if content.as_str().is_some_and(|text| {
        text.starts_with("apply_patch status=failed") || text.starts_with("[error] ")
    }) {
        return true;
    }
    let object = match content {
        Value::String(text) => serde_json::from_str::<Value>(text).ok(),
        value @ Value::Object(_) => Some(value.clone()),
        _ => None,
    };
    object
        .as_ref()
        .and_then(Value::as_object)
        .is_some_and(|result| {
            result.get("success").and_then(Value::as_bool) == Some(false)
                || result.get("ok").and_then(Value::as_bool) == Some(false)
                || result.get("is_error").and_then(Value::as_bool) == Some(true)
                || result
                    .get("exit_code")
                    .and_then(Value::as_i64)
                    .is_some_and(|code| code != 0)
                || result.get("error").is_some_and(|error| {
                    !error.is_null() && error.as_str().is_none_or(|text| !text.trim().is_empty())
                })
        })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::time::{Duration, Instant};

    use hermes_core::{HermesError, SessionId};
    use serde_json::{Value, json};

    use super::{
        MAX_COMPRESSION_ROOT_LEN, MemoryReviewGate, MemorySkillCountStore, RestoreOutcome,
        ReviewEvidence, SHORT_CONVERSATION_MESSAGES, SKILL_COUNT_METADATA_PREFIX, SaveOutcome,
        SkillCountKeyError, SkillCountPolicy, SkillCountStore, SkillCountStoreError,
        SkillReviewCounter, has_file_redirection, is_busy_store_error, learnable_evidence,
        skill_count_metadata_key, user_wrote,
    };

    /// A skill review is due every `interval` model calls.
    fn policy(interval: u32) -> SkillCountPolicy {
        SkillCountPolicy {
            interval,
            persistence_enabled: true,
            background_review_enabled: true,
            skill_tool_available: true,
        }
    }

    fn session(name: &str) -> SessionId {
        SessionId(name.to_owned())
    }

    fn user(text: &str) -> Value {
        json!({"role": "user", "content": text})
    }

    fn tool_turn(id: &str, name: &str, arguments: &Value, result: &Value) -> Vec<Value> {
        let content = result
            .as_str()
            .map_or_else(|| result.to_string(), str::to_owned);
        vec![
            json!({"role": "assistant", "tool_calls": [{
                "id": id,
                "type": "function",
                "function": {"name": name, "arguments": arguments.to_string()}
            }]}),
            json!({"role": "tool", "tool_call_id": id, "content": content}),
        ]
    }

    fn repeated_write(name: &str, arguments: &Value, result: &Value) -> Vec<Value> {
        let mut messages = vec![user("first")];
        messages.extend(tool_turn("first-call", name, arguments, result));
        messages.push(user("please redo it"));
        messages.extend(tool_turn("second-call", name, arguments, result));
        messages
    }

    #[test]
    fn real_writes_openai_patches_and_codex_turns_are_redo_evidence() {
        for (name, arguments) in [
            (
                "write_file",
                json!({"path": "src/lib.rs", "content": "fixed"}),
            ),
            (
                "apply_patch",
                json!({"patch": "*** Begin Patch\n*** Update File: src/lib.rs\n*** End Patch"}),
            ),
            (
                "exec_command",
                json!({"command": "python3 -c \"from pathlib import Path; Path('src/lib.rs').write_text('x')\""}),
            ),
        ] {
            let messages = repeated_write(name, &arguments, &json!({"success": true}));
            assert_eq!(
                learnable_evidence(&messages, true),
                [ReviewEvidence::Redo],
                "{name}"
            );
        }

        let codex = repeated_write(
            "mcp.hermes-tools.apply_patch",
            &json!({"changes": [{"kind": "update", "path": "src/lib.rs"}]}),
            &json!("apply_patch status=completed, 1 change(s)"),
        );
        assert_eq!(learnable_evidence(&codex, true), [ReviewEvidence::Redo]);
    }

    #[test]
    fn comparisons_reads_and_goal_steps_are_not_learning_evidence() {
        for command in [
            "awk '$3 > 10' may.csv; python3 -c \"print(read_csv('may.csv'))\"",
            "cat config.yaml 2>/dev/null; sed -n '1,9p' app.py",
        ] {
            let messages = repeated_write(
                "terminal",
                &json!({"command": command}),
                &json!({"exit_code": 0}),
            );
            assert!(learnable_evidence(&messages, true).is_empty(), "{command}");
        }

        let mut goal = vec![user("write the report")];
        let write = json!({"path": "report.md", "content": "progress"});
        goal.extend(tool_turn(
            "one",
            "write_file",
            &write,
            &json!({"success": true}),
        ));
        goal.push(user(
            "[Thu 09:00] [Continuing toward your standing goal: write the report]",
        ));
        goal.extend(tool_turn(
            "two",
            "write_file",
            &write,
            &json!({"success": true}),
        ));
        assert!(learnable_evidence(&goal, true).is_empty());
        assert!(!user_wrote(&goal[3]));

        let mut synthetic = repeated_write(
            "write_file",
            &json!({"path": "comparison.md"}),
            &json!({"success": true}),
        );
        synthetic[3]["_todo_snapshot_synthetic"] = json!(true);
        assert!(learnable_evidence(&synthetic, true).is_empty());
    }

    #[test]
    fn only_unquoted_redirections_write_files() {
        for command in [
            "echo hi > out.txt",
            "cat a >> b.txt",
            "echo hi >'out.txt'",
            "echo \"a\">\"b.txt\"",
            "echo \"a>b\" > c.txt",
        ] {
            assert!(has_file_redirection(command), "{command}");
        }
        for command in [
            "awk '$3 > 10' may.csv",
            "awk \"$3 > 10\" may.csv",
            "python3 -c \"print(1 if x > 3 else 0)\"",
            "grep '>' notes.txt",
            "cat a 2>/dev/null",
            "echo \\> notes.txt",
        ] {
            assert!(!has_file_redirection(command), "{command}");
        }

        for command in ["echo hi > out.txt", "cat a >> b.txt"] {
            let messages = repeated_write(
                "terminal",
                &json!({"command": command}),
                &json!({"exit_code": 0}),
            );
            assert_eq!(
                learnable_evidence(&messages, true),
                [ReviewEvidence::Redo],
                "{command}"
            );
        }
    }

    #[test]
    fn repeated_failure_then_success_and_skill_trouble_are_evidence() {
        let mut messages = vec![user("make the patch work")];
        for id in ["one", "two"] {
            messages.extend(tool_turn(
                id,
                "apply_patch",
                &json!({"changes": [{"path": "a.md"}]}),
                &json!("apply_patch status=failed"),
            ));
        }
        messages.extend(tool_turn(
            "three",
            "apply_patch",
            &json!({"changes": [{"path": "a.md"}]}),
            &json!("apply_patch status=completed"),
        ));
        assert_eq!(
            learnable_evidence(&messages, true),
            [ReviewEvidence::Recovery]
        );

        let mut skill = vec![user("use the deployment skill")];
        skill.extend(tool_turn(
            "load",
            "skill_view",
            &json!({"name": "deploy"}),
            &json!({"ok": true}),
        ));
        skill.extend(tool_turn(
            "deploy",
            "terminal",
            &json!({"command": "false"}),
            &json!({"exit_code": 1}),
        ));
        assert_eq!(
            learnable_evidence(&skill, true),
            [ReviewEvidence::SkillTrouble]
        );
    }

    #[test]
    fn evidence_and_real_followups_control_short_and_long_review_cadence() {
        let mut counter = SkillReviewCounter::new(policy(10));
        counter.increment(9);
        let redo = repeated_write(
            "write_file",
            &json!({"path": "report.md"}),
            &json!({"success": true}),
        );
        assert!(counter.is_due_for(&redo));
        assert!(!counter.is_due_for(&[user("one task")]));

        let answered = vec![user("first answer"), user("use a shorter answer")];
        counter = SkillReviewCounter::new(policy(10));
        counter.increment(4);
        assert!(!counter.is_due_for(&answered));
        counter.increment(1);
        assert!(counter.is_due_for(&answered));

        let mut long = vec![user("first")];
        long.extend(
            (0..85).map(|index| json!({"role": "assistant", "content": index.to_string()})),
        );
        long.extend(redo);
        counter = SkillReviewCounter::new(policy(10));
        counter.increment(9);
        assert!(!counter.is_due_for(&long));
        counter.increment(1);
        assert!(counter.is_due_for(&long));
    }

    /// A gate where every memory precondition holds.
    fn memory_gate(user_turn_count: usize) -> MemoryReviewGate {
        MemoryReviewGate {
            skip_memory: false,
            skip_background_review: false,
            user_turn_count,
            memory_nudge_interval: 10,
            memory_tool_available: true,
            memory_store_present: true,
            memory_enabled: true,
        }
    }

    #[test]
    fn only_a_followup_without_tool_evidence_asks_before_the_review() {
        let redo = repeated_write(
            "write_file",
            &json!({"path": "report.md"}),
            &json!({"success": true}),
        );
        let answered = vec![user("write it"), user("thanks")];
        let mut long = vec![user("first")];
        long.extend(
            (0..85).map(|index| json!({"role": "assistant", "content": index.to_string()})),
        );
        long.extend(redo.clone());

        let mut counter = SkillReviewCounter::new(policy(10));
        counter.increment(5);
        assert_eq!(
            counter.review_decision_for(&answered),
            super::SkillReviewDecision {
                due: true,
                ask_first: true,
            }
        );
        assert_eq!(
            counter.review_decision_for(&redo),
            super::SkillReviewDecision {
                due: true,
                ask_first: false,
            }
        );
        counter.increment(5);
        for messages in [&answered, &redo, &long] {
            assert_eq!(
                counter.review_decision_for(messages),
                super::SkillReviewDecision {
                    due: true,
                    ask_first: false,
                }
            );
        }
        counter = SkillReviewCounter::new(policy(10));
        counter.increment(1);
        assert_eq!(
            counter.review_decision_for(&answered),
            super::SkillReviewDecision::default()
        );
    }

    #[test]
    fn a_short_chats_skill_review_joins_memory_before_its_own_trigger() {
        let gate = memory_gate(3);
        assert!(gate.before_memory_trigger());
        let chat = vec![user("the new price is 8 per seat")];
        assert!(gate.memory_joins_skill_review(&chat));

        // Memory's own trigger has run: the join is over, its fuller review owns memory.
        assert!(!memory_gate(10).memory_joins_skill_review(&chat));
        // A session started without memory, reviews, or MEMORY.md saves no facts.
        for disabled in [
            MemoryReviewGate {
                skip_memory: true,
                ..memory_gate(3)
            },
            MemoryReviewGate {
                skip_background_review: true,
                ..memory_gate(3)
            },
            MemoryReviewGate {
                memory_tool_available: false,
                ..memory_gate(3)
            },
            MemoryReviewGate {
                memory_store_present: false,
                ..memory_gate(3)
            },
            MemoryReviewGate {
                memory_enabled: false,
                ..memory_gate(3)
            },
            MemoryReviewGate {
                memory_nudge_interval: 0,
                ..memory_gate(3)
            },
        ] {
            assert!(
                !disabled.memory_joins_skill_review(&chat),
                "{disabled:?} must not join memory"
            );
        }
        // A long chat is memory's own review's territory.
        let long: Vec<Value> = (0..=SHORT_CONVERSATION_MESSAGES)
            .map(|index| user(&format!("turn {index}")))
            .collect();
        assert!(!gate.memory_joins_skill_review(&long));
    }

    #[test]
    fn an_already_compacted_chat_never_joins_memory() {
        // A resumed chat counts only the user turns that are left, so a summary carrier
        // disqualifies the join however short the transcript now reads.
        let gate = memory_gate(1);
        let mut compacted = vec![
            json!({"role": "user", "content": "summary of earlier work", "_compressed_summary": true}),
            user("continue"),
        ];
        assert!(!gate.memory_joins_skill_review(&compacted));
        compacted[0]["_compressed_summary"] = json!(false);
        assert!(gate.memory_joins_skill_review(&compacted));
    }

    #[test]
    fn reviews_due_joins_memory_only_for_a_due_short_chat_skill_review() {
        let gate = memory_gate(3);
        let single = vec![user("the new price is 8 per seat")];
        let redo = repeated_write(
            "write_file",
            &json!({"path": "report.md"}),
            &json!({"success": true}),
        );

        let mut counter = SkillReviewCounter::new(policy(10));
        counter.increment(5);
        // The memory trigger's own verdict stands alone; a skill review that is not due cannot
        // create one, and a join never pushes back memory's own fuller review.
        assert_eq!(counter.reviews_due(&gate, &single, true), (true, false));
        assert_eq!(counter.reviews_due(&gate, &single, false), (false, false));
        // A due skill review in a short chat picks memory up.
        counter.increment(5);
        assert_eq!(counter.reviews_due(&gate, &redo, false), (true, true));
        // Without the gate's preconditions the same turn reviews skills only.
        let no_memory = MemoryReviewGate {
            memory_enabled: false,
            ..gate
        };
        assert_eq!(counter.reviews_due(&no_memory, &redo, false), (false, true));
    }

    #[test]
    fn malformed_tool_arguments_do_not_create_evidence() {
        let messages = vec![
            user("inspect"),
            json!({"role": "assistant", "tool_calls": [{"id": "x", "function": {"name": "apply_patch", "arguments": "not-json"}}]}),
            json!({"role": "tool", "tool_call_id": "x", "content": null}),
        ];
        assert!(learnable_evidence(&messages, true).is_empty());
    }

    /// One stored chat: every `say` is one turn of `calls` model calls.
    struct Chat {
        store: MemorySkillCountStore,
        counter: SkillReviewCounter,
        session: SessionId,
        root: SessionId,
    }

    impl Chat {
        fn new(interval: u32, name: &str) -> Self {
            Self {
                store: MemorySkillCountStore::new(),
                counter: SkillReviewCounter::new(policy(interval)),
                session: session(name),
                root: session(name),
            }
        }

        /// Returns how many skill reviews the turn started.
        fn say(&mut self, calls: u64) -> u64 {
            self.counter.attach(&self.store, &self.session, &self.root);
            self.counter.increment(calls);
            let due = self.counter.is_due();
            if due {
                self.counter.restart(&self.store);
            } else {
                self.counter.save_best_effort(&self.store);
            }
            u64::from(due)
        }

        fn rows(&self) -> Vec<(String, u64)> {
            let key = skill_count_metadata_key(self.root.as_str()).unwrap();
            self.store
                .load(&key)
                .unwrap()
                .map_or_else(Vec::new, |value| vec![(key, value)])
        }
    }

    #[test]
    fn a_chat_resumed_before_every_turn_is_reviewed_like_one_left_open() {
        let turns = [2u64, 2, 1, 1, 1, 4, 1];
        let mut resumed = Chat::new(3, "chat");
        let mut reviews = Vec::new();
        for calls in turns {
            // Every turn is served by a new agent, as after exit and resume.
            resumed.counter = SkillReviewCounter::new(policy(3));
            reviews.push(resumed.say(calls));
        }
        assert_eq!(reviews, [0, 1, 0, 0, 1, 1, 0]);

        let mut left_open = Chat::new(3, "open");
        let mut reviews = Vec::new();
        for calls in turns {
            reviews.push(left_open.say(calls));
        }
        assert_eq!(reviews, [0, 1, 0, 0, 1, 1, 0]);
        assert_eq!(
            resumed.rows(),
            vec![(skill_count_metadata_key("chat").unwrap(), 1)]
        );
        assert_eq!(
            left_open.rows(),
            vec![(skill_count_metadata_key("open").unwrap(), 1)]
        );
    }

    #[test]
    fn the_count_follows_a_compacted_chat_but_not_a_new_one_and_goes_with_the_chat() {
        let mut chat = Chat::new(3, "chat");
        assert_eq!(chat.say(2), 0);

        // A compression continuation of "chat" keeps the count: the row is keyed by the root.
        chat.session = session("tip");
        assert_eq!(chat.say(1), 1);
        assert_eq!(chat.say(2), 0);

        // /new on the same agent: the old chat's two calls stay with the old chat.
        chat.session = session("new");
        chat.root = session("new");
        assert_eq!(chat.say(1), 0);
        let old_row = chat
            .store
            .load(&skill_count_metadata_key("chat").unwrap())
            .unwrap();
        let new_row = chat
            .store
            .load(&skill_count_metadata_key("new").unwrap())
            .unwrap();
        assert_eq!(old_row, Some(2));
        assert_eq!(new_row, Some(1));

        // The row goes when its session is deleted.
        SkillReviewCounter::retire(&chat.store, &session("new")).unwrap();
        assert_eq!(
            chat.store
                .load(&skill_count_metadata_key("new").unwrap())
                .unwrap(),
            None
        );
        assert_eq!(chat.store.len(), Some(1));
    }

    #[test]
    fn a_busy_store_does_not_hold_the_turn_and_the_restart_is_kept() {
        let mut chat = Chat::new(3, "chat");
        assert_eq!(chat.say(2), 0);
        chat.counter.attach(&chat.store, &chat.session, &chat.root);

        // Another process holds the writer lock.
        let held = chat.store.hold_writer();
        let started = Instant::now();
        let outcome = chat.counter.restart(&chat.store);
        let waited = started.elapsed();
        assert_eq!(outcome, SaveOutcome::DeferredBusy);
        drop(held);
        assert!(
            waited < Duration::from_secs(10),
            "the reply must not wait out the store's patience, waited {waited:?}"
        );
        assert_eq!(
            chat.rows(),
            vec![(skill_count_metadata_key("chat").unwrap(), 2)]
        );

        // The unsaved restart stays on the agent: the next turns save it.
        assert_eq!(chat.say(2), 0);
        assert_eq!(
            chat.rows(),
            vec![(skill_count_metadata_key("chat").unwrap(), 2)]
        );
        assert_eq!(chat.say(1), 1);
    }

    #[test]
    fn a_skill_write_restarts_the_count_for_the_next_resume() {
        let mut chat = Chat::new(3, "chat");
        assert_eq!(chat.say(2), 0);
        // The first of these two calls writes a skill, so only one call counts.
        chat.counter.attach(&chat.store, &chat.session, &chat.root);
        chat.counter.note_skill_write();
        chat.counter.increment(1);
        assert!(!chat.counter.is_due());
        chat.counter.save_best_effort(&chat.store);
        assert_eq!(chat.say(1), 0);
        chat.counter = SkillReviewCounter::new(policy(3));
        assert_eq!(chat.say(1), 1);
    }

    #[test]
    fn reviews_turned_off_store_nothing() {
        let off = [
            policy(0),
            SkillCountPolicy {
                background_review_enabled: false,
                ..policy(3)
            },
        ];
        for off_policy in off {
            let mut chat = Chat::new(3, "chat");
            chat.counter = SkillReviewCounter::new(off_policy);
            assert_eq!(
                chat.counter.attach(&chat.store, &chat.session, &chat.root),
                RestoreOutcome::NotTracked
            );
            let mut reviews = Vec::new();
            for _ in 0..3 {
                chat.counter.increment(2);
                reviews.push(chat.counter.save_best_effort(&chat.store));
            }
            assert_eq!(reviews, [SaveOutcome::NotTracked; 3]);
            assert_eq!(chat.store.len(), Some(0));
            assert_eq!(chat.store.is_empty(), Some(true));
            assert!(chat.rows().is_empty());
        }
    }

    #[test]
    fn an_unchanged_count_is_not_rewritten() {
        let mut chat = Chat::new(3, "chat");
        chat.counter.attach(&chat.store, &chat.session, &chat.root);
        chat.counter.increment(2);
        assert_eq!(
            chat.counter.save_best_effort(&chat.store),
            SaveOutcome::Saved
        );
        // The same count at the next turn exit is already in the row.
        assert_eq!(
            chat.counter.save_best_effort(&chat.store),
            SaveOutcome::Unchanged
        );
        // A changed count is written.
        chat.counter.increment(1);
        assert_eq!(
            chat.counter.save_best_effort(&chat.store),
            SaveOutcome::Saved
        );
        assert_eq!(
            chat.store
                .load(&skill_count_metadata_key("chat").unwrap())
                .unwrap(),
            Some(3)
        );
    }

    #[test]
    fn an_unreadable_store_leaves_the_in_process_count_in_place() {
        struct Unavailable;

        impl SkillCountStore for Unavailable {
            fn load(&self, _key: &str) -> Result<Option<u64>, SkillCountStoreError> {
                Err(SkillCountStoreError::Unavailable("disk offline".to_owned()))
            }
            fn save(&self, _key: &str, _value: u64) -> Result<(), SkillCountStoreError> {
                Err(SkillCountStoreError::Unavailable("disk offline".to_owned()))
            }
            fn remove(&self, _key: &str) -> Result<(), SkillCountStoreError> {
                Err(SkillCountStoreError::Unavailable("disk offline".to_owned()))
            }
        }

        let mut counter = SkillReviewCounter::new(policy(3));
        counter.increment(2);
        assert_eq!(
            counter.attach(&Unavailable, &session("chat"), &session("chat")),
            RestoreOutcome::Unavailable
        );
        assert_eq!(counter.count(), 2);
        // Nothing is tracked until a read succeeds, so a later save never touches the store.
        assert_eq!(
            counter.save_best_effort(&Unavailable),
            SaveOutcome::NotTracked
        );
        counter.increment(1);
        assert!(counter.is_due());
        assert_eq!(counter.restart(&Unavailable), SaveOutcome::NotTracked);
        assert_eq!(
            SkillReviewCounter::retire(&Unavailable, &session("chat")),
            Err(SkillCountStoreError::Unavailable("disk offline".to_owned()))
        );
    }

    #[test]
    fn a_busy_store_read_keeps_the_in_process_count_and_recovers_next_turn() {
        let store = MemorySkillCountStore::new();
        let mut first = SkillReviewCounter::new(policy(3));
        first.attach(&store, &session("chat"), &session("chat"));
        first.increment(2);
        assert_eq!(first.save_best_effort(&store), SaveOutcome::Saved);

        // The writer lock is held elsewhere when the resumed chat starts its turn.
        let held = store.hold_writer();
        let mut resumed = SkillReviewCounter::new(policy(3));
        assert_eq!(
            resumed.attach(&store, &session("chat"), &session("chat")),
            RestoreOutcome::Busy
        );
        assert_eq!(resumed.count(), 0);
        resumed.increment(1);
        assert!(!resumed.is_due(), "the stored count of 2 was not adopted");
        drop(held);

        // The next turn start reads the row and continues the conversation's count.
        assert_eq!(
            resumed.attach(&store, &session("chat"), &session("chat")),
            RestoreOutcome::Restored(2)
        );
        resumed.increment(1);
        assert!(
            resumed.is_due(),
            "the third call of the conversation is the review"
        );
    }

    #[test]
    fn busy_storage_errors_are_recognized_and_other_failures_are_not() {
        for message in [
            "database is locked",
            "database table is locked",
            "database is busy",
            "SQLITE_BUSY",
            "sqlite_locked: 5",
        ] {
            let error = HermesError::Storage(message.to_owned());
            assert!(is_busy_store_error(&error), "{message}");
            assert_eq!(
                SkillCountStoreError::from(error),
                SkillCountStoreError::Busy
            );
        }
        for error in [
            HermesError::Storage("no such table: state_meta".to_owned()),
            HermesError::Io(std::io::Error::other("permission denied")),
            HermesError::Validation("bad key".to_owned()),
        ] {
            assert!(!is_busy_store_error(&error));
            assert!(!matches!(
                SkillCountStoreError::from(error),
                SkillCountStoreError::Busy
            ));
        }
        assert!(SKILL_COUNT_METADATA_PREFIX.starts_with("skill_review.count."));
        assert_eq!(
            skill_count_metadata_key("chat"),
            Ok("skill_review.count.v1.chat".to_owned())
        );
    }

    #[test]
    fn a_compression_root_is_bounded_and_allowlisted_before_it_becomes_a_key() {
        // Regression: the root was concatenated into the key as given, so an unbounded or
        // path-like value became a storage key.
        let uuid = "0b1c2d3e-4f50-4a6b-8c7d-9e0f1a2b3c4d";
        assert_eq!(
            skill_count_metadata_key(uuid),
            Ok(format!("{SKILL_COUNT_METADATA_PREFIX}{uuid}"))
        );
        for plain in ["chat", "a.b:c_d-e", "tip"] {
            assert_eq!(
                skill_count_metadata_key(plain),
                Ok(format!("{SKILL_COUNT_METADATA_PREFIX}{plain}")),
                "{plain}"
            );
        }
        let longest = "r".repeat(MAX_COMPRESSION_ROOT_LEN);
        assert_eq!(
            skill_count_metadata_key(&longest),
            Ok(format!("{SKILL_COUNT_METADATA_PREFIX}{longest}"))
        );
        assert_eq!(MAX_COMPRESSION_ROOT_LEN, 128);

        assert_eq!(skill_count_metadata_key(""), Err(SkillCountKeyError::Empty));
        assert_eq!(
            skill_count_metadata_key(&"r".repeat(MAX_COMPRESSION_ROOT_LEN + 1)),
            Err(SkillCountKeyError::TooLong)
        );
        for unsafe_root in [
            " ",
            "a b",
            "a\tb",
            "a\nb",
            "a/b",
            "a\\b",
            "../other",
            "a\u{0}b",
            "a\u{7f}b",
            "caf\u{e9}",
            "a;b",
            "a?b",
            "a#b",
            "a=b",
        ] {
            assert_eq!(
                skill_count_metadata_key(unsafe_root),
                Err(SkillCountKeyError::UnsafeCharacter),
                "{unsafe_root:?}"
            );
        }
        for error in [
            SkillCountKeyError::Empty,
            SkillCountKeyError::TooLong,
            SkillCountKeyError::UnsafeCharacter,
        ] {
            assert!(!error.to_string().is_empty());
        }
    }

    #[test]
    fn a_root_that_cannot_name_a_row_fails_closed() {
        let mut chat = Chat::new(3, "chat");
        chat.root = session("../escape");
        // Nothing is read, nothing is tracked, and a later save stores nothing.
        assert_eq!(
            chat.counter.attach(&chat.store, &chat.session, &chat.root),
            RestoreOutcome::InvalidKey
        );
        assert_eq!(
            chat.counter.save_best_effort(&chat.store),
            SaveOutcome::NotTracked
        );
        assert_eq!(chat.store.len(), Some(0));
        assert_eq!(
            SkillReviewCounter::retire(&chat.store, &chat.root),
            Err(SkillCountStoreError::InvalidKey(
                SkillCountKeyError::UnsafeCharacter
            ))
        );
        assert_eq!(
            SkillReviewCounter::retire(&chat.store, &session("")),
            Err(SkillCountStoreError::InvalidKey(SkillCountKeyError::Empty))
        );
        // A conversation that was tracked stops being tracked when its root turns invalid.
        let mut tracked = Chat::new(3, "tracked");
        assert_eq!(tracked.say(1), 0);
        tracked.root = session(&"r".repeat(MAX_COMPRESSION_ROOT_LEN + 1));
        assert_eq!(
            tracked
                .counter
                .attach(&tracked.store, &tracked.session, &tracked.root),
            RestoreOutcome::InvalidKey
        );
        assert_eq!(
            tracked.counter.save_best_effort(&tracked.store),
            SaveOutcome::NotTracked
        );
        // The row stored before stays as it was, under its own valid key.
        assert_eq!(tracked.store.len(), Some(1));
    }

    #[test]
    fn a_busy_store_is_not_reported_as_empty() {
        // Regression: a held writer lock made `len` answer 0 and `is_empty` answer true.
        let store = MemorySkillCountStore::new();
        let key = skill_count_metadata_key("chat").unwrap();
        store.save(&key, 4).unwrap();
        assert_eq!(store.len(), Some(1));
        assert_eq!(store.is_empty(), Some(false));

        let held = store.hold_writer();
        assert_eq!(store.len(), None, "a busy store has no answer");
        assert_eq!(store.is_empty(), None, "a busy store is not empty");
        drop(held);
        assert_eq!(store.len(), Some(1));
        assert_eq!(store.is_empty(), Some(false));

        store.remove(&key).unwrap();
        assert_eq!(store.len(), Some(0));
        assert_eq!(store.is_empty(), Some(true));
    }
}
