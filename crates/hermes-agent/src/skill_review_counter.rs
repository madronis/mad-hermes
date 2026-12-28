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

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Mutex, TryLockError};

use hermes_core::{HermesError, SessionId};
use hermes_security::Redactor;

/// Prefix of the per-conversation row; the row is retired with its session.
pub const SKILL_COUNT_METADATA_PREFIX: &str = "skill_review.count.v1.";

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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::time::{Duration, Instant};

    use hermes_core::{HermesError, SessionId};

    use super::{
        MAX_COMPRESSION_ROOT_LEN, MemorySkillCountStore, RestoreOutcome,
        SKILL_COUNT_METADATA_PREFIX, SaveOutcome, SkillCountKeyError, SkillCountPolicy,
        SkillCountStore, SkillCountStoreError, SkillReviewCounter, is_busy_store_error,
        skill_count_metadata_key,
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
