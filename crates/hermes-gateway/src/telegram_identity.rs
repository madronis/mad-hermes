//! The ids one Telegram group is known by after it becomes a supergroup.
//!
//! Ports upstream `gateway/telegram_identity.py`:
//!
//! - Telegram's own `migrate_to_chat_id` statement in the old chat records
//!   `old id -> new id` in one install-wide JSON file (`migrate_from_chat_id`
//!   in the new chat is ignored).
//! - Deliveries to the old id follow it, and a conversation continued under
//!   the new id keeps the session key it had under the old one unless the new
//!   key already exists and the old conversation is not waiting for an answer.
//! - Allowlists, profile routes, and per-chat settings keep meaning exactly the
//!   ids written in them; this map never widens admission.
//! - Message ids from the two chats number separately, so a moved message id
//!   carries the chat it belongs to and a bare id is never followed.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};

use serde_json::Value;

/// Filename shared by every profile of one install.
pub const TELEGRAM_MIGRATIONS_FILENAME: &str = "telegram_chat_migrations.json";

/// The root where the install-wide migration file lives.
///
/// Honors `HERMES_HOME` first, then the user's `.hermes` directory, then a
/// `.hermes` directory in the current working tree. No home path is
/// hardcoded.
#[must_use]
pub fn default_migrations_root() -> PathBuf {
    if let Some(root) = std::env::var_os("HERMES_HOME").filter(|value| !value.is_empty()) {
        return PathBuf::from(root);
    }
    if let Some(home) = std::env::var_os("HOME").filter(|value| !value.is_empty()) {
        return PathBuf::from(home).join(".hermes");
    }
    PathBuf::from(".hermes")
}

/// Path of the migration map under one root.
#[must_use]
pub fn migrations_path(root: &Path) -> PathBuf {
    root.join(TELEGRAM_MIGRATIONS_FILENAME)
}

/// Read `{old id: new id}` tolerantly from one root.
///
/// A missing, malformed, or non-object file reads as empty so a legacy or
/// concurrently-written file never breaks routing.
#[must_use]
pub fn migrated_chats_in(root: &Path) -> BTreeMap<String, i64> {
    let Ok(raw) = std::fs::read_to_string(migrations_path(root)) else {
        return BTreeMap::new();
    };
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    let Ok(value) = serde_json::from_str::<Value>(raw) else {
        return BTreeMap::new();
    };
    let Some(object) = value.as_object() else {
        return BTreeMap::new();
    };
    let mut moved = BTreeMap::new();
    for (old, new) in object {
        let new_id = new.as_i64().or_else(|| {
            new.as_str()
                .and_then(|text| text.trim().parse::<i64>().ok())
        });
        if let (Ok(old_id), Some(new_id)) = (old.trim().parse::<i64>(), new_id)
            && is_valid_migration_pair(old_id, new_id)
        {
            moved.insert(old_id.to_string(), new_id);
        }
    }
    moved
}

/// Read the install-wide migration map.
#[must_use]
pub fn migrated_chats() -> BTreeMap<String, i64> {
    migrated_chats_in(&default_migrations_root())
}

/// Record that Telegram moved group `old` to supergroup `new`.
///
/// Idempotent when the pair is already stored. Another process saving its own
/// pair is serialized by the process-local path mutex and the OS advisory lock
/// on `<migrations path>.lock`; the file is replaced atomically. The kernel
/// releases the advisory lock when a writer exits, crashed or not, so no
/// leftover lock file can wedge later writes.
///
/// # Errors
///
/// Returns an I/O error when the root directory cannot be created, the OS
/// lock cannot be acquired, or the temporary file cannot be written or
/// renamed.
pub fn remember_migration(root: &Path, old: &str, new: i64) -> io::Result<()> {
    let old = old.trim();
    let Ok(old_id) = old.parse::<i64>() else {
        return Ok(());
    };
    if !is_valid_migration_pair(old_id, new) {
        return Ok(());
    }
    let old_key = old_id.to_string();
    if migrated_chats_in(root).get(&old_key) == Some(&new) {
        return Ok(());
    }
    std::fs::create_dir_all(root)?;
    let path = migrations_path(root);
    // The whole read-merge-write-rename cycle runs under both locks: the
    // process-local per-path mutex serializes writers inside this process
    // (including the shared temp-file name), and the OS advisory lock on
    // `<path>.lock` serializes writers across processes. The lock file is
    // never removed; a crashed writer's kernel lock dies with it.
    let process_lock = hermes_core::config::config_file_lock(&path);
    let _process_guard = process_lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _os_guard = hermes_core::config::config_file_os_lock(&path)
        .map_err(|error| io::Error::other(error.to_string()))?;
    let mut moved = migrated_chats_in(root);
    if moved.contains_key(&old_key) {
        return Ok(());
    }
    moved.insert(old_key.clone(), new);
    tracing::warn!(
        old_chat_id = old_key,
        new_chat_id = new,
        "Telegram group became supergroup; deliveries to the old id follow it, while allowlists and profile routes keep exact ids"
    );
    let body = serde_json::to_vec(&moved).map_err(io::Error::other)?;
    let temp = root.join(format!(
        "{TELEGRAM_MIGRATIONS_FILENAME}.{}.tmp",
        std::process::id()
    ));
    let write_result = (|| -> io::Result<()> {
        let mut file = std::fs::File::create(&temp)?;
        file.write_all(&body)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(error) = write_result {
        let _ = std::fs::remove_file(&temp);
        return Err(error);
    }
    if let Err(error) = std::fs::rename(&temp, &path) {
        let _ = std::fs::remove_file(&temp);
        return Err(error);
    }
    Ok(())
}

/// Every id one chat is known by, current id first.
///
/// Only Telegram negative chat ids (groups/supergroups) follow migrations;
/// non-Telegram platforms and positive/private ids return the id unchanged.
/// Allowlist and profile-route checks must not use this: they mean the exact
/// ids written in them.
#[must_use]
pub fn known_chat_ids_in(root: &Path, platform: &str, chat_id: Option<&str>) -> Vec<String> {
    let Some(chat_id) = chat_id.map(str::trim).filter(|id| !id.is_empty()) else {
        return Vec::new();
    };
    if !platform.trim().eq_ignore_ascii_case("telegram") || !chat_id.starts_with('-') {
        return vec![chat_id.to_owned()];
    }
    let moved = migrated_chats_in(root);
    let current = moved
        .get(chat_id)
        .map_or_else(|| chat_id.to_owned(), i64::to_string);
    let mut ids = vec![current.clone()];
    for (old, new) in &moved {
        if new.to_string() == current && !ids.iter().any(|known| known == old) {
            ids.push(old.clone());
        }
    }
    ids
}

/// Every id one chat is known by, using the install-wide migration file.
#[must_use]
pub fn known_chat_ids(platform: &str, chat_id: Option<&str>) -> Vec<String> {
    known_chat_ids_in(&default_migrations_root(), platform, chat_id)
}

/// Pending-answer state of one conversation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PendingAnswerState {
    /// A clarify question (including choice prompts) is waiting for text.
    pub has_clarify: bool,
    /// A blocking approval gate is waiting for text.
    pub has_blocking_approval: bool,
    /// A slash confirmation is waiting for text.
    pub has_slash_confirm: bool,
}

impl PendingAnswerState {
    /// Whether any question, approval, or confirmation can still be answered
    /// by text in this conversation.
    #[must_use]
    pub const fn awaits_answer(self) -> bool {
        self.has_clarify || self.has_blocking_approval || self.has_slash_confirm
    }
}

/// Session key of one conversation, following a migrated group's old id.
///
/// The key is built for `chat_id`; when Telegram later moved that chat, the
/// new id keeps the old conversation's key unless the new key already exists
/// in `route_keys` and the old conversation is not waiting for an answer.
/// The source itself keeps the chat its message ids belong to.
pub fn conversation_key_in(
    root: &Path,
    platform: &str,
    chat_id: &str,
    route_keys: &BTreeSet<String>,
    awaits_answer: impl FnOnce(&str) -> bool,
    build: impl Fn(&str) -> String,
) -> String {
    let known = known_chat_ids_in(root, platform, Some(chat_id));
    conversation_key_from_known(&known, chat_id, route_keys, awaits_answer, build)
}

/// Session key of one conversation from its already-resolved known ids.
///
/// The same resolution as [`conversation_key_in`] for a caller that already
/// read the migration map, so the chat family is weighed exactly once.
pub fn conversation_key_from_known(
    known: &[String],
    chat_id: &str,
    route_keys: &BTreeSet<String>,
    awaits_answer: impl FnOnce(&str) -> bool,
    build: impl Fn(&str) -> String,
) -> String {
    let key = build(chat_id);
    if known.len() <= 1 || known.first().map(String::as_str) != Some(chat_id) {
        return key;
    }
    let Some(old_id) = known.get(1) else {
        return key;
    };
    let old_key = build(old_id);
    if route_keys.contains(&key) && !awaits_answer(&old_key) {
        key
    } else {
        old_key
    }
}

/// Session key of one conversation using the install-wide migration file.
pub fn conversation_key(
    platform: &str,
    chat_id: &str,
    route_keys: &BTreeSet<String>,
    awaits_answer: impl FnOnce(&str) -> bool,
    build: impl Fn(&str) -> String,
) -> String {
    conversation_key_in(
        &default_migrations_root(),
        platform,
        chat_id,
        route_keys,
        awaits_answer,
        build,
    )
}

/// Message id that remembers which chat it belongs to.
///
/// The two chats number messages separately, so a caller may still name the
/// old chat while handling a message from the new one. A bare string id has
/// lost that context and is never followed to the new chat.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MovedMessageId {
    /// The message id text.
    pub id: String,
    /// The chat the message actually belongs to.
    pub chat_id: String,
}

impl MovedMessageId {
    /// Construct a chat-carrying message id.
    #[must_use]
    pub fn new(id: impl Into<String>, chat_id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            chat_id: chat_id.into(),
        }
    }

    /// The id as a plain string, keeping no chat information.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.id
    }
}

impl fmt::Display for MovedMessageId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.id)
    }
}

/// The chat `message_id` is in, for a caller that knows it under `chat_id`.
///
/// A value carrying its own chat returns that chat; a plain id that lost its
/// chat stays under the caller's `chat_id` and is never followed.
#[must_use]
pub fn message_chat(chat_id: &str, message_id: Option<&MovedMessageId>) -> String {
    message_id
        .map_or(chat_id, |moved| moved.chat_id.as_str())
        .to_owned()
}

/// The destination supergroup chat id a Telegram migration service message carries.
#[must_use]
pub fn migration_target(migrate_to_chat_id: Option<i64>) -> Option<i64> {
    migrate_to_chat_id.filter(|id| is_supergroup_id(*id))
}

const SUPERGROUP_ID_PREFIX: &str = "-100";
const BASIC_GROUP_ID_FLOOR: i64 = -1_000_000_000_000;

fn is_basic_group_id(chat_id: i64) -> bool {
    chat_id < 0
        && chat_id > BASIC_GROUP_ID_FLOOR
        && !chat_id.to_string().starts_with(SUPERGROUP_ID_PREFIX)
}

fn is_supergroup_id(chat_id: i64) -> bool {
    if chat_id >= -1000 {
        return false;
    }
    let text = chat_id.to_string();
    text.starts_with(SUPERGROUP_ID_PREFIX) && text.len() > SUPERGROUP_ID_PREFIX.len()
}

fn is_valid_migration_pair(old: i64, new: i64) -> bool {
    old != new && is_basic_group_id(old) && is_supergroup_id(new)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::Arc;

    use tempfile::tempdir;

    use super::*;

    #[test]
    fn migration_file_round_trips_and_tolerates_a_bom() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        assert!(migrated_chats_in(root).is_empty());
        remember_migration(root, "-5001", -1_000_001).unwrap();
        remember_migration(root, "-5002", -1_000_001).unwrap();
        assert_eq!(migrated_chats_in(root).get("-5001"), Some(&-1_000_001_i64));
        assert_eq!(migrated_chats_in(root).get("-5002"), Some(&-1_000_001_i64));
        // Repeating an existing pair is a no-op, and conflicting remaps or
        // invalid basic-group/supergroup pairs are ignored.
        remember_migration(root, "-5001", -1_000_001).unwrap();
        remember_migration(root, "-5001", -1_000_002).unwrap();
        remember_migration(root, "-1000001", -1_000_002).unwrap();
        remember_migration(root, "12345", -1_000_002).unwrap();
        assert_eq!(migrated_chats_in(root).get("-5001"), Some(&-1_000_001_i64));
        assert!(!migrated_chats_in(root).contains_key("-1000001"));
        assert!(!migrated_chats_in(root).contains_key("12345"));
        // A BOM-prefixed file still reads.
        let body = std::fs::read_to_string(migrations_path(root)).unwrap();
        std::fs::write(migrations_path(root), format!("\u{feff}{body}")).unwrap();
        assert_eq!(migrated_chats_in(root).get("-5001"), Some(&-1_000_001_i64));
        // Malformed files never break routing.
        std::fs::write(migrations_path(root), "{not json").unwrap();
        assert!(migrated_chats_in(root).is_empty());
    }

    #[test]
    fn known_chat_ids_return_the_current_id_first_then_old_ids() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        remember_migration(root, "-5001", -1_000_001).unwrap();
        remember_migration(root, "-5002", -1_000_001).unwrap();
        assert_eq!(
            known_chat_ids_in(root, "telegram", Some("-5001")),
            vec!["-1000001", "-5001", "-5002"]
        );
        assert_eq!(
            known_chat_ids_in(root, "telegram", Some("-1000001")),
            vec!["-1000001", "-5001", "-5002"]
        );
        // Non-Telegram platforms and private chats are never widened.
        assert_eq!(
            known_chat_ids_in(root, "slack", Some("-5001")),
            vec!["-5001"]
        );
        assert_eq!(
            known_chat_ids_in(root, "telegram", Some("12345")),
            vec!["12345"]
        );
        assert_eq!(
            known_chat_ids_in(root, "telegram", Some("-999")),
            vec!["-999"]
        );
        assert_eq!(
            known_chat_ids_in(root, "telegram", None),
            Vec::<String>::new()
        );
    }

    #[test]
    fn a_migrated_group_continues_its_old_conversation_unless_the_new_one_exists() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        remember_migration(root, "-5001", -1_000_001).unwrap();
        let build = |chat: &str| format!("telegram-{chat}");
        let empty_routes = BTreeSet::new();
        // A message in the new supergroup follows the old conversation key.
        assert_eq!(
            conversation_key_in(
                root,
                "telegram",
                "-1000001",
                &empty_routes,
                |_| false,
                build
            ),
            "telegram--5001"
        );
        // A message still addressed to the old id keeps its key.
        assert_eq!(
            conversation_key_in(root, "telegram", "-5001", &empty_routes, |_| false, build),
            "telegram--5001"
        );
        // Once a conversation already exists under the new key, it stays there.
        let routes = BTreeSet::from(["telegram--1000001".to_owned(), "telegram--5001".to_owned()]);
        assert_eq!(
            conversation_key_in(root, "telegram", "-1000001", &routes, |_| false, build),
            "telegram--1000001"
        );
        // ...unless the old conversation is still waiting for an answer.
        assert_eq!(
            conversation_key_in(root, "telegram", "-1000001", &routes, |_| true, build),
            "telegram--5001"
        );
        // A chat that never migrated is untouched.
        assert_eq!(
            conversation_key_in(root, "telegram", "-555", &routes, |_| false, build),
            "telegram--555"
        );
        let pending = PendingAnswerState {
            has_slash_confirm: true,
            ..PendingAnswerState::default()
        };
        assert!(pending.awaits_answer());
        assert!(!PendingAnswerState::default().awaits_answer());
    }

    #[test]
    fn a_moved_message_id_keeps_its_chat_and_a_bare_id_is_never_followed() {
        let moved = MovedMessageId::new("42", "-1000001");
        assert_eq!(moved.to_string(), "42");
        assert_eq!(moved.as_str(), "42");
        assert_eq!(message_chat("-5001", Some(&moved)), "-1000001");
        assert_eq!(message_chat("-5001", None), "-5001");
        assert_eq!(migration_target(Some(-1_000_001)), Some(-1_000_001));
        assert_eq!(migration_target(Some(-5001)), None);
        assert_eq!(migration_target(Some(0)), None);
        assert_eq!(migration_target(None), None);
    }

    #[test]
    fn a_leftover_unlocked_lock_file_never_wedges_a_writer() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let lock_path = root.join(format!("{TELEGRAM_MIGRATIONS_FILENAME}.lock"));
        // A writer that crashed leaves the lock file behind, but its kernel
        // lock died with the process: the file is only an unlocked inode.
        std::fs::write(&lock_path, b"not a lock").unwrap();
        remember_migration(root, "-5001", -1_000_001).unwrap();
        assert_eq!(migrated_chats_in(root).get("-5001"), Some(&-1_000_001_i64));
        assert!(
            lock_path.exists(),
            "the lock file stays; the kernel lock, not its removal, guards writers"
        );
        // The same leftover file keeps guarding nothing on the next write.
        remember_migration(root, "-5002", -1_000_001).unwrap();
        assert_eq!(migrated_chats_in(root).get("-5002"), Some(&-1_000_001_i64));
        // A corrupted migration file still reads as empty and is replaced.
        std::fs::write(migrations_path(root), "{not json").unwrap();
        remember_migration(root, "-5003", -1_000_003).unwrap();
        assert_eq!(migrated_chats_in(root).get("-5003"), Some(&-1_000_003_i64));
    }

    #[test]
    fn live_writers_serialize_through_the_os_lock() {
        let dir = tempdir().unwrap();
        let root = Arc::new(dir.path().to_path_buf());
        let path = migrations_path(&root);
        let guard = hermes_core::config::config_file_os_lock(&path).unwrap();
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let writer_done = Arc::clone(&done);
        let writer_root = Arc::clone(&root);
        let writer = std::thread::spawn(move || {
            remember_migration(&writer_root, "-5001", -1_000_001).unwrap();
            writer_done.store(true, std::sync::atomic::Ordering::Release);
        });
        // The blocked writer makes no progress while the OS lock is held.
        for _ in 0..50 {
            if done.load(std::sync::atomic::Ordering::Acquire) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(
            !done.load(std::sync::atomic::Ordering::Acquire),
            "the writer ran while the migration map was locked"
        );
        drop(guard);
        writer.join().unwrap();
        assert!(done.load(std::sync::atomic::Ordering::Acquire));
        assert_eq!(migrated_chats_in(&root).get("-5001"), Some(&-1_000_001_i64));
    }
}
