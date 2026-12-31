//! Which profile a background process belongs to.
//!
//! One gateway can serve every profile from a single process registry, and an
//! API client picks its own session id, so the same task id or session key can
//! name a conversation in two profiles. A background process only counts within
//! the profile whose conversation started it.
//!
//! A profile is recorded as `<device>:<inode>|<home key>`. The directory's id
//! travels with a rename and is checkpointed with the process, so a renamed
//! profile still owns its processes once its old name belongs to a new profile,
//! also after a crash and in a managed worker. A filesystem that numbers no
//! directories records an empty id, and only the path can tell then.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex, PoisonError};

use hermes_core::HermesHome;

/// Separator between a directory id and the home key of one profile record.
const RECORD_SEPARATOR: char = '|';

/// Folder whose direct children are sibling profiles.
const PROFILES_FOLDER: &str = "profiles";

/// Pinned conversation records keyed by the Tokio task that pinned them.
///
/// A ContextVar equivalent must be task-scoped: a worker thread runs many
/// unrelated tasks, and a thread-wide pin would hand a routed subagent's jobs to
/// whichever conversation runs next on that thread.
struct ConversationPins {
    by_task: Mutex<HashMap<tokio::task::Id, String>>,
}

static CONVERSATION_PINS: LazyLock<ConversationPins> = LazyLock::new(|| ConversationPins {
    by_task: Mutex::new(HashMap::new()),
});

thread_local! {
    /// Pin used only when no Tokio task is current, so no await can interleave.
    static CONVERSATION_HOME_FALLBACK: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Restore the previous conversation profile when dropped.
///
/// The guard is created by [`pin_conversation_home`]. It remembers the task
/// that created it, so dropping it on another thread still restores the right
/// task's pin and never another task's.
pub struct ConversationHomeGuard {
    task: Option<tokio::task::Id>,
    previous: Option<String>,
}

impl Drop for ConversationHomeGuard {
    fn drop(&mut self) {
        if let Some(task) = self.task {
            let mut pins = CONVERSATION_PINS
                .by_task
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            match self.previous.take() {
                Some(previous) => {
                    let _ = pins.insert(task, previous);
                }
                None => {
                    let _ = pins.remove(&task);
                }
            }
            return;
        }
        let previous = self.previous.take();
        CONVERSATION_HOME_FALLBACK.with(|cell| {
            *cell.borrow_mut() = previous;
        });
    }
}

/// Return the directory id of `path`: `<device>:<inode>` on Unix and
/// `<volume serial number>:<file index>` on Windows, or `""` where there is
/// none to compare: the home is gone (renamed under work that outlives it),
/// this filesystem numbers no directories (inode 0), or the platform exposes
/// no stable directory identity. Only the path can tell then.
#[must_use]
pub fn directory_id(path: &Path) -> String {
    hermes_security::path::directory_identity_string(path)
}

/// The part of an id after its last colon, which a remount does not change.
fn inode_part(id: &str) -> &str {
    id.rsplit_once(':').map_or(id, |(_device, inode)| inode)
}

/// Whether two ids of one path are one directory; a remount renumbers the
/// device only.
#[must_use]
pub fn same_inode(left: &str, right: &str) -> bool {
    inode_part(left) == inode_part(right)
}

/// Split a profile record into its directory id and home key.
fn split_record(record: &str) -> (&str, &str) {
    record
        .split_once(RECORD_SEPARATOR)
        .map_or(("", record), |(directory, home)| (directory, home))
}

/// The record of the profile at `home` (default: the active one).
#[must_use]
pub fn profile_record(home: Option<&Path>) -> String {
    let key = home.map_or_else(
        || {
            HermesHome::resolve(None, None)
                .map_or_else(|_| PathBuf::new(), |active| active.root().to_path_buf())
        },
        Path::to_path_buf,
    );
    if key.as_os_str().is_empty() {
        return String::new();
    }
    format!("{}|{}", directory_id(&key), key.display())
}

/// The active profile's record, except where it is pinned: in a subagent routed
/// to another profile (its processes are the delegating conversation's, which
/// shares its session key, takes handoffs and outlives it) and in a background
/// subagent (it outlives a rename of the profile that started it).
#[must_use]
pub fn conversation_home() -> String {
    let pinned = tokio::task::try_id()
        .and_then(|task| {
            CONVERSATION_PINS
                .by_task
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(&task)
                .cloned()
        })
        .or_else(|| CONVERSATION_HOME_FALLBACK.with(|cell| cell.borrow().clone()));
    if let Some(record) = pinned.filter(|record| !record.is_empty()) {
        return record;
    }
    profile_record(None)
}

/// Keep `record` (default: the current [`conversation_home`]) while a profile
/// route rebinds the home, or while the profile's name may go to another
/// directory.
///
/// The returned guard restores the previous pin when dropped.
#[must_use]
pub fn pin_conversation_home(record: &str) -> ConversationHomeGuard {
    let pinned = if record.is_empty() {
        conversation_home()
    } else {
        record.to_owned()
    };
    let Some(task) = tokio::task::try_id() else {
        let previous = CONVERSATION_HOME_FALLBACK.with(|cell| cell.replace(Some(pinned)));
        return ConversationHomeGuard {
            task: None,
            previous,
        };
    };
    let previous = CONVERSATION_PINS
        .by_task
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(task, pinned);
    ConversationHomeGuard {
        task: Some(task),
        previous,
    }
}

/// The home of the profile `record` names, where its files go, also under a new
/// name; `None` once a recorded directory is gone and cannot be followed. A
/// record with no directory id names its path, and the active home is returned
/// when nothing was recorded.
#[must_use]
pub fn record_directory(record: &str) -> Option<PathBuf> {
    let (directory, home) = split_record(record);
    if home.is_empty() {
        return HermesHome::resolve(None, None)
            .ok()
            .map(|active| active.root().to_path_buf());
    }
    let home_path = PathBuf::from(home);
    if directory.is_empty() || same_inode(directory, &directory_id(&home_path)) {
        return Some(home_path);
    }
    let profiles = home_path.parent()?;
    if profiles.file_name()?.to_str()? != PROFILES_FOLDER {
        return None;
    }
    let entries = std::fs::read_dir(profiles).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if directory_id(&path) == directory {
            return Some(path);
        }
    }
    None
}

/// [`started_in_profile`] for the calling conversation's profile.
#[must_use]
pub fn started_in_this_profile(owner_home: &str) -> bool {
    started_in_profile(owner_home, &conversation_home())
}

/// False for a process a conversation of a profile other than `record` started.
#[must_use]
pub fn started_in_profile(owner_home: &str, record: &str) -> bool {
    same_profile(owner_home, record)
}

/// Whether what `owner` started counts as `record`'s.
///
/// A process that recorded no profile (checkpointed by an older release, or an
/// older in-memory object after an in-place update) is judged by its ids alone,
/// and so is one whose profile is gone and every process when the caller has no
/// `record`.
#[must_use]
pub fn same_profile(owner: &str, record: &str) -> bool {
    if record.is_empty() {
        return true;
    }
    let (owner_directory, owner_home) = split_record(owner);
    let (current_directory, current_home) = split_record(record);
    let same = if owner_home == current_home {
        // Unless another directory has the name now.
        owner_directory.is_empty()
            || current_directory.is_empty()
            || same_inode(owner_directory, current_directory)
    } else {
        // One directory under a new name.
        !owner_directory.is_empty() && owner_directory == current_directory
    };
    if same || Path::new(owner_home).is_dir() {
        return same;
    }
    // Nothing at the recorded path ("" is no directory either). A rename that
    // can still be followed names the one profile it belongs to.
    owner_directory.is_empty() || record_directory(owner).is_none()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::fs;

    use tempfile::tempdir;

    use super::{
        conversation_home, pin_conversation_home, profile_record, record_directory, same_inode,
        same_profile, started_in_profile,
    };

    #[test]
    fn profile_record_carries_a_directory_id_and_the_home_key() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        fs::create_dir(&home).unwrap();
        let record = profile_record(Some(&home));
        let (id, key) = record.split_once('|').unwrap();
        assert_eq!(key, home.to_str().unwrap());
        #[cfg(any(unix, windows))]
        assert!(!id.is_empty(), "a numbered directory records its id");
        #[cfg(not(any(unix, windows)))]
        assert!(id.is_empty(), "the platform records no directory id");
    }

    #[test]
    fn same_inode_compares_the_trailing_id_only() {
        assert!(same_inode("8:42", "9:42"));
        assert!(!same_inode("8:42", "9:43"));
        assert!(same_inode("", ""));
        assert!(!same_inode("8:42", ""));
    }

    #[test]
    fn empty_record_accepts_every_owner() {
        assert!(same_profile("8:42|/home/one", ""));
        assert!(same_profile("", ""));
    }

    #[test]
    fn same_home_path_with_no_ids_is_the_same_profile() {
        assert!(same_profile("|/home/one", "|/home/one"));
        assert!(same_profile("", "|/home/one"));
    }

    #[test]
    fn same_home_path_with_matching_ids_is_the_same_profile() {
        assert!(same_profile("8:42|/home/one", "8:42|/home/one"));
        assert!(same_profile("8:42|/home/one", "9:42|/home/one"));
    }

    #[test]
    fn same_home_path_with_different_ids_is_a_different_profile() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        fs::create_dir(&home).unwrap();
        let one = format!("8:42|{}", home.display());
        let two = format!("8:43|{}", home.display());
        let remounted_other = format!("9:43|{}", home.display());
        assert!(!same_profile(&one, &two));
        assert!(!same_profile(&one, &remounted_other));
    }

    #[test]
    fn one_directory_under_a_new_name_stays_the_same_profile() {
        assert!(same_profile("8:42|/home/old", "8:42|/home/new"));
        let directory = tempdir().unwrap();
        let old = directory.path().join("old");
        fs::create_dir(&old).unwrap();
        let owner = format!("8:42|{}", old.display());
        let renamed_with_other_id = format!("8:43|{}", directory.path().join("new").display());
        assert!(
            !same_profile(&owner, &renamed_with_other_id),
            "two different directory ids are never one profile"
        );
        assert!(
            !same_profile(&format!("|{}", old.display()), &renamed_with_other_id),
            "a record with no directory id names only its own path"
        );
    }

    #[test]
    fn an_unrecorded_owner_is_judged_by_its_ids_alone() {
        // No recorded profile and a recorded path that is gone: the ids decide.
        assert!(same_profile("", "8:42|/home/gone"));
        // A recorded owner whose profile is gone and cannot be followed counts.
        assert!(same_profile("8:42|/home/gone", "8:42|/home/other"));
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn a_gone_profile_that_can_be_followed_names_its_new_home() {
        let directory = tempdir().unwrap();
        let profiles = directory.path().join("profiles");
        let old = profiles.join("old");
        fs::create_dir_all(&old).unwrap();
        let record = profile_record(Some(&old));
        let new = profiles.join("new");
        fs::rename(&old, &new).unwrap();
        // The old path is gone, but the directory id still names the profile.
        assert_eq!(record_directory(&record).as_deref(), Some(new.as_path()));
        assert!(same_profile(&record, &profile_record(Some(&new))));
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn a_renamed_profile_keeps_its_jobs_when_its_old_name_is_reused() {
        let directory = tempdir().unwrap();
        let profiles = directory.path().join("profiles");
        let old = profiles.join("old");
        fs::create_dir_all(&old).unwrap();
        let record = profile_record(Some(&old));
        let new = profiles.join("new");
        fs::rename(&old, &new).unwrap();
        let reused = profiles.join("old");
        fs::create_dir(&reused).unwrap();
        let reused_record = profile_record(Some(&reused));

        assert!(
            same_profile(&record, &profile_record(Some(&new))),
            "the renamed profile still owns its jobs"
        );
        assert!(
            !same_profile(&record, &reused_record),
            "a new profile under the old name is a different owner"
        );
        assert_eq!(record_directory(&record).as_deref(), Some(new.as_path()));
    }

    #[test]
    fn record_directory_returns_the_active_home_when_nothing_was_recorded() {
        let record = String::new();
        let active = record_directory(&record).unwrap();
        assert_eq!(
            active,
            hermes_core::HermesHome::resolve(None, None).unwrap().root()
        );
    }

    #[test]
    fn record_directory_returns_the_home_when_its_id_matches() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        fs::create_dir(&home).unwrap();
        let record = profile_record(Some(&home));
        assert_eq!(record_directory(&record).as_deref(), Some(home.as_path()));
        // A record with no directory id names the path directly.
        let bare = format!("|{}", home.display());
        assert_eq!(record_directory(&bare).as_deref(), Some(home.as_path()));
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn record_directory_finds_a_renamed_profile_only_under_profiles() {
        let directory = tempdir().unwrap();
        let profiles = directory.path().join("profiles");
        let old = profiles.join("old");
        fs::create_dir_all(&old).unwrap();
        let record = profile_record(Some(&old));
        let new = profiles.join("new");
        fs::rename(&old, &new).unwrap();
        assert_eq!(record_directory(&record).as_deref(), Some(new.as_path()));

        // Outside a `profiles` folder a renamed directory cannot be followed.
        let elsewhere = directory.path().join("elsewhere");
        fs::create_dir(&elsewhere).unwrap();
        let stray = profile_record(Some(&elsewhere));
        let moved = directory.path().join("moved");
        fs::rename(&elsewhere, &moved).unwrap();
        assert_eq!(record_directory(&stray), None);
    }

    #[cfg(unix)]
    #[test]
    fn record_directory_returns_none_when_the_home_is_gone() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        fs::create_dir(&home).unwrap();
        let record = profile_record(Some(&home));
        fs::remove_dir(&home).unwrap();
        // No `profiles` parent and no matching directory id: gone.
        assert_eq!(record_directory(&record), None);
    }

    #[test]
    fn conversation_home_pins_and_restores_the_active_profile() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        fs::create_dir(&home).unwrap();
        let record = profile_record(Some(&home));
        let active = conversation_home();
        {
            let guard = pin_conversation_home(&record);
            assert_eq!(conversation_home(), record);
            drop(guard);
        }
        assert_eq!(conversation_home(), active);
        // An empty pin keeps the current conversation home.
        {
            let guard = pin_conversation_home("");
            assert_eq!(conversation_home(), active);
            drop(guard);
        }
        assert_eq!(conversation_home(), active);
    }

    #[test]
    fn nested_pins_restore_the_outer_pin() {
        let first = tempdir().unwrap();
        let second = tempdir().unwrap();
        let outer = profile_record(Some(first.path()));
        let inner = profile_record(Some(second.path()));
        let active = conversation_home();
        let outer_guard = pin_conversation_home(&outer);
        let inner_guard = pin_conversation_home(&inner);
        assert_eq!(conversation_home(), inner);
        drop(inner_guard);
        assert_eq!(conversation_home(), outer);
        drop(outer_guard);
        assert_eq!(conversation_home(), active);
    }

    #[tokio::test]
    async fn pins_are_isolated_between_concurrent_tasks() {
        let first = tempdir().unwrap();
        let second = tempdir().unwrap();
        let record_first = profile_record(Some(first.path()));
        let record_second = profile_record(Some(second.path()));
        let active = conversation_home();

        let pinned_first = record_first.clone();
        let first_task = tokio::spawn(async move {
            let _guard = pin_conversation_home(&pinned_first);
            tokio::task::yield_now().await;
            conversation_home()
        });
        let pinned_second = record_second.clone();
        let second_task = tokio::spawn(async move {
            let _guard = pin_conversation_home(&pinned_second);
            tokio::task::yield_now().await;
            conversation_home()
        });

        assert_eq!(first_task.await.unwrap(), record_first);
        assert_eq!(second_task.await.unwrap(), record_second);
        assert_eq!(
            conversation_home(),
            active,
            "one task's pin never reaches another task"
        );
    }

    #[test]
    fn started_in_profile_delegates_to_same_profile() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        fs::create_dir(&home).unwrap();
        let record = profile_record(Some(&home));
        assert!(started_in_profile(&record, &record));
        assert!(
            started_in_profile(&record, ""),
            "a caller with no recorded profile sees every process"
        );
        let other = profile_record(Some(&directory.path().join("other")));
        assert!(!started_in_profile(&record, &other));
    }

    #[cfg(unix)]
    #[test]
    fn a_remounted_home_keeps_its_inode_and_profile() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        fs::create_dir(&home).unwrap();
        let record = profile_record(Some(&home));
        let (id, key) = record.split_once('|').unwrap();
        // A remount renumbers the device only; the inode still matches.
        let remounted = format!("999:{}|{key}", id.rsplit(':').next().unwrap());
        assert!(same_profile(&record, &remounted));
        assert!(fs::metadata(key).is_ok());
    }
}
