//! A gateway's own reason for refusing to start, left for the client that asked for the start.
//!
//! A service manager keeps a start's exit to itself, and a dead child says only that it died, so
//! the refusing gateway writes its reason to `<home>/logs/gateway-start-refusal.json`. Only a
//! refusal every start of that build repeats belongs here: a client that reads one stops waiting.
//! A record explains the starts asked for before it was written, never a later failure, so
//! nothing has to delete it.
//!
//! The record fails closed on every path: a symbolic link as the home, the `logs` directory,
//! or the record itself is refused for both writing and reading, a record larger than
//! [`MAX_START_REFUSAL_BYTES`] is neither written nor read, and a time that is not finite
//! never becomes a verdict.

#![forbid(unsafe_code)]

use std::io;
use std::path::{Path, PathBuf};

#[cfg(unix)]
use hermes_core::paths::PinnedDirectory;
use hermes_security::PathPolicy;
use serde::{Deserialize, Serialize};

/// Name of the refusal record inside `<home>/logs`.
pub const GATEWAY_START_REFUSAL_FILENAME: &str = "gateway-start-refusal.json";

/// Largest refusal record accepted; a bigger one is neither written nor read.
pub const MAX_START_REFUSAL_BYTES: usize = 16 * 1024;

/// Where to read how to return to the release that wrote a saved state.
pub const ROLLBACK_DOCS_URL: &str = "https://github.com/madronis/mad-hermes#upgrading";

/// A gateway's own reason for refusing to start.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StartRefusal {
    /// Short, stable cause a client can branch on.
    pub reason_code: String,
    /// What went wrong, in the gateway's words, ending with the way back.
    pub detail: String,
}

/// The record on disk: a [`StartRefusal`] under the time it was written.
#[derive(Serialize, Deserialize)]
struct RefusalRecord {
    at: f64,
    reason_code: String,
    detail: String,
}

/// What to do about a store this build refuses to take over.
///
/// An unreadable writer stamp blocks no feature, and every build with the check refuses it: only
/// a restore helps.
#[must_use]
pub fn saved_state_way_back(blocking_features: &[&str]) -> String {
    let back = if blocking_features.is_empty() {
        "Restore"
    } else {
        "Go back to the release that wrote this saved state to finish or cancel that work, \
         or restore"
    };
    format!("{back} the state from before the update: {ROLLBACK_DOCS_URL}")
}

/// Path of the refusal record under `home`.
#[must_use]
pub fn start_refusal_path(home: &Path) -> PathBuf {
    home.join("logs").join(GATEWAY_START_REFUSAL_FILENAME)
}

/// Record why the gateway holding `home` refused to start, stamped with the current time.
pub fn record_start_refusal(home: &Path, reason_code: &str, detail: &str) {
    record_start_refusal_at(
        home,
        reason_code,
        detail,
        crate::server::now_epoch_seconds(),
    );
}

/// Record why the gateway holding `home` refused to start, stamped at `at_secs` epoch seconds.
///
/// Best effort: the boot already fails with the refusal itself. A `home`, `logs` directory, or
/// record that is a symbolic link is refused, and so is a timestamp that is not finite or a
/// record larger than [`MAX_START_REFUSAL_BYTES`]; every failure is logged at debug level and
/// otherwise ignored.
pub fn record_start_refusal_at(home: &Path, reason_code: &str, detail: &str, at_secs: f64) {
    if !at_secs.is_finite() {
        tracing::debug!(
            home = %home.display(),
            "not recording a gateway start refusal without a finite timestamp"
        );
        return;
    }
    if let Err(error) = write_refusal(home, reason_code, detail, at_secs) {
        tracing::debug!(
            home = %home.display(),
            %error,
            "could not record why the gateway refused to start"
        );
    }
}

/// Leave the refusal of a boot for saved state this build cannot read in every home it held.
///
/// A client of any of these homes saw that profile's gateway starting and asks there why it
/// went. Every copy carries the same reason, detail, and timestamp.
pub fn record_refused_boot(
    homes: &[&Path],
    launch_home: &Path,
    reason_code: &str,
    verdict_reason: &str,
    blocking_features: &[&str],
) {
    let detail = format!(
        "this version of Hermes cannot use {}: {verdict_reason}. {}",
        launch_home.join("state.db").display(),
        saved_state_way_back(blocking_features)
    );
    let at_secs = crate::server::now_epoch_seconds();
    for home in homes {
        record_start_refusal_at(home, reason_code, &detail, at_secs);
    }
}

/// The refusal recorded for `home` since `asked_at` epoch seconds, else `None`.
#[must_use]
pub fn start_refusal_since(home: &Path, asked_at: f64) -> Option<StartRefusal> {
    start_refusal_since_at(home, asked_at, crate::server::now_epoch_seconds())
}

/// The refusal recorded for `home` since `asked_at` and no later than `now_secs`, else `None`.
///
/// The record fails closed: a symbolic link on its path, a record larger than
/// [`MAX_START_REFUSAL_BYTES`], malformed content, or a time that is not finite yields `None`.
#[must_use]
pub fn start_refusal_since_at(home: &Path, asked_at: f64, now_secs: f64) -> Option<StartRefusal> {
    if !asked_at.is_finite() || !now_secs.is_finite() {
        return None;
    }
    let record = read_refusal_record(home)?;
    // A clock set back leaves an old record in the future: that one is not this start's either.
    (asked_at..=now_secs)
        .contains(&record.at)
        .then_some(StartRefusal {
            reason_code: record.reason_code,
            detail: record.detail,
        })
}

/// The refusal recorded in the first `(home, asked_at)` pair of `waiting` that recorded one.
#[must_use]
pub fn recorded_refusal(waiting: &[(&Path, f64)]) -> Option<StartRefusal> {
    recorded_refusal_at(waiting, crate::server::now_epoch_seconds())
}

/// The refusal recorded in the first `(home, asked_at)` pair of `waiting` that recorded one by
/// `now_secs`.
#[must_use]
pub fn recorded_refusal_at(waiting: &[(&Path, f64)], now_secs: f64) -> Option<StartRefusal> {
    waiting
        .iter()
        .find_map(|(home, asked_at)| start_refusal_since_at(home, *asked_at, now_secs))
}

/// Serialize the refusal JSON and enforce the size bound before touching disk.
fn serialize_refusal(reason_code: &str, detail: &str, at_secs: f64) -> io::Result<Vec<u8>> {
    let record = RefusalRecord {
        at: at_secs,
        reason_code: reason_code.to_owned(),
        detail: detail.to_owned(),
    };
    let bytes = serde_json::to_vec(&record).map_err(io::Error::other)?;
    if bytes.len() > MAX_START_REFUSAL_BYTES {
        return Err(io::Error::other(
            "the gateway start refusal exceeds its size limit and is not recorded",
        ));
    }
    Ok(bytes)
}

/// Serialize the refusal and replace the record under `home/logs` with it.
#[cfg(unix)]
fn write_refusal(home: &Path, reason_code: &str, detail: &str, at_secs: f64) -> io::Result<()> {
    let bytes = serialize_refusal(reason_code, detail, at_secs)?;
    let logs_fd = open_writable_logs_dir_unix(home)?;
    PathPolicy::write_atomic_in_dir(&logs_fd, GATEWAY_START_REFUSAL_FILENAME, &bytes)
}

/// Open `home/logs` as a single descriptor-chained `OwnedFd` on Unix, creating `logs`
/// owner-only via `mkdirat` on the pinned `home` descriptor when absent and opening it
/// via `openat(root_dir, "logs", O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)` so even a
/// concurrent swap after `AlreadyExists` fails closed.
#[cfg(unix)]
fn open_writable_logs_dir_unix(home: &Path) -> io::Result<std::os::fd::OwnedFd> {
    use std::os::fd::OwnedFd;
    use std::os::unix::fs::MetadataExt as _;

    let home_fd = PathPolicy::open_existing_dir_nofollow(home).map_err(io::Error::other)?;
    let home_file = std::fs::File::from(home_fd);
    let home_meta = home_file.metadata()?;
    let _home_keepalive = OwnedFd::from(home_file);

    let policy = PathPolicy::new(home).map_err(io::Error::other)?;
    let (root_fd, _) = policy.open_dir(policy.root()).map_err(io::Error::other)?;
    let root_file = std::fs::File::from(root_fd);
    let root_meta = root_file.metadata()?;
    let root_fd = OwnedFd::from(root_file);
    if (home_meta.dev(), home_meta.ino()) != (root_meta.dev(), root_meta.ino()) {
        return Err(symlink_refusal("Hermes home", home));
    }

    if let Err(create_err) = PathPolicy::mkdir_private_at(&root_fd, "logs")
        && create_err.kind() != io::ErrorKind::AlreadyExists
    {
        return Err(create_err);
    }

    let (logs_fd, _) = policy
        .open_dir(&policy.root().join("logs"))
        .map_err(io::Error::other)?;
    Ok(logs_fd)
}

/// Serialize the refusal and replace the record under `home/logs` with it via `PathPolicy`.
#[cfg(not(unix))]
fn write_refusal(home: &Path, reason_code: &str, detail: &str, at_secs: f64) -> io::Result<()> {
    let bytes = serialize_refusal(reason_code, detail, at_secs)?;
    let meta = std::fs::symlink_metadata(home)?;
    if PathPolicy::metadata_is_link_or_reparse(&meta) {
        return Err(symlink_refusal("Hermes home", home));
    }
    if !meta.is_dir() {
        return Err(io::Error::other(format!(
            "refusing {} as Hermes home: it is not a directory",
            home.display()
        )));
    }
    let policy = PathPolicy::new(home).map_err(io::Error::other)?;
    let target = policy
        .root()
        .join("logs")
        .join(GATEWAY_START_REFUSAL_FILENAME);
    policy
        .write_atomic(&target, &bytes, true)
        .map_err(io::Error::other)
}

/// Read the record under `home`: bounded, and never through a symbolic link.
#[cfg(unix)]
fn read_refusal_record(home: &Path) -> Option<RefusalRecord> {
    let pinned_home = PinnedDirectory::open_nofollow(home)?;
    let pinned_logs = pinned_home.open_subdirectory_nofollow("logs")?;
    let bytes = pinned_logs
        .read_regular_file_bounded(GATEWAY_START_REFUSAL_FILENAME, MAX_START_REFUSAL_BYTES)?;
    parse_record(&bytes)
}

/// Read the record under `home` through `PathPolicy`: bounded and reparse-safe.
#[cfg(not(unix))]
fn read_refusal_record(home: &Path) -> Option<RefusalRecord> {
    use std::io::Read as _;

    let home_meta = std::fs::symlink_metadata(home).ok()?;
    if PathPolicy::metadata_is_link_or_reparse(&home_meta) || !home_meta.is_dir() {
        return None;
    }
    let policy = PathPolicy::new(home).ok()?;
    let target = policy
        .root()
        .join("logs")
        .join(GATEWAY_START_REFUSAL_FILENAME);
    let file = policy.open_read(&target).ok()?;
    let limit = u64::try_from(MAX_START_REFUSAL_BYTES + 1).unwrap_or(u64::MAX);
    let mut bytes = Vec::new();
    let read = file.take(limit).read_to_end(&mut bytes).ok()?;
    if read > MAX_START_REFUSAL_BYTES {
        return None;
    }
    parse_record(&bytes)
}

fn symlink_refusal(what: &str, path: &Path) -> io::Error {
    io::Error::other(format!("refusing symlinked {what}: {}", path.display()))
}

/// Decode a record, tolerating a leading byte order mark, and refuse one at a time that is not
/// finite.
fn parse_record(bytes: &[u8]) -> Option<RefusalRecord> {
    let text = std::str::from_utf8(bytes).ok()?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let record: RefusalRecord = serde_json::from_str(text).ok()?;
    record.at.is_finite().then_some(record)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};

    use tempfile::{TempDir, tempdir};

    use super::*;

    /// A time far in the past, so that a test's own wall clock never matters.
    const WRITTEN: f64 = 1_700_000_000.5;
    const ASKED: f64 = WRITTEN - 60.0;
    const NOW: f64 = WRITTEN + 60.0;
    const CODE: &str = "incompatible_saved_state";
    const DETAIL: &str = "cannot read saved state";

    /// An existing home without a `logs` directory, in a directory of its own.
    fn fixture() -> (TempDir, PathBuf) {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        fs::create_dir(&home).unwrap();
        (directory, home)
    }

    fn refusal(reason_code: &str, detail: &str) -> StartRefusal {
        StartRefusal {
            reason_code: reason_code.to_owned(),
            detail: detail.to_owned(),
        }
    }

    /// Write the record file itself, bypassing the recording functions.
    fn write_record(home: &Path, contents: impl AsRef<[u8]>) {
        fs::create_dir_all(home.join("logs")).unwrap();
        fs::write(start_refusal_path(home), contents).unwrap();
    }

    /// The sorted names of the entries in `home/logs`, or empty when `logs` does not exist.
    fn logs_entries(home: &Path) -> Vec<String> {
        let entries = match fs::read_dir(home.join("logs")) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Vec::new(),
            Err(error) => panic!("unexpected read_dir failure: {error}"),
        };
        let mut names: Vec<String> = entries
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn the_record_lives_in_the_logs_directory_of_the_home() {
        assert_eq!(
            start_refusal_path(Path::new("/host/hermes")),
            Path::new("/host/hermes/logs/gateway-start-refusal.json")
        );
    }

    #[test]
    fn a_record_is_read_back_within_the_window_of_the_start_it_explains() {
        let (_directory, home) = fixture();
        record_start_refusal_at(&home, CODE, DETAIL, WRITTEN);

        let expected = refusal(CODE, DETAIL);
        assert_eq!(
            start_refusal_since_at(&home, ASKED, NOW),
            Some(expected.clone())
        );
        // Both ends of the window count.
        assert_eq!(
            start_refusal_since_at(&home, WRITTEN, WRITTEN),
            Some(expected)
        );
    }

    #[test]
    fn the_record_holds_the_time_the_reason_and_the_detail() {
        let (_directory, home) = fixture();
        record_start_refusal_at(&home, CODE, DETAIL, WRITTEN);

        let record: serde_json::Value =
            serde_json::from_slice(&fs::read(start_refusal_path(&home)).unwrap()).unwrap();
        assert_eq!(record["at"], serde_json::json!(WRITTEN));
        assert_eq!(record["reason_code"], CODE);
        assert_eq!(record["detail"], DETAIL);
    }

    #[test]
    fn recording_stamps_the_wall_clock() {
        let (_directory, home) = fixture();
        let asked = crate::server::now_epoch_seconds();
        record_start_refusal(&home, CODE, DETAIL);
        let now = crate::server::now_epoch_seconds();

        let expected = Some(refusal(CODE, DETAIL));
        assert_eq!(start_refusal_since_at(&home, asked, now), expected);
        assert_eq!(start_refusal_since(&home, asked), expected);
        // A start asked about only after the record is not the one it explains.
        assert_eq!(start_refusal_since_at(&home, now + 1.0, now + 2.0), None);
    }

    #[test]
    fn a_record_older_than_the_start_asked_about_is_not_its_explanation() {
        let (_directory, home) = fixture();
        record_start_refusal_at(&home, CODE, DETAIL, WRITTEN);

        assert_eq!(start_refusal_since_at(&home, WRITTEN + 0.5, NOW), None);
    }

    #[test]
    fn a_record_dated_after_now_is_a_clock_set_back_and_explains_nothing() {
        let (_directory, home) = fixture();
        record_start_refusal_at(&home, CODE, DETAIL, WRITTEN);

        assert_eq!(start_refusal_since_at(&home, ASKED, WRITTEN - 0.5), None);
    }

    #[test]
    fn a_time_that_is_not_finite_refuses_to_answer() {
        let (_directory, home) = fixture();
        record_start_refusal_at(&home, CODE, DETAIL, WRITTEN);

        for (asked_at, now_secs) in [
            (f64::NAN, NOW),
            (ASKED, f64::NAN),
            (f64::INFINITY, NOW),
            (f64::NEG_INFINITY, NOW),
            (ASKED, f64::INFINITY),
        ] {
            assert_eq!(
                start_refusal_since_at(&home, asked_at, now_secs),
                None,
                "{asked_at} {now_secs}"
            );
        }
    }

    #[test]
    fn a_refusal_at_a_time_that_is_not_finite_is_not_recorded() {
        for at_secs in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let (_directory, home) = fixture();
            record_start_refusal_at(&home, CODE, DETAIL, at_secs);

            assert!(!start_refusal_path(&home).exists(), "{at_secs}");
            assert!(!home.join("logs").exists(), "{at_secs}");
        }
    }

    #[test]
    fn a_record_whose_time_is_not_a_finite_number_fails_closed() {
        for at in ["1e999", "\"1700000000.5\"", "null", "true"] {
            let (_directory, home) = fixture();
            write_record(
                &home,
                format!(r#"{{"at": {at}, "reason_code": "c", "detail": "d"}}"#),
            );

            assert_eq!(start_refusal_since_at(&home, ASKED, NOW), None, "{at}");
        }
    }

    #[test]
    fn a_record_prefixed_with_a_byte_order_mark_parses() {
        let (_directory, home) = fixture();
        write_record(
            &home,
            format!(
                "\u{feff}{}",
                concat!(
                    r#"{"at": 1700000000.5, "reason_code": "incompatible_saved_state","#,
                    r#" "detail": "cannot read saved state"}"#
                )
            ),
        );

        assert_eq!(
            start_refusal_since_at(&home, ASKED, NOW),
            Some(refusal(CODE, DETAIL))
        );
    }

    #[test]
    fn a_record_is_read_up_to_the_byte_limit_and_not_beyond_it() {
        let (_directory, home) = fixture();
        let prefix = r#"{"at": 1700000000.5, "reason_code": "c", "detail":""#;
        let suffix = "\"}";
        let padding = MAX_START_REFUSAL_BYTES - prefix.len() - suffix.len();
        let at_limit = format!("{prefix}{}{suffix}", "x".repeat(padding));
        assert_eq!(at_limit.len(), MAX_START_REFUSAL_BYTES);

        write_record(&home, &at_limit);
        let detail_len = start_refusal_since_at(&home, ASKED, NOW).map(|found| found.detail.len());
        assert_eq!(detail_len, Some(padding));

        write_record(&home, format!("{at_limit} "));
        assert_eq!(start_refusal_since_at(&home, ASKED, NOW), None);
    }

    #[test]
    fn a_record_that_is_not_utf8_fails_closed() {
        let (_directory, home) = fixture();
        write_record(&home, [0xc3, 0x28]);

        assert_eq!(start_refusal_since_at(&home, ASKED, NOW), None);
    }

    #[test]
    fn a_record_without_a_time_a_reason_and_a_detail_fails_closed() {
        for contents in [
            r#"{"at": 1700000000.5, "reason_code": "c"}"#,
            r#"{"at": 1700000000.5, "reason_code": "c", "detail": 7}"#,
            r#"{"at": 1700000000.5, "reason_code": ["c"], "detail": "d"}"#,
            r#"[{"at": 1700000000.5, "reason_code": "c", "detail": "d"}]"#,
            "not json",
            "",
        ] {
            let (_directory, home) = fixture();
            write_record(&home, contents);

            assert_eq!(
                start_refusal_since_at(&home, ASKED, NOW),
                None,
                "{contents:?}"
            );
        }
    }

    #[test]
    fn a_home_without_a_record_explains_nothing() {
        let (_directory, home) = fixture();
        assert_eq!(start_refusal_since_at(&home, ASKED, NOW), None);

        record_start_refusal_at(&home, CODE, DETAIL, WRITTEN);
        fs::remove_file(start_refusal_path(&home)).unwrap();
        assert_eq!(start_refusal_since_at(&home, ASKED, NOW), None);
    }

    #[test]
    fn recording_again_replaces_the_record_and_leaves_no_temporary_file() {
        let (_directory, home) = fixture();
        record_start_refusal_at(&home, "first", "first detail", WRITTEN);
        record_start_refusal_at(&home, "second", "second detail", WRITTEN + 1.0);

        assert_eq!(
            start_refusal_since_at(&home, ASKED, NOW),
            Some(refusal("second", "second detail"))
        );
        assert_eq!(
            logs_entries(&home),
            [GATEWAY_START_REFUSAL_FILENAME.to_owned()]
        );
    }

    #[test]
    fn a_refusal_too_large_to_record_leaves_no_record() {
        let (_directory, home) = fixture();
        record_start_refusal_at(&home, CODE, &"x".repeat(MAX_START_REFUSAL_BYTES), WRITTEN);

        assert!(!start_refusal_path(&home).exists());
        assert_eq!(logs_entries(&home), Vec::<String>::new());
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_record_is_neither_read_nor_replaced() {
        use std::os::unix::fs::symlink;

        let (directory, home) = fixture();
        let outside = directory.path().join("outside.json");
        fs::write(&outside, "untouched").unwrap();
        fs::create_dir(home.join("logs")).unwrap();
        symlink(&outside, start_refusal_path(&home)).unwrap();

        record_start_refusal_at(&home, CODE, DETAIL, WRITTEN);

        assert_eq!(fs::read_to_string(&outside).unwrap(), "untouched");
        assert!(
            fs::symlink_metadata(start_refusal_path(&home))
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(start_refusal_since_at(&home, ASKED, NOW), None);
        assert_eq!(
            logs_entries(&home),
            [GATEWAY_START_REFUSAL_FILENAME.to_owned()]
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_logs_directory_is_neither_written_nor_read() {
        use std::os::unix::fs::symlink;

        let (directory, home) = fixture();
        let elsewhere = directory.path().join("elsewhere");
        fs::create_dir(&elsewhere).unwrap();
        symlink(&elsewhere, home.join("logs")).unwrap();

        record_start_refusal_at(&home, CODE, DETAIL, WRITTEN);

        assert_eq!(fs::read_dir(&elsewhere).unwrap().count(), 0);
        assert_eq!(start_refusal_since_at(&home, ASKED, NOW), None);
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_home_is_neither_written_nor_read() {
        use std::os::unix::fs::symlink;

        let (directory, real) = fixture();
        let link = directory.path().join("linked-home");
        symlink(&real, &link).unwrap();

        record_start_refusal_at(&link, CODE, DETAIL, WRITTEN);

        assert!(!start_refusal_path(&real).exists());
        assert_eq!(start_refusal_since_at(&link, ASKED, NOW), None);

        record_start_refusal_at(&real, CODE, DETAIL, WRITTEN);
        assert_eq!(
            start_refusal_since_at(&real, ASKED, NOW),
            Some(refusal(CODE, DETAIL))
        );
    }

    #[cfg(unix)]
    #[test]
    fn the_record_is_owner_only_in_a_private_logs_directory() {
        use std::os::unix::fs::PermissionsExt as _;

        let (_directory, home) = fixture();
        record_start_refusal_at(&home, CODE, DETAIL, WRITTEN);
        let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o777;

        assert_eq!(mode(&home.join("logs")), 0o700);
        assert_eq!(mode(&start_refusal_path(&home)), 0o600);
    }

    #[cfg(unix)]
    #[test]
    fn an_existing_logs_directory_keeps_its_permissions() {
        use std::os::unix::fs::PermissionsExt as _;

        let (_directory, home) = fixture();
        let logs = home.join("logs");
        fs::create_dir(&logs).unwrap();
        fs::set_permissions(&logs, fs::Permissions::from_mode(0o750)).unwrap();

        record_start_refusal_at(&home, CODE, DETAIL, WRITTEN);

        assert_eq!(
            fs::metadata(&logs).unwrap().permissions().mode() & 0o777,
            0o750
        );
    }

    #[test]
    fn a_refused_boot_is_left_in_every_home_it_held() {
        let (directory, launch) = fixture();
        let held = directory.path().join("held");
        fs::create_dir(&held).unwrap();
        let homes = [launch.as_path(), held.as_path()];
        let asked = crate::server::now_epoch_seconds();

        record_refused_boot(&homes, &launch, CODE, "saved state is newer", &["sessions"]);

        let expected = refusal(
            CODE,
            &format!(
                "this version of Hermes cannot use {}: saved state is newer. \
                 Go back to the release that wrote this saved state to finish or cancel that work, \
                 or restore the state from before the update: {ROLLBACK_DOCS_URL}",
                launch.join("state.db").display()
            ),
        );
        for home in &homes {
            assert_eq!(
                start_refusal_since_at(home, asked - 1.0, asked + 60.0),
                Some(expected.clone())
            );
        }
        assert_eq!(
            fs::read(start_refusal_path(&launch)).unwrap(),
            fs::read(start_refusal_path(&held)).unwrap()
        );

        let waiting = [
            (held.as_path(), asked - 1.0),
            (launch.as_path(), asked - 1.0),
        ];
        assert_eq!(
            recorded_refusal_at(&waiting, asked + 60.0),
            Some(expected.clone())
        );
        assert_eq!(recorded_refusal(&waiting), Some(expected));
    }

    #[test]
    fn the_first_awaited_home_with_its_own_refusal_answers() {
        let (_directory, home) = fixture();
        let (_other_directory, other) = fixture();
        record_start_refusal_at(&home, "stale", "stale detail", WRITTEN);
        record_start_refusal_at(&other, "fresh", "fresh detail", WRITTEN + 60.0);
        let asked = WRITTEN + 30.0;
        let expected = Some(refusal("fresh", "fresh detail"));

        // The stale record of the first home is skipped, whichever order the homes are awaited in.
        assert_eq!(
            recorded_refusal_at(&[(home.as_path(), asked), (other.as_path(), asked)], NOW),
            expected
        );
        assert_eq!(
            recorded_refusal_at(&[(other.as_path(), asked), (home.as_path(), asked)], NOW),
            expected
        );
        assert_eq!(recorded_refusal_at(&[(home.as_path(), asked)], NOW), None);
        assert_eq!(recorded_refusal_at(&[], NOW), None);
    }

    #[test]
    fn the_way_back_names_the_blocked_work_only_when_some_is_blocked() {
        assert_eq!(
            saved_state_way_back(&[]),
            "Restore the state from before the update: \
             https://github.com/madronis/mad-hermes#upgrading"
        );
        assert_eq!(
            saved_state_way_back(&["sessions"]),
            "Go back to the release that wrote this saved state to finish or cancel that work, \
             or restore the state from before the update: \
             https://github.com/madronis/mad-hermes#upgrading"
        );
    }
}
