//! Once-per-daemon tab pin for a named session on a shared browser.
//!
//! A browser shared by several named sessions attaches every fresh daemon to
//! the first page it finds, so two daemons can land on the same tab and
//! overwrite each other. Each daemon therefore steers its session onto a tab
//! it created itself, once per daemon. The marker that records the pin is keyed
//! by the daemon's identity: a daemon restart pins again, while agent-driven
//! tab switches inside one daemon are left alone.
//!
//! A daemon's identity is read from its PID file. Older daemons wrote a bare
//! PID, which a later process can reuse; newer ones write a structured record
//! carrying a start fingerprint. That record never reaches a file name: it is
//! folded into a bounded hex token, because POSIX allows quotes and colons in
//! file names while Windows does not. A bare numeric PID is kept exactly as
//! written, so a marker written before the change still pins its daemon, as
//! long as it is no longer than a PID can be: a corrupt record of more digits
//! is folded into the same bounded hex token.

#![forbid(unsafe_code)]

use std::future::Future;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use hermes_core::{HermesError, HermesResult};
use sha2::{Digest, Sha256};

/// File-name prefix shared by every own-tab marker.
pub const OWN_TAB_MARKER_PREFIX: &str = "hermes-bu-owntab-";
/// Digest bytes kept as the token for a structured daemon record.
const DAEMON_IDENTITY_DIGEST_BYTES: usize = 16;
/// Identity used when the daemon's PID file cannot be read.
pub const UNKNOWN_DAEMON_IDENTITY: &str = "0";
/// Largest daemon identity record read from a PID file.
pub const MAX_DAEMON_RECORD_BYTES: usize = 4 * 1024;
/// Longest run of digits kept as a legacy PID.
///
/// A process ID is at most 64 bits wide, which never needs more than 20 decimal
/// digits. A longer run of digits is a corrupt record rather than a PID, so it
/// is folded into the bounded hex token like any other record.
pub const MAX_LEGACY_PID_DIGITS: usize = 20;
/// Longest shared session name accepted into a marker file name.
pub const MAX_SHARED_SESSION_NAME_CHARS: usize = 64;
/// Longest own-tab marker file name.
///
/// The bounded parts of a marker name never build a name longer than this, and
/// a name this long still fits far inside the 255-byte limit the supported file
/// systems put on a single name.
pub const MAX_OWN_TAB_MARKER_NAME_CHARS: usize = 128;
/// Characters a Windows file name cannot carry.
pub const FORBIDDEN_FILE_NAME_CHARS: [char; 9] = ['<', '>', ':', '"', '/', '\\', '|', '?', '*'];

/// Fold a daemon's PID-file record into a bounded file-name-safe token.
///
/// A record of at most [`MAX_LEGACY_PID_DIGITS`] ASCII digits is a legacy PID
/// and is kept as written. Any other record, such as a structured start
/// fingerprint or a longer run of digits, is hashed into a fixed-length
/// lowercase hex token that still changes whenever the record does. A missing
/// or empty record yields [`UNKNOWN_DAEMON_IDENTITY`].
#[must_use]
pub fn daemon_identity_token(record: Option<&str>) -> String {
    let Some(record) = record.map(str::trim).filter(|record| !record.is_empty()) else {
        return UNKNOWN_DAEMON_IDENTITY.to_owned();
    };
    if record.len() <= MAX_LEGACY_PID_DIGITS && record.bytes().all(|byte| byte.is_ascii_digit()) {
        return record.to_owned();
    }
    let digest = Sha256::digest(record.as_bytes());
    hex::encode(&digest[..DAEMON_IDENTITY_DIGEST_BYTES])
}

/// Read a daemon's identity record from its PID file.
///
/// The read is bounded: a record longer than [`MAX_DAEMON_RECORD_BYTES`] or one
/// that is not UTF-8 is treated as unknown rather than trusted.
pub fn read_daemon_record(path: &Path) -> Option<String> {
    let file = std::fs::File::open(path).ok()?;
    let mut bytes = Vec::new();
    file.take(MAX_DAEMON_RECORD_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() > MAX_DAEMON_RECORD_BYTES {
        return None;
    }
    String::from_utf8(bytes).ok()
}

/// Whether `name` is a valid shared session name for a marker file name.
///
/// The name must start with an ASCII letter or digit and may then carry only
/// ASCII letters, digits, `_`, and `-`, for at most
/// [`MAX_SHARED_SESSION_NAME_CHARS`] characters. This is the same shape a
/// daemon session name takes, so no marker name can carry a path separator,
/// a drive colon, or any other character Windows refuses.
pub fn validate_shared_session_name(name: &str) -> HermesResult<()> {
    let mut characters = name.chars();
    let valid = characters
        .next()
        .is_some_and(|first| first.is_ascii_alphanumeric())
        && name.len() <= MAX_SHARED_SESSION_NAME_CHARS
        && characters
            .all(|character| character.is_ascii_alphanumeric() || matches!(character, '_' | '-'));
    if valid {
        Ok(())
    } else {
        Err(HermesError::Validation(
            "shared session name must start with a letter or digit and use only letters, digits, \
             '_' and '-'"
                .to_owned(),
        ))
    }
}

/// Whether a file name is valid on every supported platform.
#[must_use]
pub fn is_portable_file_name(name: &str) -> bool {
    !name.is_empty()
        && !name.chars().any(|character| {
            FORBIDDEN_FILE_NAME_CHARS.contains(&character) || character.is_control()
        })
}

/// Build the own-tab marker file name for one owner, session, and daemon token.
///
/// The token must be alphanumeric, which every token produced by
/// [`daemon_identity_token`] is. The name is refused when it would exceed
/// [`MAX_OWN_TAB_MARKER_NAME_CHARS`], so a file system never sees a name too
/// long for it to create.
pub fn own_tab_marker_name(uid: u32, session: &str, token: &str) -> HermesResult<String> {
    validate_shared_session_name(session)?;
    if token.is_empty() || !token.bytes().all(|byte| byte.is_ascii_alphanumeric()) {
        return Err(HermesError::Validation(
            "daemon identity token must be alphanumeric".to_owned(),
        ));
    }
    let name = format!("{OWN_TAB_MARKER_PREFIX}{uid}-{session}-{token}");
    if name.len() > MAX_OWN_TAB_MARKER_NAME_CHARS {
        return Err(HermesError::Validation(
            "own-tab marker name is too long".to_owned(),
        ));
    }
    debug_assert!(
        is_portable_file_name(&name),
        "marker name must be portable: {name}"
    );
    Ok(name)
}

/// The effective owner identity of the current process on POSIX.
///
/// Windows has no per-user file identity for this purpose; callers there use
/// `0`, exactly like a daemon without a readable PID file.
#[cfg(unix)]
#[must_use]
pub fn current_uid() -> u32 {
    rustix::process::getuid().as_raw()
}

/// The effective owner identity of the current process on platforms without a
/// POSIX user identity.
#[cfg(not(unix))]
#[must_use]
pub fn current_uid() -> u32 {
    0
}

/// A once-per-daemon record that a named session was pinned to its own tab.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedTabPin {
    path: PathBuf,
}

impl SharedTabPin {
    /// Resolve the pin marker for one session and daemon.
    ///
    /// `daemon_record` is the content of the daemon's PID file, when it could be
    /// read. The marker lives in the shared temporary `directory` under a name
    /// that is valid on every platform.
    pub fn for_daemon(
        directory: &Path,
        uid: u32,
        session: &str,
        daemon_record: Option<&str>,
    ) -> HermesResult<Self> {
        let name = own_tab_marker_name(uid, session, &daemon_identity_token(daemon_record))?;
        Ok(Self {
            path: directory.join(name),
        })
    }

    /// Path of this pin's marker.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Whether an entry already records this daemon's pin.
    ///
    /// Any directory entry at the marker path counts, including a planted
    /// symbolic link, so nothing at a predictable path is ever followed.
    #[must_use]
    pub fn is_pinned(&self) -> bool {
        std::fs::symlink_metadata(&self.path).is_ok()
    }

    /// Create the marker for this daemon.
    ///
    /// The file is created exclusively, so an existing entry is never followed
    /// or truncated, and on POSIX it is readable and writable by its owner
    /// only. Returns whether this call created it.
    pub fn claim(&self) -> bool {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        options.open(&self.path).is_ok()
    }
}

/// Create a tab of the session's own on a shared browser and switch to it,
/// once per daemon.
///
/// When the marker already records this daemon, nothing is created. Otherwise
/// `create_target` makes a fresh blank tab and `switch_tab` steers the session
/// onto it; only then is the marker written. A failure to create the tab
/// writes no marker, so the next call pins again. Returns the target that was
/// switched to when this call pinned the session.
pub async fn ensure_own_tab<F, Fut>(
    pin: &SharedTabPin,
    create_target: F,
    switch_tab: impl FnOnce(String),
) -> Option<String>
where
    F: FnOnce() -> Fut,
    Fut: Future<Output = HermesResult<String>>,
{
    if pin.is_pinned() {
        return None;
    }
    let Ok(target) = create_target().await else {
        return None;
    };
    if target.is_empty() {
        return None;
    }
    switch_tab(target.clone());
    pin.claim();
    Some(target)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    const SESSION: &str = "r7k2";
    const UID: u32 = 501;

    fn record(started: u32) -> String {
        format!(r#"{{"pid": 42, "started": {started}}}"#)
    }

    fn markers(directory: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(directory)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name.starts_with(OWN_TAB_MARKER_PREFIX))
            .collect();
        names.sort();
        names
    }

    #[test]
    fn a_legacy_numeric_record_is_kept_as_written() {
        assert_eq!(daemon_identity_token(Some("42")), "42");
        assert_eq!(daemon_identity_token(Some(" 42\n")), "42");
        assert_eq!(daemon_identity_token(Some("0")), "0");
        assert_eq!(daemon_identity_token(Some("")), UNKNOWN_DAEMON_IDENTITY);
        assert_eq!(daemon_identity_token(Some("   ")), UNKNOWN_DAEMON_IDENTITY);
        assert_eq!(daemon_identity_token(None), UNKNOWN_DAEMON_IDENTITY);
    }

    #[test]
    fn a_structured_record_becomes_a_bounded_hex_token() {
        let first = daemon_identity_token(Some(record(100).as_str()));
        let second = daemon_identity_token(Some(record(200).as_str()));
        for token in [&first, &second] {
            assert_eq!(token.len(), DAEMON_IDENTITY_DIGEST_BYTES * 2, "{token}");
            assert!(
                token
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
                "{token}"
            );
        }
        assert_ne!(first, second, "a new start fingerprint is a new daemon");
        // The record is trimmed before it is hashed, like a bare PID is.
        let padded = format!("{}\n", record(100));
        assert_eq!(daemon_identity_token(Some(padded.as_str())), first);
        // Whitespace and punctuation of the record never reach a file name.
        assert!(!first.contains('"'));
        assert!(!first.contains(':'));
    }

    #[test]
    fn an_oversized_numeric_record_is_folded_into_a_bounded_token() {
        // A PID is at most 64 bits wide, so 20 digits are kept as written.
        let longest_pid = "9".repeat(MAX_LEGACY_PID_DIGITS);
        assert_eq!(
            daemon_identity_token(Some(longest_pid.as_str())),
            longest_pid
        );
        // One digit past that is a corrupt record, not a PID.
        let one_digit_past = format!("{longest_pid}0");
        assert_eq!(
            daemon_identity_token(Some(one_digit_past.as_str())).len(),
            DAEMON_IDENTITY_DIGEST_BYTES * 2
        );
        // A corrupt 500-digit record folds into the same bounded hex token a
        // structured record gets, so it never reaches a file name at length.
        let token = daemon_identity_token(Some(&"1".repeat(500)));
        assert_eq!(token.len(), DAEMON_IDENTITY_DIGEST_BYTES * 2, "{token}");
        assert!(
            token
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
            "{token}"
        );
        assert_ne!(
            token,
            daemon_identity_token(Some(&"2".repeat(500))),
            "a different corrupt record is still a different daemon"
        );
    }

    #[test]
    fn a_daemon_record_is_read_with_a_bound() {
        let directory = tempfile::tempdir().unwrap();
        let pid_path = directory.path().join("daemon.pid");
        assert_eq!(read_daemon_record(&pid_path), None);
        std::fs::write(&pid_path, record(7)).unwrap();
        assert_eq!(read_daemon_record(&pid_path), Some(record(7)));
        std::fs::write(&pid_path, "x".repeat(MAX_DAEMON_RECORD_BYTES + 1)).unwrap();
        assert_eq!(
            read_daemon_record(&pid_path),
            None,
            "an oversized record is unknown, never trusted"
        );
    }

    #[test]
    fn a_missing_daemon_record_reads_as_the_unknown_identity() {
        let directory = tempfile::tempdir().unwrap();
        let pin = SharedTabPin::for_daemon(
            directory.path(),
            UID,
            SESSION,
            read_daemon_record(&directory.path().join("missing.pid")).as_deref(),
        )
        .unwrap();
        assert_eq!(
            pin.path().file_name().unwrap().to_str().unwrap(),
            format!("{OWN_TAB_MARKER_PREFIX}{UID}-{SESSION}-{UNKNOWN_DAEMON_IDENTITY}")
        );
    }

    #[test]
    fn marker_names_are_valid_on_every_platform() {
        let structured = daemon_identity_token(Some(record(1).as_str()));
        for token in ["42", UNKNOWN_DAEMON_IDENTITY, structured.as_str()] {
            let name = own_tab_marker_name(UID, SESSION, token).unwrap();
            assert!(name.starts_with(OWN_TAB_MARKER_PREFIX), "{name}");
            assert!(is_portable_file_name(&name), "{name}");
            assert!(
                !FORBIDDEN_FILE_NAME_CHARS
                    .iter()
                    .any(|character| name.contains(*character)),
                "{name}"
            );
        }
        assert!(!is_portable_file_name(""));
        assert!(!is_portable_file_name("a/b"));
        assert!(!is_portable_file_name("a:b"));
        assert!(!is_portable_file_name("a\u{0}b"));
        assert!(is_portable_file_name("plain-name_1.txt"));
    }

    #[test]
    fn session_names_and_tokens_cannot_break_a_marker_name() {
        let too_long = "a".repeat(MAX_SHARED_SESSION_NAME_CHARS + 1);
        for name in [
            "",
            "-lead",
            "_lead",
            "a b",
            "a/b",
            "a\\b",
            "a:b",
            "a\u{00e9}",
            too_long.as_str(),
        ] {
            assert!(
                own_tab_marker_name(UID, name, "42").is_err(),
                "{name:?} must not reach a marker name"
            );
        }
        assert!(own_tab_marker_name(UID, &"a".repeat(MAX_SHARED_SESSION_NAME_CHARS), "42").is_ok());
        for token in ["", "a:b", "a/b", "{\"pid\": 42}"] {
            assert!(own_tab_marker_name(UID, SESSION, token).is_err(), "{token}");
        }
    }

    #[test]
    fn a_marker_name_cannot_outgrow_the_file_system_limit() {
        let structured = daemon_identity_token(Some(record(1).as_str()));
        let longest_session = "a".repeat(MAX_SHARED_SESSION_NAME_CHARS);
        // The longest name the bounded parts can build is still accepted.
        let longest = own_tab_marker_name(u32::MAX, &longest_session, &structured).unwrap();
        assert!(longest.len() <= MAX_OWN_TAB_MARKER_NAME_CHARS, "{longest}");
        assert!(is_portable_file_name(&longest), "{longest}");
        // A token that would push the name past the bound is refused before any
        // file system sees a name too long for it to create.
        let oversized_token = "a".repeat(MAX_OWN_TAB_MARKER_NAME_CHARS);
        assert!(
            own_tab_marker_name(u32::MAX, &longest_session, &oversized_token).is_err(),
            "a token of {} characters must not reach a marker name",
            oversized_token.len()
        );
        assert!(own_tab_marker_name(u32::MAX, SESSION, &oversized_token).is_err());
    }

    #[tokio::test]
    async fn a_daemon_pins_once_even_when_its_pid_is_reused() {
        let directory = tempfile::tempdir().unwrap();
        let pin_path = directory.path().join("daemon.pid");
        let mut switched = Vec::new();
        for started in [100, 200] {
            std::fs::write(&pin_path, record(started)).unwrap();
            let pin = SharedTabPin::for_daemon(
                directory.path(),
                UID,
                SESSION,
                read_daemon_record(&pin_path).as_deref(),
            )
            .unwrap();
            for _ in 0..2 {
                let next = switched.len();
                ensure_own_tab(
                    &pin,
                    || async move { Ok(format!("tab-{next}")) },
                    |target| switched.push(target),
                )
                .await;
            }
        }
        // One fresh tab per daemon identity: the reused PID alone never pins.
        assert_eq!(switched, ["tab-0", "tab-1"]);
        let markers = markers(directory.path());
        assert_eq!(markers.len(), 2, "{markers:?}");
        for marker in &markers {
            // POSIX allows raw JSON in filenames, but Windows does not.
            assert!(is_portable_file_name(marker), "{marker}");
            assert!(!marker.contains('{'), "{marker}");
        }
        assert_ne!(markers[0], markers[1]);
    }

    #[test]
    fn a_legacy_marker_still_pins_the_same_daemon() {
        let directory = tempfile::tempdir().unwrap();
        let legacy = SharedTabPin::for_daemon(directory.path(), UID, SESSION, Some("42")).unwrap();
        assert!(!legacy.is_pinned());
        assert!(legacy.claim(), "the first daemon creates the legacy marker");
        assert!(legacy.is_pinned());

        // A later daemon with the same bare PID finds the marker written before
        // the structured record existed, so it does not pin a second time.
        let again = SharedTabPin::for_daemon(directory.path(), UID, SESSION, Some("42")).unwrap();
        assert_eq!(again, legacy);
        assert!(again.is_pinned());
        assert!(!again.claim(), "an existing marker is never rewritten");

        // A structured record for the same PID is a different daemon.
        let structured_record = record(100);
        let structured = SharedTabPin::for_daemon(
            directory.path(),
            UID,
            SESSION,
            Some(structured_record.as_str()),
        )
        .unwrap();
        assert!(!structured.is_pinned());
    }

    #[tokio::test]
    async fn an_oversized_numeric_record_still_pins_its_daemon_once() {
        let directory = tempfile::tempdir().unwrap();
        let oversized = "1".repeat(500);
        let pin =
            SharedTabPin::for_daemon(directory.path(), UID, SESSION, Some(oversized.as_str()))
                .unwrap();
        let name = pin.path().file_name().unwrap().to_str().unwrap();
        assert!(name.len() <= MAX_OWN_TAB_MARKER_NAME_CHARS, "{name}");
        assert!(is_portable_file_name(name), "{name}");
        // Kept at its full length, the record built a marker name too long for
        // the file system: the claim failed, and every call pinned a fresh tab.
        let mut switched = Vec::new();
        for next in 0..2 {
            ensure_own_tab(
                &pin,
                || async move { Ok(format!("tab-{next}")) },
                |target| switched.push(target),
            )
            .await;
        }
        assert_eq!(
            switched,
            ["tab-0"],
            "the marker is claimed once, so a second call pins nothing"
        );
        assert!(pin.is_pinned());
        assert_eq!(markers(directory.path()).len(), 1);
        // The same corrupt record resolves to the same marker on every call.
        let again =
            SharedTabPin::for_daemon(directory.path(), UID, SESSION, Some(oversized.as_str()))
                .unwrap();
        assert_eq!(again, pin);
        assert!(again.is_pinned());
    }

    #[tokio::test]
    async fn a_failed_tab_creation_leaves_no_marker_behind() {
        let directory = tempfile::tempdir().unwrap();
        let pin = SharedTabPin::for_daemon(directory.path(), UID, SESSION, Some("42")).unwrap();
        let mut switched = 0;
        let failed = ensure_own_tab(
            &pin,
            || async { Err(HermesError::Timeout("browser did not answer".to_owned())) },
            |_| switched += 1,
        )
        .await;
        assert_eq!(failed, None);
        assert_eq!(switched, 0);
        assert!(!pin.is_pinned(), "a failed pin is retried on the next call");
        assert_eq!(markers(directory.path()), Vec::<String>::new());

        let empty = ensure_own_tab(&pin, || async { Ok(String::new()) }, |_| switched += 1).await;
        assert_eq!(empty, None);
        assert_eq!(switched, 0);
        assert!(!pin.is_pinned());

        let created =
            ensure_own_tab(&pin, || async { Ok("tab-9".to_owned()) }, |_| switched += 1).await;
        assert_eq!(created.as_deref(), Some("tab-9"));
        assert_eq!(switched, 1);
        assert!(pin.is_pinned());
        // Once pinned, the daemon never creates or switches again.
        let repeated = ensure_own_tab(
            &pin,
            || async { Ok("tab-10".to_owned()) },
            |_| switched += 1,
        )
        .await;
        assert_eq!(repeated, None);
        assert_eq!(switched, 1);
    }

    #[cfg(unix)]
    #[test]
    fn a_marker_write_never_follows_a_planted_symlink() {
        use std::os::unix::fs::PermissionsExt as _;

        let directory = tempfile::tempdir().unwrap();
        let pin = SharedTabPin::for_daemon(directory.path(), UID, SESSION, None).unwrap();
        let victim = directory.path().join("victim");
        std::os::unix::fs::symlink(&victim, pin.path()).unwrap();
        // The predictable marker name is occupied: nothing may be created
        // through it, and the planted link still counts as an existing pin.
        assert!(pin.is_pinned());
        assert!(!pin.claim());
        assert!(!victim.exists());

        std::fs::remove_file(pin.path()).unwrap();
        assert!(pin.claim());
        let mode = std::fs::metadata(pin.path()).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        assert_eq!(std::fs::read(pin.path()).unwrap(), Vec::<u8>::new());
    }
}
