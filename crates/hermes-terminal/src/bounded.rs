//! Bounded output capture and hardened child-environment construction.

use std::collections::{BTreeMap, VecDeque};
use std::env;
use std::ffi::{OsStr, OsString};
use std::path::PathBuf;

use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::{Redactor, is_dangerous_env_key, validate_env_entry};

/// Marker inserted between the retained head and tail of truncated output.
pub const TRUNCATION_MARKER: &str = "[... truncated ...]";

/// Environment variables that may be inherited by child processes.
///
/// The list is intentionally an allowlist: secrets, loader hooks, shell startup
/// hooks, proxy credentials, and other security-sensitive variables are never
/// inherited implicitly.
const INHERITABLE_ENV_KEYS: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TERM",
    "LANG",
    "LANGUAGE",
    "TMPDIR",
    "TZ",
    "LC_ALL",
    "LC_CTYPE",
    "LC_MESSAGES",
    "LC_NUMERIC",
    "LC_TIME",
    "LC_COLLATE",
    "LC_MONETARY",
];

/// Capture at most `max_bytes` of `bytes` with a clean head-and-tail split.
///
/// Output is decoded as UTF-8 with replacement characters. Built-in credential
/// shapes are redacted over the complete input *before* the split, so a token
/// whose visible prefix and suffix would otherwise land on opposite sides of
/// the dropped middle is replaced as a whole instead of being leaked in
/// fragments. Callers with configured secret values must use
/// [`capture_bounded_with_secrets`] (or redact the complete stream themselves
/// through [`capture_bounded_redacted`]) so those values receive the same
/// pre-truncation treatment.
///
/// When the redacted input exceeds `max_bytes`, a [`TRUNCATION_MARKER`] is
/// inserted between the retained head and tail. The split never cuts a UTF-8
/// code point in half.
pub fn capture_bounded(bytes: &[u8], max_bytes: usize) -> (String, bool) {
    capture_bounded_redacted(bytes, max_bytes, |text| Redactor::redact_text(text, None))
}

/// Capture at most `max_bytes` of `bytes`, applying the built-in redactor plus
/// any configured [`SecretScope`] values over the complete input first.
///
/// Redaction happens before the head-and-tail split, so a secret spanning the
/// retained head, dropped middle, or retained tail boundary is never emitted as
/// an unredacted prefix or suffix.
pub fn capture_bounded_with_secrets(
    bytes: &[u8],
    max_bytes: usize,
    secrets: Option<&SecretScope>,
) -> (String, bool) {
    capture_bounded_redacted(bytes, max_bytes, |text| {
        Redactor::redact_text(text, secrets)
    })
}

/// Capture at most `max_bytes` of `bytes` after passing the complete decoded
/// stream through `redact`.
///
/// The callback receives every input byte before truncation, which is what
/// makes this safe for arbitrary configured secrets: post-truncation redaction
/// cannot recover a value whose two halves were separated by the dropped
/// middle. The callback's output is what the `max_bytes` cap applies to, so
/// redaction expansion is accounted for exactly like ordinary output.
pub fn capture_bounded_redacted(
    bytes: &[u8],
    max_bytes: usize,
    redact: impl FnOnce(&str) -> String,
) -> (String, bool) {
    let decoded = String::from_utf8_lossy(bytes);
    let redacted = redact(&decoded);
    capture_bounded_exact(redacted.as_bytes(), max_bytes)
}

/// Apply the exact bounded head-and-tail split to already-redacted bytes.
fn capture_bounded_exact(bytes: &[u8], max_bytes: usize) -> (String, bool) {
    if bytes.len() <= max_bytes {
        return (String::from_utf8_lossy(bytes).into_owned(), false);
    }

    let head_capacity = max_bytes / 2;
    let tail_capacity = max_bytes.saturating_sub(head_capacity);
    let head_end = head_capacity.min(bytes.len());
    let tail_start = bytes.len().saturating_sub(tail_capacity);
    let head = trimmed_prefix(&bytes[..head_end]);
    let tail = trimmed_suffix(&bytes[tail_start..]);
    let captured = format!("{head}{TRUNCATION_MARKER}{tail}");
    (captured, true)
}

/// Build a best-effort child environment for callers with an infallible API.
///
/// Only a small host allowlist is inherited. Malformed and dangerous explicit
/// entries are omitted without normalization; security-sensitive execution paths
/// use [`try_build_clean_env`] so the same entries are rejected instead.
#[must_use]
pub fn build_clean_env(extra: &BTreeMap<String, String>) -> Vec<(String, String)> {
    let inherited = inherited_env();
    let mut accepted = BTreeMap::new();
    for (key, value) in extra {
        if validate_env_entry(key, value).is_err() || is_dangerous_env_key(key) {
            continue;
        }
        accepted.insert(key.clone(), value.clone());
    }
    merge_env_entries(inherited, &accepted)
}

/// Build a child environment, rejecting malformed or dangerous explicit entries.
///
/// No key or value is normalized. In particular, `PA\0TH` can never collapse into
/// `PATH`, and NUL-containing values are rejected rather than sanitized.
pub fn try_build_clean_env(
    extra: &BTreeMap<String, String>,
) -> HermesResult<Vec<(String, String)>> {
    for (key, value) in extra {
        validate_env_entry(key, value).map_err(HermesError::Security)?;
        if is_dangerous_env_key(key) {
            return Err(HermesError::Security(format!(
                "environment variable '{key}' is forbidden because it can alter process loading or command execution"
            )));
        }
    }
    Ok(merge_env_entries(inherited_env(), extra))
}

/// Whether environment key identity ignores ASCII case on this platform.
const ENV_KEYS_ARE_ASCII_CASE_INSENSITIVE: bool = cfg!(windows);

/// Merge inherited and explicit entries, keeping one value per environment key
/// identity. Windows environment lookup ignores ASCII case, so the last entry
/// for an identity (the explicit value) wins and cannot be shadowed by a
/// differently-cased inherited spelling.
fn merge_env_entries(
    inherited: BTreeMap<String, String>,
    extra: &BTreeMap<String, String>,
) -> Vec<(String, String)> {
    merge_env_entries_with(inherited, extra, ENV_KEYS_ARE_ASCII_CASE_INSENSITIVE)
}

fn merge_env_entries_with(
    inherited: BTreeMap<String, String>,
    extra: &BTreeMap<String, String>,
    ascii_case_insensitive: bool,
) -> Vec<(String, String)> {
    let mut merged: BTreeMap<String, (String, String)> = BTreeMap::new();
    for (key, value) in inherited {
        insert_env_entry(&mut merged, &key, &value, ascii_case_insensitive);
    }
    for (key, value) in extra {
        insert_env_entry(&mut merged, key, value, ascii_case_insensitive);
    }
    merged.into_values().collect()
}

fn insert_env_entry(
    entries: &mut BTreeMap<String, (String, String)>,
    key: &str,
    value: &str,
    ascii_case_insensitive: bool,
) {
    let identity = if ascii_case_insensitive {
        key.to_ascii_lowercase()
    } else {
        key.to_owned()
    };
    entries.insert(identity, (key.to_owned(), value.to_owned()));
}

fn inherited_env() -> BTreeMap<String, String> {
    inherited_env_from(|key| env::var_os(key))
}

fn inherited_env_from<F>(lookup: F) -> BTreeMap<String, String>
where
    F: Fn(&str) -> Option<OsString>,
{
    let mut env_map = BTreeMap::new();
    for key in INHERITABLE_ENV_KEYS {
        let Some(value) = lookup(key) else {
            continue;
        };
        if *key == "PATH" {
            // Relative, empty, and `.` entries make executable lookup depend on
            // the child's working directory. Keep only absolute entries so the
            // allowlist cannot be turned into an implicit relative search path.
            if let Some(path) = sanitize_inherited_path(&value) {
                env_map.insert((*key).to_owned(), path.to_string_lossy().into_owned());
            }
            continue;
        }
        env_map.insert((*key).to_owned(), value.to_string_lossy().into_owned());
    }
    env_map
}

/// Keep only absolute `PATH` entries, dropping empty, `.`, and relative ones.
fn sanitize_inherited_path(value: &OsStr) -> Option<OsString> {
    let absolute: Vec<PathBuf> = env::split_paths(value)
        .filter(|entry| entry.is_absolute())
        .collect();
    if absolute.is_empty() {
        return None;
    }
    env::join_paths(absolute).ok()
}

/// Internal bounded head-and-tail byte buffer used by stream readers.
///
/// Every caller must redact sensitive bytes before pushing them. The buffer
/// intentionally drops the middle of long streams, so post-truncation
/// redaction could never see a secret whose prefix landed in the head and
/// whose suffix landed in the tail.
#[derive(Debug)]
pub(crate) struct BoundedBuffer {
    head_capacity: usize,
    tail_capacity: usize,
    head: Vec<u8>,
    tail: VecDeque<u8>,
    truncated: bool,
}

impl BoundedBuffer {
    pub(crate) fn new(max_bytes: usize) -> Self {
        let head_capacity = max_bytes / 2;
        Self {
            head_capacity,
            tail_capacity: max_bytes.saturating_sub(head_capacity),
            head: Vec::new(),
            tail: VecDeque::new(),
            truncated: false,
        }
    }

    pub(crate) fn push(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }

        let mut rest = bytes;
        let head_remaining = self.head_capacity.saturating_sub(self.head.len());
        if head_remaining > 0 {
            let take = head_remaining.min(rest.len());
            self.head.extend_from_slice(&rest[..take]);
            rest = &rest[take..];
        }

        if rest.is_empty() {
            return;
        }
        if self.tail_capacity == 0 {
            self.truncated = true;
            return;
        }

        if rest.len() >= self.tail_capacity {
            let overflow = rest.len() > self.tail_capacity;
            if !self.tail.is_empty() || overflow {
                self.truncated = true;
            }
            self.tail.clear();
            let start = rest.len() - self.tail_capacity;
            self.tail.extend(rest[start..].iter().copied());
        } else {
            if self.tail.len() + rest.len() > self.tail_capacity {
                self.truncated = true;
            }
            self.tail.extend(rest.iter().copied());
            while self.tail.len() > self.tail_capacity {
                self.tail.pop_front();
            }
        }
    }

    pub(crate) fn is_truncated(&self) -> bool {
        self.truncated
    }

    pub(crate) fn finish(&self) -> String {
        if self.truncated {
            let head_bytes = trimmed_prefix(&self.head);
            let tail_bytes: Vec<u8> = self.tail.iter().copied().collect();
            let tail = trimmed_suffix(&tail_bytes);
            format!("{head_bytes}{TRUNCATION_MARKER}{tail}")
        } else {
            let mut raw = Vec::with_capacity(self.head.len() + self.tail.len());
            raw.extend_from_slice(&self.head);
            raw.extend(self.tail.iter().copied());
            String::from_utf8_lossy(&raw).into_owned()
        }
    }
}

fn trimmed_prefix(bytes: &[u8]) -> String {
    let clean = trim_incomplete_utf8_suffix(bytes);
    String::from_utf8_lossy(clean).into_owned()
}

fn trimmed_suffix(bytes: &[u8]) -> String {
    let clean = trim_leading_continuations(bytes);
    String::from_utf8_lossy(clean).into_owned()
}

/// Drop a trailing incomplete UTF-8 sequence so a byte-budget cutoff does not
/// manufacture a replacement character.
fn trim_incomplete_utf8_suffix(bytes: &[u8]) -> &[u8] {
    let len = bytes.len();
    if len == 0 {
        return bytes;
    }
    let search_start = len.saturating_sub(4);
    for index in (search_start..len).rev() {
        let Some(&byte) = bytes.get(index) else {
            continue;
        };
        if byte & 0b1100_0000 == 0b1000_0000 {
            continue;
        }
        let expected = utf8_sequence_len(byte);
        if expected == 0 {
            return bytes;
        }
        if index + expected > len {
            return bytes.get(..index).unwrap_or_default();
        }
        return bytes;
    }
    bytes
}

/// Drop leading continuation bytes produced by starting a slice in the middle
/// of a UTF-8 code point.
fn trim_leading_continuations(bytes: &[u8]) -> &[u8] {
    let first_non_continuation = bytes
        .iter()
        .position(|byte| byte & 0b1100_0000 != 0b1000_0000)
        .unwrap_or(bytes.len());
    bytes.get(first_non_continuation..).unwrap_or_default()
}

const fn utf8_sequence_len(first_byte: u8) -> usize {
    match first_byte {
        0x00..=0x7f => 1,
        0xc2..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf4 => 4,
        _ => 0,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeMap;
    use std::ffi::OsString;
    use std::path::PathBuf;

    use hermes_core::SecretScope;

    use super::{
        capture_bounded, capture_bounded_with_secrets, inherited_env_from, merge_env_entries_with,
        sanitize_inherited_path,
    };

    #[test]
    fn capture_bounded_redacts_builtin_token_before_the_head_split() {
        // The token starts twelve bytes in, so a raw head capture would keep
        // its `ghp_` prefix while the dropped middle holds the body.
        let token = format!("ghp_{}", "A".repeat(40));
        let payload = format!("{}{}{}", "P".repeat(12), token, "!".repeat(20));
        let (captured, truncated) = capture_bounded(payload.as_bytes(), 32);

        assert!(truncated);
        assert!(
            !captured.contains("ghp_"),
            "captured token prefix fragment: {captured:?}"
        );
        assert!(
            !captured.contains(&"A".repeat(8)),
            "captured token body fragment: {captured:?}"
        );
    }

    #[test]
    fn capture_bounded_with_secrets_redacts_token_before_the_tail_split() {
        let secret = "Z9q-super-secret-token-7741";
        let mut scope = SecretScope::in_memory();
        scope.set("HEAD_TAIL_SPLIT", secret).unwrap();

        // The secret starts in the dropped middle and ends inside the retained
        // tail, so truncating first would leak its suffix.
        let payload = format!("{}{}{}", "A".repeat(20), secret, "B".repeat(10));
        let (captured, truncated) =
            capture_bounded_with_secrets(payload.as_bytes(), 32, Some(&scope));

        assert!(truncated);
        assert!(
            !captured.contains("Z9q"),
            "captured secret prefix fragment: {captured:?}"
        );
        assert!(
            !captured.contains("7741"),
            "captured secret suffix fragment: {captured:?}"
        );
        assert!(
            !captured.contains("super-secret"),
            "captured secret body fragment: {captured:?}"
        );
    }

    fn absolute_paths() -> (PathBuf, PathBuf) {
        #[cfg(windows)]
        {
            (PathBuf::from(r"C:\usr\bin"), PathBuf::from(r"C:\bin"))
        }
        #[cfg(not(windows))]
        {
            (PathBuf::from("/usr/bin"), PathBuf::from("/bin"))
        }
    }

    fn path_with_relative_entries() -> OsString {
        let (first, second) = absolute_paths();
        std::env::join_paths([
            first,
            PathBuf::from("relative/bin"),
            PathBuf::from("."),
            PathBuf::from(""),
            second,
        ])
        .unwrap()
    }

    #[test]
    fn inherited_env_keeps_only_absolute_path_entries() {
        let mixed = path_with_relative_entries();
        let env = inherited_env_from(|key| {
            if key == "PATH" {
                Some(mixed.clone())
            } else {
                None
            }
        });
        let path = env.get("PATH").expect("sanitized PATH must remain");
        let entries: Vec<PathBuf> = std::env::split_paths(path).collect();
        let (first, second) = absolute_paths();
        assert_eq!(entries, vec![first, second]);
        assert!(entries.iter().all(|entry| entry.is_absolute()));
    }

    #[test]
    fn inherited_env_drops_path_when_every_entry_is_relative() {
        let relative =
            std::env::join_paths([PathBuf::from("relative/bin"), PathBuf::from(".")]).unwrap();
        let env = inherited_env_from(|key| {
            if key == "PATH" {
                Some(relative.clone())
            } else {
                None
            }
        });
        assert!(!env.contains_key("PATH"));
    }

    #[test]
    fn sanitize_inherited_path_rejects_empty_and_relative_entries() {
        assert!(sanitize_inherited_path(&OsString::from("")).is_none());
        assert!(sanitize_inherited_path(&OsString::from(".")).is_none());
        assert!(sanitize_inherited_path(&OsString::from("relative/bin")).is_none());
    }

    #[test]
    fn merge_env_entries_deduplicates_ascii_case_insensitively_when_requested() {
        let inherited = BTreeMap::from([("PATH".to_owned(), "/usr/bin".to_owned())]);
        let extra = BTreeMap::from([("Path".to_owned(), "/tmp/explicit".to_owned())]);
        let merged = merge_env_entries_with(inherited, &extra, true);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].0, "Path");
        assert_eq!(merged[0].1, "/tmp/explicit");
    }

    #[test]
    fn merge_env_entries_preserves_distinct_keys_when_case_sensitive() {
        let inherited = BTreeMap::from([("PATH".to_owned(), "/usr/bin".to_owned())]);
        let extra = BTreeMap::from([("Path".to_owned(), "/tmp/explicit".to_owned())]);
        let merged = merge_env_entries_with(inherited, &extra, false);
        assert_eq!(merged.len(), 2);
    }
}
