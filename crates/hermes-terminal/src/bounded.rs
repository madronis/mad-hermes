//! Bounded output capture and hardened child-environment construction.

use std::collections::{BTreeMap, VecDeque};
use std::env;
use std::ffi::{OsStr, OsString};
use std::path::PathBuf;

use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::{Redactor, is_dangerous_env_key, strip_codes_as_read, validate_env_entry};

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
/// Cursor-overwrite views are redacted before terminal escape sequences and
/// non-layout controls are removed. Shadow readings also remove invisible code
/// points while matching, without discarding benign Unicode from the emitted
/// text. The callback then runs again on the plain projection so a credential
/// split by an ordinary color or link sequence is whole when matched. Both
/// passes happen before truncation, which also protects configured secrets
/// whose halves would land on opposite sides of the dropped middle. The final
/// callback output is what the `max_bytes` cap applies to, accounting for
/// redaction expansion exactly like ordinary output.
pub fn capture_bounded_redacted(
    bytes: &[u8],
    max_bytes: usize,
    mut redact: impl FnMut(&str) -> String,
) -> (String, bool) {
    let decoded = String::from_utf8_lossy(bytes);
    let plain = strip_codes_as_read(&decoded, &mut redact);
    let redacted = redact(&plain);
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

/// Display variables a third-party clipboard helper needs to reach the
/// desktop session. They name the display, not a credential.
const CLIPBOARD_DISPLAY_ENV_KEYS: &[&str] = &[
    "DISPLAY",
    "WAYLAND_DISPLAY",
    "XAUTHORITY",
    "XDG_RUNTIME_DIR",
];

/// Build the environment for one clipboard or image helper.
///
/// Hermes credentials never travel to `xclip`, `xsel`, `wl-copy`, `pngpaste`,
/// or an image converter: the base is the same strict allowlist as any other
/// child, and only the display variables the desktop session needs are added
/// back. The helper's own explicitly requested values still pass, after the
/// same validation as every other child environment.
#[must_use]
pub fn build_clipboard_helper_env(extra: &BTreeMap<String, String>) -> Vec<(String, String)> {
    clipboard_helper_env_from(|key| env::var_os(key), extra)
}

fn clipboard_helper_env_from<F>(
    lookup: F,
    extra: &BTreeMap<String, String>,
) -> Vec<(String, String)>
where
    F: Fn(&str) -> Option<OsString>,
{
    let inherited = inherited_env_from(&lookup);
    let mut accepted = BTreeMap::new();
    for key in CLIPBOARD_DISPLAY_ENV_KEYS {
        if let Some(value) = lookup(key)
            && !value.is_empty()
        {
            accepted.insert((*key).to_owned(), value.to_string_lossy().into_owned());
        }
    }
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

/// Environment variables that name the terminal or multiplexer pane a process
/// was started from.
///
/// A shell opened in an embedded terminal runs in neither that terminal nor
/// that pane, so inheriting these would make programs emit image protocols the
/// pane cannot draw or make a nested multiplexer refuse to start. This is an
/// exact-name list: configuration variables such as `KITTY_CONFIG_DIRECTORY`
/// and `ZELLIJ_CONFIG_DIR` are user settings and must survive. `VSCODE_GIT_*`
/// also stays because an inherited `GIT_ASKPASS` needs it.
pub(crate) const TERMINAL_IDENTITY_ENV_KEYS: &[&str] = &[
    "ALACRITTY_LOG",
    "ALACRITTY_SOCKET",
    "ALACRITTY_WINDOW_ID",
    "GHOSTTY_BIN_DIR",
    "GHOSTTY_RESOURCES_DIR",
    "GHOSTTY_SHELL_FEATURES",
    "ITERM_PROFILE",
    "ITERM_SESSION_ID",
    "KITTY_INSTALLATION_DIR",
    "KITTY_LISTEN_ON",
    "KITTY_PID",
    "KITTY_PUBLIC_KEY",
    "KITTY_WINDOW_ID",
    "KONSOLE_DBUS_SERVICE",
    "KONSOLE_DBUS_SESSION",
    "KONSOLE_DBUS_WINDOW",
    "KONSOLE_VERSION",
    "LC_TERMINAL",
    "LC_TERMINAL_VERSION",
    "STY",
    "TERM_PROGRAM",
    "TERM_PROGRAM_VERSION",
    "TERM_SESSION_ID",
    "TMUX",
    "TMUX_PANE",
    "VSCODE_INJECTION",
    "VSCODE_NONCE",
    "VSCODE_SHELL_INTEGRATION",
    "VTE_VERSION",
    "WARP_IS_LOCAL_SHELL_SESSION",
    "WEZTERM_EXECUTABLE",
    "WEZTERM_EXECUTABLE_DIR",
    "WEZTERM_PANE",
    "WEZTERM_UNIX_SOCKET",
    "WT_PROFILE_ID",
    "WT_SESSION",
    "XTERM_VERSION",
    "ZED_TERM",
    "ZELLIJ",
    "ZELLIJ_PANE_ID",
    "ZELLIJ_SESSION_NAME",
];

/// Whether `key` is a known terminal identity variable that an embedded shell
/// must not inherit.
///
/// The table is spelled in ASCII uppercase. Where the platform's environment
/// lookup ignores ASCII case (`ascii_case_insensitive`), the comparison ignores
/// it as well by matching the ASCII-uppercased spelling: Windows would otherwise
/// hand the child a lowercase or mixed-case `term_program` that an exact-name
/// comparison let through. Case-sensitive platforms keep the exact match, so a
/// genuinely distinct lowercase variable survives there.
fn is_terminal_identity_env_key(key: &str, ascii_case_insensitive: bool) -> bool {
    if ascii_case_insensitive {
        TERMINAL_IDENTITY_ENV_KEYS.contains(&key.to_ascii_uppercase().as_str())
    } else {
        TERMINAL_IDENTITY_ENV_KEYS.contains(&key)
    }
}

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
    merged.retain(|_, (key, _)| !is_terminal_identity_env_key(key, ascii_case_insensitive));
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
pub fn sanitize_inherited_path(value: &OsStr) -> Option<OsString> {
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
            // The retained head and tail are sanitized separately: a sequence
            // that started in the dropped middle must not reach across the
            // truncation marker and swallow it.
            let head_bytes = sanitize_terminal_output(&trimmed_prefix(&self.head));
            let tail_bytes: Vec<u8> = self.tail.iter().copied().collect();
            let tail = sanitize_terminal_output(&trimmed_suffix(&tail_bytes));
            format!("{head_bytes}{TRUNCATION_MARKER}{tail}")
        } else {
            let mut raw = Vec::with_capacity(self.head.len() + self.tail.len());
            raw.extend_from_slice(&self.head);
            raw.extend(self.tail.iter().copied());
            sanitize_terminal_output(&String::from_utf8_lossy(&raw))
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

/// Byte that introduces every ANSI terminal control sequence.
const ESCAPE: char = '\u{1b}';

/// Longest run of parameter bytes accepted inside one control sequence.
const MAX_CONTROL_SEQUENCE_PARAMETERS: usize = 64;

/// Longest run of intermediate bytes accepted inside one control sequence.
const MAX_CONTROL_SEQUENCE_INTERMEDIATES: usize = 8;

/// Control characters a terminal interprets but that carry no text.
///
/// Line feed, carriage return, and horizontal tab are kept: they shape
/// ordinary command output and CRLF line endings. Everything else in the C0,
/// DEL, and C1 ranges is dropped.
const fn is_terminal_control(character: char) -> bool {
    character.is_control() && !matches!(character, '\n' | '\r' | '\t')
}

/// Family of a string sequence (`OSC`, `DCS`, `SOS`, `PM`, `APC`).
///
/// The ESC forms (`ESC ]`, `ESC P`, `ESC X`, `ESC ^`, `ESC _`) and their
/// 8-bit C1 spellings (`U+009D`, `U+0090`, `U+0098`, `U+009E`, `U+009F`)
/// share one body grammar per family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StringKind {
    /// Operating system command: window titles, hyperlinks, clipboard writes
    /// (`OSC 52`), and inline images (`OSC 1337`).
    Osc,
    /// Device control string, privacy message, or application command.
    Dcs,
    /// Start of string: a character string that may embed other introducers.
    Sos,
}

const fn string_kind(tag: char) -> Option<StringKind> {
    match tag {
        ']' => Some(StringKind::Osc),
        'P' | '^' | '_' => Some(StringKind::Dcs),
        'X' => Some(StringKind::Sos),
        _ => None,
    }
}

/// 8-bit C1 spelling of a string-sequence introducer.
const fn c1_string_kind(character: char) -> Option<StringKind> {
    match character {
        '\u{9d}' => Some(StringKind::Osc),
        '\u{90}' | '\u{9e}' | '\u{9f}' => Some(StringKind::Dcs),
        '\u{98}' => Some(StringKind::Sos),
        _ => None,
    }
}

/// Whether `tag` can open a string sequence for `kind`'s body to stop at.
///
/// An `SOS` body only ends at its own introducer: character strings may embed
/// every other command introducer in their payload.
const fn tag_stops_body(kind: StringKind, tag: char) -> bool {
    match kind {
        StringKind::Sos => tag == 'X',
        StringKind::Osc | StringKind::Dcs => true,
    }
}

/// Whether the C1 introducer `character` ends `kind`'s body.
const fn c1_stops_body(kind: StringKind, character: char) -> bool {
    match kind {
        StringKind::Sos => character == '\u{98}',
        StringKind::Osc | StringKind::Dcs => c1_string_kind(character).is_some(),
    }
}

/// What a string-sequence scan decided.
enum StringScan {
    /// The sequence is removed whole; scanning resumes at the index.
    Removed(usize),
    /// No terminator: the introducer is dropped and scanning resumes just
    /// after it, so the payload is read again as ordinary text and the text
    /// after an unterminated title survives.
    Unterminated,
}

/// The wrapped sequence inside a GNU `screen` DCS passthrough wrapper.
struct PassthroughInner {
    /// Family of the wrapped sequence.
    kind: StringKind,
    /// Index where the wrapped sequence's body starts.
    body: usize,
}

/// Recognize the start of a GNU `screen` DCS passthrough wrapper.
///
/// `screen` wraps a sequence in `ESC P ... ESC \` without doubling the inner
/// `ESC`. Its parameter prefix is either absent or printable text ending in
/// `;` (such as `screen;`). A DCS body holding ordinary text or a line break
/// before an introducer is not a wrapper, so truncated output still resumes as
/// text.
fn dcs_passthrough_inner(characters: &[char], body: usize) -> Option<PassthroughInner> {
    let mut index = body;
    while let Some(&character) = characters.get(index) {
        if character == ESCAPE || c1_string_kind(character).is_some() {
            break;
        }
        if !character.is_ascii_graphic() {
            return None;
        }
        index += 1;
    }
    let prefix = characters.get(body..index)?;
    if prefix.len() > MAX_CONTROL_SEQUENCE_PARAMETERS {
        return None;
    }
    if !prefix.is_empty() && prefix.last() != Some(&';') {
        return None;
    }
    match characters.get(index).copied() {
        Some(ESCAPE) => {
            let tag = *characters.get(index + 1)?;
            Some(PassthroughInner {
                kind: string_kind(tag)?,
                body: index + 2,
            })
        }
        Some(character) => Some(PassthroughInner {
            kind: c1_string_kind(character)?,
            body: index + 1,
        }),
        None => None,
    }
}

/// Remove a GNU `screen` DCS passthrough wrapper and its wrapped sequence as
/// one unit, including any parameter prefix such as `screen;`.
///
/// Returns `None` when the body is not a wrapper or the wrapped sequence has no
/// terminator, so the caller falls back to the ordinary DCS scan.
fn dcs_passthrough_scan(characters: &[char], body: usize) -> Option<StringScan> {
    let inner = dcs_passthrough_inner(characters, body)?;
    let StringScan::Removed(mut end) = string_scan_body(characters, inner.body, inner.kind) else {
        return None;
    };
    // Consume the wrapper's own string terminator when the inner sequence did
    // not already end on it.
    if characters.get(end) == Some(&ESCAPE) && characters.get(end + 1) == Some(&'\\') {
        end += 2;
    } else if characters.get(end) == Some(&'\u{9c}') {
        end += 1;
    }
    Some(StringScan::Removed(end))
}

/// Scan the body of a string sequence whose introducer ends at `body`.
///
/// The sequence ends at a bell (`OSC` only), at the string terminator in
/// either encoding (`ESC \` or `U+009C`), or at the next introducer it may
/// not embed; a body that reaches the end of the text first is unterminated.
/// A `tmux` passthrough wraps a sequence in `ESC P tmux; ... ESC \` and
/// doubles each inner `ESC`, so a doubled `ESC` is one escaped byte inside
/// the bodies that cross lines and never reads as a new introducer. A GNU
/// `screen` passthrough wraps a sequence in `ESC P ... ESC \` without doubling
/// the inner `ESC`, so its parameter prefix and wrapper are stripped with the
/// wrapped sequence.
fn string_scan(characters: &[char], body: usize, kind: StringKind) -> StringScan {
    if kind == StringKind::Dcs
        && let Some(scan) = dcs_passthrough_scan(characters, body)
    {
        scan
    } else {
        string_scan_body(characters, body, kind)
    }
}

/// Scan a string sequence body without GNU `screen` passthrough unwrapping.
fn string_scan_body(characters: &[char], body: usize, kind: StringKind) -> StringScan {
    // An `OSC 52` clipboard write or an `OSC 1337` inline image carries
    // wrapped base64 that spans lines; every other `OSC` payload (a window
    // title, a hyperlink) ends on its own line, so a title left unterminated
    // cannot swallow the output lines after it.
    let spans_lines = match kind {
        StringKind::Osc => {
            matches!(characters.get(body..body + 3), Some(['5', '2', ';']))
                || matches!(
                    characters.get(body..body + 5),
                    Some(['1', '3', '3', '7', ';'])
                )
        }
        StringKind::Dcs | StringKind::Sos => true,
    };
    // A doubled `ESC` is one escaped byte for the line-spanning bodies
    // (`DCS`, `PM`, `APC`, and a spanning `OSC`); `tmux` doubles every inner
    // `ESC` of the sequence it wraps.
    let doubles_escape = spans_lines;
    let mut index = body;
    while let Some(&character) = characters.get(index) {
        if character == ESCAPE {
            match characters.get(index + 1).copied() {
                Some('\\') => return StringScan::Removed(index + 2),
                Some(ESCAPE) if doubles_escape => index += 2,
                Some(next) if string_kind(next).is_some() && tag_stops_body(kind, next) => {
                    return StringScan::Unterminated;
                }
                Some(_) => index += 1,
                None => return StringScan::Unterminated,
            }
            continue;
        }
        // The string terminator in its 8-bit spelling ends every family; a
        // bell ends only an `OSC`.
        if character == '\u{9c}' {
            return StringScan::Removed(index + 1);
        }
        if c1_stops_body(kind, character) {
            return StringScan::Unterminated;
        }
        if !spans_lines && matches!(character, '\r' | '\n') {
            return StringScan::Unterminated;
        }
        if character == '\u{07}' && kind == StringKind::Osc {
            return StringScan::Removed(index + 1);
        }
        index += 1;
    }
    StringScan::Unterminated
}

/// Remove terminal escape sequences and control characters from child output.
///
/// A child controls its own output completely, so anything it prints must be
/// treated as untrusted input to whatever renders the captured text. Escape
/// sequences can overwrite the screen, rewrite the clipboard, embed
/// hyperlinks, retitle a window, or make a terminal answer a device query;
/// none of that is part of what a command produced. Every sequence is removed
/// whole: control sequences (`CSI`), string sequences (`OSC`, `DCS`, `SOS`,
/// `PM`, `APC` in both their ESC and 8-bit C1 spellings, ended by a bell or
/// by the string terminator in either encoding), and the remaining two- and
/// three-character escapes alike.
///
/// A string sequence with no terminator drops only its introducer and the
/// scan then resumes as ordinary text, so a title a program left unterminated
/// keeps every output line after it instead of losing the rest of the text. A
/// control sequence whose parameters exceed their bound ends at the bound for
/// the same reason.
pub(crate) fn sanitize_terminal_output(text: &str) -> String {
    if !text.chars().any(char::is_control) {
        return text.to_owned();
    }
    let characters: Vec<char> = text.chars().collect();
    let mut clean = String::with_capacity(text.len());
    let mut index = 0_usize;
    while let Some(&character) = characters.get(index) {
        index += 1;
        if character == ESCAPE {
            match characters.get(index) {
                None => break,
                Some('[') => index = control_sequence_end(&characters, index + 1),
                Some(tag) => {
                    let body = index + 1;
                    match string_kind(*tag) {
                        Some(kind) => match string_scan(&characters, body, kind) {
                            StringScan::Removed(end) => index = end,
                            // The introducer is dropped; the payload is read
                            // again as ordinary text from just after it.
                            StringScan::Unterminated => index = body,
                        },
                        // Character set and line size designations carry one
                        // further byte; every other two-character escape ends
                        // at its final byte.
                        None => {
                            index +=
                                1 + usize::from(matches!(tag, '(' | ')' | '*' | '+' | '#' | '%'));
                        }
                    }
                }
            }
            continue;
        }
        if let Some(kind) = c1_string_kind(character) {
            match string_scan(&characters, index, kind) {
                StringScan::Removed(end) => index = end,
                StringScan::Unterminated => {}
            }
            continue;
        }
        if !is_terminal_control(character) {
            clean.push(character);
        }
    }
    clean
}

/// Index just past a `CSI` sequence whose introducer ends at `start`.
fn control_sequence_end(characters: &[char], start: usize) -> usize {
    let mut index = start;
    let mut parameters = 0_usize;
    let mut intermediates = 0_usize;
    while let Some(&character) = characters.get(index) {
        match character {
            '\x30'..='\x3f'
                if intermediates == 0 && parameters < MAX_CONTROL_SEQUENCE_PARAMETERS =>
            {
                parameters += 1;
            }
            '\x20'..='\x2f' if intermediates < MAX_CONTROL_SEQUENCE_INTERMEDIATES => {
                intermediates += 1;
            }
            '\x40'..='\x7e' => return index + 1,
            _ => return index,
        }
        index += 1;
    }
    index
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeMap;
    use std::ffi::OsString;
    use std::path::PathBuf;

    use hermes_core::SecretScope;

    use super::{
        BoundedBuffer, MAX_CONTROL_SEQUENCE_PARAMETERS, TERMINAL_IDENTITY_ENV_KEYS,
        TRUNCATION_MARKER, capture_bounded, capture_bounded_with_secrets,
        clipboard_helper_env_from, inherited_env_from, merge_env_entries_with,
        sanitize_inherited_path, sanitize_terminal_output,
    };

    #[test]
    fn known_terminal_identity_vars_are_stripped_but_user_settings_survive() {
        let mut inherited = BTreeMap::new();
        for key in TERMINAL_IDENTITY_ENV_KEYS {
            inherited.insert((*key).to_owned(), "1".to_owned());
        }
        inherited.insert("TERM".to_owned(), "xterm-256color".to_owned());
        inherited.insert(
            "KITTY_CONFIG_DIRECTORY".to_owned(),
            "/home/user/.config/kitty".to_owned(),
        );
        inherited.insert(
            "ZELLIJ_CONFIG_DIR".to_owned(),
            "/home/user/.config/zellij".to_owned(),
        );
        inherited.insert(
            "VSCODE_GIT_IPC_HANDLE".to_owned(),
            "/tmp/vscode-git.sock".to_owned(),
        );

        let merged = merge_env_entries_with(inherited, &BTreeMap::new(), false);
        for key in TERMINAL_IDENTITY_ENV_KEYS {
            assert!(
                !merged.iter().any(|(candidate, _)| candidate == key),
                "known terminal identity variable {key} leaked"
            );
        }
        for (key, value) in [
            ("TERM", "xterm-256color"),
            ("KITTY_CONFIG_DIRECTORY", "/home/user/.config/kitty"),
            ("ZELLIJ_CONFIG_DIR", "/home/user/.config/zellij"),
            ("VSCODE_GIT_IPC_HANDLE", "/tmp/vscode-git.sock"),
        ] {
            assert!(
                merged
                    .iter()
                    .any(|(candidate, actual)| candidate == key && actual == value),
                "user setting {key} was stripped"
            );
        }
    }

    /// Mixed-case spellings of terminal identity variables, as a Windows
    /// process may inherit them, plus unrelated settings that must survive.
    fn mixed_case_environment() -> (BTreeMap<String, String>, BTreeMap<String, String>) {
        let mut inherited = BTreeMap::new();
        for key in [
            "term_program",
            "Term_Program_Version",
            "tmux",
            "WezTerm_Pane",
            "kitty_window_id",
            "LC_Terminal",
        ] {
            inherited.insert(key.to_owned(), "launching-terminal".to_owned());
        }
        for (key, value) in [
            ("TERM", "xterm-256color"),
            ("PATH", "/usr/bin"),
            ("KITTY_CONFIG_DIRECTORY", "/home/user/.config/kitty"),
            ("VSCODE_GIT_IPC_HANDLE", "/tmp/vscode-git.sock"),
            ("TERM_PROGRAMMING_NOTES", "kept"),
        ] {
            inherited.insert(key.to_owned(), value.to_owned());
        }
        let mut extra = BTreeMap::new();
        extra.insert("iTerm_Session_ID".to_owned(), "w0h0".to_owned());
        extra.insert("My_Custom_Setting".to_owned(), "kept".to_owned());
        (inherited, extra)
    }

    fn is_terminal_identity(key: &str) -> bool {
        TERMINAL_IDENTITY_ENV_KEYS.contains(&key.to_ascii_uppercase().as_str())
    }

    #[test]
    fn case_insensitive_merge_strips_mixed_case_terminal_identity_vars() {
        let (inherited, extra) = mixed_case_environment();
        let merged = merge_env_entries_with(inherited, &extra, true);
        for (key, value) in &merged {
            assert!(
                !is_terminal_identity(key),
                "terminal identity variable {key} survived a case-insensitive merge"
            );
            assert_ne!(
                value, "launching-terminal",
                "a terminal identity value survived for {key}"
            );
        }
        for (key, value) in [
            ("TERM", "xterm-256color"),
            ("PATH", "/usr/bin"),
            ("KITTY_CONFIG_DIRECTORY", "/home/user/.config/kitty"),
            ("VSCODE_GIT_IPC_HANDLE", "/tmp/vscode-git.sock"),
            ("TERM_PROGRAMMING_NOTES", "kept"),
            ("My_Custom_Setting", "kept"),
        ] {
            assert!(
                merged
                    .iter()
                    .any(|(candidate, actual)| candidate == key && actual == value),
                "unrelated variable {key} was stripped or rewritten"
            );
        }
        assert_eq!(merged.len(), 6, "{merged:?}");
    }

    #[test]
    fn case_insensitive_identity_also_covers_the_explicit_entry() {
        let inherited = BTreeMap::new();
        let mut extra = BTreeMap::new();
        extra.insert("TmUx".to_owned(), "/tmp/tmux-1,0,0".to_owned());
        extra.insert("LANG".to_owned(), "C.UTF-8".to_owned());
        let merged = merge_env_entries_with(inherited, &extra, true);
        assert!(
            merged.iter().all(|(key, _)| !is_terminal_identity(key)),
            "{merged:?}"
        );
        assert_eq!(merged, vec![("LANG".to_owned(), "C.UTF-8".to_owned())]);
    }

    #[test]
    fn case_sensitive_merge_keeps_differently_cased_spellings() {
        let (mut inherited, extra) = mixed_case_environment();
        inherited.insert("TERM_PROGRAM".to_owned(), "launching-terminal".to_owned());
        let merged = merge_env_entries_with(inherited, &extra, false);
        assert!(
            !merged.iter().any(|(key, _)| key == "TERM_PROGRAM"),
            "an exactly spelled identity variable must still be stripped"
        );
        for key in [
            "term_program",
            "Term_Program_Version",
            "tmux",
            "WezTerm_Pane",
        ] {
            assert!(
                merged.iter().any(|(candidate, _)| candidate == key),
                "{key} is a distinct variable on a case-sensitive platform and must survive"
            );
        }
        assert!(
            merged
                .iter()
                .any(|(candidate, _)| candidate == "iTerm_Session_ID"),
            "an explicit differently-cased spelling survives a case-sensitive merge"
        );
    }

    #[test]
    fn sanitizer_strips_every_escape_sequence_whole() {
        // OSC 52 clipboard write terminated by a bell.
        assert_eq!(
            sanitize_terminal_output("before\x1b]52;c;SGVsbG8=\x07after"),
            "beforeafter"
        );
        // OSC 8 hyperlinks terminated by the string terminator.
        assert_eq!(
            sanitize_terminal_output("\x1b]8;;https://example.invalid\x1b\\link\x1b]8;;\x1b\\"),
            "link"
        );
        assert_eq!(
            sanitize_terminal_output("\x1b[31mred\x1b[0m plain"),
            "red plain"
        );
        assert_eq!(
            sanitize_terminal_output("\x1b[2J\x1b[H\x1b]0;title\x07ok"),
            "ok"
        );
        assert_eq!(sanitize_terminal_output("\x1bP+q544e\x1b\\x"), "x");
        // Character set designation, save cursor, restore cursor.
        assert_eq!(sanitize_terminal_output("\x1b(Btext\x1b7\x1b8"), "text");
        assert_eq!(sanitize_terminal_output("tail\x1b"), "tail");
        assert_eq!(sanitize_terminal_output("\x1b\\"), "");
    }

    #[test]
    fn sanitizer_keeps_layout_controls_and_drops_the_rest() {
        assert_eq!(
            sanitize_terminal_output("line1\r\nline2\tend"),
            "line1\r\nline2\tend"
        );
        // NUL, backspace, DEL, and the C1 controls NEL and CSI carry no text.
        assert_eq!(
            sanitize_terminal_output("a\x00b\x08c\u{7f}d\u{85}e\u{9b}f"),
            "abcdef"
        );
        let plain = "plain output without controls";
        assert_eq!(sanitize_terminal_output(plain), plain);
    }

    #[test]
    fn control_strings_remove_payload_with_either_st_encoding() {
        // Every DCS, SOS, PM, and APC introducer, in its ESC and 8-bit C1
        // spellings, removes its payload up to the string terminator in either
        // encoding.
        for introducer in [
            "\x1bP", "\u{90}", "\x1bX", "\u{98}", "\x1b^", "\u{9e}", "\x1b_", "\u{9f}",
        ] {
            for terminator in ["\x1b\\", "\u{9c}"] {
                let raw =
                    format!("before{introducer}control payload\nmore payload{terminator}after");
                assert_eq!(
                    sanitize_terminal_output(&raw),
                    "beforeafter",
                    "{introducer:?} with {terminator:?}"
                );
            }
        }
    }

    #[test]
    fn osc_preserves_visible_text_with_either_control_encoding() {
        for introducer in ["\x1b]", "\u{9d}"] {
            for terminator in ["\x07", "\x1b\\", "\u{9c}"] {
                let raw = format!("before{introducer}0;window title{terminator}after");
                assert_eq!(
                    sanitize_terminal_output(&raw),
                    "beforeafter",
                    "{introducer:?} with {terminator:?}"
                );
            }
        }
    }

    #[test]
    fn truncated_string_stops_before_next_control_string() {
        // Output cut in the middle of one string leaves its payload visible
        // up to the next introducer, which is scanned as a sequence of its
        // own.
        for (truncated_start, next_start) in [
            ("\u{90}", "\x1bP"),
            ("\x1bP", "\u{90}"),
            ("\u{9d}", "\x1b]"),
            ("\x1b]", "\u{9d}"),
            ("\u{90}", "\u{9d}"),
            ("\x1b]", "\x1bP"),
            ("\u{98}", "\x1bX"),
            ("\x1bX", "\u{98}"),
        ] {
            let raw =
                format!("before{truncated_start}unfinished\nvisible{next_start}data\u{9c}after");
            assert_eq!(
                sanitize_terminal_output(&raw),
                "beforeunfinished\nvisibleafter",
                "{truncated_start:?} before {next_start:?}"
            );
        }
    }

    #[test]
    fn sos_consumes_embedded_command_introducers() {
        for start in ["\x1bX", "\u{98}"] {
            let raw = format!("before{start}data\x1bPmore data\u{9c}after");
            assert_eq!(sanitize_terminal_output(&raw), "beforeafter", "{start:?}");
        }
    }

    #[test]
    fn unterminated_osc_keeps_the_lines_after_it() {
        for introducer in ["\x1b]", "\u{9d}"] {
            // `printf '\033]0;build'` with no bell: the next hyperlink's
            // terminator must not close it, so the lines after the title
            // survive.
            let raw = format!(
                "{introducer}0;build\nerror: keep me\nand me\n\x1b]8;;http://u\x1b\\docs\x1b]8;;\x1b\\"
            );
            assert_eq!(
                sanitize_terminal_output(&raw),
                "0;build\nerror: keep me\nand me\ndocs",
                "{introducer:?}"
            );
            // Clipboard and inline-image payloads span lines (wrapped base64,
            // a truncation notice): still removed whole.
            let clipboard = format!("a{introducer}52;c;QUJD\nREVG\n\x07b");
            assert_eq!(sanitize_terminal_output(&clipboard), "ab", "{introducer:?}");
            let image = format!(
                "a{introducer}1337;File=inline=1:QUJD\n\n... [OUTPUT TRUNCATED] ...\n\nREVG\x07b"
            );
            assert_eq!(sanitize_terminal_output(&image), "ab", "{introducer:?}");
        }
    }

    #[test]
    fn tmux_passthrough_is_removed_whole() {
        // tmux wraps a sequence in `ESC P tmux; ... ESC \` and doubles each
        // inner ESC. A doubled ESC is an escaped byte, not the start of a new
        // control string, so the wrapper must not fall apart.
        for inner_end in ["\x07", "\x1b\x1b\\"] {
            let raw = format!("a\x1bPtmux;\x1b\x1b]52;c;QUJD{inner_end}\x1b\\b");
            assert_eq!(sanitize_terminal_output(&raw), "ab", "{inner_end:?}");
        }
    }

    #[test]
    fn screen_passthrough_is_removed_whole_with_its_parameters() {
        // GNU screen wraps a sequence in `ESC P ... ESC \` without doubling the
        // inner ESC, so the whole DCS wrapper and its `screen;` parameter
        // prefix must go with the wrapped sequence.
        for raw in [
            "a\x1bPscreen;\x1b]52;c;QUJD\x07\x1b\\b",
            "a\x1bPscreen;\x1b]52;c;QUJD\x1b\\b",
            "a\x1bPscreen;\x1b]1337;File=inline=1:QUJD\x07\x1b\\b",
            "a\x1bPscreen;\x1b_Gi=1;QUJD\x1b\\\x1b\\b",
            "a\x1bP\x1b]52;c;QUJD\x07\x1b\\b",
        ] {
            assert_eq!(sanitize_terminal_output(raw), "ab", "{raw:?}");
        }
        // The inner terminator alone still closes the wrapped sequence when
        // the outer wrapper omits its own string terminator.
        assert_eq!(
            sanitize_terminal_output("a\x1bPscreen;\x1b]52;c;QUJD\x07b"),
            "ab"
        );
    }

    #[test]
    fn unclosed_control_strings_stay_linear() {
        // Twenty thousand unclosed titles, twenty thousand unclosed clipboard
        // writes, and fifty thousand doubled escapes: a quadratic rescan of
        // the text before each introducer would not finish; the scan walks
        // each character once and the visible lines survive.
        use std::fmt::Write as _;
        let mut titles = String::new();
        let mut clipboard = String::new();
        for index in 0..20_000 {
            let _ = write!(titles, "\x1b]0;t{index}\nline {index}\n");
            let _ = write!(clipboard, "\x1b]52;c;{index}\nline {index}\n");
        }
        let tmux_even = format!("\x1bP{}\nline 0", "\x1b\x1b".repeat(50_000));
        let tmux_odd = format!("\x1b]52;{}\x1b\nline 0", "\x1b\x1b".repeat(50_000));
        for raw in [titles, clipboard, tmux_even, tmux_odd] {
            let started = std::time::Instant::now();
            let cleaned = sanitize_terminal_output(&raw);
            assert!(
                started.elapsed().as_secs() < 30,
                "sanitizing {} characters took {:?}",
                raw.len(),
                started.elapsed()
            );
            assert!(
                cleaned.contains("line 0"),
                "{:?} lost its text",
                raw.get(..64)
            );
        }
    }

    #[test]
    fn sanitizer_bounds_malformed_sequences_and_resumes_as_text() {
        // An unterminated title drops only its introducer: the parameter bytes
        // and payload survive as ordinary text instead of being swallowed.
        let unterminated = format!("\x1b]0;{}", "x".repeat(4_106));
        assert_eq!(
            sanitize_terminal_output(&unterminated),
            format!("0;{}", "x".repeat(4_106))
        );

        let runaway = format!(
            "\x1b[{}m after",
            "0".repeat(MAX_CONTROL_SEQUENCE_PARAMETERS + 1)
        );
        assert_eq!(sanitize_terminal_output(&runaway), "0m after");

        // A new escape inside an unterminated string is scanned on its own, so
        // nothing after it is lost and the payload stays visible.
        assert_eq!(
            sanitize_terminal_output("\x1b]0;lost\x1b[31mkept"),
            "0;lostkept"
        );
    }

    #[test]
    fn capture_bounded_redacts_a_credential_once_it_is_whole_again() {
        let token = format!("ghp_{}", "A".repeat(40));
        let interleaved = format!(
            "pre {}{}{}{}{}",
            &token[..10],
            "\x1b[0m",
            &token[10..20],
            "\x1b]8;;https://example.invalid\x1b\\",
            &token[20..]
        );
        let (captured, truncated) = capture_bounded(interleaved.as_bytes(), 4096);

        assert!(!truncated);
        assert!(!captured.contains("ghp_"), "captured token: {captured:?}");
        assert!(
            !captured.contains('\u{1b}'),
            "captured escape: {captured:?}"
        );
    }

    #[test]
    fn truncated_buffer_sanitizes_head_and_tail_separately() {
        // The head keeps the start of a clipboard write and the tail keeps its
        // terminator, with the middle dropped by truncation. The head's
        // partial write has no terminator, so its introducer is dropped and
        // its parameter bytes and payload stay visible as ordinary text.
        let mut buffer = BoundedBuffer::new(20);
        buffer.push(b"ab\x1b]52;c;");
        buffer.push(b"SGVsbG8=\x07cd");
        assert!(!buffer.is_truncated());
        buffer.push(b"!");
        let captured = buffer.finish();

        assert!(buffer.is_truncated());
        assert_eq!(captured, format!("ab52;c;S{TRUNCATION_MARKER}VsbG8=cd!"));
    }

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

    #[test]
    fn clipboard_helpers_get_the_display_but_never_hermes_credentials() {
        let credential = ["credential", "-value"].concat();
        let lookup = |key: &str| -> Option<OsString> {
            match key {
                "DISPLAY" => Some(OsString::from(":7")),
                "HOME" => Some(OsString::from("/home/person")),
                "PATH" => Some(OsString::from("/usr/bin")),
                "HERMES_API_KEY" => Some(OsString::from(credential.as_str())),
                _ => None,
            }
        };
        let extra = BTreeMap::from([
            ("HELPER_MODE".to_owned(), "emit".to_owned()),
            ("HERMES_TOKEN".to_owned(), credential.clone()),
        ]);

        let environment = clipboard_helper_env_from(lookup, &extra);
        let values: BTreeMap<_, _> = environment.into_iter().collect();

        assert_eq!(values.get("DISPLAY").map(String::as_str), Some(":7"));
        assert_eq!(values.get("HOME").map(String::as_str), Some("/home/person"));
        assert_eq!(values.get("HELPER_MODE").map(String::as_str), Some("emit"));
        assert!(!values.contains_key("HERMES_API_KEY"));
        assert!(!values.contains_key("HERMES_TOKEN"));
        assert!(!values.values().any(|value| value == &credential));
    }
}
