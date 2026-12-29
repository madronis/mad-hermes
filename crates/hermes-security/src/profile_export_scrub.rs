//! Secret and credential scrubbing for profile exports.
//!
//! Profile exports ship a staged copy of a profile tree. This module scrubs that
//! copy fail-closed:
//!
//! - Listed text suffixes and names are scrubbed regardless of size, and any
//!   other small file (at most 1 MiB, no NUL in the first 8 KiB) is scrubbed as
//!   text too. Symlinks with unlisted names stay links, binaries and large files
//!   stay byte-for-byte.
//! - JSON secret envelopes (`{"encoding", "value"}`) are masked structurally.
//! - `config.yaml` and its hand-named copies are judged by key and parsed value:
//!   literal credentials under credential keys are masked, while references
//!   (`${VAR}`, `Bearer ${VAR}`, `op://...`), templates, env lookups, docs
//!   samples, switches, normal credential-file paths (POSIX, tilde, Windows,
//!   referenced), and settings beside credentials stay intact.
//! - Credential keys, argument-list flags, assignments, known token prefixes,
//!   private-key blocks, bearer/basic headers, URL userinfo, and phone numbers
//!   are scrubbed even beside a `base_url`.
//! - The bundled skill manifest keeps generated `name:md5` hashes intact.
//! - Rewritten files keep their UTF-8 BOM, CRLF line endings, and permissions.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
#[cfg(unix)]
use std::ffi::{OsStr, OsString};
use std::fs;
#[cfg(not(unix))]
use std::fs::OpenOptions;
use std::io::{self, Read, Write};
#[cfg(unix)]
use std::os::fd::{AsFd, OwnedFd};
#[cfg(unix)]
use std::path::Component;
use std::path::Path;
#[cfg(not(unix))]
use std::path::PathBuf;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};

use regex::{Captures, Regex};
#[cfg(unix)]
use rustix::fs::{
    AtFlags, CWD, FileType as RustixFileType, Mode, OFlags, fchmod, fstat, openat, renameat,
    statat, unlinkat,
};
#[cfg(unix)]
use rustix::io::Errno;
use serde_json::Value;

/// Maximum size of an unlisted text file that is still scrubbed.
pub const UNLISTED_TEXT_MAX_BYTES: u64 = 1024 * 1024;

/// Number of leading bytes inspected for a NUL byte.
pub const TEXT_SNIFF_BYTES: usize = 8192;

const EXPORT_REDACT_SUFFIXES: [&str; 25] = [
    ".md",
    ".txt",
    ".yaml",
    ".yml",
    ".json",
    ".jsonl",
    ".toml",
    ".ini",
    ".cfg",
    ".conf",
    ".py",
    ".sh",
    ".bash",
    ".zsh",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".css",
    ".html",
    ".xml",
    ".csv",
    ".env",
    ".properties",
    ".envrc",
];

const EXPORT_REDACT_NAMES: [&str; 1] = [".cursorrules"];

/// Whether `path` names `config.yaml` or a hand-named copy of it.
#[must_use]
pub fn is_config_yaml_path(path: &Path) -> bool {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    name == "config.yaml" || name.to_ascii_lowercase().starts_with("config.yaml.")
}

/// Whether an unlisted file is small enough and text-shaped enough to scrub.
///
/// A symlink stays a link and is not treated as small text: scrubbing it would
/// replace the link with a copy of its target, which may lie outside the
/// profile.
#[must_use]
pub fn is_small_text_file(path: &Path) -> bool {
    let Ok(metadata) = fs::symlink_metadata(path) else {
        return false;
    };
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return false;
    }
    if metadata.len() > UNLISTED_TEXT_MAX_BYTES {
        return false;
    }
    let Ok(mut file) = fs::File::open(path) else {
        return false;
    };
    let mut buffer = [0_u8; TEXT_SNIFF_BYTES];
    let Ok(read) = file.read(&mut buffer) else {
        return false;
    };
    !buffer[..read].contains(&0)
}

/// Whether an export scrub should process `path`.
#[must_use]
pub fn should_redact_export_file(path: &Path) -> bool {
    let name = path
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or_default();
    let lower = name.to_ascii_lowercase();
    let suffix = path
        .extension()
        .and_then(|value| value.to_str())
        .map_or_else(String::new, |value| {
            format!(".{}", value.to_ascii_lowercase())
        });
    EXPORT_REDACT_NAMES.contains(&name)
        || lower.ends_with(".env.example")
        || is_config_yaml_path(path)
        || EXPORT_REDACT_SUFFIXES.contains(&suffix.as_str())
        || is_small_text_file(path)
}

/// Whether `text` is exactly the generated `name:md5` bundled skill manifest.
///
/// Only this generated shape is exempt from scrubbing; any other content keeps
/// the normal secret pass.
#[must_use]
pub fn is_bundled_manifest_text(text: &str) -> bool {
    static MANIFEST_RE: LazyLock<Option<Regex>> =
        LazyLock::new(|| Regex::new(r"\A(?:[^:\n]+:(?:[0-9a-f]{32})?\n)*\z").ok());
    MANIFEST_RE
        .as_ref()
        .is_some_and(|pattern| pattern.is_match(text))
}

fn mask_envelopes_value(value: &mut Value) -> bool {
    match value {
        Value::Array(items) => {
            let mut changed = false;
            for item in items {
                changed |= mask_envelopes_value(item);
            }
            changed
        }
        Value::Object(map) => {
            let envelope = map.len() == 2
                && map.contains_key("encoding")
                && map
                    .get("value")
                    .and_then(Value::as_str)
                    .is_some_and(|value| !value.is_empty());
            if envelope {
                map.insert("value".to_owned(), Value::String("***".to_owned()));
                return true;
            }
            let mut changed = false;
            for item in map.values_mut() {
                changed |= mask_envelopes_value(item);
            }
            changed
        }
        _ => false,
    }
}

struct JsonStringToken {
    end: usize,
    content_start: usize,
    content_end: usize,
    decoded: String,
}

fn scan_json_string(text: &str, start: usize) -> Option<JsonStringToken> {
    let bytes = text.as_bytes();
    if bytes.get(start) != Some(&b'"') {
        return None;
    }
    let content_start = start + 1;
    let mut pos = content_start;
    let mut decoded = String::new();
    while pos < bytes.len() {
        let byte = bytes[pos];
        match byte {
            b'"' => {
                return Some(JsonStringToken {
                    end: pos + 1,
                    content_start,
                    content_end: pos,
                    decoded,
                });
            }
            b'\\' => {
                pos += 1;
                let escaped = *bytes.get(pos)?;
                pos += 1;
                match escaped {
                    b'"' => decoded.push('"'),
                    b'\\' => decoded.push('\\'),
                    b'/' => decoded.push('/'),
                    b'b' => decoded.push('\u{0008}'),
                    b'f' => decoded.push('\u{000C}'),
                    b'n' => decoded.push('\n'),
                    b'r' => decoded.push('\r'),
                    b't' => decoded.push('\t'),
                    b'u' => {
                        let hex = text.get(pos..pos + 4)?;
                        let code = u32::from_str_radix(hex, 16).ok()?;
                        decoded.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                        pos += 4;
                    }
                    _ => return None,
                }
            }
            0x00..=0x1F => return None,
            _ => {
                let character = text.get(pos..)?.chars().next()?;
                decoded.push(character);
                pos += character.len_utf8();
            }
        }
    }
    None
}

fn consume_json_literal(bytes: &[u8], start: usize) -> Option<usize> {
    let mut pos = start;
    while pos < bytes.len()
        && !matches!(
            bytes[pos],
            b' ' | b'\t' | b'\r' | b'\n' | b',' | b'}' | b']'
        )
    {
        pos += 1;
    }
    (pos > start).then_some(pos)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ObjectPhase {
    KeyOrEnd,
    Colon,
    Value,
    CommaOrEnd,
}

struct ObjectFrame {
    entries: usize,
    has_encoding: bool,
    pending_value_key: bool,
    value_span: Option<(usize, usize)>,
    phase: ObjectPhase,
}

impl ObjectFrame {
    fn new() -> Self {
        Self {
            entries: 0,
            has_encoding: false,
            pending_value_key: false,
            value_span: None,
            phase: ObjectPhase::KeyOrEnd,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrayPhase {
    ValueOrEnd,
    CommaOrEnd,
}

enum JsonFrame {
    Object(ObjectFrame),
    Array(ArrayPhase),
}

fn close_json_object(text: &str, stack: &mut Vec<JsonFrame>, edits: &mut Vec<Edit>) -> Option<()> {
    let Some(JsonFrame::Object(object)) = stack.pop() else {
        return None;
    };
    if let Some((start, end)) = object.value_span
        && object.entries == 2
        && object.has_encoding
    {
        let current = text.get(start..end)?;
        if current != "***" {
            edits.push(Edit {
                start,
                end,
                replacement: "***".to_owned(),
            });
        }
    }
    Some(())
}

#[allow(clippy::too_many_lines, clippy::cognitive_complexity)]
fn mask_secret_envelopes_iterative(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let mut pos = 0;
    let mut stack: Vec<JsonFrame> = Vec::new();
    let mut root_done = false;
    let mut edits = Vec::new();
    loop {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if stack.is_empty() {
            if root_done {
                if pos != bytes.len() {
                    return None;
                }
                break;
            }
            let byte = *bytes.get(pos)?;
            match byte {
                b'{' => {
                    pos += 1;
                    stack.push(JsonFrame::Object(ObjectFrame::new()));
                }
                b'[' => {
                    pos += 1;
                    stack.push(JsonFrame::Array(ArrayPhase::ValueOrEnd));
                }
                b'"' => {
                    let token = scan_json_string(text, pos)?;
                    pos = token.end;
                    root_done = true;
                }
                _ => {
                    pos = consume_json_literal(bytes, pos)?;
                    root_done = true;
                }
            }
            continue;
        }
        let byte = *bytes.get(pos)?;
        let is_object = matches!(stack.last(), Some(JsonFrame::Object(_)));
        if is_object {
            let Some(JsonFrame::Object(object)) = stack.last() else {
                return None;
            };
            let phase = object.phase;
            match phase {
                ObjectPhase::KeyOrEnd => {
                    if byte == b'}' {
                        pos += 1;
                        close_json_object(text, &mut stack, &mut edits)?;
                        if stack.is_empty() {
                            root_done = true;
                        }
                    } else if byte == b'"' {
                        let token = scan_json_string(text, pos)?;
                        if let Some(JsonFrame::Object(object)) = stack.last_mut() {
                            object.entries += 1;
                            if token.decoded == "encoding" {
                                object.has_encoding = true;
                            }
                            object.pending_value_key = token.decoded == "value";
                            object.phase = ObjectPhase::Colon;
                        }
                        pos = token.end;
                    } else {
                        return None;
                    }
                }
                ObjectPhase::Colon => {
                    if byte != b':' {
                        return None;
                    }
                    pos += 1;
                    if let Some(JsonFrame::Object(object)) = stack.last_mut() {
                        object.phase = ObjectPhase::Value;
                    }
                }
                ObjectPhase::Value => match byte {
                    b'{' => {
                        if let Some(JsonFrame::Object(object)) = stack.last_mut() {
                            object.pending_value_key = false;
                            object.phase = ObjectPhase::CommaOrEnd;
                        }
                        pos += 1;
                        stack.push(JsonFrame::Object(ObjectFrame::new()));
                    }
                    b'[' => {
                        if let Some(JsonFrame::Object(object)) = stack.last_mut() {
                            object.pending_value_key = false;
                            object.phase = ObjectPhase::CommaOrEnd;
                        }
                        pos += 1;
                        stack.push(JsonFrame::Array(ArrayPhase::ValueOrEnd));
                    }
                    b'"' => {
                        let token = scan_json_string(text, pos)?;
                        if let Some(JsonFrame::Object(object)) = stack.last_mut() {
                            if object.pending_value_key && token.content_end > token.content_start {
                                object.value_span = Some((token.content_start, token.content_end));
                            }
                            object.pending_value_key = false;
                            object.phase = ObjectPhase::CommaOrEnd;
                        }
                        pos = token.end;
                    }
                    _ => {
                        let end = consume_json_literal(bytes, pos)?;
                        if let Some(JsonFrame::Object(object)) = stack.last_mut() {
                            object.pending_value_key = false;
                            object.phase = ObjectPhase::CommaOrEnd;
                        }
                        pos = end;
                    }
                },
                ObjectPhase::CommaOrEnd => {
                    if byte == b',' {
                        pos += 1;
                        if let Some(JsonFrame::Object(object)) = stack.last_mut() {
                            object.phase = ObjectPhase::KeyOrEnd;
                        }
                    } else if byte == b'}' {
                        pos += 1;
                        close_json_object(text, &mut stack, &mut edits)?;
                        if stack.is_empty() {
                            root_done = true;
                        }
                    } else {
                        return None;
                    }
                }
            }
        } else {
            let Some(JsonFrame::Array(phase)) = stack.last() else {
                return None;
            };
            let phase = *phase;
            match phase {
                ArrayPhase::ValueOrEnd => match byte {
                    b']' => {
                        pos += 1;
                        stack.pop();
                        if stack.is_empty() {
                            root_done = true;
                        }
                    }
                    b'{' => {
                        if let Some(JsonFrame::Array(array_phase)) = stack.last_mut() {
                            *array_phase = ArrayPhase::CommaOrEnd;
                        }
                        pos += 1;
                        stack.push(JsonFrame::Object(ObjectFrame::new()));
                    }
                    b'[' => {
                        if let Some(JsonFrame::Array(array_phase)) = stack.last_mut() {
                            *array_phase = ArrayPhase::CommaOrEnd;
                        }
                        pos += 1;
                        stack.push(JsonFrame::Array(ArrayPhase::ValueOrEnd));
                    }
                    b'"' => {
                        let token = scan_json_string(text, pos)?;
                        if let Some(JsonFrame::Array(array_phase)) = stack.last_mut() {
                            *array_phase = ArrayPhase::CommaOrEnd;
                        }
                        pos = token.end;
                    }
                    _ => {
                        let end = consume_json_literal(bytes, pos)?;
                        if let Some(JsonFrame::Array(array_phase)) = stack.last_mut() {
                            *array_phase = ArrayPhase::CommaOrEnd;
                        }
                        pos = end;
                    }
                },
                ArrayPhase::CommaOrEnd => {
                    if byte == b',' {
                        pos += 1;
                        if let Some(JsonFrame::Array(array_phase)) = stack.last_mut() {
                            *array_phase = ArrayPhase::ValueOrEnd;
                        }
                    } else if byte == b']' {
                        pos += 1;
                        stack.pop();
                        if stack.is_empty() {
                            root_done = true;
                        }
                    } else {
                        return None;
                    }
                }
            }
        }
    }
    if edits.is_empty() {
        None
    } else {
        Some(apply_edits(text, edits))
    }
}

/// Structurally mask secret envelopes in a JSON document.
///
/// A too-deep document rejected by the recursive parser is still scanned by an
/// iterative token pass so deeply nested secret envelopes are masked. Non-JSON
/// text is returned unchanged. The input is never rejected or returned
/// half-written.
#[must_use]
pub fn mask_secret_envelopes(text: &str) -> String {
    if let Ok(mut document) = serde_json::from_str::<Value>(text) {
        if !mask_envelopes_value(&mut document) {
            return text.to_owned();
        }
        return serde_json::to_string_pretty(&document).unwrap_or_else(|_| {
            mask_secret_envelopes_iterative(text).unwrap_or_else(|| text.to_owned())
        });
    }
    mask_secret_envelopes_iterative(text).unwrap_or_else(|| text.to_owned())
}

static PRIVATE_KEY_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(
        r"-----BEGIN[A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----[\s\S]*?-----END[A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----",
    )
    .ok()
});
static AGE_SECRET_KEY_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"AGE-SECRET-KEY-1[0-9A-Z]{20,}").ok());
static KNOWN_TOKEN_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(
        r"(?:sk-[A-Za-z0-9_-]{10,}|gh[pousr]_[A-Za-z0-9]{10,}|github_pat_[A-Za-z0-9_]{10,}|AIza[A-Za-z0-9_-]{20,}|xox[a-eprs]-[A-Za-z0-9-]{10,}|xai-[A-Za-z0-9_-]{20,}|gsk_[A-Za-z0-9]{10,}|pplx-[A-Za-z0-9]{10,}|hf_[A-Za-z0-9]{10,}|npm_[A-Za-z0-9]{10,}|glpat-[A-Za-z0-9_-]{10,}|AKIA[0-9A-Z]{16}|whsec_[A-Za-z0-9+/=_-]{20,}|sbp_[A-Fa-f0-9]{20,}|pk-lf-[A-Za-z0-9_-]{8,}|sk-lf-[A-Za-z0-9_-]{8,}|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,})",
    )
    .ok()
});
static AUTH_HEADER_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)(\bauthorization\s*[:=]\s*(?:bearer|basic)\s+['\"]?)([^\s'\"`,;&}\[\]()<>]+)"#,
    )
    .ok()
});
static BEARER_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?i)(\bBearer\s+)([A-Za-z0-9._~+/=-]{8,})").ok());
static URL_USERINFO_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(://[^/\s:@]+:)([^/\s@]+)(@)").ok());
static PHONE_RE: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(r"\+\d[\d() -]{7,}\d").ok());

fn replace_captures<F>(input: &str, pattern: Option<&Regex>, mut transform: F) -> String
where
    F: FnMut(&Captures<'_>, &str) -> Option<String>,
{
    let Some(pattern) = pattern else {
        return input.to_owned();
    };
    let mut output = String::with_capacity(input.len());
    let mut cursor = 0;
    for captures in pattern.captures_iter(input) {
        let Some(full) = captures.get(0) else {
            continue;
        };
        if let Some(replacement) = transform(&captures, input) {
            output.push_str(&input[cursor..full.start()]);
            output.push_str(&replacement);
            cursor = full.end();
        }
    }
    output.push_str(&input[cursor..]);
    output
}

fn redact_private_key_blocks(text: &str, marker: &str) -> String {
    let mut output = replace_captures(text, PRIVATE_KEY_RE.as_ref(), |_, _| {
        Some(marker.to_owned())
    });
    output = replace_captures(&output, AGE_SECRET_KEY_RE.as_ref(), |_, _| {
        Some(marker.to_owned())
    });
    output
}

fn redact_known_tokens(text: &str) -> String {
    replace_captures(text, KNOWN_TOKEN_RE.as_ref(), |_, _| Some("***".to_owned()))
}

fn redact_headers_and_bearers(text: &str) -> String {
    let mut output = replace_captures(text, AUTH_HEADER_RE.as_ref(), |captures, _| {
        Some(format!("{}***", &captures[1]))
    });
    output = replace_captures(&output, BEARER_RE.as_ref(), |captures, _| {
        Some(format!("{}***", &captures[1]))
    });
    output
}

fn redact_url_userinfo(text: &str) -> String {
    replace_captures(text, URL_USERINFO_RE.as_ref(), |captures, _| {
        Some(format!("{}***{}", &captures[1], &captures[3]))
    })
}

fn redact_phone_numbers(text: &str) -> String {
    replace_captures(text, PHONE_RE.as_ref(), |_, _| Some("***".to_owned()))
}

fn is_password_key_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("password")
        || lower.contains("passwd")
        || lower == "pass"
        || lower.ends_with("_pass")
        || lower == "pw"
        || lower.ends_with("_pw")
}

fn split_key_words(key: &str) -> Vec<String> {
    let mut spaced = String::with_capacity(key.len() + 4);
    let mut previous_lower = false;
    for character in key.chars() {
        if previous_lower && character.is_ascii_uppercase() {
            spaced.push('_');
        }
        spaced.push(character);
        previous_lower = character.is_ascii_lowercase() || character.is_ascii_digit();
    }
    spaced
        .split(|character: char| !character.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

/// Whether a mapping key names a credential field.
#[must_use]
pub fn is_secret_field_name(key: &str) -> bool {
    const EXACT: [&str; 20] = [
        "access_token",
        "refresh_token",
        "id_token",
        "auth_token",
        "token",
        "api_key",
        "apikey",
        "client_secret",
        "secret",
        "password",
        "passwd",
        "private_key",
        "credential",
        "credentials",
        "authorization",
        "bearer",
        "secret_value",
        "raw_secret",
        "secret_input",
        "key_material",
    ];
    const SUFFIXES: [&str; 8] = [
        "apikey",
        "api_key",
        "token",
        "secret",
        "password",
        "passwd",
        "credential",
        "credentials",
    ];
    const QUALIFIERS: [&str; 9] = [
        "secret",
        "private",
        "signing",
        "encryption",
        "encrypt",
        "master",
        "hmac",
        "symmetric",
        "access",
    ];
    let normalized_key = key.replace('-', "_");
    let key = normalized_key
        .strip_suffix("_hash")
        .unwrap_or(&normalized_key);
    let folded = key.to_ascii_lowercase();
    if EXACT.contains(&folded.as_str()) {
        return true;
    }
    if SUFFIXES.iter().any(|suffix| folded.ends_with(*suffix)) {
        return true;
    }
    let words = split_key_words(key);
    if words.len() < 2 || words.last().map(String::as_str) != Some("key") {
        return false;
    }
    words[..words.len() - 1]
        .iter()
        .any(|word| QUALIFIERS.contains(&word.as_str()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    None,
    Named,
    Grouped,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    Scalar,
    Mapping,
    Sequence,
}

fn credential_role(key: &str, shape: Shape, parent: Role) -> Role {
    let name = key.replace('-', "_");
    let group = shape != Shape::Scalar;
    let hash_base = name.strip_suffix("_hash").unwrap_or(&name);
    if is_secret_field_name(hash_base) || (parent == Role::Named && name == "value") {
        return Role::Named;
    }
    if group {
        let singular = name.strip_suffix('s').unwrap_or(&name);
        if is_secret_field_name(singular) {
            if shape == Shape::Mapping || name.to_ascii_lowercase().ends_with("tokens") {
                return Role::Grouped;
            }
            return Role::Named;
        }
    }
    if parent == Role::Named || (parent != Role::None && !group) {
        Role::Grouped
    } else {
        Role::None
    }
}

fn is_placeholder_switch(value: &str) -> bool {
    static SWITCH_RE: LazyLock<Option<Regex>> =
        LazyLock::new(|| Regex::new(r"(?i)^(?:true|false|yes|no|on|off|null|none|default)$").ok());
    SWITCH_RE
        .as_ref()
        .is_some_and(|pattern| pattern.is_match(value))
}

fn is_bracket_placeholder(value: &str) -> bool {
    static BRACKET_RE: LazyLock<Option<Regex>> =
        LazyLock::new(|| Regex::new(r"(?i)^<[a-z]+(?:[ _-][a-z]+)*>$").ok());
    BRACKET_RE
        .as_ref()
        .is_some_and(|pattern| pattern.is_match(value))
}

fn is_template_reference(value: &str) -> bool {
    let candidate = if value.starts_with("${") || value.starts_with("{{") {
        value
    } else {
        let Some((word, rest)) = value.split_once(char::is_whitespace) else {
            return false;
        };
        if word.is_empty()
            || !word
                .chars()
                .all(|character| character.is_ascii_alphabetic())
        {
            return false;
        }
        rest.trim_start()
    };
    if let Some(inner) = candidate
        .strip_prefix("${")
        .and_then(|rest| rest.strip_suffix('}'))
    {
        return !inner.is_empty() && !inner.contains('}') && !inner.contains(":-");
    }
    if let Some(inner) = candidate
        .strip_prefix("{{")
        .and_then(|rest| rest.strip_suffix("}}"))
    {
        return !inner.is_empty() && !inner.contains('}');
    }
    false
}

/// Whether a value is a reference, template, docs placeholder, or switch rather
/// than a literal credential.
#[must_use]
pub fn is_not_a_credential(value: &str) -> bool {
    static ENV_LOOKUP_RE: LazyLock<Option<Regex>> =
        LazyLock::new(|| Regex::new(r"(?i)^(?:os\.(?:getenv|environ)|process\.env)\b.*$").ok());
    if value.chars().all(char::is_whitespace) || value == "***" {
        return true;
    }
    if is_placeholder_switch(value) || is_bracket_placeholder(value) || is_template_reference(value)
    {
        return true;
    }
    if value.starts_with("op://") && value.len() > "op://".len() {
        return true;
    }
    ENV_LOOKUP_RE
        .as_ref()
        .is_some_and(|pattern| pattern.is_match(value))
}

/// Normalize a credential-file path the way export classification does.
///
/// Leading `${VAR}` references and a Windows drive prefix are stripped when a
/// separator follows, and backslashes become slashes so POSIX, tilde, Windows,
/// UNC, and referenced paths all share one judgment.
#[must_use]
pub fn normalized_credential_path(value: &str) -> String {
    let mut remainder = value;
    if value.starts_with("${") {
        let mut cursor = 0;
        while let Some(rest) = remainder.get(cursor..) {
            if !rest.starts_with("${") {
                break;
            }
            let Some(close) = rest.find('}') else {
                break;
            };
            cursor += close + 1;
        }
        let stripped = &remainder[cursor..];
        if stripped.starts_with('/') || stripped.starts_with('\\') {
            remainder = stripped;
        }
    } else {
        let bytes = value.as_bytes();
        if bytes.len() >= 3
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && matches!(bytes[2], b'/' | b'\\')
        {
            remainder = &value[2..];
        }
    }
    remainder.replace('\\', "/")
}

fn has_opaque_path_segment(path: &str) -> bool {
    path.split('/').any(|segment| {
        segment.len() >= 16
            && !segment.contains('.')
            && segment
                .chars()
                .any(|character| character.is_ascii_lowercase())
            && segment
                .chars()
                .any(|character| character.is_ascii_uppercase())
            && segment.chars().any(|character| character.is_ascii_digit())
    })
}

fn looks_like_opaque_credential(value: &str) -> bool {
    if value == "***" {
        return false;
    }
    if value.len() >= 16 && value.chars().all(|character| character.is_ascii_hexdigit()) {
        return true;
    }
    if value.len() >= 20
        && value.chars().all(|character| {
            character.is_ascii_alphanumeric()
                || matches!(character, '_' | '.' | '/' | '+' | '=' | '-')
        })
    {
        return true;
    }
    if value.len() < 12 {
        return false;
    }
    let lower = value
        .chars()
        .any(|character| character.is_ascii_lowercase());
    let upper = value
        .chars()
        .any(|character| character.is_ascii_uppercase());
    let digit = value.chars().any(|character| character.is_ascii_digit());
    [lower, upper, digit]
        .into_iter()
        .filter(|present| *present)
        .count()
        >= 2
}

fn is_name_or_host(value: &str) -> bool {
    static NAME_OR_HOST_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
        Regex::new(
            r"^[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+$|^[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*(?:\.[A-Za-z]{2,10}(?::\d+)?|:\d+)$",
        )
        .ok()
    });
    NAME_OR_HOST_RE
        .as_ref()
        .is_some_and(|pattern| pattern.is_match(value))
}

fn is_literal_credential(name: &str, value: &str, role: Role) -> bool {
    if role == Role::None {
        return false;
    }
    if role == Role::Named {
        let path = normalized_credential_path(value);
        if path.starts_with('/') || path.starts_with("~/") {
            let effective_name = if name.is_empty() { "token" } else { name };
            return is_password_key_name(effective_name) || has_opaque_path_segment(&path);
        }
        return !is_not_a_credential(value);
    }
    if is_not_a_credential(value) || value.contains("://") {
        return false;
    }
    let path = normalized_credential_path(value);
    if path.starts_with('/') || path.starts_with("~/") {
        return has_opaque_path_segment(&path);
    }
    if is_name_or_host(value) {
        return false;
    }
    looks_like_opaque_credential(value)
}

#[derive(Debug, Clone)]
struct Edit {
    start: usize,
    end: usize,
    replacement: String,
}

#[derive(Debug, Clone)]
struct FlowScalar {
    span: (usize, usize),
    value: String,
}

#[derive(Debug, Clone)]
enum FlowNode {
    Mapping(Vec<(FlowScalar, FlowNode)>),
    Sequence(Vec<FlowNode>),
    Scalar(FlowScalar),
    Alias { name: String, span: (usize, usize) },
}

impl FlowNode {
    fn shape(&self) -> Shape {
        match self {
            Self::Mapping(_) => Shape::Mapping,
            Self::Sequence(_) => Shape::Sequence,
            Self::Scalar(_) | Self::Alias { .. } => Shape::Scalar,
        }
    }

    fn as_scalar(&self) -> Option<&FlowScalar> {
        match self {
            Self::Scalar(scalar) => Some(scalar),
            _ => None,
        }
    }
}

struct FlowParser<'a> {
    source: &'a str,
    base: usize,
    position: usize,
}

impl<'a> FlowParser<'a> {
    fn new(source: &'a str, base: usize) -> Self {
        Self {
            source,
            base,
            position: 0,
        }
    }

    fn remaining(&self) -> &'a str {
        self.source.get(self.position..).unwrap_or_default()
    }

    fn peek(&self) -> Option<char> {
        self.remaining().chars().next()
    }

    fn skip_whitespace(&mut self) {
        while self.peek().is_some_and(char::is_whitespace) {
            if let Some(character) = self.peek() {
                self.position += character.len_utf8();
            }
        }
    }

    fn parse(mut self) -> Result<FlowNode, ()> {
        self.skip_whitespace();
        let node = self.parse_value()?;
        self.skip_whitespace();
        if self.position == self.source.len() {
            Ok(node)
        } else {
            Err(())
        }
    }

    fn parse_value(&mut self) -> Result<FlowNode, ()> {
        self.skip_whitespace();
        match self.peek() {
            Some('{') => self.parse_mapping(),
            Some('[') => self.parse_sequence(),
            Some('\'' | '"') => Ok(FlowNode::Scalar(self.parse_quoted()?)),
            Some('*') => {
                let alias_start = self.position;
                self.position += 1;
                let start = self.position;
                while self.peek().is_some_and(|character| {
                    !matches!(character, ',' | ']' | '}' | ' ' | '\t' | '\n')
                }) {
                    if let Some(character) = self.peek() {
                        self.position += character.len_utf8();
                    }
                }
                Ok(FlowNode::Alias {
                    name: self
                        .source
                        .get(start..self.position)
                        .unwrap_or_default()
                        .to_owned(),
                    span: (self.base + alias_start, self.base + self.position),
                })
            }
            Some(_) => Ok(FlowNode::Scalar(self.parse_plain(false)?)),
            None => Err(()),
        }
    }

    fn parse_plain(&mut self, stop_at_colon: bool) -> Result<FlowScalar, ()> {
        let start = self.position;
        while let Some(character) = self.peek() {
            if matches!(character, ',' | ']' | '}') || (stop_at_colon && character == ':') {
                break;
            }
            self.position += character.len_utf8();
        }
        let raw = self.source.get(start..self.position).ok_or(())?;
        let trimmed = raw.trim_end();
        if trimmed.is_empty() {
            return Err(());
        }
        let end = start + trimmed.len();
        Ok(FlowScalar {
            span: (self.base + start, self.base + end),
            value: trimmed.to_owned(),
        })
    }

    fn parse_quoted(&mut self) -> Result<FlowScalar, ()> {
        let quote = self.peek().ok_or(())?;
        let start = self.position;
        self.position += quote.len_utf8();
        let mut value = String::new();
        while let Some(character) = self.peek() {
            self.position += character.len_utf8();
            if character == quote {
                if quote == '\'' && self.peek() == Some('\'') {
                    value.push('\'');
                    self.position += 1;
                    continue;
                }
                return Ok(FlowScalar {
                    span: (self.base + start, self.base + self.position),
                    value,
                });
            }
            if quote == '"' && character == '\\' {
                let Some(escaped) = self.peek() else {
                    return Err(());
                };
                self.position += escaped.len_utf8();
                match escaped {
                    'n' => value.push('\n'),
                    'r' => value.push('\r'),
                    't' => value.push('\t'),
                    '\\' | '"' | '\'' => value.push(escaped),
                    other => value.push(other),
                }
            } else {
                value.push(character);
            }
        }
        Err(())
    }

    fn parse_key(&mut self) -> Result<FlowScalar, ()> {
        self.skip_whitespace();
        if matches!(self.peek(), Some('\'' | '"')) {
            self.parse_quoted()
        } else {
            self.parse_plain(true)
        }
    }

    fn parse_sequence(&mut self) -> Result<FlowNode, ()> {
        self.position += 1;
        let mut items = Vec::new();
        loop {
            self.skip_whitespace();
            match self.peek() {
                Some(']') => {
                    self.position += 1;
                    return Ok(FlowNode::Sequence(items));
                }
                Some(',') => {
                    self.position += 1;
                }
                None => return Err(()),
                Some(_) => items.push(self.parse_value()?),
            }
        }
    }

    fn parse_mapping(&mut self) -> Result<FlowNode, ()> {
        self.position += 1;
        let mut entries = Vec::new();
        loop {
            self.skip_whitespace();
            match self.peek() {
                Some('}') => {
                    self.position += 1;
                    return Ok(FlowNode::Mapping(entries));
                }
                Some(',') => {
                    self.position += 1;
                }
                None => return Err(()),
                Some(_) => {
                    let key = self.parse_key()?;
                    self.skip_whitespace();
                    if self.peek() == Some(':') {
                        self.position += 1;
                    } else {
                        return Err(());
                    }
                    let value = self.parse_value()?;
                    entries.push((key, value));
                }
            }
        }
    }
}

fn parse_flow(source: &str, base: usize) -> Result<FlowNode, ()> {
    FlowParser::new(source, base).parse()
}

fn flow_contains_secret_key(node: &FlowNode) -> bool {
    match node {
        FlowNode::Mapping(entries) => entries.iter().any(|(key, value)| {
            is_secret_field_name(&key.value) || flow_contains_secret_key(value)
        }),
        FlowNode::Sequence(items) => items.iter().any(flow_contains_secret_key),
        FlowNode::Scalar(_) | FlowNode::Alias { .. } => false,
    }
}

fn split_anchor(text: &str) -> Option<(&str, &str)> {
    let rest = text.strip_prefix('&')?;
    let (name, remainder) = rest
        .split_once(char::is_whitespace)
        .map_or((rest, ""), |(name, remainder)| {
            (name, remainder.trim_start())
        });
    if name.is_empty() {
        return None;
    }
    Some((name, remainder))
}

fn scan_flow_end(text: &str, start: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    if !matches!(bytes.get(start).copied(), Some(b'{' | b'[')) {
        return None;
    }
    let mut depth = 0_usize;
    let mut pos = start;
    let mut single = false;
    let mut double = false;
    let mut escaped = false;
    while pos < bytes.len() {
        let byte = bytes[pos];
        if single {
            if byte == b'\'' {
                if bytes.get(pos + 1) == Some(&b'\'') {
                    pos += 2;
                    continue;
                }
                single = false;
            }
            pos += 1;
            continue;
        }
        if double {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                double = false;
            }
            pos += 1;
            continue;
        }
        match byte {
            b'\'' => single = true,
            b'"' => double = true,
            b'{' | b'[' => depth += 1,
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(pos + 1);
                }
            }
            _ => {}
        }
        pos += 1;
    }
    None
}

fn parse_inline_node(value: &ParsedValue) -> Option<FlowNode> {
    if value.text.starts_with('{') || value.text.starts_with('[') {
        return parse_flow(&value.text, value.start).ok();
    }
    if let Some(alias) = value.text.strip_prefix('*') {
        let alias = alias.trim();
        if alias.is_empty() {
            return None;
        }
        return Some(FlowNode::Alias {
            name: alias.to_owned(),
            span: (value.start, value.end),
        });
    }
    let (_, raw) = split_tag(&value.text);
    Some(FlowNode::Scalar(FlowScalar {
        span: (value.start, value.end),
        value: decode_yaml_scalar(raw),
    }))
}

fn parse_block_node(
    lines: &[LineSource<'_>],
    start: usize,
    parent_indent: usize,
) -> Option<(FlowNode, usize)> {
    let mut index = start;
    while index < lines.len() {
        let trimmed = lines[index].content.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            index += 1;
            continue;
        }
        break;
    }
    let first = lines.get(index)?;
    let indent = leading_indent(first.content);
    if indent <= parent_indent {
        return None;
    }
    let trimmed = first.content.trim();
    if trimmed == "-" || trimmed.starts_with("- ") {
        parse_block_sequence(lines, index, indent)
    } else {
        parse_block_mapping(lines, index, indent)
    }
}

#[allow(clippy::cognitive_complexity)]
fn parse_block_mapping(
    lines: &[LineSource<'_>],
    mut index: usize,
    indent: usize,
) -> Option<(FlowNode, usize)> {
    let mut entries = Vec::new();
    while index < lines.len() {
        let content = lines[index].content;
        let trimmed = content.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            index += 1;
            continue;
        }
        let current_indent = leading_indent(content);
        if current_indent < indent {
            break;
        }
        if current_indent > indent {
            index += 1;
            continue;
        }
        if trimmed == "-" || trimmed.starts_with("- ") || trimmed.starts_with('?') {
            break;
        }
        let mapping = parse_line_mapping(&lines[index])?;
        let key = FlowScalar {
            span: mapping.key_span,
            value: mapping.key_text,
        };
        if let Some(value) = mapping.value {
            let node = parse_inline_node(&value)?;
            entries.push((key, node));
            index += 1;
        } else if let Some((child, next)) = parse_block_node(lines, index + 1, indent) {
            entries.push((key, child));
            index = next;
        } else {
            let point = lines[index].start + content.len();
            entries.push((
                key,
                FlowNode::Scalar(FlowScalar {
                    span: (point, point),
                    value: String::new(),
                }),
            ));
            index += 1;
        }
    }
    Some((FlowNode::Mapping(entries), index))
}

fn parse_block_sequence(
    lines: &[LineSource<'_>],
    mut index: usize,
    indent: usize,
) -> Option<(FlowNode, usize)> {
    let mut items = Vec::new();
    while index < lines.len() {
        let content = lines[index].content;
        let trimmed = content.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            index += 1;
            continue;
        }
        let current_indent = leading_indent(content);
        if current_indent < indent {
            break;
        }
        if current_indent != indent || !(trimmed == "-" || trimmed.starts_with("- ")) {
            break;
        }
        let after_dash = trimmed.strip_prefix('-')?.trim_start();
        if after_dash.is_empty() {
            if let Some((child, next)) = parse_block_node(lines, index + 1, indent) {
                items.push(child);
                index = next;
            } else {
                index += 1;
            }
            continue;
        }
        let item_text = after_dash.trim_end();
        let offset = content.find(item_text)?;
        let item_start = lines[index].start + offset;
        let parsed = ParsedValue {
            start: item_start,
            end: item_start + item_text.len(),
            text: item_text.to_owned(),
        };
        items.push(parse_inline_node(&parsed)?);
        index += 1;
    }
    Some((FlowNode::Sequence(items), index))
}

fn yaml_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "''"))
}

#[derive(Debug, Clone)]
struct LineSource<'a> {
    start: usize,
    content: &'a str,
}

fn source_lines(text: &str) -> Vec<LineSource<'_>> {
    let mut lines = Vec::new();
    let mut start = 0;
    for raw in text.split_inclusive('\n') {
        let content = raw.trim_end_matches('\n').trim_end_matches('\r');
        lines.push(LineSource { start, content });
        start += raw.len();
    }
    lines
}

fn leading_indent(content: &str) -> usize {
    content
        .bytes()
        .take_while(|byte| matches!(byte, b' ' | b'\t'))
        .count()
}

fn find_comment_start(region: &str) -> Option<usize> {
    let mut single = false;
    let mut double = false;
    let mut escaped = false;
    let mut previous_space = true;
    for (index, character) in region.char_indices() {
        if escaped {
            escaped = false;
            previous_space = false;
            continue;
        }
        if double && character == '\\' {
            escaped = true;
            continue;
        }
        if character == '\'' && !double {
            single = !single;
        } else if character == '"' && !single {
            double = !double;
        } else if character == '#' && !single && !double && previous_space {
            return Some(index);
        }
        previous_space = character == ' ' || character == '\t' || character == ':';
    }
    None
}

fn find_mapping_colon(content: &str) -> Option<usize> {
    let mut single = false;
    let mut double = false;
    let mut escaped = false;
    for (index, character) in content.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if double && character == '\\' {
            escaped = true;
            continue;
        }
        if character == '\'' && !double {
            single = !single;
        } else if character == '"' && !single {
            double = !double;
        } else if character == '#' && !single && !double {
            return None;
        } else if character == ':' && !single && !double {
            return Some(index);
        }
    }
    None
}

fn decode_yaml_scalar(raw: &str) -> String {
    let raw = raw.trim();
    if raw.len() >= 2 && raw.starts_with('\'') && raw.ends_with('\'') {
        return raw[1..raw.len() - 1].replace("''", "'");
    }
    if raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"') {
        let inner = &raw[1..raw.len() - 1];
        let mut decoded = String::with_capacity(inner.len());
        let mut escaped = false;
        for character in inner.chars() {
            if escaped {
                match character {
                    'n' => decoded.push('\n'),
                    'r' => decoded.push('\r'),
                    't' => decoded.push('\t'),
                    '\\' | '"' => decoded.push(character),
                    other => decoded.push(other),
                }
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else {
                decoded.push(character);
            }
        }
        return decoded;
    }
    raw.to_owned()
}

fn split_tag(raw: &str) -> (usize, &str) {
    if raw.starts_with('!')
        && let Some(index) = raw.find(char::is_whitespace)
    {
        let rest = raw[index..].trim_start();
        return (
            index + raw[index..].len() - raw[index..].trim_start().len(),
            rest,
        );
    }
    (0, raw)
}

fn looks_like_secret_key(key: &str) -> bool {
    let redacted = redact_known_tokens(key);
    redacted != key || redact_private_key_blocks(key, "***") != key
}

fn unique_masked_key(existing: &mut BTreeSet<String>) -> String {
    let mut candidate = "***".to_owned();
    let mut suffix = 1_usize;
    while existing.contains(&candidate) {
        suffix += 1;
        candidate = format!("*** {suffix}");
    }
    existing.insert(candidate.clone());
    candidate
}

struct LineMapping {
    key_span: (usize, usize),
    key_text: String,
    value: Option<ParsedValue>,
}

struct ParsedValue {
    start: usize,
    end: usize,
    text: String,
}

fn parse_line_mapping(line: &LineSource<'_>) -> Option<LineMapping> {
    let content = line.content;
    let indent = leading_indent(content);
    let trimmed = content.get(indent..)?;
    if trimmed.is_empty()
        || trimmed.starts_with('#')
        || trimmed == "-"
        || trimmed.starts_with("- ")
        || trimmed.starts_with('?')
    {
        return None;
    }
    let colon = find_mapping_colon(trimmed)?;
    let colon_absolute = indent + colon;
    let next_byte = content.as_bytes().get(colon_absolute + 1);
    if next_byte.is_some_and(|byte| !byte.is_ascii_whitespace()) {
        return None;
    }
    let key_part = trimmed.get(..colon)?.trim();
    if key_part.is_empty()
        || (key_part.contains(char::is_whitespace) && !key_part.starts_with(['\'', '"']))
    {
        return None;
    }
    let leading_key_space = trimmed.get(..colon)?.len() - trimmed.get(..colon)?.trim_start().len();
    let key_start = line.start + indent + leading_key_space;
    let key_end = key_start + key_part.len();
    let region = content.get(colon_absolute + 1..)?;
    let comment = find_comment_start(region).unwrap_or(region.len());
    let value_region = region.get(..comment)?;
    let trimmed_value = value_region.trim();
    let value = if trimmed_value.is_empty() {
        None
    } else {
        let leading_value_space = value_region.len() - value_region.trim_start().len();
        let start = line.start + colon_absolute + 1 + leading_value_space;
        Some(ParsedValue {
            start,
            end: start + trimmed_value.len(),
            text: trimmed_value.to_owned(),
        })
    };
    Some(LineMapping {
        key_span: (key_start, key_end),
        key_text: decode_yaml_scalar(key_part),
        value,
    })
}

fn nested_shape(lines: &[LineSource<'_>], index: usize, indent: usize) -> Shape {
    for line in lines.iter().skip(index + 1) {
        let trimmed = line.content.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let next_indent = leading_indent(line.content);
        if next_indent <= indent {
            break;
        }
        return if trimmed == "-" || trimmed.starts_with("- ") {
            Shape::Sequence
        } else {
            Shape::Mapping
        };
    }
    Shape::Scalar
}

fn is_block_scalar_header(value: &str) -> bool {
    let (_, rest) = split_tag(value);
    let rest = rest.trim_start();
    rest.starts_with('|') || rest.starts_with('>')
}

fn is_bare_sequence_block_scalar_header(trimmed: &str) -> bool {
    trimmed
        .strip_prefix('-')
        .is_some_and(|rest| is_block_scalar_header(rest.trim_start()))
}

fn block_scalar_bounds(
    lines: &[LineSource<'_>],
    index: usize,
    parent_indent: usize,
) -> (usize, usize, String) {
    let header_end = lines[index].start + lines[index].content.len();
    let mut content_end = header_end;
    let mut pieces = Vec::new();
    let mut next_index = index + 1;
    while next_index < lines.len() {
        let content = lines[next_index].content;
        if content.trim().is_empty() {
            next_index += 1;
            continue;
        }
        let indent = leading_indent(content);
        if indent <= parent_indent {
            break;
        }
        content_end = lines[next_index].start + content.len();
        pieces.push(content.trim().to_owned());
        next_index += 1;
    }
    (next_index, content_end, pieces.join("\n"))
}

fn is_secret_cli_flag(flag: &str) -> bool {
    static FLAG_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
        Regex::new(
            r"(?i)^--?(?:password|passwd|passphrase|pass|token|api[-_]?key|apikey|client[-_]?secret|access[-_]?key|account[-_]?key|auth[-_]?token|session[-_]?token|secret|bearer|credential)s?$",
        )
        .ok()
    });
    FLAG_RE
        .as_ref()
        .is_some_and(|pattern| pattern.is_match(flag.trim()))
}

struct Frame {
    indent: usize,
    child_role: Role,
    last_sequence_flag: Option<String>,
}

struct MappingScope {
    indent: usize,
    used_names: BTreeSet<String>,
}

struct StructuralScrubber<'a> {
    text: &'a str,
    lines: Vec<LineSource<'a>>,
    edits: Vec<Edit>,
    frames: Vec<Frame>,
    scopes: Vec<MappingScope>,
    anchors: BTreeMap<String, FlowNode>,
}

impl<'a> StructuralScrubber<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            text,
            lines: source_lines(text),
            edits: Vec::new(),
            frames: Vec::new(),
            scopes: Vec::new(),
            anchors: BTreeMap::new(),
        }
    }

    fn run(mut self) -> Result<String, ()> {
        let mut index = 0;
        while index < self.lines.len() {
            let (skip, sequence_item, indent) = {
                let content = self.lines[index].content;
                let trimmed = content.trim();
                (
                    trimmed.is_empty() || trimmed.starts_with('#'),
                    trimmed == "-" || trimmed.starts_with("- "),
                    leading_indent(content),
                )
            };
            if skip {
                index += 1;
                continue;
            }
            while self
                .frames
                .last()
                .is_some_and(|frame| frame.indent >= indent)
            {
                self.frames.pop();
            }
            while self
                .scopes
                .last()
                .is_some_and(|scope| scope.indent > indent)
            {
                self.scopes.pop();
            }
            if sequence_item {
                index = self.process_sequence_item(index, indent)?;
                continue;
            }
            index = self.process_mapping_line(index, indent)?;
        }
        Ok(apply_edits(self.text, self.edits))
    }

    fn line_index_after_offset(&self, offset: usize) -> usize {
        self.lines
            .iter()
            .position(|line| line.start >= offset)
            .unwrap_or(self.lines.len())
    }

    #[allow(clippy::cognitive_complexity)]
    fn process_sequence_item(&mut self, index: usize, indent: usize) -> Result<usize, ()> {
        let (item, item_start) = {
            let line = &self.lines[index];
            let content = line.content;
            let trimmed = content.trim();
            let Some(after_dash) = trimmed.strip_prefix('-') else {
                return Ok(index + 1);
            };
            let after_dash_trim = after_dash.trim_start();
            if after_dash_trim.is_empty() {
                return Ok(index + 1);
            }
            let comment = find_comment_start(after_dash_trim).unwrap_or(after_dash_trim.len());
            let item = after_dash_trim
                .get(..comment)
                .unwrap_or(after_dash_trim)
                .trim_end();
            if item.is_empty() {
                return Ok(index + 1);
            }
            let offset_in_trimmed = trimmed.len() - after_dash_trim.len();
            let item_start = line.start + indent + offset_in_trimmed;
            (item.to_owned(), item_start)
        };
        let parent_role = self
            .frames
            .last()
            .map_or(Role::None, |frame| frame.child_role);
        let previous_flag = self
            .frames
            .last()
            .and_then(|frame| frame.last_sequence_flag.clone());
        let span = (item_start, item_start + item.len());
        let line_start = self.lines[index].start;
        let relative_start = item_start - line_start;
        let mapping = {
            let content = self.lines[index].content;
            let synthetic = LineSource {
                start: item_start,
                content: content.get(relative_start..).unwrap_or_default(),
            };
            parse_line_mapping(&synthetic)
        };
        if let Some(mapping) = mapping {
            let next_index = self.process_mapping(index, &mapping, relative_start)?;
            if let Some(frame) = self.frames.last_mut() {
                frame.last_sequence_flag = item.starts_with('-').then_some(item);
            }
            return Ok(next_index);
        }
        if let Some((anchor_name, anchor_rest)) = split_anchor(&item) {
            let rest_offset = item.len() - anchor_rest.len();
            let rest_start = item_start + rest_offset;
            if anchor_rest.is_empty() {
                if let Some((node, _)) = parse_block_node(&self.lines, index + 1, indent) {
                    self.anchors.insert(anchor_name.to_owned(), node);
                }
                if let Some(frame) = self.frames.last_mut() {
                    frame.last_sequence_flag = item.starts_with('-').then_some(item);
                }
                return Ok(index + 1);
            }
            if anchor_rest.starts_with('{') || anchor_rest.starts_with('[') {
                let end = scan_flow_end(self.text, rest_start).ok_or(())?;
                let node = {
                    let source = self.text.get(rest_start..end).ok_or(())?;
                    parse_flow(source, rest_start)?
                };
                self.anchors.insert(anchor_name.to_owned(), node.clone());
                self.walk_flow(&node, parent_role, "", previous_flag.as_deref())?;
                let next_index = self.line_index_after_offset(end).max(index + 1);
                if let Some(frame) = self.frames.last_mut() {
                    frame.last_sequence_flag = item.starts_with('-').then_some(item);
                }
                return Ok(next_index);
            }
            let span = (rest_start, item_start + item.len());
            let (_, raw) = split_tag(anchor_rest);
            let decoded = decode_yaml_scalar(raw);
            self.anchors.insert(
                anchor_name.to_owned(),
                FlowNode::Scalar(FlowScalar {
                    span,
                    value: decoded.clone(),
                }),
            );
            self.apply_scalar_decision(span, "", parent_role, &decoded, previous_flag.as_deref());
            if let Some(frame) = self.frames.last_mut() {
                frame.last_sequence_flag = item.starts_with('-').then_some(item);
            }
            return Ok(index + 1);
        }
        if item.starts_with('{') || item.starts_with('[') {
            let flow = scan_flow_end(self.text, item_start).and_then(|end| {
                let source = self.text.get(item_start..end)?;
                parse_flow(source, item_start).ok().map(|node| (node, end))
            });
            if let Some((node, end)) = flow {
                self.walk_flow(&node, parent_role, "", previous_flag.as_deref())?;
                let next_index = self.line_index_after_offset(end).max(index + 1);
                if let Some(frame) = self.frames.last_mut() {
                    frame.last_sequence_flag = item.starts_with('-').then_some(item);
                }
                return Ok(next_index);
            }
            let (_, raw) = split_tag(&item);
            let value = decode_yaml_scalar(raw);
            self.apply_scalar_decision(span, "", parent_role, &value, previous_flag.as_deref());
        } else if let Some(alias_name) = item.strip_prefix('*') {
            let alias_name = alias_name.trim();
            if let Some(node) = self.anchors.get(alias_name).cloned() {
                if parent_role != Role::None || flow_contains_secret_key(&node) {
                    self.edits.push(Edit {
                        start: span.0,
                        end: span.1,
                        replacement: "'***'".to_owned(),
                    });
                }
                self.walk_flow(&node, parent_role, "", previous_flag.as_deref())?;
            } else {
                let (_, raw) = split_tag(&item);
                let value = decode_yaml_scalar(raw);
                self.apply_scalar_decision(span, "", parent_role, &value, previous_flag.as_deref());
            }
        } else {
            let (_, raw) = split_tag(&item);
            let value = decode_yaml_scalar(raw);
            self.apply_scalar_decision(span, "", parent_role, &value, previous_flag.as_deref());
        }
        if let Some(frame) = self.frames.last_mut() {
            frame.last_sequence_flag = item.starts_with('-').then_some(item);
        }
        Ok(index + 1)
    }

    fn ensure_scope(&mut self, indent: usize) {
        if self.scopes.last().map(|scope| scope.indent) != Some(indent) {
            self.scopes.push(MappingScope {
                indent,
                used_names: BTreeSet::new(),
            });
        }
    }

    fn mask_key_if_needed(&mut self, mapping: &LineMapping, indent: usize) {
        self.ensure_scope(indent);
        let chosen = {
            let Some(scope) = self.scopes.last_mut() else {
                return;
            };
            if looks_like_secret_key(&mapping.key_text) {
                Some(unique_masked_key(&mut scope.used_names))
            } else {
                scope.used_names.insert(mapping.key_text.clone());
                None
            }
        };
        if let Some(chosen) = chosen {
            self.edits.push(Edit {
                start: mapping.key_span.0,
                end: mapping.key_span.1,
                replacement: yaml_quote(&chosen),
            });
        }
    }

    fn process_mapping_line(&mut self, index: usize, indent: usize) -> Result<usize, ()> {
        let Some(mapping) = parse_line_mapping(&self.lines[index]) else {
            return Ok(index + 1);
        };
        self.process_mapping(index, &mapping, indent)
    }

    fn process_mapping(
        &mut self,
        index: usize,
        mapping: &LineMapping,
        indent: usize,
    ) -> Result<usize, ()> {
        let parent_role = self
            .frames
            .last()
            .map_or(Role::None, |frame| frame.child_role);
        self.mask_key_if_needed(mapping, indent);
        let Some(value) = mapping.value.as_ref() else {
            let shape = nested_shape(&self.lines, index, indent);
            self.frames.push(Frame {
                indent,
                child_role: credential_role(&mapping.key_text, shape, parent_role),
                last_sequence_flag: None,
            });
            return Ok(index + 1);
        };
        if value.text.starts_with('&')
            && let Some((anchor_name, anchor_rest)) = split_anchor(&value.text)
            && anchor_rest.is_empty()
        {
            if let Some((node, _)) = parse_block_node(&self.lines, index + 1, indent) {
                self.anchors.insert(anchor_name.to_owned(), node);
            }
            let shape = nested_shape(&self.lines, index, indent);
            self.frames.push(Frame {
                indent,
                child_role: credential_role(&mapping.key_text, shape, parent_role),
                last_sequence_flag: None,
            });
            return Ok(index + 1);
        }
        if is_block_scalar_header(&value.text) {
            let role = credential_role(&mapping.key_text, Shape::Scalar, parent_role);
            let (next_index, content_end, block_text) =
                block_scalar_bounds(&self.lines, index, indent);
            if is_literal_credential(&mapping.key_text, &block_text, role) {
                self.edits.push(Edit {
                    start: value.start,
                    end: content_end,
                    replacement: "'***'".to_owned(),
                });
            }
            return Ok(next_index);
        }
        if let Some(end) = self.process_inline_value(&mapping.key_text, value, parent_role)? {
            return Ok(self.line_index_after_offset(end).max(index + 1));
        }
        Ok(index + 1)
    }

    #[allow(clippy::cognitive_complexity)]
    fn process_inline_value(
        &mut self,
        key: &str,
        value: &ParsedValue,
        parent_role: Role,
    ) -> Result<Option<usize>, ()> {
        if value.text.starts_with('&') {
            let Some((anchor_name, anchor_rest)) = split_anchor(&value.text) else {
                return Ok(None);
            };
            if anchor_rest.is_empty() {
                return Ok(None);
            }
            let rest_offset = value.text.len() - anchor_rest.len();
            let rest_start = value.start + rest_offset;
            if anchor_rest.starts_with('{') || anchor_rest.starts_with('[') {
                let end = scan_flow_end(self.text, rest_start).ok_or(())?;
                let node = {
                    let source = self.text.get(rest_start..end).ok_or(())?;
                    parse_flow(source, rest_start)?
                };
                let role = credential_role(key, node.shape(), parent_role);
                self.anchors.insert(anchor_name.to_owned(), node.clone());
                self.walk_flow(&node, role, key, None)?;
                return Ok(Some(end));
            }
            let span = (rest_start, value.end);
            let (_, raw) = split_tag(anchor_rest);
            let decoded = decode_yaml_scalar(raw);
            self.anchors.insert(
                anchor_name.to_owned(),
                FlowNode::Scalar(FlowScalar {
                    span,
                    value: decoded.clone(),
                }),
            );
            let role = credential_role(key, Shape::Scalar, parent_role);
            self.apply_scalar_decision(span, key, role, &decoded, None);
            return Ok(None);
        }
        if let Some(alias) = value.text.strip_prefix('*') {
            let alias = alias.trim();
            if let Some(node) = self.anchors.get(alias).cloned() {
                let role = credential_role(key, node.shape(), parent_role);
                if role != Role::None || flow_contains_secret_key(&node) {
                    self.edits.push(Edit {
                        start: value.start,
                        end: value.end,
                        replacement: "'***'".to_owned(),
                    });
                }
                self.walk_flow(&node, role, key, None)?;
            }
            return Ok(None);
        }
        if value.text.starts_with('{') || value.text.starts_with('[') {
            let end = scan_flow_end(self.text, value.start).ok_or(())?;
            let node = {
                let source = self.text.get(value.start..end).ok_or(())?;
                parse_flow(source, value.start)?
            };
            let role = credential_role(key, node.shape(), parent_role);
            self.walk_flow(&node, role, key, None)?;
            return Ok(Some(end));
        }
        let (_, raw) = split_tag(&value.text);
        let decoded = decode_yaml_scalar(raw);
        let span = (value.start, value.end);
        let role = credential_role(key, Shape::Scalar, parent_role);
        self.apply_scalar_decision(span, key, role, &decoded, None);
        Ok(None)
    }

    fn apply_scalar_decision(
        &mut self,
        span: (usize, usize),
        name: &str,
        role: Role,
        value: &str,
        prefix: Option<&str>,
    ) {
        if role != Role::None && is_literal_credential(name, value, role) {
            self.edits.push(Edit {
                start: span.0,
                end: span.1,
                replacement: "'***'".to_owned(),
            });
            return;
        }
        if prefix.is_some_and(is_secret_cli_flag)
            && !value.starts_with('-')
            && !is_not_a_credential(value)
        {
            self.edits.push(Edit {
                start: span.0,
                end: span.1,
                replacement: "'***'".to_owned(),
            });
            return;
        }
        let redacted = redact_scalar_text(value);
        if redacted != value {
            self.edits.push(Edit {
                start: span.0,
                end: span.1,
                replacement: yaml_quote(&redacted),
            });
        }
    }

    fn walk_flow(
        &mut self,
        node: &FlowNode,
        role: Role,
        name: &str,
        prefix: Option<&str>,
    ) -> Result<(), ()> {
        match node {
            FlowNode::Mapping(entries) => {
                let mut used = BTreeSet::new();
                for (key, value) in entries {
                    if looks_like_secret_key(&key.value) {
                        let chosen = unique_masked_key(&mut used);
                        self.edits.push(Edit {
                            start: key.span.0,
                            end: key.span.1,
                            replacement: yaml_quote(&chosen),
                        });
                    } else {
                        used.insert(key.value.clone());
                    }
                    let child_role = credential_role(&key.value, value.shape(), role);
                    self.walk_flow(value, child_role, &key.value, None)?;
                }
            }
            FlowNode::Sequence(items) => {
                let mut previous_flag: Option<String> = None;
                for item in items {
                    self.walk_flow(item, role, "", previous_flag.as_deref())?;
                    previous_flag = item
                        .as_scalar()
                        .map(|scalar| scalar.value.clone())
                        .filter(|value| value.starts_with('-'));
                }
            }
            FlowNode::Scalar(scalar) => {
                self.apply_scalar_decision(scalar.span, name, role, &scalar.value, prefix);
            }
            FlowNode::Alias {
                name: alias_name,
                span,
            } => {
                if let Some(target) = self.anchors.get(alias_name).cloned() {
                    if role != Role::None || flow_contains_secret_key(&target) {
                        self.edits.push(Edit {
                            start: span.0,
                            end: span.1,
                            replacement: "'***'".to_owned(),
                        });
                    }
                    self.walk_flow(&target, role, name, prefix)?;
                }
            }
        }
        Ok(())
    }
}

fn apply_edits(text: &str, mut edits: Vec<Edit>) -> String {
    edits.sort_by_key(|edit| (edit.start, edit.end));
    edits.dedup_by(|first, second| first.start == second.start && first.end == second.end);
    let mut output = String::new();
    let mut cursor = 0;
    for edit in edits {
        if edit.start < cursor {
            continue;
        }
        output.push_str(text.get(cursor..edit.start).unwrap_or_default());
        output.push_str(&edit.replacement);
        cursor = edit.end;
    }
    output.push_str(text.get(cursor..).unwrap_or_default());
    output
}

fn structural_scrub(text: &str) -> Result<String, ()> {
    StructuralScrubber::new(text).run()
}

const CLI_FLAG_NAMES: &str = "password|passwd|passphrase|pass|token|api[-_]?key|apikey|client[-_]?secret|access[-_]?key|account[-_]?key|auth[-_]?token|session[-_]?token|secret|bearer|credential";

fn is_secret_env_key(key: &str) -> bool {
    if is_secret_field_name(key) {
        return true;
    }
    let upperish = key.chars().all(|character| {
        character.is_ascii_uppercase() || character.is_ascii_digit() || character == '_'
    });
    let tail = key
        .rsplit('_')
        .next()
        .unwrap_or_default()
        .to_ascii_uppercase();
    (upperish || key.contains('_'))
        && matches!(
            tail.as_str(),
            "KEY"
                | "TOKEN"
                | "SECRET"
                | "PASSWORD"
                | "PASSWD"
                | "PASS"
                | "PW"
                | "CREDENTIAL"
                | "CREDENTIALS"
                | "AUTH"
        )
}

fn redact_env_assignments(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut edits = Vec::new();
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        let is_start = byte.is_ascii_alphabetic() || byte == b'_';
        if !is_start {
            index += 1;
            continue;
        }
        let key_start = index;
        index += 1;
        while index < bytes.len() && index - key_start < 64 {
            let next = bytes[index];
            if next.is_ascii_alphanumeric() || next == b'_' {
                index += 1;
            } else {
                break;
            }
        }
        let key_end = index;
        let mut cursor = index;
        while cursor < bytes.len() && matches!(bytes[cursor], b' ' | b'\t') {
            cursor += 1;
        }
        if cursor >= bytes.len() || bytes[cursor] != b'=' {
            continue;
        }
        if key_start > 0 && matches!(bytes[key_start - 1], b'-' | b'?' | b'&' | b'.' | b'/') {
            continue;
        }
        let key = text.get(key_start..key_end).unwrap_or_default();
        if !is_secret_env_key(key) {
            continue;
        }
        cursor += 1;
        while cursor < bytes.len() && matches!(bytes[cursor], b' ' | b'\t') {
            cursor += 1;
        }
        let quote = bytes
            .get(cursor)
            .copied()
            .filter(|value| matches!(*value, b'\'' | b'"'));
        if quote.is_some() {
            cursor += 1;
        }
        let value_start = cursor;
        while cursor < bytes.len() {
            let next = bytes[cursor];
            if quote.is_some_and(|quote| next == quote) {
                break;
            }
            if quote.is_none() && (next.is_ascii_whitespace() || next == b'&' || next == b'\'') {
                break;
            }
            if next == b'\n' || next == b'\r' {
                break;
            }
            cursor += 1;
        }
        let value_end = cursor;
        let value = text.get(value_start..value_end).unwrap_or_default();
        if value.is_empty() || value == "***" || is_not_a_credential(value) {
            if quote.is_some() && cursor < bytes.len() {
                index = cursor + 1;
            } else {
                index = cursor.max(index + 1);
            }
            continue;
        }
        edits.push(Edit {
            start: value_start,
            end: value_end,
            replacement: "***".to_owned(),
        });
        if quote.is_some() && cursor < bytes.len() {
            index = cursor + 1;
        } else {
            index = cursor.max(index + 1);
        }
    }
    apply_edits(text, edits)
}

fn redact_cli_flags(text: &str) -> String {
    static ARGV_PAIR_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
        Regex::new(&format!(
            r#"(?P<fq>['"])(?P<flag>--?(?:{CLI_FLAG_NAMES})s?)(?P<fq2>['"])(?P<sep>\s*,\s*)(?P<vq>['"])(?P<val>[^'"]*)(?P<vq2>['"])"#
        ))
        .ok()
    });
    static CLI_FLAG_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
        Regex::new(&format!(
            r#"(?P<flag>--?(?:{CLI_FLAG_NAMES})s?)(?P<sep>\s*=|\s+)(?P<q>['\"]?)(?P<val>[^\s'\",\]}}]+)"#
        ))
        .ok()
    });
    let output = replace_captures(text, ARGV_PAIR_RE.as_ref(), |captures, _| {
        if captures["fq"] != captures["fq2"] || captures["vq"] != captures["vq2"] {
            return None;
        }
        let value = captures.name("val")?.as_str();
        if value == "***" || is_not_a_credential(value) {
            return None;
        }
        Some(format!(
            "{}{}{}{}{}***{}",
            &captures["fq"],
            &captures["flag"],
            &captures["fq2"],
            &captures["sep"],
            &captures["vq"],
            &captures["vq2"]
        ))
    });
    replace_captures(&output, CLI_FLAG_RE.as_ref(), |captures, source| {
        let full = captures.get(0)?;
        if let Some(previous) = source[..full.start()].chars().next_back()
            && (previous.is_ascii_alphanumeric() || matches!(previous, '_' | '-'))
        {
            return None;
        }
        let value = captures.name("val")?.as_str();
        if value == "***" || is_not_a_credential(value) {
            return None;
        }
        Some(format!(
            "{}{}{}***",
            &captures["flag"], &captures["sep"], &captures["q"]
        ))
    })
}

fn fallback_line_mapping(body: &str) -> Option<LineMapping> {
    let indent = leading_indent(body);
    let after_indent = body.get(indent..)?;
    if let Some(after_dash) = after_indent.strip_prefix('-') {
        let first = after_dash.chars().next()?;
        if !first.is_whitespace() {
            let line = LineSource {
                start: 0,
                content: body,
            };
            return parse_line_mapping(&line);
        }
        let item = after_dash.trim_start();
        if item.is_empty() {
            return None;
        }
        let rest_abs = indent + 1 + (after_dash.len() - after_dash.trim_start().len());
        let line = LineSource {
            start: rest_abs,
            content: body.get(rest_abs..)?,
        };
        return parse_line_mapping(&line);
    }
    let line = LineSource {
        start: 0,
        content: body,
    };
    parse_line_mapping(&line)
}

fn replace_body_value(body: &str, value: &ParsedValue, replacement: &str) -> String {
    let mut replaced = String::with_capacity(body.len() + replacement.len());
    replaced.push_str(body.get(..value.start).unwrap_or_default());
    replaced.push_str(replacement);
    replaced.push_str(body.get(value.end..).unwrap_or_default());
    replaced
}

fn redact_mapping_entry(
    body: &str,
    mapping: &LineMapping,
    parent_role: Role,
    preserve_parsed_flow: bool,
) -> String {
    let Some(value) = mapping.value.as_ref() else {
        return body.to_owned();
    };
    if is_block_scalar_header(&value.text) {
        return body.to_owned();
    }
    if preserve_parsed_flow
        && (value.text.starts_with('{') || value.text.starts_with('['))
        && parse_flow(&value.text, value.start).is_ok()
    {
        return body.to_owned();
    }
    let role = credential_role(&mapping.key_text, Shape::Scalar, parent_role);
    if role == Role::None {
        return body.to_owned();
    }
    if value.text.starts_with('*') {
        return replace_body_value(body, value, "'***'");
    }
    if let Some((_, anchor_rest)) = split_anchor(&value.text) {
        if anchor_rest.is_empty() {
            return body.to_owned();
        }
        let (_, raw) = split_tag(anchor_rest);
        let decoded = decode_yaml_scalar(raw);
        if !is_literal_credential(&mapping.key_text, &decoded, role) {
            return body.to_owned();
        }
        return replace_body_value(body, value, "'***'");
    }
    let (_, raw) = split_tag(&value.text);
    let decoded = decode_yaml_scalar(raw);
    if !is_literal_credential(&mapping.key_text, &decoded, role) {
        return body.to_owned();
    }
    replace_body_value(body, value, "'***'")
}

#[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
fn redact_yaml_key_lines_with_flow(text: &str, preserve_parsed_flow: bool) -> String {
    let mut output = String::with_capacity(text.len());
    let mut frames: Vec<(usize, Role)> = Vec::new();
    let mut flow_until = 0_usize;
    let mut flow_role = Role::None;
    let mut block_scalar_indent: Option<usize> = None;
    let mut block_scalar_frames: Vec<(usize, Role)> = Vec::new();
    let mut line_offset = 0_usize;
    for raw in text.split_inclusive('\n') {
        let line_start = line_offset;
        line_offset += raw.len();
        let newline = raw.ends_with('\n');
        let without_newline = raw.strip_suffix('\n').unwrap_or(raw);
        let (body, carriage_return) = without_newline
            .strip_suffix('\r')
            .map_or((without_newline, false), |body| (body, true));
        if flow_until != 0 && line_start >= flow_until {
            flow_until = 0;
            flow_role = Role::None;
        }
        let inside_flow = flow_until > line_start;
        let trimmed = body.trim();
        let indent = leading_indent(body);
        // Structural scrub jumps over block-scalar bodies, so track those
        // bodies here and fail closed for mapping-like lines inside them.
        let in_block_scalar = if trimmed.is_empty() {
            false
        } else {
            match block_scalar_indent {
                Some(parent_indent) if indent > parent_indent => true,
                Some(_) => {
                    block_scalar_indent = None;
                    block_scalar_frames.clear();
                    false
                }
                None => false,
            }
        };
        let replaced = if trimmed.is_empty() || trimmed.starts_with('#') {
            body.to_owned()
        } else {
            if in_block_scalar {
                while block_scalar_frames
                    .last()
                    .is_some_and(|(frame_indent, _)| *frame_indent >= indent)
                {
                    block_scalar_frames.pop();
                }
            } else if !inside_flow {
                while frames
                    .last()
                    .is_some_and(|(frame_indent, _)| *frame_indent >= indent)
                {
                    frames.pop();
                }
            }
            let parent_role = if inside_flow {
                flow_role
            } else if in_block_scalar {
                block_scalar_frames
                    .last()
                    .map_or(Role::None, |(_, frame_role)| *frame_role)
            } else {
                frames
                    .last()
                    .map_or(Role::None, |(_, frame_role)| *frame_role)
            };
            let mapping = fallback_line_mapping(body);
            let block_scalar_header = !in_block_scalar
                && !inside_flow
                && (mapping
                    .as_ref()
                    .and_then(|mapping| mapping.value.as_ref())
                    .is_some_and(|value| is_block_scalar_header(&value.text))
                    || is_bare_sequence_block_scalar_header(trimmed));
            let block_scalar_parent = mapping
                .as_ref()
                .map_or(indent, |mapping| mapping.key_span.0);
            let replaced = if let Some(mapping) = mapping.as_ref() {
                if in_block_scalar && mapping.value.is_none() {
                    let child_role =
                        credential_role(&mapping.key_text, Shape::Mapping, parent_role);
                    block_scalar_frames.push((mapping.key_span.0, child_role));
                }
                if !in_block_scalar {
                    if mapping.value.is_none() && !inside_flow {
                        let child_role =
                            credential_role(&mapping.key_text, Shape::Mapping, parent_role);
                        frames.push((mapping.key_span.0, child_role));
                    }
                    if let Some(value) = mapping.value.as_ref()
                        && (value.text.starts_with('{') || value.text.starts_with('['))
                    {
                        let absolute_start = line_start + value.start;
                        let shape = if value.text.starts_with('{') {
                            Shape::Mapping
                        } else {
                            Shape::Sequence
                        };
                        let child_role = credential_role(&mapping.key_text, shape, parent_role);
                        if child_role != Role::None {
                            match scan_flow_end(text, absolute_start) {
                                Some(end) if end > line_start + body.len() => {
                                    flow_until = end;
                                    flow_role = child_role;
                                }
                                None => {
                                    flow_until = usize::MAX;
                                    flow_role = child_role;
                                }
                                _ => {}
                            }
                        }
                    }
                }
                redact_mapping_entry(
                    body,
                    mapping,
                    parent_role,
                    preserve_parsed_flow && !in_block_scalar,
                )
            } else if inside_flow && flow_role != Role::None && !matches!(trimmed, "}" | "]") {
                let candidate = trimmed.trim_end_matches(',');
                let trimmed_start = body.len() - body.trim_start().len();
                let trimmed_end = trimmed_start + trimmed.len();
                if !candidate.is_empty()
                    && !candidate.starts_with(['}', ']'])
                    && !is_not_a_credential(candidate)
                {
                    let mut replaced = String::with_capacity(body.len() + 4);
                    replaced.push_str(body.get(..trimmed_start).unwrap_or_default());
                    replaced.push_str("'***'");
                    replaced.push_str(body.get(trimmed_end..).unwrap_or_default());
                    replaced
                } else {
                    body.to_owned()
                }
            } else {
                body.to_owned()
            };
            if block_scalar_header {
                block_scalar_indent = Some(block_scalar_parent);
                block_scalar_frames.clone_from(&frames);
            }
            replaced
        };
        output.push_str(&replaced);
        if carriage_return {
            output.push('\r');
        }
        if newline {
            output.push('\n');
        }
        if inside_flow && flow_until == usize::MAX && matches!(trimmed, "}" | "]") {
            flow_until = 0;
            flow_role = Role::None;
        }
    }
    output
}

fn redact_core_text(text: &str, config_marker: bool) -> String {
    let marker = if config_marker {
        "REDACTED PRIVATE KEY"
    } else {
        "[REDACTED PRIVATE KEY]"
    };
    let mut output = redact_private_key_blocks(text, marker);
    output = redact_known_tokens(&output);
    output = redact_headers_and_bearers(&output);
    output = redact_url_userinfo(&output);
    output = redact_env_assignments(&output);
    output = redact_cli_flags(&output);
    redact_phone_numbers(&output)
}

fn redact_scalar_text(value: &str) -> String {
    redact_core_text(value, true)
}

/// Scrub free text (for example a skill, memory, or notes file) for export.
#[must_use]
pub fn scrub_text(text: &str) -> String {
    redact_core_text(&redact_yaml_key_lines_with_flow(text, false), false)
}

/// Scrub a `config.yaml` text by key, parsed value, and text pass.
#[must_use]
pub fn scrub_config_yaml(text: &str) -> String {
    let masked_keys = redact_private_key_blocks(text, "REDACTED PRIVATE KEY");
    let (structural, preserve_parsed_flow) = match structural_scrub(&masked_keys) {
        Ok(structural) => (structural, true),
        Err(()) => (masked_keys, false),
    };
    redact_core_text(
        &redact_yaml_key_lines_with_flow(&structural, preserve_parsed_flow),
        true,
    )
}

/// Scrub text according to the export path's file kind.
#[must_use]
pub fn scrub_text_for_path(path: &Path, text: &str) -> String {
    let masked = mask_secret_envelopes(text);
    if is_config_yaml_path(path) {
        scrub_config_yaml(&masked)
    } else {
        scrub_text(&masked)
    }
}

fn normalize_line_endings_with_map(text: &str) -> (String, Vec<&'static str>) {
    let mut normalized = String::with_capacity(text.len());
    let mut endings = Vec::new();
    let mut remaining = text;
    while !remaining.is_empty() {
        if let Some(index) = remaining.find(['\r', '\n']) {
            normalized.push_str(&remaining[..index]);
            normalized.push('\n');
            let after = &remaining[index..];
            let (ending, consumed) = if after.starts_with("\r\n") {
                ("\r\n", 2)
            } else if after.starts_with('\r') {
                ("\r", 1)
            } else {
                ("\n", 1)
            };
            endings.push(ending);
            remaining = &after[consumed..];
        } else {
            normalized.push_str(remaining);
            endings.push("");
            remaining = "";
        }
    }
    (normalized, endings)
}

fn line_contents(text: &str) -> Vec<&str> {
    text.split_inclusive('\n')
        .map(|segment| segment.strip_suffix('\n').unwrap_or(segment))
        .collect()
}

fn fill_line_mapping_gap(
    mapping: &mut [usize],
    out_start: usize,
    out_end: usize,
    orig_lo: usize,
    orig_hi: usize,
) {
    let out_count = out_end.saturating_sub(out_start);
    let orig_count = orig_hi.saturating_sub(orig_lo);
    if out_count == 0 {
        return;
    }
    if orig_count == 0 {
        let fallback = orig_lo.saturating_sub(1);
        for slot in &mut mapping[out_start..out_end] {
            *slot = fallback;
        }
        return;
    }
    if out_count == 1 {
        mapping[out_start] = orig_hi - 1;
        return;
    }
    for offset in 0..out_count {
        let orig_index = if orig_count == out_count {
            orig_lo + offset
        } else if out_count < orig_count {
            orig_hi - out_count + offset
        } else if orig_count == 1 {
            orig_lo
        } else {
            (orig_lo + offset.saturating_mul(orig_count) / out_count).min(orig_hi - 1)
        };
        mapping[out_start + offset] = orig_index;
    }
}

fn align_line_endings(original_lines: &[&str], output_lines: &[&str]) -> Vec<usize> {
    let out_len = output_lines.len();
    let orig_len = original_lines.len();
    if out_len == 0 {
        return Vec::new();
    }
    if orig_len == 0 || orig_len == out_len {
        return (0..out_len)
            .map(|index| index.min(orig_len.saturating_sub(1)))
            .collect();
    }
    let mut mapping = vec![usize::MAX; out_len];
    let mut stack = vec![(0_usize, out_len, 0_usize, orig_len)];
    while let Some((mut out_start, mut out_end, mut orig_start, mut orig_end)) = stack.pop() {
        if out_start >= out_end || orig_start >= orig_end {
            continue;
        }
        while out_start < out_end
            && orig_start < orig_end
            && output_lines[out_start] == original_lines[orig_start]
        {
            mapping[out_start] = orig_start;
            out_start += 1;
            orig_start += 1;
        }
        while out_start < out_end
            && orig_start < orig_end
            && output_lines[out_end - 1] == original_lines[orig_end - 1]
        {
            mapping[out_end - 1] = orig_end - 1;
            out_end -= 1;
            orig_end -= 1;
        }
        if out_start >= out_end || orig_start >= orig_end {
            continue;
        }
        let mut orig_positions: HashMap<&str, (usize, usize)> = HashMap::new();
        for (index, line) in original_lines
            .iter()
            .enumerate()
            .take(orig_end)
            .skip(orig_start)
        {
            if let Some(entry) = orig_positions.get_mut(*line) {
                entry.1 += 1;
            } else {
                orig_positions.insert(*line, (index, 1));
            }
        }
        let mut out_counts: HashMap<&str, usize> = HashMap::new();
        for line in &output_lines[out_start..out_end] {
            *out_counts.entry(*line).or_insert(0) += 1;
        }
        let out_mid = out_start + (out_end - out_start) / 2;
        let orig_mid = orig_start + (orig_end - orig_start) / 2;
        let mut anchor: Option<(usize, usize, usize)> = None;
        for (index, line) in output_lines
            .iter()
            .enumerate()
            .take(out_end)
            .skip(out_start)
        {
            if out_counts.get(*line).copied() != Some(1) {
                continue;
            }
            let Some(&(orig_index, 1)) = orig_positions.get(*line) else {
                continue;
            };
            let distance = index.abs_diff(out_mid) + orig_index.abs_diff(orig_mid);
            if anchor.is_none_or(|(_, _, best)| distance < best) {
                anchor = Some((index, orig_index, distance));
            }
        }
        if let Some((out_index, orig_index, _)) = anchor {
            mapping[out_index] = orig_index;
            stack.push((out_index + 1, out_end, orig_index + 1, orig_end));
            stack.push((out_start, out_index, orig_start, orig_index));
        }
    }
    let mut anchors = Vec::new();
    for (out_index, orig_index) in mapping.iter().enumerate() {
        if *orig_index != usize::MAX {
            anchors.push((out_index, *orig_index));
        }
    }
    let mut out_cursor = 0_usize;
    let mut orig_cursor = 0_usize;
    for (out_index, orig_index) in anchors {
        fill_line_mapping_gap(&mut mapping, out_cursor, out_index, orig_cursor, orig_index);
        out_cursor = out_index + 1;
        orig_cursor = orig_index + 1;
    }
    fill_line_mapping_gap(&mut mapping, out_cursor, out_len, orig_cursor, orig_len);
    for orig_index in &mut mapping {
        if *orig_index == usize::MAX {
            *orig_index = orig_len - 1;
        }
    }
    mapping
}

fn restore_line_endings(original: &str, text: &str, endings: &[&str]) -> String {
    let original_lines = line_contents(original);
    let output_lines = line_contents(text);
    let mapping = align_line_endings(&original_lines, &output_lines);
    let mut output = String::with_capacity(text.len());
    for (index, segment) in text.split_inclusive('\n').enumerate() {
        if let Some(content) = segment.strip_suffix('\n') {
            output.push_str(content);
            let ending = mapping
                .get(index)
                .and_then(|orig_index| endings.get(*orig_index))
                .copied()
                .filter(|ending| !ending.is_empty())
                .unwrap_or("\n");
            output.push_str(ending);
        } else {
            output.push_str(segment);
        }
    }
    output
}

/// Produce scrubbed bytes for one export file, or `None` when it is skipped or
/// unchanged.
///
/// The UTF-8 BOM and each line's original ending (`\r\n`, `\n`, or `\r`) are
/// preserved individually. A generated bundled manifest and non-UTF-8, binary,
/// or unlisted files are skipped.
#[must_use]
pub fn scrub_export_bytes(path: &Path, source: &[u8]) -> Option<Vec<u8>> {
    if !should_redact_export_file(path) {
        return None;
    }
    let has_bom = source.starts_with(&[0xEF, 0xBB, 0xBF]);
    let raw = if has_bom { &source[3..] } else { source };
    let decoded = std::str::from_utf8(raw).ok()?;
    let (normalized, endings) = normalize_line_endings_with_map(decoded);
    let name = path
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or_default();
    if name == ".bundled_manifest" && is_bundled_manifest_text(&normalized) {
        return None;
    }
    let masked = mask_secret_envelopes(&normalized);
    let redacted = if is_config_yaml_path(path) {
        scrub_config_yaml(&masked)
    } else {
        scrub_text(&masked)
    };
    if redacted == normalized {
        return None;
    }
    let text = restore_line_endings(&normalized, &redacted, &endings);
    let mut data = text.into_bytes();
    if has_bom {
        let mut with_bom = Vec::with_capacity(data.len() + 3);
        with_bom.extend_from_slice(&[0xEF, 0xBB, 0xBF]);
        with_bom.extend_from_slice(&data);
        data = with_bom;
    }
    Some(data)
}

static NEXT_EXPORT_TEMP_ID: AtomicU64 = AtomicU64::new(1);

#[cfg(not(unix))]
fn export_temp_sibling(parent: &Path) -> std::path::PathBuf {
    loop {
        let id = NEXT_EXPORT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".hermes-export-tmp.{}.{id}", std::process::id()));
        if fs::symlink_metadata(&candidate).is_err() {
            return candidate;
        }
    }
}

#[cfg(not(unix))]
fn validate_export_ancestors(path: &Path) -> io::Result<()> {
    let components: Vec<_> = path.components().collect();
    if components.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "export path is empty",
        ));
    }
    let mut current = PathBuf::new();
    for component in &components[..components.len() - 1] {
        current.push(component.as_os_str());
        match fs::symlink_metadata(&current) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink()
                    || crate::path::PathPolicy::metadata_is_link_or_reparse(&metadata)
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("export path '{}' traverses a symlink", path.display()),
                    ));
                }
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

#[cfg(not(unix))]
fn read_export_source(path: &Path, _metadata: &fs::Metadata) -> io::Result<Vec<u8>> {
    fs::read(path)
}

#[cfg(not(unix))]
fn write_export_atomic(
    path: &Path,
    data: &[u8],
    permissions: Option<fs::Permissions>,
) -> io::Result<()> {
    validate_export_ancestors(path)?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let temp = export_temp_sibling(parent);
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    let mut file = options.open(&temp)?;
    if let Err(error) = file.write_all(data) {
        drop(file);
        let _ = fs::remove_file(&temp);
        return Err(error);
    }
    drop(file);
    if let Some(permissions) = permissions
        && let Err(error) = fs::set_permissions(&temp, permissions)
    {
        let _ = fs::remove_file(&temp);
        return Err(error);
    }
    validate_export_ancestors(path)?;
    if let Err(error) = fs::rename(&temp, path) {
        let _ = fs::remove_file(&temp);
        return Err(error);
    }
    Ok(())
}

#[cfg(unix)]
fn open_export_parent(root: &Path, relative: &Path) -> io::Result<(OwnedFd, OsString)> {
    let mut components = Vec::new();
    for component in relative.components() {
        match component {
            Component::Normal(name) => components.push(name.to_os_string()),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "export path escapes the staged root",
                ));
            }
        }
    }
    let file_name = components.pop().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, "export path has no file name")
    })?;
    let mut dir_fd = openat(
        CWD,
        root,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(io::Error::from)?;
    for component in components {
        dir_fd = openat(
            &dir_fd,
            &component,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(io::Error::from)?;
    }
    Ok((dir_fd, file_name))
}

#[cfg(unix)]
fn create_export_temp_at(dir_fd: &OwnedFd) -> io::Result<(OsString, fs::File)> {
    let flags = OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    for _ in 0..16 {
        let id = NEXT_EXPORT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let name = OsString::from(format!(".hermes-export-tmp.{}.{id}", std::process::id()));
        match openat(dir_fd, &name, flags, Mode::from_raw_mode(0o600)) {
            Ok(fd) => return Ok((name, fs::File::from(fd))),
            Err(Errno::EXIST) => {}
            Err(error) => return Err(io::Error::from(error)),
        }
    }
    Err(io::Error::from(Errno::EXIST))
}

#[cfg(unix)]
fn write_export_atomic_unix(
    dir_fd: &OwnedFd,
    file_name: &OsStr,
    data: &[u8],
    mode: Option<Mode>,
) -> io::Result<()> {
    let (temp_name, mut file) = create_export_temp_at(dir_fd)?;
    let result = (|| -> io::Result<()> {
        file.write_all(data)?;
        if let Some(mode) = mode {
            fchmod(file.as_fd(), mode).map_err(io::Error::from)?;
        }
        renameat(dir_fd, &temp_name, dir_fd, file_name).map_err(io::Error::from)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = unlinkat(dir_fd, &temp_name, AtFlags::empty());
    }
    result
}

#[cfg(unix)]
fn rewrite_export_file_at(dir_fd: &OwnedFd, file_name: &OsStr, display: &Path) -> io::Result<bool> {
    let leaf = statat(dir_fd, file_name, AtFlags::SYMLINK_NOFOLLOW).map_err(io::Error::from)?;
    let (source, mode) = if RustixFileType::from_raw_mode(leaf.st_mode) == RustixFileType::Symlink {
        let fd = openat(
            dir_fd,
            file_name,
            OFlags::RDONLY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(io::Error::from)?;
        let mut file = fs::File::from(fd);
        let stat = fstat(file.as_fd()).map_err(io::Error::from)?;
        if RustixFileType::from_raw_mode(stat.st_mode) != RustixFileType::RegularFile {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "export source is not a regular file",
            ));
        }
        let mut data = Vec::new();
        file.read_to_end(&mut data)?;
        (data, None)
    } else {
        let fd = openat(
            dir_fd,
            file_name,
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(io::Error::from)?;
        let mut file = fs::File::from(fd);
        let stat = fstat(file.as_fd()).map_err(io::Error::from)?;
        if RustixFileType::from_raw_mode(stat.st_mode) != RustixFileType::RegularFile {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "export source is not a regular file",
            ));
        }
        let mut data = Vec::new();
        file.read_to_end(&mut data)?;
        let mode = Mode::from_raw_mode(stat.st_mode) & (Mode::RWXU | Mode::RWXG | Mode::RWXO);
        (data, Some(mode))
    };
    let Some(data) = scrub_export_bytes(display, &source) else {
        return Ok(false);
    };
    write_export_atomic_unix(dir_fd, file_name, &data, mode)?;
    Ok(true)
}

fn rewrite_export_file_under_root(
    root: &Path,
    relative: &Path,
    display: &Path,
) -> io::Result<bool> {
    #[cfg(unix)]
    {
        let (dir_fd, file_name) = open_export_parent(root, relative)?;
        if !should_redact_export_file(display) {
            return Ok(false);
        }
        rewrite_export_file_at(&dir_fd, &file_name, display)
    }
    #[cfg(not(unix))]
    {
        let _ = (root, relative);
        validate_export_ancestors(display)?;
        if !should_redact_export_file(display) {
            return Ok(false);
        }
        let metadata = fs::symlink_metadata(display)?;
        let source = read_export_source(display, &metadata)?;
        let Some(data) = scrub_export_bytes(display, &source) else {
            return Ok(false);
        };
        let permissions = if metadata.file_type().is_symlink() {
            None
        } else {
            Some(metadata.permissions())
        };
        validate_export_ancestors(display)?;
        write_export_atomic(display, &data, permissions)?;
        Ok(true)
    }
}

/// Scrub one staged export file in place, keeping its mode and line endings.
///
/// Returns whether the file was rewritten. The update is written to a private
/// sibling temporary file and atomically renamed over the staged path, so a
/// symlink target outside the staged directory is never written or chmodded.
/// A listed symlink is materialized as a regular file, while an unlisted
/// symlink is left as a link. Ancestor directories are traversed without
/// following symlinks and a symlinked ancestor rejects the update fail-closed.
pub fn rewrite_export_file(path: &Path) -> io::Result<bool> {
    #[cfg(unix)]
    {
        #[cfg(target_os = "macos")]
        if let Ok(relative) = path.strip_prefix("/var") {
            return rewrite_export_file_under_root(Path::new("/private/var"), relative, path);
        }
        let (root, relative) = if path.is_absolute() {
            let root = Path::new("/");
            let relative = path.strip_prefix(root).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, "export path has no file name")
            })?;
            (root, relative)
        } else {
            (Path::new("."), path)
        };
        rewrite_export_file_under_root(root, relative, path)
    }
    #[cfg(not(unix))]
    {
        rewrite_export_file_under_root(Path::new(""), path, path)
    }
}

/// Recursively scrub a staged profile export directory without following
/// symlinked directories.
pub fn scrub_staged_export(root: &Path) -> io::Result<()> {
    scrub_staged_export_dir(root, root, Path::new(""))
}

fn scrub_staged_export_dir(root: &Path, dir: &Path, relative_dir: &Path) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let relative = relative_dir.join(entry.file_name());
        let metadata = fs::symlink_metadata(&path)?;
        if metadata.file_type().is_dir() {
            scrub_staged_export_dir(root, &path, &relative)?;
        } else if metadata.is_file() || metadata.file_type().is_symlink() {
            rewrite_export_file_under_root(root, &relative, &path)?;
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    const OPAQUE: &str = concat!("opaque", "TESTvalue0123456789abcdef");
    const LEAKED_KEY: &str = concat!("sk-", "sampleNotARealKeyValue12345678");
    const OPAQUE_PATH_SEGMENT: &str = concat!("8f3kd9s", "Kd0alsQ7mZx41");
    const MANIFEST_SAMPLE: &str = concat!(
        "1password",
        ":",
        "0c677cb309d51afe6d32c3ddc3ad177f",
        "\nfrom-v1:\n"
    );
    const SHORT: &str = "short12";

    #[test]
    fn config_scrub_masks_credentials_beside_a_url_and_keeps_settings() {
        let config = format!(
            "# my notes on this agent\nmodel:\n  default: some-model\n  base_url: https://llm.example.test/v1\nproviders:\n  custom:\n    api_key: {OPAQUE}\n  local:\n    api_key: {SHORT}\ndashboard:\n  basic_auth:\n    username: admin\n    password_hash: scrypt$16384$8$1${OPAQUE}\n    secret: {OPAQUE}\nmcp_servers:\n  srv:\n    url: https://mcp.example.test/sse\n    headers:\n      Authorization: Bearer {OPAQUE}\n    env:\n      SRV_API_KEY: {OPAQUE}\nauxiliary:\n  vision:\n    api_key: ${{VISION_API_KEY}}\nvoice:\n  record_key: ctrl+b\ndesktop:\n  password_store: auto\n"
        );
        let scrubbed = scrub_config_yaml(&config);
        assert!(!scrubbed.contains(OPAQUE));
        assert!(!scrubbed.contains(SHORT));
        assert!(scrubbed.starts_with("# my notes on this agent\n"));
        assert!(scrubbed.contains("base_url: https://llm.example.test/v1"));
        assert!(scrubbed.contains("api_key: ${VISION_API_KEY}"));
        assert!(scrubbed.contains("record_key: ctrl+b"));
        assert!(scrubbed.contains("password_store: auto"));
        assert!(scrubbed.contains("username: admin"));
        assert!(scrubbed.contains("password_hash: '***'"));
        assert!(scrubbed.contains("Authorization: '***'"));
        assert!(scrubbed.contains("SRV_API_KEY: '***'"));
        assert_eq!(scrubbed.matches("api_key: '***'").count(), 2);
    }

    #[test]
    fn config_scrub_judges_key_and_parsed_value_types_and_references() {
        let cases: Vec<(String, &str)> = vec![
            (
                "password: https://example.test/my-private-passphrase".to_owned(),
                "***",
            ),
            ("X-Api-Key: 123456".to_owned(), "***"),
            ("api_key: !!str 123".to_owned(), "***"),
            ("password: 2025-02-28".to_owned(), "***"),
            (format!(r#"Authorization: '"{OPAQUE}'"#), "***"),
            (
                "api_key: 0xffffffffffffffffffffffffffffffff".to_owned(),
                "***",
            ),
        ];
        for (field, expected) in &cases {
            let config = format!("{field}\nbase_url: https://llm.example.test/v1\n");
            let scrubbed = scrub_config_yaml(&config);
            assert!(scrubbed.contains(*expected), "{field} -> {scrubbed}");
            assert!(!scrubbed.contains("my-private-passphrase"));
            assert!(!scrubbed.contains("123456"), "{field}");
            assert!(scrubbed.contains("https://llm.example.test/v1"));
        }
        let kept = [
            "token: default",
            "api_key: Bearer ${MY_KEY}",
            "api_key: !!str ${MY_KEY}",
            "env: {SRV_TOKEN: op://vault/item/field}",
            "api_key: ''\nmax_tokens: 4096",
            "json: '{{MY_KEY}}'",
            "lookup: os.getenv('MY_KEY')",
            "guide: <your api key>",
            "access: true",
        ];
        for field in kept {
            let config = format!("{field}\n");
            let scrubbed = scrub_config_yaml(&config);
            assert_eq!(scrubbed, config, "{field}");
        }
        let default_literal = scrub_config_yaml("api_key: ${MY_KEY:-short12}\n");
        assert!(!default_literal.contains("short12"));
        assert!(default_literal.contains("'***'"));
        let dollar_literal = scrub_config_yaml("api_key: $MY_KEY\n");
        assert!(!dollar_literal.contains("$MY_KEY"));
    }

    #[test]
    fn config_scrub_keeps_normal_credential_paths_and_masks_opaque_token_paths() {
        for path in [
            "/home/u/.config/gcloud/sa.json",
            "~/keys/sa.json",
            "${HOME}/.config/gcloud/sa.json",
            r"C:\Users\u\sa.json",
            "C:/Users/u/sa.json",
            r"${USERPROFILE}\gcloud\sa.json",
            r"\\srv\share\sa.json",
            "${A}${B}/sa.json",
        ] {
            let config = format!(
                "env: {{GOOGLE_APPLICATION_CREDENTIALS: '{path}'}}\nbase_url: https://llm.example.test/v1\n"
            );
            let scrubbed = scrub_config_yaml(&config);
            assert!(scrubbed.contains(path), "{path} -> {scrubbed}");
        }
        for value in [
            format!("/{OPAQUE_PATH_SEGMENT}"),
            format!("${{HOME}}/{OPAQUE_PATH_SEGMENT}"),
            format!(r"C:\{OPAQUE_PATH_SEGMENT}"),
        ] {
            let config = format!("token: {value}\nbase_url: https://llm.example.test/v1\n");
            let scrubbed = scrub_config_yaml(&config);
            assert!(
                !scrubbed.contains(OPAQUE_PATH_SEGMENT),
                "{value} -> {scrubbed}"
            );
            assert!(scrubbed.contains("'***'"));
        }
        assert!(normalized_credential_path(r"C:\Users\u\sa.json").starts_with('/'));
    }

    #[test]
    fn config_scrub_judges_nested_flow_maps_lists_and_aliases() {
        let config = format!(
            "api_key: [{OPAQUE}, {SHORT}]\napi_keys: [{SHORT}]\nstop_tokens: ['</s>']\nargs: ['-y', 'some-mcp', '--password', '{SHORT}']\nargs2: ['-y', '--pass', '{SHORT}']\nargs3: ['--pass', '{SHORT}', '--token={OPAQUE}']\nargs4: ['-c', 'run # --password {SHORT}', 'z']\nargs5: [--no-password, -h, db]\n"
        );
        let scrubbed = scrub_config_yaml(&config);
        assert!(!scrubbed.contains(OPAQUE));
        assert!(!scrubbed.contains(SHORT));
        assert!(scrubbed.contains("stop_tokens: ['</s>']"));
        assert!(scrubbed.contains("args5: [--no-password, -h, db]"));
        assert!(scrubbed.contains("--password ***"));
        assert!(scrubbed.contains("--token=***"));
        assert!(scrubbed.matches("'***'").count() >= 5);

        let nested = format!(
            "api_key: {{primary: [{OPAQUE}], source: env, id: MY_OTHER_PROVIDER_API_KEY}}\nsecret: {{value: {SHORT}, enabled: true, endpoint: https://e.example.test/a}}\nsecrets: {{sources: [my_company_vault_source], bitwarden: {{project_id: 3f2a9c1e-1b2c-4d5e-8f90-a1b2c3d4e5f6}}}}\ntokens: {{alice: {OPAQUE}}}\n"
        );
        let scrubbed = scrub_config_yaml(&nested);
        assert!(!scrubbed.contains(OPAQUE));
        assert!(!scrubbed.contains(SHORT));
        assert!(scrubbed.contains("source: env"));
        assert!(scrubbed.contains("id: MY_OTHER_PROVIDER_API_KEY"));
        assert!(scrubbed.contains("enabled: true"));
        assert!(scrubbed.contains("endpoint: https://e.example.test/a"));
        assert!(scrubbed.contains("my_company_vault_source"));
        assert!(scrubbed.contains("3f2a9c1e-1b2c-4d5e-8f90-a1b2c3d4e5f6"));
        assert!(scrubbed.contains("alice: '***'"));

        let nested2 = format!("secret: {{value: {SHORT}, endpoint: vault1.example.test:8200}}\n");
        let scrubbed2 = scrub_config_yaml(&nested2);
        assert!(!scrubbed2.contains(SHORT));
        assert!(scrubbed2.contains("endpoint: vault1.example.test:8200"));

        let alias = format!("shared: &k [{OPAQUE}]\napi_key: *k\n");
        let scrubbed = scrub_config_yaml(&alias);
        assert!(!scrubbed.contains(OPAQUE));
        assert_eq!(scrubbed.matches("'***'").count(), 2);
        assert!(scrubbed.contains("api_key: '***'"));
        assert!(!scrubbed.contains("*k"));
    }

    #[test]
    fn config_scrub_masks_scalar_and_block_anchor_aliases() {
        let scalar = format!("shared: &k {SHORT}\napi_key: *k\n");
        let scrubbed = scrub_config_yaml(&scalar);
        assert!(!scrubbed.contains(SHORT), "{scrubbed}");
        assert_eq!(scrubbed.matches("'***'").count(), 2, "{scrubbed}");
        assert!(scrubbed.contains("api_key: '***'"), "{scrubbed}");
        assert!(!scrubbed.contains("*k"), "{scrubbed}");

        let block = format!("creds: &c\n  value: {SHORT}\napi_key: *c\n");
        let scrubbed = scrub_config_yaml(&block);
        assert!(!scrubbed.contains(SHORT), "{scrubbed}");
        assert_eq!(scrubbed.matches("'***'").count(), 2, "{scrubbed}");
        assert!(scrubbed.contains("api_key: '***'"), "{scrubbed}");
        assert!(!scrubbed.contains("*c"), "{scrubbed}");

        let token_block = format!("creds: &c\n  token: {SHORT}\nother: *c\n");
        let scrubbed = scrub_config_yaml(&token_block);
        assert!(!scrubbed.contains(SHORT), "{scrubbed}");
    }

    #[test]
    fn config_scrub_masks_sequence_item_anchor_declarations() {
        let scalar = format!("shared:\n  - &k {SHORT}\napi_key: *k\n");
        let scrubbed = scrub_config_yaml(&scalar);
        assert!(!scrubbed.contains(SHORT), "{scrubbed}");
        assert_eq!(scrubbed.matches("'***'").count(), 2, "{scrubbed}");
        assert!(scrubbed.contains("api_key: '***'"), "{scrubbed}");
        assert!(!scrubbed.contains("*k"), "{scrubbed}");

        let flow = format!("shared:\n  - &k [{{token: {SHORT}}}]\napi_key: *k\n");
        let scrubbed = scrub_config_yaml(&flow);
        assert!(!scrubbed.contains(SHORT), "{scrubbed}");
        assert!(scrubbed.contains("api_key: '***'"), "{scrubbed}");

        let block = format!("shared:\n  - &k\n    token: {SHORT}\napi_key: *k\n");
        let scrubbed = scrub_config_yaml(&block);
        assert!(!scrubbed.contains(SHORT), "{scrubbed}");
        assert!(scrubbed.contains("api_key: '***'"), "{scrubbed}");
    }

    #[test]
    fn config_scrub_masks_inline_mappings_in_block_sequences() {
        let config = format!(
            "providers:\n  - api_key: {SHORT}\n    name: local\n  - name: remote\n    api_key: {OPAQUE}\n"
        );
        let scrubbed = scrub_config_yaml(&config);
        assert!(!scrubbed.contains(SHORT), "{scrubbed}");
        assert!(!scrubbed.contains(OPAQUE), "{scrubbed}");
        assert!(scrubbed.contains("name: local"), "{scrubbed}");
        assert!(scrubbed.contains("name: remote"), "{scrubbed}");
        assert_eq!(scrubbed.matches("api_key: '***'").count(), 2, "{scrubbed}");

        let text = format!("providers:\n  - api_key: {SHORT}\n");
        let scrubbed = scrub_text(&text);
        assert!(!scrubbed.contains(SHORT), "{scrubbed}");
        assert!(scrubbed.contains("api_key: '***'"), "{scrubbed}");
    }

    #[test]
    fn config_scrub_masks_multiline_flow_collections_and_fallback() {
        let config =
            format!("api_key: {{\n  value: {SHORT}\n}}\nbase_url: https://llm.example.test/v1\n");
        let scrubbed = scrub_config_yaml(&config);
        assert!(!scrubbed.contains(SHORT), "{scrubbed}");
        assert!(scrubbed.contains("base_url: https://llm.example.test/v1"));
        assert!(scrubbed.contains("value: '***'"), "{scrubbed}");

        let sequence = format!("api_keys: [\n  {SHORT}\n]\n");
        let scrubbed = scrub_config_yaml(&sequence);
        assert!(!scrubbed.contains(SHORT), "{scrubbed}");

        let fallback = format!(
            "bad: {{\napi_key: {{\n  value: {SHORT}\n}}\nbase_url: https://llm.example.test/v1\n"
        );
        let scrubbed = scrub_config_yaml(&fallback);
        assert!(!scrubbed.contains(SHORT), "{scrubbed}");
        assert!(scrubbed.contains("base_url: https://llm.example.test/v1"));
    }

    #[test]
    fn config_scrub_masks_key_blocks_arguments_and_secret_keys_without_losing_comments() {
        let begin = concat!("-----BEGIN ", "PRIVATE KEY-----");
        let end = concat!("-----END ", "PRIVATE KEY-----");
        let key_block = format!("# {begin}\n# {OPAQUE}{OPAQUE}\n# {end}");
        let assigned = format!("db_password={OPAQUE}");
        let config = format!(
            "# old {assigned}\napi_key: [short12]  # was {assigned}\nnote: |  # as {assigned}\n  use {assigned}\n  password: {SHORT}\n  {key_block}\naccount: +15550123456\nargs1: ['--token={SHORT}']\n"
        );
        let scrubbed = scrub_config_yaml(&config);
        for secret in [OPAQUE, SHORT, "15550123456"] {
            assert!(!scrubbed.contains(secret), "leaked {secret}: {scrubbed}");
        }
        assert!(!scrubbed.contains("-----BEGIN"));
        assert!(scrubbed.contains("REDACTED PRIVATE KEY"));
        assert!(scrubbed.contains("# old "));
        assert!(scrubbed.contains("# was "));
        assert!(scrubbed.contains("note: |"));
        assert!(scrubbed.contains("args1: ['--token=***']"));

        let keys = [
            format!("sk-{}", "a1B2c3D4".repeat(4)),
            format!("sk-{}", "z9Y8x7W6".repeat(4)),
        ];
        let config = format!(
            "{}: some ordinary description  # note\n{}: another description  # note\nargs: ['--env=DB_PASSWORD={OPAQUE}', '--rm']\nbase_url: https://llm.example.test/v1\n",
            keys[0], keys[1]
        );
        let scrubbed = scrub_config_yaml(&config);
        for key in &keys {
            assert!(!scrubbed.contains(key));
        }
        assert!(scrubbed.contains("'***': some ordinary description  # note"));
        assert!(scrubbed.contains("'*** 2': another description  # note"));
        assert_eq!(scrubbed.matches("# note").count(), 2);
        assert!(scrubbed.contains("'--rm'"));
        assert!(!scrubbed.contains(OPAQUE));
    }

    #[test]
    fn config_scrub_masks_flow_values_inside_block_scalar_interiors() {
        let mapping = format!("note: |\n  api_key: {{primary: {OPAQUE}}}\n");
        let scrubbed = scrub_config_yaml(&mapping);
        assert!(!scrubbed.contains(OPAQUE), "{scrubbed}");
        assert!(scrubbed.contains("api_key: '***'"), "{scrubbed}");

        let mapping_with_blank = format!(
            "note: |\n  api_key: {{primary: {OPAQUE}}}\n\n  api_key: {{primary: {OPAQUE}}}\n"
        );
        let scrubbed = scrub_config_yaml(&mapping_with_blank);
        assert!(!scrubbed.contains(OPAQUE), "{scrubbed}");
        assert_eq!(scrubbed.matches("api_key: '***'").count(), 2, "{scrubbed}");

        let sequence = format!("items:\n  - |\n    api_key: {{primary: {OPAQUE}}}\n");
        let scrubbed = scrub_config_yaml(&sequence);
        assert!(!scrubbed.contains(OPAQUE), "{scrubbed}");
        assert!(scrubbed.contains("api_key: '***'"), "{scrubbed}");

        let outside = format!(
            "api_key: {{primary: [{OPAQUE}], source: env, id: MY_OTHER_PROVIDER_API_KEY}}\n"
        );
        let scrubbed = scrub_config_yaml(&outside);
        assert!(!scrubbed.contains(OPAQUE), "{scrubbed}");
        assert!(scrubbed.contains("source: env"), "{scrubbed}");
        assert!(
            scrubbed.contains("id: MY_OTHER_PROVIDER_API_KEY"),
            "{scrubbed}"
        );
    }

    #[test]
    fn config_scrub_survives_unparseable_weird_and_deep_configs() {
        let begin = concat!("-----BEGIN ", "PRIVATE KEY-----");
        let end = concat!("-----END ", "PRIVATE KEY-----");
        let key_block = format!("{begin}\n  {OPAQUE}{OPAQUE}\n  {end}");
        for config in [
            format!(
                "a: !!bool foo\napi_key: {OPAQUE}\npem: |\n  {key_block}\nbase_url: https://llm.example.test/v1\n"
            ),
            format!("&r\nself: *r\napi_key: {OPAQUE}\nbase_url: https://llm.example.test/v1\n"),
        ] {
            let scrubbed = scrub_config_yaml(&config);
            assert!(!scrubbed.contains(OPAQUE));
            assert!(scrubbed.contains("https://llm.example.test/v1"));
            assert!(!scrubbed.contains("-----BEGIN"));
        }
        assert_eq!(mask_secret_envelopes("not json"), "not json");
        let deep_json = format!("{}1{}", "[".repeat(100_000), "]".repeat(100_000));
        assert_eq!(mask_secret_envelopes(&deep_json), deep_json);
    }

    #[test]
    fn json_secret_envelopes_are_masked_structurally() {
        let input = format!(
            "{{\"token\": {{\"encoding\": \"plain\", \"value\": \"{OPAQUE}\"}}, \"keep\": \"visible\", \"empty\": {{\"encoding\": \"plain\", \"value\": \"\"}}}}"
        );
        let output = mask_secret_envelopes(&input);
        assert!(!output.contains(OPAQUE));
        assert!(output.contains("\"value\": \"***\""));
        assert!(output.contains("\"keep\": \"visible\""));
        assert!(output.contains("\"value\": \"\""));
    }

    #[test]
    fn deeply_nested_json_secret_envelopes_are_masked_without_recursion() {
        let depth = 160;
        let input = format!(
            "{} {{\"encoding\": \"plain\", \"value\": \"{OPAQUE}\"}} {}",
            "[".repeat(depth),
            "]".repeat(depth)
        );
        let output = mask_secret_envelopes(&input);
        assert!(!output.contains(OPAQUE), "{output}");
        assert!(output.contains("\"value\": \"***\""));
        let scrubbed = scrub_text_for_path(Path::new("export.json"), &input);
        assert!(!scrubbed.contains(OPAQUE));
    }

    #[test]
    fn file_selection_scrubs_small_unlisted_text_and_skips_binary_and_large_files() {
        let temp = tempdir().unwrap();
        let max_size = usize::try_from(UNLISTED_TEXT_MAX_BYTES).unwrap();
        let dotenv = temp.path().join(".env.old");
        fs::write(&dotenv, b"PORT=8080\n").unwrap();
        assert!(should_redact_export_file(&dotenv));
        assert!(is_small_text_file(&dotenv));

        let binary = temp.path().join("cache.bin");
        fs::write(&binary, b"\0binary").unwrap();
        assert!(!should_redact_export_file(&binary));

        let large = temp.path().join("trace.dump");
        let mut large_bytes = vec![b'x'; max_size + 1];
        large_bytes.extend_from_slice(b"\n");
        fs::write(&large, large_bytes).unwrap();
        assert!(!should_redact_export_file(&large));

        let listed_large = temp.path().join("notes.md");
        fs::write(&listed_large, vec![b'#'; max_size + 1]).unwrap();
        assert!(should_redact_export_file(&listed_large));

        let config_copy = temp.path().join("config.yaml.bak-note");
        fs::write(&config_copy, b"model: test\n").unwrap();
        assert!(should_redact_export_file(&config_copy));
        assert!(is_config_yaml_path(&config_copy));

        assert!(is_bundled_manifest_text(MANIFEST_SAMPLE));
        assert!(!is_bundled_manifest_text(&format!("api_key: {OPAQUE}\n")));
    }

    #[test]
    fn export_bytes_preserve_bom_and_crlf_and_mask_assignments() {
        let temp = tempdir().unwrap();
        let path = temp.path().join(".env.old");
        let source = format!("\u{feff}PROVIDER_API_KEY={OPAQUE}\r\nPORT=8080\r\n").into_bytes();
        fs::write(&path, &source).unwrap();
        let scrubbed = scrub_export_bytes(&path, &source).unwrap();
        assert_eq!(
            scrubbed.as_slice(),
            "\u{feff}PROVIDER_API_KEY=***\r\nPORT=8080\r\n".as_bytes()
        );
        let clean = b"PORT=8080\r\n".to_vec();
        assert_eq!(scrub_export_bytes(&path, &clean), None);

        let manifest = temp.path().join(".bundled_manifest");
        let generated = MANIFEST_SAMPLE.as_bytes();
        fs::write(&manifest, generated).unwrap();
        assert_eq!(scrub_export_bytes(&manifest, generated), None);
        let changed = format!("{MANIFEST_SAMPLE}api_key: {OPAQUE}\n").into_bytes();
        fs::write(&manifest, &changed).unwrap();
        let scrubbed = scrub_export_bytes(&manifest, &changed).unwrap();
        assert!(!String::from_utf8_lossy(&scrubbed).contains(OPAQUE));
    }

    #[test]
    fn export_bytes_preserves_mixed_line_endings_per_line() {
        let temp = tempdir().unwrap();
        let path = temp.path().join(".env.old");
        let source =
            format!("PROVIDER_API_KEY={OPAQUE}\r\nPORT=8080\nHOST=localhost\rKEEP=1").into_bytes();
        fs::write(&path, &source).unwrap();
        let scrubbed = scrub_export_bytes(&path, &source).unwrap();
        assert_eq!(
            scrubbed.as_slice(),
            b"PROVIDER_API_KEY=***\r\nPORT=8080\nHOST=localhost\rKEEP=1"
        );
    }

    #[test]
    fn export_bytes_preserves_trailing_crlf_after_multiline_pem_collapse() {
        let begin = concat!("-----BEGIN ", "PRIVATE KEY-----");
        let end = concat!("-----END ", "PRIVATE KEY-----");
        let body = concat!("MIIB", "syntheticNotARealKeyBody0123456789");
        let source = format!("{begin}\n  {body}\n{end}\nPORT=8080\r\n").into_bytes();
        let scrubbed = scrub_export_bytes(Path::new("notes.env"), &source).unwrap();
        let text = String::from_utf8(scrubbed).unwrap();
        assert!(!text.contains(body), "{text}");
        assert!(
            text.ends_with("[REDACTED PRIVATE KEY]\nPORT=8080\r\n"),
            "{text:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn rewrite_export_file_preserves_mode_and_unlisted_link() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let temp = tempdir().unwrap();
        let locked = temp.path().join("prod.env");
        fs::write(&locked, format!("PROVIDER_API_KEY={OPAQUE}\n")).unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o444)).unwrap();
        assert!(rewrite_export_file(&locked).unwrap());
        assert_eq!(
            fs::read_to_string(&locked).unwrap(),
            "PROVIDER_API_KEY=***\n"
        );
        assert_eq!(
            fs::metadata(&locked).unwrap().permissions().mode() & 0o777,
            0o444
        );

        let outside = temp.path().join("shared-netrc");
        fs::write(&outside, format!("PROVIDER_API_KEY={OPAQUE}\n")).unwrap();
        let link = temp.path().join("netrc-link");
        symlink(&outside, &link).unwrap();
        assert!(!rewrite_export_file(&link).unwrap());
        assert!(
            fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert!(fs::read_to_string(&outside).unwrap().contains(OPAQUE));

        let prod = temp.path().join("plain.env");
        fs::write(&prod, format!("PROVIDER_API_KEY={OPAQUE}\n")).unwrap();
        let current = temp.path().join("current");
        symlink(&prod, &current).unwrap();
        assert!(!rewrite_export_file(&current).unwrap());
        assert!(
            fs::symlink_metadata(&current)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert!(rewrite_export_file(&prod).unwrap());
        assert!(!fs::read_to_string(&prod).unwrap().contains(OPAQUE));
    }

    #[cfg(unix)]
    #[test]
    fn rewrite_export_file_never_modifies_or_chmods_symlink_target_outside_stage() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let temp = tempdir().unwrap();
        let root = temp.path().join("profile");
        fs::create_dir_all(&root).unwrap();
        let outside = temp.path().join("outside.yaml");
        let original = format!("api_key: {OPAQUE}\n");
        fs::write(&outside, &original).unwrap();
        fs::set_permissions(&outside, fs::Permissions::from_mode(0o640)).unwrap();
        let link = root.join("config.yaml");
        symlink(&outside, &link).unwrap();
        assert!(rewrite_export_file(&link).unwrap());
        assert_eq!(fs::read_to_string(&outside).unwrap(), original);
        assert_eq!(
            fs::metadata(&outside).unwrap().permissions().mode() & 0o777,
            0o640
        );
        assert!(
            !fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        let scrubbed = fs::read_to_string(&link).unwrap();
        assert!(!scrubbed.contains(OPAQUE));
        assert!(scrubbed.contains("api_key: '***'"));
    }

    #[cfg(unix)]
    #[test]
    fn rewrite_export_file_rejects_symlinked_ancestor_directory_inside_stage() {
        use std::os::unix::fs::symlink;

        let temp = tempdir().unwrap();
        let root = temp.path().join("profile");
        fs::create_dir_all(&root).unwrap();
        let outside = temp.path().join("outside");
        fs::create_dir_all(&outside).unwrap();
        let target = outside.join("config.yaml");
        let original = format!("api_key: {OPAQUE}\n");
        fs::write(&target, &original).unwrap();
        let linked = root.join("linked");
        symlink(&outside, &linked).unwrap();
        let escaped = linked.join("config.yaml");
        let result = rewrite_export_file(&escaped);
        assert!(
            result.is_err(),
            "symlinked ancestor should fail closed: {result:?}"
        );
        assert_eq!(fs::read_to_string(&target).unwrap(), original);
        assert!(
            fs::symlink_metadata(&linked)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        scrub_staged_export(&root).unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), original);
    }

    #[test]
    fn non_config_text_scrubs_tokens_headers_urls_private_keys_and_phones() {
        let begin = concat!("-----BEGIN ", "PRIVATE KEY-----");
        let end = concat!("-----END ", "PRIVATE KEY-----");
        let key_body = concat!("MIIB", "syntheticNotARealKeyBody0123456789");
        let input = format!(
            "My key is {LEAKED_KEY}\nAuthorization: Bearer {OPAQUE}\nhttps://user:{OPAQUE}@example.test/path\n{begin}\n{key_body}\n{end}\ncall +15550123456\n"
        );
        let output = scrub_text(&input);
        for secret in [LEAKED_KEY, OPAQUE, key_body, "15550123456"] {
            assert!(!output.contains(secret), "leaked {secret}: {output}");
        }
        assert!(output.contains("[REDACTED PRIVATE KEY]"));
        assert!(output.contains("https://user:***@example.test/path"));
    }

    #[test]
    fn staged_export_directory_scrubs_files_and_skips_unlisted_links() {
        let temp = tempdir().unwrap();
        let root = temp.path().join("profile");
        fs::create_dir_all(root.join("skills/s")).unwrap();
        fs::write(root.join("config.yaml"), format!("api_key: {OPAQUE}\n")).unwrap();
        fs::write(
            root.join("skills/s/run"),
            format!("PROVIDER_API_KEY={OPAQUE}\n"),
        )
        .unwrap();
        fs::write(root.join("skills/s/big.bin"), b"\0binary").unwrap();
        scrub_staged_export(&root).unwrap();
        assert!(
            !fs::read_to_string(root.join("config.yaml"))
                .unwrap()
                .contains(OPAQUE)
        );
        assert!(
            !fs::read_to_string(root.join("skills/s/run"))
                .unwrap()
                .contains(OPAQUE)
        );
        assert_eq!(
            fs::read(root.join("skills/s/big.bin")).unwrap(),
            b"\0binary"
        );
    }

    #[test]
    fn helper_classification_covers_secret_fields_and_references() {
        for key in [
            "api_key",
            "password_hash",
            "secret",
            "Authorization",
            "X-Api-Key",
            "encryptKey",
            "symmetric_key",
            "key_material",
            "GOOGLE_APPLICATION_CREDENTIALS",
        ] {
            assert!(is_secret_field_name(key), "{key}");
        }
        for key in [
            "username",
            "record_key",
            "password_store",
            "MAX_TOKENS",
            "stop_tokens",
        ] {
            assert!(!is_secret_field_name(key), "{key}");
        }
        for value in [
            "***",
            "",
            "   ",
            "${MY_KEY}",
            "Bearer ${MY_KEY}",
            "{{MY_KEY}}",
            "op://vault/item/field",
            "os.getenv('X')",
            "process.env.X",
            "<your api key>",
            "default",
            "TRUE",
        ] {
            assert!(is_not_a_credential(value), "{value}");
        }
        for value in [
            "$MY_KEY".to_owned(),
            "${MY_KEY:-default}".to_owned(),
            concat!("Bearer ", "opaqueTESTvalue0123456789").to_owned(),
            "literal".to_owned(),
            "123456".to_owned(),
        ] {
            assert!(!is_not_a_credential(&value), "{value}");
        }
    }
}
