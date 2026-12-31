//! Structured request-dump redaction with attached media removal.
//!
//! A failed provider request is often written to a debug log with its full
//! JSON body. That body can contain base64 images, audio, or video that would
//! otherwise outlive the bounded media cache. [`omit_base64`] replaces
//! explicit media payloads, data URLs, and raw base64 inside media fields with
//! a marker recording only their length. Object shape, media type, and sibling
//! fields are preserved so the dump still explains what was sent.
//!
//! [`redact_structured`] also redacts credential-shaped string leaves. It is
//! deliberately bounded: a nested or enormous dump fails closed instead of
//! recursing without limit. Neither helper belongs on the normal
//! structured-output path: subagent results only pass through secret
//! redaction, so an ordinary long string is never mistaken for media.

#![forbid(unsafe_code)]

use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::Redactor;

/// Shortest base64 run treated as an attached media payload.
///
/// Real image, audio, and video payloads are far larger. The threshold keeps
/// ordinary identifiers, hashes, and short inline examples readable.
pub const MIN_BASE64_RUN: usize = 1024;

/// Maximum media-type bytes inspected between `data:` and `;base64,`.
///
/// RFC 2397 media types and parameters are short in practice. Capping the
/// separator search at a fixed window keeps a string such as
/// `"data:".repeat(200_000)` linear: every occurrence scans at most this many
/// bytes instead of rescanning the whole remaining input.
const MAX_DATA_URL_HEAD_LEN: usize = 256;

/// RFC 2397 marker that separates a media type from a base64 payload.
const DATA_URL_BASE64_SEPARATOR: &[u8] = b";base64,";

/// Secret-redaction marker accepted inside an unquoted parameter value.
const REDACTED_PARAMETER_SEGMENT: &[u8] = b"[REDACTED]";

/// Maximum structured-dump depth accepted before redaction fails closed.
const MAX_REDACTION_DEPTH: usize = 64;

/// Maximum JSON nodes inspected by one structured redaction pass.
const MAX_REDACTION_NODES: usize = 65_536;

/// Return a copy of `payload` with attached media payloads omitted.
///
/// A base64 run of at least [`MIN_BASE64_RUN`] characters inside an explicit
/// media field becomes `[<length> base64 characters omitted]`. A `data:` URL
/// anywhere keeps its media type prefix and loses only the encoded payload.
/// Every data URL in a string is rewritten, and base64 runs outside them are
/// still omitted. An ordinary long string under a generic field is left intact.
///
/// The depth and node bounds are checked before the clone, so an over-bound
/// document is replaced by a bounded stub instead of being copied or walked.
#[must_use]
pub fn omit_base64(payload: &serde_json::Value) -> serde_json::Value {
    let mut nodes = 0_usize;
    if check_bounds(payload, 0, &mut nodes).is_err() {
        return redaction_bound_stub();
    }
    let mut omitted = payload.clone();
    omit_base64_in_place(&mut omitted);
    omitted
}

/// Omit attached media payloads in place, preserving every JSON container.
///
/// The depth and node bounds are checked before the walk; an over-bound value
/// is replaced by the same bounded stub as [`omit_base64`], so an in-place pass
/// never walks an unbounded document.
pub fn omit_base64_in_place(payload: &mut serde_json::Value) {
    let mut nodes = 0_usize;
    if check_bounds(payload, 0, &mut nodes).is_err() {
        *payload = redaction_bound_stub();
        return;
    }
    omit_value(payload, 0, false);
}

fn omit_value(value: &mut serde_json::Value, depth: usize, media_context: bool) {
    if depth > MAX_REDACTION_DEPTH {
        *value = serde_json::Value::String(
            "[structured dump depth bound exceeded; nested content omitted]".to_owned(),
        );
        return;
    }
    match value {
        serde_json::Value::String(text) => {
            if let Some(omitted) = omit_data_url_payload(text) {
                *text = omitted;
            } else if media_context && let Some(omitted) = omit_base64_runs(text) {
                *text = omitted;
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                omit_value(item, depth.saturating_add(1), media_context);
            }
        }
        serde_json::Value::Object(map) => {
            let media_part = media_context
                || map
                    .get("type")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(is_media_part_type);
            for (key, value) in map.iter_mut() {
                let child_depth = depth.saturating_add(1);
                if media_part && is_media_payload_key(key) {
                    omit_payload_value(value, child_depth);
                } else {
                    omit_value(value, child_depth, media_part || is_media_part_key(key));
                }
            }
        }
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {}
    }
}

fn is_media_part_type(kind: &str) -> bool {
    matches!(
        kind,
        "image"
            | "image_url"
            | "input_image"
            | "video_url"
            | "input_video"
            | "input_audio"
            | "audio"
    )
}

fn is_media_part_key(key: &str) -> bool {
    matches!(
        key,
        "image"
            | "image_url"
            | "input_image"
            | "video"
            | "video_url"
            | "input_video"
            | "audio"
            | "input_audio"
            | "source"
            | "inline_data"
    )
}

fn is_media_payload_key(key: &str) -> bool {
    matches!(
        key,
        "data" | "data_base64" | "base64" | "bytes" | "binary" | "blob"
    )
}

fn omit_payload_value(value: &mut serde_json::Value, depth: usize) {
    match value {
        serde_json::Value::String(text) if !text.is_empty() => {
            *text = format!("[{} base64 characters omitted]", text.len());
        }
        serde_json::Value::Array(items) if !items.is_empty() => {
            let bytes = items.len();
            items.clear();
            items.push(serde_json::Value::String(format!(
                "[{bytes} binary values omitted]"
            )));
        }
        serde_json::Value::String(_) | serde_json::Value::Array(_) => {}
        other => omit_value(other, depth, true),
    }
}

/// Replace the payload of every base64 data URL in one string.
///
/// Every `data:` occurrence is rewritten, not just the first. Bytes outside a
/// data URL are still passed through [`omit_base64_runs`], so a trailing raw
/// payload in the same string is omitted too. Returns `None` when no data URL
/// payload was rewritten, so a string without a complete data URL is never
/// treated as media here and its raw runs stay with the caller's
/// media-context handling.
fn omit_data_url_payload(text: &str) -> Option<String> {
    rewrite_data_url_payloads(text, scan_data_url_payload, push_plain_segment)
}

/// Replace only complete, syntactically valid base64 data URL payloads.
///
/// Other text remains byte-for-byte intact for the subsequent secret pass.
fn omit_complete_data_url_payloads(text: &str) -> Option<String> {
    rewrite_data_url_payloads(text, complete_data_url_payload_scan, push_unchanged_segment)
}

type DataUrlPayloadScanner = fn(&str, usize) -> (Option<(usize, usize)>, usize);

fn rewrite_data_url_payloads(
    text: &str,
    payload_scan: DataUrlPayloadScanner,
    push_plain: fn(&mut String, &str),
) -> Option<String> {
    let mut output = String::with_capacity(text.len());
    let mut cursor = 0_usize;
    let mut rewritten = false;
    while let Some(offset) = text[cursor..].find("data:") {
        let start = cursor.saturating_add(offset);
        let boundary = text[..start]
            .chars()
            .next_back()
            .is_none_or(|character| !character.is_ascii_alphanumeric());
        let (payload_bounds, scanned_end) = if boundary {
            payload_scan(text, start)
        } else {
            (None, start)
        };
        if let Some((payload_start, payload_end)) = payload_bounds {
            push_plain(&mut output, &text[cursor..payload_start]);
            let omitted = format!(
                "[{} base64 characters omitted]",
                payload_end.saturating_sub(payload_start)
            );
            output.push_str(&omitted);
            rewritten = true;
            cursor = payload_end;
        } else {
            // A base64 payload cannot contain another `data:` prefix. Keep a
            // short overlap and skip the rejected run instead of searching it again.
            let next = scanned_end.saturating_sub(4).max(start.saturating_add(5));
            push_plain(&mut output, &text[cursor..next]);
            cursor = next;
        }
    }
    push_plain(&mut output, &text[cursor..]);
    rewritten.then_some(output)
}

fn scan_data_url_payload(text: &str, start: usize) -> (Option<(usize, usize)>, usize) {
    (data_url_payload_bounds(text, start), start)
}

/// Return the payload byte range of the complete data URL opening at `start`.
///
/// Only a bounded, character-valid RFC 2397 header is accepted. Prose that
/// merely contains `data:` and `;base64,` with invalid whitespace, controls,
/// parameter quoting, or a nested `data:` prefix is not a data URL and is left
/// to secret redaction and ordinary base64 handling.
fn data_url_payload_bounds(text: &str, start: usize) -> Option<(usize, usize)> {
    let after_prefix = text.get(start..)?.strip_prefix("data:")?;
    let bytes = after_prefix.as_bytes();
    let separator = find_data_url_separator(bytes)?;
    if !is_data_url_media_type(bytes.get(..separator)?) {
        return None;
    }
    let payload = after_prefix.get(separator.saturating_add(DATA_URL_BASE64_SEPARATOR.len())..)?;
    let payload_len = payload
        .bytes()
        .take_while(|byte| is_base64_byte(*byte) || *byte == b'=')
        .count();
    if payload_len == 0 {
        return None;
    }
    let payload_start = start
        .saturating_add("data:".len())
        .saturating_add(separator)
        .saturating_add(DATA_URL_BASE64_SEPARATOR.len());
    Some((payload_start, payload_start.saturating_add(payload_len)))
}

/// Accept only a complete padded or naturally aligned base64 payload ending
/// at whitespace or the end of its string, and report the end of the scanned run.
fn complete_data_url_payload_scan(text: &str, start: usize) -> (Option<(usize, usize)>, usize) {
    let Some((payload_start, payload_end)) = data_url_payload_bounds(text, start) else {
        return (None, start);
    };
    let Some(payload) = text.get(payload_start..payload_end).map(str::as_bytes) else {
        return (None, payload_end);
    };
    let padding = payload
        .iter()
        .rev()
        .take_while(|byte| **byte == b'=')
        .count();
    let valid = !payload.is_empty()
        && payload.len() % 4 == 0
        && padding <= 2
        && payload[..payload.len().saturating_sub(padding)]
            .iter()
            .all(|byte| is_base64_byte(*byte))
        && payload[payload.len().saturating_sub(padding)..]
            .iter()
            .all(|byte| *byte == b'=');
    let terminated = text
        .get(payload_end..)
        .and_then(|remainder| remainder.chars().next())
        .is_none_or(char::is_whitespace);
    (
        (valid && terminated).then_some((payload_start, payload_end)),
        payload_end,
    )
}

/// Find `;base64,` outside quoted parameter values in the bounded header.
fn find_data_url_separator(bytes: &[u8]) -> Option<usize> {
    let window_end = bytes
        .len()
        .min(MAX_DATA_URL_HEAD_LEN.saturating_add(DATA_URL_BASE64_SEPARATOR.len()));
    let mut quoted = false;
    let mut cursor = 0_usize;
    while cursor < window_end {
        if !quoted && bytes.get(cursor..)?.starts_with(DATA_URL_BASE64_SEPARATOR) {
            return Some(cursor);
        }
        match bytes[cursor] {
            b'"' => quoted = !quoted,
            b'\\' if quoted => cursor = cursor.saturating_add(1),
            _ => {}
        }
        cursor = cursor.saturating_add(1);
    }
    None
}

/// Whether `media` is a bounded RFC 2397 media type with MIME parameters.
///
/// Media types and unquoted parameter values use MIME token syntax, except
/// that an unquoted value may also contain the literal redaction marker.
/// Quoted values may contain printable ASCII, with `\"` and `\\` escapes.
/// Raw controls, unbalanced quotes, malformed parameters, and nested `data:`
/// prefixes are rejected so prose cannot be mistaken for a data URL.
fn is_data_url_media_type(media: &[u8]) -> bool {
    if media.len() > MAX_DATA_URL_HEAD_LEN
        || media
            .windows("data:".len())
            .any(|window| window.eq_ignore_ascii_case(b"data:"))
        || media
            .iter()
            .any(|byte| !byte.is_ascii() || byte.is_ascii_control())
    {
        return false;
    }
    let media_type_end = media
        .iter()
        .position(|byte| *byte == b';')
        .unwrap_or(media.len());
    if !media_type_end_is_valid(media, media_type_end) {
        return false;
    }
    let mut cursor = media_type_end;
    while cursor < media.len() {
        cursor = cursor.saturating_add(1);
        let name_start = cursor;
        while media
            .get(cursor)
            .copied()
            .is_some_and(is_data_url_token_byte)
        {
            cursor = cursor.saturating_add(1);
        }
        if cursor == name_start || media.get(cursor) != Some(&b'=') {
            return false;
        }
        cursor = cursor.saturating_add(1);
        if media.get(cursor) == Some(&b'"') {
            cursor = cursor.saturating_add(1);
            let mut closed = false;
            while let Some(byte) = media.get(cursor).copied() {
                match byte {
                    b'"' => {
                        cursor = cursor.saturating_add(1);
                        closed = true;
                        break;
                    }
                    b'\\' => {
                        if !matches!(
                            media.get(cursor.saturating_add(1)).copied(),
                            Some(b'"' | b'\\')
                        ) {
                            return false;
                        }
                        cursor = cursor.saturating_add(2);
                    }
                    _ => cursor = cursor.saturating_add(1),
                }
            }
            if !closed {
                return false;
            }
        } else {
            let value_start = cursor;
            while let Some(byte) = media.get(cursor).copied() {
                if is_data_url_token_byte(byte) {
                    cursor = cursor.saturating_add(1);
                } else if media
                    .get(cursor..)
                    .is_some_and(|rest| rest.starts_with(REDACTED_PARAMETER_SEGMENT))
                {
                    cursor = cursor.saturating_add(REDACTED_PARAMETER_SEGMENT.len());
                } else {
                    break;
                }
            }
            if cursor == value_start {
                return false;
            }
        }
        if cursor < media.len() && media[cursor] != b';' {
            return false;
        }
    }
    true
}

fn media_type_end_is_valid(media: &[u8], end: usize) -> bool {
    let media_type = &media[..end];
    if media_type.is_empty() {
        return true;
    }
    let Some(slash) = media_type.iter().position(|byte| *byte == b'/') else {
        return false;
    };
    slash > 0
        && slash.saturating_add(1) < media_type.len()
        && media_type[..slash]
            .iter()
            .copied()
            .all(is_data_url_token_byte)
        && media_type[slash.saturating_add(1)..]
            .iter()
            .copied()
            .all(is_data_url_token_byte)
}

const fn is_data_url_token_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric()
        || matches!(
            byte,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

/// Append one non-data-URL segment, omitting long base64 runs inside it.
fn push_plain_segment(output: &mut String, segment: &str) {
    if let Some(omitted) = omit_base64_runs(segment) {
        output.push_str(&omitted);
    } else {
        output.push_str(segment);
    }
}

fn push_unchanged_segment(output: &mut String, segment: &str) {
    output.push_str(segment);
}

/// Replace base64 runs in one string, returning `None` when nothing changed.
#[must_use]
pub fn omit_base64_runs(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let mut output = String::with_capacity(text.len());
    let mut cursor = 0_usize;
    let mut changed = false;
    while cursor < bytes.len() {
        if is_base64_byte(bytes[cursor]) {
            let start = cursor;
            while cursor < bytes.len() && is_base64_byte(bytes[cursor]) {
                cursor = cursor.saturating_add(1);
            }
            let mut end = cursor;
            let mut padding = 0_usize;
            while end < bytes.len() && bytes[end] == b'=' && padding < 2 {
                end = end.saturating_add(1);
                padding = padding.saturating_add(1);
            }
            let run_len = end.saturating_sub(start);
            if run_len >= MIN_BASE64_RUN {
                let omitted = format!("[{run_len} base64 characters omitted]");
                output.push_str(&omitted);
                cursor = end;
                changed = true;
            } else {
                output.push_str(&text[start..end]);
                cursor = end;
            }
            continue;
        }
        let Some(character) = text[cursor..].chars().next() else {
            break;
        };
        output.push(character);
        cursor = cursor.saturating_add(character.len_utf8());
    }
    changed.then_some(output)
}

const fn is_base64_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/')
}

/// Remove attached media and credential-shaped string leaves.
///
/// This is the direct request-dump entry point. It always removes media. A
/// document over the redaction bounds never falls back to an unredacted or
/// media-only projection: it becomes a bounded stub with no payload at all, so
/// an over-bound dump cannot leak a credential, token, or password.
#[must_use]
pub fn redact_structured(payload: &serde_json::Value) -> serde_json::Value {
    match redact_structured_with_secrets(payload, None) {
        Ok(redacted) => redacted,
        Err(_) => redaction_bound_stub(),
    }
}

/// The fail-closed replacement for an over-bound structured dump.
fn redaction_bound_stub() -> serde_json::Value {
    serde_json::json!({
        "redacted": true,
        "content": "[structured request dump exceeded the redaction bounds; payload omitted]",
    })
}

/// Remove attached media and redact credential-shaped string leaves.
///
/// The depth and node bounds are checked on the original value before any
/// clone or recursion, so an over-bound dump costs only the bounded pre-scan.
/// A dump over either bound returns a validation error, and the media-only
/// projection is equally bounded, so no caller can serialize an unbounded or
/// unredacted document.
///
/// Complete base64 data URL payloads are omitted before the single secret
/// pass, which also strips any credential contained wholly inside them. Invalid
/// payload text and valid media heads remain intact for that pass, so ordinary
/// credentials cannot be split before redaction. Sensitive JSON keys have
/// their string leaves and array elements redacted unconditionally, and
/// non-empty object keys are scrubbed for credentials. Generic media omission
/// runs last, and emitted `[REDACTED]` markers are never redacted a second
/// time.
pub fn redact_structured_with_secrets(
    payload: &serde_json::Value,
    secrets: Option<&SecretScope>,
) -> HermesResult<serde_json::Value> {
    let mut nodes = 0_usize;
    check_bounds(payload, 0, &mut nodes)?;
    let mut redacted = payload.clone();
    omit_complete_data_url_strings(&mut redacted, 0);
    redact_strings(&mut redacted, 0, secrets, false);
    omit_base64_in_place(&mut redacted);
    Ok(redacted)
}

fn omit_complete_data_url_strings(value: &mut serde_json::Value, depth: usize) {
    if depth > MAX_REDACTION_DEPTH {
        return;
    }
    match value {
        serde_json::Value::String(text) => {
            if let Some(omitted) = omit_complete_data_url_payloads(text) {
                *text = omitted;
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                omit_complete_data_url_strings(item, depth.saturating_add(1));
            }
        }
        serde_json::Value::Object(map) => {
            for item in map.values_mut() {
                omit_complete_data_url_strings(item, depth.saturating_add(1));
            }
        }
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {}
    }
}

fn check_bounds(value: &serde_json::Value, depth: usize, nodes: &mut usize) -> HermesResult<()> {
    *nodes = nodes.saturating_add(1);
    if *nodes > MAX_REDACTION_NODES {
        return Err(HermesError::Validation(
            "structured request dump exceeds the redaction node bound".to_owned(),
        ));
    }
    if depth > MAX_REDACTION_DEPTH {
        return Err(HermesError::Validation(
            "structured request dump exceeds the redaction depth bound".to_owned(),
        ));
    }
    match value {
        serde_json::Value::Array(items) => {
            for item in items {
                check_bounds(item, depth.saturating_add(1), nodes)?;
            }
        }
        serde_json::Value::Object(map) => {
            for item in map.values() {
                check_bounds(item, depth.saturating_add(1), nodes)?;
            }
        }
        serde_json::Value::Null
        | serde_json::Value::Bool(_)
        | serde_json::Value::Number(_)
        | serde_json::Value::String(_) => {}
    }
    Ok(())
}

/// Token-count and token-type fields that carry non-sensitive usage metadata
/// rather than credentials and must remain readable in request dumps.
const NON_SENSITIVE_TOKEN_KEYS: &[&str] = &[
    "max_tokens",
    "max_completion_tokens",
    "max_output_tokens",
    "prompt_tokens",
    "completion_tokens",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cached_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "token_type",
];

/// Lowercased JSON object keys whose string leaves are always redacted.
const SENSITIVE_JSON_KEYS: &[&str] = &[
    "authorization",
    "proxy-authorization",
    "cookie",
    "set-cookie",
    "x-api-key",
    "api-key",
    "api_key",
    "apikey",
    "x-goog-api-key",
    "x-auth-token",
    "client_secret",
    "access_token",
    "refresh_token",
    "id_token",
    "password",
    "passwd",
    "passphrase",
    "secret",
    "token",
    "credential",
    "private_key",
    "signing_key",
    "webhook_secret",
];

/// Compound key suffixes that mark a key as credential-bearing even when the
/// exact name is not listed above.
const SENSITIVE_KEY_SUFFIXES: &[&str] = &[
    "_authorization",
    "_cookie",
    "_api_key",
    "_apikey",
    "_secret",
    "_token",
    "_password",
    "_passwd",
    "_passphrase",
    "_credential",
    "_private_key",
    "_signing_key",
    "_access_key",
];

/// Insert `_` at ASCII camelCase/PascalCase boundaries and lowercase, so
/// `accessToken`, `AccessToken`, and `access_token` all normalize to
/// `access_token` before sensitive-key matching. Acronym runs keep their
/// shape: `AWSAccessKey` normalizes to `aws_access_key`. An existing `_` is
/// already a boundary and is never doubled.
fn snake_case_json_key(key: &str) -> String {
    let mut normalized = String::with_capacity(key.trim().len());
    let mut previous: Option<char> = None;
    let mut characters = key.trim().chars().peekable();
    while let Some(character) = characters.next() {
        if character.is_ascii_uppercase() {
            let next_is_lowercase = characters.peek().is_some_and(char::is_ascii_lowercase);
            let split_before = previous.is_some_and(|before| {
                before != '_'
                    && (before.is_ascii_lowercase() || before.is_ascii_digit() || next_is_lowercase)
            });
            if split_before {
                normalized.push('_');
            }
        }
        normalized.push(character.to_ascii_lowercase());
        previous = Some(character);
    }
    normalized
}

/// Return whether `key` names a sensitive credential or authorization field.
///
/// Matches exact ASCII-lowercased header and credential names (plus hyphen,
/// underscore, and camelCase/PascalCase equivalents and compound `_*`
/// suffixes), while explicitly excluding LLM token-count and `token_type`
/// metadata keys.
fn is_sensitive_json_key(key: &str) -> bool {
    let lower = key.trim().to_ascii_lowercase();
    let normalized = lower.replace('-', "_");
    let snake = snake_case_json_key(key).replace('-', "_");
    if NON_SENSITIVE_TOKEN_KEYS.contains(&lower.as_str())
        || NON_SENSITIVE_TOKEN_KEYS.contains(&normalized.as_str())
        || NON_SENSITIVE_TOKEN_KEYS.contains(&snake.as_str())
    {
        return false;
    }
    if SENSITIVE_JSON_KEYS.contains(&lower.as_str())
        || SENSITIVE_JSON_KEYS.contains(&normalized.as_str())
        || SENSITIVE_JSON_KEYS.contains(&snake.as_str())
    {
        return true;
    }
    SENSITIVE_KEY_SUFFIXES
        .iter()
        .any(|suffix| normalized.ends_with(suffix) || snake.ends_with(suffix))
}

/// Unconditionally redact a string leaf under a sensitive JSON key, preserving
/// an optional `Bearer ` or `Basic ` authorization scheme prefix.
fn redact_sensitive_string(text: &str) -> String {
    let trimmed = text.trim_start();
    if let Some((prefix, rest)) = trimmed.split_at_checked(6)
        && prefix.eq_ignore_ascii_case("bearer")
        && rest.starts_with(char::is_whitespace)
    {
        return "Bearer [REDACTED]".to_owned();
    }
    if let Some((prefix, rest)) = trimmed.split_at_checked(5)
        && prefix.eq_ignore_ascii_case("basic")
        && rest.starts_with(char::is_whitespace)
    {
        return "Basic [REDACTED]".to_owned();
    }
    "[REDACTED]".to_owned()
}

fn redact_strings(
    value: &mut serde_json::Value,
    depth: usize,
    secrets: Option<&SecretScope>,
    sensitive_parent: bool,
) {
    if depth > MAX_REDACTION_DEPTH {
        *value = serde_json::Value::String("[REDACTED]".to_owned());
        return;
    }
    match value {
        serde_json::Value::String(text) => {
            *text = if sensitive_parent {
                redact_sensitive_string(text)
            } else {
                Redactor::redact_file_content(text, secrets)
            };
        }
        serde_json::Value::Array(items) => {
            let next_depth = depth.saturating_add(1);
            for item in items {
                redact_strings(item, next_depth, secrets, sensitive_parent);
            }
        }
        serde_json::Value::Object(map) => {
            let next_depth = depth.saturating_add(1);
            let original = std::mem::take(map);
            let mut rewritten = serde_json::Map::with_capacity(original.len());
            for (key, mut item) in original {
                let child_sensitive = sensitive_parent || is_sensitive_json_key(&key);
                redact_strings(&mut item, next_depth, secrets, child_sensitive);
                let scrubbed_key = if key.is_empty() {
                    key
                } else {
                    Redactor::redact_file_content(&key, secrets)
                };
                // Two distinct keys can scrub to the same marker (for example
                // two credential-bearing keys sharing one prefix). Never
                // overwrite the first value: suffix each collision with a
                // deterministic `#n` tag so every entry survives.
                let unique_key = if rewritten.contains_key(scrubbed_key.as_str()) {
                    let mut collision = 2_usize;
                    loop {
                        let candidate = format!("{scrubbed_key}#{collision}");
                        if !rewritten.contains_key(candidate.as_str()) {
                            break candidate;
                        }
                        collision = collision.saturating_add(1);
                    }
                } else {
                    scrubbed_key
                };
                rewritten.insert(unique_key, item);
            }
            *map = rewritten;
        }
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {}
    }
}

/// Tools shipped here that hand back text from outside (chat messages, a terminal
/// pane, a page in the preview, a window's controls, what an image shows)
/// without running the redactor. The other shipped tools mask their own output,
/// or return the agent's own words and skills, which it edits by quoting them
/// and so has to see unchanged.
pub const UNMASKED_SHIPPED_TOOLS: [&str; 9] = [
    "computer_use",
    "desktop_preview",
    "discord",
    "discord_admin",
    "drive_preview",
    "read_terminal",
    "read_window_below",
    "video_analyze",
    "vision_analyze",
];

/// Whether the result of a tool named `name` is text no redactor has seen.
///
/// That is so for a name the registry does not know (a `tool_call` batch, a
/// memory provider's tool), for a tool that is not one this build ships (an
/// MCP server's tool, a plugin's), and for one of [`UNMASKED_SHIPPED_TOOLS`].
/// Such a result gets the known key formats masked before it becomes provider
/// context. `known` is `None` for an unknown name and otherwise says whether
/// the tool is one this build ships.
#[must_use]
pub fn result_needs_key_masking(name: &str, known: Option<bool>) -> bool {
    match known {
        None => true,
        Some(shipped) => !shipped || UNMASKED_SHIPPED_TOOLS.contains(&name),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_long_base64_run_is_replaced_by_its_length() {
        let media = "A".repeat(9_000);
        let text = omit_base64_runs(&format!("before {media} after")).unwrap();
        assert!(text.starts_with("before [9000 base64 characters omitted] after"));
        assert!(!text.contains(&media[100..400]));
        assert_eq!(omit_base64_runs("short AAAA"), None);
    }

    #[test]
    fn generic_alphanumeric_payloads_are_not_mistaken_for_media() {
        let payload = json!({"payload": "A".repeat(65_537)});
        assert_eq!(omit_base64(&payload), payload);
    }

    #[test]
    fn request_dumps_keep_structure_and_media_type_without_media_bytes() {
        let media = "A".repeat(12_000);
        let payload = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this?"},
                    {"type": "video_url", "video_url": {"url": format!("data:video/mp4;base64,{media}")}},
                    {"type": "input_audio", "input_audio": {"data": media, "format": "wav"}}
                ]
            }]
        });
        let omitted = omit_base64(&payload);
        let text = serde_json::to_string(&omitted).unwrap();
        assert!(!text.contains(&media));
        assert!(!text.contains(&media[100..400]));
        let parts = omitted["messages"][0]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0], json!({"type": "text", "text": "what is this?"}));
        assert_eq!(
            parts[1]["video_url"]["url"],
            json!("data:video/mp4;base64,[12000 base64 characters omitted]")
        );
        assert_eq!(
            parts[2]["input_audio"]["data"],
            json!("[12000 base64 characters omitted]")
        );
    }

    #[test]
    fn image_and_audio_payload_keys_are_omitted_even_when_short() {
        let payload = json!({
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,AAAA"},
            "data": "AAAA"
        });
        let omitted = omit_base64(&payload);
        assert_eq!(omitted["data"], json!("[4 base64 characters omitted]"));
        assert_eq!(
            omitted["image_url"]["url"],
            json!("data:image/png;base64,[4 base64 characters omitted]")
        );
    }

    #[test]
    fn every_data_url_and_trailing_base64_run_is_omitted() {
        let trailing = "T".repeat(4_096);
        let text = format!(
            "first data:image/png;base64,AAAA second data:image/png;base64,BBBB tail {trailing}"
        );
        let omitted = omit_data_url_payload(&text).unwrap();
        assert!(omitted.contains("data:image/png;base64,[4 base64 characters omitted]"));
        assert_eq!(
            omitted
                .matches("data:image/png;base64,[4 base64 characters omitted]")
                .count(),
            2
        );
        assert!(omitted.contains("[4096 base64 characters omitted]"));
        assert!(!omitted.contains("AAAA"));
        assert!(!omitted.contains("BBBB"));
        assert!(!omitted.contains(&trailing));
        assert!(
            !omit_data_url_payload("plain data text")
                .unwrap_or_default()
                .contains("data:")
        );
    }

    #[test]
    fn repeated_data_url_prefixes_are_scanned_in_bounded_linear_time() {
        let text = "data:".repeat(50_000);
        let started = std::time::Instant::now();
        assert!(omit_data_url_payload(&text).is_none());
        let elapsed = started.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "50_000 data: prefixes took {elapsed:?}; the header search must stay bounded"
        );
    }

    #[test]
    fn incomplete_data_url_payloads_are_scanned_in_linear_time() {
        let text = format!("data:image/png;base64,{}!", "A".repeat(1_020)).repeat(2_000);
        let payload = json!({"note": text});
        let started = std::time::Instant::now();
        let redacted = redact_structured_with_secrets(&payload, None).unwrap();
        let elapsed = started.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(5),
            "2_000 incomplete data URLs took {elapsed:?}; payload scans must stay linear"
        );
        assert!(
            omit_complete_data_url_payloads(payload["note"].as_str().unwrap()).is_none(),
            "an exclamation-terminated run must not be treated as a complete data URL"
        );
        assert_eq!(
            redacted["note"],
            json!("data:image/png;base64,[1020 base64 characters omitted]!".repeat(2_000))
        );
    }

    #[test]
    fn only_rfc_2397_media_heads_are_treated_as_data_urls() {
        assert_eq!(data_url_payload_bounds("data: notes ;base64,AAAA", 0), None);
        assert_eq!(
            data_url_payload_bounds("data:data:image/png;base64,AAAA", 0),
            None
        );
        assert_eq!(
            data_url_payload_bounds("data:image/png;name=\"x\";base64,AAAA", 0),
            Some((31, 35))
        );
        assert!(
            data_url_payload_bounds(
                r#"data:image/png;name="a b";note="quote:\" slash:\\";base64,AAAA"#,
                0,
            )
            .is_some()
        );
        for invalid in [
            "data:image/png;name=x y;base64,AAAA",
            "data:image/png name=\"x\";base64,AAAA",
            "data:image/png;name=\"x\" trailing;base64,AAAA",
            "data:image/png;\"name\"=\"x\";base64,AAAA",
            "data:image/png;name=\"data:x\";base64,AAAA",
            "data:image/png;name=\"line\n\";base64,AAAA",
            r#"data:image/png;name="bad\q";base64,AAAA"#,
            r#"data:image/png;name="unterminated;base64,AAAA"#,
        ] {
            assert_eq!(
                data_url_payload_bounds(invalid, 0),
                None,
                "invalid media head was accepted: {invalid}"
            );
        }
        assert_eq!(
            data_url_payload_bounds("data:image/png\n;base64,AAAA", 0),
            None
        );
        assert_eq!(
            data_url_payload_bounds("data:image/png;base64,AAAA", 0),
            Some((22, 26))
        );
        assert!(data_url_payload_bounds("data:text/plain;charset=utf-8;base64,AAAA", 0).is_some());
        let parameters = ";x".repeat(MAX_DATA_URL_HEAD_LEN);
        let oversized_head = format!("data:image/png{parameters};base64,AAAA");
        assert_eq!(data_url_payload_bounds(&oversized_head, 0), None);
    }

    #[test]
    fn credential_shaped_text_inside_a_complete_data_url_is_fully_omitted() {
        let media = "QUJDAKIA1234567890ABCDEFREVMQUlO";
        let payload = json!({"note": format!("data:image/png;base64,{media}")});
        let redacted = redact_structured_with_secrets(&payload, None).unwrap();
        assert_eq!(
            redacted["note"],
            json!("data:image/png;base64,[32 base64 characters omitted]")
        );
        let rendered = redacted.to_string();
        assert!(!rendered.contains("AKIA1234567890ABCDEF"));
        assert!(!rendered.contains("REVMQUlO"));
        assert!(!rendered.contains("[REDACTED]"));
    }

    #[test]
    fn quoted_data_url_parameters_survive_redaction_and_omit_the_payload() {
        let payload = json!({"note": r#"data:image/png;name="x";base64,AAAA"#});
        let redacted = redact_structured_with_secrets(&payload, None).unwrap();
        assert_eq!(
            redacted["note"],
            json!(r#"data:image/png;name="x";base64,[4 base64 characters omitted]"#)
        );

        let mut secrets = SecretScope::in_memory();
        secrets.set("media_name", "sensitive-value").unwrap();
        let payload = json!({"note": r#"data:image/png;name="sensitive-value";base64,AAAA"#});
        let redacted = redact_structured_with_secrets(&payload, Some(&secrets)).unwrap();
        assert_eq!(
            redacted["note"],
            json!(r#"data:image/png;name="[REDACTED]";base64,[4 base64 characters omitted]"#)
        );
    }

    #[test]
    fn unquoted_redacted_data_url_parameters_still_omit_the_payload() {
        let mut scope = SecretScope::in_memory();
        scope.set("media_name", "sensitive-value").unwrap();
        let redacted = redact_structured_with_secrets(
            &json!({"note": "data:image/png;name=sensitive-value;base64,AAAA!"}),
            Some(&scope),
        )
        .unwrap();
        assert_eq!(
            redacted,
            json!({"note": "data:image/png;name=[REDACTED];base64,[4 base64 characters omitted]!"})
        );
    }

    #[test]
    fn a_scoped_redacted_value_does_not_double_redact_its_marker() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("marker_text", "REDACTED").unwrap();
        let payload = json!({"note": "prefix REDACTED suffix"});
        let redacted = redact_structured_with_secrets(&payload, Some(&secrets)).unwrap();
        assert_eq!(redacted["note"], json!("prefix [REDACTED] suffix"));
        assert!(!redacted.to_string().contains("[[REDACTED]]"));
    }

    #[test]
    fn prose_and_data_url_prefixed_secrets_never_leak_after_redaction() {
        let secret = "sk-proj-1234567890abcdefghijklmnopqrstuvwxyz";
        let scoped = "scopedsecret1234567890abcdef";
        let mut secrets = SecretScope::in_memory();
        secrets.set("scoped_token", scoped).unwrap();
        let cases = [
            (secret, format!("data: notes ;base64,{secret}")),
            (secret, format!("data:image/png;base64,{secret}")),
            (scoped, format!("data: notes ;base64,{scoped}")),
        ];
        for (needle, text) in cases {
            let payload = json!({"content": text});
            let redacted = redact_structured_with_secrets(&payload, Some(&secrets)).unwrap();
            let rendered = redacted.to_string();
            assert!(!rendered.contains(needle), "secret leaked: {rendered}");
            assert!(rendered.contains("[REDACTED]"), "not redacted: {rendered}");
        }
    }

    #[test]
    fn valid_data_url_payloads_are_still_omitted_after_secret_redaction() {
        let media = "A".repeat(4_096);
        let payload = json!({
            "note": format!("data:image/png;base64,{media}"),
        });
        let redacted = redact_structured_with_secrets(&payload, None).unwrap();
        assert_eq!(
            redacted["note"],
            json!("data:image/png;base64,[4096 base64 characters omitted]")
        );
        assert!(!redacted.to_string().contains(&media));
    }

    #[test]
    fn structured_redaction_keeps_bounds_and_redacts_secrets() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("test_secret", "pw1longervalue99").unwrap();
        let payload = json!({
            "request": {"body": {"messages": [{"content": "password pw1longervalue99"}]}},
            "metadata": {"safe": "keep"}
        });
        let redacted = redact_structured_with_secrets(&payload, Some(&secrets)).unwrap();
        let text = redacted.to_string();
        assert!(!text.contains("pw1longervalue99"));
        assert_eq!(redacted["metadata"]["safe"], json!("keep"));

        let mut deep = json!({"leaf": 1});
        for _ in 0..(MAX_REDACTION_DEPTH + 2) {
            deep = json!({"nested": deep});
        }
        assert!(redact_structured_with_secrets(&deep, None).is_err());
        assert_eq!(redact_structured(&deep), redaction_bound_stub());
    }

    #[test]
    fn an_over_bound_dump_with_secrets_is_never_returned_unredacted() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("test_secret", "overboundleak99").unwrap();
        let mut deep = json!({"password": "overboundleak99"});
        for _ in 0..(MAX_REDACTION_DEPTH + 2) {
            deep = json!({"nested": deep});
        }
        assert!(redact_structured_with_secrets(&deep, Some(&secrets)).is_err());
        let stubbed = redact_structured(&deep);
        let text = stubbed.to_string();
        assert!(!text.contains("overboundleak99"));
        assert!(text.len() < 512, "stub must stay bounded: {text}");

        let wide = json!({
            "items": vec!["password overboundleak99"; MAX_REDACTION_NODES],
        });
        assert!(redact_structured_with_secrets(&wide, Some(&secrets)).is_err());
        let stubbed = redact_structured(&wide);
        assert!(!stubbed.to_string().contains("overboundleak99"));
        assert_eq!(stubbed, redaction_bound_stub());
        assert_eq!(omit_base64(&wide), redaction_bound_stub());
    }

    #[test]
    fn sensitive_json_keys_and_header_arrays_are_redacted_while_token_metrics_stay_intact() {
        let payload = json!({
            "headers": {
                "Authorization": "Basic dXNlcjpwYXNz",
                "Proxy-Authorization": "Bearer abc",
                "X-Api-Key": "short-key",
                "X-Goog-Api-Key": "goog-key",
                "X-Auth-Token": "auth-tok",
                "Cookie": ["a=1", "b=2"],
                "Set-Cookie": "sid=xyz"
            },
            "bearer": {"Authorization": "Bearer abc", "Cookie": "session=1"},
            "auth": {
                "client_secret": "cs", "refresh_token": "rt", "access_token": "at",
                "id_token": "it", "password": "pw", "private_key": "pk",
                "signing_key": "sk", "webhook_secret": "ws"
            },
            "max_tokens": 1024, "max_completion_tokens": 512, "input_tokens": 120,
            "output_tokens": 45, "total_tokens": 165, "token_type": "Bearer"
        });
        let redacted = redact_structured(&payload);
        assert_eq!(redacted["headers"]["Authorization"], "Basic [REDACTED]");
        assert_eq!(
            redacted["headers"]["Proxy-Authorization"],
            "Bearer [REDACTED]"
        );
        assert_eq!(redacted["bearer"]["Authorization"], "Bearer [REDACTED]");
        assert_eq!(redacted["bearer"]["Cookie"], "[REDACTED]");
        assert_eq!(
            redacted["headers"]["Cookie"],
            json!(["[REDACTED]", "[REDACTED]"])
        );
        for key in ["X-Api-Key", "X-Goog-Api-Key", "X-Auth-Token", "Set-Cookie"] {
            assert_eq!(redacted["headers"][key], "[REDACTED]", "{key}");
        }
        for key in [
            "client_secret",
            "refresh_token",
            "access_token",
            "id_token",
            "password",
            "private_key",
            "signing_key",
            "webhook_secret",
        ] {
            assert_eq!(redacted["auth"][key], "[REDACTED]", "{key}");
        }
        assert_eq!(redacted["max_tokens"], 1024);
        assert_eq!(redacted["max_completion_tokens"], 512);
        assert_eq!(redacted["input_tokens"], 120);
        assert_eq!(redacted["output_tokens"], 45);
        assert_eq!(redacted["total_tokens"], 165);
        assert_eq!(redacted["token_type"], "Bearer");
    }

    #[test]
    fn non_empty_object_keys_containing_secrets_are_scrubbed() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("key_secret", "scopedkeysecret99").unwrap();
        let payload = json!({
            "prefix-scopedkeysecret99": "safe",
            "sk-proj-1234567890abcdefghijklmnopqrstuvwxyz": "safe",
            "": "empty-key-kept"
        });
        let redacted = redact_structured_with_secrets(&payload, Some(&secrets)).unwrap();
        assert_eq!(redacted["prefix-[REDACTED]"], "safe");
        assert_eq!(redacted["[REDACTED]"], "safe");
        assert_eq!(redacted[""], "empty-key-kept");
        assert!(!redacted.to_string().contains("scopedkeysecret99"));
    }

    #[test]
    fn camel_and_pascal_case_credential_keys_are_redacted() {
        let payload = json!({
            "accessToken": "x",
            "refreshToken": "y",
            "clientSecret": "z",
            "privateKey": "k",
            "authToken": "t",
            "proxyAuthorization": "p",
            "apiKey": "a",
            "xApiKey": "b",
            "oauthToken": "c",
            "bearerToken": "d",
            "sessionToken": "e",
            "AWSAccessKey": "f"
        });
        let redacted = redact_structured(&payload);
        for key in [
            "accessToken",
            "refreshToken",
            "clientSecret",
            "privateKey",
            "authToken",
            "proxyAuthorization",
            "apiKey",
            "xApiKey",
            "oauthToken",
            "bearerToken",
            "sessionToken",
            "AWSAccessKey",
        ] {
            assert_eq!(redacted[key], "[REDACTED]", "{key}");
        }
    }

    #[test]
    fn camel_case_token_metrics_stay_readable() {
        let metrics = json!({"maxTokens": 4096, "inputTokens": 12, "tokenType": "x"});
        let redacted = redact_structured(&metrics);
        assert_eq!(redacted, metrics);
    }

    #[test]
    fn colliding_scrubbed_keys_keep_every_value_deterministically() {
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("first_key", concat!("collideone", "99xyz"))
            .unwrap();
        secrets
            .set("second_key", concat!("collidetwo", "99xyz"))
            .unwrap();
        let payload = json!({
            "token-collideone99xyz": "value-one",
            "token-collidetwo99xyz": "value-two"
        });
        let redacted = redact_structured_with_secrets(&payload, Some(&secrets)).unwrap();
        // Both distinct keys scrub to `token-[REDACTED]`; the collision keeps
        // both entries instead of silently dropping one value.
        assert_eq!(redacted["token-[REDACTED]"], "value-one");
        assert_eq!(redacted["token-[REDACTED]#2"], "value-two");
        assert_eq!(redacted.as_object().unwrap().len(), 2);
        assert!(!redacted.to_string().contains("collide"));
        // The same input always yields the same output.
        assert_eq!(
            redact_structured_with_secrets(&payload, Some(&secrets)).unwrap(),
            redacted
        );
    }

    #[test]
    fn only_results_no_redactor_saw_get_the_key_mask() {
        // Unknown names: a tool_call batch, a memory provider's tool.
        assert!(result_needs_key_masking("tool_call", None));
        assert!(result_needs_key_masking("", None));
        // An MCP server's tool or a plugin's tool.
        assert!(result_needs_key_masking("mcp:server:tool", Some(false)));
        assert!(result_needs_key_masking("plugin_tool", Some(false)));
        // A shipped tool that masks its own output does not.
        assert!(!result_needs_key_masking("terminal", Some(true)));
        assert!(!result_needs_key_masking("read_file", Some(true)));
        // The shipped tools that hand back outside text do.
        for name in UNMASKED_SHIPPED_TOOLS {
            assert!(result_needs_key_masking(name, Some(true)), "{name}");
        }
        assert_eq!(UNMASKED_SHIPPED_TOOLS.len(), 9);
    }
}
