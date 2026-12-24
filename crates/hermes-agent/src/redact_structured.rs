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
    let mut output = String::with_capacity(text.len());
    let mut cursor = 0_usize;
    let mut rewritten = false;
    while let Some(offset) = text[cursor..].find("data:") {
        let start = cursor.saturating_add(offset);
        let boundary = text[..start]
            .chars()
            .next_back()
            .is_none_or(|character| !character.is_ascii_alphanumeric());
        if let Some((payload_start, payload_end)) = boundary
            .then(|| data_url_payload_bounds(text, start))
            .flatten()
        {
            push_plain_segment(&mut output, &text[cursor..payload_start]);
            let omitted = format!(
                "[{} base64 characters omitted]",
                payload_end.saturating_sub(payload_start)
            );
            output.push_str(&omitted);
            rewritten = true;
            cursor = payload_end;
        } else {
            let next = start.saturating_add(5);
            push_plain_segment(&mut output, &text[cursor..next]);
            cursor = next;
        }
    }
    push_plain_segment(&mut output, &text[cursor..]);
    rewritten.then_some(output)
}

/// Return the payload byte range of the complete data URL opening at `start`.
fn data_url_payload_bounds(text: &str, start: usize) -> Option<(usize, usize)> {
    let data = text.get(start..)?;
    let (head, payload) = data.split_once(";base64,")?;
    let payload_len = payload
        .bytes()
        .take_while(|byte| is_base64_byte(*byte) || *byte == b'=')
        .count();
    if payload_len == 0 {
        return None;
    }
    let payload_start = start.saturating_add(head.len()).saturating_add(8);
    Some((payload_start, payload_start.saturating_add(payload_len)))
}

/// Append one non-data-URL segment, omitting long base64 runs inside it.
fn push_plain_segment(output: &mut String, segment: &str) {
    if let Some(omitted) = omit_base64_runs(segment) {
        output.push_str(&omitted);
    } else {
        output.push_str(segment);
    }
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
pub fn redact_structured_with_secrets(
    payload: &serde_json::Value,
    secrets: Option<&SecretScope>,
) -> HermesResult<serde_json::Value> {
    let mut nodes = 0_usize;
    check_bounds(payload, 0, &mut nodes)?;
    let mut redacted = omit_base64(payload);
    redact_strings(&mut redacted, 0, secrets);
    Ok(redacted)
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

fn redact_strings(value: &mut serde_json::Value, depth: usize, secrets: Option<&SecretScope>) {
    if depth > MAX_REDACTION_DEPTH {
        return;
    }
    match value {
        serde_json::Value::String(text) => {
            let redacted = Redactor::redact_file_content(text, secrets);
            *text = redacted;
        }
        serde_json::Value::Array(items) => {
            for item in items {
                redact_strings(item, depth.saturating_add(1), secrets);
            }
        }
        serde_json::Value::Object(map) => {
            for item in map.values_mut() {
                redact_strings(item, depth.saturating_add(1), secrets);
            }
        }
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {}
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
}
