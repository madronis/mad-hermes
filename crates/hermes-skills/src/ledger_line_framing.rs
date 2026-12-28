//! Framing helpers shared by skill ledgers, event streams, and A2A JSONL.
//!
//! Unicode line/paragraph separators are escaped on the wire, while stored
//! rows are split only at the physical LF byte. Malformed UTF-8, JSON, and
//! NUL-damaged rows are skipped without hiding intact neighboring entries.

#![forbid(unsafe_code)]

use serde_json::Value;

/// Escape U+2028 and U+2029 after JSON serialization so JavaScript and line
/// transports cannot reinterpret them as frame boundaries.
#[must_use]
pub fn escape_json_line_separators(encoded: &str) -> String {
    encoded
        .replace('\u{2028}', "\\u2028")
        .replace('\u{2029}', "\\u2029")
}

/// Serialize one event or A2A object as a single physical JSONL frame.
/// The returned string includes its terminating LF.
pub fn serialize_jsonl_frame(value: &Value) -> Result<String, serde_json::Error> {
    serde_json::to_string(value)
        .map(|encoded| format!("{}\n", escape_json_line_separators(&encoded)))
}

/// Maximum physical rows accepted from one untrusted ledger.
const MAX_LEDGER_ROWS: usize = 10_000;

/// Maximum input and cleaned output bytes for one untrusted ledger.
const MAX_LEDGER_BYTES: usize = 16 * 1024 * 1024;

/// Split ledger bytes strictly at LF, removing only the one empty item caused
/// by a final terminator. Unicode separators and CR bytes remain inside rows.
/// Inputs or split results over the hard limits fail closed with no rows.
#[must_use]
pub fn physical_ledger_rows(raw: &[u8]) -> Vec<&[u8]> {
    if raw.len() > MAX_LEDGER_BYTES {
        return Vec::new();
    }
    let mut rows: Vec<_> = raw
        .split(|byte| *byte == b'\n')
        .take(MAX_LEDGER_ROWS + 2)
        .collect();
    if rows.len() > MAX_LEDGER_ROWS + 1 {
        return Vec::new();
    }
    if rows.last().is_some_and(|row| row.is_empty()) {
        rows.pop();
    }
    if rows.len() > MAX_LEDGER_ROWS {
        return Vec::new();
    }
    rows
}

/// Decode a UTF-8 ledger without supplying raw bytes to a JSON decoder, then
/// decode each row separately. This also avoids alternate-width auto-detection
/// of NUL-damaged input.
fn decode_row(row: &[u8]) -> Option<Value> {
    let text = std::str::from_utf8(row).ok()?.trim();
    if text.is_empty() {
        return None;
    }
    serde_json::from_str(text).ok().filter(Value::is_object)
}

/// Parse all intact JSON object rows, skipping blank, malformed, non-object,
/// invalid-UTF-8, and NUL-damaged rows independently. Oversized input yields no rows.
#[must_use]
pub fn parse_ledger_rows(raw: &[u8]) -> Vec<Value> {
    if raw.len() > MAX_LEDGER_BYTES {
        return Vec::new();
    }
    let raw = raw.strip_prefix(b"\xef\xbb\xbf").unwrap_or(raw);
    physical_ledger_rows(raw)
        .into_iter()
        .filter_map(decode_row)
        .collect()
}

/// Re-encode intact rows in original order, dropping damaged rows cleanly.
/// Valid rows containing Unicode separators round-trip with them wire-escaped.
/// Cleaned output never exceeds the input byte limit.
#[must_use]
pub fn clean_ledger_bytes(raw: &[u8]) -> Vec<u8> {
    let mut cleaned = String::new();
    for row in parse_ledger_rows(raw) {
        if let Ok(frame) = serialize_jsonl_frame(&row) {
            if cleaned.len().saturating_add(frame.len()) > MAX_LEDGER_BYTES {
                break;
            }
            cleaned.push_str(&frame);
        }
    }
    cleaned.into_bytes()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn jsonl_and_event_frames_escape_separators_without_changing_values() {
        let value = json!({"jsonrpc": "2.0", "method": "event", "text": "a\u{2028}b\u{2029}c"});
        let frame = serialize_jsonl_frame(&value).unwrap();
        assert!(!frame.contains('\u{2028}'));
        assert!(!frame.contains('\u{2029}'));
        assert!(frame.contains("\\u2028"));
        assert!(frame.contains("\\u2029"));
        assert_eq!(frame.matches('\n').count(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(frame.trim_end()).unwrap(),
            value
        );
    }

    #[test]
    fn physical_rows_do_not_split_on_unicode_line_semantics() {
        for separator in ["\u{2028}", "\u{2029}", "\u{0085}"] {
            let row = format!("{{\"text\":\"one{separator}two\"}}\n").into_bytes();
            let rows = physical_ledger_rows(&row);
            assert_eq!(rows.len(), 1);
            let parsed = parse_ledger_rows(&row);
            assert_eq!(parsed.len(), 1);
            assert_eq!(parsed[0]["text"], format!("one{separator}two"));
        }
    }

    #[test]
    fn nul_damage_is_skipped_without_hiding_neighboring_rows() {
        let mut raw = b"\xef\xbb\xbf{\"id\":\"before\"}\n".to_vec();
        raw.extend_from_slice(&[0, 0, 0, 0, 0, b'\n']);
        raw.extend_from_slice(b"not-json\n{\"id\":\"after\"}\n");
        let rows = parse_ledger_rows(&raw);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["id"], "before");
        assert_eq!(rows[1]["id"], "after");
        let cleaned = clean_ledger_bytes(&raw);
        assert_eq!(clean_ledger_bytes(&cleaned), cleaned);
        assert!(!cleaned.contains(&0));
        assert_eq!(parse_ledger_rows(&cleaned), rows);
    }

    #[test]
    fn only_one_terminal_empty_row_is_removed() {
        assert_eq!(
            physical_ledger_rows(b"a\n\n"),
            vec![b"a".as_slice(), b"".as_slice()]
        );
        assert_eq!(physical_ledger_rows(b"a\r\n"), vec![b"a\r".as_slice()]);
        assert!(physical_ledger_rows(b"").is_empty());
    }

    #[test]
    fn ledgers_over_row_or_byte_caps_fail_closed() {
        let at_row_cap = vec![b'\n'; MAX_LEDGER_ROWS];
        assert_eq!(physical_ledger_rows(&at_row_cap).len(), MAX_LEDGER_ROWS);
        let over_row_cap = vec![b'\n'; MAX_LEDGER_ROWS + 1];
        assert!(physical_ledger_rows(&over_row_cap).is_empty());
        assert!(parse_ledger_rows(&over_row_cap).is_empty());
        assert!(clean_ledger_bytes(&over_row_cap).is_empty());

        let over_byte_cap = vec![b' '; MAX_LEDGER_BYTES + 1];
        assert!(physical_ledger_rows(&over_byte_cap).is_empty());
        assert!(parse_ledger_rows(&over_byte_cap).is_empty());
        assert!(clean_ledger_bytes(&over_byte_cap).is_empty());
    }
}
