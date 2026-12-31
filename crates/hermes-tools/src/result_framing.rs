//! Pure framing helpers for persisted tool results.
//!
//! A large tool result is first saved verbatim, then paged with ordinary line
//! offsets. JSON documents therefore need a readable virtual view, and an
//! envelope that already quotes a metadata trailer needs one more terminal
//! trailer so the reader can tell quoted text from the writer's fields.
//!
//! Everything here is deterministic and allocation-bounded. Deeply nested JSON
//! falls back to the original text instead of recursing into indentation or
//! decoder limits, and long archive lines are wrapped so every character stays
//! reachable through line paging.

#![forbid(unsafe_code)]

use serde_json::{Map, Value};

/// Metadata tag written before tool-result fields.
pub const MCP_METADATA_TAG: &str = "<mcp-result-metadata>";

/// Closing tag for [`MCP_METADATA_TAG`].
pub const MCP_METADATA_CLOSING_TAG: &str = "</mcp-result-metadata>";

/// Envelope keys understood by the archive reader.
pub const MCP_ENVELOPE_KEYS: &[&str] = &["_meta", "result", "structuredContent"];

/// Container nesting at or beyond this depth keeps the original array text.
pub const MAX_ARCHIVE_INDENT_DEPTH: usize = 128;

/// Explanation prepended only when result text itself quotes a trailer.
pub const QUOTED_TRAILER_NOTE: &str =
    "Only the final <mcp-result-metadata> block is metadata; earlier tags are result text.\n";

/// One archive layout: an optional lead, the result's own text, and a trailer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageableArchive {
    /// The result's own text, without framing metadata.
    pub text: String,
    /// Fields the reader should see before the text.
    pub lead: String,
    /// Fields the reader should only see after the text.
    pub trail: String,
    /// Explanation shown ahead of the page when quoted tags are present.
    pub preview_lead: String,
}

impl PageableArchive {
    /// The complete virtual view in reader order.
    pub fn content(&self) -> String {
        format!("{}{}{}", self.lead, self.text, self.trail)
    }
}

/// Render a saved archive for line paging and report whether long rows wrapped.
///
/// Top-level JSON arrays are printed one item per line when that is safe. Any
/// remaining line longer than `max_line_length` is split into consecutive rows
/// so `offset` and `limit` can reach every character.
pub fn pageable_archive_text(raw: &str, is_json: bool, max_line_length: usize) -> (String, bool) {
    let width = max_line_length.max(1);
    let text = if is_json {
        json_archive_text(raw, width)
    } else {
        raw.to_owned()
    };
    wrap_archive_lines(&text, width)
}

/// Whether a persisted result can safely use the JSON archive extension.
///
/// A decoder depth refusal makes the result an ordinary text archive instead
/// of aborting the save.
pub fn is_decodable_json(raw: &str) -> bool {
    serde_json::from_str::<Value>(raw).is_ok()
}

/// Build the virtual text for a JSON archive.
pub fn json_archive_text(raw: &str, archive_width: usize) -> String {
    if raw.trim_start().starts_with('[')
        && let Ok(value @ Value::Array(_)) = serde_json::from_str::<Value>(raw)
        && !json_depth_exceeds(&value, MAX_ARCHIVE_INDENT_DEPTH)
        && let Ok(pretty) = serde_json::to_string_pretty(&value)
    {
        return pretty;
    }
    let page = pageable_text(raw, archive_width);
    if page.trail.is_empty() {
        page.content()
    } else {
        format!("{}{}", page.preview_lead, page.content())
    }
}

/// Split a JSON tool result into its wrapped text and metadata trailer.
///
/// Only the MCP envelope shape (`result` plus optional structured siblings) is
/// unwrapped here. Any other JSON value stays byte-for-byte intact.
pub fn pageable_text(content: &str, archive_width: usize) -> PageableArchive {
    let original = PageableArchive {
        text: content.to_owned(),
        lead: String::new(),
        trail: String::new(),
        preview_lead: String::new(),
    };
    let Ok(Value::Object(mut payload)) = serde_json::from_str::<Value>(content) else {
        return original;
    };
    if payload.is_empty() || !payload.contains_key("result") {
        return original;
    }
    if !payload
        .keys()
        .all(|key| MCP_ENVELOPE_KEYS.contains(&key.as_str()))
    {
        return original;
    }
    let Some(Value::String(text)) = payload.remove("result") else {
        return original;
    };
    if text.is_empty() {
        return original;
    }
    let mut quoted = quotes_mcp_boundary(&text, archive_width);
    if !quoted && archive_width > 0 && text.contains(MCP_METADATA_TAG) {
        let (wrapped, changed) = wrap_archive_lines(&text, archive_width);
        quoted = changed
            && quotes_mcp_boundary(&rejoin_wrapped_rows(&wrapped, archive_width), archive_width);
    }
    if payload.is_empty() && !quoted {
        return PageableArchive {
            text,
            lead: String::new(),
            trail: String::new(),
            preview_lead: String::new(),
        };
    }
    let metadata = serde_json::to_string_pretty(&Value::Object(payload)).map_or_else(
        |_| "{}".to_owned(),
        |metadata| escape_line_separators(&metadata),
    );
    PageableArchive {
        text,
        lead: String::new(),
        trail: format!("\n\n{MCP_METADATA_TAG}\n{metadata}\n{MCP_METADATA_CLOSING_TAG}\n"),
        preview_lead: if quoted {
            QUOTED_TRAILER_NOTE.to_owned()
        } else {
            String::new()
        },
    }
}

/// Whether result text itself ends with a complete metadata trailer.
///
/// A complete object with envelope-only keys is required. A bare XML root, a
/// partial object, or arbitrary brace-delimited text is never treated as the
/// writer's trailer. Every pass over the text, including the wrapped-row
/// re-joins below, parses only the newest marker candidates, so recognition
/// stays linear in the length of the text.
pub fn quotes_mcp_boundary(text: &str, archive_width: usize) -> bool {
    if !text.contains(MCP_METADATA_TAG) {
        return false;
    }
    if direct_quoted_trailer(text) {
        return true;
    }
    if archive_width == 0 {
        return false;
    }
    if direct_quoted_trailer(&rejoin_wrapped_rows(text, archive_width)) {
        return true;
    }
    let (wrapped, changed) = wrap_archive_lines(text, archive_width);
    changed && direct_quoted_trailer(&rejoin_wrapped_rows(&wrapped, archive_width))
}

/// Split long rows into chunks of `width` characters and report any change.
pub fn wrap_archive_lines(text: &str, width: usize) -> (String, bool) {
    let width = width.max(1);
    let mut output = String::with_capacity(text.len());
    let mut changed = false;
    for (index, line) in text.split('\n').enumerate() {
        if index > 0 {
            output.push('\n');
        }
        if line.chars().count() <= width {
            output.push_str(line);
            continue;
        }
        changed = true;
        let mut used = 0_usize;
        for character in line.chars() {
            if used == width {
                output.push('\n');
                used = 0;
            }
            output.push(character);
            used = used.saturating_add(1);
        }
    }
    (output, changed)
}

/// Whether JSON containers nest at or beyond `max_depth`.
pub fn json_depth_exceeds(value: &Value, max_depth: usize) -> bool {
    let mut stack = vec![(value, 0_usize)];
    while let Some((value, depth)) = stack.pop() {
        let children: Vec<&Value> = match value {
            Value::Array(items) => items.iter().collect(),
            Value::Object(object) => object.values().collect(),
            _ => continue,
        };
        for child in children {
            if matches!(child, Value::Array(_) | Value::Object(_)) {
                let child_depth = depth.saturating_add(1);
                if child_depth >= max_depth {
                    return true;
                }
                stack.push((child, child_depth));
            }
        }
    }
    false
}

/// Rejoin rows that only exist because a trailer row was wrapped.
fn rejoin_wrapped_rows(text: &str, width: usize) -> String {
    let marker = format!("\n\n{MCP_METADATA_TAG}\n");
    let Some(marker_index) = text.rfind(&marker) else {
        return text.to_owned();
    };
    let suffix_start = marker_index.saturating_add(marker.len());
    let (head, suffix) = text.split_at(suffix_start);
    if !suffix.starts_with('{') {
        return text.to_owned();
    }
    let rows: Vec<&str> = suffix.split('\n').collect();
    let mut output = String::from(head);
    for (index, row) in rows.iter().enumerate() {
        if index > 0 {
            let previous = rows.get(index.saturating_sub(1)).copied().unwrap_or("");
            if previous.chars().count() != width {
                output.push('\n');
            }
        }
        output.push_str(row);
    }
    output
}

/// Opening markers tried as trailer starts, newest first.
///
/// A genuine metadata object quotes at most a handful of earlier markers, and
/// a candidate containing a later marker can never parse as JSON, so only the
/// newest markers are worth trying. The cap keeps marker-stuffed text from
/// turning the walk into one full-length parse per marker.
const MAX_TRAILER_MARKER_CANDIDATES: usize = 16;

/// Recognize a terminal metadata block in the reader's line semantics.
fn direct_quoted_trailer(text: &str) -> bool {
    let lines = logical_lines(text);
    let Some(last) = lines.last() else {
        return false;
    };
    if last.trim() != MCP_METADATA_CLOSING_TAG {
        return false;
    }
    let body = lines
        .get(..lines.len().saturating_sub(1))
        .unwrap_or_default()
        .join("\n");
    let marker = format!("\n\n{MCP_METADATA_TAG}\n");
    let starts: Vec<usize> = body
        .match_indices(&marker)
        .map(|(start, _)| start)
        .collect();
    for &start in starts.iter().rev().take(MAX_TRAILER_MARKER_CANDIDATES) {
        let candidate = body
            .get(start.saturating_add(marker.len())..)
            .unwrap_or("")
            .trim_end();
        if let Ok(Value::Object(fields)) = serde_json::from_str::<Value>(candidate)
            && complete_metadata_fields(&fields)
        {
            return true;
        }
    }
    false
}

/// Metadata fields may be empty but never include the wrapped report text.
fn complete_metadata_fields(fields: &Map<String, Value>) -> bool {
    fields
        .keys()
        .all(|key| key != "result" && MCP_ENVELOPE_KEYS.contains(&key.as_str()))
}

/// Split on every line break a reader recognizes, including Unicode separators.
fn logical_lines(text: &str) -> Vec<String> {
    let normalized = text
        .replace("\r\n", "\n")
        .replace(['\r', '\u{85}', '\u{2028}', '\u{2029}'], "\n");
    let mut lines: Vec<String> = normalized.split('\n').map(str::to_owned).collect();
    if normalized.ends_with('\n') {
        lines.pop();
    }
    lines
}

/// Escape line separators that JSON leaves literal but a reader treats as rows.
fn escape_line_separators(metadata: &str) -> String {
    metadata
        .replace('\u{85}', "\\u0085")
        .replace('\u{2028}', "\\u2028")
        .replace('\u{2029}', "\\u2029")
}

/// Extract the final path component of `host_path` across `/` and `\`.
///
/// `Path::file_name` is platform-specific (Windows also splits on `\`, Unix
/// does not) and yields an `&OsStr`, which does not implement `Display`; the
/// spill path is formatted as text. The name is therefore taken from the raw
/// string: the last non-empty segment after either separator, so the same
/// host path yields the same name on Linux, macOS, and Windows. A path that
/// is empty, ends in `.` or `..`, or has no component at all has no clean
/// file name and yields [`None`].
fn cross_platform_file_name(host_path: &str) -> Option<&str> {
    let name = host_path
        .rsplit(['/', '\\'])
        .find(|segment| !segment.is_empty())?;
    if name == "." || name == ".." {
        return None;
    }
    Some(name)
}

/// Where a remote file tool opens a saved spill.
///
/// A backend that shares the host filesystem (`remote_storage_dir` is `None`)
/// reads the original path unchanged. A remote machine or container cannot see
/// the host's file, so it gets a copy of the masked output at
/// `<remote_storage_dir>/<file name>`; [`None`] when the host path has no file
/// name to copy or the storage directory is empty. The caller performs the
/// copy with `hermes_terminal::remote_fs::spill_copy_command` (or the backend's
/// own write) and returns [`None`] when that write fails.
///
/// This is the pure half of upstream `tools/terminal_tool_result.py::_spill_path_for_reader`:
/// the decision is deterministic and testable without a backend.
#[must_use]
pub fn reader_spill_path(host_path: &str, remote_storage_dir: Option<&str>) -> Option<String> {
    let Some(remote_storage_dir) = remote_storage_dir else {
        return Some(host_path.to_owned());
    };
    if remote_storage_dir.is_empty() {
        return None;
    }
    let name = cross_platform_file_name(host_path)?;
    Some(format!("{remote_storage_dir}/{name}"))
}

/// Output captured from a script that hit its deadline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimedOutOutput {
    /// Prefix of what the script had already printed.
    pub output: String,
    /// Whether the captured text was longer than the requested cap.
    pub truncated: bool,
    /// Honest notice that the script timed out and the output is incomplete.
    pub warning: String,
}

/// Frame what a timed-out script had printed before its deadline.
///
/// The caller must stop the timed-out script before reading its output, so no
/// writer can extend the buffer while it is copied. Only the first
/// `max_chars` characters are kept. A capped result is always described as
/// partial output; it is never labeled as the full output, and a spill file
/// written from it is marked incomplete too.
#[must_use]
pub fn frame_timed_out_output(
    captured: &str,
    max_chars: usize,
    spill_path: Option<&str>,
) -> TimedOutOutput {
    let mut output = String::new();
    let mut truncated = false;
    for (index, character) in captured.chars().enumerate() {
        if index == max_chars {
            truncated = true;
            break;
        }
        output.push(character);
    }
    let mut warning = if truncated {
        format!(
            "The script timed out and was stopped before its output was read; only the first {max_chars} characters it had printed are shown, so this is partial output."
        )
    } else {
        "The script timed out and was stopped before its output was read; the output above is everything it had printed."
            .to_owned()
    };
    if truncated && let Some(path) = spill_path {
        warning.push_str(" The file at ");
        warning.push_str(path);
        warning.push_str(" is incomplete too.");
    }
    TimedOutOutput {
        output,
        truncated,
        warning,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::fmt::Write as _;

    use serde_json::json;

    use super::*;

    #[test]
    fn ordinary_top_level_arrays_get_one_item_per_line() {
        let raw = r#"[{"id":1},{"id":2}]"#;
        let text = json_archive_text(raw, 80);
        assert!(text.starts_with("[\n"));
        assert!(text.contains("\n    \"id\": 1"));
        assert_ne!(text, raw);
    }

    #[test]
    fn deeply_nested_arrays_and_objects_keep_the_original_text() {
        let mut value = json!(1);
        for _ in 0..(MAX_ARCHIVE_INDENT_DEPTH + 8) {
            value = Value::Array(vec![value]);
        }
        assert!(json_depth_exceeds(&value, MAX_ARCHIVE_INDENT_DEPTH));
        let raw = serde_json::to_string(&value).unwrap();
        assert_eq!(json_archive_text(&raw, 10_000), raw);
        assert!(!is_decodable_json(&raw));
        assert!(is_decodable_json(r#"{"ok":[1,2]}"#));

        let shallow = json!([{"nested": [1, 2]}]);
        assert!(!json_depth_exceeds(&shallow, MAX_ARCHIVE_INDENT_DEPTH));
    }

    #[test]
    fn long_archive_rows_wrap_without_losing_characters() {
        let raw = "x".repeat(23);
        let (wrapped, changed) = pageable_archive_text(&raw, false, 5);
        assert!(changed);
        assert_eq!(wrapped, "xxxxx\nxxxxx\nxxxxx\nxxxxx\nxxx");
        assert_eq!(wrapped.replace('\n', ""), raw);
        let (short, changed) = pageable_archive_text("plain", false, 5);
        assert!(!changed);
        assert_eq!(short, "plain");
    }

    #[test]
    fn empty_and_short_lines_keep_their_row_positions() {
        let (wrapped, changed) = wrap_archive_lines("ab\n\nabcdef", 3);
        assert!(changed);
        assert_eq!(wrapped, "ab\n\nabc\ndef");
    }

    #[test]
    fn mcp_envelope_metadata_is_terminal_and_preserves_json_values() {
        let content = json!({
            "result": "report body",
            "_meta": {"count": 42, "label": "cafe\u{301}"}
        })
        .to_string();
        let page = pageable_text(&content, 0);
        assert_eq!(page.text, "report body");
        assert_eq!(page.lead, "");
        assert!(page.trail.contains(MCP_METADATA_TAG));
        assert!(page.trail.contains("\"count\": 42"));
        assert!(page.trail.contains("cafe\u{301}"));
        assert!(
            page.trail
                .ends_with(&format!("{MCP_METADATA_CLOSING_TAG}\n"))
        );
        assert_eq!(page.preview_lead, "");
        assert!(page.content().contains("report body"));

        let quoted = format!(
            "report\n\n{MCP_METADATA_TAG}\n{{\"_meta\":{{\"n\":1}}}}\n{MCP_METADATA_CLOSING_TAG}"
        );
        let quoted_content = json!({"result": quoted}).to_string();
        let quoted_page = pageable_text(&quoted_content, 0);
        assert_eq!(quoted_page.preview_lead, QUOTED_TRAILER_NOTE);
        assert!(quoted_page.trail.contains("\n{}\n"));
    }

    #[test]
    fn quoted_trailers_are_recognized_only_as_complete_metadata_objects() {
        let quoted = format!(
            "report\n\n{MCP_METADATA_TAG}\n{{\"_meta\":{{\"n\":1}}}}\n{MCP_METADATA_CLOSING_TAG}"
        );
        assert!(quotes_mcp_boundary(&quoted, 0));
        assert!(quotes_mcp_boundary(&format!("{quoted}\n"), 0));

        let xml = format!("{MCP_METADATA_TAG}\n<item/>\n{MCP_METADATA_CLOSING_TAG}");
        assert!(!quotes_mcp_boundary(&xml, 0));
        let partial =
            format!("report\n\n{MCP_METADATA_TAG}\n{{\"_meta\":\n{MCP_METADATA_CLOSING_TAG}");
        assert!(!quotes_mcp_boundary(&partial, 0));
        let report_key = format!(
            "report\n\n{MCP_METADATA_TAG}\n{{\"result\":\"nested\"}}\n{MCP_METADATA_CLOSING_TAG}"
        );
        assert!(!quotes_mcp_boundary(&report_key, 0));
    }

    #[test]
    fn marker_stuffed_text_stays_bounded_and_finds_the_terminal_trailer() {
        // Long digit runs force every attempted candidate to pay its full
        // length before the parser rejects it, so a payload like this is
        // quadratic for an uncapped per-marker candidate walk.
        let digits = "7".repeat(512);
        let mut stuffed = String::from("report\n");
        for _ in 0..(MAX_TRAILER_MARKER_CANDIDATES * 4) {
            let _ = write!(stuffed, "\n\n{MCP_METADATA_TAG}\n{digits}");
        }
        let _ = write!(stuffed, "\n{MCP_METADATA_CLOSING_TAG}");
        assert!(!quotes_mcp_boundary(&stuffed, 0));
        // The wrapped re-join and wrap passes re-scan the same stuffing
        // without multiplying the candidate work.
        assert!(!quotes_mcp_boundary(&stuffed, 40));

        // A genuine trailer after the stuffing is found on the newest
        // candidate, so recognition stays independent of the stuffing count.
        let mut genuine = stuffed;
        let _ = write!(
            genuine,
            "\n\n{MCP_METADATA_TAG}\n{{\"_meta\":{{\"n\":1}}}}\n{MCP_METADATA_CLOSING_TAG}"
        );
        assert!(quotes_mcp_boundary(&genuine, 0));
        assert!(quotes_mcp_boundary(&genuine, 40));
    }

    #[test]
    fn wrapped_metadata_rows_split_inside_json_strings_are_rejoined() {
        let width: usize = 40;
        let prefix = "{\"_meta\":{\"value\":\"";
        let fill = width.saturating_sub(prefix.chars().count());
        let first = format!("{prefix}{}", "a".repeat(fill));
        let wrapped =
            format!("\n\n{MCP_METADATA_TAG}\n{first}\nbbb\"}}}}\n{MCP_METADATA_CLOSING_TAG}");
        assert!(!direct_quoted_trailer(&wrapped));
        let rejoined = rejoin_wrapped_rows(&wrapped, width);
        assert!(direct_quoted_trailer(&rejoined));
        assert!(quotes_mcp_boundary(&wrapped, width));
    }

    #[test]
    fn metadata_line_separators_are_escaped_in_the_trailer_only() {
        let content = json!({
            "result": "report body",
            "_meta": {"separator": "a\u{2028}b\u{85}c"}
        })
        .to_string();
        let page = pageable_text(&content, 0);
        assert!(!page.trail.contains('\u{2028}'));
        assert!(!page.trail.contains('\u{85}'));
        assert!(page.trail.contains("\\u2028"));
        assert!(page.trail.contains("\\u0085"));
    }

    #[test]
    fn non_envelope_json_is_never_unwrapped_or_reindented() {
        let content = json!({"result": 7, "other": "kept"}).to_string();
        let page = pageable_text(&content, 0);
        assert_eq!(page.text, content);
        assert_eq!(page.trail, "");
        assert_eq!(page.preview_lead, "");
    }

    #[test]
    fn reader_spill_path_keeps_the_host_path_when_the_backend_shares_it() {
        assert_eq!(
            reader_spill_path("/home/agent/.hermes/cache/spillover/out-1.log", None),
            Some("/home/agent/.hermes/cache/spillover/out-1.log".to_owned())
        );
    }

    #[test]
    fn reader_spill_path_names_a_remote_copy_beside_the_storage_dir() {
        assert_eq!(
            reader_spill_path(
                "/home/agent/.hermes/cache/spillover/out-1.log",
                Some("/root/.hermes/cache/hermes-results"),
            ),
            Some("/root/.hermes/cache/hermes-results/out-1.log".to_owned())
        );
        assert_eq!(
            reader_spill_path("out-1.log", Some("/tmp/hermes-results")),
            Some("/tmp/hermes-results/out-1.log".to_owned())
        );
    }

    #[test]
    fn reader_spill_path_splits_windows_separators_on_every_platform() {
        // The name comes from the raw string, so a Windows-style host path
        // yields the same spill name on Linux, macOS, and Windows instead of
        // one whole backslash-bearing component on Unix.
        assert_eq!(
            reader_spill_path(
                r"C:\Users\agent\.hermes\cache\spillover\out-1.log",
                Some("/root/.hermes/cache/hermes-results"),
            ),
            Some("/root/.hermes/cache/hermes-results/out-1.log".to_owned())
        );
        assert_eq!(
            reader_spill_path(
                r"\\host\spillover\out-1.log",
                Some("/root/.hermes/cache/hermes-results"),
            ),
            Some("/root/.hermes/cache/hermes-results/out-1.log".to_owned())
        );
    }

    #[test]
    fn reader_spill_path_refuses_a_name_without_a_file_name_or_storage() {
        assert_eq!(reader_spill_path("/", Some("/tmp/hermes-results")), None);
        assert_eq!(reader_spill_path("", Some("/tmp/hermes-results")), None);
        assert_eq!(reader_spill_path("/cache/out-1.log", Some("")), None);
        assert_eq!(
            reader_spill_path("/cache/..", Some("/tmp/hermes-results")),
            None
        );
        assert_eq!(
            reader_spill_path("/cache/.", Some("/tmp/hermes-results")),
            None
        );
    }

    #[test]
    fn timed_out_output_returns_the_printed_prefix_without_claiming_full_output() {
        let framed = frame_timed_out_output("first line\nsecond line\n", 1024, None);
        assert_eq!(framed.output, "first line\nsecond line\n");
        assert!(!framed.truncated);
        assert!(framed.warning.contains("timed out"));
        assert!(!framed.warning.to_lowercase().contains("full output"));

        let capped = frame_timed_out_output("abcdef", 3, Some("/tmp/spill.log"));
        assert_eq!(capped.output, "abc");
        assert!(capped.truncated);
        assert!(capped.warning.contains("partial output"));
        assert!(capped.warning.contains("/tmp/spill.log"));
        assert!(capped.warning.contains("incomplete"));
        assert!(!capped.warning.to_lowercase().contains("full output"));

        let exact = frame_timed_out_output("abcd", 4, None);
        assert_eq!(exact.output, "abcd");
        assert!(!exact.truncated);
        assert!(!exact.warning.to_lowercase().contains("full output"));

        let empty = frame_timed_out_output("abc", 0, None);
        assert_eq!(empty.output, "");
        assert!(empty.truncated);
        assert!(empty.warning.contains("partial output"));
    }
}
