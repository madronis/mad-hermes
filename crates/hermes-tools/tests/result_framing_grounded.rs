#![forbid(unsafe_code)]
//! Integration tests for result framing helpers.

use hermes_tools::{
    MCP_METADATA_TAG, QUOTED_TRAILER_NOTE, is_decodable_json, json_archive_text,
    json_depth_exceeds, pageable_archive_text, pageable_text, quotes_mcp_boundary,
    wrap_archive_lines,
};
use serde_json::json;

#[test]
fn wrap_archive_lines_reports_changes() {
    assert_eq!(wrap_archive_lines("ab", 1), ("a\nb".to_owned(), true));
    assert_eq!(wrap_archive_lines("abc", 3), ("abc".to_owned(), false));
    assert_eq!(wrap_archive_lines("abcd", 2), ("ab\ncd".to_owned(), true));
    assert_eq!(
        wrap_archive_lines("a\nbcd", 2),
        ("a\nbc\nd".to_owned(), true)
    );
}

#[test]
fn pageable_archive_text_handles_json_and_plain() {
    let (json_text, json_changed) = pageable_archive_text("[1,2]", true, 80);
    assert!(!json_changed);
    assert!(json_text.contains("  1,"));
    let (plain, plain_changed) = pageable_archive_text("hello", false, 80);
    assert_eq!(plain, "hello");
    assert!(!plain_changed);
    let (wrapped, wrapped_changed) = pageable_archive_text("abcdef", false, 3);
    assert_eq!(wrapped, "abc\ndef");
    assert!(wrapped_changed);
}

#[test]
fn is_decodable_json_accepts_and_rejects() {
    assert!(is_decodable_json("{\"a\":1}"));
    assert!(is_decodable_json("[1,2]"));
    assert!(!is_decodable_json("not json"));
    assert!(!is_decodable_json(""));
}

#[test]
fn json_archive_text_pretty_arrays_and_fallback() {
    let pretty = json_archive_text("[1,2]", 80);
    assert!(pretty.contains("  1,"));
    assert_eq!(json_archive_text("{\"a\":1}", 80), "{\"a\":1}");
    let open = "[".repeat(130);
    let close = "]".repeat(130);
    let deep = format!("{open}1{close}");
    assert_eq!(json_archive_text(&deep, 80), deep);
    assert!(json_depth_exceeds(&json!([[1]]), 1));
    assert!(!json_depth_exceeds(&json!([1, 2]), 1));
}

#[test]
fn pageable_text_unwraps_result_envelopes() {
    let simple = pageable_text("{\"result\":\"hello\"}", 80);
    assert_eq!(simple.text, "hello");
    assert_eq!(simple.lead, "");
    assert_eq!(simple.trail, "");
    assert_eq!(simple.preview_lead, "");
    assert_eq!(simple.content(), "hello");
    let unknown = pageable_text("{\"result\":\"hello\",\"extra\":1}", 80);
    assert_eq!(unknown.text, "{\"result\":\"hello\",\"extra\":1}");
    assert_eq!(unknown.content(), "{\"result\":\"hello\",\"extra\":1}");
    let non_object = pageable_text("[1,2]", 80);
    assert_eq!(non_object.text, "[1,2]");
    let empty = pageable_text("{\"result\":\"\"}", 80);
    assert_eq!(empty.text, "{\"result\":\"\"}");
    let with_meta = pageable_text("{\"result\":\"hello\",\"_meta\":{\"a\":1}}", 80);
    assert_eq!(with_meta.text, "hello");
    assert!(with_meta.trail.contains(MCP_METADATA_TAG));
    assert!(with_meta.content().contains("hello"));
}

#[test]
fn quotes_mcp_boundary_detects_trailers() {
    let complete = "hello\n\n<mcp-result-metadata>\n{}\n</mcp-result-metadata>\n";
    assert!(quotes_mcp_boundary(complete, 80));
    let partial = "hello\n\n<mcp-result-metadata>\n{\"a\":1";
    assert!(!quotes_mcp_boundary(partial, 80));
    let original = "hello\n\n<mcp-result-metadata>\n{\"_meta\":\"abcdefghijklmnopqrstuvwxyz\"}\n</mcp-result-metadata>\n";
    assert!(quotes_mcp_boundary(original, 25));
    let (wrapped, changed) = wrap_archive_lines(original, 25);
    assert!(changed);
    assert!(quotes_mcp_boundary(&wrapped, 25));
    let quoted = pageable_text(
        "{\"result\":\"hello\\n\\n<mcp-result-metadata>\\n{}\\n</mcp-result-metadata>\\n\"}",
        80,
    );
    assert_eq!(quoted.preview_lead, QUOTED_TRAILER_NOTE);
}
