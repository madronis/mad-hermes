#![forbid(unsafe_code)]
//! Integration tests for head-and-tail elision and counted truncation notices.

use hermes_core::{
    DEFAULT_RESULT_SIZE_CHARS, elide_long_bytes, elide_long_text, truncation_notice,
};

#[test]
fn test_default_result_size_chars_is_whole_text_ceiling() {
    assert_eq!(DEFAULT_RESULT_SIZE_CHARS, 100_000);
}

#[test]
fn test_truncation_notice_groups_counts_and_names_label_and_unit() {
    let notice = truncation_notice(1_234, 2_000_000, "STDERR", "chars");
    assert_eq!(
        notice,
        "\n\n... [STDERR TRUNCATED - 1,234 chars omitted out of 2,000,000 total] ...\n\n"
    );
    let zero = truncation_notice(0, 0, "OUTPUT", "bytes");
    assert!(zero.contains("0 bytes omitted out of 0 total"));
    assert!(zero.starts_with("\n\n... ["));
    assert!(zero.ends_with("] ...\n\n"));
}

#[test]
fn test_short_and_exact_inputs_are_returned_unchanged() {
    let short = "synthetic short text";
    assert_eq!(elide_long_text(short, 100, "OUTPUT"), short);
    assert_eq!(elide_long_bytes(short, 100, "OUTPUT"), short);
    let exact = "héllo";
    assert_eq!(elide_long_text(exact, 5, "OUTPUT"), exact);
    assert_eq!(elide_long_bytes(exact, 6, "OUTPUT"), exact);
}

#[test]
fn test_zero_budget_returns_empty_string() {
    assert_eq!(elide_long_text("synthetic", 0, "OUTPUT"), "");
    assert_eq!(elide_long_bytes("synthetic", 0, "OUTPUT"), "");
}

#[test]
fn test_text_elision_keeps_head_and_tail_within_char_budget() {
    let text = "0123456789".repeat(20);
    let max_chars = 120;
    let elided = elide_long_text(&text, max_chars, "OUTPUT");
    assert!(elided.chars().count() <= max_chars);
    assert!(elided.starts_with("0123456789"));
    assert!(elided.ends_with("0123456789"));
    assert!(elided.contains("147 chars omitted out of 200 total"));
    assert!(elided.contains("OUTPUT TRUNCATED"));
}

#[test]
fn test_byte_elision_keeps_head_and_tail_within_byte_budget() {
    let text = "é".repeat(100);
    let max_bytes = 120;
    let elided = elide_long_bytes(&text, max_bytes, "OUTPUT");
    assert!(elided.len() <= max_bytes);
    assert!(elided.starts_with('é'));
    assert!(elided.ends_with('é'));
    assert!(elided.contains("148 bytes omitted out of 200 total"));
}

#[test]
fn test_byte_elision_cuts_multibyte_scalar_on_boundary() {
    let text = "é".repeat(10);
    let elided = elide_long_bytes(&text, 5, "OUTPUT");
    assert_eq!(elided, "éé");
    assert!(elided.len() <= 5);
}
