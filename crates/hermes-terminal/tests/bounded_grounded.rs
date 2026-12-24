#![forbid(unsafe_code)]
//! Integration tests for bounded capture and clean environment construction.

use std::collections::BTreeMap;

use hermes_terminal::{TRUNCATION_MARKER, build_clean_env, capture_bounded, try_build_clean_env};

#[test]
fn test_capture_bounded_empty_and_zero_limit() {
    let (empty_out, empty_truncated) = capture_bounded(b"", 0);
    assert_eq!(empty_out, "");
    assert!(!empty_truncated);
    assert!(!empty_out.contains(TRUNCATION_MARKER));

    let (zero_out, zero_truncated) = capture_bounded(b"abc", 0);
    assert!(zero_truncated);
    assert!(zero_out.contains(TRUNCATION_MARKER));
}

#[test]
fn test_capture_bounded_below_exact_and_above_limit() {
    let input = b"hello";
    let (below_out, below_truncated) = capture_bounded(input, 10);
    assert!(!below_truncated);
    assert_eq!(below_out, "hello");
    assert!(!below_out.contains(TRUNCATION_MARKER));

    let (exact_out, exact_truncated) = capture_bounded(input, input.len());
    assert!(!exact_truncated);
    assert_eq!(exact_out, "hello");
    assert!(!exact_out.contains(TRUNCATION_MARKER));

    let (above_out, above_truncated) = capture_bounded(input, 3);
    assert!(above_truncated);
    assert!(above_out.contains(TRUNCATION_MARKER));
}

#[test]
fn test_capture_bounded_utf8_boundary_and_crlf() {
    let utf8 = "é".as_bytes();
    let (utf8_out, utf8_truncated) = capture_bounded(utf8, 1);
    assert!(utf8_truncated);
    assert!(utf8_out.contains(TRUNCATION_MARKER));

    let (utf8_exact_out, utf8_exact_truncated) = capture_bounded(utf8, utf8.len());
    assert!(!utf8_exact_truncated);
    assert_eq!(utf8_exact_out, "é");

    let crlf = b"line1\r\nline2";
    let (crlf_out, crlf_truncated) = capture_bounded(crlf, crlf.len());
    assert!(!crlf_truncated);
    assert_eq!(crlf_out, "line1\r\nline2");
    assert!(!crlf_out.contains(TRUNCATION_MARKER));

    let (crlf_short_out, crlf_short_truncated) = capture_bounded(crlf, 4);
    assert!(crlf_short_truncated);
    assert!(crlf_short_out.contains(TRUNCATION_MARKER));
}

#[test]
fn test_build_clean_env_benign_and_dangerous_loader_variables() {
    let mut extra = BTreeMap::new();
    extra.insert("EXAMPLE_VAR".to_string(), "benign-value".to_string());
    extra.insert(
        "LD_PRELOAD".to_string(),
        "example.invalid/lib.so".to_string(),
    );
    extra.insert(
        "LD_LIBRARY_PATH".to_string(),
        "/example.invalid/lib".to_string(),
    );
    extra.insert(
        "DYLD_INSERT_LIBRARIES".to_string(),
        "example.invalid/lib.dylib".to_string(),
    );

    let env = build_clean_env(&extra);
    assert!(
        env.iter()
            .any(|(key, value)| key == "EXAMPLE_VAR" && value == "benign-value")
    );
    assert!(!env.iter().any(|(key, _)| key == "LD_PRELOAD"));
    assert!(!env.iter().any(|(key, _)| key == "LD_LIBRARY_PATH"));
    assert!(!env.iter().any(|(key, _)| key == "DYLD_INSERT_LIBRARIES"));
}

#[test]
fn test_try_build_clean_env_malformed_keys() {
    let mut malformed = BTreeMap::new();
    malformed.insert(String::new(), "value".to_string());
    malformed.insert("BAD=KEY".to_string(), "value".to_string());
    malformed.insert("BAD\0KEY".to_string(), "value".to_string());

    let result = try_build_clean_env(&malformed);
    assert!(result.is_err());

    let env = build_clean_env(&malformed);
    assert!(
        env.iter()
            .all(|(key, _)| !key.is_empty() && !key.contains('=') && !key.contains('\0'))
    );
}
