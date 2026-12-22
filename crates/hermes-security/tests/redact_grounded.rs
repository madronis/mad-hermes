#![forbid(unsafe_code)]
//! Integration tests for hermes_security::redact covering redaction, hashing, and constant-time comparison.

use hermes_security::redact::Redactor;

#[test]
fn redact_text_bearer_assignment() {
    let token = format!("tok_{}", "a".repeat(24));
    let input = format!("Authorization: Bearer {token}");
    let redacted = Redactor::redact_text(&input, None);
    assert!(!redacted.contains(&token));
    assert!(redacted.contains("Bearer"));
}

#[test]
fn redact_text_token_assignment() {
    let secret = format!("sk_live_{}", "b".repeat(32));
    let input = format!("api_token={secret}");
    let redacted = Redactor::redact_text(&input, None);
    assert!(!redacted.contains(&secret));
    assert!(redacted.contains("api_token"));
}

#[test]
fn redact_text_empty_input() {
    let redacted = Redactor::redact_text("", None);
    assert_eq!(redacted, "");
}

#[test]
fn redact_text_no_secrets_present() {
    let input = "just a plain sentence with no secrets";
    let redacted = Redactor::redact_text(input, None);
    assert_eq!(redacted, input);
}

#[test]
fn sha256_hex_known_vector() {
    let data = b"abc";
    let expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    let actual = Redactor::sha256_hex(data);
    assert_eq!(actual, expected);
}

#[test]
fn sha256_hex_empty_input() {
    let data: &[u8] = &[];
    let expected = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    let actual = Redactor::sha256_hex(data);
    assert_eq!(actual, expected);
}

#[test]
fn constant_time_eq_equal_slices() {
    let a = b"hello world";
    let b = b"hello world";
    assert!(Redactor::constant_time_eq(a, b));
}

#[test]
fn constant_time_eq_unequal_slices() {
    let a = b"hello world";
    let b = b"hello world!";
    assert!(!Redactor::constant_time_eq(a, b));
}

#[test]
fn constant_time_eq_different_lengths() {
    let a = b"short";
    let b = b"much longer string";
    assert!(!Redactor::constant_time_eq(a, b));
}

#[test]
fn constant_time_eq_empty_slices() {
    let a: &[u8] = &[];
    let b: &[u8] = &[];
    assert!(Redactor::constant_time_eq(a, b));
}
