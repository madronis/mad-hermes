#![forbid(unsafe_code)]
//! Grounded integration tests for environment key safety in hermes-security.

use hermes_security::{is_dangerous_env_key, validate_env_entry, validate_env_key};

#[test]
fn dangerous_exact_members_are_detected_in_mixed_case() {
    assert!(is_dangerous_env_key("PATH"));
    assert!(is_dangerous_env_key("path"));
    assert!(is_dangerous_env_key("Path"));
    assert!(is_dangerous_env_key("HOME"));
    assert!(is_dangerous_env_key("home"));
    assert!(is_dangerous_env_key("HoMe"));
    assert!(is_dangerous_env_key("IFS"));
    assert!(is_dangerous_env_key("ifs"));
    assert!(is_dangerous_env_key("Ifs"));
}

#[test]
fn dangerous_prefixes_are_detected() {
    assert!(is_dangerous_env_key("LD_PRELOAD"));
    assert!(is_dangerous_env_key("ld_preload"));
    assert!(is_dangerous_env_key("DYLD_INSERT_LIBRARIES"));
    assert!(is_dangerous_env_key("BASH_FUNC_evil%%"));
}

#[test]
fn benign_keys_are_not_dangerous() {
    assert!(!is_dangerous_env_key("FOO"));
    assert!(!is_dangerous_env_key("foo_bar"));
    assert!(!is_dangerous_env_key("MY_APP_CONFIG"));
    assert!(!is_dangerous_env_key(""));
    assert!(!is_dangerous_env_key("PATHX"));
    assert!(!is_dangerous_env_key("XPATH"));
}

#[test]
fn validate_env_key_accepts_ordinary_keys() {
    assert!(validate_env_key("FOO").is_ok());
    assert!(validate_env_key("foo_bar").is_ok());
    assert!(validate_env_key("A1_B2").is_ok());
    assert!(validate_env_key("MY_APP_CONFIG").is_ok());
}

#[test]
fn validate_env_key_rejects_malformed_keys() {
    assert!(validate_env_key("").is_err());
    assert!(validate_env_key("FOO\0").is_err());
    assert!(validate_env_key("FOO=").is_err());
    assert!(validate_env_key("FO\nO").is_err());
    assert!(validate_env_key("FO O").is_err());
    assert!(validate_env_key("\tFOO").is_err());
    assert!(validate_env_key("FOO\r").is_err());
}

#[test]
fn validate_env_entry_accepts_ordinary_pairs() {
    assert!(validate_env_entry("FOO", "bar").is_ok());
    assert!(validate_env_entry("foo_bar", "baz qux").is_ok());
    assert!(validate_env_entry("MY_APP_CONFIG", "").is_ok());
}

#[test]
fn validate_env_entry_propagates_key_errors_and_rejects_nul_values() {
    assert!(validate_env_entry("", "x").is_err());
    assert!(validate_env_entry("FOO=", "x").is_err());
    assert!(validate_env_entry("FO O", "x").is_err());
    assert!(validate_env_entry("FOO", "ba\0r").is_err());
    assert!(validate_env_entry("FOO", "\0").is_err());
    assert!(validate_env_entry("FOO", "bar").is_ok());
}
