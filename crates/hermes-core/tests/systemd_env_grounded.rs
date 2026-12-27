#![forbid(unsafe_code)]
//! Grounded integration tests for systemd manager environment decoding.

use std::collections::BTreeMap;

use hermes_core::{
    MAX_SYSTEMD_ENV_BYTES, MAX_SYSTEMD_ENV_ENTRIES, apply_systemd_unset_environment,
    parse_systemd_manager_environment,
};

fn parsed(raw: &str) -> BTreeMap<String, String> {
    match parse_systemd_manager_environment(raw) {
        Ok(env) => env,
        Err(error) => panic!("unexpected parse failure: {error}"),
    }
}

fn applied(env: &mut BTreeMap<String, String>, raw: &str) {
    if let Err(error) = apply_systemd_unset_environment(env, raw) {
        panic!("unexpected unset failure: {error}");
    }
}

#[test]
fn parses_lf_entries_duplicate_keys_and_empty_input() {
    let env = parsed("Z=last\nA=one\r\nZ=final\nWITH_EQUALS=a=b\n\n");
    assert_eq!(env.len(), 3);
    assert_eq!(env.get("A").map(String::as_str), Some("one\r"));
    assert_eq!(env.get("Z").map(String::as_str), Some("final"));
    assert_eq!(env.get("WITH_EQUALS").map(String::as_str), Some("a=b"));
    assert!(parsed("").is_empty());
    assert!(parsed("\n\n").is_empty());
}

#[test]
fn decodes_complete_posix_dollar_quoted_escapes() {
    let env = parsed("ESC=$'a\\n\\t\\r\\a\\b\\f\\v\\\\\\'\\101\\077'\nPLAIN=text");
    assert_eq!(
        env.get("ESC").map(String::as_str),
        Some("a\n\t\r\u{7}\u{8}\u{c}\u{b}\\'A?")
    );
    assert_eq!(env.get("PLAIN").map(String::as_str), Some("text"));
    assert_eq!(
        parsed("EMPTY=$''").get("EMPTY").map(String::as_str),
        Some("")
    );
}

#[test]
fn rejects_malformed_manager_environment_values() {
    let cases = [
        "NO_EQUALS",
        "=value",
        "KEY=plain\\value",
        "KEY=plain'value",
        "KEY=$'unterminated",
        "KEY=$'ok'junk",
        "KEY=$'bad\\q'",
        "KEY=$'bad\\12'",
        "KEY=$'\\377'",
    ];
    for raw in cases {
        let Err(error) = parse_systemd_manager_environment(raw) else {
            panic!("malformed input was accepted: {raw}");
        };
        assert_ne!(error.to_string(), "");
    }
}

#[test]
fn applies_conditional_unset_and_posix_tokenization() {
    let mut env = BTreeMap::from([
        ("DROP".to_owned(), "x".to_owned()),
        ("KEEP".to_owned(), "right".to_owned()),
        ("MATCH".to_owned(), "yes".to_owned()),
        ("STALE".to_owned(), "actual".to_owned()),
        ("SPACED KEY".to_owned(), "v".to_owned()),
        ("ESCAPED KEY".to_owned(), "v".to_owned()),
        ("QUOTED\"KEY".to_owned(), "v".to_owned()),
    ]);
    applied(
        &mut env,
        "DROP KEEP=wrong MATCH=yes STALE=other 'SPACED KEY' ESCAPED\\ KEY \"QUOTED\\\"KEY\"",
    );
    assert_eq!(env.len(), 2);
    assert_eq!(env.get("KEEP").map(String::as_str), Some("right"));
    assert_eq!(env.get("STALE").map(String::as_str), Some("actual"));
    applied(&mut env, " \t\r\n");
    assert_eq!(env.len(), 2);
}

#[test]
fn rejects_unterminated_unset_quotes_and_bare_backslashes() {
    let original = BTreeMap::from([("KEY".to_owned(), "value".to_owned())]);
    for raw in ["'unterminated", "\"unterminated", "KEY\\"] {
        let mut env = original.clone();
        assert!(apply_systemd_unset_environment(&mut env, raw).is_err());
        assert_eq!(env, original);
    }
}

#[test]
fn enforces_byte_and_entry_limits_for_both_properties() {
    let oversized = "x".repeat(MAX_SYSTEMD_ENV_BYTES + 1);
    assert!(parse_systemd_manager_environment(&oversized).is_err());
    let mut env = BTreeMap::new();
    assert!(apply_systemd_unset_environment(&mut env, &oversized).is_err());

    let too_many_entries = "K=v\n".repeat(MAX_SYSTEMD_ENV_ENTRIES + 1);
    assert!(parse_systemd_manager_environment(&too_many_entries).is_err());
    let too_many_items = "K ".repeat(MAX_SYSTEMD_ENV_ENTRIES + 1);
    assert!(apply_systemd_unset_environment(&mut env, &too_many_items).is_err());
}
