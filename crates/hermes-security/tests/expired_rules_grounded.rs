#![forbid(unsafe_code)]
//! Deterministic integration tests for synthetic rule pattern validation.

use hermes_security::expired_rules::{RuleValidationError, validate_rule_pattern};

#[test]
fn accepts_trimmed_exact_text_and_globs() {
    let valid_rules = [
        "  git status --short  ",
        "\tcargo test --package *\n",
        "   printf literal text   ",
    ];

    for rule in valid_rules {
        assert_eq!(validate_rule_pattern(rule), Ok(()), "rule: {rule:?}");
    }
}

#[test]
fn rejects_empty_and_whitespace_only_rules() {
    for rule in ["", " ", "\t\r\n"] {
        assert_eq!(
            validate_rule_pattern(rule),
            Err(RuleValidationError::Empty),
            "rule: {rule:?}"
        );
    }
}

#[test]
fn accepts_rule_at_the_bound_and_rejects_longer_ones() {
    assert_eq!(validate_rule_pattern(&"a".repeat(256)), Ok(()));
    for length in [257, 4096] {
        let rule = "a".repeat(length);
        assert_eq!(
            validate_rule_pattern(&rule),
            Err(RuleValidationError::TooLong),
            "rule length {length}"
        );
    }
}

#[test]
fn rejects_control_characters() {
    for rule in ["tool\u{0007}argument", "tool\u{0000}argument"] {
        assert_eq!(
            validate_rule_pattern(rule),
            Err(RuleValidationError::ControlCharacter),
            "rule: {rule:?}"
        );
    }
}

#[test]
fn rejects_invisible_characters() {
    let rule = "tool\u{200b}argument";

    assert_eq!(
        validate_rule_pattern(rule),
        Err(RuleValidationError::InvisibleCharacter)
    );
}

#[test]
fn rejects_unsafe_shell_syntax() {
    let rule = "first-tool;second-tool";

    assert_eq!(
        validate_rule_pattern(rule),
        Err(RuleValidationError::UnsafeSyntax)
    );
}

#[test]
fn rejects_unrestricted_wildcard_even_with_padding() {
    for rule in ["*", "  *  ", "\t*\n"] {
        assert_eq!(
            validate_rule_pattern(rule),
            Err(RuleValidationError::UnrestrictedWildcard),
            "rule: {rule:?}"
        );
    }
}
