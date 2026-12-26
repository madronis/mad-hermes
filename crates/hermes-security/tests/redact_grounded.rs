#![forbid(unsafe_code)]
//! Integration tests for hermes_security::redact covering redaction, hashing, and constant-time comparison.

use std::fmt::Write as _;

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

#[test]
fn auth_headers_and_secret_scope_values_share_union_spans() {
    let mut scope = hermes_core::SecretScope::in_memory();
    assert!(scope.set("AUTH_TOKEN", "mysecret").is_ok());

    for (scheme, credential) in [
        ("Bearer", "mysecret_tail"),
        ("Basic", "pre_mysecret_trailing1234567890"),
    ] {
        let input = format!("Authorization: {scheme} {credential}");
        let expected = format!("Authorization: {scheme} [REDACTED]");
        assert_eq!(Redactor::redact_text(&input, Some(&scope)), expected);
    }
}

#[test]
fn short_bearer_tokens_require_explicit_authorization_headers() {
    for (input, expected) in [
        (
            "Authorization: Bearer mysecret_tail",
            "Authorization: Bearer [REDACTED]",
        ),
        (
            "Authorization=Bearer abcd",
            "Authorization=Bearer [REDACTED]",
        ),
    ] {
        assert_eq!(Redactor::redact_text(input, None), expected);
    }

    let prose = "bearer shortword";
    assert_eq!(Redactor::redact_text(prose, None), prose);
}

#[test]
fn bearer_headers_and_value_patterns_share_union_spans() {
    let input = "Authorization: Bearer sk-abcdefghijklmnopqrst.trailing1234567890";
    assert_eq!(
        Redactor::redact_text(input, None),
        "Authorization: Bearer [REDACTED]"
    );
}

#[test]
fn file_content_redaction_preserves_normal_source_declarations() {
    let source = concat!(
        "struct Credentials {\n",
        "    secret_key: String,\n",
        "    passphrase: Option<String>,\n",
        "    encryption_key: String,\n",
        "    signing_key: String,\n",
        "    master_key: String,\n",
        "    auth_key: String,\n",
        "    pw: String,\n",
        "}\n",
        "let encryption_key = foo;\n",
    );
    assert_eq!(Redactor::redact_file_content(source, None), source);
    assert_eq!(Redactor.redact_file(source), source);
}

#[test]
fn bearer_headers_consume_punctuated_and_non_ascii_tokens_when_scoped() {
    let mut scope = hermes_core::SecretScope::in_memory();
    assert!(scope.set("AUTH_TOKEN", "mysecret").is_ok());
    for input in [
        "Authorization: Bearer mysecret!tail",
        "Authorization: Bearer mysecret:tail",
        "Authorization: Bearer mysecreté",
    ] {
        assert_eq!(
            Redactor::redact_text(input, Some(&scope)),
            "Authorization: Bearer [REDACTED]",
            "{input}"
        );
    }
}

#[test]
fn quoted_bearer_tokens_keep_only_the_closing_quote() {
    let input = r#"Authorization: Bearer "mysecret_tail""#;
    let expected = r#"Authorization: Bearer "[REDACTED]""#;
    let mut scope = hermes_core::SecretScope::in_memory();
    assert!(scope.set("AUTH_TOKEN", "mysecret").is_ok());
    assert_eq!(Redactor::redact_text(input, None), expected);
    assert_eq!(Redactor::redact_text(input, Some(&scope)), expected);
}

#[test]
fn json_quoted_authorization_keys_redact_bearer_tokens() {
    let input = r#"{"Authorization": "Bearer mysecret_tail"}"#;
    let expected = r#"{"Authorization": "Bearer [REDACTED]"}"#;
    let mut scope = hermes_core::SecretScope::in_memory();
    assert!(scope.set("AUTH_TOKEN", "mysecret").is_ok());
    assert_eq!(Redactor::redact_text(input, None), expected);
    assert_eq!(Redactor::redact_text(input, Some(&scope)), expected);
}

#[test]
fn json_quoted_authorization_keys_redact_basic_credentials() {
    let input = r#"{"Authorization": "Basic dXNlcjpwYXNz"}"#;
    let expected = r#"{"Authorization": "Basic [REDACTED]"}"#;
    assert_eq!(Redactor::redact_text(input, None), expected);
}

#[test]
fn underscore_and_hyphen_prefixed_authorization_headers_redact_tokens() {
    for (input, expected) in [
        (
            "X_Authorization: Bearer abcd",
            "X_Authorization: Bearer [REDACTED]",
        ),
        (
            "Proxy-Authorization: Bearer abcd",
            "Proxy-Authorization: Bearer [REDACTED]",
        ),
    ] {
        assert_eq!(Redactor::redact_text(input, None), expected, "{input}");
    }
}

#[test]
fn standalone_bearer_values_with_scoped_prefix_leave_no_suffix() {
    let mut scope = hermes_core::SecretScope::in_memory();
    assert!(scope.set("GATEWAY_TOKEN", "mysecret").is_ok());
    for (input, expected) in [
        ("Bearer mysecret_tail", "Bearer [REDACTED]"),
        ("Bearer mysecret!tail", "Bearer [REDACTED]"),
        ("Bearer mysecreté", "Bearer [REDACTED]"),
        ("Bearer \"mysecret_tail\"", "Bearer \"[REDACTED]\""),
    ] {
        assert_eq!(
            Redactor::redact_text(input, Some(&scope)),
            expected,
            "{input}"
        );
        assert_eq!(
            Redactor::redact_file_content(input, Some(&scope)),
            expected,
            "{input}"
        );
    }
}

#[test]
fn unscoped_short_bearer_prose_stays_unchanged() {
    let input = "bearer shortword";
    assert_eq!(Redactor::redact_text(input, None), input);
}

#[test]
fn unterminated_triple_quotes_with_leading_blank_line_fail_closed() {
    let input = "password = \"\"\"\n\nSUPERSECRET\n\nnext=ok";
    let expected = "password = [REDACTED]\n\nnext=ok";
    assert_eq!(Redactor::redact_text(input, None), expected);
}

#[test]
fn unterminated_triple_quote_inline_content_terminates_at_first_blank_line() {
    let cases = [
        (
            "password = \"\"\"SUPERSECRET\n\nnext=ok",
            "password = [REDACTED]\n\nnext=ok",
        ),
        (
            "password = \"\"\"\n\nSUPERSECRET\n\nnext=ok",
            "password = [REDACTED]\n\nnext=ok",
        ),
        (
            "password = \"\"\"\nSUPERSECRET\n\nnext=ok",
            "password = [REDACTED]\n\nnext=ok",
        ),
    ];

    for (input, expected) in cases {
        assert_eq!(Redactor::redact_text(input, None), expected, "{input:?}");
    }
}

#[test]
fn unterminated_newline_quote_before_quoted_source_literal_redacts_only_the_opener() {
    let input = "password = \"\nlet tenant = \"visible\";\nlet token = 42;";
    let expected = "password = [REDACTED]\nlet tenant = \"visible\";\nlet token = 42;";
    assert_eq!(Redactor::redact_text(input, None), expected);
}

#[test]
fn newline_quoted_values_with_statement_shaped_secrets_still_redact() {
    let cases = [
        (
            "password = \"\nabc=SUPERSECRET\";",
            "password = [REDACTED];",
        ),
        (
            "password = \"\nlet key=SUPERSECRET\";",
            "password = [REDACTED];",
        ),
        ("password = \"\nabc=SUPERSECRET;", "password = [REDACTED]"),
    ];

    for (input, expected) in cases {
        assert_eq!(Redactor::redact_text(input, None), expected, "{input:?}");
    }
}

#[test]
fn newline_quoted_secret_values_still_redact_completely() {
    let cases = [
        (
            "password = \"\nsuper_secret_password\"",
            "password = [REDACTED]",
        ),
        (
            "{\"password\": \"\nsuper_secret_password\"}",
            "{\"password\": \"[REDACTED]\"}",
        ),
    ];

    for (input, expected) in cases {
        assert_eq!(Redactor::redact_text(input, None), expected, "{input:?}");
    }
}

#[test]
fn bearer_tokens_stop_at_ampersand_and_preserve_query_pairs() {
    let cases = [
        (
            "Authorization=Bearer abcd&tenant=visible",
            "Authorization=Bearer [REDACTED]&tenant=visible",
        ),
        (
            "Authorization=Basic abcd&tenant=visible",
            "Authorization=Basic [REDACTED]&tenant=visible",
        ),
    ];

    for (input, expected) in cases {
        assert_eq!(Redactor::redact_text(input, None), expected, "{input}");
        assert_eq!(Redactor::redact_file_content(input, None), expected);
    }
}

#[test]
fn explicit_authorization_bearer_redacts_short_tokens_and_bare_prose_survives() {
    let cases = [
        (
            "Authorization: Bearer abc",
            "Authorization: Bearer [REDACTED]",
        ),
        (
            "Authorization=Bearer abc",
            "Authorization=Bearer [REDACTED]",
        ),
    ];

    for (input, expected) in cases {
        assert_eq!(Redactor::redact_text(input, None), expected, "{input}");
    }

    let prose = "bearer shortword";
    assert_eq!(Redactor::redact_text(prose, None), prose);
}

#[test]
fn repeated_scoped_secrets_and_bearer_tokens_redact_exactly() {
    let mut scope = hermes_core::SecretScope::in_memory();
    assert!(scope.set("GATEWAY_TOKEN", "mysecret").is_ok());
    let mut input = String::new();
    let mut expected = String::new();
    for index in 0..300 {
        let _ = write!(
            input,
            "Bearer clean_token_{index} plain mysecret tail\nBearer mysecret_tail_{index} end\n"
        );
        let _ = write!(
            expected,
            "Bearer clean_token_{index} plain [REDACTED] tail\nBearer [REDACTED] end\n"
        );
    }
    assert_eq!(Redactor::redact_text(&input, Some(&scope)), expected);
    assert_eq!(
        Redactor::redact_file_content(&input, Some(&scope)),
        expected
    );
}

#[test]
fn quoted_assignments_redact_content_that_continues_after_the_first_line() {
    let cases = [
        (
            "password = \"first_secret\nsecond_secret\"\nnext=ok",
            "password = [REDACTED]\nnext=ok",
        ),
        (
            "{\"token\": \"first_secret\nsecond_secret\"}\nnext=ok",
            "{\"token\": \"[REDACTED]\"}\nnext=ok",
        ),
        (
            "token = 'first_secret\nsecond_secret'",
            "token = [REDACTED]",
        ),
        (
            "password: \"first_secret\r\nsecond_secret\"\r\nnext=ok",
            "password: \"[REDACTED]\"\r\nnext=ok",
        ),
        (
            "password = \"first_secret\nsecond_secret",
            "password = [REDACTED]",
        ),
    ];

    for (input, expected) in cases {
        assert_eq!(Redactor::redact_text(input, None), expected, "{input:?}");
    }
}

#[test]
fn three_line_quoted_assignments_redact_every_physical_line() {
    let cases = [
        (
            "password = \"alpha_secret\nbravo_secret\ncharlie_secret\"\nnext=ok",
            "password = [REDACTED]\nnext=ok",
        ),
        (
            "password: \"alpha_secret\r\nbravo_secret\r\ncharlie_secret\"\r\nnext=ok",
            "password: \"[REDACTED]\"\r\nnext=ok",
        ),
        (
            "{\"token\": \"alpha_secret\nbravo_secret\ncharlie_secret\"}\nnext=ok",
            "{\"token\": \"[REDACTED]\"}\nnext=ok",
        ),
        (
            "token = 'alpha_secret\nbravo_secret\ncharlie_secret'",
            "token = [REDACTED]",
        ),
        (
            "password = \"alpha_secret\nbravo_secret\ncharlie_secret",
            "password = [REDACTED]",
        ),
        (
            "password = \"alpha_secret\nbravo_\\\"quoted\\\"_secret\ncharlie_secret\"\nnext=ok",
            "password = [REDACTED]\nnext=ok",
        ),
        (
            "password = 'alpha_secret\nbravo_\\'_secret\ncharlie_secret'\nnext=ok",
            "password = [REDACTED]\nnext=ok",
        ),
    ];

    for (input, expected) in cases {
        let redacted = Redactor::redact_text(input, None);
        assert_eq!(redacted, expected, "{input:?}");
        assert!(
            !redacted.contains("alpha_secret"),
            "line one leaked: {redacted:?}"
        );
        assert!(
            !redacted.contains("bravo_secret"),
            "line two leaked: {redacted:?}"
        );
        assert!(
            !redacted.contains("charlie_secret"),
            "line three leaked: {redacted:?}"
        );
    }
}
