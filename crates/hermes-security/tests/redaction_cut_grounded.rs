#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Grounded offset sweeps for secrets and masks at retained-output cuts.

use hermes_security::redact::{
    CutSide, Redactor, clean_cut, join_cut, redact_cut_prefix, redact_cut_suffix, seal,
};
use hermes_security::strip_terminal_escapes;

fn github_token() -> String {
    format!("ghp_{}", "Q7wE9rT2yU5iO8pA3sD6fG1hJ4kL0zXcVbNm")
}

fn openai_token() -> String {
    format!("sk-{}", "syntheticValue731Q7wE9rT2yU5iO8pA3sD6f")
}

fn opaque_token() -> String {
    format!("syn{}_{}", "theticOpaque", "SessionValue431Q7wE9rT2yU5")
}

fn pem_token() -> String {
    format!("Q7wE{}", "9rT2yU5iO8pA3sD6fG1hJ4kL0zXcVbNm")
}

fn cases() -> Vec<(String, String)> {
    let github = github_token();
    let openai = openai_token();
    let opaque = opaque_token();
    let pem = pem_token();
    let auth = format!("Q7wE{}", "9rT2yU5iO8pA3sD6fG1hJ4kL0zXcVbNm");
    vec![
        (format!("prefix {github} suffix"), github.clone()),
        (format!("prefix {openai} suffix"), openai),
        (format!("Authorization: Bearer {auth}"), auth.clone()),
        (format!("Authorization: Basic {auth}"), auth),
        (format!("token={opaque}"), opaque.clone()),
        (format!("api_key={opaque}"), opaque.clone()),
        (
            format!("Cookie: preferences=dark; sid={opaque}; token={github}"),
            opaque.clone(),
        ),
        (
            format!("Set-Cookie: preferences=dark; sid={opaque}; token={github}; Path=/"),
            opaque,
        ),
        (
            format!(
                concat!(
                    "before\n-----BEGIN ",
                    "RSA PRIVATE KEY-----\n{}\n{}\n",
                    "-----END RSA PRIVATE KEY-----\nafter"
                ),
                "Q7wE".repeat(24),
                pem
            ),
            pem_token(),
        ),
    ]
}

fn assert_safe(output: &str, secrets: &[String]) {
    let without_masks = output.replace("[REDACTED]", "");
    assert!(
        !without_masks.contains("[REDACTED"),
        "partial mask prefix survived: {output:?}"
    );
    assert!(
        !without_masks.contains("REDACTED]"),
        "partial mask suffix survived: {output:?}"
    );
    let plain = strip_terminal_escapes(&without_masks);
    for secret in secrets {
        for start in 0..=secret.len().saturating_sub(4) {
            let fragment = &secret[start..start + 4];
            assert!(
                !plain.contains(fragment),
                "secret fragment {fragment:?} at byte {start} survived: {plain:?}"
            );
        }
    }
}

fn hide(text: &str) -> String {
    Redactor::redact_text(text, None)
}

fn hide_ansi(text: &str) -> String {
    hide(&strip_terminal_escapes(text))
}

fn exercise_cuts(text: &str, secret: &str, at: usize, hider: impl Fn(&str) -> String + Copy) {
    let mut secrets = vec![secret.to_owned()];
    let github = github_token();
    if secret != github && text.contains(&github) {
        secrets.push(github);
    }
    let prefix = redact_cut_prefix(text, at, hider);
    assert_safe(&prefix, &secrets);
    let suffix = redact_cut_suffix(text, text.len().saturating_sub(at), hider);
    assert_safe(&suffix, &secrets);

    let raw_head = text.get(..at).unwrap_or_default();
    let raw_tail = text.get(at..).unwrap_or_default();
    let head = seal("", raw_head, raw_tail, hider);
    let tail = seal(raw_head, raw_tail, "", hider);
    assert_safe(&hider(&head), &secrets);
    assert_safe(&hider(&tail), &secrets);
    let joined = join_cut(&head, "\n... [truncated] ...\n", &tail, true, hider);
    assert_safe(&joined, &secrets);
}

#[test]
fn every_byte_around_head_tail_and_middle_cuts_leaves_no_secret_fragment() {
    for (text, secret) in cases() {
        let Some(secret_start) = text.find(&secret) else {
            panic!("test secret is absent from its generated case");
        };
        let start = secret_start.saturating_sub(2);
        let end = secret_start
            .saturating_add(secret.len())
            .saturating_add(2)
            .min(text.len());
        for at in start..=end {
            if text.is_char_boundary(at) {
                exercise_cuts(&text, &secret, at, hide);
            }
        }
    }
}

#[test]
fn ansi_interleaved_tokens_are_sealed_at_every_byte_cut() {
    let token = github_token();
    let mut interleaved = String::new();
    for character in token.chars() {
        interleaved.push_str("\u{1b}[31m");
        interleaved.push(character);
    }
    interleaved.push_str("\u{1b}[0m");
    let text = format!("prefix {interleaved} suffix");
    let start = text.find("prefix").unwrap_or(0) + "prefix ".len();
    let end = start + interleaved.len();
    for at in start..=end {
        exercise_cuts(&text, &token, at, hide_ansi);
    }
}

#[test]
fn cookie_name_more_than_eight_kib_before_the_value_stays_in_context() {
    let secret = opaque_token();
    for filler in [12_000_usize, 60_000] {
        let text = format!(
            "start\nCookie: preferences={}; sid={secret}; token={}",
            "Q7wE".repeat(filler / 4),
            github_token()
        );
        let secret_start = text.find(&secret).unwrap_or(0);
        for at in secret_start.saturating_sub(2)..=secret_start + secret.len() + 2 {
            exercise_cuts(&text, &secret, at, hide);
        }
    }
}

#[test]
fn set_cookie_valueless_attributes_do_not_expose_later_pairs() {
    let secret = opaque_token();
    let text = format!("Set-Cookie: Path=/; Secure; HttpOnly; sid={secret}");
    let redacted = hide(&text);
    assert_eq!(redacted, "Set-Cookie: [REDACTED]");
    assert_safe(&redacted, &[secret]);
}

#[test]
fn json_array_brackets_survive_a_secret_aware_cut_join() {
    let head = r#"{"items": ["#;
    let tail = "]}";
    let joined = join_cut(head, "\n... [truncated] ...\n", tail, true, str::to_owned);
    assert_eq!(joined, "{\"items\": [\n... [truncated] ...\n]}");
}

#[test]
fn non_secret_cuts_and_utf8_boundaries_stay_exact() {
    let text = format!("{} status=ok {}", "naïve café ".repeat(300), "done");
    for at in 0..=text.len() {
        let expected = text.floor_char_boundary(at);
        assert_eq!(clean_cut(&text, at, CutSide::Head, hide), expected);
        assert!(text.get(..expected).is_some());
    }
    let key_body = format!("Q7wE{}\n", "9rT2yU5iO8pA3sD6fG1hJ4kL0zXcVbNm");
    let key = format!(
        concat!(
            "a line\n-----BEGIN ",
            "RSA PRIVATE KEY-----\n{}\n",
            "-----END RSA PRIVATE KEY-----\nb line\n"
        ),
        key_body.repeat(90)
    );
    for at in (40..key.len() - 40).step_by(211) {
        let head = redact_cut_prefix(&key, at, hide);
        let tail = redact_cut_suffix(&key, key.len() - at, hide);
        assert_safe(&head, &["Q7wE9rT2".to_owned()]);
        assert_safe(&tail, &["Q7wE9rT2".to_owned()]);
    }
}

#[test]
fn existing_masks_are_never_split_by_a_second_cut() {
    let text = format!("before {} after", "x".repeat(2_000)).replace("xxxx", "[REDACTED]");
    for at in 0..=text.len() {
        let head = redact_cut_prefix(&text, at, str::to_owned);
        let tail = redact_cut_suffix(&text, text.len() - at, str::to_owned);
        assert_safe(&head, &[]);
        assert_safe(&tail, &[]);
    }
}
