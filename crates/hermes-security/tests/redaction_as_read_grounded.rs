#![forbid(unsafe_code)]
//! Grounded parity tests for redaction of terminal-reader projections.

use std::time::{Duration, Instant};

use hermes_core::SecretScope;
use hermes_security::{Redactor, has_noise, render_line, strip_codes_as_read, strip_line};

const LINK: &str = "\x1b]8;;http://x.y\x1b\\";
const CODES: &[&str] = &[
    "\x1b[31m",
    "\x1b[0m",
    "\u{9b}0m",
    LINK,
    "\x1b]0;title\x07",
    "\x1bPq\x1b\\",
    "\x1b(B",
    "\x07",
    "\u{200b}",
    "\u{00ad}",
    "\u{2060}",
    "\u{fe0f}",
];

fn header() -> String {
    format!("X-Api-Key: {}", concat!("Q7wE9rT2yU5i", "O8pA3sD6fG1h"))
}

fn token() -> String {
    format!(
        "{}_{}",
        "ghp",
        concat!("Q7wE9rT2yU5iO8pA", "3sD6fG1hJ4kL0zXcVbNm")
    )
}

fn surfaces(input: &str, secrets: Option<&SecretScope>) -> [(&'static str, String); 4] {
    [
        ("text", Redactor::redact_text(input, secrets)),
        ("streaming", Redactor::redact_streaming_text(input, secrets)),
        ("file", Redactor::redact_file_content(input, secrets)),
        ("exact", Redactor::redact_exact_values(input, secrets)),
    ]
}

fn projected(text: &str) -> String {
    text.split('\n')
        .map(render_line)
        .collect::<Vec<_>>()
        .join("\n")
}

fn assert_hidden(shown: &str) {
    let read = projected(shown);
    assert!(
        !read.contains("yU5iO8pA3s") && !read.contains("8pA3sD6fG1"),
        "secret survived in terminal reading: {read:?}"
    );
}

#[test]
fn test_a_code_anywhere_in_a_secret_or_its_name() {
    let header = header();
    let token = token();
    for secret in [header.clone(), token] {
        for &code in CODES {
            for at in 1..secret.len() {
                let input = format!(
                    "first line\n{}{code}{}\nlast line",
                    &secret[..at],
                    &secret[at..]
                );
                for (surface, output) in surfaces(&input, None) {
                    if surface == "exact" || (surface == "file" && secret == header) {
                        continue;
                    }
                    assert_hidden(&output);
                }
            }
        }
    }
}

#[test]
fn test_a_key_block_with_codes_behind_a_name() {
    let body = concat!("yU5iO8pA3sD6fG1h", "yU5iO8pA3sD6fG1h\n").repeat(4);
    for kind in ["RSA PRIVATE KEY", "PGP PRIVATE KEY BLOCK"] {
        let text = format!(
            "password: /ab${{V-----BE\u{200e}GIN {kind}-----\n\n{}\x1b[0m{}-----END {kind}-----\nend",
            &body[..40],
            &body[40..]
        );
        let output = Redactor::redact_text(&text, None);
        assert_hidden(&output);
        assert!(output.contains("[REDACTED]"), "{output:?}");
    }
}

#[test]
fn test_a_secret_that_only_shows_after_overwriting() {
    let header = header();
    for template in [
        "{0}q\x08{1}",
        "{0}q\x08 \x08{1}",
        "{0}q\x1b[1D{1}",
        "{0}q\x1b[{2}G{1}",
        "50% done\r{0}{1}",
    ] {
        for at in 2..header.len() {
            let line = template
                .replace("{0}", &header[..at])
                .replace("{1}", &header[at..])
                .replace("{2}", &(at + 1).to_string());
            let output = Redactor::redact_text(&format!("first line\n{line}\nlast line"), None);
            assert_hidden(&output);
        }
    }
}

#[test]
fn test_raw_redaction_cannot_reveal_prefix_gated_projected_tokens() {
    let github = token();
    let gitlab = concat!("glp", "at-");
    let first = format!("{gitlab}{}", "A".repeat(24));
    let second = format!("{gitlab}{}", "B".repeat(24));
    let attacks = [
        format!("{github} x\x00{first} y\x00{second}"),
        format!("{github}\x00{first}"),
        format!("{github} x\x00{first}"),
        format!("{github}\x00{first} \x00{second}"),
    ];

    for input in attacks {
        for (surface, output) in surfaces(&input, None) {
            if surface == "exact" {
                continue;
            }
            assert!(output.contains("[REDACTED]"), "{surface}: {output:?}");
            let read = projected(&output);
            for secret in [&github, &first, &second] {
                assert!(
                    !output.contains(secret.as_str()) && !read.contains(secret.as_str()),
                    "{surface} leaked a token from {input:?}: {output:?}"
                );
            }
        }
    }
}

#[test]
fn test_text_without_a_secret_keeps_its_codes() {
    let text = format!(
        "\x1b[1mbuild\x1b[0m ok \u{2764}\u{fe0f}\r\n10%\r20%\r\n{LINK}docs\x1b]8;;\x1b\\ a\x08b \x1b[2Kend\x1b]0;open"
    );
    for (surface, output) in surfaces(&text, None) {
        assert_eq!(output, text, "{surface} changed benign codes");
    }

    let link = concat!(
        "\x1b]8;;http://x.y\x1b\\<12+name@users.example.com>",
        "\x1b[0m wrote this"
    );
    assert!(Redactor::redact_text(link, None).ends_with("@users.example.com>\x1b[0m wrote this"));

    let coloured = format!("\x1b[32m{}\x1b[0m\n", header());
    assert!(
        Redactor::redact_text(&coloured, None).starts_with("\x1b[32mX-Api-Key: "),
        "raw redaction lost the colour prefix"
    );
}

#[test]
fn test_strip_codes_preserves_emoji_and_hides_invisible_split_secrets() {
    let heart = "\u{2764}\u{fe0f}";
    let joined = "\u{1f469}\u{200d}\u{1f4bb}";
    let benign = format!("\x1b[35m{heart} {joined}\x1b[0m");
    let output = strip_codes_as_read(&benign, |text| Redactor::redact_text(text, None));
    assert_eq!(output, format!("{heart} {joined}"));

    let secret = token();
    for code in ["\u{200b}", "\u{200d}", "\x1b[31m", "q\x1b[1D"] {
        let input = format!("{}{code}{}", &secret[..12], &secret[12..]);
        let output = strip_codes_as_read(&input, |text| Redactor::redact_text(text, None));
        let read = projected(&output);
        assert!(
            !output.contains(secret.as_str()) && !read.contains(secret.as_str()),
            "split secret survived {code:?}: {output:?}"
        );
        assert!(output.contains("[REDACTED]"), "{code:?}: {output:?}");
    }
}

#[test]
fn test_newly_covered_format_characters_hide_split_secrets() {
    let secret = token();
    let split = 12;
    for code in [
        "\u{0600}",
        "\u{0605}",
        "\u{06dd}",
        "\u{070f}",
        "\u{0890}",
        "\u{0891}",
        "\u{08e2}",
        "\u{fff9}",
        "\u{fffb}",
        "\u{110bd}",
        "\u{110cd}",
        "\u{13430}",
        "\u{1343f}",
        "\u{1bca0}",
        "\u{1bca3}",
        "\u{1d173}",
        "\u{1d17a}",
    ] {
        let input = format!("{}{code}{}", &secret[..split], &secret[split..]);
        assert!(has_noise(&input), "noise not detected for {code:?}");
        assert_eq!(strip_line(&input), secret, "strip_line kept {code:?}");
        let output = Redactor::redact_text(&input, None);
        assert!(
            !output.contains(secret.as_str()),
            "split secret leaked with {code:?}: {output:?}"
        );
        assert!(
            output.contains("[REDACTED]"),
            "split secret not redacted with {code:?}: {output:?}"
        );
    }
}

#[test]
fn test_render_line_erase_fill_pressure_stays_bounded() {
    let stress = format!("{}{}", "a".repeat(1_000), "\x1b[1000X".repeat(1_000));
    let rendered = render_line(&stress);
    assert_eq!(rendered, strip_line(&stress));
    assert_eq!(rendered.len(), 1_000);

    assert_eq!(render_line("abcd\x1b[1G\x1b[2X"), "  cd");
    assert_eq!(render_line("abcd\x1b[3G\x1b[K"), "ab");
    assert_eq!(render_line("abcd\x1b[3G\x1b[0K"), "ab");

    // 153 fills leave only 660 work in `before_k0` (len 2683, work 153660)
    // and 820 in `with_k0` (len 2691, work 153820). Each fill costs 1000, so
    // the trailing `0K` drain of 1000 exceeds 820 and takes the fallback.
    let before_k0 = format!("{}{}", "a".repeat(1_000), "\x1b[1G\x1b[1000X".repeat(153));
    assert_eq!(render_line(&before_k0), " ".repeat(1_000));
    let with_k0 = format!("{before_k0}\x1b[1G\x1b[0K");
    assert_eq!(render_line(&with_k0), strip_line(&with_k0));
    assert_eq!(render_line(&with_k0), "a".repeat(1_000));
}

#[test]
fn test_codes_built_to_be_slow_stay_cheap() {
    for text in [
        "\x1b]".repeat(100_000),
        format!("{}\x07", "\x1bP".repeat(100_000)),
        format!("{}{}", "a".repeat(100_000), "\r\x1b[1P".repeat(30_000)),
    ] {
        let started = Instant::now();
        let _ = Redactor::redact_text(&text, None);
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "hostile terminal input took too long"
        );
    }
}

#[test]
fn test_projection_primitives_and_configured_values() {
    assert_eq!(strip_line("a\x1b[31m\u{200b}b\x07"), "ab");
    assert_eq!(render_line("abq\x08 \x08c"), "abc");
    assert_eq!(render_line("ab\x1b[1Dc"), "ac");

    let value = concat!("scoped-", "opaque-value-731");
    let mut scope = SecretScope::in_memory();
    assert!(scope.set("AS_READ_TEST_SECRET", value).is_ok());
    for (prefix, code, suffix) in [
        (&value[..6], "\x1b[0m", &value[6..]),
        (&value[..6], "\u{200b}", &value[6..]),
        (&value[..6], "q\x1b[1D", &value[6..]),
    ] {
        let input = format!("{prefix}{code}{suffix}");
        for (surface, output) in surfaces(&input, Some(&scope)) {
            assert!(
                !projected(&output).contains(value),
                "configured value survived {surface}: {output:?}"
            );
            assert!(output.contains("[REDACTED]"), "{surface}: {output:?}");
        }
    }

    assert_eq!(render_line("ab\rc"), "cb");
}
