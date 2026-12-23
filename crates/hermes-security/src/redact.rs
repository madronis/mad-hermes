//! Secret redaction for model-visible text, log scrubbing, and digest helpers.
//!
//! [`Redactor`] layers two defenses: known secret *values* held in a profile-scoped
//! [`hermes_core::SecretScope`] are substituted first, then a table of well-known
//! credential *shapes* (OpenAI and Google keys, GitHub tokens, AWS access keys,
//! Slack tokens, bearer and Basic headers, PEM and PGP private key blocks, and
//! generic `password =`-style assignments) is applied so leaked material never
//! reaches transcripts or logs.

use std::io::Write;
use std::sync::LazyLock;

use hermes_core::SecretScope;
use hmac::{Hmac, Mac};
use regex::Regex;
use sha2::{Digest, Sha256};

/// Placeholder substituted for every redacted secret.
const REDACTED: &str = "[REDACTED]";

/// HMAC-SHA256 type used for the double-HMAC equality comparison.
type HmacSha256 = Hmac<Sha256>;

/// Domain-separation key for the double-HMAC equality comparison.
const CONSTANT_TIME_EQ_KEY: &[u8] = b"hermes-redactor-constant-time-eq-v1";

/// Well-known credential shapes replaced verbatim with `[REDACTED]`.
const VALUE_PATTERN_SPECS: &[&str] = &[
    // OpenAI-style API keys.
    r"sk-[A-Za-z0-9_-]{16,}",
    // Google API keys.
    r"AIzaSy[A-Za-z0-9_-]{20,}",
    // GitHub classic and server tokens (`ghp_`, `gho_`, `ghu_`, `ghs_`, `ghr_`).
    r"gh[pousr]_[A-Za-z0-9]{20,}",
    // GitHub fine-grained personal access tokens.
    r"github_pat_[A-Za-z0-9_]{20,}",
    // AWS access key IDs.
    r"AKIA[0-9A-Z]{16}",
    // Slack browser session cookies with raw or URL-encoded bodies, including
    // a URL-encoded hyphen (`xoxd%2D` / `xoxd%2d`).
    r"xoxd(?:-|%2[dD])[A-Za-z0-9%+/=_-]{10,}",
    // Slack rotating user and bot tokens, including the `xoxe.` prefix.
    r"xoxe\.xox[bp]-[A-Za-z0-9-]{10,}",
    // Slack bot/user/app/refresh/session tokens, including client and rotation forms.
    r"xox[a-eprs]-[A-Za-z0-9-]{10,}",
    // PEM and PGP private key blocks (RSA / EC / DSA / OPENSSH / ENCRYPTED / PGP).
    r"-----BEGIN[ A-Z0-9]+PRIVATE KEY(?: BLOCK)?-----[\s\S]*?-----END[ A-Z0-9]+PRIVATE KEY(?: BLOCK)?-----",
    // Stripe live secret and restricted API keys.
    r"\b[sr]k_live_[A-Za-z0-9]{20,}\b",
    // Telegram bot tokens.
    r"\b\d{8,12}:AA[A-Za-z0-9_-]{33}",
    // JSON Web Tokens with three base64url segments.
    r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}",
    // GitLab personal access tokens.
    r"\bglpat-[A-Za-z0-9_-]{20,}",
    // npm automation and publish tokens.
    r"\bnpm_[A-Za-z0-9]{36,}\b",
    // Hugging Face user access tokens.
    r"\bhf_[A-Za-z0-9]{20,}\b",
];

/// Bearer authorization headers; keeps the scheme, redacts the token.
const BEARER_SPEC: &str = r"(?i)(\bbearer\s+)[a-z0-9._~+/=-]{16,}";

/// HTTP Basic authorization headers; keeps the header and scheme, redacts the token.
const BASIC_AUTH_SPEC: &str = r"(?i)(\bauthorization\s*:\s*basic\s+)[A-Za-z0-9+/=._~-]{4,}";

/// Assignment keys accepted by the redaction grammar. This is the single source
/// of truth used to build both the grammar and its fast prefilter.
const ASSIGNMENT_KEYWORDS: &[&str] = &[
    "aws_secret_access_key",
    "private_key",
    "private-key",
    "access_key",
    "access-key",
    "api_key",
    "api-key",
    "password",
    "passwd",
    "secret",
    "token",
    "credential",
    "cookie",
];

/// Broader necessary substrings for secret-bearing assignment grammars. Ordinary
/// progress output skips the assignment scan only when none of these occurs.
const ASSIGNMENT_GATE_WORDS: &[&str] = &[
    "cookie",
    "key",
    "token",
    "secret",
    "pass",
    "pw",
    "credential",
    "auth",
];

/// Whether the assignment grammar could match anywhere in `input`.
///
/// Non-ASCII input always takes the full regex path because Unicode case folding
/// is not equivalent to ASCII lowercasing. Every literal grammar keyword is covered
/// by [`ASSIGNMENT_GATE_WORDS`], a relationship pinned by an invariant test.
fn may_have_assignment_key(input: &str) -> bool {
    if !input.is_ascii() {
        return true;
    }
    let lowercase = input.to_ascii_lowercase();
    ASSIGNMENT_GATE_WORDS
        .iter()
        .any(|word| lowercase.contains(word))
}

/// Compiled credential-shape patterns.
///
/// Patterns are compile-time constants; a spec that somehow failed to compile would be
/// silently skipped here, which the `redaction_patterns_all_compile` unit test asserts
/// never happens.
static VALUE_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    VALUE_PATTERN_SPECS
        .iter()
        .filter_map(|spec| Regex::new(spec).ok())
        .collect()
});

/// Compiled generic assignment pattern, derived from [`ASSIGNMENT_KEYWORDS`].
///
/// Matches shell/YAML-style (`password: hunter2`, `api_key = "value"`) and
/// JSON-quoted forms (`{"password": "secret123"}`). Quoted values may contain
/// spaces and escaped quote characters, and an escaped character never crosses a
/// `\r`/`\n` boundary; unquoted values stop at structural delimiters so trailing
/// separators are preserved. Unquoted values are only redacted when they span at
/// least six characters, so short non-secret words (`TOKEN=short`, `token=none`,
/// `password=true`) survive, or when they contain a literal `[REDACTED]` placeholder
/// so a value already replaced by a shape pattern collapses completely and leaves no
/// suffix behind, even a short one. Captures preserve the key and separator while
/// replacing the complete value.
static ASSIGNMENT_PATTERN: LazyLock<Option<Regex>> = LazyLock::new(|| {
    let spec = format!(
        r#"(?i)({})(\s*['"]?\s*[:=]\s*)(?:"(?:\\[^\r\n]|[^"\\\r\n])*\\?"?|'(?:\\[^\r\n]|[^'\\\r\n])*\\?'?|(?:[^\s'",&,}}\];)]*\[REDACTED\][^\s'",&,}}\];)]*|[^\s'",&,}}\];)]{{6,}}))"#,
        ASSIGNMENT_KEYWORDS.join("|")
    );
    Regex::new(&spec).ok()
});

/// Compiled bearer-header pattern.
static BEARER_PATTERN: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(BEARER_SPEC).ok());

/// Compiled HTTP Basic-header pattern.
static BASIC_AUTH_PATTERN: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(BASIC_AUTH_SPEC).ok());

/// Secret redaction and digest utilities.
///
/// The type is a stateless namespace: every operation is an associated function so the
/// redaction table is compiled exactly once per process.
#[derive(Debug, Clone, Copy)]
pub struct Redactor;

impl Redactor {
    /// Redact every secret found in `input`.
    ///
    /// Secret values held in `secrets` (see [`SecretScope::redact`]) are substituted
    /// first, longest match first, followed by the built-in credential-shape patterns
    /// and finally generic credential-key assignments.
    pub fn redact_text(input: &str, secrets: Option<&SecretScope>) -> String {
        let mut output = Redactor::redact_structured(input, secrets);
        if (input.contains('=') || input.contains(':'))
            && may_have_assignment_key(&output)
            && let Some(pattern) = ASSIGNMENT_PATTERN.as_ref()
        {
            output = pattern
                .replace_all(&output, |captures: &regex::Captures<'_>| {
                    let value_start = captures[1].len() + captures[2].len();
                    let value = &captures[0][value_start..];
                    if value == REDACTED {
                        captures[0].to_owned()
                    } else if captures[2].contains(':')
                        && value.starts_with('"')
                        && value.ends_with('"')
                    {
                        format!("{}{}\"{REDACTED}\"", &captures[1], &captures[2])
                    } else {
                        format!("{}{}{REDACTED}", &captures[1], &captures[2])
                    }
                })
                .into_owned();
        }
        output
    }

    /// Redact file content without applying generic assignment heuristics.
    ///
    /// Only configured secret values, exact structured credential formats, bearer
    /// tokens, and Basic authorization headers are replaced. Source code such as
    /// `password: String` or `token = foo` is preserved byte-for-byte so reading a
    /// file can never corrupt identifiers into `[REDACTED]`.
    pub fn redact_file_content(input: &str, secrets: Option<&SecretScope>) -> String {
        Redactor::redact_structured(input, secrets)
    }

    /// Redact file content for callers holding a [`Redactor`] value.
    #[allow(clippy::unused_self)]
    pub fn redact_file(&self, input: &str) -> String {
        Self::redact_file_content(input, None)
    }

    /// Apply configured values, structured credential shapes, and auth headers.
    fn redact_structured(input: &str, secrets: Option<&SecretScope>) -> String {
        let mut output = match secrets {
            Some(scope) => scope.redact(input),
            None => input.to_owned(),
        };
        for pattern in VALUE_PATTERNS.iter() {
            output = pattern.replace_all(&output, REDACTED).into_owned();
        }
        if let Some(pattern) = BEARER_PATTERN.as_ref() {
            output = pattern
                .replace_all(&output, format!("${{1}}{REDACTED}"))
                .into_owned();
        }
        if let Some(pattern) = BASIC_AUTH_PATTERN.as_ref() {
            output = pattern
                .replace_all(&output, format!("${{1}}{REDACTED}"))
                .into_owned();
        }
        output
    }

    /// Compute the SHA-256 digest of `data` as a lowercase hex string.
    pub fn sha256_hex(data: &[u8]) -> String {
        hex::encode(Sha256::digest(data))
    }

    /// Compare two byte strings with a double-HMAC construction.
    ///
    /// Both inputs are hashed under a fixed domain key and the tags are compared with
    /// [`Mac::verify_slice`], whose tag comparison is constant time. The HMAC input
    /// commits to the full byte length as well as the contents, so a length mismatch
    /// never takes a separate early-return path.
    pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
        let Ok(mut first_mac) = HmacSha256::new_from_slice(CONSTANT_TIME_EQ_KEY) else {
            return false;
        };
        first_mac.update(a);
        let tag = first_mac.finalize().into_bytes();

        let Ok(mut second_mac) = HmacSha256::new_from_slice(CONSTANT_TIME_EQ_KEY) else {
            return false;
        };
        second_mac.update(b);
        second_mac.verify_slice(tag.as_slice()).is_ok()
    }
}

/// Streaming SHA-256 digest writer that refuses input past a fixed byte budget.
///
/// Serializers write through this type, so an oversized document is abandoned
/// while it is being produced: no full serialized copy is ever buffered, and a
/// refused write raises `InvalidData` before more bytes are hashed.
pub struct Sha256Writer {
    hasher: Sha256,
    written: usize,
    limit: usize,
    exceeded: bool,
}

impl Sha256Writer {
    /// Create a writer that accepts at most `limit` bytes.
    #[must_use]
    pub fn new(limit: usize) -> Self {
        Self {
            hasher: Sha256::new(),
            written: 0,
            limit,
            exceeded: false,
        }
    }

    /// Number of bytes accepted so far.
    #[must_use]
    pub fn written(&self) -> usize {
        self.written
    }

    /// Whether a write was refused because it would exceed the limit.
    #[must_use]
    pub fn exceeded(&self) -> bool {
        self.exceeded
    }

    /// Finish the digest as a lowercase 64-character hex string.
    #[must_use]
    pub fn finish(self) -> String {
        hex::encode(self.hasher.finalize())
    }
}

impl Write for Sha256Writer {
    fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
        match self.written.checked_add(buffer.len()) {
            Some(next) if next <= self.limit => {
                self.hasher.update(buffer);
                self.written = next;
                Ok(buffer.len())
            }
            _ => {
                self.exceeded = true;
                Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("digest input exceeds the {}-byte limit", self.limit),
                ))
            }
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn redaction_patterns_all_compile() {
        assert_eq!(VALUE_PATTERNS.len(), VALUE_PATTERN_SPECS.len());
        assert!(BEARER_PATTERN.is_some());
        assert!(BASIC_AUTH_PATTERN.is_some());
        assert!(ASSIGNMENT_PATTERN.is_some());
    }

    #[test]
    fn slack_tokens_leave_no_eight_character_body_window() {
        let tokens = [
            format!("xoxb-{}-{}", "0".repeat(12), "a".repeat(14)),
            format!("xoxe-1-{}", "My0xLTEyMzQ1Njc4".repeat(4)),
            format!("xoxe.xoxp-1-{}", "Mi0yLTEyMzQ1Njc4".repeat(4)),
            format!("xoxe.xoxb-1-{}", "Mi0yLTEyMzQ1Njc4".repeat(4)),
            format!(
                "xoxc-1234567890-1234567890-{}",
                "0123456789abcdef".repeat(4)
            ),
            format!("xoxd-%2F{}", "ABCDEFghijkl%2FMNOPqrst%2Bwx%3D".repeat(2)),
            format!("xoxd%2D{}", "ABCDEFghijkl%2FMNOPqrst%2Bwx%3D".repeat(2)),
            format!("xoxd%2d{}", "ABCDEFghijkl%2FMNOPqrst%2Bwx%3D".repeat(2)),
            "xoxd-AbCdEf12+34/56==".to_owned(),
        ];

        for token in tokens {
            for (text, expected) in [
                (format!("leaked {token} here"), "leaked [REDACTED] here"),
                (format!("SLACK_TOKEN={token}"), "SLACK_TOKEN=[REDACTED]"),
            ] {
                let out = Redactor::redact_text(&text, None);
                assert_eq!(out, expected);
                for start in 0..=token.len().saturating_sub(8) {
                    let fragment = &token[start..start + 8];
                    assert!(
                        !out.contains(fragment),
                        "8-character token window at byte {start} survived: {out}"
                    );
                }
            }
        }
    }

    #[test]
    fn slack_rotating_bot_and_url_encoded_cookie_tokens_are_redacted() {
        for token in [
            format!("xoxe.xoxb-1-{}", "Mi0yLTEyMzQ1Njc4".repeat(4)),
            format!("xoxd%2D{}", "ABCDEFghijkl%2FMNOPqrst%2Bwx%3D".repeat(2)),
            format!("xoxd%2d{}", "ABCDEFghijkl%2FMNOPqrst%2Bwx%3D".repeat(2)),
        ] {
            let input = format!("before {token} after");
            assert_eq!(
                Redactor::redact_text(&input, None),
                "before [REDACTED] after"
            );
        }
    }

    #[test]
    fn slack_cookie_header_redacts_value_and_preserves_later_pairs() {
        let input = "cookie=xoxd-AbCdEf12%2F34%2B56%3D%3D; next=val";
        let out = Redactor::redact_text(input, None);
        assert_eq!(out, "cookie=[REDACTED]; next=val");
    }

    #[test]
    fn redaction_covers_json_quoted_key_value_pairs() {
        let input = r#"{"password": "secret123", "api_key": "value123"}"#;
        let out = Redactor::redact_text(input, None);
        assert!(!out.contains("secret123"), "{out}");
        assert!(!out.contains("value123"), "{out}");
        assert_eq!(out.matches("[REDACTED]").count(), 2, "{out}");
        assert_eq!(
            out,
            r#"{"password": "[REDACTED]", "api_key": "[REDACTED]"}"#
        );
    }

    #[test]
    fn assignment_gate_admits_every_secret_keyword_in_the_grammar() {
        let pattern = ASSIGNMENT_PATTERN.as_ref().unwrap();
        for keyword in ASSIGNMENT_KEYWORDS {
            for separator in ["=", ":"] {
                let sample = format!("{keyword}{separator}synthetic-value-123");
                assert!(pattern.is_match(&sample), "grammar lost {sample}");
                assert!(
                    may_have_assignment_key(&sample),
                    "prefilter skipped grammar keyword {keyword}"
                );
                assert!(
                    Redactor::redact_text(&sample, None).contains("[REDACTED]"),
                    "redactor skipped {sample}"
                );
            }
        }
        for key in [
            "COOKIE",
            "KEY",
            "PW",
            "APP_PASS",
            "ACCESS_TOKEN",
            "AUTH",
            "api-key",
            "my.credential",
            "passWd",
        ] {
            assert!(may_have_assignment_key(&format!("{key}=value")), "{key}");
        }
        assert!(may_have_assignment_key("pāssword=value"));
    }

    #[test]
    fn assignment_fast_path_skips_only_impossible_progress_output() {
        let progress = "line42 val=128 ".repeat(400);
        assert!(!may_have_assignment_key(&progress));
        assert_eq!(Redactor::redact_text(&progress, None), progress);
        for keyword in ASSIGNMENT_KEYWORDS {
            assert!(
                ASSIGNMENT_GATE_WORDS
                    .iter()
                    .any(|gate_word| keyword.contains(gate_word)),
                "grammar keyword {keyword} is not represented in the prefilter"
            );
        }
    }

    #[test]
    fn quoted_assignment_values_are_redacted_completely() {
        let cases = [
            (
                r#"password = "abcde super_secret_tail""#,
                "password = [REDACTED]",
            ),
            (
                r#"password = "abcde super_secret_tail", next=1"#,
                "password = [REDACTED], next=1",
            ),
            ("token='foo bar'", "token=[REDACTED]"),
            (
                r#"password = "abcde \"super secret\" tail""#,
                "password = [REDACTED]",
            ),
            (r"token='foo \'bar baz\' tail'", "token=[REDACTED]"),
            (
                r#"{"password": "abc\"def ghi"}"#,
                r#"{"password": "[REDACTED]"}"#,
            ),
        ];

        for (input, expected) in cases {
            assert_eq!(Redactor::redact_text(input, None), expected, "{input}");
        }
    }

    #[test]
    fn unterminated_quoted_assignment_values_fail_closed() {
        let cases = [
            (r#"password="secret with spaces"#, "password=[REDACTED]"),
            (
                "token='secret with spaces\nnext=ok",
                "token=[REDACTED]\nnext=ok",
            ),
        ];

        for (input, expected) in cases {
            assert_eq!(Redactor::redact_text(input, None), expected, "{input}");
        }
    }

    #[test]
    fn unquoted_assignment_values_preserve_trailing_delimiters() {
        let cases = [
            ("password=abcdefgh&next=1", "password=[REDACTED]&next=1"),
            ("password=abcdefgh,next=1", "password=[REDACTED],next=1"),
            ("password=abcdefgh}tail", "password=[REDACTED]}tail"),
            ("password=abcdefgh]tail", "password=[REDACTED]]tail"),
            ("password=abcdefgh;next=1", "password=[REDACTED];next=1"),
            ("password=abcdefgh)tail", "password=[REDACTED])tail"),
            ("password=abcdefgh\"tail\"", "password=[REDACTED]\"tail\""),
            ("password=abcdefgh'tail'", "password=[REDACTED]'tail'"),
            ("password=abcdefgh next=1", "password=[REDACTED] next=1"),
        ];

        for (input, expected) in cases {
            assert_eq!(Redactor::redact_text(input, None), expected, "{input}");
        }
    }

    #[test]
    fn redacted_placeholder_suffix_is_consumed_without_leaking() {
        let synthetic_sk = format!("sk-{}XYZ.tail", "a".repeat(20));
        let synthetic_ghp = format!("ghp_{}.extra_secret", "a".repeat(20));
        let cases = [
            (format!("password={synthetic_sk}"), "password=[REDACTED]"),
            (
                format!("token={synthetic_ghp} next=ok"),
                "token=[REDACTED] next=ok",
            ),
            ("password=[REDACTED]".to_owned(), "password=[REDACTED]"),
            ("[password=secret]".to_owned(), "[password=[REDACTED]]"),
            ("(password=secret)".to_owned(), "(password=[REDACTED])"),
            ("{password=secret}".to_owned(), "{password=[REDACTED]}"),
            (
                format!("[password={synthetic_sk}]"),
                "[password=[REDACTED]]",
            ),
        ];

        for (input, expected) in cases {
            assert_eq!(Redactor::redact_text(&input, None), expected, "{input}");
            assert_eq!(
                Redactor::redact_text(expected, None),
                expected,
                "not idempotent: {expected}"
            );
        }
    }

    #[test]
    fn escaped_carriage_return_does_not_cross_quoted_value_boundary() {
        let cases = [
            ("password=\"abc\\\rnext=ok", "password=[REDACTED]\rnext=ok"),
            ("token='abc\\\r\nnext=ok", "token=[REDACTED]\r\nnext=ok"),
            ("password=\"abc\\\"def\"", "password=[REDACTED]"),
        ];

        for (input, expected) in cases {
            assert_eq!(Redactor::redact_text(input, None), expected, "{input:?}");
        }
    }

    #[test]
    fn expanded_assignment_keywords_are_redacted_case_insensitively() {
        let cases = [
            ("api-key=abcdefgh", "api-key=[REDACTED]"),
            ("API_KEY=abcdefgh", "API_KEY=[REDACTED]"),
            ("passwd=abcdefgh", "passwd=[REDACTED]"),
            ("private_key=abcdefgh", "private_key=[REDACTED]"),
            ("private-key=abcdefgh", "private-key=[REDACTED]"),
            ("access_key=abcdefgh", "access_key=[REDACTED]"),
            ("access-key=abcdefgh", "access-key=[REDACTED]"),
            ("credential=abcdefgh", "credential=[REDACTED]"),
            ("cookie=abcdefgh", "cookie=[REDACTED]"),
            ("cookie = \"session token value\"", "cookie = [REDACTED]"),
            (
                "AWS_SECRET_ACCESS_KEY=abcdefgh",
                "AWS_SECRET_ACCESS_KEY=[REDACTED]",
            ),
        ];

        for (input, expected) in cases {
            assert_eq!(Redactor::redact_text(input, None), expected, "{input}");
        }
    }

    #[test]
    fn basic_authorization_headers_keep_prefix_and_redact_token() {
        let token = "A".repeat(24);
        for (header, scheme) in [("Authorization", "Basic"), ("authorization", "basic")] {
            let input = format!("{header}: {scheme} {token}");
            let expected = format!("{header}: {scheme} [REDACTED]");
            assert_eq!(Redactor::redact_text(&input, None), expected, "{input}");

            let input = format!("{header}: {scheme} {token}, next");
            let expected = format!("{header}: {scheme} [REDACTED], next");
            assert_eq!(Redactor::redact_text(&input, None), expected, "{input}");
        }
    }

    #[test]
    fn pgp_private_key_blocks_are_redacted() {
        let pgp = format!(
            "-----BEGIN PGP PRIVATE KEY BLOCK-----\n{}\n-----END PGP PRIVATE KEY BLOCK-----",
            "QUJD".repeat(8)
        );
        let input = format!("before {pgp} after");
        assert_eq!(
            Redactor::redact_text(&input, None),
            "before [REDACTED] after"
        );
    }

    #[test]
    fn google_api_keys_are_redacted() {
        let key = format!("AIzaSy{}", "Ab3_-".repeat(6));
        let input = format!("google key {key} leaked");
        assert_eq!(
            Redactor::redact_text(&input, None),
            "google key [REDACTED] leaked"
        );
    }

    #[test]
    fn pwd_environment_assignments_are_not_password_like() {
        for input in [
            "PWD=/workspace/app",
            "pwd=/workspace/app",
            "PWD: /workspace/app",
        ] {
            assert_eq!(Redactor::redact_text(input, None), input);
        }
        assert_eq!(
            Redactor::redact_text("password=/workspace/app", None),
            "password=[REDACTED]"
        );
    }

    #[test]
    fn stripe_live_keys_are_redacted() {
        for token in [
            format!("sk_live_{}", "A".repeat(24)),
            format!("rk_live_{}", "b1".repeat(12)),
        ] {
            let input = format!("leaked {token} here");
            assert_eq!(
                Redactor::redact_text(&input, None),
                "leaked [REDACTED] here",
                "{token}"
            );
        }
    }

    #[test]
    fn telegram_bot_tokens_are_redacted() {
        let token = format!("123456789:AA{}", "B".repeat(33));
        let input = format!("leaked {token} here");
        assert_eq!(
            Redactor::redact_text(&input, None),
            "leaked [REDACTED] here"
        );
    }

    #[test]
    fn json_web_tokens_are_redacted() {
        let token = format!(
            "eyJ{}.eyJ{}.{}",
            "a".repeat(10),
            "b".repeat(10),
            "c".repeat(10)
        );
        let input = format!("leaked {token} here");
        assert_eq!(
            Redactor::redact_text(&input, None),
            "leaked [REDACTED] here"
        );
    }

    #[test]
    fn gitlab_personal_access_tokens_are_redacted() {
        let token = format!("glpat-{}", "A".repeat(20));
        let input = format!("leaked {token} here");
        assert_eq!(
            Redactor::redact_text(&input, None),
            "leaked [REDACTED] here"
        );
    }

    #[test]
    fn telegram_bot_tokens_ending_in_hyphen_are_redacted() {
        let token = format!("123456789:AA{}-", "B".repeat(32));
        for input in [
            token.clone(),
            format!("{token} after"),
            format!("before {token}"),
            format!("\"{token}\""),
            format!("'{token}'"),
        ] {
            let out = Redactor::redact_text(&input, None);
            assert!(!out.contains(&token), "text survivor: {out}");
            assert!(out.contains("[REDACTED]"), "text not redacted: {out}");
            let file_out = Redactor::redact_file_content(&input, None);
            assert!(!file_out.contains(&token), "file survivor: {file_out}");
            assert!(
                file_out.contains("[REDACTED]"),
                "file not redacted: {file_out}"
            );
        }
    }

    #[test]
    fn gitlab_personal_access_tokens_ending_in_hyphen_are_redacted() {
        for token in [
            format!("glpat-{}-", "a".repeat(19)),
            format!("glpat-{}-", "a".repeat(20)),
        ] {
            for input in [
                token.clone(),
                format!("{token} after"),
                format!("before {token}"),
            ] {
                let out = Redactor::redact_text(&input, None);
                assert!(!out.contains(&token), "text survivor: {out}");
                assert!(out.contains("[REDACTED]"), "text not redacted: {out}");
                let file_out = Redactor::redact_file_content(&input, None);
                assert!(!file_out.contains(&token), "file survivor: {file_out}");
                assert!(
                    file_out.contains("[REDACTED]"),
                    "file not redacted: {file_out}"
                );
            }
        }
    }

    #[test]
    fn json_web_tokens_ending_in_hyphen_are_redacted() {
        let token = "eyJabcdefgh.eyJabcdefgh.abcdefgh-";
        for input in [
            token.to_owned(),
            format!("{token} after"),
            format!("before {token}"),
        ] {
            let out = Redactor::redact_text(&input, None);
            assert!(!out.contains(token), "text survivor: {out}");
            assert!(out.contains("[REDACTED]"), "text not redacted: {out}");
            let file_out = Redactor::redact_file_content(&input, None);
            assert!(!file_out.contains(token), "file survivor: {file_out}");
            assert!(
                file_out.contains("[REDACTED]"),
                "file not redacted: {file_out}"
            );
        }
    }

    #[test]
    fn npm_tokens_are_redacted() {
        let token = format!("npm_{}", "A".repeat(36));
        let input = format!("leaked {token} here");
        assert_eq!(
            Redactor::redact_text(&input, None),
            "leaked [REDACTED] here"
        );
    }

    #[test]
    fn hugging_face_tokens_are_redacted() {
        let token = format!("hf_{}", "A".repeat(20));
        let input = format!("leaked {token} here");
        assert_eq!(
            Redactor::redact_text(&input, None),
            "leaked [REDACTED] here"
        );
    }

    #[test]
    fn file_content_redaction_preserves_source_code() {
        let source = concat!(
            "struct Credentials {\n",
            "    password: String,\n",
            "    token: Option<String>,\n",
            "    secret: Option<String>,\n",
            "}\n",
            "let api_key = foo;\n",
        );
        assert_eq!(Redactor::redact_file_content(source, None), source);
        assert_eq!(Redactor.redact_file(source), source);
    }

    #[test]
    fn file_content_redaction_still_removes_real_secrets() {
        let source = concat!(
            "struct Credentials {\n",
            "    password: String,\n",
            "    token: Option<String>,\n",
            "}\n",
        );
        let mut scope = SecretScope::in_memory();
        scope.set("FILE_TOKEN", "synthetic-file-secret-42").unwrap();
        let stripe = format!("sk_live_{}", "A".repeat(24));
        let input = format!(
            "{source}const LEAK: &str = \"synthetic-file-secret-42\";\nconst STRIPE: &str = \"{stripe}\";\n"
        );
        let output = Redactor::redact_file_content(&input, Some(&scope));
        assert!(output.contains(source), "{output}");
        assert!(!output.contains("synthetic-file-secret-42"), "{output}");
        assert!(!output.contains(&stripe), "{output}");
        assert_eq!(output.matches("[REDACTED]").count(), 2, "{output}");
    }

    #[test]
    fn constant_time_equality_handles_equal_unequal_and_different_lengths() {
        assert!(Redactor::constant_time_eq(
            b"synthetic-secret",
            b"synthetic-secret"
        ));
        assert!(!Redactor::constant_time_eq(
            b"synthetic-secret",
            b"synthetic-secreT"
        ));
        assert!(!Redactor::constant_time_eq(
            b"synthetic-secret",
            b"synthetic-secret-longer"
        ));
        assert!(Redactor::constant_time_eq(b"", b""));
        assert!(!Redactor::constant_time_eq(b"", b"\0"));
    }

    #[test]
    fn sha256_writer_matches_the_one_shot_digest_and_stops_at_its_limit() {
        use std::io::Write as _;

        let mut writer = Sha256Writer::new(64);
        writer.write_all(b"abc").unwrap();
        assert_eq!(writer.written(), 3);
        assert!(!writer.exceeded());
        assert_eq!(writer.finish(), Redactor::sha256_hex(b"abc"));

        let mut chunked = Sha256Writer::new(64);
        for chunk in ["a".as_bytes(), "b".as_bytes(), "c".as_bytes()] {
            chunked.write_all(chunk).unwrap();
        }
        assert_eq!(chunked.finish(), Redactor::sha256_hex(b"abc"));

        let mut bounded = Sha256Writer::new(4);
        assert!(bounded.write_all(b"abcde").is_err());
        assert!(bounded.exceeded());
        assert_eq!(bounded.written(), 0);

        let mut split = Sha256Writer::new(4);
        split.write_all(b"abcd").unwrap();
        assert!(split.write_all(b"e").is_err());
        assert!(split.exceeded());
        assert_eq!(split.written(), 4);
    }
}
