//! Secret redaction for model-visible text, log scrubbing, and digest helpers.
//!
//! [`Redactor`] collects bearer and Basic authorization tokens, known secret
//! *values* held in a profile-scoped [`hermes_core::SecretScope`], and well-known
//! credential *shapes* against the original input, then replaces their merged spans.
//! Generic `password =`-style assignments are bounded separately so leaked material
//! never reaches transcripts or logs.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, OnceLock};

use hermes_core::SecretScope;
use hmac::{Hmac, Mac};
use regex::{Regex, RegexSet};
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

pub use crate::redact_as_read;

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
    // Langfuse public and secret API keys.
    r"pk-lf-[A-Za-z0-9_-]{16,}",
    r"sk-lf-[A-Za-z0-9_-]{16,}",
    // Groq API keys.
    r"gsk_[A-Za-z0-9]{20,}",
    // Perplexity API keys.
    r"pplx-[A-Za-z0-9]{20,}",
    // xAI API keys.
    r"xai-[A-Za-z0-9_-]{20,}",
    // Webhook signing secrets.
    r"whsec_[A-Za-z0-9+/=_-]{20,}",
    // Supabase service-role and secret keys.
    r"sbp_[a-fA-F0-9]{20,}",
];

/// Mandatory substrings or runs for the entries of [`VALUE_PATTERN_SPECS`].
///
/// Every gate has the same index as its full pattern. All value patterns are
/// case-sensitive, so these gates must be too. A gate can skip its pattern only
/// when the literal or run is absent, which proves the full pattern cannot match.
const VALUE_PATTERN_GATE_SPECS: &[&str] = &[
    r"sk-",
    r"AIzaSy",
    r"gh[pousr]_",
    r"github_pat_",
    r"AKIA",
    r"xoxd",
    r"xoxe\.xox",
    r"xox[a-eprs]-",
    r"-----BEGIN",
    r"k_live_",
    r":AA",
    r"eyJ",
    r"glpat-",
    r"npm_",
    r"hf_",
    r"pk-lf-",
    r"sk-lf-",
    r"gsk_",
    r"pplx-",
    r"xai-",
    r"whsec_",
    r"sbp_",
];

/// Embedded URL userinfo credentials; group 2 is the secret span.
///
/// The pattern matches a URL authority that contains at least one colon before
/// `@`, such as an `https`, `postgres`, or `mongodb+srv` URL carrying embedded
/// credentials. Group 1 keeps the `://` delimiter, group 2 is replaced with
/// `[REDACTED]`, and the scheme and host stay visible. Normal URLs without
/// credentials and ordinary email addresses never contain a matching authority
/// and are left unchanged.
const URL_USERINFO_SPEC: &str = r"(://)([^\s/?#@]*:[^\s/?#@]*)@";

/// Bearer authorization headers; keeps the scheme, redacts the token.
const BEARER_SPEC: &str = r"(?i)(\bbearer\s+)([a-z0-9._~+/=-]{16,})";

/// Explicit Authorization bearer headers; keeps the header and scheme, redacts the token.
///
/// The header name may be quoted (JSON keys such as `"Authorization"`) and may
/// carry an underscore or hyphen prefix (`X_Authorization`,
/// `Proxy-Authorization`), the scheme may be followed by an opening quote, and
/// the token consumes any non-whitespace, non-delimiter characters so
/// punctuation (`!`, `:`) and non-ASCII material never leave a surviving suffix.
/// `&` ends the token so query-style pairs (`Bearer abcd&tenant=visible`)
/// keep their `&tenant=visible` tail, and the length floor is one character so
/// an explicit header never survives with a very short token intact.
const AUTH_BEARER_SPEC: &str = r#"(?i)((?:^|[^A-Za-z0-9])authorization\s*['"]?\s*[:=]\s*['"]?\s*bearer\s+['"]?)([^\s'",;&{}\[\]()<>]+)"#;

/// HTTP Basic authorization headers; keeps the header and scheme, redacts the credential.
///
/// Mirrors [`AUTH_BEARER_SPEC`]: quoted JSON keys and credentials, underscore-
/// or hyphen-prefixed header names, `=`-separated forms, and any
/// non-whitespace, non-delimiter credential characters, with `&` excluded so
/// query-style pairs survive behind the redacted credential.
const BASIC_AUTH_SPEC: &str = r#"(?i)((?:^|[^A-Za-z0-9])authorization\s*['"]?\s*[:=]\s*['"]?\s*basic\s+['"]?)([^\s'",;&{}\[\]()<>]+)"#;

/// Inline Cookie and Set-Cookie headers; group 2 is the complete header value.
///
/// A header is treated as one credential payload through the end of its physical
/// line. This covers every semicolon-separated pair and valueless attribute, so
/// a `Secure` or `HttpOnly` flag cannot expose a later session identifier.
const COOKIE_HEADER_SPEC: &str = r"(?i)(\b(?:set-)?cookie:[ \t]*)([^\r\n]*)";

/// Bearer scheme tokens in standalone values; group 1 is the token itself.
///
/// Applied only when a scoped secret already overlaps the token, extending the
/// redaction to the full credential so gateway JSON values such as
/// `"Bearer mysecret_tail"` leave no surviving suffix. `&` ends the token so
/// query-style pairs keep their visible tail.
const SCOPE_BEARER_SPEC: &str = r#"(?i)\bbearer\s+['"]?([^\s'",;&{}\[\]()<>]+)"#;

/// Assignment keys accepted by the redaction grammar. This is the single source
/// of truth used to build both the grammar and its fast prefilter.
const ASSIGNMENT_KEYWORDS: &[&str] = &[
    "aws_secret_access_key",
    "private_key",
    "private-key",
    "secret_key",
    "secret-key",
    "encryption_key",
    "encryption-key",
    "signing_key",
    "signing-key",
    "master_key",
    "master-key",
    "access_key",
    "access-key",
    "api_key",
    "api-key",
    "auth_key",
    "auth-key",
    "password",
    "passwd",
    "passphrase",
    "secret",
    "token",
    "credential",
    "cookie",
    "pw",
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

/// Fold every character that an ASCII case-insensitive regex can equate with an
/// ASCII letter, leaving all other Unicode scalar values untouched.
///
/// ASCII-only input uses the standard library's fast lowercase conversion. The
/// non-ASCII path additionally covers the Kelvin sign, long s, dotted capital I,
/// and dotless small I, preserving the recall of Unicode `(?i)` patterns.
fn fold_for_case_insensitive_gate(input: &str) -> String {
    if input.is_ascii() {
        return input.to_ascii_lowercase();
    }
    input
        .chars()
        .map(|character| match character {
            'A'..='Z' => character.to_ascii_lowercase(),
            '\u{212A}' => 'k',
            '\u{017F}' => 's',
            '\u{0130}' | '\u{0131}' => 'i',
            _ => character,
        })
        .collect()
}

/// Lazily folded text shared by the gates of one structured-redaction pass.
struct FoldedText<'a> {
    /// Original text, retained to avoid folding until a gate needs it.
    source: &'a str,
    /// Folded copy, allocated only by the first case-insensitive gate.
    folded: Option<String>,
}

impl FoldedText<'_> {
    /// Return the folded source, computing it once on demand.
    fn as_folded(&mut self) -> &str {
        self.folded
            .get_or_insert_with(|| fold_for_case_insensitive_gate(self.source))
            .as_str()
    }

    /// Whether the folded source contains `needle`.
    fn contains(&mut self, needle: &str) -> bool {
        self.as_folded().contains(needle)
    }

    /// Whether the folded source contains any member of `needles`.
    fn contains_any(&mut self, needles: &[&str]) -> bool {
        let folded = self.as_folded();
        needles.iter().any(|needle| folded.contains(needle))
    }
}

/// Whether the assignment grammar could match anywhere in `input`.
///
/// Every literal grammar keyword is covered by [`ASSIGNMENT_GATE_WORDS`], a
/// relationship pinned by an invariant test. Folding the four supported Unicode
/// look-alikes preserves case-insensitive recall without admitting unrelated
/// non-ASCII text unconditionally.
fn may_have_assignment_key(input: &str) -> bool {
    let folded = fold_for_case_insensitive_gate(input);
    ASSIGNMENT_GATE_WORDS
        .iter()
        .any(|word| folded.contains(word))
}

/// Incomplete (never closed) private-key armor.
///
/// Matches a `-----BEGIN ... PRIVATE KEY-----` header that no complete-block
/// pattern consumed, accepting horizontal whitespace around armor headers and
/// body lines plus one blank separator, then stopping before the next blank line
/// after the body has started. Kept out of [`VALUE_PATTERN_SPECS`] so streaming
/// callers can retain an unclosed block that may still grow across deltas and
/// finalize it at end of stream.
const INCOMPLETE_PEM_SPEC: &str = r"-----BEGIN[ A-Z0-9]+PRIVATE KEY(?: BLOCK)?-----[^\r\n]*(?:(?:\r\n|\n|\r)[ \t]*[A-Za-z0-9-]+: [^\r\n]*)*(?:(?:(?:\r\n|\n|\r)[ \t]*(?:\r\n|\n|\r)[ \t]*[A-Za-z0-9+/=]+|(?:\r\n|\n|\r)[ \t]*[A-Za-z0-9+/=]+)(?:[ \t]*(?:\r\n|\n|\r)[ \t]*[A-Za-z0-9+/=]+)*(?m:[ \t]*$)?)?";

static DERIVED_REDACTION_GENERATION: AtomicU64 = AtomicU64::new(0);

/// Return the generation of the published derived-redaction pattern set.
///
/// Acquire ordering pairs with publication by
/// [`invalidate_derived_redaction_patterns`], so request-local caches can discard
/// entries built from an older pattern set before their next lookup.
#[must_use]
pub fn derived_redaction_generation() -> u64 {
    DERIVED_REDACTION_GENERATION.load(Ordering::Acquire)
}

/// Advance the derived-redaction generation after publishing replacement patterns.
///
/// Call this only after the complete replacement pattern set, including an empty
/// or removal set, is visible. Release ordering makes that publication precede
/// observation of the new generation. The current built-in patterns are immutable;
/// this is the rebuild seam for a future published pattern registry.
pub fn invalidate_derived_redaction_patterns() {
    DERIVED_REDACTION_GENERATION.fetch_add(1, Ordering::AcqRel);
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

/// Compiled mandatory gates for [`VALUE_PATTERNS`], aligned by exact index.
///
/// A compilation failure disables the set, and structured redaction then fails
/// closed by scanning every full value pattern. A set/value length mismatch also
/// selects that ungated fallback.
static VALUE_PATTERN_GATES: LazyLock<Option<RegexSet>> =
    LazyLock::new(|| RegexSet::new(VALUE_PATTERN_GATE_SPECS).ok());

/// Compiled incomplete private-key armor pattern.
///
/// Applied by the one-shot passes ([`Redactor::redact_text`] and
/// [`Redactor::redact_file_content`]) and by [`Redactor::redact_incomplete_pem_blocks`],
/// never by [`Redactor::redact_streaming_text`].
static INCOMPLETE_PEM_PATTERN: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(INCOMPLETE_PEM_SPEC).ok());

/// Compiled embedded URL userinfo credential pattern.
static URL_USERINFO_PATTERN: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(URL_USERINFO_SPEC).ok());

fn assignment_prefix_spec() -> String {
    format!(
        r#"(?i)({})(\s*['"]?\s*[:=]\s*)"#,
        ASSIGNMENT_KEYWORDS.join("|")
    )
}

/// Compiled generic assignment pattern, derived from [`ASSIGNMENT_KEYWORDS`].
///
/// Matches shell/YAML-style (`password: hunter2`, `api_key = "value"`) and
/// JSON-quoted forms (`{"password": "secret123"}`). Quoted values and escaped
/// characters never cross a `\r`/`\n` boundary. Unquoted values stop at structural
/// delimiters so trailing separators are preserved. Unquoted values are only redacted
/// when they span at least six characters, so short non-secret words (`TOKEN=short`,
/// `token=none`, `password=true`) survive, or when they contain a literal `[REDACTED]`
/// placeholder so an already-redacted value leaves no suffix behind.
static ASSIGNMENT_PATTERN: LazyLock<Option<Regex>> = LazyLock::new(|| {
    let spec = format!(
        r#"{}(?:"(?:\\[^\r\n]|[^"\\\r\n])*\\?"?|'(?:\\[^\r\n]|[^'\\\r\n])*\\?'?|(?:[^\s'",&,}}\];)]*\[REDACTED\][^\s'",&,}}\];)]*|[^\s'",&,}}\];)]{{6,}}))"#,
        assignment_prefix_spec()
    );
    Regex::new(&spec).ok()
});

/// Assignment prefixes used by the bounded multiline value scanner.
static ASSIGNMENT_PREFIX_PATTERN: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(&assignment_prefix_spec()).ok());

/// Compiled bearer-header pattern.
static BEARER_PATTERN: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(BEARER_SPEC).ok());

/// Compiled explicit Authorization bearer-header pattern.
static AUTH_BEARER_PATTERN: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(AUTH_BEARER_SPEC).ok());

/// Compiled HTTP Basic-header pattern.
static BASIC_AUTH_PATTERN: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(BASIC_AUTH_SPEC).ok());

/// Compiled inline Cookie and Set-Cookie header pattern.
static COOKIE_HEADER_PATTERN: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(COOKIE_HEADER_SPEC).ok());

/// Compiled standalone bearer-scheme token pattern.
static SCOPE_BEARER_PATTERN: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(SCOPE_BEARER_SPEC).ok());

fn line_end(input: &str, start: usize) -> usize {
    input
        .as_bytes()
        .get(start..)
        .and_then(|rest| rest.iter().position(|byte| matches!(byte, b'\r' | b'\n')))
        .map_or(input.len(), |offset| start + offset)
}

fn next_line_start(input: &str, end: usize) -> usize {
    let mut next = end.saturating_add(1);
    if input.as_bytes().get(end) == Some(&b'\r') && input.as_bytes().get(next) == Some(&b'\n') {
        next = next.saturating_add(1);
    }
    next
}

fn character_len(input: &str, start: usize) -> usize {
    input
        .get(start..)
        .and_then(|rest| rest.chars().next())
        .map_or(1, char::len_utf8)
}

fn unterminated_triple_end(input: &str, opener_len: usize) -> usize {
    // Inline content on the opening line (`"""SUPERSECRET`) already belongs to
    // the value, so the next blank line terminates it exactly like a full
    // leading content line would.
    let opening_line_end = line_end(input, 0);
    let mut seen_content_line = !input
        .get(opener_len..opening_line_end)
        .is_none_or(|rest| rest.trim().is_empty());
    let mut start = 0_usize;
    let mut previous_end = 0_usize;
    while start < input.len() {
        let end = line_end(input, start);
        if start > 0 {
            if input
                .get(start..end)
                .is_some_and(|line| line.trim().is_empty())
            {
                // A blank line only terminates the value once real content has
                // followed the opening line; a leading blank line (as in
                // `"""` followed by an empty line) belongs to the value.
                if seen_content_line {
                    return previous_end;
                }
            } else {
                seen_content_line = true;
            }
        }
        if end == input.len() {
            return input.len();
        }
        previous_end = end;
        start = next_line_start(input, end);
    }
    input.len()
}

fn triple_quoted_end(input: &str, delimiter: &str) -> usize {
    let mut cursor = delimiter.len();
    while cursor < input.len() {
        if input
            .get(cursor..)
            .is_some_and(|rest| rest.starts_with(delimiter))
        {
            return cursor + delimiter.len();
        }
        if input.as_bytes().get(cursor) == Some(&b'\\') {
            cursor = cursor.saturating_add(1);
        }
        cursor = cursor.saturating_add(character_len(input, cursor));
    }
    unterminated_triple_end(input, delimiter.len())
}

/// Lowercase source-declaration keywords (Rust, JavaScript, Java, Lua) that
/// mark a post-newline line as program text rather than secret material.
const SOURCE_DECLARATION_KEYWORDS: &[&str] = &[
    "let", "const", "var", "static", "pub", "final", "export", "local",
];

/// Count occurrences of `quote` that a backslash does not escape.
fn unescaped_quote_count(line: &str, quote: u8) -> usize {
    let mut count = 0_usize;
    let mut cursor = 0_usize;
    while cursor < line.len() {
        match line.as_bytes().get(cursor) {
            Some(&b'\\') => {
                cursor = cursor.saturating_add(1);
                if cursor < line.len() {
                    cursor = cursor.saturating_add(character_len(line, cursor));
                }
            }
            Some(&byte) if byte == quote => {
                count += 1;
                cursor = cursor.saturating_add(1);
            }
            Some(_) => cursor = cursor.saturating_add(character_len(line, cursor)),
            None => break,
        }
    }
    count
}

/// Whether `line` is a complete source-code declaration (`let tenant = "x";`).
///
/// The line must end with `;` and contain `=`, start with a lowercase
/// declaration keyword followed by ASCII whitespace, and carry an even number
/// of unescaped `quote` occurrences. The keyword and quote-balance requirements
/// keep secret material that merely looks statement-shaped
/// (`abc=SUPERSECRET";`, `let key=SUPERSECRET";`) out of this predicate so
/// [`newline_quoted_end`] still scans to the dangling closing quote and
/// redacts the value.
fn complete_source_statement(line: &str, quote: u8) -> bool {
    let trimmed = line.trim();
    trimmed.ends_with(';')
        && trimmed.contains('=')
        && SOURCE_DECLARATION_KEYWORDS.iter().any(|keyword| {
            trimmed.starts_with(keyword)
                && trimmed
                    .as_bytes()
                    .get(keyword.len())
                    .is_some_and(u8::is_ascii_whitespace)
        })
        && unescaped_quote_count(trimmed, quote).is_multiple_of(2)
}

fn newline_quoted_end(input: &str) -> Option<usize> {
    let quote = match input.as_bytes().first() {
        Some(b'"') => b'"',
        Some(b'\'') => b'\'',
        _ => return None,
    };
    let mut opening_end = 1_usize;
    let content_start = loop {
        match input.as_bytes().get(opening_end) {
            Some(&b'\\') => {
                opening_end = opening_end.saturating_add(1);
                if opening_end < input.len() {
                    opening_end = opening_end.saturating_add(character_len(input, opening_end));
                }
            }
            Some(&byte) if byte == quote => return None,
            Some(&b'\r' | &b'\n') => {
                let newline_len = usize::from(
                    input.as_bytes().get(opening_end) == Some(&b'\r')
                        && input.as_bytes().get(opening_end + 1) == Some(&b'\n'),
                ) + 1;
                break opening_end.saturating_add(newline_len);
            }
            Some(_) => opening_end = opening_end.saturating_add(character_len(input, opening_end)),
            None => return None,
        }
    };
    let first_content_line_end = line_end(input, content_start);
    // A complete source statement (`let tenant = "visible";`) on the first
    // content line is program text following an unterminated value, not the
    // value itself; bailing out before the quote scan keeps that line's quoted
    // literals from being mistaken for the value's closing quote. Later lines
    // are always scanned so a multiline secret cannot hide its closing quote or
    // leak a suffix after the first content line.
    if input
        .get(1..opening_end)
        .is_none_or(|line| line.trim().is_empty())
        && input
            .get(content_start..first_content_line_end)
            .is_some_and(|line| complete_source_statement(line, quote))
    {
        return None;
    }
    let mut cursor = content_start;
    while cursor < input.len() {
        match input.as_bytes().get(cursor) {
            Some(&b'\\') => {
                cursor = cursor.saturating_add(1);
                if cursor < input.len() {
                    cursor = cursor.saturating_add(character_len(input, cursor));
                }
            }
            Some(&byte) if byte == quote => return Some(cursor.saturating_add(1)),
            Some(_) => cursor = cursor.saturating_add(character_len(input, cursor)),
            None => break,
        }
    }
    Some(input.len())
}

fn multiline_assignment_end(input: &str) -> Option<usize> {
    for delimiter in ["\"\"\"", "'''"] {
        if input.starts_with(delimiter) {
            return Some(triple_quoted_end(input, delimiter));
        }
    }
    newline_quoted_end(input)
}

fn assignment_replacement(separator: &str, value: &str) -> String {
    if separator.contains(':') && value.starts_with('"') && value.ends_with('"') {
        format!("\"{REDACTED}\"")
    } else {
        REDACTED.to_owned()
    }
}

fn redact_multiline_assignments(input: &str) -> String {
    let Some(pattern) = ASSIGNMENT_PREFIX_PATTERN.as_ref() else {
        return input.to_owned();
    };
    let mut replacements = Vec::new();
    let mut covered_until = 0_usize;
    for captures in pattern.captures_iter(input) {
        let Some(prefix) = captures.get(0) else {
            continue;
        };
        if prefix.start() < covered_until {
            continue;
        }
        let Some(value) = input.get(prefix.end()..) else {
            continue;
        };
        let Some(value_end) = multiline_assignment_end(value) else {
            continue;
        };
        let Some(separator) = captures.get(2).map(|found| found.as_str()) else {
            continue;
        };
        let Some(matched_value) = value.get(..value_end) else {
            continue;
        };
        replacements.push((
            prefix.end(),
            prefix.end() + value_end,
            assignment_replacement(separator, matched_value),
        ));
        covered_until = prefix.end() + value_end;
    }
    if replacements.is_empty() {
        return input.to_owned();
    }

    let mut output = String::with_capacity(input.len());
    let mut cursor = 0_usize;
    for (start, end, replacement) in replacements {
        if let Some(kept) = input.get(cursor..start) {
            output.push_str(kept);
        }
        output.push_str(&replacement);
        cursor = end;
    }
    if let Some(tail) = input.get(cursor..) {
        output.push_str(tail);
    }
    output
}

/// Replace the union of `spans` with [`REDACTED`], borrowing `input` when empty.
///
/// Overlapping, contained, and duplicate spans merge into one placeholder.
/// Adjacent spans stay separate so each distinct secret keeps its own marker.
fn replace_spans(input: &str, mut spans: Vec<(usize, usize)>) -> Cow<'_, str> {
    spans.retain(|&(start, end)| start < end && input.get(start..end).is_some());
    if spans.is_empty() {
        return Cow::Borrowed(input);
    }
    spans.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for (start, end) in spans {
        match merged.last_mut() {
            Some((_, previous_end)) if start < *previous_end => {
                *previous_end = (*previous_end).max(end);
            }
            _ => merged.push((start, end)),
        }
    }

    let mut output = String::with_capacity(input.len());
    let mut cursor = 0_usize;
    for (start, end) in merged {
        if let Some(kept) = input.get(cursor..start) {
            output.push_str(kept);
        }
        output.push_str(REDACTED);
        cursor = end;
    }
    if let Some(tail) = input.get(cursor..) {
        output.push_str(tail);
    }
    Cow::Owned(output)
}

/// Text retained beyond a cut while proving that no secret crosses it.
///
/// A complete 4096-bit private key fits in this window. Consumers that discard
/// an overlong line should retain this many following bytes for [`seal`].
pub const CUT_CONTEXT_BYTES: usize = 65_536;

/// Additional line-start lookbehind used when a credential name is far away.
///
/// Cookie headers and quoted assignment names can precede their values by many
/// kilobytes, so whitespace alone is not a sufficient context boundary.
pub const CUT_LOOKBEHIND_BYTES: usize = 65_536;

const CUT_NEAR_BYTES: usize = 1_024;
const CUT_MARGIN_BYTES: usize = 32;
const CUT_MAX_STEPS: usize = 24;

/// Which side of a proposed cut is shown to the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutSide {
    /// Keep the prefix, moving a dangerous cut towards the start of the text.
    Head,
    /// Keep the suffix, moving a dangerous cut towards the end of the text.
    Tail,
}

fn cut_byte_boundary(text: &str, at: usize, side: CutSide) -> usize {
    let at = at.min(text.len());
    match side {
        CutSide::Head => text.floor_char_boundary(at),
        CutSide::Tail => text.ceil_char_boundary(at),
    }
}

fn mask_safe_cut(text: &str, at: usize, side: CutSide) -> usize {
    for (start, marker) in text.match_indices(REDACTED) {
        let end = start.saturating_add(marker.len());
        if start < at && at < end {
            return match side {
                CutSide::Head => start,
                CutSide::Tail => end,
            };
        }
    }
    at
}

fn private_key_start(text: &str, floor: usize, start: usize) -> Option<usize> {
    let before = text.get(floor..start)?;
    let relative = before.rfind("-----BEGIN")?;
    let begin = floor.saturating_add(relative);
    let header_end = text
        .get(begin..start)
        .and_then(|header| {
            header
                .find(['\r', '\n'])
                .map(|end| begin.saturating_add(end))
        })
        .unwrap_or(start);
    text.get(begin..header_end)
        .is_some_and(|header| header.contains("PRIVATE KEY"))
        .then_some(begin)
}

/// Return the bounded, whole-line window used to validate a cut.
fn cut_window(text: &str, at: usize) -> (usize, usize) {
    let floor = cut_byte_boundary(
        text,
        at.saturating_sub(CUT_CONTEXT_BYTES.saturating_add(CUT_LOOKBEHIND_BYTES)),
        CutSide::Head,
    );
    let far_end = cut_byte_boundary(text, at.saturating_add(CUT_CONTEXT_BYTES), CutSide::Tail);
    let has_private_key = text
        .get(floor..far_end)
        .is_some_and(|far| far.contains("PRIVATE KEY") || far.contains("Private-Lines:"));
    let context = if has_private_key {
        CUT_CONTEXT_BYTES
    } else {
        CUT_NEAR_BYTES
    };
    let provisional = cut_byte_boundary(text, at.saturating_sub(context), CutSide::Head);
    let mut start = private_key_start(text, floor, provisional).unwrap_or(provisional);
    if let Some(prefix) = text.get(floor..start)
        && let Some(newline) = prefix.rfind('\n')
    {
        start = floor.saturating_add(newline).saturating_add(1);
    }
    start = start.max(floor);

    let mut end = cut_byte_boundary(text, at.saturating_add(context), CutSide::Tail);
    if end < far_end {
        if let Some(after) = text.get(end..far_end)
            && let Some(newline) = after.find('\n')
        {
            end = end.saturating_add(newline);
        } else {
            end = far_end;
        }
    }
    (start.min(text.len()), end.min(text.len()))
}

fn is_cut_break(character: char) -> bool {
    character.is_whitespace()
        || matches!(
            character,
            ',' | ';' | '&' | '{' | '}' | '(' | ')' | '[' | ']' | '<' | '>' | '|'
        )
}

fn extend_cut_candidates(candidates: &mut Vec<usize>, breaks: &[usize]) {
    let mut index = 0_usize;
    let mut step = 1_usize;
    for _ in 0..CUT_MAX_STEPS {
        let Some(candidate) = breaks.get(index) else {
            break;
        };
        candidates.push(*candidate);
        index = index.saturating_add(step);
        step = step.saturating_add(index / 4);
    }
}

fn cut_candidates(text: &str, at: usize, start: usize, end: usize, side: CutSide) -> Vec<usize> {
    let mut words = Vec::new();
    match side {
        CutSide::Head => {
            if let Some(before) = text.get(start..at) {
                for (index, character) in before.char_indices() {
                    if is_cut_break(character) {
                        words.push(
                            start
                                .saturating_add(index)
                                .saturating_add(character.len_utf8()),
                        );
                    }
                }
                words.reverse();
            }
        }
        CutSide::Tail => {
            if let Some(after) = text.get(at..end) {
                for (index, character) in after.char_indices() {
                    if is_cut_break(character) {
                        words.push(at.saturating_add(index));
                    }
                }
            }
        }
    }
    let lines = words
        .iter()
        .copied()
        .filter(|cut| match side {
            CutSide::Head => {
                cut.checked_sub(1).and_then(|i| text.as_bytes().get(i)) == Some(&b'\n')
            }
            CutSide::Tail => text.as_bytes().get(*cut) == Some(&b'\n'),
        })
        .collect::<Vec<_>>();
    let mut candidates = vec![at];
    for group in [
        &words[..words.len().min(4)],
        &lines[..lines.len().min(4)],
        &words[words.len().min(4)..],
        &lines[lines.len().min(4)..],
    ] {
        extend_cut_candidates(&mut candidates, group);
    }
    candidates
}

/// Choose a UTF-8-safe cut that leaves neither a split secret nor a split mask.
///
/// `at` and the returned position are byte offsets. The redactor callback must
/// be the same pass applied to the retained text later. Ordinary text keeps the
/// requested cut exactly; a dangerous cut retreats at word and line boundaries,
/// or fails closed to the edge of its bounded context window.
#[must_use]
pub fn clean_cut(
    text: &str,
    at: usize,
    side: CutSide,
    mut hide: impl FnMut(&str) -> String,
) -> usize {
    let at = mask_safe_cut(text, cut_byte_boundary(text, at, side), side);
    if at == 0 || at == text.len() {
        return at;
    }
    let (start, end) = cut_window(text, at);
    let Some(raw_window) = text.get(start..end) else {
        return at;
    };
    let window = crate::schedule_card::strip_terminal_escapes(raw_window);
    let hidden = hide(&window);
    let margin_end = cut_byte_boundary(
        text,
        at.saturating_add(CUT_MARGIN_BYTES).min(end),
        CutSide::Tail,
    );
    let margin_start = cut_byte_boundary(
        text,
        at.saturating_sub(CUT_MARGIN_BYTES).max(start),
        CutSide::Head,
    );
    let unchanged_near_cut = match side {
        CutSide::Head => text
            .get(start..margin_end)
            .map(crate::schedule_card::strip_terminal_escapes)
            .is_some_and(|prefix| hidden.starts_with(&prefix)),
        CutSide::Tail => text
            .get(margin_start..end)
            .map(crate::schedule_card::strip_terminal_escapes)
            .is_some_and(|suffix| hidden.ends_with(&suffix)),
    };
    if hidden == window || unchanged_near_cut {
        return at;
    }

    for candidate in cut_candidates(text, at, start, end, side) {
        let candidate = mask_safe_cut(text, candidate, side);
        if candidate < start || candidate > end {
            continue;
        }
        let (Some(before), Some(after)) = (
            text.get(start..candidate)
                .map(crate::schedule_card::strip_terminal_escapes),
            text.get(candidate..end)
                .map(crate::schedule_card::strip_terminal_escapes),
        ) else {
            continue;
        };
        if format!("{}{}", hide(&before), hide(&after)) == hidden {
            return candidate;
        }
    }
    mask_safe_cut(
        text,
        match side {
            CutSide::Head => start,
            CutSide::Tail => end,
        },
        side,
    )
}

/// Redact at most the first `max_bytes` bytes without exposing a cut secret.
///
/// Redaction can make the result longer than the budget, but the callback's
/// complete mask is always retained atomically.
#[must_use]
pub fn redact_cut_prefix(
    text: &str,
    max_bytes: usize,
    mut hide: impl FnMut(&str) -> String,
) -> String {
    if text.len() <= max_bytes {
        return hide(text);
    }
    let end = clean_cut(text, max_bytes, CutSide::Head, &mut hide);
    text.get(..end).map_or_else(String::new, hide)
}

/// Redact at most the last `max_bytes` bytes without exposing a cut secret.
///
/// Redaction can make the result longer than the budget, but the callback's
/// complete mask is always retained atomically.
#[must_use]
pub fn redact_cut_suffix(
    text: &str,
    max_bytes: usize,
    mut hide: impl FnMut(&str) -> String,
) -> String {
    if text.len() <= max_bytes {
        return hide(text);
    }
    let start = clean_cut(
        text,
        text.len().saturating_sub(max_bytes),
        CutSide::Tail,
        &mut hide,
    );
    text.get(start..).map_or_else(String::new, hide)
}

/// Whether redaction changes text in the complete context around a byte cut.
#[must_use]
pub fn cut_touches_redaction(text: &str, at: usize, mut hide: impl FnMut(&str) -> String) -> bool {
    let at = cut_byte_boundary(text, at, CutSide::Head);
    let (start, end) = cut_window(text, at);
    text.get(start..end)
        .map(crate::schedule_card::strip_terminal_escapes)
        .is_some_and(|window| hide(&window) != window)
}

fn trim_partial_mask_head(text: &mut String) {
    if text.ends_with(REDACTED) {
        return;
    }
    for length in (2..REDACTED.len()).rev() {
        if REDACTED
            .get(..length)
            .is_some_and(|prefix| text.ends_with(prefix))
        {
            text.truncate(text.len().saturating_sub(length));
            return;
        }
    }
}

fn trim_partial_mask_tail(text: &mut String) {
    if text.starts_with(REDACTED) {
        return;
    }
    for length in (2..REDACTED.len()).rev() {
        if REDACTED
            .get(REDACTED.len().saturating_sub(length)..)
            .is_some_and(|suffix| text.starts_with(suffix))
        {
            text.drain(..length);
            return;
        }
    }
}

/// Join the retained sides of a middle cut with a caller-supplied notice.
///
/// When `secret_near_cut` is true, each side is ANSI-stripped and redacted
/// independently before joining. Proper prefixes or suffixes of `[REDACTED]`
/// at the facing edges are omitted in that mode so a mask is never bisected.
#[must_use]
pub fn join_cut(
    head: &str,
    notice: &str,
    tail: &str,
    secret_near_cut: bool,
    mut hide: impl FnMut(&str) -> String,
) -> String {
    let mut head = head.to_owned();
    let mut tail = tail.to_owned();
    if secret_near_cut {
        head = hide(&crate::schedule_card::strip_terminal_escapes(&head));
        tail = hide(&crate::schedule_card::strip_terminal_escapes(&tail));
        trim_partial_mask_head(&mut head);
        trim_partial_mask_tail(&mut tail);
    }
    let mut joined = String::with_capacity(
        head.len()
            .saturating_add(notice.len())
            .saturating_add(tail.len()),
    );
    joined.push_str(&head);
    joined.push_str(notice);
    joined.push_str(&tail);
    joined
}

/// Remove unsafe ends from a retained excerpt before its final redaction pass.
///
/// `shown` was cut from `before + shown + after`. Only bounded context is read:
/// up to 65,536 additional bytes before it and 65,536 bytes after it, extended
/// to relevant line starts and private-key headers where available.
#[must_use]
pub fn seal(
    before: &str,
    shown: &str,
    after: &str,
    mut hide: impl FnMut(&str) -> String,
) -> String {
    let before_start = cut_byte_boundary(
        before,
        before
            .len()
            .saturating_sub(CUT_CONTEXT_BYTES.saturating_add(CUT_LOOKBEHIND_BYTES)),
        CutSide::Head,
    );
    let after_end = cut_byte_boundary(after, CUT_CONTEXT_BYTES, CutSide::Tail);
    let before = before.get(before_start..).unwrap_or_default();
    let after = after.get(..after_end).unwrap_or_default();
    let mut text = String::with_capacity(
        before
            .len()
            .saturating_add(shown.len())
            .saturating_add(after.len()),
    );
    text.push_str(before);
    text.push_str(shown);
    text.push_str(after);
    let shown_start = before.len();
    let shown_end = shown_start.saturating_add(shown.len());
    let mut end = if after.is_empty() {
        text.len()
    } else {
        clean_cut(&text, shown_end, CutSide::Head, &mut hide).max(shown_start)
    };
    let mut start = if before.is_empty() {
        0
    } else {
        clean_cut(&text, shown_start, CutSide::Tail, &mut hide)
    };
    start = start.clamp(shown_start, shown_end);
    end = end.min(text.len());
    if start > end {
        return String::new();
    }
    text.get(start..end).unwrap_or_default().to_owned()
}

/// Secret redaction and digest utilities.
///
/// The type is a stateless namespace: every operation is an associated function so the
/// redaction table is compiled exactly once per process.
#[derive(Debug, Clone, Copy)]
pub struct Redactor;

impl Redactor {
    /// Redact every secret found in `input`.
    ///
    /// Structured credential spans are collected against the original input and
    /// replaced as a union before generic credential-key assignments are applied.
    /// Incomplete PEM armor is part of that union, so a one-shot pass also
    /// replaces an unclosed private-key block.
    pub fn redact_text(input: &str, secrets: Option<&SecretScope>) -> String {
        crate::redact_as_read::hide_as_read(input, |projected| {
            Redactor::redact_text_raw(projected, secrets)
        })
    }

    fn redact_text_raw(input: &str, secrets: Option<&SecretScope>) -> String {
        Redactor::redact_text_with_options(input, secrets, true)
    }

    /// Redact exact scoped secret values and their encoded variants only.
    ///
    /// This deliberately does not apply credential-shape, authorization, or
    /// assignment redaction. The scope rereads its live fallback values on every
    /// call, so callers must not reuse this result after a scope change.
    pub fn redact_exact_values(input: &str, secrets: Option<&SecretScope>) -> String {
        crate::redact_as_read::hide_as_read(input, |projected| {
            Redactor::redact_exact_values_raw(projected, secrets)
        })
    }

    fn redact_exact_values_raw(input: &str, secrets: Option<&SecretScope>) -> String {
        secrets.map_or_else(|| input.to_owned(), |scope| scope.redact(input))
    }

    /// Redact every secret except incomplete PEM armor.
    ///
    /// For in-flight streaming buffers and pre-clamp capture windows: an
    /// unclosed `-----BEGIN ... PRIVATE KEY-----` block may still grow into a
    /// complete block across later deltas, so it is retained verbatim while
    /// every other surface - scoped secrets, structured credential shapes,
    /// bearer and Basic headers, and generic assignments - is redacted exactly
    /// as [`Redactor::redact_text`] redacts it. Callers either strip the
    /// truncated block themselves or finalize the stream with
    /// [`Redactor::redact_text`] (or [`Redactor::redact_incomplete_pem_blocks`])
    /// at end of stream.
    pub fn redact_streaming_text(input: &str, secrets: Option<&SecretScope>) -> String {
        crate::redact_as_read::hide_as_read(input, |projected| {
            Redactor::redact_streaming_raw(projected, secrets)
        })
    }

    fn redact_streaming_raw(input: &str, secrets: Option<&SecretScope>) -> String {
        Redactor::redact_text_with_options(input, secrets, false)
    }

    /// [`Redactor::redact_text`] with a switch for incomplete PEM armor.
    fn redact_text_with_options(
        input: &str,
        secrets: Option<&SecretScope>,
        redact_incomplete_pem: bool,
    ) -> String {
        let (mut output, mut structured_folded) =
            Redactor::redact_structured_with_options_and_folded(
                input,
                secrets,
                redact_incomplete_pem,
            );
        let has_assignment_key = match &output {
            Cow::Borrowed(_) => structured_folded.contains_any(ASSIGNMENT_GATE_WORDS),
            Cow::Owned(text) => may_have_assignment_key(text),
        };
        if (input.contains('=') || input.contains(':')) && has_assignment_key {
            output = Cow::Owned(redact_multiline_assignments(output.as_ref()));
            if let Some(pattern) = ASSIGNMENT_PATTERN.as_ref() {
                output = Cow::Owned(
                    pattern
                        .replace_all(output.as_ref(), |captures: &regex::Captures<'_>| {
                            let value_start = captures[1].len() + captures[2].len();
                            let value = &captures[0][value_start..];
                            if value == REDACTED {
                                captures[0].to_owned()
                            } else {
                                format!(
                                    "{}{}{}",
                                    &captures[1],
                                    &captures[2],
                                    assignment_replacement(&captures[2], value)
                                )
                            }
                        })
                        .into_owned(),
                );
            }
        }
        output.into_owned()
    }

    /// Redact file content without applying generic assignment heuristics.
    ///
    /// Only configured secret values, exact structured credential formats, bearer
    /// tokens, Basic authorization headers, and incomplete PEM armor are replaced.
    /// Source code such as `password: String` or `token = foo` is preserved
    /// byte-for-byte so reading a file can never corrupt identifiers into
    /// `[REDACTED]`.
    pub fn redact_file_content(input: &str, secrets: Option<&SecretScope>) -> String {
        crate::redact_as_read::hide_as_read(input, |projected| {
            Redactor::redact_file_content_raw(projected, secrets)
        })
    }

    fn redact_file_content_raw(input: &str, secrets: Option<&SecretScope>) -> String {
        Redactor::redact_structured_with_options(input, secrets, true).into_owned()
    }

    /// Redact file content for callers holding a [`Redactor`] value.
    #[allow(clippy::unused_self)]
    pub fn redact_file(&self, input: &str) -> String {
        Self::redact_file_content(input, None)
    }

    /// Replace the union of auth, configured-value, and credential-shape matches.
    ///
    /// When `redact_incomplete_pem` is set, incomplete PEM armor joins the union
    /// so a one-shot pass also replaces an unclosed private-key block; a
    /// streaming pass omits it so the caller can retain a still-growing block.
    fn redact_structured_with_options<'a>(
        input: &'a str,
        secrets: Option<&SecretScope>,
        redact_incomplete_pem: bool,
    ) -> Cow<'a, str> {
        Redactor::redact_structured_with_options_and_folded(input, secrets, redact_incomplete_pem).0
    }

    /// Structured redaction together with its reusable lazily folded source.
    fn redact_structured_with_options_and_folded<'a>(
        input: &'a str,
        secrets: Option<&SecretScope>,
        redact_incomplete_pem: bool,
    ) -> (Cow<'a, str>, FoldedText<'a>) {
        let mut folded = FoldedText {
            source: input,
            folded: None,
        };
        let scope_spans = secrets.map_or_else(Vec::new, |scope| scope.redaction_spans(input));
        // `redaction_spans` yields spans sorted by (start, end); coalescing
        // strictly overlapping ones into disjoint intervals up front lets the
        // scope-bearer overlap check below advance one monotonic cursor
        // instead of rescanning every span for each bearer token. Adjacent
        // spans stay separate so repeated distinct secrets keep one
        // `[REDACTED]` each.
        let mut merged_scope: Vec<(usize, usize)> = Vec::with_capacity(scope_spans.len());
        for &(start, end) in &scope_spans {
            match merged_scope.last_mut() {
                Some((_, previous_end)) if start < *previous_end => {
                    *previous_end = (*previous_end).max(end);
                }
                _ => merged_scope.push((start, end)),
            }
        }
        let mut spans = Vec::new();
        spans.extend(merged_scope.iter().copied());
        match VALUE_PATTERN_GATES.as_ref() {
            Some(gates) if gates.len() == VALUE_PATTERNS.len() => {
                for idx in gates.matches(input) {
                    spans.extend(
                        VALUE_PATTERNS[idx]
                            .find_iter(input)
                            .map(|found| (found.start(), found.end())),
                    );
                }
            }
            _ => {
                for pattern in VALUE_PATTERNS.iter() {
                    spans.extend(
                        pattern
                            .find_iter(input)
                            .map(|found| (found.start(), found.end())),
                    );
                }
            }
        }
        if input.contains("://")
            && input.contains('@')
            && let Some(pattern) = URL_USERINFO_PATTERN.as_ref()
        {
            for captures in pattern.captures_iter(input) {
                if let Some(credential) = captures.get(2) {
                    spans.push((credential.start(), credential.end()));
                }
            }
        }
        if redact_incomplete_pem
            && input.contains("-----BEGIN")
            && let Some(pattern) = INCOMPLETE_PEM_PATTERN.as_ref()
        {
            spans.extend(
                pattern
                    .find_iter(input)
                    .map(|found| (found.start(), found.end())),
            );
        }
        if folded.contains("bearer")
            && let Some(pattern) = BEARER_PATTERN.as_ref()
        {
            for captures in pattern.captures_iter(input) {
                if let Some(token) = captures.get(2) {
                    spans.push((token.start(), token.end()));
                }
            }
        }
        let has_authorization_separator = input.contains(':') || input.contains('=');
        if has_authorization_separator
            && folded.contains("authorization")
            && folded.contains("bearer")
            && let Some(pattern) = AUTH_BEARER_PATTERN.as_ref()
        {
            for captures in pattern.captures_iter(input) {
                if let Some(token) = captures.get(2) {
                    spans.push((token.start(), token.end()));
                }
            }
        }
        if has_authorization_separator
            && folded.contains("authorization")
            && folded.contains("basic")
            && let Some(pattern) = BASIC_AUTH_PATTERN.as_ref()
        {
            for captures in pattern.captures_iter(input) {
                if let Some(token) = captures.get(2) {
                    spans.push((token.start(), token.end()));
                }
            }
        }
        if folded.contains("cookie:")
            && let Some(pattern) = COOKIE_HEADER_PATTERN.as_ref()
        {
            for captures in pattern.captures_iter(input) {
                if let Some(cookie_pairs) = captures.get(2) {
                    spans.push((cookie_pairs.start(), cookie_pairs.end()));
                }
            }
        }
        // A bearer token that a scoped secret only partially covers (the scope
        // holds `mysecret`, the text says `Bearer mysecret_tail`) is redacted in
        // full, so no credential suffix survives behind the scoped prefix. The
        // merged scope intervals and the bearer matches both arrive sorted, so
        // one monotonic cursor decides every overlap in strict O(B + S) time.
        if !merged_scope.is_empty()
            && folded.contains("bearer")
            && let Some(pattern) = SCOPE_BEARER_PATTERN.as_ref()
        {
            let mut scope_idx = 0_usize;
            for captures in pattern.captures_iter(input) {
                let Some(token) = captures.get(1) else {
                    continue;
                };
                let (tok_start, tok_end) = (token.start(), token.end());
                while scope_idx < merged_scope.len() && merged_scope[scope_idx].1 <= tok_start {
                    scope_idx += 1;
                }
                if merged_scope
                    .get(scope_idx)
                    .is_some_and(|&(s_start, _)| s_start < tok_end)
                {
                    spans.push((tok_start, tok_end));
                }
            }
        }

        (replace_spans(input, spans), folded)
    }

    /// Shrink every surviving unclosed private-key PEM block to `[REDACTED]`.
    ///
    /// Applies only `INCOMPLETE_PEM_PATTERN`, without re-running the
    /// expansion heuristics of [`Redactor::redact_text`], for streaming
    /// callers that retained an incomplete block themselves and now finalize
    /// it. Every replacement is strictly shorter than the block it replaces,
    /// so the result never grows past a byte cap already applied to `input`.
    pub fn redact_incomplete_pem_blocks(input: &str) -> String {
        if !input.contains("-----BEGIN") {
            return input.to_owned();
        }
        match INCOMPLETE_PEM_PATTERN.as_ref() {
            Some(pattern) => pattern.replace_all(input, REDACTED).into_owned(),
            None => input.to_owned(),
        }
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

    /// Whether a write was refused because it would exceed the limit. Once set,
    /// every subsequent write is refused without changing the digest.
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
        if self.exceeded {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("digest input exceeds the {}-byte limit", self.limit),
            ));
        }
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

// ------------------------------------------------------- plain-value filtering

/// Type names a credential-named field can carry as a plain type annotation.
///
/// Ordered longest-first so leftmost-first regex alternations match `string`,
/// `integer`, and `boolean` completely rather than stopping at `str`, `int`,
/// or `bool`.
const PLAIN_TYPE_NAMES: &[&str] = &[
    "SecretBytes",
    "SecretStr",
    "bytearray",
    "boolean",
    "integer",
    "unknown",
    "string",
    "number",
    "object",
    "bytes",
    "float",
    "bool",
    "str",
    "int",
    "any",
];

/// Words that open a natural-language sentence after a credential-named field.
const SENTENCE_OPENERS: &[&str] = &[
    "a", "an", "the", "how", "what", "why", "when", "where", "who", "which", "can", "could",
    "should", "would", "do", "does", "did", "is", "are", "will", "i", "we", "you", "my", "our",
    "your", "it", "this", "that", "these", "there", "please", "if",
];

/// Common words that make a sentence read as a question rather than a passphrase.
const COMMON_WORDS: &[&str] = &[
    "a", "an", "the", "how", "what", "why", "when", "where", "who", "which", "can", "could",
    "should", "would", "do", "does", "did", "is", "are", "will", "i", "we", "you", "my", "our",
    "your", "it", "this", "that", "these", "there", "please", "if", "am", "be", "been", "was",
    "were", "has", "have", "had", "not", "no", "and", "or", "but", "to", "of", "in", "on", "at",
    "for", "from", "with", "by", "as", "so", "me", "us", "he", "she", "they", "them", "its", "his",
    "her", "their",
];

/// Compiled type-annotation pattern for a plain credential-named field.
///
/// The trailing line or statement boundary is checked by
/// [`plain_annotation_end`] because the `regex` crate has no lookahead.
static PLAIN_ANNOTATION_PATTERN: LazyLock<Option<Regex>> = LazyLock::new(|| {
    let type_name = PLAIN_TYPE_NAMES
        .iter()
        .copied()
        .map(regex::escape)
        .collect::<Vec<_>>()
        .join("|");
    let types =
        format!(r"(?:{type_name})(?:\[\])?(?:[ \t]*\|[ \t]*(?:{type_name}|None|null|undefined))*");
    Regex::new(&format!(
        r#"(?i)(?:{types}|(?:Optional|List|Array|Sequence|Mapped)[\[<]{types}[\]>])(?:[ \t]*=[ \t]*(?:None|null|undefined|""|''|\.\.\.))?"#
    ))
    .ok()
});

/// Compiled word pattern for a natural-language sentence word.
static PLAIN_WORD_PATTERN: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(r"\A(?:[A-Z]?[a-z]{1,19}|[A-Z]{1,5})(?:['\u{2019}][a-z]{1,2})?[,;:]?\z").ok()
});

/// Compiled attribute-path pattern: `settings.api_key`, letters only.
static PLAIN_ATTRIBUTE_PATH_PATTERN: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"\A[A-Za-z_]{1,40}(?:\.[A-Za-z_]{1,40}){1,6}\z").ok());

/// Compiled placeholder pattern: `xxx`, `***`, `changeme`, `<token>`, and friends.
static PLAIN_PLACEHOLDER_PATTERN: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)\A(?:(?:[a-z]{2,4}[-_])?(?:x{3,}|\*{3,}|\.{3}|\u{2026})",
        r"|change[-_]?me|replace[-_]?me|placeholder|redacted|todo",
        r"|<[a-z]+(?:[ _-][a-z]+)*>",
        r"|your[-_](?:[a-z]{1,12}[-_]){0,4}(?:key|token|password|secret|here))\z"
    ))
    .ok()
});

/// Whether a field name carries a secret keyword.
fn key_has_secret_keyword(key: &str) -> bool {
    let lowered = key.to_ascii_lowercase();
    ASSIGNMENT_GATE_WORDS
        .iter()
        .any(|word| lowered.contains(word))
}

/// Whether `value` is an environment or template reference, not a literal.
fn is_plain_reference_value(value: &str) -> bool {
    let trimmed = value.trim_matches(|ch| ch == '"' || ch == '\'');
    if let Some(inner) = trimmed
        .strip_prefix("${")
        .and_then(|rest| rest.strip_suffix('}'))
    {
        return !inner.is_empty() && !inner.contains('}');
    }
    if let Some(inner) = trimmed
        .strip_prefix("$(")
        .and_then(|rest| rest.strip_suffix(')'))
    {
        return !inner.is_empty();
    }
    if let Some(inner) = trimmed
        .strip_prefix("{{")
        .and_then(|rest| rest.strip_suffix("}}"))
    {
        return !inner.is_empty() && !inner.contains('}');
    }
    if let Some(inner) = trimmed
        .strip_prefix('%')
        .and_then(|rest| rest.strip_suffix('%'))
    {
        return !inner.is_empty() && !inner.contains('%');
    }
    if let Some(inner) = trimmed.strip_prefix('$') {
        return !inner.is_empty()
            && inner
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.' | '-'));
    }
    false
}

/// Whether a URL userinfo password is a documentation placeholder.
fn is_userinfo_placeholder(value: &str) -> bool {
    let lowered = value.to_ascii_lowercase();
    matches!(
        lowered.as_str(),
        "password"
            | "pass"
            | "passwd"
            | "secret"
            | "token"
            | "apikey"
            | "api_key"
            | "api-key"
            | "changeme"
            | "change-me"
            | "change_me"
            | "placeholder"
            | "redacted"
            | "todo"
            | "xxx"
            | "***"
            | "your_password"
            | "your_token"
            | "your_api_key"
            | "none"
            | "null"
    ) || value.chars().all(|ch| ch == 'x' || ch == 'X' || ch == '*')
}

/// Whether `value` plainly holds no credential for the field named `key`.
fn is_plain_credential_value(key: &str, value: &str) -> bool {
    if value.eq_ignore_ascii_case(key)
        || PLAIN_PLACEHOLDER_PATTERN
            .as_ref()
            .is_some_and(|pattern| pattern.is_match(value))
    {
        return true;
    }
    // ODBC also uses single braces to delimit literal passwords.
    if value.starts_with('{')
        && (value.chars().any(char::is_numeric)
            || !key_has_secret_keyword(
                value
                    .trim_matches(['{', '}'])
                    .rsplit('.')
                    .next()
                    .unwrap_or_default(),
            ))
    {
        return false;
    }
    if (value.starts_with('$') || value.starts_with('{') || value.starts_with('%'))
        && is_plain_reference_value(value)
    {
        return true;
    }
    PLAIN_ATTRIBUTE_PATH_PATTERN
        .as_ref()
        .is_some_and(|pattern| pattern.is_match(value))
        && key_has_secret_keyword(value.rsplit('.').next().unwrap_or_default())
}

/// End of a plain type annotation at `start`, or `None` when the text after it
/// is not a line or statement boundary.
fn plain_annotation_end(text: &str, start: usize) -> Option<usize> {
    let pattern = PLAIN_ANNOTATION_PATTERN.as_ref()?;
    let matched = pattern.find_at(text, start)?;
    if matched.start() != start {
        return None;
    }
    let end = matched.end();
    let rest = text.get(end..)?;
    let trimmed = rest.trim_start_matches([' ', '\t']);
    if trimmed.is_empty() {
        return Some(end);
    }
    let first = trimmed.chars().next()?;
    if matches!(first, ';' | ',' | ')' | '}' | ']' | '#' | '\n' | '\r') {
        return Some(end);
    }
    trimmed.starts_with("//").then_some(end)
}

/// End of a natural-language sentence at `start`, or `None`.
///
/// Port of upstream `_SENTENCE_RE`: a run of up to 300 characters that are
/// not a newline or sentence punctuation, closed by its punctuation or the
/// end of its line.
fn plain_sentence_end(text: &str, start: usize) -> Option<usize> {
    let rest = text.get(start..)?;
    let mut body_end = 0_usize;
    for (count, (offset, ch)) in rest.char_indices().enumerate() {
        if ch == '\n' || matches!(ch, '.' | '?' | '!') || count >= 300 {
            break;
        }
        body_end = offset + ch.len_utf8();
    }
    if body_end == 0 {
        return None;
    }
    let mut punct_end = body_end;
    for (offset, ch) in rest[body_end..].char_indices() {
        if matches!(ch, '.' | '?' | '!') {
            punct_end = body_end + offset + ch.len_utf8();
        } else {
            break;
        }
    }
    let after = &rest[punct_end..];
    let next = after.chars().next();
    let at_line_end = next.is_none_or(|ch| ch == '\n' || ch == '\r');
    let has_punct = punct_end > body_end;
    if has_punct && (at_line_end || next.is_some_and(char::is_whitespace)) {
        return Some(start + punct_end);
    }
    if !has_punct && at_line_end {
        return Some(start + body_end);
    }
    None
}

/// Whether `text` is a natural-language sentence, not a passphrase.
fn is_plain_sentence(text: &str) -> bool {
    let trimmed = text.trim_end_matches(['.', '?', '!', ' ', '\t', '\r']);
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.len() < 3 {
        return false;
    }
    let bare: Vec<String> = words
        .iter()
        .map(|word| word.trim_end_matches([',', ';', ':']).to_ascii_lowercase())
        .collect();
    if !SENTENCE_OPENERS.contains(&bare[0].as_str()) {
        return false;
    }
    if !words.iter().all(|word| {
        PLAIN_WORD_PATTERN
            .as_ref()
            .is_some_and(|pattern| pattern.is_match(word))
    }) {
        return false;
    }
    if matches!(bare[bare.len() - 2].as_str(), "is" | "was" | "be")
        && !COMMON_WORDS.contains(&bare[bare.len() - 1].as_str())
    {
        return false;
    }
    bare.iter()
        .filter(|word| COMMON_WORDS.contains(&word.as_str()))
        .count()
        >= 2
}

/// One credential-field value match, mirroring upstream `_VALUE_RE`.
struct PlainValueMatch {
    /// Byte offset just past the matched value.
    end: usize,
    /// The closing quote when the value was quoted.
    quote: Option<char>,
    /// The quoted content, or the full match when unquoted.
    inner: String,
}

/// End of an angle-bracket placeholder value in `rest`.
fn plain_angle_value_end(rest: &str) -> Option<usize> {
    for (count, (offset, ch)) in rest[1..].char_indices().enumerate() {
        if ch == '>' {
            return (count >= 1).then_some(1 + offset + 1);
        }
        if !(ch.is_ascii_alphabetic() || matches!(ch, ' ' | '_' | '-')) || count >= 40 {
            return None;
        }
    }
    None
}

/// End of a braced reference value in `rest`, starting at `brace_start`.
fn plain_brace_value_end(rest: &str, brace_start: usize) -> Option<usize> {
    for (count, (offset, ch)) in rest[brace_start + 1..].char_indices().enumerate() {
        if ch == '}' {
            return Some(brace_start + 1 + offset + 1);
        }
        if ch.is_whitespace() || matches!(ch, '{' | '}') || count >= 200 {
            return None;
        }
    }
    None
}

/// Match one credential-field value at `start`.
fn plain_value_match(text: &str, start: usize) -> Option<PlainValueMatch> {
    let rest = text.get(start..)?;
    let bytes = rest.as_bytes();
    // Quoted value: a quote, up to 200 non-quote/non-newline characters, and
    // the same quote again. The content is possessive: an unterminated quote
    // falls through to the unquoted alternative, which excludes quotes and so
    // matches empty here.
    if let Some(&quote) = bytes.first()
        && (quote == b'"' || quote == b'\'')
    {
        let quote_char = quote as char;
        let mut content_end = 1_usize;
        for (count, (offset, ch)) in rest[1..].char_indices().enumerate() {
            if ch == '"' || ch == '\'' || ch == '\n' || count >= 200 {
                break;
            }
            content_end = 1 + offset + ch.len_utf8();
        }
        if bytes.get(content_end) == Some(&quote) {
            return Some(PlainValueMatch {
                end: start + content_end + 1,
                quote: Some(quote_char),
                inner: rest[1..content_end].to_owned(),
            });
        }
        return Some(PlainValueMatch {
            end: start,
            quote: None,
            inner: String::new(),
        });
    }
    // Angle-bracket placeholder: <[A-Za-z _-]{1,40}>.
    if bytes.first() == Some(&b'<')
        && let Some(end) = plain_angle_value_end(rest)
    {
        return Some(PlainValueMatch {
            end: start + end,
            quote: None,
            inner: rest[..end].to_owned(),
        });
    }
    // Braced reference: \$?\{[^\s{}]{0,200}+\}.
    let mut brace_start = 0_usize;
    if bytes.first() == Some(&b'$') {
        brace_start = 1;
    }
    if bytes.get(brace_start) == Some(&b'{')
        && let Some(end) = plain_brace_value_end(rest, brace_start)
    {
        return Some(PlainValueMatch {
            end: start + end,
            quote: None,
            inner: rest[..end].to_owned(),
        });
    }
    // Unquoted value: up to 200 characters that are not whitespace, quotes,
    // backticks, or structural delimiters. Can be empty.
    let mut content_end = 0_usize;
    for (count, (offset, ch)) in rest.char_indices().enumerate() {
        if ch.is_whitespace()
            || matches!(ch, '"' | '\'' | '`' | ',' | ';' | '&' | ')' | ']' | '}')
            || count >= 200
        {
            break;
        }
        content_end = offset + ch.len_utf8();
    }
    Some(PlainValueMatch {
        end: start + content_end,
        quote: None,
        inner: rest[..content_end].to_owned(),
    })
}

/// Whether the text after a value ends the field, mirroring `_VALUE_END_RE`
/// and `_LINE_END_RE`.
fn plain_value_end_ok(text: &str, pos: usize, ends_line: bool) -> bool {
    let rest = text.get(pos..).unwrap_or_default();
    let mut cursor = 0_usize;
    for (offset, ch) in rest.char_indices() {
        if matches!(ch, '"' | '\'' | '`' | ')' | ']' | '}' | ',' | ';') {
            cursor = offset + ch.len_utf8();
        } else {
            break;
        }
    }
    let tail = &rest[cursor..];
    if ends_line {
        let trimmed = tail.trim_start_matches([' ', '\t', '\r']);
        return trimmed.is_empty() || trimmed.starts_with('\n');
    }
    let next = tail.chars().next();
    if next.is_none_or(char::is_whitespace) {
        return true;
    }
    if let Some(after_amp) = tail.strip_prefix('&') {
        let mut word_end = 0_usize;
        for (offset, ch) in after_amp.char_indices() {
            if ch.is_alphanumeric() || matches!(ch, '_' | '.' | '-') {
                word_end = offset + ch.len_utf8();
            } else {
                break;
            }
        }
        if word_end > 0 && after_amp.as_bytes().get(word_end) == Some(&b'=') {
            return true;
        }
    }
    false
}

/// Whether `text` opens an ALL_CAPS assignment (`DB_PASSWORD=`), which is not
/// a pasted value.
fn is_all_caps_assignment(text: &str) -> bool {
    let bytes = text.as_bytes();
    let Some(&first) = bytes.first() else {
        return false;
    };
    if !(first.is_ascii_uppercase() || first == b'_') {
        return false;
    }
    let mut cursor = 1_usize;
    while cursor < bytes.len()
        && (bytes[cursor].is_ascii_uppercase()
            || bytes[cursor].is_ascii_digit()
            || bytes[cursor] == b'_')
    {
        cursor += 1;
    }
    bytes.get(cursor) == Some(&b'=') && bytes.get(cursor + 1) != Some(&b'=')
}

/// Whether `text` opens a mixed-case assignment with a value (`Key=value`),
/// which is not a pasted value.
fn is_mixed_assignment(text: &str) -> bool {
    let bytes = text.as_bytes();
    let Some(&first) = bytes.first() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    let mut cursor = 1_usize;
    while cursor < bytes.len()
        && (bytes[cursor].is_ascii_alphanumeric() || matches!(bytes[cursor], b'_' | b'.' | b'-'))
    {
        cursor += 1;
    }
    let equals_start = cursor;
    while bytes.get(cursor) == Some(&b'=') {
        cursor += 1;
    }
    if cursor == equals_start {
        return false;
    }
    bytes
        .get(cursor)
        .is_some_and(|&byte| byte != b'=' && !byte.is_ascii_whitespace())
}

/// Whether the line below an empty field is a pasted value, not a comment or
/// another assignment.
fn plain_pasted_below(text: &str, pos: usize) -> bool {
    let rest = text.get(pos..).unwrap_or_default();
    let mut cursor = 0_usize;
    for (offset, ch) in rest.char_indices() {
        if matches!(ch, ' ' | '\t' | '\r') {
            cursor = offset + ch.len_utf8();
        } else {
            break;
        }
    }
    if !rest
        .get(cursor..)
        .is_some_and(|tail| tail.starts_with('\n'))
    {
        return false;
    }
    cursor += 1;
    let mut whitespace_end = cursor;
    while let Some(ch) = rest
        .get(whitespace_end..)
        .and_then(|tail| tail.chars().next())
    {
        if ch.is_whitespace() {
            whitespace_end += ch.len_utf8();
        } else {
            break;
        }
    }
    let after_ws = rest.get(whitespace_end..).unwrap_or_default();
    if after_ws.starts_with('#') {
        return false;
    }
    if is_all_caps_assignment(after_ws) || is_mixed_assignment(after_ws) {
        return false;
    }
    let mut nonspace_end = 0_usize;
    for (offset, ch) in after_ws.char_indices() {
        if ch.is_whitespace() {
            break;
        }
        nonspace_end = offset + ch.len_utf8();
    }
    if nonspace_end == 0 {
        return false;
    }
    let tail = after_ws.get(nonspace_end..).unwrap_or_default();
    let trimmed = tail.trim_start_matches([' ', '\t', '\r']);
    trimmed.is_empty() || trimmed.starts_with('\n')
}

/// One credential-named field match, mirroring upstream `_FIELD_RE`.
struct PlainFieldMatch {
    /// Byte offset of the key start.
    start: usize,
    /// Byte offset just past the separator (the value start).
    end: usize,
    /// The field name.
    key: String,
    /// The quote after the key, when present.
    kq: Option<char>,
    /// Whether the separator is a colon.
    colon: bool,
}

/// Match one credential field at `start`, or `None` when the key is not
/// followed by a separator.
fn plain_field_at(text: &str, start: usize) -> Option<PlainFieldMatch> {
    let bytes = text.as_bytes();
    let mut key_end = start + 1;
    let mut extra = 0_usize;
    while key_end < bytes.len() && extra < 63 {
        let ch = text[key_end..].chars().next()?;
        if ch.is_alphanumeric() || matches!(ch, '_' | '.' | '-') {
            key_end += ch.len_utf8();
            extra += 1;
        } else {
            break;
        }
    }
    let key = text.get(start..key_end)?.to_owned();
    let mut quote_end = key_end;
    let kq = bytes.get(quote_end).and_then(|&byte| match byte {
        b'"' => Some('"'),
        b'\'' => Some('\''),
        _ => None,
    });
    if kq.is_some() {
        quote_end += 1;
    }
    let mut sep_end = quote_end;
    while sep_end < bytes.len() && matches!(bytes[sep_end], b' ' | b'\t') {
        sep_end += 1;
    }
    let sep_char = *bytes.get(sep_end)?;
    let is_separator = match sep_char {
        b'=' => !matches!(bytes.get(sep_end + 1), Some(&b'=' | &b'>' | &b'~')),
        b':' => !matches!(bytes.get(sep_end + 1), Some(&b':' | &b'/')),
        _ => false,
    };
    if !is_separator {
        return None;
    }
    sep_end += 1;
    while sep_end < bytes.len() && matches!(bytes[sep_end], b' ' | b'\t') {
        sep_end += 1;
    }
    Some(PlainFieldMatch {
        start,
        end: sep_end,
        key,
        kq,
        colon: sep_char == b':',
    })
}

/// Find the next credential field at or after `from`.
fn find_plain_field(text: &str, from: usize) -> Option<PlainFieldMatch> {
    let bytes = text.as_bytes();
    let mut cursor = from;
    let mut previous: Option<char> = if from == 0 {
        None
    } else {
        text[..from].chars().next_back()
    };
    while cursor < bytes.len() {
        let ch = text[cursor..].chars().next()?;
        if ch.is_ascii_alphabetic() || ch == '_' {
            let preceded_ok = previous
                .is_none_or(|prev| !(prev.is_alphanumeric() || matches!(prev, '_' | '.' | '-')));
            if preceded_ok && let Some(field) = plain_field_at(text, cursor) {
                return Some(field);
            }
        }
        previous = Some(ch);
        cursor += ch.len_utf8();
    }
    None
}

/// Where the plain value of a field ends, or `None` when the value may be a
/// credential.
fn plain_value_end(text: &str, field: &PlainFieldMatch) -> Option<usize> {
    let start = field.end;
    let colon = field.colon;
    if colon && let Some(end) = plain_annotation_end(text, start) {
        return Some(end);
    }
    if colon
        && let Some(end) = plain_sentence_end(text, start)
        && is_plain_sentence(&text[start..end])
    {
        return Some(end);
    }
    let value = plain_value_match(text, start)?;
    let ends_line = colon && field.kq.is_none();
    if !plain_value_end_ok(text, value.end, ends_line) {
        return None;
    }
    if value.inner.is_empty() {
        let following = text.get(value.end..).and_then(|rest| rest.chars().next());
        if following.is_some_and(|ch| ch.is_whitespace() && ch != '\r' && ch != '\n') {
            return None;
        }
        let pasted_below = value.quote.is_none() && plain_pasted_below(text, value.end);
        return if pasted_below { None } else { Some(value.end) };
    }
    if is_plain_credential_value(&field.key, &value.inner) {
        Some(value.end)
    } else {
        None
    }
}

/// End of the SSH account name and `@` in `rest`.
fn ssh_account_end(rest: &str) -> Option<usize> {
    let bytes = rest.as_bytes();
    let &first = bytes.first()?;
    if !(first.is_ascii_lowercase() || first == b'_') {
        return None;
    }
    let mut cursor = 1_usize;
    let mut name_chars = 1_usize;
    while cursor < bytes.len() && name_chars <= 20 {
        let byte = bytes[cursor];
        if byte.is_ascii_lowercase() || matches!(byte, b'_' | b'.' | b'-') {
            cursor += 1;
            name_chars += 1;
        } else {
            break;
        }
    }
    let mut digits = 0_usize;
    while cursor < bytes.len() && digits < 3 && bytes[cursor].is_ascii_digit() {
        cursor += 1;
        digits += 1;
    }
    (bytes.get(cursor) == Some(&b'@')).then_some(cursor + 1)
}

/// Remove the account name from SSH URLs: SSH signs in with a key, so the
/// name before `@` is an account, not a credential.
fn strip_ssh_account_users(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut cursor = 0_usize;
    let mut search = 0_usize;
    while let Some(relative) = text[search..].find("ssh://") {
        let scheme_start = search + relative;
        let (match_start, scheme_end) =
            if scheme_start >= 4 && text[..scheme_start].ends_with("git+") {
                (scheme_start - 4, scheme_start + "ssh://".len())
            } else {
                (scheme_start, scheme_start + "ssh://".len())
            };
        let preceded_ok = match_start == 0
            || text[..match_start]
                .chars()
                .next_back()
                .is_none_or(|previous| {
                    !(previous.is_alphanumeric() || matches!(previous, '_' | '+' | '.' | '-'))
                });
        if !preceded_ok {
            search = scheme_start + 1;
            continue;
        }
        let rest = text.get(scheme_end..).unwrap_or_default();
        let Some(user_end) = ssh_account_end(rest) else {
            search = scheme_start + 1;
            continue;
        };
        let after_at = rest.get(user_end..).unwrap_or_default();
        let next = after_at.chars().next();
        if !next.is_some_and(|ch| !ch.is_whitespace() && ch != '@' && ch != '/') {
            search = scheme_start + 1;
            continue;
        }
        output.push_str(&text[cursor..match_start]);
        output.push_str(&text[match_start..scheme_end]);
        cursor = scheme_end + user_end;
        search = scheme_end;
    }
    output.push_str(&text[cursor..]);
    output
}

/// The userinfo end and password of a URL authority in `rest`.
fn url_password_userinfo(rest: &str) -> Option<(usize, String)> {
    let bytes = rest.as_bytes();
    let mut cursor = 0_usize;
    if let Some(&first) = bytes.first()
        && (first.is_ascii_alphabetic() || first == b'_')
    {
        let mut name_chars = 1_usize;
        cursor = 1;
        while cursor < bytes.len() && name_chars <= 20 {
            let byte = bytes[cursor];
            if byte.is_ascii_alphabetic() || matches!(byte, b'_' | b'.' | b'-') {
                cursor += 1;
                name_chars += 1;
            } else {
                break;
            }
        }
        let mut digits = 0_usize;
        while cursor < bytes.len() && digits < 3 && bytes[cursor].is_ascii_digit() {
            cursor += 1;
            digits += 1;
        }
    }
    if bytes.get(cursor) != Some(&b':') {
        return None;
    }
    cursor += 1;
    let password_start = cursor;
    let mut password_end = cursor;
    let mut count = 0_usize;
    for (offset, ch) in rest[cursor..].char_indices() {
        if ch.is_whitespace() || matches!(ch, '/' | '?' | '#' | '@' | ':') {
            break;
        }
        if count >= 60 {
            break;
        }
        password_end = cursor + offset + ch.len_utf8();
        count += 1;
    }
    if count == 0 || bytes.get(password_end) != Some(&b'@') {
        return None;
    }
    Some((
        password_end + 1,
        rest[password_start..password_end].to_owned(),
    ))
}

/// Remove URL passwords that are placeholders: docs name the password instead
/// of filling it in. Real tokens in URL usernames stay.
fn strip_placeholder_url_passwords(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut cursor = 0_usize;
    let mut search = 0_usize;
    while let Some(relative) = text[search..].find("://") {
        let scheme_end = search + relative + 3;
        let rest = text.get(scheme_end..).unwrap_or_default();
        let Some((userinfo_end, password)) = url_password_userinfo(rest) else {
            search = scheme_end;
            continue;
        };
        if is_userinfo_placeholder(&password)
            || PLAIN_PLACEHOLDER_PATTERN
                .as_ref()
                .is_some_and(|pattern| pattern.is_match(&password))
        {
            output.push_str(&text[cursor..scheme_end]);
            cursor = scheme_end + userinfo_end;
        }
        search = scheme_end;
    }
    output.push_str(&text[cursor..]);
    output
}

/// `text` without its credential-named fields that plainly hold no credential.
///
/// Port of upstream `agent/redaction/plain_values.py` (`drop_plain_fields`).
/// The redactor masks by field name, so ordinary code and questions that
/// mention `password: str` or `API_KEY=` would otherwise be hidden from
/// prompt history. This removes the fields a reader can tell hold no
/// credential; the redactor judges what is left. Anything not recognized here
/// still counts as a credential.
#[must_use]
pub fn drop_plain_credential_fields(text: &str) -> String {
    let mut kept = String::with_capacity(text.len());
    let mut pos = 0_usize;
    while let Some(field) = find_plain_field(text, pos) {
        let end = key_has_secret_keyword(&field.key)
            .then(|| plain_value_end(text, &field))
            .flatten();
        kept.push_str(&text[pos..field.start]);
        if let Some(end) = end {
            if let Some(quote) = field.kq {
                kept.push('x');
                kept.push(quote);
            } else {
                kept.push_str("x=x");
            }
            pos = end;
        } else {
            kept.push_str(&text[field.start..field.end]);
            pos = field.end;
        }
    }
    kept.push_str(&text[pos..]);
    let without_ssh = strip_ssh_account_users(&kept);
    strip_placeholder_url_passwords(&without_ssh)
}

/// Whether `text` carries a redactable credential shape after plain fields
/// are dropped.
///
/// Port of upstream `gateway/session_prompt_history.py` (`_carries_credential`).
/// The redaction runs unconditionally, ignoring the user's redaction opt-out:
/// a prompt that only looks like a credential is left out of history too.
#[must_use]
pub fn prompt_carries_credential(text: &str) -> bool {
    let masked = |value: &str| Redactor::redact_text(value, None) != value;
    masked(text) && masked(&drop_plain_credential_fields(text))
}

/// Create or tighten a prompt-history file to owner-only permissions.
///
/// Port of upstream `gateway/session_prompt_history.py` (`_ensure_owner_only`).
/// A home its group shares and closes to everyone else (setgid, the NixOS
/// module's 2770) keeps its modes: other members use this file too. In a 2755
/// home anyone could read it, so there it is tightened.
///
/// # Errors
///
/// Returns an I/O error when the file cannot be created or its permissions
/// cannot be read or tightened.
pub fn ensure_owner_only_history_file(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        if let Ok(home) = std::fs::metadata(parent) {
            let mode = home.permissions().mode();
            // S_ISGID (0o2000) set and no world permission (S_IRWXO, 0o007):
            // a group-shared home whose members use this file too.
            if mode & 0o2000 != 0 && mode.trailing_zeros() >= 3 {
                return Ok(());
            }
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;

        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .open(path)?
            .flush()?;
    }
    #[cfg(not(unix))]
    {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?
            .flush()?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        if let Ok(metadata) = std::fs::metadata(path)
            && metadata.permissions().mode() & 0o077 != 0
        {
            let mut permissions = metadata.permissions();
            permissions.set_mode(0o600);
            std::fs::set_permissions(path, permissions)?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Wave 63A: hardened key-name classification, quoted-authorization masking,
// review-copy masking, terminal env-dump classification, and tool-result key
// shapes. The scanners are hand-written: the `regex` crate has no lookahead or
// possessive quantifiers, and the upstream patterns lean on both.
// ---------------------------------------------------------------------------

/// Exact key names the Python-repr pass masks whatever their value looks like.
const PYTHON_REPR_SECRET_KEYS: &[&str] = &[
    "access_token",
    "api_key",
    "apikey",
    "auth_key",
    "auth_token",
    "bearer",
    "client_key_data",
    "key_material",
    "passphrase",
    "passwd",
    "password",
    "private_key",
    "raw_secret",
    "refresh_token",
    "secret",
    "secret_input",
    "secret_key",
    "secret_value",
    "token",
];

/// Credential suffixes that make a longer Python-repr key name a secret.
const PYTHON_REPR_CREDENTIAL_SUFFIXES: &[&str] = &[
    "apikey",
    "api_key",
    "token",
    "secret",
    "password",
    "passwd",
    "credential",
    "credentials",
    "bearer",
];

/// Credential words that make a qualified `...key` name a secret.
const KEY_SECRET_QUALIFIER_WORDS: &[&str] = &[
    "access",
    "encrypt",
    "encryption",
    "hmac",
    "master",
    "private",
    "secret",
    "signing",
    "symmetric",
];

/// Vendor key prefixes that name a credential on sight.
const SECRET_VALUE_PREFIXES: &[&str] = &[
    "sk-",
    "AIzaSy",
    "github_pat_",
    "AKIA",
    "xoxd",
    "xoxe.xox",
    "glpat-",
    "npm_",
    "hf_",
    "pk-lf-",
    "sk-lf-",
    "gsk_",
    "pplx-",
    "xai-",
    "whsec_",
    "sbp_",
    "sk_live_",
    "rk_live_",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
];

/// Whether `text` opens with a credential shape a vendor names.
#[must_use]
pub fn has_secret_prefix(text: &str) -> bool {
    SECRET_VALUE_PREFIXES
        .iter()
        .any(|prefix| text.starts_with(prefix))
}

/// Split a credential field name into lowercase words, including camelCase
/// boundaries (`secretValue` becomes `secret value`).
#[must_use]
pub fn key_name_words(name: &str) -> Vec<String> {
    let characters: Vec<char> = name.chars().collect();
    let mut spaced = String::with_capacity(name.len() + 8);
    for (index, character) in characters.iter().copied().enumerate() {
        if index > 0 {
            let previous = characters[index - 1];
            let next = characters.get(index + 1).copied();
            let boundary = ((previous.is_ascii_lowercase() || previous.is_ascii_digit())
                && character.is_ascii_uppercase())
                || (previous.is_ascii_uppercase()
                    && character.is_ascii_uppercase()
                    && next.is_some_and(|value| value.is_ascii_lowercase()))
                || (previous.is_ascii_alphabetic() && character.is_ascii_digit());
            if boundary {
                spaced.push(' ');
            }
        }
        spaced.push(character);
    }
    spaced
        .split(|character: char| !character.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

/// Whether a `...key` name carries a qualifier that makes it a secret.
///
/// Glued spellings count (`privatekey`, `secret_accesskey`); a bare
/// `accesskey` is an HTML attribute and stays readable, and so do `hotkey`,
/// `key_id`, and `public_key`.
#[must_use]
pub fn is_qualified_key_name(key: &str) -> bool {
    let words = key_name_words(key);
    let Some((last, prefix)) = words.split_last() else {
        return false;
    };
    if last == "key" {
        return prefix
            .iter()
            .any(|word| KEY_SECRET_QUALIFIER_WORDS.contains(&word.as_str()));
    }
    last.ends_with("key")
        && KEY_SECRET_QUALIFIER_WORDS
            .iter()
            .filter(|qualifier| **qualifier != "access")
            .any(|qualifier| {
                last.contains(*qualifier)
                    || (last == "accesskey" && prefix.iter().any(|word| word == qualifier))
            })
}

/// Whether `key` names a secret in a Python-repr diagnostic, however its words
/// are joined (`secretValue`, `authBearer`).
#[must_use]
pub fn is_python_repr_secret_key(key: &str) -> bool {
    let folded = key.to_ascii_lowercase();
    if PYTHON_REPR_SECRET_KEYS.contains(&folded.as_str()) {
        return true;
    }
    if PYTHON_REPR_CREDENTIAL_SUFFIXES
        .iter()
        .any(|suffix| folded.ends_with(suffix))
    {
        return true;
    }
    let glued = key_name_words(key).join("_");
    if PYTHON_REPR_SECRET_KEYS.contains(&glued.as_str()) {
        return true;
    }
    is_qualified_key_name(key)
}

/// Whether a quoted JSON key name holds a credential value.
fn is_json_credential_key_name(name: &str) -> bool {
    let folded = name.to_ascii_lowercase();
    if folded == "pwd" || folded.ends_with("_pwd") {
        return true;
    }
    if matches!(
        folded.as_str(),
        "token"
            | "secret"
            | "password"
            | "pgpassword"
            | "mysql_pwd"
            | "sshpass"
            | "access_token"
            | "refresh_token"
            | "auth_token"
            | "bearer"
            | "secret_value"
            | "raw_secret"
            | "secret_input"
            | "apikey"
            | "api_key"
            | "keymaterial"
            | "key_material"
            | "key-material"
            | "key.material"
            | "clientkeydata"
            | "client_key_data"
            | "client-key-data"
            | "client.key.data"
    ) {
        return true;
    }
    is_qualified_key_name(&folded)
}

/// The value opening quote of the next quoted credential key name, searching
/// from `from`.
fn json_field_key_at(text: &str, from: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut at = from;
    while at < bytes.len() {
        if bytes[at] != b'"' {
            at += 1;
            continue;
        }
        let close = text[at + 1..].find('"').map(|found| at + 1 + found)?;
        if !is_json_credential_key_name(&text[at + 1..close]) {
            at += 1;
            continue;
        }
        let mut cursor = close + 1;
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        if bytes.get(cursor) != Some(&b':') {
            at += 1;
            continue;
        }
        cursor += 1;
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        if bytes.get(cursor) == Some(&b'"') {
            return Some(cursor + 1);
        }
        at += 1;
    }
    None
}

/// Where the JSON string value opening at `value_start` ends.
///
/// The escape-aware reading ends the value at its closing quote when a JSON
/// delimiter follows it; otherwise the value is the run up to the first quote
/// byte, so `"C:\"` (not JSON) still ends at its first quote.
fn json_field_value_end(text: &str, value_start: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut at = value_start;
    let mut escaped = false;
    let mut first_quote_byte = None;
    while at < bytes.len() {
        let byte = bytes[at];
        if escaped {
            escaped = false;
            if byte == b'"' && first_quote_byte.is_none() {
                first_quote_byte = Some(at);
            }
            at += 1;
            continue;
        }
        match byte {
            b'\\' => escaped = true,
            b'"' => {
                let mut after = at + 1;
                while after < bytes.len() && bytes[after].is_ascii_whitespace() {
                    after += 1;
                }
                if after >= bytes.len() || matches!(bytes[after], b',' | b'}' | b']') {
                    return Some(at);
                }
                break;
            }
            _ => {}
        }
        at += 1;
    }
    first_quote_byte.or_else(|| (value_start..bytes.len()).find(|&index| bytes[index] == b'"'))
}

/// Redact the string values of quoted JSON credential fields.
///
/// `{"apiKey": "value", "token": "value"}`: the key may be quoted, an escaped
/// quote inside the value never ends it, and a value with no JSON delimiter
/// behind its first quote ends there. `key_material` and its punctuated and
/// glued spellings are credential names, as is every qualified `...key` name.
#[must_use]
pub fn redact_json_credential_fields(text: &str) -> String {
    let mut spans = Vec::new();
    let mut at = 0usize;
    while let Some(value_start) = json_field_key_at(text, at) {
        match json_field_value_end(text, value_start) {
            Some(value_end) => {
                spans.push((value_start, value_end));
                at = value_end + 1;
            }
            None => break,
        }
    }
    replace_spans(text, spans).into_owned()
}

/// Mask Authorization credentials, including the quoted JSON, HAR/Postman, and
/// JS/YAML forms the raw-header rules stop at.
///
/// References (shell and env reads, template and CI expressions), samples, and
/// prose stay readable.
#[must_use]
pub fn redact_authorization_headers(text: &str) -> String {
    if !text.to_ascii_lowercase().contains("authorization") {
        return text.to_owned();
    }
    let mut spans = Vec::new();
    if let Some(pattern) = AUTH_BEARER_PATTERN.as_ref() {
        for captures in pattern.captures_iter(text) {
            if let Some(token) = captures.get(2)
                && !is_authorization_reference_value(authorization_value_window(
                    text,
                    token.start(),
                ))
            {
                spans.push((token.start(), token.end()));
            }
        }
    }
    if let Some(pattern) = BASIC_AUTH_PATTERN.as_ref() {
        for captures in pattern.captures_iter(text) {
            if let Some(token) = captures.get(2)
                && !is_authorization_reference_value(authorization_value_window(
                    text,
                    token.start(),
                ))
            {
                spans.push((token.start(), token.end()));
            }
        }
    }
    spans.extend(quoted_authorization_edits(text));
    replace_spans(text, spans).into_owned()
}

/// A credential value's whole spelling, from `start` to the next blank or
/// quote, keeping `$( ... )` together: a reference such as `${API_TOKEN}` is
/// judged as a whole, not by the fragment the raw-header token caught.
fn authorization_value_window(text: &str, start: usize) -> &str {
    let bytes = text.as_bytes();
    let mut end = start;
    let mut depth = 0usize;
    while end < bytes.len() {
        let byte = bytes[end];
        if byte == b'(' {
            depth += 1;
        } else if byte == b')' {
            if depth == 0 {
                break;
            }
            depth -= 1;
        } else if depth == 0
            && (byte.is_ascii_whitespace() || matches!(byte, b'"' | b'\'' | b',' | b';'))
        {
            break;
        }
        end += 1;
    }
    &text[start..end]
}

/// The value spans of quoted Authorization credentials in `text`.
fn quoted_authorization_edits(text: &str) -> Vec<(usize, usize)> {
    let mut spans = quoted_authorization_colon_pairs(text);
    spans.extend(quoted_authorization_name_value_pairs(text));
    spans
}

/// Whether `byte` can be part of a header or field name word.
fn is_word_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-'
}

/// A quoted string's content span and the byte just past its closing quote.
///
/// A quote preceded by a backslash opens the escaped form used when JSON is
/// carried inside another string (`\"Authorization\"`), whose closing quote is
/// likewise preceded by a backslash. Inside a plainly opened quote a backslash
/// keeps the JSON escape reading.
fn quoted_string_span_at(text: &str, at: usize) -> Option<(usize, usize, usize)> {
    let bytes = text.as_bytes();
    match bytes.get(at) {
        Some(b'"') => {
            let escaped_open = at > 0 && bytes[at - 1] == b'\\';
            let mut cursor = at + 1;
            while cursor < bytes.len() {
                if escaped_open {
                    if bytes[cursor] == b'\\' && bytes.get(cursor + 1) == Some(&b'"') {
                        return Some((at + 1, cursor, cursor + 2));
                    }
                } else {
                    if bytes[cursor] == b'\\' {
                        cursor += 2;
                        continue;
                    }
                    if bytes[cursor] == b'"' {
                        return Some((at + 1, cursor, cursor + 1));
                    }
                }
                cursor += 1;
            }
            None
        }
        Some(b'\'') => {
            let close = text[at + 1..].find('\'')? + at + 1;
            Some((at + 1, close, close + 1))
        }
        _ => None,
    }
}

/// `Authorization:` (or `=`) followed by a quoted value, masked when the value
/// holds a credential.
fn quoted_authorization_colon_pairs(text: &str) -> Vec<(usize, usize)> {
    let lowered = text.to_ascii_lowercase();
    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let mut search = 0usize;
    while let Some(rel) = lowered[search..].find("authorization") {
        let name_start = search + rel;
        let name_end = name_start + "authorization".len();
        let bounded = (name_start == 0 || !is_word_byte(bytes[name_start - 1]))
            && bytes.get(name_end).is_none_or(|byte| !is_word_byte(*byte));
        let mut cursor = name_end;
        if bounded {
            if bytes.get(cursor) == Some(&b'"') {
                cursor += 1;
            } else if bytes.get(cursor) == Some(&b'\\') && bytes.get(cursor + 1) == Some(&b'"') {
                cursor += 2;
            }
            while cursor < bytes.len() && (bytes[cursor] as char).is_whitespace() {
                cursor += 1;
            }
        }
        if !bounded || !matches!(bytes.get(cursor), Some(b':' | b'=')) {
            search = name_end;
            continue;
        }
        cursor += 1;
        while cursor < bytes.len() && (bytes[cursor] as char).is_whitespace() {
            cursor += 1;
        }
        let quote_at = if bytes.get(cursor) == Some(&b'\\') && bytes.get(cursor + 1) == Some(&b'"')
        {
            cursor + 1
        } else {
            cursor
        };
        match quoted_string_span_at(text, quote_at) {
            Some((value_start, value_end, next)) => {
                if let Some((start, end)) =
                    masked_authorization_value(&text[value_start..value_end])
                {
                    spans.push((value_start + start, value_start + end));
                }
                search = next;
            }
            None => search = name_end,
        }
    }
    spans
}

/// HAR/Postman header objects: a quoted `name`/`key` holding `Authorization`
/// beside a quoted `value`, in either order.
fn quoted_authorization_name_value_pairs(text: &str) -> Vec<(usize, usize)> {
    let lowered = text.to_ascii_lowercase();
    let mut spans = Vec::new();
    let mut search = 0usize;
    while let Some(rel) = lowered[search..].find("\"authorization") {
        let name_at = search + rel;
        let Some((content_start, content_end, next)) = quoted_string_span_at(text, name_at) else {
            search = name_at + 1;
            continue;
        };
        if !text[content_start..content_end].eq_ignore_ascii_case("authorization") {
            search = name_at + 1;
            continue;
        }
        spans.extend(authorization_value_after_name(text, name_at));
        spans.extend(authorization_value_before_name(text, name_at));
        search = next;
    }
    spans
}

/// The masked credential span of the `value` field opening at `field_at`, and
/// the field value's content end.
fn authorization_field_value_at(text: &str, field_at: usize) -> Option<((usize, usize), usize)> {
    let bytes = text.as_bytes();
    let (_, _, mut inner) = quoted_string_span_at(text, field_at)?;
    while inner < bytes.len() && (bytes[inner] as char).is_whitespace() {
        inner += 1;
    }
    if bytes.get(inner) != Some(&b':') {
        return None;
    }
    inner += 1;
    while inner < bytes.len() && (bytes[inner] as char).is_whitespace() {
        inner += 1;
    }
    let value_at = if bytes.get(inner) == Some(&b'\\') && bytes.get(inner + 1) == Some(&b'"') {
        inner + 1
    } else {
        inner
    };
    let (value_start, value_end, _) = quoted_string_span_at(text, value_at)?;
    let (start, end) = masked_authorization_value(&text[value_start..value_end])?;
    Some(((value_start + start, value_start + end), value_end))
}

/// The `value` field of the object that names `Authorization` at `name_at`,
/// searched forward within the same object.
fn authorization_value_after_name(text: &str, name_at: usize) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let Some((_, _, mut cursor)) = quoted_string_span_at(text, name_at) else {
        return spans;
    };
    let floor = cursor;
    while cursor < bytes.len() && cursor - floor < 512 {
        match bytes[cursor] {
            b'}' => break,
            b'"' => {
                let Some((content_start, content_end, next)) = quoted_string_span_at(text, cursor)
                else {
                    cursor += 1;
                    continue;
                };
                if text[content_start..content_end].eq_ignore_ascii_case("value") {
                    if let Some((span, _)) = authorization_field_value_at(text, cursor) {
                        spans.push(span);
                    }
                    break;
                }
                cursor = next;
            }
            _ => cursor += 1,
        }
    }
    spans
}

/// The `value` field of the object that names `Authorization` at `name_at`,
/// searched backward within the same object.
fn authorization_value_before_name(text: &str, name_at: usize) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let ceiling = name_at.saturating_sub(512);
    let mut cursor = ceiling;
    let mut field_at = None;
    while cursor < name_at {
        match bytes[cursor] {
            b'{' | b'}' => {
                field_at = None;
                cursor += 1;
            }
            b'"' => {
                let Some((content_start, content_end, next)) = quoted_string_span_at(text, cursor)
                else {
                    cursor += 1;
                    continue;
                };
                if next <= name_at && text[content_start..content_end].eq_ignore_ascii_case("value")
                {
                    field_at = Some(cursor);
                }
                cursor = next;
            }
            _ => cursor += 1,
        }
    }
    if let Some(field_at) = field_at
        && let Some((span, value_end)) = authorization_field_value_at(text, field_at)
        && value_end <= name_at
    {
        spans.push(span);
    }
    spans
}

/// Whether `value` is a CI expression or another reference a template reads,
/// not a literal credential.
#[must_use]
pub fn is_authorization_reference_value(value: &str) -> bool {
    if is_plain_reference_value(value) {
        return true;
    }
    let trimmed = value.trim();
    let body = trimmed.strip_prefix('$').unwrap_or(trimmed);
    let Some(inner) = body
        .strip_prefix("{{")
        .and_then(|rest| rest.strip_suffix("}}"))
    else {
        return false;
    };
    inner
        .split("||")
        .all(|alternative| ci_context_alternative(alternative.trim()))
}

/// One `||` alternative of a CI expression: a lowercase context root with
/// `.name` or `['name']` segment reads behind it.
fn ci_context_alternative(alternative: &str) -> bool {
    if let Some(open) = alternative.find('[') {
        let root = &alternative[..open];
        let root_ok = (2..=12).contains(&root.chars().count())
            && root.chars().all(|character| character.is_ascii_lowercase());
        return root_ok && ci_context_segments(&alternative[open..]);
    }
    let Some((root, rest)) = alternative.split_once('.') else {
        return false;
    };
    let root_ok = (2..=12).contains(&root.chars().count())
        && root.chars().all(|character| character.is_ascii_lowercase());
    root_ok && ci_context_segments(rest)
}

/// One or more `.name` or `['name']` segments of a CI context read.
fn ci_context_segments(rest: &str) -> bool {
    let bytes = rest.as_bytes();
    let mut at = 0usize;
    let mut segments = 0usize;
    while at < bytes.len() {
        if bytes[at] == b'.' {
            at += 1;
            let start = at;
            if bytes
                .get(at)
                .is_some_and(|byte| byte.is_ascii_alphabetic() || *byte == b'_')
            {
                at += 1;
                while at < bytes.len()
                    && (bytes[at].is_ascii_alphanumeric() || matches!(bytes[at], b'_' | b'-'))
                {
                    at += 1;
                }
            }
            if at == start {
                return false;
            }
            segments += 1;
        } else if bytes[at] == b'[' {
            let Some(close) = rest[at..].find(']') else {
                return false;
            };
            if close == 0 {
                return false;
            }
            let inside = rest[at + 1..at + close].trim();
            let named = inside
                .strip_prefix('\'')
                .and_then(|quoted| quoted.strip_suffix('\''))
                .is_some_and(|name| {
                    !name.is_empty()
                        && name.chars().all(|character| {
                            character.is_ascii_alphanumeric()
                                || matches!(character, '_' | '-' | '.')
                        })
                });
            if !named {
                return false;
            }
            at += close + 1;
            segments += 1;
        } else {
            return false;
        }
    }
    segments > 0
}

/// Whether `word` reads as prose or a sample, not a credential:
/// `YOUR_API_KEY`, `my-test-token`, `sk-prod-backup-2024`.
fn review_is_plain_words(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut at = 0usize;
    while at < bytes.len() {
        if bytes[at].is_ascii_uppercase() || bytes[at].is_ascii_lowercase() {
            if bytes[at].is_ascii_uppercase() {
                at += 1;
            }
            let mut letters = 0usize;
            while at < bytes.len() && bytes[at].is_ascii_lowercase() && letters < 19 {
                at += 1;
                letters += 1;
            }
            if letters == 0 {
                return false;
            }
            while at < bytes.len()
                && bytes[at].is_ascii_uppercase()
                && bytes
                    .get(at + 1)
                    .copied()
                    .is_some_and(|byte| byte.is_ascii_lowercase())
            {
                at += 1;
                let mut more = 0usize;
                while at < bytes.len() && bytes[at].is_ascii_lowercase() && more < 19 {
                    at += 1;
                    more += 1;
                }
                if more == 0 {
                    return false;
                }
            }
        }
        let mut digits = 0usize;
        while at < bytes.len() && bytes[at].is_ascii_digit() && digits < 8 {
            at += 1;
            digits += 1;
        }
        if at == bytes.len() {
            return true;
        }
        if bytes[at].is_ascii_alphanumeric() {
            return false;
        }
        while at < bytes.len() && !bytes[at].is_ascii_alphanumeric() {
            at += 1;
        }
    }
    true
}

/// Whether `value` is a Base64 `Basic` pair (`user:password`).
fn is_basic_auth_pair(value: &str) -> bool {
    let mut accumulator = 0u32;
    let mut bits = 0u32;
    let mut colon = false;
    let mut padding = false;
    for byte in value.bytes() {
        if byte == b'=' {
            padding = true;
            continue;
        }
        if padding {
            return false;
        }
        let digit = match byte {
            b'A'..=b'Z' => u32::from(byte - b'A'),
            b'a'..=b'z' => u32::from(byte - b'a' + 26),
            b'0'..=b'9' => u32::from(byte - b'0' + 52),
            b'+' => 62,
            b'/' => 63,
            _ => return false,
        };
        accumulator = (accumulator << 6) | digit;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            if u8::try_from((accumulator >> bits) & 0xff).is_ok_and(|byte| byte == b':') {
                colon = true;
            }
        }
    }
    colon
}

/// The span of `value`'s credential behind its scheme word, or `None`.
///
/// A whole one-word value is judged by its shape; several parameters
/// (`Digest username=..., response=...`) mask whole when any parameter value is
/// a credential, because a partial mask could split an escape.
fn masked_authorization_value(value: &str) -> Option<(usize, usize)> {
    let trimmed = value.trim();
    let (lead_len, rest) = match trimmed.find(char::is_whitespace) {
        Some(space)
            if trimmed[..space]
                .chars()
                .next()
                .is_some_and(|character| character.is_ascii_alphabetic()) =>
        {
            let width = trimmed[space..].chars().next().map_or(0, char::len_utf8);
            let after = space + width;
            (after, trimmed[after..].trim_start())
        }
        _ => (0, trimmed),
    };
    let scheme = trimmed[..lead_len].trim_end().to_ascii_lowercase();
    if is_authorization_reference_value(rest) {
        return None;
    }
    let words: Vec<&str> = rest
        .split([' ', '\t', ',', ';', '"', '\'', '\\'])
        .filter(|word| !word.is_empty())
        .collect();
    let start = value.len() - value.trim_start().len() + lead_len;
    let end = value.trim_end().len();
    if words.len() <= 1 && rest == words.first().copied().unwrap_or(rest) {
        let marked =
            rest.contains("***") || rest.contains("...") || rest.contains("\u{ab}redacted");
        if !marked
            && (looks_like_opaque_credential(rest)
                || (scheme == "basic" && is_basic_auth_pair(rest)))
        {
            return Some((start, end));
        }
        return None;
    }
    if matches!(
        scheme.as_str(),
        "bearer"
            | "basic"
            | "bot"
            | "token"
            | "digest"
            | "negotiate"
            | "ntlm"
            | "oauth"
            | "apikey"
            | "hawk"
            | "aws4-hmac-sha256"
    ) && words
        .iter()
        .any(|word| parameter_value(word).is_some_and(looks_like_opaque_credential))
    {
        return Some((start, end));
    }
    None
}

/// `response=6629...` is judged by its value; base64 padding is no separator.
fn parameter_value(word: &str) -> Option<&str> {
    let value = word.split('=').nth(1)?;
    let stripped = value.trim_matches('=');
    (!stripped.is_empty()).then_some(stripped)
}

// ---------------------------------------------------------------------------
// Wave 63A: the copy of a flagged command that the smart-approval reviewer
// reads, with credential values masked.
//
// The display redactor is made for output: it reads `DB_PASSWORD=x;next` or
// `--password "$(next)"` as one long value, so its output can lack something
// that will run. The reviewer decides on this copy, so a value is masked only
// when it cannot be read anyway: random characters, not words. Every operator,
// quote, expansion, name, and path step stays, also under a secret-looking
// name (`TOKEN_FILE=ProdDb2024; rm $TOKEN_FILE`). A password made of words is
// therefore left as it is.
// ---------------------------------------------------------------------------

/// The stand-in a masked credential reads as in the review copy.
const REVIEW_MASK: &str = "***";

/// The maximal runs of letters and digits in `text`.
fn alphanumeric_runs(text: &str) -> Vec<&str> {
    let mut runs = Vec::new();
    let mut start: Option<usize> = None;
    for (index, character) in text.char_indices() {
        if character.is_ascii_alphanumeric() {
            start.get_or_insert(index);
        } else if let Some(begin) = start.take() {
            runs.push(&text[begin..index]);
        }
    }
    if let Some(begin) = start {
        runs.push(&text[begin..]);
    }
    runs
}

/// The `[A-Z]?[a-z]+|[A-Z]+|[0-9]+` name parts of `text`.
fn review_name_part_count(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut count = 0usize;
    let mut at = 0usize;
    while at < bytes.len() {
        if bytes[at].is_ascii_digit() {
            while at < bytes.len() && bytes[at].is_ascii_digit() {
                at += 1;
            }
            count += 1;
        } else if bytes[at].is_ascii_lowercase() {
            while at < bytes.len() && bytes[at].is_ascii_lowercase() {
                at += 1;
            }
            count += 1;
        } else if bytes[at].is_ascii_uppercase() {
            at += 1;
            if at < bytes.len() && bytes[at].is_ascii_lowercase() {
                while at < bytes.len() && bytes[at].is_ascii_lowercase() {
                    at += 1;
                }
            } else {
                while at < bytes.len()
                    && bytes[at].is_ascii_uppercase()
                    && !bytes
                        .get(at + 1)
                        .copied()
                        .is_some_and(|byte| byte.is_ascii_lowercase())
                {
                    at += 1;
                }
            }
            count += 1;
        } else {
            at += 1;
        }
    }
    count
}

/// Whether `text` reads as a hexadecimal digest or a UUID.
fn review_is_hash(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() >= 16 && bytes.iter().all(u8::is_ascii_hexdigit) {
        return true;
    }
    let parts: Vec<&str> = text.split('-').collect();
    parts.len() == 5
        && parts
            .iter()
            .zip([8usize, 4, 4, 4, 12])
            .all(|(part, width)| {
                part.len() == width && part.bytes().all(|byte| byte.is_ascii_hexdigit())
            })
}

/// Whether `text` holds a 24+ run of capitals and digits with both, not
/// preceded by one (`AB12CD34` and on).
fn review_has_capitals_run(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut at = 0usize;
    while at < bytes.len() {
        if bytes[at].is_ascii_uppercase() || bytes[at].is_ascii_digit() {
            let preceded =
                at > 0 && (bytes[at - 1].is_ascii_uppercase() || bytes[at - 1].is_ascii_digit());
            let mut end = at;
            while end < bytes.len()
                && (bytes[end].is_ascii_uppercase() || bytes[end].is_ascii_digit())
            {
                end += 1;
            }
            let run = &text[at..end];
            if !preceded
                && end - at >= 24
                && run.bytes().any(|byte| byte.is_ascii_uppercase())
                && run.bytes().any(|byte| byte.is_ascii_digit())
            {
                return true;
            }
            at = end;
        } else {
            at += 1;
        }
    }
    false
}

/// Whether `text` holds a 20+ run of lowercase letters and digits that no
/// capital interrupts or follows.
fn review_has_lower_run(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut at = 0usize;
    while at < bytes.len() {
        if bytes[at].is_ascii_lowercase() || bytes[at].is_ascii_digit() {
            let preceded = at > 0 && bytes[at - 1].is_ascii_alphanumeric();
            let mut end = at;
            while end < bytes.len()
                && (bytes[end].is_ascii_lowercase() || bytes[end].is_ascii_digit())
            {
                end += 1;
            }
            let followed_upper = bytes
                .get(end)
                .copied()
                .is_some_and(|byte| byte.is_ascii_uppercase());
            if !preceded && end - at >= 20 && !followed_upper {
                return true;
            }
            at = end;
        } else {
            at += 1;
        }
    }
    false
}

/// Whether `step` can be read: `x86`, `v4l2`, a commit hash, `ProdDb2024`,
/// `API`.
fn review_is_readable_step(step: &str) -> bool {
    let bytes = step.as_bytes();
    if bytes.is_empty() {
        return true;
    }
    if !bytes.iter().all(u8::is_ascii_alphanumeric) {
        return false;
    }
    if bytes.len() <= 8 {
        return true;
    }
    if bytes.len() >= 7
        && bytes
            .iter()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
    {
        return true;
    }
    let mut at = 0usize;
    while at < bytes.len() {
        let piece_end = if bytes[at].is_ascii_uppercase()
            && bytes
                .get(at + 1)
                .copied()
                .is_some_and(|byte| byte.is_ascii_lowercase())
        {
            let mut end = at + 1;
            while end < bytes.len() && bytes[end].is_ascii_lowercase() {
                end += 1;
            }
            Some(end)
        } else if bytes[at].is_ascii_uppercase() {
            let mut end = at;
            while end < bytes.len()
                && bytes[end].is_ascii_uppercase()
                && !bytes
                    .get(end + 1)
                    .copied()
                    .is_some_and(|byte| byte.is_ascii_lowercase())
            {
                end += 1;
            }
            (end - at >= 2).then_some(end)
        } else if bytes[at].is_ascii_lowercase() {
            let mut end = at;
            while end < bytes.len() && bytes[end].is_ascii_lowercase() {
                end += 1;
            }
            (end - at >= 2).then_some(end)
        } else {
            let mut end = at;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            Some(end)
        };
        match piece_end {
            Some(end) => at = end,
            None => return false,
        }
    }
    true
}

/// Whether a run of a password is no reason to hide it: `id`, `IFS`, `10`,
/// `x86`, `V2`, `Data2024`.
fn review_run_is_kept(run: &str) -> bool {
    let bytes = run.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    if bytes[0].is_ascii_uppercase() && bytes[1..].iter().all(u8::is_ascii_digit) {
        return true;
    }
    if bytes.iter().all(u8::is_ascii_digit) {
        return true;
    }
    if bytes.iter().all(u8::is_ascii_uppercase) {
        return true;
    }
    (!bytes[0].is_ascii_uppercase() || bytes.len() >= 4) && review_is_readable_step(run)
}

/// Whether case and digits change about every `one_in` characters of `text`:
/// a random key, not a name.
fn review_text_is_random(text: &str, one_in: usize) -> bool {
    let runs = alphanumeric_runs(text);
    let changes: usize = runs
        .iter()
        .map(|run| review_name_part_count(run).saturating_sub(1))
        .sum();
    let total: usize = runs.iter().map(|run| run.len()).sum();
    changes > 0 && one_in * changes >= total
}

/// Whether `text` reads as a key: a vendor prefix that plain words do not
/// follow, a hash shape, or enough case and digit changes.
fn review_is_key(text: &str) -> bool {
    if has_secret_prefix(text) {
        return !review_is_plain_words(text);
    }
    let length = text.chars().count();
    if length < 12
        || !text
            .chars()
            .any(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
    {
        return false;
    }
    if review_is_hash(text) || review_has_capitals_run(text) {
        return true;
    }
    let one_in = if review_has_lower_run(text) {
        6
    } else if length < 20 || review_is_readable_step(text) {
        3
    } else {
        4
    };
    review_text_is_random(text, one_in)
}

/// Whether `text` reads as an opaque credential: a vendor prefix or a
/// random-looking key, never prose or an identifier.
fn looks_like_opaque_credential(text: &str) -> bool {
    has_secret_prefix(text) || review_is_key(text)
}

/// Whether `value` has password punctuation: a character no path or address
/// reads, or one of `:@~*,[]#%` before any slash.
fn review_has_password_punctuation(value: &str) -> bool {
    let bytes = value.as_bytes();
    let pathish = |byte: u8| {
        byte.is_ascii_alphanumeric()
            || byte == b'_'
            || matches!(
                byte,
                b'.' | b'/'
                    | b'+'
                    | b'='
                    | b'-'
                    | b':'
                    | b'@'
                    | b'~'
                    | b'*'
                    | b','
                    | b'['
                    | b']'
                    | b'#'
                    | b'%'
            )
    };
    if bytes.iter().any(|byte| !pathish(*byte)) {
        return true;
    }
    let Some(position) = bytes.iter().position(|byte| {
        matches!(
            byte,
            b':' | b'@' | b'~' | b'*' | b',' | b'[' | b']' | b'#' | b'%'
        )
    }) else {
        return false;
    };
    let before_ok = bytes[..position].iter().all(|byte| {
        !matches!(
            byte,
            b'/' | b':' | b'@' | b'~' | b'*' | b',' | b'[' | b']' | b'#' | b'%'
        )
    });
    let after_ok = bytes[position + 1..].iter().all(|byte| *byte != b'/');
    before_ok && after_ok
}

/// A random value with punctuation, judged as a whole: much of it cannot be
/// read.
fn review_is_password(value: &str) -> bool {
    let runs = alphanumeric_runs(value);
    let size: usize = runs.iter().map(|run| run.len()).sum();
    if size < 10 {
        return false;
    }
    let unread: usize = runs
        .iter()
        .filter(|run| !review_run_is_kept(run))
        .map(|run| run.len())
        .sum();
    if 5 * unread < 2 * size {
        return false;
    }
    if 2 * review_name_part_count(value) < size {
        return false;
    }
    value.chars().any(|c| c.is_ascii_lowercase())
        && review_has_password_punctuation(value)
        && !value.contains("://")
        && !has_secret_prefix(value)
}

/// What is left of a password after the rules for words. Operators, words, and
/// numbers stay: an inner shell may run them.
fn review_mask_runs(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut run = String::new();
    for character in text.chars() {
        if character.is_ascii_alphanumeric() {
            run.push(character);
            continue;
        }
        if !run.is_empty() {
            if review_run_is_kept(&run) {
                output.push_str(&run);
            } else {
                output.push_str(REVIEW_MASK);
            }
            run.clear();
        }
        output.push(character);
    }
    if !run.is_empty() {
        if review_run_is_kept(&run) {
            output.push_str(&run);
        } else {
            output.push_str(REVIEW_MASK);
        }
    }
    output
}

/// Decode `%XX` escapes, keeping invalid ones.
fn review_percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut output = Vec::with_capacity(bytes.len());
    let mut at = 0usize;
    while at < bytes.len() {
        if bytes[at] == b'%'
            && at + 2 < bytes.len()
            && let (Some(high), Some(low)) = (
                review_hex_value(bytes[at + 1]),
                review_hex_value(bytes[at + 2]),
            )
        {
            output.push((high << 4) | low);
            at += 3;
        } else {
            output.push(bytes[at]);
            at += 1;
        }
    }
    String::from_utf8_lossy(&output).into_owned()
}

/// One hexadecimal digit's value.
fn review_hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Whether `text` carries code for an inner shell, not a password:
/// `${name}`, `$IFS`, `$(call)`, a call in backticks, `{rm,-rf,name}`.
fn review_has_code_shape(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut at = 0usize;
    while at < bytes.len() {
        match bytes[at] {
            b'$' if bytes[at..].starts_with(b"${") => {
                if let Some(close) = bytes[at + 2..].iter().position(|byte| *byte == b'}')
                    && !bytes[at + 2..at + 2 + close]
                        .iter()
                        .any(|byte| matches!(byte, b'{' | b'}'))
                {
                    return true;
                }
                at += 2;
            }
            b'$' if bytes[at..].starts_with(b"$(") => return true,
            b'$' if bytes[at..].starts_with(b"$IFS")
                && !bytes
                    .get(at + 4)
                    .copied()
                    .is_some_and(|byte| byte.is_ascii_alphanumeric() || byte == b'_') =>
            {
                return true;
            }
            b'`' => {
                let inner = bytes[at + 1..]
                    .iter()
                    .take_while(|byte| {
                        byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'/' | b'-')
                    })
                    .count();
                if inner > 0 && bytes.get(at + 1 + inner) == Some(&b'`') {
                    return true;
                }
                at += 1;
            }
            b'{' => {
                if let Some(comma) = bytes[at + 1..].iter().position(|byte| *byte == b',') {
                    let first = &bytes[at + 1..at + 1 + comma];
                    let tail = &bytes[at + 1 + comma + 1..];
                    if let Some(close) = tail.iter().position(|byte| *byte == b'}') {
                        let clean = |part: &[u8]| {
                            !part
                                .iter()
                                .any(|byte| matches!(byte, b'{' | b'}' | b',' | b'"'))
                        };
                        if clean(first) && clean(&tail[..close]) {
                            return true;
                        }
                    }
                }
                at += 1;
            }
            _ => at += 1,
        }
    }
    false
}

/// Whether `value` expands: the shell or a URL decoder reads code out of it.
fn review_expands(value: &str) -> bool {
    value.contains('$') || value.contains('`') || value.contains('\\')
}

/// `value` is text for the shell: a `;` or `$` in it does not end a password,
/// but may still matter to an inner shell.
fn review_mask_literal(value: &str) -> String {
    let plain = review_percent_decode(value);
    if review_has_code_shape(&plain) || !review_is_password(&plain) {
        return value.to_owned();
    }
    let parts = review_cut_parts(value);
    let mut output = String::with_capacity(value.len());
    for (index, part) in parts.iter().enumerate() {
        if index % 2 == 0 {
            output.push_str(&review_mask_runs(&review_mask_glued(part, true)));
        } else {
            output.push_str(part);
        }
    }
    output
}

/// Split `value` at the operators and coded characters that stand apart:
/// percent escapes, backslash-escaped hex and unicode, operator runs, and
/// backslash runs.
fn review_cut_parts(value: &str) -> Vec<String> {
    let bytes = value.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut at = 0usize;
    while at < bytes.len() {
        let cut = if bytes[at] == b'%' && at + 2 < bytes.len() {
            let hex = review_hex_value(bytes[at + 1]).is_some()
                && review_hex_value(bytes[at + 2]).is_some();
            hex.then_some(at + 3)
        } else if bytes[at] == b'\\' {
            let mut run_end = at;
            while run_end < bytes.len() && bytes[run_end] == b'\\' {
                run_end += 1;
            }
            let mut cut = run_end;
            if let Some(next) = bytes.get(run_end).copied() {
                if next.is_ascii_hexdigit() {
                    // A bare code byte: `\3B` (the `_CUT_RE` `x?` branch).
                    let mut hex_end = run_end;
                    while hex_end < bytes.len()
                        && hex_end - run_end < 2
                        && bytes[hex_end].is_ascii_hexdigit()
                    {
                        hex_end += 1;
                    }
                    if hex_end - run_end == 2 {
                        cut = hex_end;
                    }
                } else if matches!(next, b'x' | b'u' | b'U') {
                    // `\x3B`, `\u003B`, and `\u{003B}`.
                    let mut hex_start = run_end + 1;
                    let braced = bytes.get(hex_start) == Some(&b'{');
                    if braced {
                        hex_start += 1;
                    }
                    let mut hex_end = hex_start;
                    while hex_end < bytes.len()
                        && hex_end - hex_start < 8
                        && bytes[hex_end].is_ascii_hexdigit()
                    {
                        hex_end += 1;
                    }
                    if hex_end - hex_start >= 2 {
                        if braced {
                            if bytes.get(hex_end) == Some(&b'}') {
                                cut = hex_end + 1;
                            }
                        } else {
                            cut = hex_end;
                        }
                    }
                }
            }
            Some(cut)
        } else if matches!(
            bytes[at],
            b';' | b'&' | b'|' | b'<' | b'>' | b'(' | b')' | b'{' | b'}' | b'`' | b'$'
        ) {
            let mut end = at;
            while end < bytes.len() && bytes[end] == bytes[at] {
                end += 1;
            }
            Some(end)
        } else {
            None
        };
        match cut {
            Some(end) => {
                parts.push(value[start..at].to_owned());
                parts.push(value[at..end].to_owned());
                start = end;
                at = end;
            }
            None => at += 1,
        }
    }
    parts.push(value[start..].to_owned());
    parts
}

/// `value` with its random parts as `***`. Steps of a path are judged one by
/// one, so `..` and names stay.
fn review_mask_value(value: &str) -> String {
    let steps: Vec<&str> = value.split('/').collect();
    if steps.len() == 1 {
        return if review_is_key(value) {
            REVIEW_MASK.to_owned()
        } else {
            value.to_owned()
        };
    }
    let unread = steps
        .iter()
        .filter(|step| !review_is_readable_step(step))
        .copied()
        .collect::<Vec<_>>()
        .join("/");
    let masked: Vec<String> = if has_secret_prefix(steps[0]) {
        steps
            .iter()
            .map(|step| {
                if review_is_plain_words(step) {
                    (*step).to_owned()
                } else {
                    REVIEW_MASK.to_owned()
                }
            })
            .collect()
    } else if unread.chars().count() >= 12
        && value.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/' | b'=' | b'_' | b'-')
        })
        && review_text_is_random(&unread, 4)
    {
        // One key whose base64 holds `/`.
        steps
            .iter()
            .map(|step| {
                if review_is_readable_step(step) {
                    (*step).to_owned()
                } else {
                    REVIEW_MASK.to_owned()
                }
            })
            .collect()
    } else {
        steps
            .iter()
            .map(|step| {
                if review_is_key(step) && !review_is_hash(step) {
                    REVIEW_MASK.to_owned()
                } else {
                    (*step).to_owned()
                }
            })
            .collect()
    };
    let shown = if masked.iter().all(|step| step == REVIEW_MASK) {
        REVIEW_MASK.to_owned()
    } else {
        masked.join("/")
    };
    if review_is_password(value) {
        review_mask_runs(&shown)
    } else {
        shown
    }
}

/// A line between the markers of a private key. A command between two echoed
/// markers stays.
fn review_mask_key_line(line: &str) -> String {
    let stripped = line.trim_end_matches('=');
    let steps: Vec<&str> = stripped.split('/').collect();
    if steps.iter().all(|step| review_is_readable_step(step)) || !review_text_is_random(line, 6) {
        line.to_owned()
    } else {
        REVIEW_MASK.to_owned()
    }
}

/// `-----BEGIN ... PRIVATE KEY-----` blocks: their base64 lines mask, a
/// command between two echoed markers stays.
fn review_mask_key_blocks(command: &str) -> String {
    let Some(end_at) = command.rfind("-----END").map(|at| at + "-----END".len()) else {
        return command.to_owned();
    };
    let (head, tail) = command.split_at(end_at);
    let mut output = String::with_capacity(command.len());
    review_mask_key_blocks_in(head, &mut output);
    output.push_str(tail);
    output
}

/// Mask the key blocks of `head` into `output`.
fn review_mask_key_blocks_in(head: &str, output: &mut String) {
    let bytes = head.as_bytes();
    let mut at = 0usize;
    while at < bytes.len() {
        if let Some(rel) = head[at..].find("-----BEGIN") {
            let begin = at + rel;
            output.push_str(&head[at..begin]);
            if let Some(block_end) = review_key_block_end(head, begin) {
                review_mask_key_block_lines(&head[begin..block_end], output);
                at = block_end;
            } else {
                output.push_str(&head[begin..]);
                at = bytes.len();
            }
        } else {
            output.push_str(&head[at..]);
            break;
        }
    }
}

/// The offset past the `-----END` that closes the block opening at `begin`,
/// when the header reads as a private key's.
fn review_key_block_end(head: &str, begin: usize) -> Option<usize> {
    let bytes = head.as_bytes();
    let mut cursor = begin + "-----BEGIN".len();
    while cursor < bytes.len() && (bytes[cursor].is_ascii_uppercase() || bytes[cursor] == b' ') {
        cursor += 1;
    }
    if !bytes[cursor..].starts_with(b"PRIVATE KEY") {
        return None;
    }
    cursor += "PRIVATE KEY".len();
    if bytes[cursor..].starts_with(b" BLOCK") {
        cursor += " BLOCK".len();
    }
    if !bytes[cursor..].starts_with(b"-----") {
        return None;
    }
    let body_at = cursor + "-----".len();
    head[body_at..]
        .find("-----END")
        .map(|rel| body_at + rel + "-----END".len())
}

/// Mask the base64 lines of one key block into `output`.
fn review_mask_key_block_lines(block: &str, output: &mut String) {
    let bytes = block.as_bytes();
    let mut at = 0usize;
    while at < bytes.len() {
        let boundary = at == 0
            || !matches!(
                bytes[at - 1],
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'.' | b'/' | b'+' | b'='
                    | b'~' | b'-' | b'\\'
            )
            || (at >= 2 && bytes[at - 2] == b'\\' && bytes[at - 1] == b'n');
        let mut matched = false;
        if boundary {
            let mut end = at;
            while end < bytes.len()
                && (bytes[end].is_ascii_alphanumeric() || matches!(bytes[end], b'+' | b'/'))
            {
                end += 1;
            }
            let body_end = end;
            while end < bytes.len() && bytes[end] == b'=' {
                end += 1;
            }
            let followed_ok = bytes.get(end).copied().is_none_or(|byte| {
                !(byte.is_ascii_alphanumeric()
                    || matches!(byte, b'_' | b'.' | b'/' | b'+' | b'=' | b'~' | b'(' | b'-'))
            });
            if body_end - at >= 2 && followed_ok {
                output.push_str(&review_mask_key_line(&block[at..end]));
                at = end;
                matched = true;
            }
        }
        if !matched {
            let character = block[at..].chars().next().unwrap_or('\u{fffd}');
            output.push(character);
            at += character.len_utf8();
        }
    }
}

/// A word, or what stands beside the URL in it: `API_TOKEN=<key>,B=c`.
fn review_mask_glued(text: &str, exposed: bool) -> String {
    let parts = review_glue_split(text);
    let mut output = String::with_capacity(text.len());
    for (index, part) in parts.iter().enumerate() {
        if index % 2 == 1 {
            output.push_str(part);
            continue;
        }
        let name_end = review_name_prefix_end(part).unwrap_or(0);
        let named = name_end > 0;
        if exposed
            || (named && key_has_secret_keyword(part[..name_end].trim_matches(['-', '=', ':'])))
        {
            output.push_str(&part[..name_end]);
            output.push_str(&review_mask_value(&part[name_end..]));
        } else {
            output.push_str(part);
        }
    }
    output
}

/// The end of a `-{0,2}name[=:]` prefix at the start of `part`, when a value
/// follows it.
fn review_name_prefix_end(part: &str) -> Option<usize> {
    let bytes = part.as_bytes();
    let mut at = 0usize;
    let mut dashes = 0usize;
    while at < bytes.len() && bytes[at] == b'-' && dashes < 2 {
        at += 1;
        dashes += 1;
    }
    let name_start = at;
    while at < bytes.len()
        && (bytes[at].is_ascii_alphanumeric() || matches!(bytes[at], b'_' | b'.' | b'-'))
        && at - name_start < 100
    {
        at += 1;
    }
    if at == name_start || !matches!(bytes.get(at), Some(b'=' | b':')) {
        return None;
    }
    match bytes.get(at + 1) {
        Some(next) if !matches!(next, b'=' | b':') => Some(at + 1),
        _ => None,
    }
}

/// Split `text` at the separator runs a value sits beside:
/// `API_TOKEN=<key>,B=c` splits at `,`.
fn review_glue_split(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let is_glue = |byte: u8| matches!(byte, b',' | b':' | b'[' | b']');
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut at = 0usize;
    while at < bytes.len() {
        if is_glue(bytes[at]) && (at == 0 || !is_glue(bytes[at - 1])) {
            let mut end = at;
            while end < bytes.len() && is_glue(bytes[end]) {
                end += 1;
            }
            if end >= bytes.len() || review_glue_name_assignment(&text[end..]) {
                parts.push(text[start..at].to_owned());
                parts.push(text[at..end].to_owned());
                start = end;
                at = end;
                continue;
            }
        }
        at += 1;
    }
    parts.push(text[start..].to_owned());
    parts
}

/// Whether `rest` opens with the `name=` a glue run may stand before.
fn review_glue_name_assignment(rest: &str) -> bool {
    let bytes = rest.as_bytes();
    if bytes.is_empty() {
        return true;
    }
    if !(bytes[0].is_ascii_alphabetic() || bytes[0] == b'_') {
        return false;
    }
    let mut at = 1usize;
    while at < bytes.len()
        && (bytes[at].is_ascii_alphanumeric() || matches!(bytes[at], b'_' | b'.' | b'-'))
        && at <= 100
    {
        at += 1;
    }
    bytes.get(at) == Some(&b'=') && bytes.get(at + 1).copied().is_none_or(|next| next != b'=')
}

/// `url` without password, token, or webhook secret. No assignment rules:
/// `AUTH_URL=https://host/x` is a destination. The userinfo is taken off
/// first: the display redactor reads `x-access-token:<key>@host/x` as one
/// value.
fn review_mask_url(url: &str) -> String {
    match review_url_userinfo(url) {
        Some((scheme_end, userinfo_end, user, colon)) => {
            let scheme = &url[..scheme_end];
            let stripped = format!("{scheme}{}", &url[userinfo_end..]);
            let shown = Redactor::redact_file_content(&stripped, None);
            let tail = shown.strip_prefix(scheme).unwrap_or(&shown);
            let password = if colon { ":***" } else { "" };
            format!("{scheme}{}{password}@{tail}", review_mask_value(&user))
        }
        None => Redactor::redact_file_content(url, None),
    }
}

/// The `(scheme://)(user)(:password|)@` of `url`, when it has one:
/// (`scheme` end, `userinfo` end, `user`, whether a colon was there).
fn review_url_userinfo(url: &str) -> Option<(usize, usize, String, bool)> {
    let scheme_end = url.find("://")? + 3;
    if url[..scheme_end - 3].contains(':') {
        return None;
    }
    let bytes = url.as_bytes();
    let mut at = scheme_end;
    let user_start = at;
    while at < bytes.len() && !matches!(bytes[at], b'/' | b'?' | b'#' | b':' | b'@') {
        at += 1;
    }
    let user_end = at;
    let mut colon = false;
    if bytes.get(at) == Some(&b':') {
        colon = true;
        at += 1;
        while at < bytes.len() && !matches!(bytes[at], b'/' | b'?' | b'#' | b'@') {
            at += 1;
        }
    }
    if bytes.get(at) != Some(&b'@') || (user_end == user_start && !colon) {
        return None;
    }
    Some((
        scheme_end,
        at + 1,
        url[user_start..user_end].to_owned(),
        colon,
    ))
}

/// Passwords and parameters that the rules for words would judge in pieces,
/// cut at a `;` or `$` that is only text here.
fn review_mask_quoted(command: &str) -> String {
    let mut replacements: Vec<(String, String)> = Vec::new();
    let mut staged = review_mask_named_values(command, &mut replacements);
    let mut output = String::with_capacity(staged.len());
    let mut cursor = 0usize;
    for (start, end) in review_shell_token_spans(&staged) {
        output.push_str(&staged[cursor..start]);
        let token = &staged[start..end];
        output.push_str(&review_mask_token_url_passwords(token, &mut replacements));
        cursor = end;
    }
    output.push_str(&staged[cursor..]);
    staged = output;
    // Every copy of a masked value is masked too: the one after `echo` gives
    // it away as well as the one after `--token`.
    for (value, masked) in &replacements {
        if masked != value {
            staged = staged.replace(value.as_str(), masked.as_str());
        }
    }
    staged
}

/// The quoted URL passwords of one shell token.
fn review_mask_token_url_passwords(
    token: &str,
    replacements: &mut Vec<(String, String)>,
) -> String {
    let bytes = token.as_bytes();
    if !matches!(bytes.first(), Some(b'"' | b'\'')) {
        return token.to_owned();
    }
    let double = bytes.first() == Some(&b'"');
    let mut output = String::with_capacity(token.len());
    let mut cursor = 0usize;
    let mut at = 0usize;
    while at + 3 <= bytes.len() {
        if bytes[at..].starts_with(b"://") {
            let mut scan = at + 3;
            while scan < bytes.len()
                && !matches!(
                    bytes[scan],
                    b' ' | b'\t' | b'/' | b'?' | b'#' | b':' | b'"' | b'\''
                )
            {
                scan += 1;
            }
            if bytes.get(scan) == Some(&b':') {
                let password_start = scan + 1;
                let mut password_end = password_start;
                while password_end < bytes.len()
                    && !matches!(
                        bytes[password_end],
                        b' ' | b'\t' | b'/' | b'?' | b'#' | b'"' | b'\''
                    )
                {
                    password_end += 1;
                }
                if bytes.get(password_end) == Some(&b'@') && password_end - password_start >= 8 {
                    let password = &token[password_start..password_end];
                    if !(double && review_expands(password)) {
                        output.push_str(&token[cursor..password_start]);
                        output.push_str(&review_mask_literal_value(password, replacements));
                        cursor = password_end;
                        at = password_end;
                        continue;
                    }
                }
            }
        }
        at += 1;
    }
    output.push_str(&token[cursor..]);
    output
}

/// Named values the shell reads: `--password 'secret'`, and inside a value
/// that names nothing secret, `-d '{"password":"<value>"}'`.
fn review_mask_named_values(command: &str, replacements: &mut Vec<(String, String)>) -> String {
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    review_named_value_walk(command, 0, command.len(), &mut edits, replacements, 0);
    let mut output = String::with_capacity(command.len());
    let mut cursor = 0usize;
    for (start, end, replacement) in &edits {
        if *start < cursor {
            continue;
        }
        output.push_str(&command[cursor..*start]);
        output.push_str(replacement);
        cursor = *end;
    }
    output.push_str(&command[cursor..]);
    output
}

/// Scan `text[from..until]` for `name = 'value'` shapes, recording edits.
fn review_named_value_walk(
    text: &str,
    from: usize,
    until: usize,
    edits: &mut Vec<(usize, usize, String)>,
    replacements: &mut Vec<(String, String)>,
    depth: usize,
) {
    if depth > 4 {
        return;
    }
    let bytes = text.as_bytes();
    let mut at = from;
    while at < until {
        if at > 0
            && (bytes[at - 1].is_ascii_alphanumeric()
                || matches!(bytes[at - 1], b'_' | b'.' | b'-'))
        {
            at += 1;
            continue;
        }
        match review_named_value_at(text, at, until) {
            Some((name_span, mark, value_content)) => {
                let value_token_start = value_content.0 - mark.len();
                let value_token_end = value_content.1 + mark.len();
                let content = &text[value_content.0..value_content.1];
                let name = &text[name_span.0..name_span.1];
                let is_json = name.ends_with('"')
                    && mark == "\""
                    && text[name_span.1..value_token_start].contains(':');
                let replacement = if mark != "'" && !is_json && review_expands(content) {
                    text[at..value_token_end].to_owned()
                } else if key_has_secret_keyword(name.trim_matches(['"', '\''])) {
                    let masked = review_mask_literal_value(content, replacements);
                    format!("{}{mark}{masked}{mark}", &text[at..value_token_start])
                } else {
                    let inner = review_named_value_walk_string(content, replacements, depth + 1);
                    format!("{}{mark}{inner}{mark}", &text[at..value_token_start])
                };
                edits.push((at, value_token_end, replacement));
                at = value_token_end;
            }
            None => at += 1,
        }
    }
}

/// The named-value pass over a value's own text, for `-d '{"password":...}'`.
fn review_named_value_walk_string(
    content: &str,
    replacements: &mut Vec<(String, String)>,
    depth: usize,
) -> String {
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    review_named_value_walk(content, 0, content.len(), &mut edits, replacements, depth);
    let mut output = String::with_capacity(content.len());
    let mut cursor = 0usize;
    for (start, end, replacement) in &edits {
        if *start < cursor {
            continue;
        }
        output.push_str(&content[cursor..*start]);
        output.push_str(replacement);
        cursor = *end;
    }
    output.push_str(&content[cursor..]);
    output
}

type ReviewNamedValueSpan = ((usize, usize), &'static str, (usize, usize));

/// One `name  = 'value'` shape opening at `at`: the name span, the value's
/// quote marks (with a leading backslash when escaped), and the content span.
fn review_named_value_at(text: &str, at: usize, until: usize) -> Option<ReviewNamedValueSpan> {
    let bytes = text.as_bytes();
    let mut cursor = at;
    while matches!(bytes.get(cursor), Some(b'-')) && cursor - at < 2 {
        cursor += 1;
    }
    let name_start = cursor;
    while cursor < until
        && (bytes[cursor].is_ascii_alphanumeric() || matches!(bytes[cursor], b'_' | b'.' | b'-'))
        && cursor - name_start < 100
    {
        cursor += 1;
    }
    if cursor == name_start {
        return None;
    }
    let mut name_end = cursor;
    if matches!(bytes.get(name_end), Some(b'\\')) {
        if matches!(bytes.get(name_end + 1), Some(b'"' | b'\'')) {
            name_end += 2;
        }
    } else if matches!(bytes.get(name_end), Some(b'"' | b'\'')) {
        name_end += 1;
    }
    let mut after = name_end;
    while after < until && (bytes[after] as char).is_whitespace() {
        after += 1;
    }
    let separated = if matches!(bytes.get(after), Some(b':' | b'=')) {
        after += 1;
        while after < until && (bytes[after] as char).is_whitespace() {
            after += 1;
        }
        true
    } else {
        after > name_end
    };
    if !separated {
        return None;
    }
    let value_mark: &str = match bytes.get(after) {
        Some(b'\\') if matches!(bytes.get(after + 1), Some(b'"')) => "\\\"",
        Some(b'"') => "\"",
        Some(b'\'') => "'",
        _ => return None,
    };
    let opening = after + value_mark.len();
    let closing = if value_mark == "'" {
        text[opening..until].find('\'')? + opening
    } else {
        let escaped = value_mark.starts_with('\\');
        let mut scan = opening;
        let mut found = None;
        while scan < until {
            if escaped {
                if scan + 1 < until && bytes[scan] == b'\\' && bytes.get(scan + 1) == Some(&b'"') {
                    found = Some(scan);
                    break;
                }
            } else if bytes[scan] == b'\\' {
                scan += 2;
                continue;
            } else if bytes[scan] == b'"' {
                found = Some(scan);
                break;
            }
            scan += 1;
        }
        found?
    };
    if closing - opening < 8 {
        return None;
    }
    Some(((name_start, name_end), value_mark, (opening, closing)))
}

/// `_mask` for one literal value, recording the replacement for the pass that
/// masks every copy of it.
fn review_mask_literal_value(value: &str, replacements: &mut Vec<(String, String)>) -> String {
    let masked = review_mask_literal(value);
    if masked != value {
        replacements.push((value.to_owned(), masked.clone()));
    }
    masked
}

/// The `(start, end)` spans of one command's shell tokens: a quoted string, or
/// a run up to a blank or an operator (an unquoted `&` ends a URL).
fn review_shell_token_spans(command: &str) -> Vec<(usize, usize)> {
    let bytes = command.as_bytes();
    let mut spans = Vec::new();
    let mut at = 0usize;
    while at < bytes.len() {
        match bytes[at] {
            b'"' => {
                let mut end = at + 1;
                let mut closed = false;
                while end < bytes.len() {
                    if bytes[end] == b'\\' {
                        end += 2;
                        continue;
                    }
                    if bytes[end] == b'"' {
                        end += 1;
                        closed = true;
                        break;
                    }
                    end += 1;
                }
                if closed {
                    spans.push((at, end));
                    at = end;
                } else {
                    at += 1;
                }
            }
            b'\'' => {
                if let Some(close) = (at + 1..bytes.len()).find(|&index| bytes[index] == b'\'') {
                    spans.push((at, close + 1));
                    at = close + 1;
                } else {
                    at += 1;
                }
            }
            byte if byte.is_ascii_whitespace()
                || matches!(byte, b';' | b'&' | b'|' | b'<' | b'>') =>
            {
                at += 1;
            }
            _ => {
                let start = at;
                while at < bytes.len() {
                    let byte = bytes[at];
                    if byte == b'\\' && at + 1 < bytes.len() {
                        at += 2;
                        continue;
                    }
                    if byte.is_ascii_whitespace()
                        || matches!(byte, b'"' | b'\'' | b';' | b'&' | b'|' | b'<' | b'>')
                    {
                        break;
                    }
                    at += 1;
                }
                spans.push((start, at));
            }
        }
    }
    spans
}

/// URL parameters only: `true &code=x` assigns a shell variable. In a
/// here-document `&` is text.
fn review_mask_params(command: &str) -> String {
    let mut output = String::with_capacity(command.len());
    let mut cursor = 0usize;
    for (start, end) in review_shell_token_spans(command) {
        output.push_str(&command[cursor..start]);
        let token = &command[start..end];
        let quoted = match token.as_bytes().first() {
            Some(b'"') => Some('"'),
            Some(b'\'') => Some('\''),
            _ => None,
        };
        output.push_str(&review_mask_query_regions(token, quoted));
        cursor = end;
    }
    output.push_str(&command[cursor..]);
    if command.contains("<<") {
        review_mask_query_regions(&output, None)
    } else {
        output
    }
}

/// Mask `?name=value` style parameters in the query regions of `text`.
///
/// A query starts at `://` or at `?name=`; in a quoted token it also starts at
/// `&name=` behind the opening quote or a variable reference, where an
/// unquoted `&` would end the command instead.
fn review_mask_query_regions(text: &str, quoted: Option<char>) -> String {
    let bytes = text.as_bytes();
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    let mut at = 0usize;
    while at < bytes.len() {
        let region = if bytes[at..].starts_with(b"://")
            || (bytes[at] == b'?' && review_query_name_ahead(text, at + 1))
            || (quoted.is_some()
                && matches!(bytes[at], b'&' | b'?' | b'#')
                && review_query_tail_start(text, at))
        {
            Some(review_query_region_end(text, at))
        } else {
            None
        };
        match region {
            Some(end) => {
                review_mask_region_params(text, at, end, quoted, &mut edits);
                at = end;
            }
            None => at += 1,
        }
    }
    let mut output = String::with_capacity(text.len());
    let mut cursor = 0usize;
    for (start, end, replacement) in &edits {
        if *start < cursor {
            continue;
        }
        output.push_str(&text[cursor..*start]);
        output.push_str(replacement);
        cursor = *end;
    }
    output.push_str(&text[cursor..]);
    output
}

/// The non-blank run of `text` from `at`.
fn review_query_region_end(text: &str, at: usize) -> usize {
    text[at..]
        .find(char::is_whitespace)
        .map_or(text.len(), |rel| at + rel)
}

/// Whether a `name=` parameter opens right behind `at`.
fn review_query_name_ahead(text: &str, at: usize) -> bool {
    let bytes = text.as_bytes();
    let mut cursor = at;
    let mut name = 0usize;
    while cursor < bytes.len()
        && (bytes[cursor].is_ascii_alphanumeric()
            || matches!(
                bytes[cursor],
                b'_' | b'.' | b'~' | b'%' | b'-' | b'[' | b']'
            ))
        && name < 100
    {
        cursor += 1;
        name += 1;
    }
    name > 0 && bytes.get(cursor) == Some(&b'=')
}

/// Whether the `&`/`?`/`#` at `at` opens a query tail of a quoted token:
/// behind the opening quote or a `$VAR` reference run.
fn review_query_tail_start(text: &str, at: usize) -> bool {
    if at == 1 {
        return true;
    }
    let bytes = text.as_bytes();
    let mut end = at;
    while end > 0
        && !matches!(
            bytes[end - 1],
            b' ' | b'\t' | b'\n' | b'\r' | b'&' | b'"' | b'\'' | b'$'
        )
    {
        end -= 1;
    }
    let mut cursor = end;
    if cursor > 0 && bytes[cursor - 1] == b'}' {
        cursor -= 1;
    }
    let word_end = cursor;
    while cursor > 0 && (bytes[cursor - 1].is_ascii_alphanumeric() || bytes[cursor - 1] == b'_') {
        cursor -= 1;
    }
    if cursor == word_end {
        return false;
    }
    if cursor > 0 && bytes[cursor - 1] == b'{' {
        cursor -= 1;
    }
    cursor > 0 && bytes[cursor - 1] == b'$'
}

/// Mask the parameters of one query region.
fn review_mask_region_params(
    text: &str,
    start: usize,
    end: usize,
    quoted: Option<char>,
    edits: &mut Vec<(usize, usize, String)>,
) {
    let bytes = text.as_bytes();
    let mut at = start;
    while at < end {
        if !matches!(bytes[at], b'?' | b'&' | b'#') {
            at += 1;
            continue;
        }
        let mut cursor = at + 1;
        let name_start = cursor;
        while cursor < end
            && (bytes[cursor].is_ascii_alphanumeric()
                || matches!(
                    bytes[cursor],
                    b'_' | b'.' | b'~' | b'%' | b'-' | b'[' | b']'
                ))
            && cursor - name_start < 100
        {
            cursor += 1;
        }
        if cursor == name_start || bytes.get(cursor) != Some(&b'=') {
            at += 1;
            continue;
        }
        let name = &text[name_start..cursor];
        cursor += 1;
        let value_start = cursor;
        while cursor < end {
            let byte = bytes[cursor];
            let stop = if quoted.is_some() {
                matches!(byte, b' ' | b'\t' | b'?' | b'&' | b'#' | b'"' | b'\'')
            } else {
                matches!(
                    byte,
                    b' ' | b'\t'
                        | b';'
                        | b'&'
                        | b'|'
                        | b'<'
                        | b'>'
                        | b'('
                        | b')'
                        | b'{'
                        | b'}'
                        | b'`'
                        | b'$'
                        | b'"'
                        | b'\''
                        | b'\\'
                        | b'#'
                )
            };
            if stop {
                break;
            }
            cursor += 1;
        }
        let value_end = cursor;
        if value_end == value_start || bytes.get(value_end) == Some(&b'(') {
            at = value_end.max(at + 1);
            continue;
        }
        let raw_value = &text[value_start..value_end];
        let keep = quoted == Some('"') && review_expands(raw_value);
        if !keep && crate::url_and_query_guard::is_sensitive_query_parameter(name) {
            let decoded = review_percent_decode(raw_value);
            let plain = decoded.chars().all(|character| {
                character.is_ascii_alphanumeric()
                    || matches!(character, '_' | '.' | '~' | '/' | '+' | '=' | '-')
            });
            let (masked, compared) = if plain {
                (review_mask_value(&decoded), decoded.as_str())
            } else {
                (review_mask_literal(raw_value), raw_value)
            };
            if masked != compared {
                edits.push((value_start, value_end, masked));
            }
        }
        at = value_end.max(at + 1);
    }
}

/// `command` with each unreadable credential replaced by `***`. Works whatever
/// the secret-redaction setting says.
///
/// Vault values never reach a model, a private key's lines mask inside their
/// markers, quoted values and URL parameters mask before the word pass, and
/// the word pass masks what is still exposed, also the copies after `echo`.
#[must_use]
pub fn mask_for_review(command: &str) -> String {
    let mut staged = Redactor::redact_exact_values(command, None);
    staged = review_mask_key_blocks(&staged);
    staged = review_mask_params(&review_mask_quoted(&staged));
    // The display redactor masks the value of a secret-named flag; the copy
    // keeps it, so every copy of an exposed value masks alike.
    let shown = Redactor::redact_text(&review_mask_flag_values(&staged), None);
    let written = review_word_counts(&staged);
    let still_shown = review_word_counts(&shown);
    let mut output = String::with_capacity(staged.len());
    let mut cursor = 0usize;
    for (start, end) in review_word_spans(&staged) {
        output.push_str(&staged[cursor..start]);
        output.push_str(&review_mask_word(
            &staged,
            start,
            end,
            &written,
            &still_shown,
        ));
        cursor = end;
    }
    output.push_str(&staged[cursor..]);
    output
}

/// `command` with the values of secret-named flags replaced: `--token <value>`
/// and `--token=<value>`. A separate value masks only when it is a real word,
/// so `--key of` stays readable.
fn review_mask_flag_values(command: &str) -> String {
    let mut output = String::with_capacity(command.len());
    let mut cursor = 0usize;
    let mut hold_value = false;
    for (start, end) in review_shell_token_spans(command) {
        output.push_str(&command[cursor..start]);
        let token = &command[start..end];
        if hold_value {
            hold_value = false;
            if !token.starts_with('-') && token.chars().count() >= 8 {
                output.push_str(REVIEW_MASK);
            } else {
                output.push_str(token);
            }
        } else if let Some((name, inline)) = flag_name_and_inline_value(token)
            && key_has_secret_keyword(name)
        {
            if let Some(value_start) = inline {
                output.push_str(&token[..value_start]);
                output.push_str(REVIEW_MASK);
            } else {
                output.push_str(token);
                hold_value = true;
            }
        } else {
            output.push_str(token);
        }
        cursor = end;
    }
    output.push_str(&command[cursor..]);
    output
}

/// A flag token's name and its inline `=value` offset, when it carries one.
fn flag_name_and_inline_value(token: &str) -> Option<(&str, Option<usize>)> {
    let (prefix_len, body) = if let Some(body) = token.strip_prefix("--") {
        (2_usize, body)
    } else {
        let body = token.strip_prefix('-')?;
        (1_usize, body)
    };
    if body.is_empty() {
        return None;
    }
    match body.find('=') {
        Some(at) if at > 0 => Some((&body[..at], Some(prefix_len + at + 1))),
        Some(_) => None,
        None => Some((body, None)),
    }
}

/// One 8+ word of the review copy, masked when it is exposed.
fn review_mask_word(
    staged: &str,
    start: usize,
    end: usize,
    written: &BTreeMap<String, usize>,
    still_shown: &BTreeMap<String, usize>,
) -> String {
    let bytes = staged.as_bytes();
    let word = &staged[start..end];
    if bytes.get(end) == Some(&b'(') {
        return word.to_owned();
    }
    if start >= 2
        && staged.is_char_boundary(start - 2)
        && &staged[start - 2..start] == "${"
        && bytes.get(end) == Some(&b'}')
        && word
            .chars()
            .all(|character| character.is_alphanumeric() || character == '_')
    {
        return word.to_owned();
    }
    let exposed =
        still_shown.get(word).copied().unwrap_or(0) < written.get(word).copied().unwrap_or(0);
    let mut output = String::new();
    if word.contains("://") {
        let mut position = 0usize;
        for (url_start, url_end) in review_url_spans(word) {
            output.push_str(&review_mask_glued(&word[position..url_start], exposed));
            output.push_str(&review_mask_url(&word[url_start..url_end]));
            position = url_end;
        }
        output.push_str(&review_mask_glued(&word[position..], exposed));
    } else {
        output.push_str(&review_mask_glued(word, exposed));
    }
    output
}

/// The 8+ words of `text` that the word rules judge.
fn review_word_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start: Option<usize> = None;
    let mut length = 0usize;
    for (index, character) in text.char_indices() {
        let stop = character.is_whitespace()
            || matches!(
                character,
                ';' | '&' | '|' | '<' | '>' | '(' | ')' | '{' | '}' | '`' | '$' | '"' | '\'' | '\\'
            );
        if stop {
            if let Some(begin) = start.take()
                && length >= 8
            {
                spans.push((begin, index));
            }
            length = 0;
        } else {
            if start.is_none() {
                start = Some(index);
            }
            length += 1;
        }
    }
    if let Some(begin) = start
        && length >= 8
    {
        spans.push((begin, text.len()));
    }
    spans
}

/// How often each 8+ word of `text` occurs.
fn review_word_counts(text: &str) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for (start, end) in review_word_spans(text) {
        *counts.entry(text[start..end].to_owned()).or_insert(0) += 1;
    }
    counts
}

/// The URL spans of `word`: a scheme at a word boundary, an optional userinfo,
/// and a body that ends before `,name=` and before a flag.
fn review_url_spans(word: &str) -> Vec<(usize, usize)> {
    let bytes = word.as_bytes();
    let mut spans = Vec::new();
    let mut at = 0usize;
    while at < bytes.len() {
        let preceded_ok = at == 0
            || !matches!(
                bytes[at - 1],
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'+' | b'.' | b'-'
            );
        if preceded_ok && bytes[at].is_ascii_alphabetic() {
            let mut cursor = at + 1;
            while cursor < bytes.len()
                && (bytes[cursor].is_ascii_alphanumeric()
                    || matches!(bytes[cursor], b'+' | b'.' | b'-'))
            {
                cursor += 1;
            }
            if bytes[cursor..].starts_with(b"://") {
                let mut end = cursor + 3;
                let mut scan = end;
                let mut userinfo = None;
                while scan < bytes.len() && !matches!(bytes[scan], b'/' | b'?' | b'#') {
                    if bytes[scan] == b'@' {
                        userinfo = Some(scan);
                        break;
                    }
                    scan += 1;
                }
                if let Some(at_sign) = userinfo {
                    end = at_sign + 1;
                }
                while end < bytes.len() {
                    let byte = bytes[end];
                    if byte == b',' {
                        if review_glue_name_assignment(&word[end + 1..]) {
                            break;
                        }
                        end += 1;
                    } else if byte == b'-' {
                        let preceded_word = end > 0
                            && (bytes[end - 1].is_ascii_alphanumeric() || bytes[end - 1] == b'_');
                        let followed_letter = bytes
                            .get(end + 1)
                            .copied()
                            .is_some_and(|next| next.is_ascii_alphabetic() || next == b'-');
                        if preceded_word || !followed_letter {
                            end += 1;
                        } else {
                            break;
                        }
                    } else {
                        end += 1;
                    }
                }
                spans.push((at, end));
                at = end;
                continue;
            }
        }
        at += 1;
    }
    spans
}

// ---------------------------------------------------------------------------
// Wave 63A: the shell commands behind terminal output. An env dump or a
// secret-bearing file read turns the ENV/YAML assignment pass on; a file a
// reader prints keeps its lines readable, except whole-line secret-named
// `NAME=value` records.
// ---------------------------------------------------------------------------

/// Commands that print the environment (`env`, `printenv`, `set`, `export`,
/// `declare`).
const ENV_DUMP_COMMANDS: &[&str] = &["env", "printenv", "set", "export", "declare"];

/// Basenames of shell start-up files a reader may print.
const SHELL_RC_BASENAMES: &[&str] = &[
    ".bashrc",
    ".bash_profile",
    ".bash_login",
    ".profile",
    ".zshrc",
    ".zprofile",
    ".zlogin",
    ".zshenv",
];

/// Readers whose loose reading never applies (`egrep`, `fgrep`, `rg`, ...).
const PARSED_ONLY_READERS: &[&str] = &["egrep", "fgrep", "rg", "mawk", "gawk"];

/// How one reader's arguments read.
#[derive(Debug, Clone, Copy)]
struct ReaderSpec {
    /// Short options whose value is the rest of the word, else the next word.
    values: &'static str,
    /// Of those, the options that give the pattern or program.
    program: &'static str,
    /// Options with which no text of the file reaches stdout.
    silent: &'static str,
    /// Long options with which no text of the file reaches stdout.
    silent_long: &'static [&'static str],
    /// Filter readers take a pattern or program as their first operand; only
    /// the operands after it are files.
    pattern_first: bool,
    /// Options that search the working tree when no file is named; `None`
    /// searches it always.
    tree: Option<&'static str>,
    /// `git show REV:path`: the file is what follows the colon.
    rev_paths: bool,
}

const PLAIN_READER: ReaderSpec = ReaderSpec {
    values: "",
    program: "",
    silent: "",
    silent_long: &[],
    pattern_first: false,
    tree: Some(""),
    rev_paths: false,
};

const HEAD_READER: ReaderSpec = ReaderSpec {
    values: "nc",
    ..PLAIN_READER
};

const GREP_READER: ReaderSpec = ReaderSpec {
    values: "efmABCdD",
    program: "ef",
    silent: "qlLc",
    silent_long: &[
        "--quiet",
        "--silent",
        "--count",
        "--files-with-matches",
        "--files-without-match",
    ],
    pattern_first: true,
    tree: Some("rR"),
    rev_paths: false,
};

const AWK_READER: ReaderSpec = ReaderSpec {
    values: "fvFe",
    program: "fe",
    silent: "",
    silent_long: &[],
    pattern_first: true,
    tree: Some(""),
    rev_paths: false,
};

const RG_READER: ReaderSpec = ReaderSpec {
    values: concat!("efgt", "TmABC", "djMEr"),
    program: "ef",
    silent: "qlc",
    silent_long: &[
        "--quiet",
        "--silent",
        "--count",
        "--files-with-matches",
        "--files-without-match",
        "--count-matches",
    ],
    pattern_first: true,
    tree: None,
    rev_paths: false,
};

const SED_READER: ReaderSpec = ReaderSpec {
    values: "efl",
    program: "ef",
    silent: "i",
    silent_long: &["--in-place"],
    pattern_first: true,
    tree: Some(""),
    rev_paths: false,
};

const GIT_SHOW_READER: ReaderSpec = ReaderSpec {
    values: "",
    program: "",
    silent: "",
    silent_long: &[],
    pattern_first: false,
    tree: Some(""),
    rev_paths: true,
};

const GIT_GREP_READER: ReaderSpec = ReaderSpec {
    values: "efmABCdD",
    program: "ef",
    silent: "qlLc",
    silent_long: &[
        "--quiet",
        "--silent",
        "--count",
        "--files-with-matches",
        "--files-without-match",
        "--name-only",
    ],
    pattern_first: true,
    tree: None,
    rev_paths: false,
};

/// Commands that read file contents to stdout, plus the filter readers
/// (`grep`/`awk`/`sed`) the model reaches for on config files.
fn file_read_spec(name: &str) -> Option<ReaderSpec> {
    match name {
        "cat" | "type" | "bat" | "less" | "more" | "nl" | "zcat" | "tac" | "view" | "batcat"
        | "get-content" | "gc" => Some(PLAIN_READER),
        "head" | "tail" => Some(HEAD_READER),
        "grep" | "egrep" | "fgrep" => Some(GREP_READER),
        "awk" | "mawk" | "gawk" => Some(AWK_READER),
        "rg" => Some(RG_READER),
        "sed" => Some(SED_READER),
        _ => None,
    }
}

/// The readers `git show` and `git grep` reach.
fn git_read_spec(subcommand: &str) -> Option<ReaderSpec> {
    match subcommand {
        "show" => Some(GIT_SHOW_READER),
        "grep" => Some(GIT_GREP_READER),
        _ => None,
    }
}

/// One token of a reader segment: a word or a redirection.
#[derive(Debug, Clone)]
enum ReadToken {
    Word(String),
    Redirect {
        fd: Option<String>,
        op: char,
        dup: Option<String>,
        here: bool,
    },
}

/// Whether a redirection operator opens at `at`, returning its token and end.
fn redirection_at(bytes: &[u8], at: usize) -> Option<(ReadToken, usize)> {
    let mut cursor = at;
    let mut fd = None;
    if bytes[cursor] == b'&' {
        fd = Some("&".to_owned());
        cursor += 1;
    } else if bytes[cursor].is_ascii_digit() {
        let start = cursor;
        while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
            cursor += 1;
        }
        fd = Some(
            bytes[start..cursor]
                .iter()
                .map(|byte| *byte as char)
                .collect(),
        );
    }
    let (op, width, here) = if bytes[cursor..].starts_with(b">>") {
        ('>', 2, false)
    } else if bytes.get(cursor) == Some(&b'>') {
        ('>', 1, false)
    } else if bytes[cursor..].starts_with(b"<<<") || bytes[cursor..].starts_with(b"<<-") {
        ('<', 3, true)
    } else if bytes[cursor..].starts_with(b"<<") {
        ('<', 2, true)
    } else if bytes.get(cursor) == Some(&b'<') && bytes.get(cursor + 1) != Some(&b'(') {
        ('<', 1, false)
    } else {
        return None;
    };
    cursor += width;
    let mut dup = None;
    if bytes.get(cursor) == Some(&b'&') {
        let mut end = cursor + 1;
        while end < bytes.len() && (bytes[end].is_ascii_digit() || bytes[end] == b'-') {
            end += 1;
        }
        dup = Some(
            bytes[cursor..end]
                .iter()
                .map(|byte| *byte as char)
                .collect(),
        );
        cursor = end;
    }
    Some((ReadToken::Redirect { fd, op, dup, here }, cursor))
}

/// Tokenize one reader segment into words and redirections.
fn read_tokens(segment: &str) -> Vec<ReadToken> {
    let bytes = segment.as_bytes();
    let mut tokens = Vec::new();
    let mut at = 0usize;
    while at < bytes.len() {
        if bytes[at].is_ascii_whitespace() {
            at += 1;
            continue;
        }
        if let Some((token, next)) = redirection_at(bytes, at) {
            tokens.push(token);
            at = next;
            continue;
        }
        let start = at;
        while at < bytes.len() {
            if bytes[at].is_ascii_whitespace() || redirection_at(bytes, at).is_some() {
                break;
            }
            match bytes[at] {
                b'$' if bytes[at..].starts_with(b"$((") => {
                    at += 3;
                    let mut depth = 2usize;
                    while at < bytes.len() && depth > 0 {
                        if bytes[at] == b'(' {
                            depth += 1;
                        }
                        if bytes[at] == b')' {
                            depth -= 1;
                        }
                        at += 1;
                    }
                }
                b'$' if bytes[at..].starts_with(b"$(")
                    || bytes[at..].starts_with(b"$<")
                    || bytes[at..].starts_with(b"$>") =>
                {
                    at += 2;
                    let mut depth = 1usize;
                    while at < bytes.len() && depth > 0 {
                        if bytes[at] == b'(' {
                            depth += 1;
                        }
                        if bytes[at] == b')' {
                            depth -= 1;
                        }
                        at += 1;
                    }
                }
                b'`' => {
                    at += 1;
                    while at < bytes.len() && bytes[at] != b'`' {
                        at += 1;
                    }
                    at = (at + 1).min(bytes.len());
                }
                b'<' | b'>' => {
                    // `<(program)` / `>(program)` is one word piece.
                    if bytes.get(at + 1) == Some(&b'(') {
                        at += 2;
                        let mut depth = 1usize;
                        while at < bytes.len() && depth > 0 {
                            if bytes[at] == b'(' {
                                depth += 1;
                            }
                            if bytes[at] == b')' {
                                depth -= 1;
                            }
                            at += 1;
                        }
                    } else {
                        break;
                    }
                }
                b'&' => break,
                b'\'' => {
                    at += 1;
                    while at < bytes.len() && bytes[at] != b'\'' {
                        at += 1;
                    }
                    at = (at + 1).min(bytes.len());
                }
                b'"' => {
                    at += 1;
                    while at < bytes.len() {
                        if bytes[at] == b'\\' {
                            at = (at + 2).min(bytes.len());
                            continue;
                        }
                        if bytes[at] == b'"' {
                            at += 1;
                            break;
                        }
                        at += 1;
                    }
                }
                b'\\' => at = (at + 2).min(bytes.len()),
                _ => at += 1,
            }
        }
        if at > start {
            tokens.push(ReadToken::Word(segment[start..at].to_owned()));
        } else {
            at += 1;
        }
    }
    tokens
}

/// A segment's words without its redirections, and those as (`kind`, target):
/// `in` a file read through stdin, `err` a file stderr is written to, and
/// `off` when no file text can reach stdout.
fn redirections_of(segment: &str) -> (Vec<String>, Vec<(&'static str, String)>) {
    let tokens = read_tokens(segment);
    let mut words = Vec::new();
    let mut moved = Vec::new();
    let mut iter = tokens.into_iter().peekable();
    while let Some(token) = iter.next() {
        match token {
            ReadToken::Word(word) => {
                let program_file =
                    word.starts_with("<(") && word.ends_with(')') && takes_program_file(&words);
                if word.starts_with("<(") && !program_file {
                    moved.push(("off", word.clone()));
                    for part in word[2..].trim_end_matches(')').split_whitespace() {
                        moved.push(("off", part.to_owned()));
                    }
                } else {
                    words.push(word);
                }
            }
            ReadToken::Redirect { fd, op, dup, here } => {
                if dup.is_none() || dup.as_deref() == Some("&") {
                    let target = iter.peek().map_or_default(next_text);
                    let kind = if op == '<' && !here && !target.starts_with("<(") {
                        "in"
                    } else if fd.as_deref().is_none_or(|fd| fd == "1" || fd == "&") {
                        "off"
                    } else {
                        "err"
                    };
                    moved.push((kind, target));
                    if iter.peek().is_some() {
                        let _ = iter.next();
                    }
                }
            }
        }
    }
    (words, moved)
}

/// A token's text: a word itself, or a redirection's operator.
fn next_text(token: &ReadToken) -> String {
    match token {
        ReadToken::Word(word) => word.clone(),
        ReadToken::Redirect { op, .. } => op.to_string(),
    }
}

/// `grep -f <(program) app.py`: the patterns come from `<(...)`, the text
/// still from the file.
fn takes_program_file(words: &[String]) -> bool {
    let Some((spec, _)) = reader_spec(words) else {
        return false;
    };
    if !spec.program.contains('f') {
        return false;
    }
    let Some(last) = words.last() else {
        return false;
    };
    if last == "--file" {
        return true;
    }
    let bytes = last.as_bytes();
    bytes.len() >= 3
        && bytes[0] == b'-'
        && bytes[1] != b'-'
        && bytes[bytes.len() - 1] == b'f'
        && bytes[1..bytes.len() - 1]
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
}

/// The reader `words` runs, with its arguments.
///
/// `git -C dir show ...` is read past git's own options.
fn reader_spec(words: &[String]) -> Option<(ReaderSpec, Vec<String>)> {
    let first = words.first()?;
    let name = first
        .rsplit('/')
        .next()
        .unwrap_or(first)
        .to_ascii_lowercase();
    if name != "git" {
        let spec = file_read_spec(&name)?;
        return Some((spec, words[1..].to_vec()));
    }
    let mut at = 1usize;
    while at < words.len() && words[at].starts_with('-') {
        at += if matches!(
            words[at].as_str(),
            "-C" | "-c" | "--git-dir" | "--work-tree"
        ) {
            2
        } else {
            1
        };
    }
    let subcommand = words.get(at)?;
    let spec = git_read_spec(subcommand)?;
    Some((spec, words[at + 1..].to_vec()))
}

/// What `-rn` / `-es/q/` / `-i.bak` says. The letters after one that takes a
/// value are that value.
fn short_options(spec: &ReaderSpec, word: &str) -> std::collections::BTreeSet<&'static str> {
    let mut said = std::collections::BTreeSet::new();
    let characters: Vec<char> = word.chars().collect();
    for (index, letter) in characters.iter().enumerate().skip(1) {
        if spec.values.contains(*letter) {
            if spec.program.contains(*letter) {
                said.insert("program");
            }
            if index == characters.len() - 1 {
                said.insert("skip");
            }
            break;
        }
        if spec.silent.contains(*letter) {
            said.insert("silent");
            break;
        }
        if spec.tree.is_some_and(|tree| tree.contains(*letter)) {
            said.insert("tree");
        }
    }
    said
}

/// `-Name:value`, the way PowerShell binds a parameter value.
fn ps_colon_param(word: &str) -> Option<&str> {
    if !word.starts_with('-') {
        return None;
    }
    let colon = word.find(':')?;
    let name = &word[1..colon];
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphabetic()) {
        return None;
    }
    let value = &word[colon + 1..];
    if value.is_empty() {
        return None;
    }
    Some(value)
}

/// `--regexp` / `--expression` / `--file` and their abbreviations give the
/// pattern or program.
fn program_long_option(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("--") else {
        return false;
    };
    rest.starts_with("reg") || rest.starts_with("exp") || rest == "fil" || rest == "file"
}

/// The files among a reader's `words`, and what its options said.
fn file_operands(
    spec: &ReaderSpec,
    words: &[String],
) -> (Vec<String>, std::collections::BTreeSet<&'static str>) {
    let mut operands: Vec<String> = Vec::new();
    let mut said = std::collections::BTreeSet::new();
    if spec.tree.is_none() {
        said.insert("tree");
    }
    let mut skip = false;
    let mut at = 0usize;
    while at < words.len() {
        let word = &words[at];
        if skip {
            skip = false;
            at += 1;
            continue;
        }
        if word == "--" {
            operands.extend(words[at + 1..].iter().cloned());
            break;
        }
        if !word.starts_with('-') {
            operands.push(word.clone());
        } else if word.starts_with("--") {
            let name = word.split('=').next().unwrap_or(word);
            if !spec.program.is_empty() && program_long_option(name) {
                said.insert("program");
            } else if spec
                .silent_long
                .iter()
                .any(|option| option.starts_with(name))
            {
                said.insert("silent");
            } else if name.contains("recursive") {
                said.insert("tree");
            }
        } else if !spec.pattern_first {
            if let Some(value) = ps_colon_param(word) {
                operands.push(value.to_owned());
            } else {
                let now = short_options(spec, word);
                skip = now.contains("skip");
                said.extend(now);
            }
        } else {
            let now = short_options(spec, word);
            skip = now.contains("skip");
            said.extend(now);
        }
        at += 1;
    }
    if spec.pattern_first && !said.contains("program") {
        operands = operands.into_iter().skip(1).collect();
    }
    if spec.rev_paths {
        operands = operands
            .iter()
            .filter_map(|word| word.rsplit_once(':').map(|(_, path)| path.to_owned()))
            .collect();
    }
    (operands, said)
}

/// The file read one command of a pipeline makes, or `None` when it runs no
/// reader.
///
/// It prints file text only when it names a file or searches the tree
/// (`grep -rn KEY`) without a silent option. Not when a pipe feeds it
/// (`env | grep -m 1 KEY` filters that pipe), when its input is a
/// here-document or a program's output, or when its stdout goes to a file
/// (`cat > app.py <<EOF`).
fn read_in_segment(segment: &str, piped: bool) -> Option<(Vec<String>, bool)> {
    let (words, moved) = redirections_of(segment);
    let (spec, args) = reader_spec(&words)?;
    let (mut operands, said) = file_operands(&spec, &args);
    let kinds: std::collections::BTreeSet<&'static str> =
        moved.iter().map(|(kind, _)| *kind).collect();
    let reads_file = !operands.is_empty() || kinds.contains("in") || said.contains("tree");
    operands.extend(moved.iter().map(|(_, target)| target.clone()));
    let prints = reads_file && !piped && !said.contains("silent") && !kinds.contains("off");
    Some((operands, prints))
}

/// What a reader's operands were before its arguments were parsed: every word
/// of its `| ; &` segment that is no option, the lines after it and
/// here-document bodies included. Kept for the secret-file check, which so
/// still sees a file named behind a wrapper on a later line.
fn loose_operands(command: &str) -> Vec<Vec<String>> {
    let mut found = Vec::new();
    for (_piped, segment) in command_split_segments(command, false) {
        let words: Vec<&str> = segment.split_whitespace().collect();
        let Some(first) = words.first() else {
            continue;
        };
        let name = first
            .rsplit('/')
            .next()
            .unwrap_or(first)
            .to_ascii_lowercase();
        let Some(spec) = file_read_spec(&name) else {
            continue;
        };
        if PARSED_ONLY_READERS.contains(&name.as_str()) {
            continue;
        }
        let mut plain: Vec<String> = Vec::new();
        for word in &words[1..] {
            let colon = if spec.pattern_first {
                None
            } else {
                ps_colon_param(word)
            };
            if colon.is_some() || !word.starts_with('-') {
                plain.push(colon.map_or_else(|| (*word).to_owned(), str::to_owned));
            }
        }
        if spec.pattern_first {
            plain = plain.into_iter().skip(1).collect();
        }
        found.push(plain);
    }
    found
}

/// The words of `command` that may name a file a reader reads, one list per
/// reader: the parsed operands of each reader, then the loose ones.
#[must_use]
pub fn file_read_operands(command: &str) -> Vec<Vec<String>> {
    if command.is_empty() {
        return Vec::new();
    }
    let mut found = Vec::new();
    for (piped, segment) in command_split_segments(command, true) {
        if let Some((operands, _)) = read_in_segment(&segment, piped) {
            found.push(operands);
        }
    }
    found.extend(loose_operands(command));
    found
}

/// Whether a reader in `command` prints a file's text to stdout.
#[must_use]
pub fn prints_a_file(command: &str) -> bool {
    if command.is_empty() {
        return false;
    }
    for (piped, segment) in command_split_segments(command, true) {
        if let Some((_, prints)) = read_in_segment(&segment, piped)
            && prints
        {
            return true;
        }
    }
    false
}

/// Whether an operand names a file whose contents are credentials.
///
/// `.env` per the workspace guide, a shell rc or profile, `.netrc`, Hermes'
/// own `config.yaml`, and the cloud credential stores.
#[must_use]
pub fn is_secret_file_arg(arg: &str) -> bool {
    let trimmed = arg.trim_matches(['"', '\'']);
    let lowered = trimmed.to_ascii_lowercase();
    let basename = lowered.rsplit(['/', '\\']).next().unwrap_or(&lowered);
    if basename == ".env" || basename.starts_with(".env.") {
        return true;
    }
    if SHELL_RC_BASENAMES.contains(&basename) {
        return true;
    }
    if basename == ".netrc" {
        return true;
    }
    if basename == "credentials" && lowered.contains(".aws") {
        return true;
    }
    basename == "config.yaml" && (lowered.contains(".hermes") || lowered.contains("hermes_home"))
}

/// Whether `command` reads a secret-bearing file to stdout.
///
/// Defense-in-depth, not a boundary: indirect reads (`sudo cat .env`,
/// `$(cat .env)`, unresolved variable paths) are not detected, matching the
/// env-dump classification.
#[must_use]
pub fn command_reads_secret_file(command: &str) -> bool {
    if command.is_empty() {
        return false;
    }
    file_read_operands(command)
        .iter()
        .any(|operands| operands.iter().any(|arg| is_secret_file_arg(arg)))
}

/// Whether `option` takes its value as the next word.
///
/// `-u root` and `-fu root` do; in `-uroot` the value is the rest of the
/// option.
fn value_is_next_word(option: &str, values: &str) -> bool {
    if option.starts_with("--") {
        return false;
    }
    match option.chars().position(|letter| values.contains(letter)) {
        Some(at) => at == option.chars().count() - 1,
        None => false,
    }
}

/// Whether `ps` arguments print each process's environment.
fn ps_prints_environment(args: &[String]) -> bool {
    let attached_value = ['o', 'p', 'u', 'U', 'g', 'G', 't', 'O'];
    let value_options = "opuUCgGtOkq";
    let mut value_next = false;
    for arg in args {
        if value_next || arg.starts_with("--") {
            value_next = false;
        } else if arg.starts_with('-') {
            let prefix: String = arg
                .chars()
                .take_while(|letter| !attached_value.contains(letter))
                .collect();
            if prefix.contains('E') {
                return true;
            }
            value_next = value_is_next_word(arg, value_options);
        } else if arg.chars().all(|c| c.is_ascii_alphabetic()) && arg.contains('e') {
            return true;
        }
    }
    false
}

/// The span of the pid in `/proc/<pid>`, or `None`.
fn proc_pid_span(bytes: &[u8], cursor: usize) -> Option<usize> {
    if bytes.get(cursor) == Some(&b'*') {
        return Some(cursor + 1);
    }
    if bytes[cursor..].starts_with(b"thread-self") {
        return Some(cursor + "thread-self".len());
    }
    if bytes[cursor..].starts_with(b"self") {
        return Some(cursor + "self".len());
    }
    if bytes.get(cursor) == Some(&b'$') {
        let mut at = cursor + 1;
        if bytes.get(at) == Some(&b'{') {
            let close = bytes[at + 1..].iter().position(|byte| *byte == b'}')? + at + 1;
            if bytes[at + 1..close]
                .iter()
                .any(|byte| matches!(byte, b'/' | b'}'))
            {
                return None;
            }
            return Some(close + 1);
        }
        if bytes.get(at) == Some(&b'(') {
            let close = bytes[at + 1..].iter().position(|byte| *byte == b')')? + at + 1;
            if bytes[at + 1..close].contains(&b'(') {
                return None;
            }
            return Some(close + 1);
        }
        let word_start = at;
        while at < bytes.len() && (bytes[at].is_ascii_alphanumeric() || bytes[at] == b'_') {
            at += 1;
        }
        if at > word_start {
            return Some(at);
        }
        if matches!(bytes.get(at), Some(b'!' | b'$')) {
            return Some(at + 1);
        }
        return None;
    }
    let mut at = cursor;
    while at < bytes.len() && bytes[at].is_ascii_digit() {
        at += 1;
    }
    (at > cursor).then_some(at)
}

/// Whether `text` names a `/proc/<pid>/environ` file, inline pids included.
fn proc_environ_path(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut search = 0usize;
    while let Some(rel) = text[search..].find("/proc/") {
        let start = search + rel;
        let preceded_ok = start == 0
            || !matches!(
                bytes[start - 1],
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'.' | b'/' | b'~' | b'}' | b'-'
            );
        if preceded_ok
            && let Some(pid_end) = proc_pid_span(bytes, start + "/proc/".len())
            && bytes[pid_end..].starts_with(b"/environ")
        {
            let after = bytes.get(pid_end + "/environ".len()).copied();
            if after.is_none_or(|byte| {
                !(byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'/' | b'-'))
            }) {
                return true;
            }
        }
        search = start + 1;
    }
    false
}

/// Whether `command` names `/proc/<pid>/environ` with a `$(...)` for the pid
/// that holds a pipe.
#[must_use]
pub fn looks_up_environ_through_a_pipe(command: &str) -> bool {
    let bytes = command.as_bytes();
    let mut search = 0usize;
    while let Some(rel) = command[search..].find("/proc/") {
        let start = search + rel;
        let preceded_ok = start == 0
            || !matches!(
                bytes[start - 1],
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'.' | b'/' | b'~' | b'}' | b'-'
            );
        if !preceded_ok {
            search = start + 1;
            continue;
        }
        let cursor = start + "/proc/".len();
        let pid_end = if bytes.get(cursor) == Some(&b'$') && bytes.get(cursor + 1) == Some(&b'(') {
            bytes[cursor + 2..]
                .iter()
                .position(|byte| *byte == b')')
                .and_then(|rel| {
                    let inner = &bytes[cursor + 2..cursor + 2 + rel];
                    let piped = inner.iter().any(|byte| matches!(byte, b'|' | b';' | b'&'))
                        && !inner.contains(&b'(');
                    piped.then(|| cursor + 2 + rel + 1)
                })
        } else if bytes.get(cursor) == Some(&b'`') {
            bytes[cursor + 1..]
                .iter()
                .position(|byte| *byte == b'`')
                .and_then(|rel| {
                    let inner = &bytes[cursor + 1..cursor + 1 + rel];
                    let piped = inner.iter().any(|byte| matches!(byte, b'|' | b';' | b'&'));
                    piped.then(|| cursor + 1 + rel + 1)
                })
        } else {
            None
        };
        if let Some(pid_end) = pid_end
            && bytes[pid_end..].starts_with(b"/environ")
        {
            let after = bytes.get(pid_end + "/environ".len()).copied();
            if after.is_none_or(|byte| {
                !(byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'/' | b'-'))
            }) {
                return true;
            }
        }
        search = start + 1;
    }
    false
}

/// Whether one command of a pipeline prints a process's environment.
///
/// `ps e` / `ps eww` (BSD-style letters, Linux and macOS) and macOS `ps -E`
/// append each process's environment to its command line;
/// `/proc/<pid>/environ` is that environment as a file. `ps -e` / `-ef`
/// select every process and are not environment dumps.
#[must_use]
pub fn prints_process_environment(segment: &str) -> bool {
    let tokens = segment_tokens(segment);
    let Some(first) = tokens.first() else {
        return false;
    };
    let mut at = 0usize;
    let wrapper_values: Option<&str> = match first.rsplit('/').next().unwrap_or(first) {
        "sudo" => Some("ughpCDRTUrt"),
        "doas" => Some("uC"),
        _ => None,
    };
    if wrapper_values.is_some() {
        at = 1;
        while let Some(word) = tokens.get(at) {
            if !word.starts_with('-') {
                break;
            }
            at += if value_is_next_word(word, wrapper_values.unwrap_or("")) {
                2
            } else {
                1
            };
        }
    }
    if let Some(word) = tokens.get(at)
        && word.rsplit('/').next() == Some("ps")
    {
        return ps_prints_environment(&tokens[at + 1..]);
    }
    // A reader names the file among its operands; its pattern is not one
    // (`grep /proc/self/environ notes.md`).
    let operands = read_in_segment(segment, false).map(|(operands, _)| operands);
    let texts: Vec<String> = operands.map_or_else(
        || vec![tokens.join(" ")],
        |operands| {
            operands
                .iter()
                .map(|word| word.replace(['\'', '"'], ""))
                .collect()
        },
    );
    texts.iter().any(|text| proc_environ_path(text))
}

/// Split a segment into words the way a shell list reads them: quotes group,
/// and their characters come off.
fn segment_tokens(segment: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for character in segment.chars() {
        if escaped {
            current.push(character);
            escaped = false;
            continue;
        }
        match quote {
            Some(open) => {
                if character == '\\' && open == '"' {
                    escaped = true;
                    continue;
                }
                if character == open {
                    quote = None;
                } else {
                    current.push(character);
                }
            }
            None => match character {
                '\\' => escaped = true,
                '"' | '\'' => quote = Some(character),
                character if character.is_whitespace() => {
                    if !current.is_empty() {
                        tokens.push(std::mem::take(&mut current));
                    }
                }
                character => current.push(character),
            },
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

/// Whether `command` prints a process environment or looks one up.
///
/// `env`, `printenv`, `set`, `export`, and `declare` are looked for per
/// `| ; &` segment only: a later line of a script that starts with `set -e`
/// or `export NAME=value` prints nothing. A process's environment is looked
/// for in every line.
#[must_use]
pub fn is_env_dump_command(command: &str) -> bool {
    if command.is_empty() {
        return false;
    }
    if looks_up_environ_through_a_pipe(command) {
        return true;
    }
    command_split_segments(command, false)
        .iter()
        .any(|(_piped, segment)| {
            segment_tokens(segment)
                .first()
                .is_some_and(|first| ENV_DUMP_COMMANDS.contains(&first.as_str()))
        })
        || command_split_segments(command, true)
            .iter()
            .any(|(_piped, segment)| prints_process_environment(segment))
}

/// Strip the command prefixes a segment may open with: shell keywords, group
/// openers, and `NAME=value` assignments.
fn strip_command_prefix(segment: &str) -> String {
    let mut rest = segment.trim_start().to_owned();
    loop {
        let mut stripped = false;
        for keyword in [
            "if", "then", "do", "else", "elif", "while", "until", "time", "!", "{",
        ] {
            if let Some(after) = rest.strip_prefix(keyword)
                && after.starts_with(char::is_whitespace)
            {
                rest = after.trim_start().to_owned();
                stripped = true;
                break;
            }
        }
        if !stripped && rest.starts_with('(') {
            rest = rest[1..].trim_start().to_owned();
            stripped = true;
        }
        if !stripped {
            stripped = strip_assignment_prefix(&mut rest);
        }
        if !stripped {
            break;
        }
    }
    rest
}

/// Strip one `NAME=value ` assignment prefix off `rest`.
fn strip_assignment_prefix(rest: &mut String) -> bool {
    let bytes = rest.as_bytes();
    if bytes.is_empty() || !(bytes[0].is_ascii_alphabetic() || bytes[0] == b'_') {
        return false;
    }
    let mut at = 0usize;
    while at < bytes.len() && (bytes[at].is_ascii_alphanumeric() || bytes[at] == b'_') {
        at += 1;
    }
    if bytes.get(at) != Some(&b'=') {
        return false;
    }
    at += 1;
    if bytes[at..].starts_with(b"$(") {
        let mut depth = 0usize;
        while at < bytes.len() {
            if bytes[at] == b'(' {
                depth += 1;
            }
            if bytes[at] == b')' {
                depth -= 1;
                if depth == 0 {
                    at += 1;
                    break;
                }
            }
            at += 1;
        }
    } else if bytes.get(at) == Some(&b'`') {
        at += 1;
        while at < bytes.len() && bytes[at] != b'`' {
            at += 1;
        }
        at = (at + 1).min(bytes.len());
    } else if matches!(bytes.get(at), Some(b'\'' | b'"')) {
        let open = bytes[at];
        at += 1;
        while at < bytes.len() && bytes[at] != open {
            at += 1;
        }
        at = (at + 1).min(bytes.len());
    }
    while at < bytes.len()
        && !bytes[at].is_ascii_whitespace()
        && !matches!(bytes[at], b'\'' | b'"' | b'`' | b'(' | b')')
    {
        at += 1;
    }
    if !bytes
        .get(at)
        .copied()
        .is_some_and(|byte| (byte as char).is_whitespace())
    {
        return false;
    }
    *rest = rest[at..].trim_start().to_owned();
    true
}

/// Flush one split segment, dropping empties and command prefixes.
fn push_split_segment(
    segments: &mut Vec<(bool, String)>,
    buf: &mut String,
    piped: bool,
    lines: bool,
) {
    let trimmed = buf.trim().to_owned();
    buf.clear();
    let segment = if lines {
        strip_command_prefix(&trimmed)
    } else {
        trimmed
    };
    if !segment.is_empty() {
        segments.push((piped, segment));
    }
}

/// Where the here-document opened at the `<` pair at `at` points, with the
/// index past its delimiter word.
fn heredoc_delimiter_at(characters: &[char], at: usize) -> Option<(String, usize)> {
    if characters.get(at) != Some(&'<') || characters.get(at + 1) != Some(&'<') {
        return None;
    }
    if characters.get(at + 2) == Some(&'<') {
        return None;
    }
    let mut cursor = at + 2;
    if characters.get(cursor) == Some(&'-') {
        cursor += 1;
    }
    while matches!(characters.get(cursor), Some(' ' | '\t')) {
        cursor += 1;
    }
    if characters.get(cursor) == Some(&'\\') {
        cursor += 1;
    }
    let quote = match characters.get(cursor) {
        Some('"' | '\'') => {
            let open = characters[cursor];
            cursor += 1;
            Some(open)
        }
        _ => None,
    };
    let start = cursor;
    while cursor < characters.len()
        && (characters[cursor].is_ascii_alphanumeric()
            || matches!(characters[cursor], '_' | '.' | '-'))
    {
        cursor += 1;
    }
    if cursor == start {
        return None;
    }
    let delimiter: String = characters[start..cursor].iter().collect();
    if let Some(open) = quote {
        if characters.get(cursor) != Some(&open) {
            return None;
        }
        cursor += 1;
    }
    Some((delimiter, cursor))
}

/// Skip the bodies of the here-documents `heredocs` opened, returning the
/// index past their closing lines. A body can hold anything: an apostrophe, a
/// line that reads like a command.
fn skip_heredoc_bodies(characters: &[char], mut at: usize, heredocs: &mut Vec<String>) -> usize {
    for delimiter in heredocs.drain(..) {
        let mut scan = at;
        loop {
            if scan >= characters.len() {
                return at;
            }
            let line_end = characters[scan..]
                .iter()
                .position(|character| *character == '\n')
                .map_or(characters.len(), |rel| scan + rel);
            let line: String = characters[scan..line_end].iter().collect();
            let trimmed = line.trim_start_matches('\t').trim_end_matches([' ', '\t']);
            if trimmed == delimiter {
                at = (line_end + 1).min(characters.len());
                break;
            }
            if line_end >= characters.len() {
                return at;
            }
            scan = line_end + 1;
        }
    }
    at
}

/// Pipeline/sequence segments of a command, split only on unquoted `| ; &`
/// (and newlines with `lines`), each with whether a pipe feeds its stdin.
///
/// An `awk '{print $1; print $2}'` program or a `grep 'foo|bar'` pattern stays
/// one segment. Backslash is not an escape for Windows paths, except before a
/// quote or a parenthesis with `lines`. A here-document's body is text, not
/// commands. `&>file` and `2>&1` redirect a stream; they end no command.
fn command_split_segments(command: &str, lines: bool) -> Vec<(bool, String)> {
    let characters: Vec<char> = command.chars().collect();
    let mut segments: Vec<(bool, String)> = Vec::new();
    let mut buf = String::new();
    let mut quote: Option<char> = None;
    let mut piped = false;
    let mut separators = String::new();
    let mut at = 0usize;
    let mut heredocs: Vec<String> = Vec::new();
    while at < characters.len() {
        let ch = characters[at];
        at += 1;
        if lines
            && ch == '\\'
            && quote != Some('\'')
            && matches!(characters.get(at), Some('\\' | '\'' | '"' | '(' | ')'))
        {
            buf.push(ch);
            buf.push(characters[at]);
            at += 1;
            continue;
        }
        if let Some(open) = quote {
            buf.push(ch);
            if ch == open {
                quote = None;
            }
            continue;
        }
        if lines && ch == '\n' {
            if buf.ends_with('\\') {
                buf.pop();
                continue;
            }
            at = skip_heredoc_bodies(&characters, at, &mut heredocs);
            if separators.is_empty() {
                push_split_segment(&mut segments, &mut buf, piped, lines);
                piped = false;
                separators.push('\n');
            }
            continue;
        }
        if ch == '#'
            && lines
            && (buf.is_empty() || buf.chars().last().is_some_and(char::is_whitespace))
        {
            while at < characters.len() && characters[at] != '\n' {
                at += 1;
            }
            continue;
        }
        let redirect = ch == '&'
            && lines
            && (characters.get(at) == Some(&'>')
                || buf
                    .chars()
                    .last()
                    .is_some_and(|last| matches!(last, '<' | '>')));
        if matches!(ch, '|' | ';' | '&') && !redirect {
            push_split_segment(&mut segments, &mut buf, piped, lines);
            separators.push(ch);
            continue;
        }
        if !separators.is_empty() && !ch.is_whitespace() {
            piped = separators == "|" || separators == "|&";
            separators.clear();
        }
        if matches!(ch, '"' | '\'') {
            quote = Some(ch);
        } else if lines && ch == '<' {
            let arithmetic = buf.trim_start().starts_with("let ")
                || (buf.contains("$((") && !buf.contains("))"));
            if let Some((delimiter, _)) = heredoc_delimiter_at(&characters, at - 1)
                && !arithmetic
            {
                heredocs.push(delimiter);
            }
        }
        buf.push(ch);
    }
    push_split_segment(&mut segments, &mut buf, piped, lines);
    segments
}

/// Whether `output` reads as NUL-separated `NAME=value` records, the shape
/// `/proc/<pid>/environ` and `printenv -0` print.
fn nul_records_shape(output: &str) -> bool {
    let bytes = output.as_bytes();
    for at in 0..bytes.len() {
        let boundary = at == 0 || bytes[at - 1] == 0;
        if !boundary || !(bytes[at].is_ascii_alphabetic() || bytes[at] == b'_') {
            continue;
        }
        let mut cursor = at + 1;
        while cursor < bytes.len()
            && (bytes[cursor].is_ascii_alphanumeric() || bytes[cursor] == b'_')
        {
            cursor += 1;
        }
        if bytes.get(cursor) != Some(&b'=') {
            continue;
        }
        cursor += 1;
        let value_end = bytes[cursor..]
            .iter()
            .position(|byte| *byte == 0)
            .map_or(bytes.len(), |rel| cursor + rel);
        if value_end >= bytes.len() {
            continue;
        }
        let after = value_end + 1;
        if after >= bytes.len()
            || bytes[after] == 0
            || bytes[after].is_ascii_alphabetic()
            || bytes[after] == b'_'
        {
            return true;
        }
    }
    false
}

/// A whole line of `NAME=value`, optionally `export`-prefixed, with no space
/// around the `=`: the `.env` / `env` shape.
fn env_dump_assignment(line: &str) -> Option<(&str, &str)> {
    let body = line
        .strip_prefix("export ")
        .or_else(|| line.strip_prefix("export\t"))
        .unwrap_or(line);
    let equals = body.find('=')?;
    let name = &body[..equals];
    if name.is_empty()
        || !name
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || character == '_')
        || name
            .chars()
            .next()
            .is_some_and(|character| character.is_ascii_digit())
    {
        return None;
    }
    let value = &body[equals + 1..];
    if value.is_empty() || value.starts_with(' ') || value.starts_with('\t') {
        return None;
    }
    Some((name, value))
}

/// Mask whole-line secret-named `NAME=value` lines, the env-dump shape
/// whatever program printed them.
fn redact_env_dump_lines(output: &str) -> String {
    output
        .split_inclusive('\n')
        .map(|line| {
            let trimmed = line.strip_suffix('\n').unwrap_or(line);
            match env_dump_assignment(trimmed).filter(|(name, value)| {
                is_python_repr_secret_key(name) || looks_like_opaque_credential(value)
            }) {
                Some((_name, value)) => {
                    let mut masked = String::with_capacity(line.len() + REDACTED.len());
                    masked.push_str(&trimmed[..trimmed.len() - value.len()]);
                    masked.push_str(REDACTED);
                    if line.ends_with('\n') {
                        masked.push('\n');
                    }
                    masked
                }
                None => line.to_owned(),
            }
        })
        .collect()
}

/// The single redaction policy for all terminal-output surfaces: the
/// ENV/YAML-assignment pass runs only when `command` is an env dump or reads a
/// secret-bearing file (`.env`, a shell rc, a credential store, Hermes' own
/// `config.yaml`); otherwise source-preserving redaction avoids false
/// positives on source and config dumps, except whole-line secret-named
/// `NAME=value` lines, which mask unless `command` prints a file.
///
/// `/proc/<pid>/environ` and `printenv -0` end each record with NUL, not a
/// newline: a masked value ends there too.
#[must_use]
pub fn redact_terminal_output(output: &str, command: Option<&str>) -> String {
    if output.is_empty() {
        return output.to_owned();
    }
    let secret_file = command.is_some_and(command_reads_secret_file);
    let env_dump = command.is_some_and(is_env_dump_command);
    let code_file = !(secret_file || env_dump);
    let file_text = code_file && command.is_some_and(prints_a_file);
    if nul_records_shape(output) {
        output
            .split('\0')
            .map(|record| redact_terminal_text(record, code_file, secret_file, file_text))
            .collect::<Vec<_>>()
            .join("\0")
    } else {
        redact_terminal_text(output, code_file, secret_file, file_text)
    }
}

/// One NUL record or whole output, redacted.
fn redact_terminal_text(
    output: &str,
    code_file: bool,
    secret_file: bool,
    file_text: bool,
) -> String {
    let mut redacted = if code_file {
        Redactor::redact_file_content(output, None)
    } else {
        Redactor::redact_text(output, None)
    };
    // A credential store's own shape has no `NAME=value` delimiter.
    if secret_file {
        redacted = redact_netrc_lines(&redacted);
    }
    // Python-repr diagnostics leak `{'API_KEY': '…'}`; the pass runs on
    // source-preserving output too, where high-confidence key names are enough.
    if code_file && redacted.contains(':') && (redacted.contains('\'') || redacted.contains('"')) {
        redacted = redact_python_repr_fields(&redacted);
    }
    // Whole-line NAME=value is the env-dump shape whatever program printed it.
    // A file a reader prints is judged by its name above, so source and config
    // reads keep every line.
    if code_file && redacted.contains('=') && !file_text {
        redact_env_dump_lines(&redacted)
    } else {
        redacted
    }
}

/// The byte span of a `.netrc` `password` value on one line.
fn netrc_password_span(line: &str) -> Option<(usize, usize)> {
    let bytes = line.as_bytes();
    let mut at = 0usize;
    while at < bytes.len() {
        while at < bytes.len() && bytes[at].is_ascii_whitespace() {
            at += 1;
        }
        let token_start = at;
        while at < bytes.len() && !bytes[at].is_ascii_whitespace() {
            at += 1;
        }
        if token_start == at || !line[token_start..at].eq_ignore_ascii_case("password") {
            continue;
        }
        let mut value_start = at;
        while value_start < bytes.len() && bytes[value_start].is_ascii_whitespace() {
            value_start += 1;
        }
        let mut value_end = value_start;
        while value_end < bytes.len() && !bytes[value_end].is_ascii_whitespace() {
            value_end += 1;
        }
        if value_start < value_end {
            return Some((value_start, value_end));
        }
    }
    None
}

/// Mask the `password` token of `machine … login … password <secret>` lines.
fn redact_netrc_lines(output: &str) -> String {
    let mut masked = String::with_capacity(output.len());
    for line in output.split_inclusive('\n') {
        if let Some((start, end)) = netrc_password_span(line) {
            masked.push_str(&line[..start]);
            masked.push_str(REDACTED);
            masked.push_str(&line[end..]);
        } else {
            masked.push_str(line);
        }
    }
    masked
}

/// One Python-repr quoted string's content span and the byte past its quote.
fn repr_string_span_at(text: &str, at: usize) -> Option<(usize, usize, usize)> {
    let bytes = text.as_bytes();
    let quote = *bytes.get(at)?;
    if quote != b'\'' && quote != b'"' {
        return None;
    }
    let mut cursor = at + 1;
    while cursor < bytes.len() {
        if bytes[cursor] == b'\\' {
            cursor += 2;
            continue;
        }
        if bytes[cursor] == quote {
            return Some((at + 1, cursor, cursor + 1));
        }
        cursor += 1;
    }
    None
}

/// Mask the values of secret-named Python-repr dict fields:
/// `{'BRAVE_API_KEY': '…'}` and the double-quoted JSON spelling alike.
fn redact_python_repr_fields(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let mut at = 0usize;
    while at < bytes.len() {
        if !matches!(bytes[at], b'\'' | b'"') {
            at += 1;
            continue;
        }
        let Some((key_start, key_end, next)) = repr_string_span_at(text, at) else {
            at += 1;
            continue;
        };
        let mut cursor = next;
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        if bytes.get(cursor) != Some(&b':') {
            at = next;
            continue;
        }
        cursor += 1;
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        let Some((value_start, value_end, value_next)) = repr_string_span_at(text, cursor) else {
            at = next;
            continue;
        };
        if value_start < value_end && is_python_repr_secret_key(&text[key_start..key_end]) {
            spans.push((value_start, value_end));
        }
        at = value_next.max(next);
    }
    replace_spans(text, spans).into_owned()
}

// ---------------------------------------------------------------------------
// Wave 63A: known key formats in the result of a tool that does not mask its
// own output. An MCP server's tool, a web or browser tool, and a plugin's tool
// hand back text no redactor has seen, so `mask_key_shapes` gives it the rules
// of a source-file read: key prefixes, private keys, auth headers, JWTs, and
// the password of a connection string or a URL login are masked, while the
// `NAME=value` lines and JSON fields of ordinary data stay.
//
// Two things these results carry as data are kept. Phone numbers, and a lone
// base64 JSON object (`eyJ...` with no second part): servers hand out page
// cursors in that form and expect them back unchanged, and it is not a usable
// token without the parts after the dot. A JWT with a payload or a signature
// is still masked whole.
//
// Most of these results are JSON. The redactor's rules are written for plain
// text, so each string is masked as the text it stands for and everything
// else in the document stays byte for byte as the tool wrote it.
// ---------------------------------------------------------------------------

/// Stands in for a kept value while the redactor runs.
const MARK: &str = "qHELDq";

/// One string of a document, masked as the text it stands for. The line end
/// keeps `a=1&token=x` from being read as a whole form body, which is a rule
/// for a text that is nothing else.
fn mask_field_text(value: &str) -> String {
    if value.is_empty() {
        return value.to_owned();
    }
    let mut staged = value.to_owned();
    staged.push('\n');
    let masked = mask_plain_text(&staged);
    masked.strip_suffix('\n').unwrap_or(&masked).to_owned()
}

/// `text` with known key formats masked, under the secret-redaction setting.
#[must_use]
pub fn mask_key_shapes(text: &str) -> String {
    redact_json_credential_fields(&mask_json_documents(text, mask_plain_text))
}

/// The JSON documents `text` starts with, masked string by string, and what
/// follows them (a note Hermes added, text that is no JSON) with `plain_mask`.
fn mask_json_documents(text: &str, plain_mask: fn(&str) -> String) -> String {
    let bytes = text.as_bytes();
    let mut output = String::new();
    let mut pos = 0usize;
    loop {
        let mut cursor = pos;
        while cursor < bytes.len() && (bytes[cursor] as char).is_whitespace() {
            cursor += 1;
        }
        if !matches!(bytes.get(cursor), Some(b'{' | b'[' | b'"')) {
            break;
        }
        let start = cursor;
        let mut deserializer =
            serde_json::Deserializer::from_str(&text[start..]).into_iter::<serde_json::Value>();
        let Some(parsed) = deserializer.next() else {
            break;
        };
        let Ok(_value) = parsed else {
            break;
        };
        let end = start + deserializer.byte_offset();
        if end <= start {
            break;
        }
        if bytes[start] == b'"' && (pos != 0 || !text[end..].trim().is_empty()) {
            break;
        }
        output.push_str(&text[pos..start]);
        output.push_str(&mask_json_document(&text[start..end]));
        pos = end;
    }
    output.push_str(&plain_mask(&text[pos..]));
    output
}

/// A valid JSON document with its strings masked. Only a string that changed
/// is written anew, which can spell an escape in the rest of that string
/// differently (`\/` becomes `/`).
fn mask_json_document(document: &str) -> String {
    let mut staged = document.to_owned();
    if staged.contains("PRIVATE") || staged.contains("KEY") {
        staged = mask_key_lines_across_strings(&staged);
    }
    let bytes = staged.as_bytes();
    let mut output = String::new();
    let mut cursor = 0usize;
    let mut at = 0usize;
    while at < bytes.len() {
        if bytes[at] != b'"' {
            at += 1;
            continue;
        }
        let Some(close) = json_string_end(&staged, at) else {
            at += 1;
            continue;
        };
        output.push_str(&staged[cursor..at]);
        let raw = &staged[at..close];
        let value = serde_json::from_str::<String>(raw).unwrap_or_default();
        let masked = mask_json_documents(&value, mask_field_text);
        if masked == value {
            output.push_str(raw);
        } else {
            output.push_str(&json_spell(&masked));
        }
        cursor = close;
        at = close;
    }
    output.push_str(&staged[cursor..]);
    let mut masked = output;
    // An argument list keeps a flag and its value in two strings, so only the
    // document shows the pair.
    if masked.contains("\"-") {
        masked = mask_json_argument_lists(&masked);
    }
    masked
}

/// A document's argument lists: `"--token", "aB3x..."` masks the value string,
/// unless the pair stands in an option table's row of plain words, or the flag
/// names nothing secret.
fn mask_json_argument_lists(document: &str) -> String {
    let bytes = document.as_bytes();
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    let mut at = 0usize;
    while let Some((flag_start, flag_end)) = next_json_string(document, at) {
        let flag = &document[flag_start..flag_end];
        let inner = &flag[1..flag.len() - 1];
        let mut cursor = flag_end;
        while cursor < bytes.len() && (bytes[cursor] as char).is_whitespace() {
            cursor += 1;
        }
        if bytes.get(cursor) != Some(&b',') {
            at = flag_end;
            continue;
        }
        cursor += 1;
        while cursor < bytes.len() && (bytes[cursor] as char).is_whitespace() {
            cursor += 1;
        }
        let Some((value_start, value_end)) = next_json_string(document, cursor) else {
            at = flag_end;
            continue;
        };
        let name = inner.trim_start_matches('-');
        if inner.contains('{')
            || inner.contains('}')
            || !key_has_secret_keyword(name)
            || option_row_keeps_value(document, flag_start, &document[value_start..value_end])
        {
            at = flag_end;
            continue;
        }
        edits.push((value_start, value_end, "\"***\"".to_owned()));
        at = value_end;
    }
    let mut output = String::with_capacity(document.len());
    let mut cursor = 0usize;
    for (start, end, replacement) in &edits {
        if *start < cursor {
            continue;
        }
        output.push_str(&document[cursor..*start]);
        output.push_str(replacement);
        cursor = *end;
    }
    output.push_str(&document[cursor..]);
    output
}

/// The next JSON string of `text` from `at`, as its `(start, one past end)`.
fn next_json_string(text: &str, at: usize) -> Option<(usize, usize)> {
    let open = at + text[at..].find('"')?;
    let end = json_string_end(text, open)?;
    Some((open, end))
}

/// Whether the pair stands in an option table's row: the flag is the first or
/// second item of an array and the value is a plain word chain.
fn option_row_keeps_value(document: &str, flag_start: usize, value: &str) -> bool {
    let before = &document[..flag_start];
    let mut start = before.len().saturating_sub(400);
    while start < before.len() && !before.is_char_boundary(start) {
        start += 1;
    }
    let trimmed = before[start..].trim_end();
    let Some(open) = trimmed.rfind('[') else {
        return false;
    };
    let rest = trimmed[open + 1..].trim();
    let row = if rest.is_empty() {
        true
    } else {
        match rest.strip_suffix(',') {
            Some(item) => option_row_item(item.trim_end()),
            None => false,
        }
    };
    row && plain_words_value(value)
}

/// One `"-x"`, `null`, or digits item an option row may hold before the flag.
fn option_row_item(item: &str) -> bool {
    if item == "null" {
        return true;
    }
    if item.bytes().all(|byte| byte.is_ascii_digit()) && !item.is_empty() {
        return true;
    }
    let Some(inner) = item
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
    else {
        return false;
    };
    inner.len() == 2
        && inner.starts_with('-')
        && inner[1..].bytes().all(|byte| byte.is_ascii_alphabetic())
}

/// `"word"` or `"Word-word"`: an option table's plain-word value.
fn plain_words_value(value: &str) -> bool {
    let Some(inner) = value
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
    else {
        return false;
    };
    let inner = inner.strip_suffix("[]").unwrap_or(inner);
    let mut words = inner.split(['_', '-']);
    let Some(first) = words.next() else {
        return false;
    };
    let head_ok = !first.is_empty()
        && first.chars().enumerate().all(|(index, character)| {
            character.is_ascii_lowercase() || (index == 0 && character.is_ascii_uppercase())
        });
    head_ok && words.all(|word| !word.is_empty() && word.chars().all(|c| c.is_ascii_lowercase()))
}

/// The end (one past the closing quote) of the JSON string opening at `at`.
fn json_string_end(text: &str, at: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut cursor = at + 1;
    while cursor < bytes.len() {
        if bytes[cursor] == b'\\' {
            cursor += 2;
            continue;
        }
        if bytes[cursor] == b'"' {
            return Some(cursor + 1);
        }
        cursor += 1;
    }
    None
}

/// The end of one RFC 8259 JSON string, refusing every token `serde_json`
/// cannot decode: raw control characters, invalid escapes, and lone UTF-16
/// surrogate escapes.
fn webhook_json_string_end(text: &str, at: usize) -> Option<usize> {
    if text.as_bytes().get(at) != Some(&b'"') {
        return None;
    }
    let end = json_string_end(text, at)?;
    serde_json::from_str::<String>(&text[at..end]).ok()?;
    Some(end)
}

/// `value` as a JSON string. Half of a surrogate pair can only be written as
/// an escape: raw, it is no valid UTF-8.
fn json_spell(value: &str) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| REDACTED.to_owned())
}

/// A run of neighbouring strings with the body of a private key that is
/// spread over them masked. The strings are read as one text: an item can
/// hold one line of the key or several.
fn mask_key_lines_across_strings(document: &str) -> String {
    let bytes = document.as_bytes();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut at = 0usize;
    while at < bytes.len() {
        if bytes[at] == b'"'
            && let Some(close) = json_string_end(document, at)
        {
            spans.push((at, close));
            at = close;
        } else {
            at += 1;
        }
    }
    // Neighbouring strings of one list; the name of an object's next field is
    // not one of them.
    let mut groups: Vec<Vec<(usize, usize)>> = Vec::new();
    for span in spans {
        let attach = match groups.last_mut() {
            Some(group) => match group.last() {
                Some(last) => {
                    let between = &document[last.1..span.0];
                    between.trim().starts_with(',') && !between.contains(':')
                }
                None => false,
            },
            None => false,
        };
        if attach && let Some(group) = groups.last_mut() {
            group.push(span);
        } else {
            groups.push(vec![span]);
        }
    }
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    for group in groups {
        let items: Vec<String> = group
            .iter()
            .filter_map(|(start, end)| serde_json::from_str::<String>(&document[*start..*end]).ok())
            .collect();
        if items.len() != group.len() {
            continue;
        }
        if !(items.iter().any(|item| item.contains("PRIVATE"))
            || items.iter().any(|item| item.contains("KEY")))
        {
            continue;
        }
        let mut lines: Vec<&str> = Vec::new();
        for item in &items {
            for line in item.split_inclusive(['\n', '\r']) {
                lines.push(line);
            }
        }
        let mut masked_hits = vec![false; lines.len()];
        let mut begin: Option<usize> = None;
        for (index, line) in lines.iter().enumerate() {
            if line.contains("-----BEGIN") {
                begin = Some(index);
            } else if line.contains("-----END") {
                if let Some(start) = begin {
                    for hit in masked_hits.iter_mut().take(index + 1).skip(start) {
                        *hit = true;
                    }
                }
                begin = None;
            }
        }
        // A key block cut after BEGIN has no END line: mask what followed it.
        if let Some(start) = begin {
            for hit in masked_hits.iter_mut().skip(start) {
                *hit = true;
            }
        }
        if masked_hits.iter().all(|hit| !hit) {
            continue;
        }
        let mut consumed = 0usize;
        for (position, (start, end)) in group.iter().enumerate() {
            let item_lines = items[position].split_inclusive(['\n', '\r']).count();
            let item_hits = &masked_hits[consumed..consumed + item_lines];
            consumed += item_lines;
            if item_hits.iter().any(|hit| *hit) {
                edits.push((*start, *end, json_spell("[REDACTED PRIVATE KEY]")));
            }
        }
    }
    let mut output = String::with_capacity(document.len());
    let mut cursor = 0usize;
    for (start, end, replacement) in &edits {
        if *start < cursor {
            continue;
        }
        output.push_str(&document[cursor..*start]);
        output.push_str(replacement);
        cursor = *end;
    }
    output.push_str(&document[cursor..]);
    output
}

/// `text` with lone base64 JSON cursors held and known key formats masked.
fn mask_plain_text(text: &str) -> String {
    let mut held: Vec<String> = Vec::new();
    let mut staged = text.to_owned();
    if staged.contains("eyJ") && !staged.contains(MARK) {
        staged = hold_lone_base64_json(&staged, &mut held);
    }
    let mut masked = Redactor::redact_file_content(&staged, None);
    if masked.contains('\\') {
        masked = fix_escaped_break_words(&masked);
    }
    restore_held(&masked, &held)
}

/// Hold the `eyJ...` page cursors a server expects back unchanged: one that is
/// neither a later part of a dotted token nor followed by a second part.
fn hold_lone_base64_json(text: &str, held: &mut Vec<String>) -> String {
    let bytes = text.as_bytes();
    let mut output = String::new();
    let mut at = 0usize;
    while at < bytes.len() {
        if bytes[at..].starts_with(b"eyJ") {
            let preceded = (at >= 3
                && bytes[at - 2] == b'\\'
                && matches!(bytes[at - 1], b'n' | b'r' | b't' | b'b' | b'f'))
                || (at >= 3
                    && bytes[at - 3] == b'%'
                    && bytes[at - 2] == b'3'
                    && matches!(bytes[at - 1], b'd' | b'D'))
                || at == 0
                || !matches!(
                    bytes[at - 1],
                    b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'.' | b'-'
                );
            if preceded {
                let mut end = at + 3;
                while end < bytes.len()
                    && (bytes[end].is_ascii_alphanumeric() || matches!(bytes[end], b'_' | b'-'))
                {
                    end += 1;
                }
                if end - at >= 13 && !jwt_second_part_ahead(bytes, end) {
                    held.push(text[at..end].to_owned());
                    let _ = write!(output, "{MARK}{}{MARK}", held.len() - 1);
                    at = end;
                    continue;
                }
            }
        }
        let character = text[at..].chars().next().unwrap_or('\u{fffd}');
        output.push(character);
        at += character.len_utf8();
    }
    output
}

/// Whether `=...=` padding and a `.second` part follow the run ending at
/// `end`: a JWT or a vendor key keeps its shape and is masked whole.
fn jwt_second_part_ahead(bytes: &[u8], end: usize) -> bool {
    let mut check = end;
    while check < bytes.len() && bytes[check] == b'=' {
        check += 1;
    }
    if bytes.get(check) != Some(&b'.') {
        return false;
    }
    let second = check + 1;
    bytes.len() >= second + 4
        && bytes[second..second + 4]
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'=' | b'-'))
}

/// The word after an escaped line break: the escape's letter stands in front
/// of it, which hides a key prefix.
fn fix_escaped_break_words(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut output = String::new();
    let mut at = 0usize;
    while at < bytes.len() {
        if bytes[at] == b'\\'
            && at + 1 < bytes.len()
            && matches!(bytes[at + 1], b'n' | b'r' | b't' | b'b' | b'f')
        {
            let mut end = at + 2;
            while end < bytes.len()
                && (bytes[end].is_ascii_alphanumeric()
                    || matches!(bytes[end], b'_' | b'.' | b'/' | b'+' | b'=' | b'~' | b'-'))
            {
                end += 1;
            }
            if end - (at + 2) >= 10 {
                let word = &text[at + 2..end];
                output.push_str(&text[at..at + 2]);
                if has_secret_prefix(word) {
                    output.push_str(REDACTED);
                } else {
                    output.push_str(word);
                }
                at = end;
                continue;
            }
        }
        let character = text[at..].chars().next().unwrap_or('\u{fffd}');
        output.push(character);
        at += character.len_utf8();
    }
    output
}

/// Put the held values back where their stand-ins were.
fn restore_held(text: &str, held: &[String]) -> String {
    if held.is_empty() {
        return text.to_owned();
    }
    let mut output = text.to_owned();
    for (index, value) in held.iter().enumerate().rev() {
        output = output.replace(&format!("{MARK}{index}{MARK}"), value);
    }
    output
}

// ---------------------------------------------------------------------------
// Wave 64A: outbound webhook payload masking. A delivery leaves the process
// toward another machine, so every exact value registered for the sending
// profile is masked in the event's tool input and extras, together with the
// credential shapes and field names the redactor already knows. Leaf strings
// are rewritten, never the JSON text: a mask there can swallow a closing
// quote. Images, audio clips, videos, and PDFs are kept intact: token patterns
// match inside encoded bytes by chance, and one masked character ruins the
// file. Callers snapshot the registered secrets when the event fires and pass
// the snapshot here, so a value unregistered while the delivery was queued is
// still masked.
// ---------------------------------------------------------------------------

/// Shortest registered value masked on sight in an outbound webhook payload.
///
/// A shorter registered value (a PIN) also turns up inside encoded media by
/// chance, so shorter values are masked only before the media runs are taken
/// out and never inside them.
pub const WEBHOOK_MIN_DISTINCT_CHARS: usize = 8;

/// Shortest base64 run treated as an encoded image, audio clip, video, or PDF.
pub const WEBHOOK_MIN_MEDIA_CHARS: usize = 64;

/// First private-use character standing for one media payload. No value that
/// is masked can be a part of a mark.
const WEBHOOK_FIRST_MEDIA_MARK: u32 = 0x10_0000;

/// Opaque sample that matches no credential shape of its own. Field-name rules
/// are asked with it, so every name rule counts.
const WEBHOOK_OPAQUE_SAMPLE: &str = "9f3kd0alsq7xhw2mzv81ab34cd56";

/// Magic byte heads, besides images, of media a delivery keeps intact.
const WEBHOOK_MEDIA_MAGIC: [&[u8]; 9] = [
    b"RIFF",
    b"OggS",
    b"ID3",
    b"\xff\xfb",
    b"\xff\xf3",
    b"\xff\xf2",
    b"fLaC",
    b"\x1aE\xdf\xa3",
    b"%PDF-",
];

/// Upper bound of the private-use range a media mark may use.
const WEBHOOK_LAST_MEDIA_MARK: u32 = 0x10_fffd;

/// Bound on the JSON nodes one document check inspects.
const WEBHOOK_JSON_MAX_NODES: usize = 100_000;

/// Bound on the nesting depth one document check inspects.
const WEBHOOK_JSON_MAX_DEPTH: usize = 128;

/// One registered secret: the exact value and the mask that replaces it.
pub struct WebhookSecret {
    /// Exact value as registered, zeroized when dropped.
    pub value: Zeroizing<String>,
    /// Mask substituted for the value.
    pub mask: String,
}

impl Clone for WebhookSecret {
    fn clone(&self) -> Self {
        Self {
            value: Zeroizing::new(self.value.as_str().to_owned()),
            mask: self.mask.clone(),
        }
    }
}

impl WebhookSecret {
    /// Pair a value with its mask.
    #[must_use]
    pub fn new(value: impl Into<String>, mask: impl Into<String>) -> Self {
        Self {
            value: Zeroizing::new(value.into()),
            mask: mask.into(),
        }
    }
}

impl std::fmt::Debug for WebhookSecret {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("WebhookSecret")
            .field("value", &"[REDACTED]")
            .field("mask", &self.mask)
            .finish()
    }
}

impl PartialEq for WebhookSecret {
    fn eq(&self, other: &Self) -> bool {
        self.value.as_str() == other.value.as_str() && self.mask == other.mask
    }
}

impl Eq for WebhookSecret {}

/// The masked JSON body for one outbound webhook delivery.
///
/// Credentials are masked in the tool input and the event extras; the other
/// top-level fields are the sender's own ids and names, which receivers match
/// on. `None` when `body` is not a valid JSON object: a non-object top-level
/// value carries no field whose strings can be masked, so the caller must drop
/// the delivery rather than send it unmasked.
#[must_use]
pub fn redact_webhook_body(body: &[u8], secrets: &[WebhookSecret]) -> Option<Vec<u8>> {
    let text = std::str::from_utf8(body).ok()?;
    let mut payload: serde_json::Value = serde_json::from_str(text).ok()?;
    let serde_json::Value::Object(map) = &mut payload else {
        return None;
    };
    let mut masker = WebhookSecretMasker::new(secrets);
    for name in ["tool_input", "extra"] {
        if let Some(item) = map.get(name) {
            let redacted = masker.mask_value(item, "");
            map.insert(name.to_owned(), redacted);
        }
    }
    Some(payload.to_string().into_bytes())
}

/// Masks the strings of one outbound webhook delivery.
///
/// It remembers every answer: a conversation repeats the same field names and
/// strings thousands of times, and the delivery worker has seconds for all
/// that is queued.
pub struct WebhookSecretMasker {
    /// Registered values of at least [`WEBHOOK_MIN_DISTINCT_CHARS`], longest
    /// first.
    exact: Vec<(String, String)>,
    /// Shorter registered values, longest first; masked before the media runs
    /// are taken out, never inside them.
    short: Vec<(String, String)>,
    /// Registered values that are themselves JSON documents, longest first.
    documents: Vec<(String, String)>,
    /// Memoized key scrubs.
    scrubbed: BTreeMap<String, String>,
    /// Memoized `(text, field)` masks.
    texts: BTreeMap<(String, String), String>,
    /// Memoized field-name verdicts; the empty key never names one.
    secret_names: BTreeMap<String, bool>,
}

impl std::fmt::Debug for WebhookSecretMasker {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("WebhookSecretMasker")
            .field("exact", &self.exact.len())
            .field("short", &self.short.len())
            .field("documents", &self.documents.len())
            .field("scrubbed", &self.scrubbed.len())
            .field("texts", &self.texts.len())
            .field("secret_names", &self.secret_names.len())
            .finish()
    }
}

impl WebhookSecretMasker {
    /// Build a masker over every exact value registered for the delivery.
    ///
    /// Longest first across the whole registry: masking a value inside a
    /// longer one would leave the rest of the longer one. A registered value
    /// that is itself a JSON document also counts without the space around it.
    #[must_use]
    pub fn new(secrets: &[WebhookSecret]) -> Self {
        let mut pairs: Vec<(String, String)> = secrets
            .iter()
            .map(|secret| (secret.value.as_str().to_owned(), secret.mask.clone()))
            .collect();
        let mut documents: Vec<(String, String)> = secrets
            .iter()
            .filter(|secret| webhook_is_json_document(secret.value.as_str()))
            .map(|secret| (webhook_unix_lines(secret.value.trim()), secret.mask.clone()))
            .collect();
        pairs.extend(documents.iter().cloned());
        let mut seen: BTreeSet<String> = BTreeSet::new();
        pairs.retain(|(value, _)| seen.insert(value.clone()));
        pairs.sort_by_key(|left| std::cmp::Reverse(left.0.len()));
        documents.sort_by_key(|left| std::cmp::Reverse(left.0.len()));
        let (exact, short): (Vec<_>, Vec<_>) = pairs
            .into_iter()
            .partition(|(value, _)| value.chars().count() >= WEBHOOK_MIN_DISTINCT_CHARS);
        Self {
            exact,
            short,
            documents,
            scrubbed: BTreeMap::new(),
            texts: BTreeMap::new(),
            secret_names: BTreeMap::new(),
        }
    }

    /// Mask one payload value; `key` is the field it sits under.
    pub fn mask_value(&mut self, value: &serde_json::Value, key: &str) -> serde_json::Value {
        match value {
            serde_json::Value::String(text) => serde_json::Value::String(self.text(text, key)),
            serde_json::Value::Object(map) => {
                let originals: Vec<&str> = map.keys().map(String::as_str).collect();
                let scrubbed: Vec<String> = originals.iter().map(|name| self.scrub(name)).collect();
                let names = webhook_distinct_keys(&originals, &scrubbed);
                let mut masked = serde_json::Map::new();
                for ((original, item), name) in map.iter().zip(names) {
                    masked.insert(name, self.mask_value(item, original));
                }
                serde_json::Value::Object(masked)
            }
            serde_json::Value::Array(items) => serde_json::Value::Array(
                items
                    .iter()
                    .map(|item| self.mask_value(item, key))
                    .collect(),
            ),
            other => other.clone(),
        }
    }

    /// Mask one string; `key` is the field it sits under, empty for none.
    fn text(&mut self, text: &str, key: &str) -> String {
        let secret_name = if key.is_empty() {
            false
        } else {
            *self
                .secret_names
                .entry(key.to_owned())
                .or_insert_with(|| webhook_names_a_secret(key))
        };
        let field = if secret_name { key } else { "" };
        if let Some(known) = self.texts.get(&(text.to_owned(), field.to_owned())) {
            return known.clone();
        }
        let masked = self.mask_text(text, field);
        self.texts
            .insert((text.to_owned(), field.to_owned()), masked.clone());
        masked
    }

    /// Mask one string under a field name known to name a secret, or none.
    fn mask_text(&mut self, text: &str, key: &str) -> String {
        if webhook_is_json_document(text)
            && let Some(masked) = self.json_strings(text, key)
        {
            // Most tool results are one in a string: keep it parseable.
            return masked;
        }
        if !key.is_empty() {
            // An opaque value, or the opaque rest of a partly recognised one,
            // only shows next to its field name. Not every name rule reads
            // past an escaped quote, so the value is asked about without its
            // quotes.
            let mut probe = serde_json::Map::new();
            probe.insert(
                key.to_owned(),
                serde_json::Value::String(text.replace('"', "'")),
            );
            let field_text = serde_json::Value::Object(probe).to_string();
            if self.scrub(&field_text) != field_text || mask_key_shapes(&field_text) != field_text {
                return "***".to_owned();
            }
        }
        self.scrub(text)
    }

    /// `text` with credentials masked for the wire.
    fn scrub(&mut self, text: &str) -> String {
        if let Some(known) = self.scrubbed.get(text) {
            return known.clone();
        }
        // The receiver is another machine, so this holds even with the
        // redaction opt-out set. Phone numbers stay: they are the chat and
        // sender ids of messaging events, not credentials.
        let exact_masked = webhook_mask_exact(text, &self.exact);
        let (masked, media) = webhook_take_out_media(&exact_masked);
        let masked = if self.short.is_empty() {
            masked
        } else {
            webhook_mask_exact(&masked, &self.short)
        };
        let masked = webhook_redact_egress(&masked);
        let masked = if media.is_empty() {
            masked
        } else {
            webhook_restore_media(&masked, &media)
        };
        self.scrubbed.insert(text.to_owned(), masked.clone());
        masked
    }

    /// Valid JSON text with its strings masked in place, so numbers, layout,
    /// and repeated keys stay.
    ///
    /// `key` is the field the document sits under: it names a document that is
    /// one bare string. A registered value that is itself a JSON document is
    /// masked as one string, whatever its line ends. Strings are matched
    /// whole, so a document is only found where a JSON value can stand; a
    /// member name is never one. `None` when a string token cannot be decoded
    /// under RFC 8259, so the caller scrubs the whole text as plain text rather
    /// than emit any part of it verbatim.
    fn json_strings(&mut self, document: &str, key: &str) -> Option<String> {
        let bytes = document.as_bytes();
        let mut out = String::with_capacity(document.len());
        let mut cursor = 0usize;
        // Start of the string token that is the value of the last member name
        // (or of the field the document sits under); `usize::MAX` otherwise.
        let mut value_at = document.find('"').unwrap_or(usize::MAX);
        let mut current_key = key.to_owned();
        while cursor < bytes.len() {
            if !self.documents.is_empty()
                && let Some((length, document_mask)) =
                    webhook_document_match(&self.documents, document, cursor)
                && !webhook_colon_follows(document, cursor + length)
            {
                out.push_str(&json_spell(&document_mask));
                cursor += length;
                value_at = usize::MAX;
                continue;
            }
            if bytes[cursor] == b'"' {
                let token_end = webhook_json_string_end(document, cursor)?;
                let raw = &document[cursor..token_end];
                let decoded = serde_json::from_str::<String>(raw).ok()?;
                let colon_end = colon_span_end(document, token_end);
                if let Some(colon_end) = colon_end {
                    // A member name is never a secret value; its own text is
                    // scrubbed, and the value that follows it is asked about
                    // under the name.
                    let masked = self.scrub(&decoded);
                    if masked == decoded {
                        out.push_str(raw);
                    } else {
                        out.push_str(&json_spell(&masked));
                    }
                    out.push_str(&document[token_end..colon_end]);
                    cursor = colon_end;
                    value_at = colon_end;
                    current_key = decoded;
                } else {
                    let field = if cursor == value_at {
                        current_key.as_str()
                    } else {
                        ""
                    };
                    let masked = self.text(&decoded, field);
                    if masked == decoded {
                        out.push_str(raw);
                    } else {
                        out.push_str(&json_spell(&masked));
                    }
                    cursor = token_end;
                    value_at = usize::MAX;
                }
                continue;
            }
            let character = document[cursor..].chars().next().unwrap_or('\u{fffd}');
            out.push(character);
            cursor += character.len_utf8();
        }
        Some(out)
    }
}

/// Names aligned with `originals` after scrubbing: a scrubbed name is used
/// unless two different fields scrub to it, in which case both keep their
/// original names so no field is lost.
fn webhook_distinct_keys(originals: &[&str], scrubbed: &[String]) -> Vec<String> {
    originals
        .iter()
        .enumerate()
        .map(|(index, original)| {
            let collided = scrubbed.iter().enumerate().any(|(other, name)| {
                other != index && *name == scrubbed[index] && originals[other] != *original
            });
            if collided {
                (*original).to_owned()
            } else {
                scrubbed[index].clone()
            }
        })
        .collect()
}

/// Whether the redactor masks an opaque value for being in the field `key`.
///
/// Asked with a sample value, so every name rule counts (`MYSQL_PWD`,
/// `X-Api-Key`, `Cookie`, and the JSON credential key names).
fn webhook_names_a_secret(key: &str) -> bool {
    let mut probe = serde_json::Map::new();
    probe.insert(
        key.to_owned(),
        serde_json::Value::String(WEBHOOK_OPAQUE_SAMPLE.to_owned()),
    );
    let field_text = serde_json::Value::Object(probe).to_string();
    Redactor::redact_text(&field_text, None) != field_text
        || mask_key_shapes(&field_text) != field_text
}

/// `text` with every registered value replaced by its mask.
///
/// A multi-line value matches with either kind of line end.
fn webhook_mask_exact(text: &str, secrets: &[(String, String)]) -> String {
    let mut masked = text.to_owned();
    for (value, replacement) in secrets {
        if value.is_empty() {
            continue;
        }
        if value.contains('\n') {
            let Some(pattern) = webhook_line_ends_pattern(value) else {
                continue;
            };
            masked = pattern
                .replace_all(&masked, replacement.as_str())
                .into_owned();
        } else if masked.contains(value.as_str()) {
            masked = masked.replace(value.as_str(), replacement.as_str());
        }
    }
    masked
}

/// A pattern for `value` with either kind of line end.
fn webhook_line_ends_pattern(value: &str) -> Option<Regex> {
    let unix = webhook_unix_lines(value);
    let spec = unix
        .split('\n')
        .map(regex::escape)
        .collect::<Vec<_>>()
        .join(r"\r?\n");
    Regex::new(&spec).ok()
}

/// `text` with carriage returns dropped from line ends.
fn webhook_unix_lines(text: &str) -> String {
    text.replace("\r\n", "\n")
}

/// Whether `text` is one valid JSON document (a JSON string counts).
///
/// Numbers are read as opaque tokens, so an integer of any size keeps the
/// document a document. Bounded: a hostile input costs a bounded walk.
fn webhook_is_json_document(text: &str) -> bool {
    let trimmed = text.trim();
    if !matches!(trimmed.as_bytes().first(), Some(b'{' | b'[' | b'"')) {
        return false;
    }
    let mut nodes = 0_usize;
    webhook_json_value(trimmed, 0, 0, &mut nodes).is_some_and(|end| end == trimmed.len())
}

/// Skip JSON whitespace.
fn webhook_json_ws(mut at: usize, text: &str) -> usize {
    while matches!(text.as_bytes().get(at), Some(b' ' | b'\t' | b'\n' | b'\r')) {
        at += 1;
    }
    at
}

/// One JSON value from `at`; `Some` with the offset one past its end.
fn webhook_json_value(text: &str, at: usize, depth: usize, nodes: &mut usize) -> Option<usize> {
    *nodes = nodes.saturating_add(1);
    if *nodes > WEBHOOK_JSON_MAX_NODES || depth > WEBHOOK_JSON_MAX_DEPTH {
        return None;
    }
    let at = webhook_json_ws(at, text);
    let bytes = text.as_bytes();
    match bytes.get(at)? {
        b'{' => {
            let mut cursor = webhook_json_ws(at + 1, text);
            if bytes.get(cursor) == Some(&b'}') {
                return Some(cursor + 1);
            }
            loop {
                cursor = webhook_json_ws(cursor, text);
                if bytes.get(cursor) != Some(&b'"') {
                    return None;
                }
                cursor = webhook_json_string_end(text, cursor)?;
                cursor = webhook_json_ws(cursor, text);
                if bytes.get(cursor) != Some(&b':') {
                    return None;
                }
                cursor = webhook_json_value(text, cursor + 1, depth + 1, nodes)?;
                cursor = webhook_json_ws(cursor, text);
                match bytes.get(cursor) {
                    Some(b',') => cursor += 1,
                    Some(b'}') => return Some(cursor + 1),
                    _ => return None,
                }
            }
        }
        b'[' => {
            let mut cursor = webhook_json_ws(at + 1, text);
            if bytes.get(cursor) == Some(&b']') {
                return Some(cursor + 1);
            }
            loop {
                cursor = webhook_json_value(text, cursor, depth + 1, nodes)?;
                cursor = webhook_json_ws(cursor, text);
                match bytes.get(cursor) {
                    Some(b',') => cursor += 1,
                    Some(b']') => return Some(cursor + 1),
                    _ => return None,
                }
            }
        }
        b'"' => webhook_json_string_end(text, at),
        b't' => text[at..].starts_with("true").then_some(at + 4),
        b'f' => text[at..].starts_with("false").then_some(at + 5),
        b'n' => text[at..].starts_with("null").then_some(at + 4),
        b'-' | b'0'..=b'9' => webhook_json_number(text, at),
        _ => None,
    }
}

/// One JSON number from `at`, of any length; `Some` with the offset past it.
fn webhook_json_number(text: &str, at: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut cursor = at;
    if bytes.get(cursor) == Some(&b'-') {
        cursor += 1;
    }
    let digits = cursor;
    while matches!(bytes.get(cursor), Some(b'0'..=b'9')) {
        cursor += 1;
    }
    if cursor == digits || (bytes.get(digits) == Some(&b'0') && cursor > digits + 1) {
        return None;
    }
    if bytes.get(cursor) == Some(&b'.') {
        cursor += 1;
        let fraction = cursor;
        while matches!(bytes.get(cursor), Some(b'0'..=b'9')) {
            cursor += 1;
        }
        if cursor == fraction {
            return None;
        }
    }
    if matches!(bytes.get(cursor), Some(b'e' | b'E')) {
        cursor += 1;
        if matches!(bytes.get(cursor), Some(b'+' | b'-')) {
            cursor += 1;
        }
        let exponent = cursor;
        while matches!(bytes.get(cursor), Some(b'0'..=b'9')) {
            cursor += 1;
        }
        if cursor == exponent {
            return None;
        }
    }
    Some(cursor)
}

/// The registered JSON document matching at `at`, longest first.
fn webhook_document_match(
    documents: &[(String, String)],
    text: &str,
    at: usize,
) -> Option<(usize, String)> {
    documents.iter().find_map(|(value, mask)| {
        webhook_matches_any_line_ends(text, at, value).map(|length| (length, mask.clone()))
    })
}

/// Length of the `value` match at `at` with either kind of line end.
fn webhook_matches_any_line_ends(text: &str, at: usize, value: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut cursor = at;
    for (index, line) in webhook_unix_lines(value).split('\n').enumerate() {
        if index > 0 {
            if bytes.get(cursor) == Some(&b'\r') {
                cursor += 1;
            }
            if bytes.get(cursor) != Some(&b'\n') {
                return None;
            }
            cursor += 1;
        }
        let line_bytes = line.as_bytes();
        if bytes.get(cursor..cursor + line_bytes.len())? != line_bytes {
            return None;
        }
        cursor += line_bytes.len();
    }
    Some(cursor - at)
}

/// Whether a JSON `:` (with surrounding whitespace) follows at `at`.
fn webhook_colon_follows(text: &str, at: usize) -> bool {
    let cursor = webhook_json_ws(at, text);
    text.as_bytes().get(cursor) == Some(&b':')
}

/// One past the `:` (with surrounding whitespace) following the token that
/// ends at `at`, when there is one.
fn colon_span_end(text: &str, at: usize) -> Option<usize> {
    let colon = webhook_json_ws(at, text);
    if text.as_bytes().get(colon) != Some(&b':') {
        return None;
    }
    Some(webhook_json_ws(colon + 1, text))
}

/// `text` with a mark for each encoded image, audio clip, video, or PDF, and
/// what the marks stand for.
///
/// Token patterns match inside encoded bytes by chance, and one masked
/// character ruins the file.
fn webhook_take_out_media(text: &str) -> (String, Vec<String>) {
    let mut media: Vec<String> = Vec::new();
    if text.chars().count() < WEBHOOK_MIN_MEDIA_CHARS || text.chars().any(webhook_is_media_mark) {
        return (text.to_owned(), media);
    }
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    while cursor < bytes.len() {
        if webhook_is_base64_byte(bytes[cursor]) {
            let start = cursor;
            while cursor < bytes.len() && webhook_is_base64_byte(bytes[cursor]) {
                cursor += 1;
            }
            let alphabet_end = cursor;
            let mut padding = 0usize;
            while cursor < bytes.len() && bytes[cursor] == b'=' && padding < 2 {
                cursor += 1;
                padding += 1;
            }
            if alphabet_end - start >= WEBHOOK_MIN_MEDIA_CHARS {
                let run = &text[start..cursor];
                let mark = u32::try_from(media.len())
                    .ok()
                    .and_then(|index| char::from_u32(WEBHOOK_FIRST_MEDIA_MARK + index))
                    .filter(|mark| webhook_is_media_mark(*mark));
                match mark {
                    Some(mark) if webhook_is_base64_media(run) => {
                        media.push(run.to_owned());
                        out.push(mark);
                    }
                    _ => out.push_str(run),
                }
            } else {
                out.push_str(&text[start..cursor]);
            }
            continue;
        }
        let character = text[cursor..].chars().next().unwrap_or('\u{fffd}');
        out.push(character);
        cursor += character.len_utf8();
    }
    (out, media)
}

/// Put the media runs back where their marks were.
fn webhook_restore_media(text: &str, media: &[String]) -> String {
    let mut out = String::with_capacity(text.len());
    for character in text.chars() {
        match webhook_media_mark_index(character).and_then(|index| media.get(index)) {
            Some(run) => out.push_str(run),
            None => out.push(character),
        }
    }
    out
}

/// Whether `character` is a private-use media mark.
fn webhook_is_media_mark(character: char) -> bool {
    let value = u32::from(character);
    (WEBHOOK_FIRST_MEDIA_MARK..=WEBHOOK_LAST_MEDIA_MARK).contains(&value)
}

/// Which media run `character` stands for, zero-based.
fn webhook_media_mark_index(character: char) -> Option<usize> {
    let value = u32::from(character);
    if webhook_is_media_mark(character) {
        usize::try_from(value - WEBHOOK_FIRST_MEDIA_MARK).ok()
    } else {
        None
    }
}

const fn webhook_is_base64_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/')
}

/// Whether the base64 `run` decodes to a media payload.
fn webhook_is_base64_media(run: &str) -> bool {
    let Some(head) = webhook_decode_base64_head(run, 12) else {
        return false;
    };
    WEBHOOK_MEDIA_MAGIC
        .iter()
        .any(|magic| head.starts_with(magic))
        || head.get(4..8).is_some_and(|slice| slice == b"ftyp")
        || webhook_sniffs_as_media(&head)
}

/// Image heads a magic list does not name.
fn webhook_sniffs_as_media(head: &[u8]) -> bool {
    head.starts_with(b"\x89PNG")
        || head.starts_with(b"\xff\xd8\xff")
        || head.starts_with(b"GIF8")
        || head.starts_with(b"BM")
        || head.starts_with(b"\x00\x00\x01\x00")
}

/// Decode at most `head_bytes` of the base64 `run`, validating every byte.
fn webhook_decode_base64_head(run: &str, head_bytes: usize) -> Option<Vec<u8>> {
    let bytes = run.as_bytes();
    let mut alphabet_end = bytes.len();
    while alphabet_end > 0 && bytes[alphabet_end - 1] == b'=' {
        alphabet_end -= 1;
    }
    let padding = bytes.len() - alphabet_end;
    if padding > 2 || alphabet_end == 0 || alphabet_end % 4 == 1 {
        return None;
    }
    if !bytes[..alphabet_end]
        .iter()
        .all(|&byte| webhook_is_base64_byte(byte))
    {
        return None;
    }
    let mut out: Vec<u8> = Vec::with_capacity(head_bytes);
    let mut group: [u32; 4] = [0; 4];
    let mut filled = 0usize;
    for &byte in &bytes[..alphabet_end] {
        group[filled] = webhook_base64_value(byte);
        filled += 1;
        if filled == 4 {
            webhook_push_group(&mut out, &group, 3, head_bytes);
            filled = 0;
        }
    }
    if filled == 2 {
        webhook_push_group(&mut out, &[group[0], group[1], 0, 0], 1, head_bytes);
    } else if filled == 3 {
        webhook_push_group(&mut out, &[group[0], group[1], group[2], 0], 2, head_bytes);
    }
    (!out.is_empty()).then_some(out)
}

/// Append the decoded bytes of one base64 group, up to `head_bytes`.
fn webhook_push_group(out: &mut Vec<u8>, group: &[u32; 4], bytes: usize, head_bytes: usize) {
    let joined = (group[0] << 18) | (group[1] << 12) | (group[2] << 6) | group[3];
    for index in 0..bytes.min(head_bytes.saturating_sub(out.len())) {
        let shifted = joined >> (16 - 8 * index);
        out.push(u8::try_from(shifted & 0xff).unwrap_or(0));
    }
}

fn webhook_base64_value(byte: u8) -> u32 {
    match byte {
        b'A'..=b'Z' => u32::from(byte - b'A'),
        b'a'..=b'z' => u32::from(byte - b'a') + 26,
        b'0'..=b'9' => u32::from(byte - b'0') + 52,
        b'+' => 62,
        _ => 63,
    }
}

/// `text` with credentials masked before it leaves the process.
///
/// Credential shapes, configured values, authorization headers, URL userinfo,
/// and credential-named URL query parameters are masked.
fn webhook_redact_egress(text: &str) -> String {
    let redacted = Redactor::redact_text(text, None);
    let Some(pattern) = WEBHOOK_URL_QUERY_RE
        .get_or_init(|| {
            Regex::new(
                r"(?i)([?&](?:access[-_]?token|refresh[-_]?token|id[-_]?token|api[-_]?key|apikey|client[-_]?secret|session[-_]?(?:id|token)|user[-_]?token|token|key|secret|password|passwd|jwt|session|x[-_]?amz[-_]?signature|x[-_]?goog[-_]?signature|signature|sig|auth|code)=)([^&#\s]+)",
            )
            .ok()
        })
        .as_ref()
    else {
        return redacted;
    };
    pattern
        .replace_all(&redacted, |captures: &regex::Captures<'_>| {
            let prefix = captures.get(1).map_or("", |matched| matched.as_str());
            format!("{prefix}{REDACTED}")
        })
        .into_owned()
}

/// Credential-named URL query parameters masked for egress-bound text.
static WEBHOOK_URL_QUERY_RE: OnceLock<Option<Regex>> = OnceLock::new();

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    /// Canonical samples aligned one-to-one with [`VALUE_PATTERN_SPECS`].
    const VALUE_PATTERN_SAMPLES: &[&[&str]] = &[
        &[concat!("sk-", "AAAAAA0123456789abcdef")],
        &[concat!("AIzaSy", "Ab3_-Ab3_-Ab3_-Ab3_-")],
        &[concat!("ghp_", "AAAAAAAAAAAAAAAAAAAA")],
        &[concat!("github_pat_", "AAAAAAAAAAAAAAAAAAAA")],
        &[concat!("AKIA", "ABCDEFGHIJKLMNOP")],
        &[
            concat!("xoxd-", "ABCDEFGHIJ"),
            concat!("xoxd%2d", "ABCDEFGHIJ"),
            concat!("xoxd%2D", "ABCDEFGHIJ"),
        ],
        &[
            concat!("xoxe.xoxb-", "ABCDEFGHIJ"),
            concat!("xoxe.xoxp-", "ABCDEFGHIJ"),
        ],
        &[
            concat!("xoxb-", "ABCDEFGHIJ"),
            concat!("xoxe-", "ABCDEFGHIJ"),
        ],
        &[
            concat!(
                "-----BEGIN ",
                "RSA PRIVATE KEY-----\nA\n-----END ",
                "RSA PRIVATE KEY-----"
            ),
            concat!(
                "-----BEGIN ",
                "PGP PRIVATE KEY BLOCK-----\nA\n-----END ",
                "PGP PRIVATE KEY BLOCK-----"
            ),
        ],
        &[
            concat!("rk_", "live_b1b1b1b1b1b1b1b1b1b1"),
            concat!("sk_", "live_AAAAAAAAAAAAAAAAAAAA"),
        ],
        &[concat!(
            "123456789:AA",
            "BBBBBBBBBBBBBBBBB",
            "BBBBBBBBBBBBBBBB"
        )],
        &[concat!("eyJabcdefgh.eyJabcdefgh.", "abcdefgh")],
        &[concat!("glpat-", "AAAAAAAAAAAAAAAAAAAA")],
        &[concat!("npm_", "AAAAAAAAAAAAAAAAAA", "AAAAAAAAAAAAAAAAAA")],
        &[concat!("hf_", "AAAAAAAAAAAAAAAAAAAA")],
        &[concat!("pk-lf-", "synthetic", "_value_1")],
        &[concat!("sk-lf-", "synthetic", "_value_2")],
        &[concat!("gsk_", "synthetic", "Value1234567890")],
        &[concat!("pplx-", "synthetic", "Value1234567890")],
        &[concat!("xai-", "synthetic", "_Value-1234567890")],
        &[concat!("whsec_", "synthetic", "+Value/123=_-456789")],
        &[concat!("sbp_", "0123456789", "abcdefABCDEF")],
    ];

    /// Ungated reference for parity tests, including the original assignment pass.
    fn redact_ungated(
        input: &str,
        secrets: Option<&SecretScope>,
        redact_incomplete_pem: bool,
        apply_assignments: bool,
    ) -> String {
        let scope_spans = secrets.map_or_else(Vec::new, |scope| scope.redaction_spans(input));
        let mut merged_scope: Vec<(usize, usize)> = Vec::with_capacity(scope_spans.len());
        for &(start, end) in &scope_spans {
            match merged_scope.last_mut() {
                Some((_, previous_end)) if start < *previous_end => {
                    *previous_end = (*previous_end).max(end);
                }
                _ => merged_scope.push((start, end)),
            }
        }
        let mut spans = Vec::new();
        spans.extend(merged_scope.iter().copied());
        for pattern in VALUE_PATTERNS.iter() {
            spans.extend(
                pattern
                    .find_iter(input)
                    .map(|found| (found.start(), found.end())),
            );
        }
        if let Some(pattern) = URL_USERINFO_PATTERN.as_ref() {
            for captures in pattern.captures_iter(input) {
                if let Some(credential) = captures.get(2) {
                    spans.push((credential.start(), credential.end()));
                }
            }
        }
        if redact_incomplete_pem && let Some(pattern) = INCOMPLETE_PEM_PATTERN.as_ref() {
            spans.extend(
                pattern
                    .find_iter(input)
                    .map(|found| (found.start(), found.end())),
            );
        }
        for pattern in [
            BEARER_PATTERN.as_ref(),
            AUTH_BEARER_PATTERN.as_ref(),
            BASIC_AUTH_PATTERN.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            for captures in pattern.captures_iter(input) {
                if let Some(token) = captures.get(2) {
                    spans.push((token.start(), token.end()));
                }
            }
        }
        if let Some(pattern) = COOKIE_HEADER_PATTERN.as_ref() {
            for captures in pattern.captures_iter(input) {
                if let Some(cookie_pairs) = captures.get(2) {
                    spans.push((cookie_pairs.start(), cookie_pairs.end()));
                }
            }
        }
        if !merged_scope.is_empty()
            && let Some(pattern) = SCOPE_BEARER_PATTERN.as_ref()
        {
            let mut scope_idx = 0_usize;
            for captures in pattern.captures_iter(input) {
                let Some(token) = captures.get(1) else {
                    continue;
                };
                let (tok_start, tok_end) = (token.start(), token.end());
                while scope_idx < merged_scope.len() && merged_scope[scope_idx].1 <= tok_start {
                    scope_idx += 1;
                }
                if merged_scope
                    .get(scope_idx)
                    .is_some_and(|&(s_start, _)| s_start < tok_end)
                {
                    spans.push((tok_start, tok_end));
                }
            }
        }
        let mut output = replace_spans(input, spans).into_owned();
        if apply_assignments && (input.contains('=') || input.contains(':')) {
            output = redact_multiline_assignments(&output);
            if let Some(pattern) = ASSIGNMENT_PATTERN.as_ref() {
                output = pattern
                    .replace_all(&output, |captures: &regex::Captures<'_>| {
                        let value_start = captures[1].len() + captures[2].len();
                        let value = &captures[0][value_start..];
                        if value == REDACTED {
                            captures[0].to_owned()
                        } else {
                            format!(
                                "{}{}{}",
                                &captures[1],
                                &captures[2],
                                assignment_replacement(&captures[2], value)
                            )
                        }
                    })
                    .into_owned();
            }
        }
        output
    }

    /// Ungated incomplete-PEM reference for parity tests.
    fn redact_incomplete_pem_ungated(input: &str) -> String {
        match INCOMPLETE_PEM_PATTERN.as_ref() {
            Some(pattern) => pattern.replace_all(input, REDACTED).into_owned(),
            None => input.to_owned(),
        }
    }

    #[test]
    fn fold_covers_every_unicode_scalar_that_regex_ignorecase_maps_to_ascii() {
        let letters: Vec<char> = ('a'..='z').collect();
        let specs: Vec<String> = letters
            .iter()
            .map(|letter| format!(r"(?i)^{letter}$"))
            .collect();
        let patterns = RegexSet::new(specs).unwrap();
        for scalar in 0..=0x0010_FFFF {
            let Some(character) = char::from_u32(scalar) else {
                continue;
            };
            let sample = character.to_string();
            let folded = fold_for_case_insensitive_gate(&sample);
            for idx in patterns.matches(&sample) {
                assert_eq!(
                    folded,
                    letters[idx].to_string(),
                    "fold failed U+{scalar:04X}"
                );
            }
        }
        assert_eq!(
            fold_for_case_insensitive_gate("\u{0130}\u{0131}\u{212A}\u{017F}"),
            "iiks"
        );
    }

    #[test]
    fn value_pattern_gates_align_and_compile() {
        assert!(VALUE_PATTERN_GATES.is_some());
        let gates = VALUE_PATTERN_GATES.as_ref().unwrap();
        assert_eq!(VALUE_PATTERN_SPECS.len(), 22);
        assert_eq!(VALUE_PATTERN_GATE_SPECS.len(), VALUE_PATTERN_SPECS.len());
        assert_eq!(gates.len(), VALUE_PATTERN_SPECS.len());
        assert_eq!(VALUE_PATTERNS.len(), VALUE_PATTERN_SPECS.len());
    }

    #[test]
    fn every_value_pattern_sample_passes_its_exact_gate_index() {
        let gates = VALUE_PATTERN_GATES.as_ref().unwrap();
        assert_eq!(VALUE_PATTERN_SAMPLES.len(), VALUE_PATTERN_SPECS.len());
        for (idx, samples) in VALUE_PATTERN_SAMPLES.iter().enumerate() {
            for &sample in *samples {
                assert!(VALUE_PATTERNS[idx].is_match(sample), "full: {sample}");
                assert!(
                    gates.matches(sample).matched(idx),
                    "gate {idx} skipped {sample}"
                );
            }
        }
    }

    #[test]
    fn unicode_case_folding_secrets_are_still_redacted() {
        let cases = [
            (
                "api_\u{212a}ey=synthetic-value-123",
                "api_\u{212a}ey=[REDACTED]",
            ),
            (
                "pa\u{017f}\u{017f}word=synthetic-value-123",
                "pa\u{017f}\u{017f}word=[REDACTED]",
            ),
            (
                "Authori\u{017f}ation: Bearer abcdefghijklmnop",
                "Authori\u{017f}ation: Bearer [REDACTED]",
            ),
        ];
        for (input, expected) in cases {
            assert_eq!(Redactor::redact_text(input, None), expected, "{input}");
        }
        let clean = "naïve café Καλημέρα status=ok";
        assert_eq!(Redactor::redact_text(clean, None), clean);
    }

    #[test]
    fn gated_redaction_equals_ungated_corpus() {
        let mut corpus: Vec<String> = VALUE_PATTERN_SAMPLES
            .iter()
            .flat_map(|samples| samples.iter())
            .map(|sample| format!("prefix {sample} suffix"))
            .collect();
        corpus.extend([
            "-----BEGIN PRIVATE KEY-----\nAAAA".to_owned(),
            "Bearer abcdefghijklmnop".to_owned(),
            "Authorization: Bearer short".to_owned(),
            "Authorization: Basic dXNlcjpwYXNz".to_owned(),
            "password = \"\"\"first-secret\nsecond-secret\"\"\"\nnext=ok".to_owned(),
            r#"{"password":"synthetic-value-123"}"#.to_owned(),
            "api_key: synthetic-value-123\npassword=another-value-123".to_owned(),
            "Bearer mysecret_tail mysecret".to_owned(),
            "api_\u{212a}ey=synthetic-value-123".to_owned(),
            "pa\u{017f}\u{017f}word=synthetic-value-123".to_owned(),
            "naïve café status=ok".to_owned(),
            "line42 val=128 plain progress output".to_owned(),
            concat!(
                "connect http",
                "s:",
                "//alice:",
                "synthetic-pass@db.example.invalid/app"
            )
            .to_owned(),
            concat!(
                "first postgres",
                "://dbuser:",
                "synthetic-pass@db.example.invalid/app and ftp://",
                "user:",
                "pass",
                "word@host/path"
            )
            .to_owned(),
            "https://example.com/path?email=user@example.com".to_owned(),
            "user@example.com".to_owned(),
        ]);
        let mut scope = SecretScope::in_memory();
        scope.set("TEST_SECRET", "mysecret").unwrap();
        for input in &corpus {
            for secrets in [None, Some(&scope)] {
                assert_eq!(
                    Redactor::redact_text(input, secrets),
                    redact_ungated(input, secrets, true, true),
                    "text parity: {input:?}"
                );
                assert_eq!(
                    Redactor::redact_streaming_text(input, secrets),
                    redact_ungated(input, secrets, false, true),
                    "stream parity: {input:?}"
                );
                assert_eq!(
                    Redactor::redact_file_content(input, secrets),
                    redact_ungated(input, secrets, true, false),
                    "file parity: {input:?}"
                );
            }
            assert_eq!(
                Redactor::redact_incomplete_pem_blocks(input),
                redact_incomplete_pem_ungated(input),
                "PEM parity: {input:?}"
            );
        }
    }

    #[test]
    fn redaction_patterns_all_compile() {
        assert_eq!(VALUE_PATTERNS.len(), VALUE_PATTERN_SPECS.len());
        assert!(BEARER_PATTERN.is_some());
        assert!(AUTH_BEARER_PATTERN.is_some());
        assert!(BASIC_AUTH_PATTERN.is_some());
        assert!(COOKIE_HEADER_PATTERN.is_some());
        assert!(SCOPE_BEARER_PATTERN.is_some());
        assert!(URL_USERINFO_PATTERN.is_some());
        assert!(ASSIGNMENT_PATTERN.is_some());
        assert!(ASSIGNMENT_PREFIX_PATTERN.is_some());
        assert!(INCOMPLETE_PEM_PATTERN.is_some());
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
    fn cookie_headers_redact_every_pair_as_one_credential_payload() {
        let session = concat!("synthetic", "-session-431");
        let csrf = concat!("synthetic", "-csrf-982");
        for (input, expected) in [
            (
                format!("Cookie: preferences=dark; sid={session}; token={csrf}"),
                "Cookie: [REDACTED]".to_owned(),
            ),
            (
                format!("Set-Cookie: preferences=dark; sid={session}; Path=/; HttpOnly"),
                "Set-Cookie: [REDACTED]".to_owned(),
            ),
        ] {
            let out = Redactor::redact_text(&input, None);
            assert_eq!(out, expected);
            assert!(!out.contains(session));
            assert!(!out.contains(csrf));
        }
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
        assert!(may_have_assignment_key("pa\u{017f}\u{017f}word=value"));
        assert!(!may_have_assignment_key("pāssword=value"));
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
            ("token='secret with spaces\nnext=ok", "token=[REDACTED]"),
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
    fn escaped_carriage_returns_and_quotes_keep_value_bytes_in_scope() {
        // An escaped CR alone does not start a multiline value. A real LF after
        // it does, and the unterminated value is redacted through end of input.
        let cases = [
            ("password=\"abc\\\rnext=ok", "password=[REDACTED]\rnext=ok"),
            ("token='abc\\\r\nnext=ok", "token=[REDACTED]"),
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
    fn explicit_authorization_bearer_headers_redact_short_tokens() {
        let input = "Authorization: Bearer mysecret_tail";
        let expected = "Authorization: Bearer [REDACTED]";
        let mut scope = SecretScope::in_memory();
        assert!(scope.set("TEST_SECRET", "mysecret").is_ok());

        for secrets in [Some(&scope), None] {
            assert_eq!(Redactor::redact_text(input, secrets), expected);
            assert_eq!(Redactor::redact_file_content(input, secrets), expected);
        }
        assert_eq!(
            Redactor::redact_text("Authorization=Bearer abcd", None),
            "Authorization=Bearer [REDACTED]"
        );

        let prose = "bearer shortword";
        assert_eq!(Redactor::redact_text(prose, None), prose);
    }

    #[test]
    fn pgp_private_key_blocks_are_redacted() {
        let begin = concat!("-----BEGIN ", "PGP PRIVATE KEY BLOCK-----");
        let end = concat!("-----END ", "PGP PRIVATE KEY BLOCK-----");
        let pgp = format!("{begin}\n{}\n{end}", "QUJD".repeat(8));
        let input = format!("before {pgp} after");
        assert_eq!(
            Redactor::redact_text(&input, None),
            "before [REDACTED] after"
        );
    }

    #[test]
    fn complete_private_key_blocks_may_contain_blank_lines() {
        let pem = [
            concat!("-----BEGIN ", "RSA PRIVATE KEY-----"),
            "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo=",
            "",
            "YXNkZmdoams=",
            concat!("-----END ", "RSA PRIVATE KEY-----"),
        ]
        .join("\n");
        let input = format!("before\n{pem}\nafter");
        let expected = "before\n[REDACTED]\nafter";
        assert_eq!(Redactor::redact_text(&input, None), expected);
        assert_eq!(Redactor::redact_file_content(&input, None), expected);
    }

    #[test]
    fn structured_redaction_merges_scoped_and_credential_shape_spans() {
        let cases = [
            (
                "Authorization: Bearer mysecret_trailing1234567890",
                "mysecret",
                "Authorization: Bearer [REDACTED]",
            ),
            (
                "Authorization: Bearer abcdefghijklmnop!tail",
                "abcdefghijklmnop!tail",
                "Authorization: Bearer [REDACTED]",
            ),
            (
                "Authorization: Basic abcdef!tail",
                "abcdef!tail",
                "Authorization: Basic [REDACTED]",
            ),
            ("sk-AAAAAA0123456789abcdef", "sk-AAAAAA", "[REDACTED]"),
        ];

        for (input, secret, expected) in cases {
            let mut scope = SecretScope::in_memory();
            scope.set("TEST_SECRET", secret).unwrap();
            assert_eq!(Redactor::redact_text(input, Some(&scope)), expected);
            assert_eq!(Redactor::redact_file_content(input, Some(&scope)), expected);
        }
    }

    #[test]
    fn exact_values_refresh_keys_without_replacing_full_span_union() {
        let input = "sk-AAAAAA0123456789abcdef Bearer mysecret_tail";
        let mut scope = SecretScope::in_memory();
        scope.set("TEST_SECRET", "mysecret").unwrap();

        assert_eq!(
            Redactor::redact_exact_values(input, Some(&scope)),
            "sk-AAAAAA0123456789abcdef Bearer [REDACTED]_tail"
        );
        assert_eq!(
            Redactor::redact_text(input, Some(&scope)),
            "[REDACTED] Bearer [REDACTED]"
        );
        assert!(scope.remove("TEST_SECRET"));
        assert_eq!(Redactor::redact_exact_values(input, Some(&scope)), input);
    }

    #[test]
    fn adjacent_scoped_secrets_keep_separate_placeholders() {
        let mut scope = SecretScope::in_memory();
        scope.set("REPEATED_SECRET", "abcdef").unwrap();
        scope.set("FOLLOWING_SECRET", "ghijkl").unwrap();
        for input in ["abcdefabcdef", "abcdefghijkl", "abcdefabcdefabcdef"] {
            let expected = "[REDACTED]".repeat(input.len() / 6);
            assert_eq!(Redactor::redact_text(input, Some(&scope)), expected);
            assert_eq!(Redactor::redact_file_content(input, Some(&scope)), expected);
            assert_eq!(
                Redactor::redact_streaming_text(input, Some(&scope)),
                expected
            );
        }
    }

    #[test]
    fn overlapping_scoped_secrets_merge_into_one_placeholder() {
        let mut scope = SecretScope::in_memory();
        scope.set("OVERLAPPING_FIRST", "abcdef").unwrap();
        scope.set("OVERLAPPING_SECOND", "defghi").unwrap();
        for (input, expected) in [("abcdefghi", "[REDACTED]"), ("zabcdefghiz", "z[REDACTED]z")] {
            assert_eq!(Redactor::redact_text(input, Some(&scope)), expected);
            assert_eq!(Redactor::redact_file_content(input, Some(&scope)), expected);
        }
    }

    #[test]
    fn redact_streaming_text_preserves_an_unclosed_pem_block_verbatim() {
        let unclosed = concat!("-----BEGIN ", "PRIVATE KEY-----\nAAAA");
        let input = format!("lead {unclosed} trail");
        assert_eq!(Redactor::redact_streaming_text(&input, None), input);
        assert_eq!(Redactor::redact_text(&input, None), "lead [REDACTED] trail");
        assert_eq!(
            Redactor::redact_incomplete_pem_blocks(&input),
            "lead [REDACTED] trail"
        );
    }

    #[test]
    fn redact_streaming_text_redacts_every_surface_except_unclosed_pem() {
        let mut scope = SecretScope::in_memory();
        scope
            .set("STREAMING_SECRET", "streaming-scoped-secret")
            .unwrap();
        let unclosed = concat!("-----BEGIN ", "PRIVATE KEY-----\nAAAA");
        let closed = format!(
            "{}\n{}\n{}",
            concat!("-----BEGIN ", "PRIVATE KEY-----"),
            "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo=",
            concat!("-----END ", "PRIVATE KEY-----")
        );
        let api_key = format!("sk-{}", "a".repeat(20));
        let bearer_token = "b".repeat(24);
        let input = format!(
            "pre {closed} mid {unclosed} post {api_key} Authorization: Bearer {bearer_token} Authorization: Basic dXNlcjpwYXNz password=supersecretvalue {scoped} end",
            scoped = "streaming-scoped-secret"
        );

        let streamed = Redactor::redact_streaming_text(&input, Some(&scope));
        assert!(streamed.contains(unclosed), "{streamed}");
        assert!(
            !streamed.contains("QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo"),
            "{streamed}"
        );
        assert!(!streamed.contains(&api_key), "{streamed}");
        assert!(!streamed.contains(&bearer_token), "{streamed}");
        assert!(!streamed.contains("dXNlcjpwYXNz"), "{streamed}");
        assert!(!streamed.contains("supersecretvalue"), "{streamed}");
        assert!(!streamed.contains("streaming-scoped-secret"), "{streamed}");
        assert!(
            streamed.contains("Authorization: Bearer [REDACTED]"),
            "{streamed}"
        );
        assert!(streamed.contains("password=[REDACTED]"), "{streamed}");

        let oneshot = Redactor::redact_text(&input, Some(&scope));
        assert!(!oneshot.contains("-----BEGIN"), "{oneshot}");
        assert!(!oneshot.contains("AAAA"), "{oneshot}");
    }

    #[test]
    fn redact_incomplete_pem_blocks_leaves_other_surfaces_alone() {
        assert_eq!(
            Redactor::redact_incomplete_pem_blocks("password=supersecretvalue"),
            "password=supersecretvalue"
        );
        let api_key = format!("sk-{}", "a".repeat(20));
        assert_eq!(Redactor::redact_incomplete_pem_blocks(&api_key), api_key);
        let unclosed = concat!("-----BEGIN ", "RSA PRIVATE KEY-----\nAAAA");
        let redacted = Redactor::redact_incomplete_pem_blocks(&format!("pre {unclosed} post"));
        assert_eq!(redacted, "pre [REDACTED] post");
        assert!(redacted.len() < unclosed.len(), "{redacted}");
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
            "    pw: String,\n",
            "    password: String,\n",
            "    token: Option<String>,\n",
            "    secret: Option<String>,\n",
            "    encryption_key: Option<String>,\n",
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

    #[test]
    fn triple_quoted_assignment_values_are_redacted_across_lines() {
        let cases = [
            (
                "password = \"\"\"super_secret_password\"\"\"",
                "password = [REDACTED]",
            ),
            (
                "password: '''super_secret_password'''",
                "password: [REDACTED]",
            ),
            (
                "password = \"\"\"first_secret_line\nsecond_secret_line\"\"\"\nnext=ok",
                "password = [REDACTED]\nnext=ok",
            ),
            (
                "token='''first_secret_line\nsecond_secret_line'''\nnext=ok",
                "token=[REDACTED]\nnext=ok",
            ),
        ];

        for (input, expected) in cases {
            assert_eq!(Redactor::redact_text(input, None), expected, "{input:?}");
        }
    }

    #[test]
    fn newline_prefixed_quoted_assignment_values_are_redacted_completely() {
        let cases = [
            (
                "password = \"\nsuper_secret_password\"",
                "password = [REDACTED]",
            ),
            (
                "password = \"\rsuper_secret_password\"",
                "password = [REDACTED]",
            ),
            (
                "password = \"\r\nsuper_secret_password\"",
                "password = [REDACTED]",
            ),
            ("token = '\nsuper_secret_password'", "token = [REDACTED]"),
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
    fn unterminated_newline_quoted_values_do_not_consume_following_lines() {
        let input = "password = \"\nlet tenant = visible;\nlet token = 42;";
        let expected = "password = [REDACTED]\nlet tenant = visible;\nlet token = 42;";
        assert_eq!(Redactor::redact_text(input, None), expected);
    }

    #[test]
    fn additional_credential_assignment_keywords_are_redacted() {
        for key in [
            "secret_key",
            "secret-key",
            "encryption_key",
            "encryption-key",
            "signing_key",
            "signing-key",
            "master_key",
            "master-key",
            "passphrase",
            "auth_key",
            "auth-key",
            "pw",
        ] {
            let input = format!("{key} = \"synthetic_{key}_value\"");
            let expected = format!("{key} = [REDACTED]");
            assert_eq!(Redactor::redact_text(&input, None), expected, "{input}");
        }
    }

    #[test]
    fn truncated_private_key_blocks_stop_at_blank_lines() {
        let begin = concat!("-----BEGIN ", "RSA PRIVATE KEY-----");
        let input = format!(
            "before\n{begin}\nQUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo=\nYXNkZmdoams=\n\nafter\n"
        );
        let expected = "before\n[REDACTED]\n\nafter\n";
        assert_eq!(Redactor::redact_text(&input, None), expected);
        assert_eq!(Redactor::redact_file_content(&input, None), expected);
    }

    #[test]
    fn truncated_pgp_private_key_blocks_cover_blank_separators() {
        let begin = concat!("-----BEGIN ", "PGP PRIVATE KEY BLOCK-----");
        let body = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo=";
        for input in [format!("{begin}\n{body}"), format!("{begin}\n\n{body}")] {
            assert_eq!(Redactor::redact_text(&input, None), "[REDACTED]");
            assert_eq!(Redactor::redact_file_content(&input, None), "[REDACTED]");
        }
    }

    #[test]
    fn truncated_pgp_private_key_blocks_accept_armor_headers() {
        let begin = concat!("-----BEGIN ", "PGP PRIVATE KEY BLOCK-----");
        let body = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo=";
        let input = format!("{begin}\nVersion: synthetic\n\n{body}\n\nafter");
        let expected = "[REDACTED]\n\nafter";
        assert_eq!(Redactor::redact_text(&input, None), expected);
        assert_eq!(Redactor::redact_file_content(&input, None), expected);
    }

    #[test]
    fn indented_incomplete_pem_blocks_are_redacted_by_every_one_shot_surface() {
        let cases = [
            (
                concat!("-----BEGIN ", "PRIVATE KEY-----\n  AAAA\n  BBBB"),
                "[REDACTED]",
            ),
            (
                concat!(
                    "-----BEGIN ",
                    "PRIVATE KEY-----\n  AAAA\n  BBBB\n\npublic tail"
                ),
                "[REDACTED]\n\npublic tail",
            ),
            (
                concat!("-----BEGIN ", "PRIVATE KEY-----\n\tAAAA\t\n\tBBBB  "),
                "[REDACTED]",
            ),
            (
                concat!(
                    "-----BEGIN ",
                    "RSA PRIVATE KEY-----\n",
                    "  Proc-Type: 4,ENCRYPTED  \n",
                    "  DEK-Info: AES-128-CBC,0123456789ABCDEF\t\n",
                    "  \n",
                    "  MIIEAAAA  \n",
                    "\tBBBB\t\n",
                    "  \n",
                    "public tail"
                ),
                "[REDACTED]\n  \npublic tail",
            ),
            (
                concat!(
                    "-----BEGIN ",
                    "RSA PRIVATE KEY-----\n",
                    "\tProc-Type: 4,ENCRYPTED\t\n",
                    "\t\n",
                    "\tMIIEAAAA\t\n",
                    "\tBBBB\n",
                    "\t\n",
                    "public tail"
                ),
                "[REDACTED]\n\t\npublic tail",
            ),
        ];

        for (input, expected) in cases {
            assert_eq!(Redactor::redact_text(input, None), expected, "{input:?}");
            assert_eq!(
                Redactor::redact_file_content(input, None),
                expected,
                "{input:?}"
            );
            assert_eq!(
                Redactor::redact_incomplete_pem_blocks(input),
                expected,
                "{input:?}"
            );
        }
    }

    #[test]
    fn escaped_triple_delimiters_do_not_expose_value_suffixes() {
        let cases = [
            (
                r#"password = """alpha\"""bravo""""#,
                "password = [REDACTED]",
            ),
            (r"password = '''alpha\'''bravo'''", "password = [REDACTED]"),
        ];

        for (input, expected) in cases {
            assert_eq!(Redactor::redact_text(input, None), expected, "{input:?}");
        }
    }

    #[test]
    fn empty_and_crlf_triple_quoted_values_are_redacted() {
        let cases = [
            ("password = \"\"\"\"\"\"", "password = [REDACTED]"),
            (
                "password = \"\"\"first_secret\r\nsecond_secret\"\"\"\r\nnext=ok",
                "password = [REDACTED]\r\nnext=ok",
            ),
        ];

        for (input, expected) in cases {
            assert_eq!(Redactor::redact_text(input, None), expected, "{input:?}");
        }
    }

    #[test]
    fn unterminated_triple_quotes_fail_closed_at_blank_lines_or_eof() {
        let cases = [
            ("password = \"\"\"\nSUPERSECRET", "password = [REDACTED]"),
            (
                "password = \"\"\"\nSUPERSECRET\n\nnext=ok",
                "password = [REDACTED]\n\nnext=ok",
            ),
            (
                "password = '''\r\nSUPERSECRET\r\n\r\nnext=ok",
                "password = [REDACTED]\r\n\r\nnext=ok",
            ),
        ];

        for (input, expected) in cases {
            assert_eq!(Redactor::redact_text(input, None), expected, "{input:?}");
        }
    }

    #[test]
    fn unterminated_newline_quotes_fail_closed_through_end_of_input() {
        let cases = [
            ("password = \"\nUNKNOWN_SECRET", "password = [REDACTED]"),
            (
                "password = \"\r\nUNKNOWN_SECRET\r\nnext=ok",
                "password = [REDACTED]",
            ),
        ];

        for (input, expected) in cases {
            assert_eq!(Redactor::redact_text(input, None), expected, "{input:?}");
        }
    }

    #[test]
    fn langfuse_modern_provider_webhook_and_supabase_keys_are_redacted() {
        let tokens = [
            concat!("pk-lf-", "synthetic", "_value_1"),
            concat!("sk-lf-", "synthetic", "_value_2"),
            concat!("gsk_", "synthetic", "Value1234567890"),
            concat!("pplx-", "synthetic", "Value1234567890"),
            concat!("xai-", "synthetic", "_Value-1234567890"),
            concat!("whsec_", "synthetic", "+Value/123=_-456789"),
            concat!("sbp_", "0123456789", "abcdefABCDEF"),
        ];
        for token in tokens {
            let input = format!("leaked {token} here");
            assert_eq!(
                Redactor::redact_text(&input, None),
                "leaked [REDACTED] here",
                "{token}"
            );
            assert_eq!(
                Redactor::redact_file_content(&input, None),
                "leaked [REDACTED] here",
                "{token}"
            );
            assert_eq!(
                Redactor::redact_streaming_text(&input, None),
                "leaked [REDACTED] here",
                "{token}"
            );
        }
    }

    #[test]
    fn modern_openai_prefixed_keys_are_covered_by_the_generic_sk_pattern() {
        for token in [
            concat!("sk-ant-", "synthetic", "Value1234567890"),
            concat!("sk-proj-", "synthetic", "Value1234567890"),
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
    fn embedded_url_userinfo_credentials_preserve_scheme_and_host() {
        let credential = concat!("db", "user", ":", "synthetic-", "pass", "42");
        let schemes = [
            "https",
            "http",
            "postgres",
            "postgresql",
            "mysql",
            "redis",
            "rediss",
            "amqp",
            "amqps",
            "mongodb",
            "mongodb+srv",
            "ftp",
            "ftps",
            "socks5",
        ];
        for scheme in schemes {
            let input = format!(
                "connect {scheme}://{credential}@db.example.invalid:5432/app?sslmode=require"
            );
            let expected = format!(
                "connect {scheme}://[REDACTED]@db.example.invalid:5432/app?sslmode=require"
            );
            assert_eq!(Redactor::redact_text(&input, None), expected, "{scheme}");
            assert_eq!(
                Redactor::redact_file_content(&input, None),
                expected,
                "{scheme}"
            );
            assert_eq!(
                Redactor::redact_streaming_text(&input, None),
                expected,
                "{scheme}"
            );
        }
    }

    #[test]
    fn embedded_url_userinfo_handles_multiple_urls_colons_and_password_only() {
        let input = concat!(
            "first https:",
            "//alice:",
            "synthetic-pass@one.invalid/a?x=1 second postgres",
            "://dbuser:",
            "pa:ss@two.invalid:5432/db third http:",
            "//",
            ":onlypass",
            "@three.invalid/y"
        );
        let expected = concat!(
            "first https://[REDACTED]@one.invalid/a?x=1 ",
            "second postgres://[REDACTED]@two.invalid:5432/db ",
            "third http://[REDACTED]@three.invalid/y"
        );
        assert_eq!(Redactor::redact_text(input, None), expected);
        assert_eq!(Redactor::redact_file_content(input, None), expected);
        assert_eq!(Redactor::redact_streaming_text(input, None), expected);
    }

    #[test]
    fn normal_urls_and_email_addresses_are_not_redacted() {
        for input in [
            "see https://example.com/path?email=user@example.com for details",
            "http://example.com:8080/health",
            "postgres://db.example.invalid:5432/app",
            "user@example.com",
            "mailto:user@example.com",
            "https://user@example.com/profile",
        ] {
            assert_eq!(Redactor::redact_text(input, None), input, "{input}");
            assert_eq!(Redactor::redact_file_content(input, None), input, "{input}");
            assert_eq!(
                Redactor::redact_streaming_text(input, None),
                input,
                "{input}"
            );
        }
    }

    #[test]
    fn sha256_writer_rejects_smaller_writes_after_exceeding_its_limit() {
        use std::io::Write as _;

        let mut writer = Sha256Writer::new(4);
        writer.write_all(b"abc").unwrap();
        assert!(writer.write_all(b"de").is_err());
        assert!(writer.exceeded());
        assert!(writer.write_all(b"d").is_err());
        assert!(writer.exceeded());
        let error = writer.write(&[]).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        assert_eq!(writer.written(), 3);
        assert_eq!(writer.finish(), Redactor::sha256_hex(b"abc"));
    }

    #[test]
    fn plain_fields_drop_type_annotations_and_natural_language_questions() {
        for (input, expected) in [
            ("password: str", "x=x"),
            ("token: Optional[str] = None", "x=x"),
            ("password: string; token: string", "x=x; x=x"),
            ("Password: how do I change it?", "x=x"),
            ("api_key: str  # type: ignore", "x=x  # type: ignore"),
            ("password: str\nnext=ok", "x=x\nnext=ok"),
        ] {
            assert_eq!(drop_plain_credential_fields(input), expected, "{input:?}");
        }
    }

    #[test]
    fn plain_fields_keep_passphrases_and_real_credentials() {
        for input in [
            "password: correct horse battery staple",
            "password: the word is swordfish",
            "password: hunter2",
            "token: supersecretvalue",
            "api_key = \"abcdef12\"",
            "password={p4ss}",
            "password={secret}",
        ] {
            assert_eq!(drop_plain_credential_fields(input), input, "{input:?}");
        }
    }

    #[test]
    fn plain_fields_drop_placeholders_references_and_attribute_paths() {
        for input in [
            "password=xxx",
            "password=***",
            "password=changeme",
            "password=<token>",
            "password=your_api_key",
            "password=$DB_PASSWORD",
            "password=${TOKEN}",
            "api_key=settings.api_key",
            "token=config.token",
        ] {
            assert_eq!(drop_plain_credential_fields(input), "x=x", "{input:?}");
        }
    }

    #[test]
    fn plain_fields_handle_empty_values_and_pasted_below() {
        assert_eq!(drop_plain_credential_fields("DB_PASSWORD="), "x=x");
        assert_eq!(
            drop_plain_credential_fields("DB_PASSWORD=\n# a comment"),
            "x=x\n# a comment"
        );
        assert_eq!(
            drop_plain_credential_fields("DB_PASSWORD=\nOTHER_KEY=value"),
            "x=x\nOTHER_KEY=value"
        );
        assert_eq!(
            drop_plain_credential_fields("DB_PASSWORD=\nactual_value"),
            "DB_PASSWORD=\nactual_value"
        );
        assert_eq!(
            drop_plain_credential_fields("DB_PASSWORD= \nactual_value"),
            "DB_PASSWORD= \nactual_value"
        );
    }

    #[test]
    fn plain_fields_strip_ssh_accounts_and_url_placeholder_passwords() {
        assert_eq!(
            drop_plain_credential_fields("clone ssh://git@host/path now"),
            "clone ssh://host/path now"
        );
        assert_eq!(
            drop_plain_credential_fields("clone git+ssh://git@host/path now"),
            "clone git+ssh://host/path now"
        );
        assert_eq!(
            drop_plain_credential_fields("_ssh://git@host/path"),
            "_ssh://git@host/path"
        );
        assert_eq!(
            drop_plain_credential_fields("postgres://user:password@localhost/db"),
            "postgres://localhost/db"
        );
        assert_eq!(
            drop_plain_credential_fields("https://ghp_xxx@github.com/org/repo"),
            "https://ghp_xxx@github.com/org/repo"
        );
        assert_eq!(
            drop_plain_credential_fields("https://user:real-token@github.com/org/repo"),
            "https://user:real-token@github.com/org/repo"
        );
    }

    #[test]
    fn prompt_carries_credential_keeps_a_pasted_secret_below_an_empty_field() {
        assert!(prompt_carries_credential("\"password\": \nhunter2"));
        assert!(!prompt_carries_credential("password: \"\"\nhunter2"));
    }

    #[test]
    fn prompt_carries_credential_requires_both_redaction_passes() {
        assert!(prompt_carries_credential("password: hunter2"));
        assert!(prompt_carries_credential(
            "use sk-AAAAAA0123456789abcdef here"
        ));
        assert!(prompt_carries_credential(
            "Authorization: Bearer abcdefghijklmnop"
        ));
        assert!(!prompt_carries_credential("password: str"));
        assert!(!prompt_carries_credential("Password: how do I change it?"));
        assert!(!prompt_carries_credential("DB_PASSWORD="));
        assert!(!prompt_carries_credential("just an ordinary prompt"));
    }

    #[cfg(unix)]
    #[test]
    fn owner_only_history_file_is_created_and_tightened() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".hermes_history");
        ensure_owner_only_history_file(&path).unwrap();
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );

        std::fs::write(&path, "first prompt\n").unwrap();
        let mut permissions = std::fs::metadata(&path).unwrap().permissions();
        permissions.set_mode(0o644);
        std::fs::set_permissions(&path, permissions).unwrap();
        ensure_owner_only_history_file(&path).unwrap();
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    #[cfg(unix)]
    #[test]
    fn owner_only_history_file_preserves_a_group_shared_setgid_home() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().unwrap();
        let home = directory.path().join("home");
        std::fs::create_dir(&home).unwrap();
        let mut home_permissions = std::fs::metadata(&home).unwrap().permissions();
        home_permissions.set_mode(0o2770);
        std::fs::set_permissions(&home, home_permissions).unwrap();
        let path = home.join(".hermes_history");
        std::fs::write(&path, "prompt\n").unwrap();
        let mut file_permissions = std::fs::metadata(&path).unwrap().permissions();
        file_permissions.set_mode(0o640);
        std::fs::set_permissions(&path, file_permissions).unwrap();

        ensure_owner_only_history_file(&path).unwrap();
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o640
        );

        let mut world_permissions = std::fs::metadata(&home).unwrap().permissions();
        world_permissions.set_mode(0o2755);
        std::fs::set_permissions(&home, world_permissions).unwrap();
        ensure_owner_only_history_file(&path).unwrap();
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod wave63_redaction_tests {
    use super::*;

    #[test]
    fn secret_prefixes_and_key_name_classification_harden() {
        let synthetic_sk = ["sk-", "AAAAAA", "0123456789", "abcdef"].concat();
        let synthetic_ghp = ["ghp_", "AAAAAAAA", "AAAAAAAA", "AAAA"].concat();
        assert!(has_secret_prefix(&synthetic_sk));
        assert!(has_secret_prefix(&synthetic_ghp));
        assert!(!has_secret_prefix("token"));
        assert!(!has_secret_prefix("sk"));

        assert_eq!(key_name_words("secretValue"), ["secret", "value"]);
        assert_eq!(key_name_words("client-key-data"), ["client", "key", "data"]);
        assert_eq!(key_name_words("AUTH_TOKEN"), ["auth", "token"]);

        for key in [
            "private_key",
            "private-key",
            "privateKey",
            "privatekey",
            "secret_accesskey",
            "signing_key",
            "hmac_key",
            "encryption_key",
            "masterKey",
        ] {
            assert!(is_qualified_key_name(key), "{key}");
        }
        for key in [
            "accesskey",
            "hotkey",
            "key_id",
            "public_key",
            "key",
            "keyboard",
            "monkey",
        ] {
            assert!(!is_qualified_key_name(key), "{key}");
        }

        for key in [
            "secretValue",
            "authBearer",
            "x_bearer",
            "bearer",
            "aws_secret_access_key",
            "SECRET_KEY",
            "signing_key",
            "privatekey",
            "user_password",
            "credentials",
        ] {
            assert!(is_python_repr_secret_key(key), "{key}");
        }
        for key in [
            "hotkey",
            "key_id",
            "public_key",
            "PASSWORD_CHECK",
            "max_tokens",
        ] {
            assert!(!is_python_repr_secret_key(key), "{key}");
        }
    }

    #[test]
    fn json_credential_fields_mask_values_and_read_escapes() {
        assert_eq!(
            redact_json_credential_fields(r#"{"token": "abc", "n": 1}"#),
            r#"{"token": "[REDACTED]", "n": 1}"#
        );
        for name in [
            "key_material",
            "key-material",
            "key.material",
            "keymaterial",
        ] {
            let input = format!(r#"{{"{name}": "xyz"}}"#);
            let expected = format!(r#"{{"{name}": "[REDACTED]"}}"#);
            assert_eq!(redact_json_credential_fields(&input), expected, "{name}");
        }
        assert_eq!(
            redact_json_credential_fields(r#"{"client-key-data": "QUJD"}"#),
            r#"{"client-key-data": "[REDACTED]"}"#
        );
        assert_eq!(
            redact_json_credential_fields(r#"{"password": "abc\"def", "x": 1}"#),
            r#"{"password": "[REDACTED]", "x": 1}"#
        );
        // Not JSON: the value still ends at its first quote.
        assert_eq!(
            redact_json_credential_fields(r#"{"token": "C:\"}"#),
            r#"{"token": "[REDACTED]"}"#
        );
        assert_eq!(
            redact_json_credential_fields(r#"{"max_tokens": 100, "key": "value"}"#),
            r#"{"max_tokens": 100, "key": "value"}"#
        );
        assert_eq!(
            redact_json_credential_fields(r#"{"a": {"apiKey": "xyz"}}"#),
            r#"{"a": {"apiKey": "[REDACTED]"}}"#
        );
    }

    #[test]
    fn quoted_authorization_values_mask_and_references_stay() {
        let secret = ["aB3x", "K9mP", "2qR7", "vW4z"].concat();
        assert_eq!(
            redact_authorization_headers(&format!(r#"{{"Authorization": "Bearer {secret}"}}"#)),
            r#"{"Authorization": "Bearer [REDACTED]"}"#
        );
        assert_eq!(
            redact_authorization_headers(&format!(r#"{{"Authorization": "Token {secret}"}}"#)),
            r#"{"Authorization": "Token [REDACTED]"}"#
        );
        assert_eq!(
            redact_authorization_headers(r#"{"Authorization": "Basic dXNlcjpwYXNz"}"#),
            r#"{"Authorization": "Basic [REDACTED]"}"#
        );
        // A HAR/Postman `Basic` pair whose colon lands in byte 1: earlier
        // Base64 bits in the accumulator must not break the byte scan.
        assert_eq!(
            redact_authorization_headers(r#"{"name":"Authorization","value":"Basic YTph"}"#),
            r#"{"name":"Authorization","value":"Basic [REDACTED]"}"#
        );
        assert_eq!(
            redact_authorization_headers(&format!(
                r#"{{"Authorization": "Digest username=anon, response={secret}"}}"#
            )),
            r#"{"Authorization": "Digest [REDACTED]"}"#
        );
        // A HAR/Postman header object, name first and value first alike.
        assert_eq!(
            redact_authorization_headers(&format!(
                r#"{{"name": "Authorization", "value": "Bearer {secret}"}}"#
            )),
            r#"{"name": "Authorization", "value": "Bearer [REDACTED]"}"#
        );
        assert_eq!(
            redact_authorization_headers(&format!(
                r#"{{"value": "Bearer {secret}", "key": "Authorization"}}"#
            )),
            r#"{"value": "Bearer [REDACTED]", "key": "Authorization"}"#
        );
        // Any scheme masks in the value-before-name order too.
        assert_eq!(
            redact_authorization_headers(&format!(
                r#"{{"value": "Token {secret}", "name": "Authorization"}}"#
            )),
            r#"{"value": "Token [REDACTED]", "name": "Authorization"}"#
        );
        // A `}` inside a quoted string never ends the object scan.
        assert_eq!(
            redact_authorization_headers(&format!(
                r#"{{"name": "Authorization", "note": "close }} here", "value": "Bearer {secret}"}}"#
            )),
            r#"{"name": "Authorization", "note": "close } here", "value": "Bearer [REDACTED]"}"#
        );
        // Escaped JSON quotes around name and value are read as one object.
        let escaped =
            r#"{\"name\": \"Authorization\", \"note\": \"a } b\", \"value\": \"Bearer SECRET\"}"#
                .replace("SECRET", &secret);
        assert_eq!(
            redact_authorization_headers(&escaped),
            r#"{\"name\": \"Authorization\", \"note\": \"a } b\", \"value\": \"Bearer [REDACTED]\"}"#
        );
        // References stay; the raw header rule masks samples it cannot vouch
        // for, and a schemeless sample survives the quoted pass.
        for (value, expected) in [
            ("Bearer ${API_TOKEN}", "Bearer ${API_TOKEN}"),
            ("Bearer $API_TOKEN", "Bearer $API_TOKEN"),
            ("Basic $(cat key.txt)", "Basic $(cat key.txt)"),
            ("Bearer <token>", "Bearer <token>"),
            ("Bearer YOUR_API_KEY", "Bearer [REDACTED]"),
            ("Bearer my-test-token", "Bearer [REDACTED]"),
        ] {
            let input = format!(r#"{{"Authorization": "{value}"}}"#);
            let expected = format!(r#"{{"Authorization": "{expected}"}}"#);
            assert_eq!(redact_authorization_headers(&input), expected, "{value}");
        }
        assert_eq!(
            redact_authorization_headers(r#"{"Authorization": "my-test-token"}"#),
            r#"{"Authorization": "my-test-token"}"#
        );
    }

    #[test]
    fn authorization_value_with_multibyte_whitespace_never_panics() {
        let secret = ["aB3x", "K9mP", "2qR7", "vW4z"].concat();
        let value = format!("Basic\u{a0}{secret}");
        assert_eq!(masked_authorization_value(&value), Some((7, value.len())));
        let input = format!(r#"{{"name": "Authorization", "value": "{value}"}}"#);
        let expected =
            "{\"name\": \"Authorization\", \"value\": \"Basic\u{a0}[REDACTED]\"}".to_string();
        assert_eq!(redact_authorization_headers(&input), expected);
        // An ideographic space separates the scheme the same way.
        let value = format!("Basic\u{3000}{secret}");
        assert_eq!(masked_authorization_value(&value), Some((8, value.len())));
        let input = format!(r#"{{"name": "Authorization", "value": "{value}"}}"#);
        let expected =
            "{\"name\": \"Authorization\", \"value\": \"Basic\u{3000}[REDACTED]\"}".to_string();
        assert_eq!(redact_authorization_headers(&input), expected);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod wave63_terminal_tests {
    use super::*;

    #[test]
    fn env_dump_and_process_environment_commands_classify() {
        for command in ["env", "printenv", "set", "export NAME=value", "declare -x"] {
            assert!(is_env_dump_command(command), "{command}");
        }
        for command in ["ps e", "ps eww", "ps -E", "sudo ps e"] {
            assert!(is_env_dump_command(command), "{command}");
        }
        assert!(!is_env_dump_command("ps -e"), "ps -e selects processes");
        assert!(!is_env_dump_command("ps aux"));
        assert!(!is_env_dump_command("cat notes.md"));
        assert!(is_env_dump_command("cat /proc/self/environ"));
        assert!(is_env_dump_command("cat /proc/$(pgrep app)/environ"));
        assert!(is_env_dump_command("cat /proc/123/environ"));
        assert!(is_env_dump_command("sudo cat /proc/123/environ"));
        assert!(is_env_dump_command("cat /proc/*/environ"));
        assert!(looks_up_environ_through_a_pipe(
            "cat /proc/$(pgrep -f app | head -1)/environ"
        ));
        assert!(!looks_up_environ_through_a_pipe("cat /proc/123/environ"));
        // A later line of a script prints nothing.
        assert!(!is_env_dump_command("cat notes.md\nexport NAME=value"));
        // The env command names the dump even when a reader filters its pipe;
        // the reader itself then reads no file.
        assert!(is_env_dump_command("env | grep -m 1 KEY"));
        assert!(!prints_a_file("env | grep -m 1 KEY"));
    }

    #[test]
    fn file_read_operands_and_prints_a_file_classify_readers() {
        assert_eq!(
            file_read_operands("cat .env"),
            vec![vec![".env".to_owned()], vec![".env".to_owned()]]
        );
        assert_eq!(
            file_read_operands("grep KEY .env"),
            vec![vec![".env".to_owned()], vec![".env".to_owned()]]
        );
        // The pattern is no operand: `grep .bashrc app.py` gates on neither.
        assert_eq!(
            file_read_operands("grep .bashrc app.py"),
            vec![vec!["app.py".to_owned()], vec!["app.py".to_owned()]]
        );
        assert!(prints_a_file("cat app.py"));
        assert!(prints_a_file("head -n 5 app.py"));
        assert!(prints_a_file("tail -c 100 app.py"));
        assert!(prints_a_file("grep -rn KEY"));
        assert!(prints_a_file("rg KEY"));
        assert!(prints_a_file("awk '{print $1}' app.py"));
        assert!(prints_a_file("egrep KEY app.py"));
        assert!(!prints_a_file("env | grep -m 1 KEY"));
        assert!(!prints_a_file("grep -c KEY app.py"));
        assert!(!prints_a_file("grep -q KEY app.py"));
        assert!(!prints_a_file("cat app.py > out.txt"));
        assert!(!prints_a_file("cat > app.py <<EOF\nbody\nEOF"));
        assert!(!prints_a_file("cat <<< hello"));
        assert!(!prints_a_file("sed -i.bak s/a/b/ app.py"));
        assert!(command_reads_secret_file("cat .env"));
        assert!(command_reads_secret_file("cat ~/.bashrc"));
        assert!(command_reads_secret_file("cat .netrc"));
        assert!(command_reads_secret_file("cat .env.production"));
        assert!(command_reads_secret_file("cat .env.example"));
        assert!(command_reads_secret_file("cat a.md\nsudo cat .env"));
        assert!(!command_reads_secret_file("cat app.py"));
        assert!(!command_reads_secret_file("cat notes.md"));
    }

    #[test]
    fn terminal_output_redacts_whole_line_secrets_but_not_printed_files() {
        let secret = ["sup3r", "s3cret", "value"].concat();
        // A whole line of NAME=value masks whatever program printed it.
        let input = format!("DB_PASSWORD={secret}\nok");
        assert_eq!(
            redact_terminal_output(&input, None),
            "DB_PASSWORD=[REDACTED]\nok"
        );
        let input = format!("export API_TOKEN={secret}");
        assert_eq!(
            redact_terminal_output(&input, None),
            "export API_TOKEN=[REDACTED]"
        );
        // A file a reader prints stays readable.
        assert_eq!(
            redact_terminal_output("MAX_TOKENS=100\nok", Some("cat app.py")),
            "MAX_TOKENS=100\nok"
        );
        // An env dump runs the assignment pass.
        let input = format!("password={secret}");
        assert_eq!(
            redact_terminal_output(&input, Some("env")),
            "password=[REDACTED]"
        );
        // A secret-bearing file read runs it too.
        let input = format!("password={secret}");
        assert_eq!(
            redact_terminal_output(&input, Some("cat .env")),
            "password=[REDACTED]"
        );
        // NUL records, the `/proc/<pid>/environ` and `printenv -0` shape.
        let record = format!("DB_PASSWORD={secret}\0PATH=/bin\0");
        assert_eq!(
            redact_terminal_output(&record, Some("cat /proc/self/environ")),
            "DB_PASSWORD=[REDACTED]\0PATH=/bin\0"
        );
    }

    #[test]
    fn netrc_passwords_and_python_repr_diagnostics_mask() {
        let netrc_password = ["netrc", "-secret", "-value"].concat();
        let input = format!("machine example.com login me password {netrc_password}\n");
        assert_eq!(
            redact_terminal_output(&input, Some("cat ~/.netrc")),
            "machine example.com login me password [REDACTED]\n"
        );
        let secret = ["aB3x", "K9mP", "2qR7", "vW4z"].concat();
        let input = format!("E   {{'BRAVE_API_KEY': '{secret}'}}");
        assert_eq!(
            redact_terminal_output(&input, Some("pytest")),
            "E   {'BRAVE_API_KEY': '[REDACTED]'}"
        );
    }

    #[test]
    fn read_tokens_keeps_a_trailing_backslash_inside_an_unclosed_quote() {
        for segment in [r#"cat "C:\Users\"#, r#"cat "C:\Users\\"#] {
            let words: Vec<String> = read_tokens(segment)
                .into_iter()
                .filter_map(|token| match token {
                    ReadToken::Word(word) => Some(word),
                    ReadToken::Redirect { .. } => None,
                })
                .collect();
            assert_eq!(words, vec!["cat".to_owned(), segment[4..].to_owned()]);
        }
    }

    #[test]
    fn tool_result_key_shapes_mask_json_strings_and_keep_cursors() {
        let secret = ["aB3x", "K9mP", "2qR7", "vW4z"].concat();
        assert_eq!(
            mask_key_shapes(&format!(r#"{{"token": "{secret}", "n": 1}}"#)),
            r#"{"token": "[REDACTED]", "n": 1}"#
        );
        // A lone base64 JSON cursor is data a server expects back unchanged.
        let cursor = format!("eyJ{}", "a".repeat(20));
        let input = format!(r#"{{"next": "{cursor}"}}"#);
        assert_eq!(mask_key_shapes(&input), input, "cursor masked: {input}");
        // A JWT with a payload is still masked whole.
        let jwt = format!(
            "eyJ{}.eyJ{}.{}",
            "a".repeat(12),
            "b".repeat(12),
            "c".repeat(12)
        );
        let input = format!(r#"{{"id_token": "{jwt}"}}"#);
        let masked = mask_key_shapes(&input);
        assert!(!masked.contains(&jwt), "{masked}");
        // A private key spread over neighbouring strings masks.
        let begin = concat!("-----BEGIN ", "RSA PRIVATE KEY-----");
        let end = concat!("-----END ", "RSA PRIVATE KEY-----");
        let body = "QUJD".repeat(8);
        let input = format!(
            r#"{{"lines": [{}, {}, {}]}}"#,
            json_string(begin),
            json_string(&body),
            json_string(end)
        );
        let masked = mask_key_shapes(&input);
        assert!(!masked.contains(&body), "{masked}");
        // A block cut after BEGIN, without END, masks too.
        let truncated = format!(
            r#"{{"lines": [{}, {}]}}"#,
            json_string(begin),
            json_string(&body)
        );
        let masked = mask_key_shapes(&truncated);
        assert!(!masked.contains(&body), "{masked}");
        // Escaped inside a JSON string: the inner text is masked as itself.
        let synthetic_sk = ["sk-", "AAAAAA", "0123456789", "abcdef"].concat();
        let input = r#"{"output": "{\"api_key\": \"SECRET\"}"}"#.replace("SECRET", &synthetic_sk);
        let masked = mask_key_shapes(&input);
        assert!(!masked.contains(&synthetic_sk), "{masked}");
        assert!(masked.contains("[REDACTED]"), "{masked}");
        // An argument list keeps a flag and its value in two strings.
        let input = format!(r#"{{"args": ["--token", "{secret}", "--region", "us-east-1"]}}"#);
        let masked = mask_key_shapes(&input);
        assert!(!masked.contains(&secret), "{masked}");
        assert!(masked.contains(r#""us-east-1""#), "{masked}");
        // An option table's plain-word row stays readable.
        let input = r#"{"options": [["--key", "of"], ["--vault", "names"]]}"#;
        assert_eq!(mask_key_shapes(input), input);
    }

    /// One JSON string literal for the fixtures above.
    fn json_string(value: &str) -> String {
        serde_json::to_string(value).unwrap_or_default()
    }

    #[test]
    fn secret_file_and_reader_names_stay_cross_os() {
        // Windows spellings classify like their POSIX ones.
        assert!(command_reads_secret_file(r"type C:\Users\dev\.env"));
        assert!(is_secret_file_arg(r"C:\Users\dev\.bashrc"));
        assert!(prints_a_file(r"type C:\Users\dev\app.py"));
        // A here-document is input text, not a command.
        assert!(!prints_a_file("cat <<EOF\nps e\nEOF"));
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod wave64_webhook_masking_tests {
    use super::*;

    /// Base64 of `bytes`, for building media payloads without a literal.
    fn b64(bytes: &[u8]) -> String {
        const ALPHABET: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for group in bytes.chunks(3) {
            let mut triple = [0u8; 3];
            triple[..group.len()].copy_from_slice(group);
            let joined =
                (u32::from(triple[0]) << 16) | (u32::from(triple[1]) << 8) | u32::from(triple[2]);
            let quad_count: usize = match group.len() {
                3 => 4,
                2 => 3,
                _ => 1,
            };
            for index in 0..quad_count {
                let value = (joined >> (18 - 6 * index)) & 0x3f;
                out.push(char::from(ALPHABET[usize::try_from(value).unwrap_or(0)]));
            }
            for _ in group.len()..3 {
                out.push('=');
            }
        }
        out
    }

    /// A synthetic registered secret, assembled so no credential literal exists.
    fn registered(tag: &str, tail: &str) -> WebhookSecret {
        WebhookSecret::new(["wh-", tag, "-", tail].concat(), "[REDACTED]".to_owned())
    }

    fn masker_over(secrets: &[WebhookSecret]) -> WebhookSecretMasker {
        WebhookSecretMasker::new(secrets)
    }

    #[test]
    fn registered_values_are_masked_longest_first() {
        let long = registered("long", "abcdefgh");
        let short = registered("tiny", "xy");
        let mut scrubber = masker_over(&[short, long]);
        let text = ["see ", "wh-long-abcdefgh", " and ", "wh-tiny-xy"].concat();
        let masked = scrubber.scrub(&text);
        assert!(masked.contains("[REDACTED]"), "{masked}");
        assert!(!masked.contains("wh-long-abcdefgh"));
        assert!(!masked.contains("wh-tiny-xy"));
    }

    #[test]
    fn tool_input_strings_and_object_keys_are_masked() {
        let secret = registered("k", "abcdefgh");
        let mut scrubber = masker_over(std::slice::from_ref(&secret));
        let payload: serde_json::Value = serde_json::json!({
            "tool_input": {
                "path": ["wh-k-abcdefgh"],
                "wh-k-abcdefgh": "plain"
            },
            "extra": "keep me"
        });
        let masked = scrubber.mask_value(&payload, "");
        let input = masked.get("tool_input").unwrap_or(&serde_json::Value::Null);
        assert_eq!(
            input
                .get("path")
                .and_then(serde_json::Value::as_array)
                .and_then(|items| items.first())
                .and_then(serde_json::Value::as_str),
            Some("[REDACTED]")
        );
        assert!(
            input.get("wh-k-abcdefgh").is_none(),
            "the object key is scrubbed to the mask"
        );
        assert_eq!(
            masked.get("extra").and_then(serde_json::Value::as_str),
            Some("keep me"),
            "top-level ids and names stay"
        );
        assert_eq!(
            secret.value.as_str(),
            ["wh-", "k", "-", "abcdefgh"].concat().as_str()
        );
    }

    #[test]
    fn a_json_tool_result_keeps_its_structure_while_its_strings_are_masked() {
        let secret = registered("j", "abcdefgh");
        let mut scrubber = masker_over(&[secret]);
        let document =
            r#"{"rows": 2, "note": "wh-j-abcdefgh", "nested": {"v": ["wh-j-abcdefgh"]}}"#;
        let masked = scrubber.text(document, "");
        let parsed: serde_json::Value =
            serde_json::from_str(&masked).unwrap_or(serde_json::Value::Null);
        assert_eq!(
            parsed.get("rows").and_then(serde_json::Value::as_i64),
            Some(2),
            "numbers and layout stay: {masked}"
        );
        assert_eq!(
            parsed.get("note").and_then(serde_json::Value::as_str),
            Some("[REDACTED]")
        );
        assert_eq!(
            parsed
                .pointer("/nested/v/0")
                .and_then(serde_json::Value::as_str),
            Some("[REDACTED]")
        );
    }

    #[test]
    fn a_bare_json_document_registered_value_is_masked_as_one_string() {
        let document = r#"{"a": 1, "b": "two"}"#;
        let secret = WebhookSecret::new(document.to_owned(), "[REDACTED]".to_owned());
        let mut scrubber = masker_over(&[secret]);
        // A member name equal to the document is never the document value.
        let payload = r#"{"a": 1, "b": {"a": 1, "b": "two"}}"#;
        let masked = scrubber.text(payload, "");
        let parsed: serde_json::Value =
            serde_json::from_str(&masked).unwrap_or(serde_json::Value::Null);
        assert_eq!(
            parsed.pointer("/b").map(serde_json::Value::to_string),
            Some("\"[REDACTED]\"".to_owned()),
            "{masked}"
        );
        assert_eq!(parsed.get("a").and_then(serde_json::Value::as_i64), Some(1));
    }

    #[test]
    fn multi_line_and_crlf_registered_values_are_masked() {
        let unix_value = ["line one\n", "wh-m-abcdefgh"].concat();
        let crlf_value = ["line one\r\n", "wh-m-abcdefgh"].concat();
        let mut scrubber = masker_over(&[WebhookSecret::new(
            unix_value.clone(),
            "[REDACTED]".to_owned(),
        )]);
        assert_eq!(
            scrubber.scrub(&crlf_value),
            "[REDACTED]",
            "either kind of line end matches"
        );
        assert_eq!(scrubber.scrub(&unix_value), "[REDACTED]");
        let spaced = ["head\nline one\n", "wh-m-abcdefgh", "\ntail"].concat();
        assert_eq!(scrubber.scrub(&spaced), "head\n[REDACTED]\ntail");
    }

    #[test]
    fn encoded_media_survives_while_short_values_are_masked() {
        // PNG magic followed by filler, long enough to be a media run.
        let mut bytes = vec![0x89u8, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n'];
        bytes.extend(std::iter::repeat_n(0x41u8, 96));
        let run = b64(&bytes);
        assert!(run.chars().count() >= WEBHOOK_MIN_MEDIA_CHARS);
        let pin = WebhookSecret::new("1234567".to_owned(), "[REDACTED]".to_owned());
        let mut scrubber = masker_over(&[pin]);
        let text = ["img(data:", run.as_str(), ") pin=1234567 end"].concat();
        let masked = scrubber.scrub(&text);
        assert!(
            masked.contains(run.as_str()),
            "the encoded media is intact: {masked}"
        );
        assert!(
            masked.contains("pin=[REDACTED]"),
            "the short value outside the media is masked: {masked}"
        );
        // The same run inside a JSON string of a delivery body.
        let body = serde_json::json!({ "tool_input": { "image": run } });
        let masked_body = scrubber.mask_value(&body, "");
        assert_eq!(
            masked_body
                .pointer("/tool_input/image")
                .and_then(serde_json::Value::as_str),
            Some(run.as_str())
        );
    }

    #[test]
    fn secret_field_names_mask_opaque_values() {
        for key in ["api_key", "MYSQL_PWD", "X-Api-Key", "Cookie"] {
            assert!(webhook_names_a_secret(key), "{key} names a secret");
        }
        for key in ["greeting", "rows", "path"] {
            assert!(!webhook_names_a_secret(key), "{key} names no secret");
        }
        let secret_names = ["api_key", "MYSQL_PWD", "X-Api-Key", "Cookie"];
        let mut scrubber = masker_over(&[]);
        for key in secret_names {
            assert_eq!(scrubber.text("ordinary-looking", key), "***", "{key}");
        }
        assert_eq!(
            scrubber.text("ordinary-looking", "path"),
            "ordinary-looking"
        );
    }

    #[test]
    fn a_delivery_body_masks_tool_input_and_keeps_other_fields() {
        let secret = registered("b", "abcdefgh");
        let body = serde_json::json!({
            "event": "tool_result",
            "tool_input": {"query": "wh-b-abcdefgh"},
            "extra": {"note": "wh-b-abcdefgh"}
        })
        .to_string();
        let masked = redact_webhook_body(body.as_bytes(), &[secret]);
        let masked = masked.unwrap_or_default();
        let text = String::from_utf8(masked).unwrap_or_default();
        assert!(!text.contains("wh-b-abcdefgh"), "{text}");
        let parsed: serde_json::Value =
            serde_json::from_str(&text).unwrap_or(serde_json::Value::Null);
        assert_eq!(
            parsed.get("event").and_then(serde_json::Value::as_str),
            Some("tool_result")
        );
        assert_eq!(
            parsed
                .pointer("/tool_input/query")
                .and_then(serde_json::Value::as_str),
            Some("[REDACTED]")
        );
        assert_eq!(
            parsed
                .pointer("/extra/note")
                .and_then(serde_json::Value::as_str),
            Some("[REDACTED]")
        );
    }

    #[test]
    fn a_body_that_is_no_json_object_is_refused_rather_than_sent_unmasked() {
        assert!(redact_webhook_body(b"not json {", &[]).is_none());
        assert!(redact_webhook_body(b"[1, 2", &[]).is_none());
        assert!(redact_webhook_body(b"\"plain\"", &[]).is_none());
        assert!(redact_webhook_body(b"[]", &[]).is_none());
        assert!(redact_webhook_body(b"7", &[]).is_none());
    }

    #[test]
    fn malformed_json_strings_fail_the_document_validation() {
        assert!(!webhook_is_json_document("{\"k\":\"a\nb\"}"));
        assert!(!webhook_is_json_document(r#"{"k":"\q"}"#));
        assert!(!webhook_is_json_document(r#"{"k":"\ud800"}"#));
        assert!(!webhook_is_json_document(r#"{"k":"\udc00"}"#));
        assert!(webhook_is_json_document(r#"{"k":"\ud83d\ude00"}"#));
    }

    #[test]
    fn a_private_key_with_a_raw_json_newline_is_masked_as_plain_text() {
        let begin = concat!("-----BEGIN ", "PRIVATE KEY-----");
        let end = concat!("-----END ", "PRIVATE KEY-----");
        let body = "QUJD".repeat(8);
        let key = [begin, "\n", body.as_str(), "\n", end].concat();
        let document = format!("{{\"private_key\": \"{key}\"}}");
        assert!(!webhook_is_json_document(&document));
        let mut scrubber = masker_over(&[]);
        let masked = scrubber.text(&document, "");
        assert!(!masked.contains(&key), "{masked}");
        assert!(masked.contains("[REDACTED]"), "{masked}");
        assert!(
            redact_webhook_body(document.as_bytes(), &[]).is_none(),
            "a malformed JSON delivery must fail closed"
        );
    }

    #[test]
    fn webhook_secret_debug_never_prints_the_registered_value() {
        let secret = registered("debug", "abcdefgh");
        let rendered = format!("{secret:?}");
        assert!(!rendered.contains("wh-debug-abcdefgh"), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        let masker = masker_over(&[secret]);
        let rendered = format!("{masker:?}");
        assert!(!rendered.contains("wh-debug-abcdefgh"), "{rendered}");
        assert!(rendered.contains("WebhookSecretMasker"), "{rendered}");
    }

    #[test]
    fn huge_integers_keep_a_document_a_document() {
        let mut document = String::from("{\"n\": ");
        document.push_str(&"9".repeat(5_000));
        document.push('}');
        assert!(webhook_is_json_document(&document));
        assert!(!webhook_is_json_document("{\"n\": 1,}"));
        assert!(!webhook_is_json_document("just text"));
        assert!(webhook_is_json_document("\"a string value\""));
    }

    #[test]
    fn media_marks_round_trip_and_a_masked_value_never_breaks_a_mark() {
        let mark = char::from_u32(WEBHOOK_FIRST_MEDIA_MARK).unwrap_or('\u{fffd}');
        assert!(webhook_is_media_mark(mark));
        assert_eq!(webhook_media_mark_index(mark), Some(0));
        assert!(!webhook_is_media_mark('x'));
        assert_eq!(webhook_media_mark_index('x'), None);
        let restored = webhook_restore_media(&format!("a{mark}b"), &["RUN".to_owned()]);
        assert_eq!(restored, "aRUNb");
    }

    #[test]
    fn url_query_credentials_are_masked_for_egress() {
        let credential = ["abcd", "1234"].concat();
        for name in [
            "code",
            "api-key",
            "api_key",
            "access-token",
            "access_token",
            "client-secret",
            "client_secret",
        ] {
            let text = format!("https://example.invalid/cb?{name}={credential}&state=keep");
            let masked = webhook_redact_egress(&text);
            assert!(masked.contains(&format!("{name}=[REDACTED]")), "{masked}");
            assert!(masked.contains("state=keep"), "{masked}");
        }
    }
}
