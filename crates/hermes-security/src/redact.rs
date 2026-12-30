//! Secret redaction for model-visible text, log scrubbing, and digest helpers.
//!
//! [`Redactor`] collects bearer and Basic authorization tokens, known secret
//! *values* held in a profile-scoped [`hermes_core::SecretScope`], and well-known
//! credential *shapes* against the original input, then replaces their merged spans.
//! Generic `password =`-style assignments are bounded separately so leaked material
//! never reaches transcripts or logs.

use std::borrow::Cow;
use std::io::Write;
use std::path::Path;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};

use hermes_core::SecretScope;
use hmac::{Hmac, Mac};
use regex::{Regex, RegexSet};
use sha2::{Digest, Sha256};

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
