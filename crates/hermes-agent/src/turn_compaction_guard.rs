//! In-turn compaction convergence guard: stop elective summaries that only buy re-reads.
//!
//! A turn that needs several large tool outputs visible at once (six ~8K-token
//! files in a 64K window) cannot fit them under the elective threshold. Each
//! summary drops some, the model reads them again, and that refill triggers
//! the next summary: a livelock that never answers. Headroom checks miss it
//! because every summary clears plenty of room.
//!
//! The progress test is the tool output itself. Every normalized line of tool
//! output seen this turn is fingerprinted: exact re-reads and re-reads with
//! slightly different arguments return the same lines, and the few lines that
//! do differ (offset hints, repeat-read notes) stay under the novelty share.
//! An elective compaction after a cycle whose tool output was almost all
//! already-seen content is a strike; a cycle with genuinely new output resets
//! the count, so long turns making progress are never paused. Two consecutive
//! strikes pause elective compaction for the rest of THIS turn, letting the
//! working set fill the remaining window, but only while the request plus its
//! output reserve still fits the model window: past that, elective compaction
//! runs as before, so a provider that clips instead of rejecting never answers
//! from a truncated prompt. Manual compaction never consults this guard, and
//! every user turn builds a fresh one with its loop state.

use std::borrow::Cow;
use std::collections::{HashSet, VecDeque, hash_map::DefaultHasher};
use std::hash::{BuildHasher, Hash, Hasher, RandomState};

use hermes_core::{ImageInput, Message, Role};
use serde_json::Value;

/// Consecutive non-progress elective compactions that pause elective
/// compaction for the turn.
pub const PAUSE_STRIKES: u32 = 2;
/// A cycle is progress when its unseen tool output reaches this many characters.
pub const NOVEL_MIN_CHARS: usize = 64;
/// ...and this share of all tool output the cycle produced (varied-argument
/// hints stay below it).
pub const NOVEL_MIN_FRACTION: f64 = 0.05;
/// Lines shorter than this (braces, blank-ish rows) carry no identity.
pub const MIN_LINE_CHARS: usize = 8;
/// Bounded fingerprint memory. Forgetting the oldest entries can only make
/// old content look new, which errs toward progress (never a false pause).
pub const MAX_FINGERPRINTS: usize = 32_768;

/// Replacement a masked screenshot path collapses to.
const SCREENSHOT_MASK: &str = "<screenshot>";
/// Marker word a screenshot path carries, matched case-insensitively.
const SCREENSHOT_WORD: &str = "screenshot";
/// Marker suffix of a screenshot path, matched case-insensitively.
const PNG_MARKER: &str = ".png";
/// Object keys whose values name a capture, not its content.
const SCREENSHOT_PATH_KEY: &str = "screenshot_path";
/// Object key whose string values get screenshot paths masked.
const SUMMARY_KEY: &str = "summary";
/// Wrapper prefix an untrusted tool result arrives in.
const UNTRUSTED_TOOL_RESULT_PREFIX: &str = "<untrusted_tool_result source=\"";
/// Wrapper suffix an untrusted tool result arrives in.
const UNTRUSTED_TOOL_RESULT_SUFFIX: &str = "\n</untrusted_tool_result>";
/// Spilled-output archive prefix; the archive path identifies the call.
const PERSISTED_OUTPUT_PREFIX: &str = "<persisted-output>\n";
/// Spliced-in archive path line that names where output spilled to.
const ARCHIVE_MARKER: &str = "\nFull output saved to: ";
/// Prefix of the note a repeat-read tool loop stamps onto an unchanged result.
const BYTE_IDENTICAL_NOTE_PREFIX: &str = "[hermes note: this result is byte-identical";

/// The model window and output reserve a turn's requests carry.
///
/// `context_window` of `0` means the window is unknown; the elective-skip
/// admission test then never admits a skip, because an unknown window is not
/// a fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TurnWindow {
    /// Provider model context window in tokens.
    pub context_window: usize,
    /// Output tokens the configured cap reserves inside the window.
    pub output_reserve: usize,
}

impl TurnWindow {
    /// Build the window facts one skip decision needs.
    #[must_use]
    pub const fn new(context_window: usize, output_reserve: usize) -> Self {
        Self {
            context_window,
            output_reserve,
        }
    }
}

/// Whether a request of about `request_tokens` plus the output cap fits the
/// model window. The admission test for sending without an elective
/// compaction; an unknown window is never a fit.
#[must_use]
pub fn request_fits_with_output_reserve(window: TurnWindow, request_tokens: usize) -> bool {
    if window.context_window == 0 {
        return false;
    }
    request_tokens.saturating_add(window.output_reserve) <= window.context_window
}

/// Per-turn decision owner for elective compaction convergence.
///
/// One guard lives for the whole of a single user turn: it observes every
/// tool row the turn appends and scores each committed elective compaction.
/// Manual compaction never consults it, and a fresh guard is built for every
/// user turn so a pause can never leak across a turn boundary.
#[derive(Debug)]
pub struct TurnCompactionGuard {
    /// Hashing keys for this turn's fingerprints. Fresh random keys per guard
    /// make offline crafting of tool output that collides inside the seen-set
    /// infeasible, so untrusted output cannot steer the guard.
    hasher_factory: RandomState,
    /// Fingerprint set of the normalized lines observed this turn.
    seen: HashSet<u64>,
    /// Insertion order of `seen`, oldest first, for FIFO eviction.
    seen_order: VecDeque<u64>,
    /// Maximum retained fingerprints before the oldest are forgotten.
    fingerprint_cap: usize,
    /// Unseen characters observed since the last scored compaction.
    novel_chars: usize,
    /// Total characters observed since the last scored compaction.
    total_chars: usize,
    /// Consecutive non-progress elective compactions.
    pub strikes: u32,
    /// Whether elective compaction is paused for the rest of this turn.
    pub paused: bool,
    /// Other paths' compactions this turn waited out (a request over the model
    /// window cannot be sent while something else is summarising the same
    /// chat). A turn overtaken by
    /// [`crate::compaction::decision::MAX_COMPACTION_WAITS`] holders in a row
    /// ends deferred after all.
    pub waits: u32,
}

impl TurnCompactionGuard {
    /// Build a guard with the default bounded fingerprint memory.
    #[must_use]
    pub fn new() -> Self {
        Self::with_fingerprint_cap(MAX_FINGERPRINTS)
    }

    /// Build a guard retaining at most `fingerprint_cap` line fingerprints.
    ///
    /// Forgetting the oldest entries can only make old content look new,
    /// which errs toward progress: the guard never pauses on content it
    /// forgot it had seen.
    #[must_use]
    pub fn with_fingerprint_cap(fingerprint_cap: usize) -> Self {
        Self {
            hasher_factory: RandomState::new(),
            seen: HashSet::new(),
            seen_order: VecDeque::new(),
            fingerprint_cap,
            novel_chars: 0,
            total_chars: 0,
            strikes: 0,
            paused: false,
            waits: 0,
        }
    }

    /// Record one wait for another path's compaction and return whether the
    /// turn may still wait the next one out (`waits` at or under the cap).
    pub fn note_deferral_wait(&mut self) -> bool {
        let next = self.waits.saturating_add(1);
        self.waits = next.min(crate::compaction::MAX_COMPACTION_WAITS);
        next <= crate::compaction::MAX_COMPACTION_WAITS
    }

    /// Exhaust the remaining rival-compaction wait budget for this turn after a
    /// timed-out or unreadable overflow lock wait so the turn does not wait again.
    pub fn exhaust_deferral_waits(&mut self) {
        self.waits = crate::compaction::MAX_COMPACTION_WAITS;
    }

    /// Fingerprint the tool results one round appended, deduplicating lines
    /// within each row.
    ///
    /// Transport envelopes are unwrapped, repeat-read and guardrail-refusal
    /// stubs are ignored, leading JSON is decoded, and screenshot paths are
    /// masked, so two reads of the same content under slightly different
    /// arguments fingerprint identically while genuinely new output does not.
    pub fn observe_tool_rows(&mut self, rows: &[Message]) {
        for row in rows.iter().filter(|row| row.role == Role::Tool) {
            let mut seen_in_row = HashSet::new();
            for identity in row.images.iter().filter_map(image_part_identity) {
                let fingerprint = self.hasher_factory.hash_one(&identity);
                self.observe_line_key(fingerprint, identity.chars().count(), &mut seen_in_row);
            }
            self.observe_content(&row.content, &mut seen_in_row);
        }
    }

    /// Whether this request may be sent without the elective compaction it
    /// would otherwise get: only while paused AND the request plus its output
    /// reserve fits the model window.
    #[must_use]
    pub fn admits_skip(&self, window: TurnWindow, request_tokens: usize) -> bool {
        self.paused && request_fits_with_output_reserve(window, request_tokens)
    }

    /// Number of line fingerprints currently retained. The set is bounded by
    /// the guard's fingerprint cap, so this never grows past it.
    #[must_use]
    pub fn fingerprint_count(&self) -> usize {
        self.seen.len()
    }

    /// Score the cycle a committed elective compaction ends; pause (and warn
    /// once, returning the warning) on the strike that reaches
    /// [`PAUSE_STRIKES`].
    ///
    /// Uncommitted or aborted calls, non-elective (forced overflow recovery)
    /// calls, and cycles with negligible tool output are not scored as
    /// re-read strikes; an uncommitted call leaves the cycle's observations
    /// in place for the next scoring.
    pub fn note_compaction(&mut self, elective: bool, committed: bool) -> Option<String> {
        if !elective || !committed {
            return None;
        }
        if self.total_chars < NOVEL_MIN_CHARS {
            self.novel_chars = 0;
            self.total_chars = 0;
            return None;
        }
        let progressed = self.novel_chars >= NOVEL_MIN_CHARS
            && novel_reaches_fraction(self.novel_chars, self.total_chars);
        self.novel_chars = 0;
        self.total_chars = 0;
        self.strikes = if progressed {
            0
        } else {
            self.strikes.saturating_add(1)
        };
        if self.strikes >= PAUSE_STRIKES && !self.paused {
            self.paused = true;
            return Some(pause_warning(self.strikes));
        }
        None
    }

    /// Record one fingerprinted line: count it toward the cycle totals, and
    /// count it as novel unless it was already seen this turn.
    fn observe_line_key(&mut self, key: u64, char_count: usize, seen_in_row: &mut HashSet<u64>) {
        if seen_in_row.contains(&key) {
            return;
        }
        seen_in_row.insert(key);
        self.total_chars = self.total_chars.saturating_add(char_count);
        if self.seen.contains(&key) {
            return;
        }
        self.novel_chars = self.novel_chars.saturating_add(char_count);
        self.seen.insert(key);
        self.seen_order.push_back(key);
        if self.seen.len() > self.fingerprint_cap
            && let Some(oldest) = self.seen_order.pop_front()
        {
            self.seen.remove(&oldest);
        }
    }

    /// Fingerprint the text a tool row carries: unwrap envelopes, ignore
    /// repeat-read stubs, decode leading JSON, and keep the remainder.
    fn observe_content(&mut self, content: &str, seen_in_row: &mut HashSet<u64>) {
        let text = strip_envelopes(content);
        if starts_with_byte_identical_note(&text) {
            return;
        }
        let mut remainder: &str = &text;
        if matches!(text.chars().next(), Some('{' | '['))
            && let Some((value, consumed)) = decode_json_prefix(&text)
        {
            if is_refusal_stub(&value) {
                return;
            }
            self.observe_json_leaves(&value, seen_in_row);
            remainder = text.get(consumed..).unwrap_or("");
        }
        if !starts_with_byte_identical_note(remainder) {
            self.observe_text_blob(remainder, seen_in_row);
        }
    }

    /// Yield the string leaves of a decoded JSON value the way the tool row
    /// presented them: volatile keys are skipped, string values under the
    /// summary key get screenshot paths masked, and scalars are prefixed
    /// with their key so short values still carry identity.
    fn observe_json_leaves(&mut self, value: &Value, seen_in_row: &mut HashSet<u64>) {
        match value {
            Value::String(text) => self.observe_text_blob(text, seen_in_row),
            Value::Object(map) => {
                for (key, item) in map {
                    if key == SCREENSHOT_PATH_KEY {
                        continue;
                    }
                    match item {
                        Value::String(text) => {
                            let cleaned = if key == SUMMARY_KEY {
                                mask_screenshot_paths(text)
                            } else {
                                Cow::Borrowed(text.as_str())
                            };
                            if cleaned.chars().count() < MIN_LINE_CHARS {
                                let leaf = format!("{key}: {cleaned}");
                                self.observe_text_blob(&leaf, seen_in_row);
                            } else {
                                self.observe_text_blob(&cleaned, seen_in_row);
                            }
                        }
                        Value::Number(number) => {
                            let leaf = format!("{key}: {number}");
                            self.observe_text_blob(&leaf, seen_in_row);
                        }
                        Value::Bool(flag) => {
                            let leaf = format!("{key}: {flag}");
                            self.observe_text_blob(&leaf, seen_in_row);
                        }
                        nested => self.observe_json_leaves(nested, seen_in_row),
                    }
                }
            }
            Value::Array(items) => {
                for item in items {
                    self.observe_json_leaves(item, seen_in_row);
                }
            }
            _ => {}
        }
    }

    /// Split one text blob into lines and fingerprint each normalized line.
    fn observe_text_blob(&mut self, blob: &str, seen_in_row: &mut HashSet<u64>) {
        for_each_python_line(blob, |raw_line| {
            self.observe_normalized_line(raw_line, seen_in_row);
        });
    }

    /// Normalize one raw line (collapse whitespace runs into single spaces)
    /// and fingerprint it when it is long enough to carry identity.
    fn observe_normalized_line(&mut self, raw_line: &str, seen_in_row: &mut HashSet<u64>) {
        let mut hasher = self.hasher_factory.build_hasher();
        let mut char_count = 0_usize;
        let mut words_started = false;
        for word in raw_line
            .split(is_python_space)
            .filter(|word| !word.is_empty())
        {
            if words_started {
                hasher.write_u8(b' ');
                char_count = char_count.saturating_add(1);
            }
            words_started = true;
            hasher.write(word.as_bytes());
            char_count = char_count.saturating_add(word.chars().count());
        }
        if char_count < MIN_LINE_CHARS {
            return;
        }
        // The terminator mirrors hashing the joined string: UTF-8 never
        // contains the 0xff byte and the single-space separators cannot occur
        // inside a word, so different word sequences cannot collide.
        hasher.write_u8(0xff);
        self.observe_line_key(hasher.finish(), char_count, seen_in_row);
    }
}

impl Default for TurnCompactionGuard {
    fn default() -> Self {
        Self::new()
    }
}

/// The pause warning, emitted exactly once per turn.
fn pause_warning(strikes: u32) -> String {
    format!(
        "⚠ Automatic summaries keep dropping content that this turn then re-reads ({strikes} in a \
         row with no new tool output). Pausing automatic summaries for the rest of this turn so \
         the working set can fit; overflow recovery and /compress still work."
    )
}

/// Python upstream compares `novel >= total * 0.05` in binary floating
/// point; mirroring the exact comparison keeps borderline cycles on the same
/// side of the threshold.
#[allow(clippy::cast_precision_loss)]
fn novel_reaches_fraction(novel_chars: usize, total_chars: usize) -> bool {
    (novel_chars as f64) >= (total_chars as f64) * NOVEL_MIN_FRACTION
}

/// Stable identity of one image part: the payload bytes it carries, hashed
/// into a 12-byte digest. The encoded payload identifies the capture, not a
/// path on disk.
///
/// The digest is 24 hex characters behind a 10-character prefix, matching
/// the 12-byte width of the pinned contract's image digest, so two repeated
/// image identities carry 68 characters and score as re-read tool output
/// even when nothing else was observed in the cycle.
fn image_part_identity(image: &ImageInput) -> Option<String> {
    if image.data_base64.is_empty() {
        return None;
    }
    // Two domain-separated passes extend the digest to 96 bits without a
    // hashing dependency: the leading tag makes the two hashers independent
    // functions of the same input.
    let mut first = DefaultHasher::new();
    first.write_u8(0);
    image.media_type.hash(&mut first);
    image.data_base64.hash(&mut first);
    let mut second = DefaultHasher::new();
    second.write_u8(1);
    image.media_type.hash(&mut second);
    image.data_base64.hash(&mut second);
    let digest = first.finish();
    // The shifted tail stays below 2^32, so the fixed-width formatting keeps
    // the digest at exactly 24 hexadecimal characters.
    let digest_tail = second.finish() >> 32;
    Some(format!("image_url:{digest:016x}{digest_tail:08x}"))
}

/// Unwrap the transport envelopes a tool row may carry: an untrusted-tool
/// result wrapper, and a spilled-output archive header whose path identifies
/// the call, not the output.
fn strip_envelopes(text: &str) -> Cow<'_, str> {
    let mut current = text;
    if current.starts_with(UNTRUSTED_TOOL_RESULT_PREFIX)
        && let Some((_, payload)) = current.split_once("\n\n")
    {
        current = payload
            .strip_suffix(UNTRUSTED_TOOL_RESULT_SUFFIX)
            .unwrap_or(payload);
    }
    if current.starts_with(PERSISTED_OUTPUT_PREFIX)
        && let Some((header, rest)) = current.split_once(ARCHIVE_MARKER)
    {
        let tail = rest.split_once('\n').map_or("", |(_, tail)| tail);
        let mut unwrapped = String::with_capacity(header.len() + 1 + tail.len());
        unwrapped.push_str(header);
        unwrapped.push('\n');
        unwrapped.push_str(tail);
        return Cow::Owned(unwrapped);
    }
    Cow::Borrowed(current)
}

/// Parse one JSON value from the start of `text`, returning it with the byte
/// offset where parsing stopped; `None` when the text does not begin with a
/// valid value. Trailing data after the value is left to the remainder.
fn decode_json_prefix(text: &str) -> Option<(Value, usize)> {
    let mut stream = serde_json::Deserializer::from_str(text).into_iter::<Value>();
    let value = stream.next()?.ok()?;
    Some((value, stream.byte_offset()))
}

/// Guardrail-refusal and dedup-stub tool outputs carry no content of their
/// own; observing them must not look like progress.
fn is_refusal_stub(value: &Value) -> bool {
    let Value::Object(map) = value else {
        return false;
    };
    if map.get("guardrail_refusal") == Some(&Value::Bool(true)) {
        return true;
    }
    map.get("dedup") == Some(&Value::Bool(true))
        && map.get("content_returned") == Some(&Value::Bool(false))
}

/// Whether `text` begins (after leading whitespace) with the repeat-read
/// note prefix, ignoring ASCII case. Byte comparison is exact here: no
/// Unicode scalar lowercases into any character of the prefix.
fn starts_with_byte_identical_note(text: &str) -> bool {
    let trimmed = text.trim_start_matches(is_python_space);
    let prefix = BYTE_IDENTICAL_NOTE_PREFIX.as_bytes();
    trimmed.len() >= prefix.len() && trimmed.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix)
}

/// Python `str.splitlines` boundaries: vertical tab, form feed, the C0
/// separators U+001C..U+001E, NEL, and the Unicode line and paragraph
/// separators each end a line, and `\r\n` counts as one boundary.
fn is_python_line_boundary(c: char) -> bool {
    matches!(
        c,
        '\n' | '\r'
            | '\u{b}'
            | '\u{c}'
            | '\u{1c}'
            | '\u{1d}'
            | '\u{1e}'
            | '\u{85}'
            | '\u{2028}'
            | '\u{2029}'
    )
}

/// Split `text` the way Python `str.splitlines` does and emit each line.
fn for_each_python_line<F>(text: &str, emit: F)
where
    F: FnMut(&str),
{
    let mut emit = emit;
    let mut start = 0_usize;
    let mut chars = text.char_indices().peekable();
    while let Some((index, current)) = chars.next() {
        if !is_python_line_boundary(current) {
            continue;
        }
        let mut boundary_len = current.len_utf8();
        if current == '\r' && chars.peek().is_some_and(|&(_, next)| next == '\n') {
            chars.next();
            boundary_len += '\n'.len_utf8();
        }
        emit(&text[start..index]);
        start = index + boundary_len;
    }
    emit(&text[start..]);
}

/// Python's `str.isspace` (and therefore its regex `\s` for string patterns)
/// accepts the four C0 separators U+001C..U+001F in addition to Unicode
/// White_Space, which `char::is_whitespace` implements.
fn is_python_space(c: char) -> bool {
    matches!(c, '\u{1c}'..='\u{1f}') || c.is_whitespace()
}

/// Path tokens end at whitespace or quotes; a token never contains one.
fn is_path_token_separator(c: char) -> bool {
    is_python_space(c) || c == '"' || c == '\''
}

/// Replace each path token naming a `*screenshot*.png` with
/// `<screenshot>`: the generated path identifies the capture, not its
/// content.
///
/// Tokens are scanned once (splitting on whitespace and quotes) so a long
/// unspaced summary cannot trigger quadratic backtracking; the scan stays
/// linear in the input length.
#[must_use]
pub fn mask_screenshot_paths(text: &str) -> Cow<'_, str> {
    if find_case_insensitive(text, SCREENSHOT_WORD, 0).is_none() {
        return Cow::Borrowed(text);
    }
    let mut masked = String::with_capacity(text.len());
    let mut rest = text;
    while !rest.is_empty() {
        let token_end = rest.find(is_path_token_separator).unwrap_or(rest.len());
        masked.push_str(&mask_screenshot_token(&rest[..token_end]));
        rest = &rest[token_end..];
        let separator_end = rest
            .find(|c: char| !is_path_token_separator(c))
            .unwrap_or(rest.len());
        masked.push_str(&rest[..separator_end]);
        rest = &rest[separator_end..];
    }
    Cow::Owned(masked)
}

/// Mask one path token: when it names a `*screenshot*.png`, everything
/// through the last `.png` becomes the mask, keeping any query suffix.
fn mask_screenshot_token(token: &str) -> Cow<'_, str> {
    let Some((_, word_end)) = find_case_insensitive(token, SCREENSHOT_WORD, 0) else {
        return Cow::Borrowed(token);
    };
    let mut cut = None;
    let mut search_from = word_end;
    while let Some((_, match_end)) = find_case_insensitive(token, PNG_MARKER, search_from) {
        cut = Some(match_end);
        search_from = match_end;
    }
    let Some(cut) = cut else {
        return Cow::Borrowed(token);
    };
    let mut masked = String::with_capacity(SCREENSHOT_MASK.len() + token.len() - cut);
    masked.push_str(SCREENSHOT_MASK);
    masked.push_str(token.get(cut..).unwrap_or(""));
    Cow::Owned(masked)
}

/// Find the first occurrence of `needle` in `text` at or after `from`,
/// returning where the match starts and ends. The comparison simple-case
/// folds each character; `from` must be a character boundary.
fn find_case_insensitive(text: &str, needle: &str, from: usize) -> Option<(usize, usize)> {
    let tail = text.get(from..)?;
    for (offset, _) in tail.char_indices() {
        if let Some(match_len) = case_insensitive_match_len(&tail[offset..], needle) {
            return Some((from + offset, from + offset + match_len));
        }
    }
    None
}

/// Byte length of the case-insensitive `needle` match at the start of
/// `haystack`, or `None` when it does not match there.
fn case_insensitive_match_len(haystack: &str, needle: &str) -> Option<usize> {
    let mut consumed = 0_usize;
    let mut haystack_chars = haystack.chars();
    for needle_char in needle.chars() {
        let haystack_char = haystack_chars.next()?;
        if fold_for_case_insensitive_match(haystack_char)
            != fold_for_case_insensitive_match(needle_char)
        {
            return None;
        }
        consumed += haystack_char.len_utf8();
    }
    Some(consumed)
}

/// Simple-case-fold one character for case-insensitive matching, covering
/// every fold class that contains an ASCII letter: ASCII letters lowercase,
/// long s (U+017F) folds to `s`, Kelvin sign (U+212A) to `k`, and dotted and
/// dotless i (U+0130, U+0131) to `i`. Every other scalar folds to itself.
fn fold_for_case_insensitive_match(c: char) -> char {
    match c {
        '\u{17f}' => 's',
        '\u{212a}' => 'k',
        '\u{130}' | '\u{131}' => 'i',
        _ => c.to_ascii_lowercase(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chat_that_fits_after_a_large_paste_is_sendable() {
        let window = TurnWindow::new(128_000, 2_000);
        let overflowing_request = 132_000;
        assert!(!request_fits_with_output_reserve(
            window,
            overflowing_request
        ));

        let recovered_chat = 120_000;
        assert!(request_fits_with_output_reserve(window, recovered_chat));
        assert!(request_fits_with_output_reserve(window, 126_000));
        assert!(!request_fits_with_output_reserve(window, 126_001));
        assert!(!request_fits_with_output_reserve(
            TurnWindow::new(0, 2_000),
            recovered_chat
        ));
        assert!(!request_fits_with_output_reserve(
            TurnWindow::new(128_000, usize::MAX),
            1
        ));
    }

    #[test]
    fn deferral_waits_stop_at_the_cap() {
        let mut guard = TurnCompactionGuard::new();
        assert_eq!(guard.waits, 0);
        for waited in 1..=crate::compaction::MAX_COMPACTION_WAITS {
            assert!(guard.note_deferral_wait(), "wait {waited} is still allowed");
            assert_eq!(guard.waits, waited);
        }
        assert!(
            !guard.note_deferral_wait(),
            "a turn overtaken by this many holders in a row ends deferred after all"
        );
        assert_eq!(guard.waits, crate::compaction::MAX_COMPACTION_WAITS);
    }
}
