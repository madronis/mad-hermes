//! Scope-aware detection of JavaScript that unpacks base64 data and runs it.
//!
//! A loader can hide its payload as a base64 string and execute the decoded
//! result through `eval`, a `vm` context method, `new Function`, a `Script`
//! constructor, or `_compile`. The detection covers both a direct expression
//! and a variable assigned in the same or an enclosing lexical block. Braces
//! inside strings, comments, template literal text, and regular-expression
//! literals do not change the scope, while the code of a template `${ ... }`
//! interpolation stays visible to the scanner.

#![forbid(unsafe_code)]

use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::LazyLock;

use regex::Regex;

/// Stable rule identifier emitted for packed base64 code.
pub const PACKED_CODE_RULE: &str = "packed_code_exec";

/// Stable category emitted for packed base64 code.
pub const PACKED_CODE_CATEGORY: &str = "obfuscation";

/// Severity assigned to a packed base64 code finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SecurityFindingSeverity {
    /// High severity: the scanner cannot read the code that will run.
    High,
}

/// One source line where packed base64 data is executed as code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedCodeFinding {
    /// One-based source line containing the executing call.
    pub line: usize,
    /// Stable rule identifier, always [`PACKED_CODE_RULE`].
    pub rule: &'static str,
    /// Severity of the finding.
    pub severity: SecurityFindingSeverity,
    /// Stable category, always [`PACKED_CODE_CATEGORY`].
    pub category: &'static str,
    /// Whitespace-trimmed source line, capped at 120 characters.
    pub snippet: String,
}

const JS_SUFFIXES: &[&str] = &["js", "mjs", "cjs", "jsx", "ts", "mts", "cts", "tsx", ""];

const JS_RUN: &str = concat!(
    r"(?:\brunIn(?:This|New)?Context\b",
    r"|\bnew\s+(?:[\w$]+\s*\.\s*)?Script\b",
    r"|\bnew\s+Function\b",
    r"|\beval\b",
    r"|\._compile)",
    r"\s*\(\s*",
);

const JS_UNPACK: &str = concat!(
    r"(?:(?:[\w$]+\s*\.\s*)?",
    r"(?:inflate|inflateRaw|gunzip|unzip|brotliDecompress)Sync\s*\(\s*)?",
    r#"(?:Buffer\s*\.\s*from\s*\([^()]*['"]base64['"]"#,
    r"|(?:[\w$]+\s*\.\s*)?atob\s*\()",
);

static RUNS_UNPACKED: LazyLock<Result<Regex, regex::Error>> =
    LazyLock::new(|| Regex::new(&format!("{JS_RUN}{JS_UNPACK}")));

static UNPACKED_ASSIGNMENTS: LazyLock<Result<Regex, regex::Error>> =
    LazyLock::new(|| Regex::new(&format!(r"(?P<unpacked>[\w$]{{3,}})\s*=\s*{JS_UNPACK}")));

static RUNS_NAME: LazyLock<Result<Regex, regex::Error>> = LazyLock::new(|| {
    Regex::new(&format!(
        r"{JS_RUN}(?P<run>[\w$]{{3,}})\s*(?:[,)]|\.toString\b)"
    ))
});

const SNIPPET_MAX_CHARS: usize = 120;

/// Scan JavaScript source for a base64 payload that is unpacked and executed.
///
/// Only `.js`, `.mjs`, `.cjs`, `.jsx`, `.ts`, `.mts`, `.cts`, `.tsx`, and
/// extensionless paths are eligible, with suffix matching ignoring ASCII case.
/// Findings are returned once per source line in ascending line order.
#[must_use]
pub fn scan_packed_code(rel_path: &str, content: &str) -> Vec<PackedCodeFinding> {
    if !is_javascript_path(rel_path) {
        return Vec::new();
    }
    let Ok(runs_unpacked) = &*RUNS_UNPACKED else {
        return Vec::new();
    };
    let Ok(unpacked_assignments) = &*UNPACKED_ASSIGNMENTS else {
        return Vec::new();
    };
    let Ok(runs_name) = &*RUNS_NAME else {
        return Vec::new();
    };

    let masked = masked_javascript(content);
    let mut hits = direct_hits(&masked, runs_unpacked);
    hits.extend(scope_hits(&masked, unpacked_assignments, runs_name));

    if hits.is_empty() {
        return Vec::new();
    }
    let starts = line_starts(content);
    hits.into_iter()
        .map(|offset| {
            let line_index = line_index_for_offset(&starts, offset);
            PackedCodeFinding {
                line: line_index.saturating_add(1),
                rule: PACKED_CODE_RULE,
                severity: SecurityFindingSeverity::High,
                category: PACKED_CODE_CATEGORY,
                snippet: line_snippet(content, &starts, line_index),
            }
        })
        .collect()
}

fn direct_hits(masked: &str, runs_unpacked: &Regex) -> BTreeSet<usize> {
    runs_unpacked
        .find_iter(masked)
        .filter(|matched| run_is_allowed(masked, matched.start(), matched.as_str()))
        .map(|matched| matched.start())
        .collect()
}

fn scope_hits(masked: &str, unpacked_assignments: &Regex, runs_name: &Regex) -> BTreeSet<usize> {
    let mut events = Vec::new();
    for (offset, byte) in masked.bytes().enumerate() {
        match byte {
            b'{' => events.push(ScopeEvent::Open(offset)),
            b'}' => events.push(ScopeEvent::Close(offset)),
            _ => {}
        }
    }
    for captures in unpacked_assignments.captures_iter(masked) {
        let Some(name) = captures.name("unpacked") else {
            continue;
        };
        if assignment_is_allowed(masked, name.start()) {
            events.push(ScopeEvent::Assigned(name.start(), name.as_str()));
        }
    }
    for captures in runs_name.captures_iter(masked) {
        let Some(name) = captures.name("run") else {
            continue;
        };
        let Some(whole) = captures.get(0) else {
            continue;
        };
        if run_is_allowed(masked, whole.start(), whole.as_str()) {
            events.push(ScopeEvent::Ran(whole.start(), name.as_str()));
        }
    }
    events.sort_by_key(ScopeEvent::offset);

    let mut hits = BTreeSet::new();
    let mut blocks: Vec<Vec<&str>> = vec![Vec::new()];
    let mut live: HashMap<&str, usize> = HashMap::new();
    for event in events {
        match event {
            ScopeEvent::Open(_) => blocks.push(Vec::new()),
            ScopeEvent::Close(_) => {
                for name in blocks.pop().unwrap_or_default() {
                    let remaining = live.get(name).copied().unwrap_or(0).saturating_sub(1);
                    if remaining == 0 {
                        live.remove(name);
                    } else {
                        live.insert(name, remaining);
                    }
                }
                if blocks.is_empty() {
                    blocks.push(Vec::new());
                }
            }
            ScopeEvent::Assigned(_, name) => {
                if let Some(block) = blocks.last_mut() {
                    block.push(name);
                }
                let count = live.entry(name).or_insert(0);
                *count = (*count).saturating_add(1);
            }
            ScopeEvent::Ran(offset, name) => {
                if live.get(name).is_some_and(|count| *count > 0) {
                    hits.insert(offset);
                }
            }
        }
    }
    hits
}

fn is_javascript_path(rel_path: &str) -> bool {
    let extension = Path::new(rel_path)
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or("");
    JS_SUFFIXES
        .iter()
        .any(|suffix| extension.eq_ignore_ascii_case(suffix))
}

#[derive(Clone, Copy)]
enum ScopeEvent<'a> {
    Open(usize),
    Close(usize),
    Assigned(usize, &'a str),
    Ran(usize, &'a str),
}

impl ScopeEvent<'_> {
    const fn offset(&self) -> usize {
        match *self {
            Self::Open(offset)
            | Self::Close(offset)
            | Self::Assigned(offset, _)
            | Self::Ran(offset, _) => offset,
        }
    }
}

fn assignment_is_allowed(masked: &str, start: usize) -> bool {
    !has_identifier_prefix(masked, start) && !follows_property_access(masked, start)
}

fn run_is_allowed(masked: &str, start: usize, matched: &str) -> bool {
    if !matched.starts_with("eval") {
        return true;
    }
    let quoted = masked
        .get(..start)
        .and_then(|prefix| prefix.chars().next_back())
        .is_some_and(|ch| matches!(ch, '"' | '\'' | '`'));
    !quoted && !has_identifier_prefix(masked, start) && !follows_property_access(masked, start)
}

fn has_identifier_prefix(masked: &str, start: usize) -> bool {
    masked
        .get(..start)
        .and_then(|prefix| prefix.chars().next_back())
        .is_some_and(is_identifier_character)
}

fn follows_property_access(masked: &str, start: usize) -> bool {
    let Some(prefix) = masked.get(..start) else {
        return false;
    };
    let mut chars = prefix.chars().rev();
    match chars.next() {
        Some('.') => true,
        Some(ch) if ch.is_whitespace() => chars.find(|ch| !ch.is_whitespace()) == Some('.'),
        _ => false,
    }
}

fn is_identifier_character(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_' || ch == '$'
}

/// Replace comments, non-base64 string literals, template literal text, and
/// regular-expression literals with spaces while preserving newlines and every
/// byte offset. Code inside a template `${ ... }` interpolation stays visible
/// together with the braces that delimit it. A string literal equal to
/// `base64` stays visible so the unpack pattern can see the encoding argument.
fn masked_javascript(source: &str) -> String {
    Masker::new(source.as_bytes()).run()
}

/// Keywords after which a `/` starts a regular expression instead of a division.
const REGEX_PREFIX_KEYWORDS: &[&str] = &[
    "await", "case", "delete", "do", "else", "in", "new", "of", "return", "throw", "typeof",
    "void", "yield",
];

/// Keywords whose parenthesized header can be followed by a statement.
const CONTROL_HEADER_KEYWORDS: &[&str] = &["if", "while", "for", "with"];

/// One lexical state of a template literal on the masking stack.
#[derive(Clone, Copy)]
enum MaskState {
    /// Static text between backticks, including the opening backtick.
    Text,
    /// Expression inside `${ ... }`; `braces` counts braces opened there.
    Interpolation { braces: usize },
}

impl MaskState {
    /// Brace depth of an interpolation expression, or `None` in static text.
    const fn interpolation_depth(self) -> Option<usize> {
        match self {
            Self::Text => None,
            Self::Interpolation { braces } => Some(braces),
        }
    }
}

/// Cursor-driven JavaScript masker: iterative, input-bounded stacks, panic free.
struct Masker<'a> {
    bytes: &'a [u8],
    masked: Vec<u8>,
    templates: Vec<MaskState>,
    paren_is_control: Vec<bool>,
    cursor: usize,
    regex_allowed: bool,
    last_word_is_control_header: bool,
    after_dot: bool,
    no_regex_until: usize,
    no_class_close_until: usize,
}

impl<'a> Masker<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            masked: bytes.to_vec(),
            templates: Vec::new(),
            paren_is_control: Vec::new(),
            cursor: 0,
            regex_allowed: true,
            last_word_is_control_header: false,
            after_dot: false,
            no_regex_until: 0,
            no_class_close_until: 0,
        }
    }

    fn run(mut self) -> String {
        while self.cursor < self.bytes.len() {
            if matches!(self.templates.last(), Some(MaskState::Text)) {
                self.mask_template_text();
            } else {
                self.mask_code();
            }
        }
        String::from_utf8_lossy(&self.masked).into_owned()
    }

    fn byte_at(&self, offset: usize) -> Option<u8> {
        self.bytes.get(offset).copied()
    }

    fn advance(&mut self, count: usize) {
        self.cursor = self.cursor.saturating_add(count).min(self.bytes.len());
    }

    fn mask(&mut self, start: usize, end: usize) {
        mask_range(&mut self.masked, start, end);
    }

    /// Mask a literal that starts at the cursor and ends at `end`.
    fn mask_literal(&mut self, end: usize) {
        let start = self.cursor;
        self.mask(start, end);
        self.cursor = end.max(start.saturating_add(1));
        self.regex_allowed = false;
        self.last_word_is_control_header = false;
        self.after_dot = false;
    }

    /// Step through ordinary code, or through a `${ ... }` expression.
    fn mask_code(&mut self) {
        let current = self.byte_at(self.cursor);
        let next = self.byte_at(self.cursor.saturating_add(1));
        if current == Some(b'/') && next == Some(b'/') {
            self.mask_line_comment();
            return;
        }
        if current == Some(b'/') && next == Some(b'*') {
            self.mask_block_comment();
            return;
        }
        if current == Some(b'/')
            && self.regex_allowed
            && let Some(end) = self.regex_literal_end()
        {
            self.mask_literal(end);
            return;
        }
        match current {
            Some(quote @ (b'\'' | b'"')) => self.mask_quoted(quote),
            Some(b'`') => self.open_template(),
            Some(b'{') => self.open_brace(),
            Some(b'}') => self.close_brace(),
            Some(b'(') => self.open_paren(),
            Some(b')') => self.close_paren(),
            Some(byte) if is_word_byte(byte) => self.advance_word(),
            Some(byte) if byte.is_ascii_whitespace() => self.advance(1),
            Some(_) => {
                // Punctuation other than `]` can precede a regex.
                self.last_word_is_control_header = false;
                self.after_dot = current == Some(b'.');
                self.regex_allowed = current != Some(b']');
                self.advance(1);
            }
            None => {
                self.after_dot = false;
                self.advance(1);
            }
        }
    }

    /// Mask a `'...'` or `"..."` string, keeping a `base64` argument visible.
    fn mask_quoted(&mut self, quote: u8) {
        self.last_word_is_control_header = false;
        self.after_dot = false;
        let start = self.cursor;
        let end = quoted_literal_end(self.bytes, start, quote);
        let inner_start = start.saturating_add(1);
        let inner_end = end.saturating_sub(1);
        let closed = end > inner_start && self.byte_at(inner_end) == Some(quote);
        let keeps_base64 =
            closed && self.bytes.get(inner_start..inner_end) == Some(b"base64".as_slice());
        if !keeps_base64 {
            self.mask(start, end);
        }
        self.cursor = end.max(start.saturating_add(1));
        self.regex_allowed = false;
    }

    /// Enter a template literal: mask the backtick and read static text next.
    fn open_template(&mut self) {
        self.last_word_is_control_header = false;
        self.after_dot = false;
        let start = self.cursor;
        self.mask(start, start.saturating_add(1));
        self.cursor = start.saturating_add(1);
        self.templates.push(MaskState::Text);
        self.regex_allowed = false;
    }

    /// Mask static template text up to the next `${` or the closing backtick.
    fn mask_template_text(&mut self) {
        self.after_dot = false;
        let start = self.cursor;
        let mut end = start;
        while let Some(byte) = self.byte_at(end) {
            if byte == b'\\' {
                end = end.saturating_add(2).min(self.bytes.len());
                continue;
            }
            let interpolation = byte == b'$' && self.byte_at(end.saturating_add(1)) == Some(b'{');
            if byte == b'`' || interpolation {
                break;
            }
            end = end.saturating_add(1);
        }
        self.mask(start, end);
        match self.byte_at(end) {
            Some(b'`') => {
                self.mask(end, end.saturating_add(1));
                self.cursor = end.saturating_add(1);
                self.templates.pop();
                self.regex_allowed = false;
            }
            Some(_) => {
                // `${` stays visible so its brace balances against the closing
                // one and the expression between them is scanned as code.
                self.cursor = end.saturating_add(2);
                self.templates.push(MaskState::Interpolation { braces: 0 });
                self.regex_allowed = true;
            }
            None => self.cursor = end,
        }
    }

    /// Advance over one identifier or number and update the regex position.
    fn advance_word(&mut self) {
        let start = self.cursor;
        let mut end = start;
        while let Some(byte) = self.byte_at(end) {
            if !is_word_byte(byte) {
                break;
            }
            end = end.saturating_add(1);
        }
        let word = self
            .bytes
            .get(start..end)
            .and_then(|word| std::str::from_utf8(word).ok());
        // `obj.if(x)` and `obj.return` are property accesses: only words in
        // keyword position may open a control header or precede a regex.
        let keyword_position = !self.after_dot;
        self.regex_allowed = keyword_position && word.is_some_and(is_regex_prefix_keyword);
        self.last_word_is_control_header =
            keyword_position && word.is_some_and(is_control_header_keyword);
        self.after_dot = false;
        self.cursor = end.max(start.saturating_add(1));
    }

    /// Open a grouping or control-header parenthesis.
    fn open_paren(&mut self) {
        self.paren_is_control.push(self.last_word_is_control_header);
        self.last_word_is_control_header = false;
        self.after_dot = false;
        self.regex_allowed = true;
        self.advance(1);
    }

    /// Close a parenthesis and allow a statement regex after a control header.
    fn close_paren(&mut self) {
        self.last_word_is_control_header = false;
        self.after_dot = false;
        self.regex_allowed = matches!(self.paren_is_control.pop(), Some(true));
        self.advance(1);
    }

    /// Record a `{` so an object literal stays inside the interpolation.
    fn open_brace(&mut self) {
        self.last_word_is_control_header = false;
        self.after_dot = false;
        if let Some(MaskState::Interpolation { braces }) = self.templates.last_mut() {
            *braces = braces.saturating_add(1);
        }
        self.regex_allowed = true;
        self.advance(1);
    }

    /// Close a `${ ... }` interpolation, or leave an ordinary scope brace.
    fn close_brace(&mut self) {
        self.last_word_is_control_header = false;
        self.after_dot = false;
        let depth = self
            .templates
            .last()
            .copied()
            .and_then(MaskState::interpolation_depth);
        match depth {
            Some(0) => {
                self.templates.pop();
            }
            Some(braces) => {
                if let Some(top) = self.templates.last_mut() {
                    *top = MaskState::Interpolation {
                        braces: braces.saturating_sub(1),
                    };
                }
            }
            None => {}
        }
        self.regex_allowed = false;
        self.advance(1);
    }

    fn mask_line_comment(&mut self) {
        let start = self.cursor;
        let end = self
            .bytes
            .get(start.saturating_add(2)..)
            .and_then(|tail| tail.iter().position(|byte| *byte == b'\n'))
            .map_or(self.bytes.len(), |relative| {
                start.saturating_add(2).saturating_add(relative)
            });
        self.mask(start, end);
        self.cursor = end.max(start.saturating_add(1));
    }

    fn mask_block_comment(&mut self) {
        let start = self.cursor;
        let end = self
            .bytes
            .get(start.saturating_add(2)..)
            .and_then(|tail| tail.windows(2).position(|window| window == b"*/"))
            .map_or(self.bytes.len(), |relative| {
                start
                    .saturating_add(2)
                    .saturating_add(relative)
                    .saturating_add(2)
            });
        self.mask(start, end);
        self.cursor = end.max(start.saturating_add(1));
    }

    /// End offset of the regex literal starting at the cursor, if it has one on
    /// the current line. An unterminated candidate is left as ordinary code.
    fn regex_literal_end(&mut self) -> Option<usize> {
        if self.cursor < self.no_regex_until {
            return None;
        }
        let mut cursor = self.cursor.checked_add(1)?;
        let mut in_class = false;
        let mut saw_slash_in_class = false;
        while let Some(byte) = self.byte_at(cursor) {
            match byte {
                b'\\' => {
                    let escaped = self.byte_at(cursor.checked_add(1)?)?;
                    if matches!(escaped, b'\n' | b'\r') {
                        self.record_unterminated_regex(
                            cursor.saturating_add(1),
                            in_class,
                            saw_slash_in_class,
                        );
                        return None;
                    }
                    if in_class && escaped == b'/' {
                        saw_slash_in_class = true;
                    }
                    cursor = cursor.checked_add(2)?;
                }
                b'\n' | b'\r' => {
                    self.record_unterminated_regex(cursor, in_class, saw_slash_in_class);
                    return None;
                }
                b'[' if !in_class => {
                    if cursor < self.no_class_close_until {
                        return None;
                    }
                    in_class = true;
                    cursor = cursor.checked_add(1)?;
                }
                b']' if in_class => {
                    in_class = false;
                    cursor = cursor.checked_add(1)?;
                }
                b'/' if !in_class => return self.regex_flags_end(cursor.checked_add(1)?),
                b'/' => {
                    saw_slash_in_class = true;
                    cursor = cursor.checked_add(1)?;
                }
                _ => cursor = cursor.checked_add(1)?,
            }
        }
        self.record_unterminated_regex(self.bytes.len(), in_class, saw_slash_in_class);
        None
    }

    /// Remember that no regex or character-class close remains before this line end.
    fn record_unterminated_regex(
        &mut self,
        line_end: usize,
        in_class: bool,
        saw_slash_in_class: bool,
    ) {
        if in_class {
            self.no_class_close_until = self.no_class_close_until.max(line_end);
        } else if !saw_slash_in_class {
            self.no_regex_until = self.no_regex_until.max(line_end);
        }
    }

    /// Skip `[dgimsuvy]*` flags and require a token boundary after them.
    fn regex_flags_end(&self, start: usize) -> Option<usize> {
        let mut cursor = start;
        while let Some(byte) = self.byte_at(cursor) {
            if !matches!(byte, b'd' | b'g' | b'i' | b'm' | b's' | b'u' | b'v' | b'y') {
                break;
            }
            cursor = cursor.checked_add(1)?;
        }
        match self.byte_at(cursor) {
            Some(byte) if is_word_byte(byte) => None,
            None | Some(_) => Some(cursor),
        }
    }
}

fn is_word_byte(byte: u8) -> bool {
    !byte.is_ascii() || byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'$')
}

fn is_regex_prefix_keyword(word: &str) -> bool {
    REGEX_PREFIX_KEYWORDS.contains(&word)
}

fn is_control_header_keyword(word: &str) -> bool {
    CONTROL_HEADER_KEYWORDS.contains(&word)
}

/// Offset just past the `'...'` or `"..."` literal starting at `start`.
///
/// Escapes are skipped, and an unterminated literal stops at the end of its line.
fn quoted_literal_end(bytes: &[u8], start: usize, quote: u8) -> usize {
    let mut cursor = start.saturating_add(1);
    while let Some(byte) = bytes.get(cursor).copied() {
        if byte == b'\\' {
            cursor = cursor.saturating_add(2).min(bytes.len());
            continue;
        }
        cursor = cursor.saturating_add(1);
        if byte == quote || byte == b'\n' {
            break;
        }
    }
    cursor.min(bytes.len())
}

fn mask_range(bytes: &mut [u8], start: usize, end: usize) {
    let Some(range) = bytes.get_mut(start..end) else {
        return;
    };
    for byte in range {
        if !matches!(*byte, b'\n' | b'\r') {
            *byte = b' ';
        }
    }
}

fn line_starts(content: &str) -> Vec<usize> {
    let mut starts = vec![0];
    for (offset, _) in content.match_indices('\n') {
        starts.push(offset.saturating_add(1));
    }
    starts
}

fn line_index_for_offset(starts: &[usize], offset: usize) -> usize {
    starts
        .partition_point(|start| *start <= offset)
        .saturating_sub(1)
}

fn line_snippet(content: &str, starts: &[usize], line_index: usize) -> String {
    let Some(start) = starts.get(line_index).copied() else {
        return String::new();
    };
    let end = content
        .get(start..)
        .and_then(|tail| tail.find('\n'))
        .map_or(content.len(), |relative| start.saturating_add(relative));
    content.get(start..end).map_or_else(String::new, |line| {
        line.trim().chars().take(SNIPPET_MAX_CHARS).collect()
    })
}
