//! PowerShell's own command-line options, for the encoded-command approval rule.
//!
//! PowerShell accepts every prefix of `-EncodedCommand` (`-e`, `-en`, `-enc`,
//! and so on) and the `-ec` alias. The approval rule must recognize all of those
//! spellings without reading a script's own `-Encoding` argument as one. This
//! module walks the words after a PowerShell program invocation, one shell
//! argument at a time, and stops where PowerShell stops reading its own options:
//! at the script word, at `-File` or `-Command` (any accepted prefix), or at a
//! shell separator. Quoted words keep their spaces, substitutions are balanced,
//! and a closing backtick is never mistaken for a line continuation.
//!
//! The walk is deliberately bounded. Every `pwsh` occurrence on a line starts a
//! walk of its own, so a walk that consumed an unbounded number of options would
//! make a hostile command line quadratic. Sixty-four option words raise the rule
//! by themselves, matching the upstream parser limit.
//!
//! The walker is a pure function over text. It compiles no regular expression
//! and performs no allocation proportional to backtracking: each input byte is
//! visited a bounded number of times.

#![forbid(unsafe_code)]

/// Description reported by the approval rule when the walk finds the switch.
pub const ENCODED_COMMAND_DESCRIPTION: &str = "PowerShell encoded command execution";

/// Number of option words after which the rule raises without needing a switch.
pub const MAX_OPTION_STEPS: usize = 64;

/// Maximum bracket or quote nesting the word scanner follows.
const MAX_NESTING: usize = 32;

/// Maximum consecutive redirections skipped in a single gap, matching upstream `_PS_GAP` `{0,8}`.
const MAX_CONSECUTIVE_REDIRECTIONS: usize = 8;

/// Maximum bytes examined before a program when checking lookup wrappers.
const MAX_WRAPPER_LOOKBACK: usize = 512;

/// Maximum bytes examined after a wrapper opener when finding its close.
const MAX_WRAPPER_TAIL: usize = 512;

/// Multiple of the command length that fallback scans may consume in total.
const SCAN_BUDGET_FACTOR: usize = 4;

/// Every accepted spelling of `-EncodedCommand`, longest first.
pub const ENCODED_COMMAND_SPELLINGS: &[&str] = &[
    "encodedcommand",
    "encodedcomman",
    "encodedcomma",
    "encodedcomm",
    "encodedcom",
    "encodedco",
    "encodedc",
    "encoded",
    "encode",
    "encod",
    "enco",
    "enc",
    "en",
    "e",
    "ec",
];

/// One PowerShell invocation whose own options contain an encoded-command switch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedCommandMatch {
    /// The program word as it appeared, including a lookup or path wrapper.
    pub program: String,
    /// The switch spelling that matched, or `None` when the option-walk bound
    /// was reached before a switch.
    pub switch: Option<String>,
    /// Byte offset of the program word in the command line.
    pub offset: usize,
}

/// Return every prefix spelling of `-EncodedCommand` that PowerShell accepts.
#[must_use]
pub fn accepted_spellings() -> Vec<String> {
    ENCODED_COMMAND_SPELLINGS
        .iter()
        .map(|name| format!("-{name}"))
        .collect()
}

/// Whether `word` is exactly one accepted encoded-command spelling.
///
/// The word may carry the shell's surrounding quotes and either a single dash,
/// a double dash, or a slash. A longer word such as `-EncodedArguments` is not
/// an encoded-command switch.
#[must_use]
pub fn is_encoded_command_switch(word: &str) -> bool {
    matches!(classify_option(word), OptionKind::Encoded(_))
}

/// Detect an encoded-command invocation anywhere in `command`.
#[must_use]
pub fn detect_powershell_encoded_command(command: &str) -> Option<EncodedCommandMatch> {
    let mut cursor = 0_usize;
    let mut budget = ScanBudget::new(command.len());
    while let Some(program) = find_program(command, cursor) {
        if let WalkResult::Found(switch) = walk_options(command, program.options_start, &mut budget)
        {
            return Some(EncodedCommandMatch {
                program: program.text.to_owned(),
                switch,
                offset: program.start,
            });
        }
        cursor = program.start.saturating_add(1);
    }
    None
}

/// Whether `command` runs an encoded PowerShell script.
#[must_use]
pub fn command_runs_encoded_powershell(command: &str) -> bool {
    detect_powershell_encoded_command(command).is_some()
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ProgramMatch<'a> {
    start: usize,
    options_start: usize,
    text: &'a str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OptionKind {
    Encoded(&'static str),
    NoValue,
    Value,
    ScriptFollows,
    Unknown,
    Expansion,
    Script,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum WalkResult {
    Found(Option<String>),
    NoMatch,
}

#[derive(Debug, Clone)]
struct Word {
    end: usize,
    plain: String,
}

#[derive(Debug, Clone, Copy)]
struct ScanBudget {
    remaining: usize,
}

impl ScanBudget {
    fn new(text_len: usize) -> Self {
        Self {
            remaining: text_len.saturating_mul(SCAN_BUDGET_FACTOR),
        }
    }

    fn consume(&mut self, bytes: usize) -> bool {
        if bytes > self.remaining {
            self.remaining = 0;
            return false;
        }
        self.remaining = self.remaining.saturating_sub(bytes);
        true
    }
}

fn char_at(text: &str, position: usize) -> Option<char> {
    text.get(position..)?.chars().next()
}

fn char_len(character: char) -> usize {
    character.len_utf8()
}

fn bounded_prefix_before(text: &str, start: usize) -> Option<&str> {
    let start = start.min(text.len());
    let mut floor = start.saturating_sub(MAX_WRAPPER_LOOKBACK);
    while floor < start && !text.is_char_boundary(floor) {
        floor = floor.saturating_add(1);
    }
    text.get(floor..start)
}

fn bounded_search_end(text: &str, start: usize) -> usize {
    let mut end = text.len().min(start.saturating_add(MAX_WRAPPER_TAIL));
    while end < text.len() && !text.is_char_boundary(end) {
        end = end.saturating_add(1);
    }
    end
}

fn wrapper_may_precede(text: &str, start: usize) -> bool {
    let Some(prefix) = bounded_prefix_before(text, start) else {
        return false;
    };
    let Some(previous) = prefix.trim_end().chars().next_back() else {
        return false;
    };
    if matches!(previous, ';' | '|' | '&' | '\n' | '\r' | '(' | '{') {
        return false;
    }
    prefix.contains('(') || prefix.contains('`')
}

fn slice_eq_ignore_ascii_case(text: &str, start: usize, needle: &str) -> bool {
    text.get(start..start.saturating_add(needle.len()))
        .is_some_and(|candidate| candidate.eq_ignore_ascii_case(needle))
}

fn is_program_boundary(text: &str, start: usize) -> bool {
    text.get(..start)
        .and_then(|prefix| prefix.chars().next_back())
        .is_none_or(|previous| {
            !(previous.is_ascii_alphanumeric() || matches!(previous, '_' | '-' | '.'))
        })
}

fn is_program_end(character: char) -> bool {
    character.is_whitespace()
        || matches!(
            character,
            ';' | '|' | '&' | '<' | '>' | ')' | '`' | '"' | '\'' | '^'
        )
}

fn find_program(text: &str, from: usize) -> Option<ProgramMatch<'_>> {
    let mut cursor = from.min(text.len());
    while cursor < text.len() {
        if is_program_boundary(text, cursor) {
            for name in ["powershell", "pwsh"] {
                if slice_eq_ignore_ascii_case(text, cursor, name)
                    && let Some(program) = program_at(text, cursor, name.len())
                {
                    return Some(program);
                }
            }
        }
        let character = char_at(text, cursor)?;
        cursor = cursor.saturating_add(char_len(character));
    }
    None
}

fn program_at(text: &str, start: usize, name_len: usize) -> Option<ProgramMatch<'_>> {
    let mut end = start.saturating_add(name_len);
    for suffix in ["-preview", "-lts"] {
        if slice_eq_ignore_ascii_case(text, end, suffix) {
            end = end.saturating_add(suffix.len());
            break;
        }
    }
    for extension in [".exe", ".cmd", ".bat", ".com", ".dll"] {
        if slice_eq_ignore_ascii_case(text, end, extension) {
            end = end.saturating_add(extension.len());
            break;
        }
    }
    let after = char_at(text, end)?;
    if !is_program_end(after) {
        return None;
    }
    let options_start = program_options_start(text, start, end);
    Some(ProgramMatch {
        start,
        options_start,
        text: text.get(start..end)?,
    })
}

fn program_options_start(text: &str, start: usize, mut position: usize) -> usize {
    while let Some(character) = char_at(text, position) {
        if matches!(character, '"' | '\'') {
            position = position.saturating_add(char_len(character));
        } else {
            break;
        }
    }
    if wrapper_may_precede(text, start) {
        if let Some(close) = enclosing_lookup_close(text, start, position) {
            position = close;
            position = consume_lookup_suffix(text, position);
            while let Some(character) = char_at(text, position) {
                if matches!(character, '"' | '\'') {
                    position = position.saturating_add(char_len(character));
                } else {
                    break;
                }
            }
            return position;
        }
        if let Some(close) = enclosing_backtick_close(text, start, position) {
            return close;
        }
    }
    position
}

fn consume_lookup_suffix(text: &str, mut position: usize) -> usize {
    for suffix in [".source", ".path", ".definition"] {
        if slice_eq_ignore_ascii_case(text, position, suffix) {
            position = position.saturating_add(suffix.len());
            break;
        }
    }
    position
}

fn lookup_prefix_is_plain(prefix: &str) -> bool {
    let lower = prefix.to_ascii_lowercase();
    lower.contains("which") || lower.contains("command -v") || lower.contains("get-command")
}

fn lookup_tail_is_plain(tail: &str) -> bool {
    let mut cursor = 0_usize;
    while cursor < tail.len() {
        let Some(character) = char_at(tail, cursor) else {
            break;
        };
        match character {
            '$' => {
                if tail
                    .get(cursor.saturating_add(1)..)
                    .is_some_and(|rest| rest.starts_with('(') || rest.starts_with('{'))
                {
                    return false;
                }
                cursor = cursor.saturating_add(1);
            }
            '(' | '{' | ')' | '}' | ';' | '`' | '\n' | '\r' => return false,
            '"' | '\'' => {
                let Some(end) = quoted_end(tail, cursor, character) else {
                    return false;
                };
                cursor = end;
            }
            '\\' => {
                let Some(next) = char_at(tail, cursor.saturating_add(1)) else {
                    return false;
                };
                cursor = cursor.saturating_add(1).saturating_add(char_len(next));
            }
            _ => cursor = cursor.saturating_add(char_len(character)),
        }
    }
    true
}

fn enclosing_lookup_close(text: &str, start: usize, end: usize) -> Option<usize> {
    let prefix_text = bounded_prefix_before(text, start)?;
    let prefix_offset = start.saturating_sub(prefix_text.len());
    let dollar_open = prefix_text
        .rfind("$(")
        .map(|position| prefix_offset.saturating_add(position).saturating_add(1));
    let plain_open = prefix_text
        .rfind('(')
        .map(|position| prefix_offset.saturating_add(position));
    let opener = match (dollar_open, plain_open) {
        (Some(dollar), Some(plain)) => Some(dollar.max(plain)),
        (Some(dollar), None) => Some(dollar),
        (None, Some(plain)) => Some(plain),
        (None, None) => None,
    }?;
    let prefix_start = opener.saturating_add(1);
    let prefix = text.get(prefix_start..start)?;
    if !lookup_prefix_is_plain(prefix) {
        return None;
    }
    let search_end = bounded_search_end(text, start);
    let search_text = text.get(..search_end)?;
    let close = scan_bracket_group(search_text, opener, 0)?;
    if close <= end {
        return None;
    }
    let tail_end = close.saturating_sub(1);
    let tail = text.get(end..tail_end)?;
    lookup_tail_is_plain(tail).then_some(close)
}

fn enclosing_backtick_close(text: &str, start: usize, end: usize) -> Option<usize> {
    let prefix_text = bounded_prefix_before(text, start)?;
    let prefix_offset = start.saturating_sub(prefix_text.len());
    let mut opener = None;
    let mut escaped = false;
    for (position, character) in prefix_text.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match character {
            '\\' => escaped = true,
            '`' => opener = Some(prefix_offset.saturating_add(position)),
            _ => {}
        }
    }
    let opener = opener?;
    let prefix = text.get(opener.saturating_add(1)..start)?;
    if !lookup_prefix_is_plain(prefix) {
        return None;
    }
    let search_end = bounded_search_end(text, start);
    let search_text = text.get(..search_end)?;
    let close = find_next_backtick(search_text, end)?;
    let tail = text.get(end..close)?;
    lookup_tail_is_plain(tail).then_some(close.saturating_add(1))
}

fn find_next_backtick(text: &str, from: usize) -> Option<usize> {
    let mut cursor = from;
    while cursor < text.len() {
        let character = char_at(text, cursor)?;
        if character == '\\' {
            let next = char_at(text, cursor.saturating_add(1))?;
            cursor = cursor.saturating_add(1).saturating_add(char_len(next));
            continue;
        }
        if character == '`' {
            return Some(cursor);
        }
        if matches!(character, '\n' | '\r') {
            return None;
        }
        cursor = cursor.saturating_add(char_len(character));
    }
    None
}

fn quoted_end(text: &str, start: usize, quote: char) -> Option<usize> {
    let mut cursor = start.saturating_add(char_len(quote));
    while cursor < text.len() {
        let character = char_at(text, cursor)?;
        if character == '\\' {
            let next = char_at(text, cursor.saturating_add(1))?;
            cursor = cursor.saturating_add(1).saturating_add(char_len(next));
            continue;
        }
        cursor = cursor.saturating_add(char_len(character));
        if character == quote {
            return Some(cursor);
        }
    }
    None
}

fn scan_single_quoted(text: &str, start: usize) -> Option<usize> {
    quoted_end(text, start, '\'')
}

fn scan_double_quoted(text: &str, start: usize, depth: usize) -> Option<usize> {
    if depth > MAX_NESTING {
        return None;
    }
    let mut cursor = start.saturating_add(1);
    while cursor < text.len() {
        let character = char_at(text, cursor)?;
        match character {
            '"' => return Some(cursor.saturating_add(1)),
            '\\' => {
                let next = char_at(text, cursor.saturating_add(1))?;
                cursor = cursor.saturating_add(1).saturating_add(char_len(next));
            }
            '$' => {
                let next = char_at(text, cursor.saturating_add(1));
                if matches!(next, Some('(' | '{')) {
                    let end = scan_bracket_group(text, cursor.saturating_add(1), depth + 1)?;
                    cursor = end;
                } else {
                    cursor = cursor.saturating_add(1);
                }
            }
            '`' => {
                let end = scan_backtick_group(text, cursor, depth + 1)?;
                cursor = end;
            }
            _ => cursor = cursor.saturating_add(char_len(character)),
        }
    }
    None
}

fn scan_backtick_group(text: &str, start: usize, depth: usize) -> Option<usize> {
    if depth > MAX_NESTING {
        return None;
    }
    let mut cursor = start.saturating_add(1);
    while cursor < text.len() {
        let character = char_at(text, cursor)?;
        match character {
            '`' => return Some(cursor.saturating_add(1)),
            '\\' => {
                let next = char_at(text, cursor.saturating_add(1))?;
                cursor = cursor.saturating_add(1).saturating_add(char_len(next));
            }
            _ => cursor = cursor.saturating_add(char_len(character)),
        }
    }
    None
}

fn scan_bracket_group(text: &str, start: usize, depth: usize) -> Option<usize> {
    if depth > MAX_NESTING {
        return None;
    }
    let opener = char_at(text, start)?;
    let close = match opener {
        '(' => ')',
        '{' => '}',
        _ => return None,
    };
    let mut cursor = start.saturating_add(char_len(opener));
    while cursor < text.len() {
        let character = char_at(text, cursor)?;
        match character {
            '\'' => {
                cursor = scan_single_quoted(text, cursor)?;
            }
            '"' => {
                cursor = scan_double_quoted(text, cursor, depth + 1)?;
            }
            '`' => {
                cursor = scan_backtick_group(text, cursor, depth + 1)?;
            }
            '\\' => {
                let next = char_at(text, cursor.saturating_add(1))?;
                cursor = cursor.saturating_add(1).saturating_add(char_len(next));
            }
            '(' | '{' => {
                cursor = scan_bracket_group(text, cursor, depth + 1)?;
            }
            ')' | '}' => {
                if character == close {
                    return Some(cursor.saturating_add(1));
                }
                cursor = cursor.saturating_add(1);
            }
            _ => cursor = cursor.saturating_add(char_len(character)),
        }
    }
    None
}

fn scan_word(text: &str, start: usize, depth: usize) -> Option<Word> {
    if depth > MAX_NESTING {
        return None;
    }
    let mut cursor = start;
    let mut plain = String::new();
    while cursor < text.len() {
        let character = char_at(text, cursor)?;
        match character {
            character if character.is_whitespace() => break,
            ';' | '|' | '&' | '<' | '>' | '(' | ')' | '{' | '}' => break,
            '\'' => {
                let end = scan_single_quoted(text, cursor)?;
                if let Some(content) = text.get(cursor.saturating_add(1)..end.saturating_sub(1)) {
                    plain.push_str(content);
                }
                cursor = end;
            }
            '"' => {
                let end = scan_double_quoted(text, cursor, depth + 1)?;
                if let Some(content) = text.get(cursor.saturating_add(1)..end.saturating_sub(1)) {
                    plain.push_str(content);
                }
                cursor = end;
            }
            '`' => {
                if is_line_continuation_at(text, cursor).is_some() {
                    break;
                }
                let Some(end) = scan_backtick_group(text, cursor, depth + 1) else {
                    break;
                };
                if let Some(content) = text.get(cursor.saturating_add(1)..end.saturating_sub(1)) {
                    plain.push_str(content);
                }
                cursor = end;
            }
            '\\' => {
                let Some(next) = char_at(text, cursor.saturating_add(1)) else {
                    break;
                };
                if matches!(next, '"' | '\'') {
                    let Some(end) = scan_escaped_quoted(text, cursor, next) else {
                        break;
                    };
                    if let Some(content) = text.get(cursor.saturating_add(2)..end.saturating_sub(2))
                    {
                        plain.push_str(content);
                    }
                    cursor = end;
                } else {
                    plain.push(next);
                    cursor = cursor.saturating_add(1).saturating_add(char_len(next));
                }
            }
            '$' => {
                let next = char_at(text, cursor.saturating_add(1));
                if matches!(next, Some('(' | '{')) {
                    let open = cursor.saturating_add(1);
                    let end = scan_bracket_group(text, open, depth + 1)?;
                    if let Some(content) = text.get(cursor..end) {
                        plain.push_str(content);
                    }
                    cursor = end;
                } else {
                    plain.push(character);
                    cursor = cursor.saturating_add(1);
                }
            }
            _ => {
                plain.push(character);
                cursor = cursor.saturating_add(char_len(character));
            }
        }
    }
    if cursor == start {
        return None;
    }
    Some(Word { end: cursor, plain })
}

fn scan_escaped_quoted(text: &str, start: usize, quote: char) -> Option<usize> {
    let mut cursor = start.saturating_add(2);
    while cursor < text.len() {
        let character = char_at(text, cursor)?;
        if character == '\\' && char_at(text, cursor.saturating_add(1)) == Some(quote) {
            return Some(cursor.saturating_add(2));
        }
        cursor = cursor.saturating_add(char_len(character));
    }
    None
}

fn is_line_continuation_at(text: &str, position: usize) -> Option<usize> {
    let character = char_at(text, position)?;
    if character != '`' && character != '^' {
        return None;
    }
    let mut cursor = position.saturating_add(1);
    if char_at(text, cursor) == Some('\r') {
        cursor = cursor.saturating_add(1);
    }
    if char_at(text, cursor) == Some('\n') {
        return Some(cursor.saturating_add(1));
    }
    None
}

fn redirection_end(text: &str, start: usize) -> Option<(usize, bool)> {
    let mut cursor = start;
    while char_at(text, cursor).is_some_and(|character| character.is_ascii_digit()) {
        cursor = cursor.saturating_add(1);
    }
    if char_at(text, cursor) == Some('&') {
        cursor = cursor.saturating_add(1);
    }
    if !matches!(char_at(text, cursor), Some('<' | '>')) {
        return None;
    }
    while matches!(char_at(text, cursor), Some('<' | '>')) {
        cursor = cursor.saturating_add(1);
    }
    let mut has_fd_target = false;
    if char_at(text, cursor) == Some('&') {
        has_fd_target = true;
        cursor = cursor.saturating_add(1);
        while char_at(text, cursor).is_some_and(|character| character.is_ascii_digit()) {
            cursor = cursor.saturating_add(1);
        }
    }
    Some((cursor, has_fd_target))
}

fn skip_gap(text: &str, start: usize) -> (usize, bool) {
    let mut cursor = start;
    let mut redirections = 0_usize;
    loop {
        let Some(character) = char_at(text, cursor) else {
            return (cursor, true);
        };
        match character {
            ' ' | '\t' | '\u{000b}' | '\u{000c}' => {
                cursor = cursor.saturating_add(1);
            }
            '\r' | '\n' | ';' | '|' | ')' | '(' | '{' | '}' => return (cursor, true),
            '`' => {
                if is_closing_backtick(text, cursor) {
                    return (cursor, true);
                }
                if let Some(end) = is_line_continuation_at(text, cursor) {
                    cursor = end;
                } else {
                    return (cursor, false);
                }
            }
            '^' => {
                if let Some(end) = is_line_continuation_at(text, cursor) {
                    cursor = end;
                } else {
                    return (cursor, false);
                }
            }
            '&' => {
                if redirections < MAX_CONSECUTIVE_REDIRECTIONS
                    && char_at(text, cursor.saturating_add(1)) == Some('>')
                {
                    let Some((op_end, fd_target)) = redirection_end(text, cursor) else {
                        return (cursor, true);
                    };
                    cursor = skip_redirection_target(text, op_end, fd_target);
                    redirections = redirections.saturating_add(1);
                } else {
                    return (cursor, true);
                }
            }
            '<' | '>' => {
                if redirections >= MAX_CONSECUTIVE_REDIRECTIONS {
                    return (cursor, true);
                }
                let Some((op_end, fd_target)) = redirection_end(text, cursor) else {
                    return (cursor, true);
                };
                cursor = skip_redirection_target(text, op_end, fd_target);
                redirections = redirections.saturating_add(1);
            }
            character if character.is_ascii_digit() => {
                if redirections >= MAX_CONSECUTIVE_REDIRECTIONS {
                    return (cursor, false);
                }
                let Some((op_end, fd_target)) = redirection_end(text, cursor) else {
                    return (cursor, false);
                };
                cursor = skip_redirection_target(text, op_end, fd_target);
                redirections = redirections.saturating_add(1);
            }
            _ => return (cursor, false),
        }
    }
}

fn skip_redirection_target(text: &str, op_end: usize, fd_target: bool) -> usize {
    let (after_spaces, _) = skip_spaces(text, op_end);
    if fd_target {
        return after_spaces;
    }
    match char_at(text, after_spaces) {
        None | Some('\r' | '\n' | ';' | '|' | '&' | '<' | '>' | ')' | '(' | '}' | '{') => {
            after_spaces
        }
        Some(_) => scan_word(text, after_spaces, 0).map_or(after_spaces, |word| word.end),
    }
}

fn skip_spaces(text: &str, start: usize) -> (usize, bool) {
    let mut cursor = start;
    while let Some(character) = char_at(text, cursor) {
        if matches!(character, ' ' | '\t' | '\u{000b}' | '\u{000c}') {
            cursor = cursor.saturating_add(1);
        } else {
            break;
        }
    }
    (cursor, cursor == text.len())
}

fn classify_option(word: &str) -> OptionKind {
    let trimmed = word.trim_matches(|character| matches!(character, '"' | '\''));
    let Some(rest) = trimmed.strip_prefix("--") else {
        let Some(rest) = trimmed
            .strip_prefix('-')
            .or_else(|| trimmed.strip_prefix('/'))
        else {
            return classify_non_option(trimmed);
        };
        return classify_option_name(rest);
    };
    classify_option_name(rest)
}

fn classify_option_name(body: &str) -> OptionKind {
    if body.is_empty() {
        return OptionKind::Unknown;
    }
    let name = body.split_once(':').map_or(body, |(name, _value)| name);
    let lower = name.to_ascii_lowercase();
    if encoded_command_name(&lower) {
        return OptionKind::Encoded(if lower == "ec" {
            "ec"
        } else {
            encoded_static_spelling(&lower).unwrap_or("encodedcommand")
        });
    }
    if no_value_switch(&lower) {
        return OptionKind::NoValue;
    }
    if value_option(&lower) {
        return OptionKind::Value;
    }
    if script_follows(&lower) {
        return OptionKind::ScriptFollows;
    }
    OptionKind::Unknown
}

fn classify_non_option(word: &str) -> OptionKind {
    if word.is_empty() {
        return OptionKind::Expansion;
    }
    if is_expansion_only(word) {
        return OptionKind::Expansion;
    }
    OptionKind::Script
}

fn encoded_static_spelling(name: &str) -> Option<&'static str> {
    ENCODED_COMMAND_SPELLINGS
        .iter()
        .copied()
        .find(|spelling| *spelling == name)
}

fn encoded_command_name(name: &str) -> bool {
    if name == "ec" {
        return true;
    }
    !name.is_empty() && name.len() <= "encodedcommand".len() && "encodedcommand".starts_with(name)
}

fn matches_prefix(name: &str, full: &str, minimum: usize) -> bool {
    name.len() >= minimum && name.len() <= full.len() && full.starts_with(name)
}

fn no_value_switch(name: &str) -> bool {
    matches!(name, "sta" | "mta")
        || matches_prefix(name, "noprofile", 3)
        || matches_prefix(name, "nologo", 3)
        || matches_prefix(name, "noninteractive", 4)
        || matches_prefix(name, "noexit", 3)
        || matches_prefix(name, "login", 1)
        || matches_prefix(name, "interactive", 1)
        || matches_prefix(name, "noprofileloadtime", 17)
}

fn value_option(name: &str) -> bool {
    matches!(name, "ep" | "wd" | "if" | "of" | "ea")
        || matches_prefix(name, "executionpolicy", 2)
        || matches_prefix(name, "workingdirectory", 2)
        || matches_prefix(name, "windowstyle", 1)
        || matches_prefix(name, "inputformat", 3)
        || matches_prefix(name, "outputformat", 1)
        || matches_prefix(name, "configurationname", 6)
        || matches_prefix(name, "configurationfile", 17)
        || matches_prefix(name, "custompipename", 3)
        || matches_prefix(name, "settingsfile", 8)
        || matches_prefix(name, "encodedarguments", 8)
}

fn is_closing_backtick(text: &str, position: usize) -> bool {
    let prefix = text.get(..position).unwrap_or_default();
    let mut in_single = false;
    let mut escaped = false;
    let mut open_backtick = false;
    let mut cursor = 0_usize;
    while let Some(ch) = char_at(prefix, cursor) {
        if escaped {
            escaped = false;
            cursor = cursor.saturating_add(char_len(ch));
            continue;
        }
        if !in_single && ch == '\\' {
            escaped = true;
            cursor = cursor.saturating_add(1);
            continue;
        }
        if !open_backtick && ch == '\'' {
            in_single = !in_single;
            cursor = cursor.saturating_add(1);
            continue;
        }
        if !in_single && ch == '`' {
            if !open_backtick && let Some(next_line) = is_line_continuation_at(prefix, cursor) {
                cursor = next_line;
                continue;
            }
            open_backtick = !open_backtick;
        }
        cursor = cursor.saturating_add(char_len(ch));
    }
    open_backtick
}

fn script_follows(name: &str) -> bool {
    name == "cwa"
        || matches_prefix(name, "file", 1)
        || matches_prefix(name, "command", 1)
        || matches_prefix(name, "commandwithargs", 1)
}

fn is_expansion_only(word: &str) -> bool {
    let trimmed = word.trim_matches(|character| matches!(character, '"' | '\''));
    if trimmed.is_empty() {
        return true;
    }
    if !(trimmed.starts_with('$') || trimmed.starts_with('@') || trimmed.starts_with('%')) {
        return false;
    }
    !trimmed.contains('/') && !trimmed.contains('\\')
}

fn walk_options(text: &str, start: usize, budget: &mut ScanBudget) -> WalkResult {
    let mut cursor = start;
    let mut steps = 0_usize;
    loop {
        let (gap_end, ended) = skip_gap(text, cursor);
        if ended {
            return legacy_or_no_match(text, start, budget);
        }
        cursor = gap_end;
        let Some(word) = scan_word(text, cursor, 0) else {
            return legacy_or_no_match(text, start, budget);
        };
        cursor = word.end;
        match classify_option(&word.plain) {
            OptionKind::Encoded(spelling) => {
                return WalkResult::Found(Some(format!("-{spelling}")));
            }
            OptionKind::NoValue | OptionKind::Expansion => {
                steps = steps.saturating_add(1);
                if steps >= MAX_OPTION_STEPS {
                    return WalkResult::Found(None);
                }
            }
            OptionKind::Value => {
                steps = steps.saturating_add(1);
                if steps >= MAX_OPTION_STEPS {
                    return WalkResult::Found(None);
                }
                let (value_start, value_ended) = skip_gap(text, cursor);
                if value_ended {
                    return legacy_or_no_match(text, start, budget);
                }
                if let Some(value) = scan_word(text, value_start, 0)
                    && !matches!(
                        classify_option(&value.plain),
                        OptionKind::Encoded(_) | OptionKind::Value
                    )
                {
                    cursor = value.end;
                }
            }
            OptionKind::Unknown => {
                steps = steps.saturating_add(1);
                if steps >= MAX_OPTION_STEPS {
                    return WalkResult::Found(None);
                }
                let (value_start, value_ended) = skip_gap(text, cursor);
                if value_ended {
                    return legacy_or_no_match(text, start, budget);
                }
                if let Some(value) = scan_word(text, value_start, 0)
                    && !matches!(
                        classify_option(&value.plain),
                        OptionKind::Encoded(_)
                            | OptionKind::Value
                            | OptionKind::NoValue
                            | OptionKind::ScriptFollows
                            | OptionKind::Unknown
                    )
                {
                    cursor = value.end;
                }
            }
            OptionKind::ScriptFollows | OptionKind::Script => {
                return legacy_or_no_match(text, start, budget);
            }
        }
    }
}

fn legacy_or_no_match(text: &str, options_start: usize, budget: &mut ScanBudget) -> WalkResult {
    if budget.remaining == 0 {
        return WalkResult::NoMatch;
    }
    match legacy_encoded_switch(text, options_start, budget) {
        Some(switch) => WalkResult::Found(Some(switch)),
        None => WalkResult::NoMatch,
    }
}

fn legacy_encoded_switch(text: &str, from: usize, budget: &mut ScanBudget) -> Option<String> {
    let mut cursor = from.min(text.len());
    loop {
        let (gap_end, ended) = skip_gap(text, cursor);
        if !budget.consume(gap_end.saturating_sub(cursor)) || ended {
            return None;
        }
        cursor = gap_end;
        let word = scan_word(text, cursor, 0)?;
        if !budget.consume(word.end.saturating_sub(cursor)) {
            return None;
        }
        cursor = word.end;
        match classify_option(&word.plain) {
            OptionKind::Encoded(spelling) => return Some(format!("-{spelling}")),
            OptionKind::ScriptFollows | OptionKind::Script => return None,
            OptionKind::NoValue | OptionKind::Expansion => {}
            OptionKind::Value | OptionKind::Unknown => {
                let (value_start, value_ended) = skip_gap(text, cursor);
                if !budget.consume(value_start.saturating_sub(cursor)) || value_ended {
                    return None;
                }
                let value = scan_word(text, value_start, 0)?;
                if !budget.consume(value.end.saturating_sub(value_start)) {
                    return None;
                }
                match classify_option(&value.plain) {
                    OptionKind::Encoded(spelling) => return Some(format!("-{spelling}")),
                    OptionKind::ScriptFollows => return None,
                    _ => cursor = value.end,
                }
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    const ENCODED: &str = "dABvAHUAYwBoAA==";

    fn assert_prompts(command: &str) {
        let found = detect_powershell_encoded_command(command);
        assert!(found.is_some(), "expected a prompt for {command:?}");
        let Some(found) = found else {
            return;
        };
        let expected = if command.to_ascii_lowercase().contains("-ec") {
            "-ec".to_owned()
        } else {
            ENCODED_COMMAND_SPELLINGS
                .iter()
                .find(|spelling| {
                    command
                        .to_ascii_lowercase()
                        .contains(&format!("-{spelling}"))
                })
                .map_or_else(|| "-e".to_owned(), |spelling| format!("-{spelling}"))
        };
        if let Some(switch) = found.switch {
            assert_eq!(switch, expected);
        }
    }

    fn assert_prompts_with_switch(command: &str, expected: &str) {
        let found = detect_powershell_encoded_command(command);
        assert!(found.is_some(), "expected a prompt for {command:?}");
        let Some(found) = found else {
            return;
        };
        assert_eq!(found.switch.as_deref(), Some(expected), "{command:?}");
    }

    fn assert_quiet(command: &str) {
        assert!(
            detect_powershell_encoded_command(command).is_none(),
            "expected no encoded-command match for {command:?}"
        );
    }

    #[test]
    fn every_accepted_spelling_prompts() {
        for spelling in ENCODED_COMMAND_SPELLINGS {
            for command in [
                format!("pwsh -{spelling} {ENCODED}"),
                format!(
                    "powershell.exe -NoProfile -ExecutionPolicy Bypass -{} {ENCODED}",
                    spelling.to_ascii_uppercase()
                ),
            ] {
                assert_prompts(&command);
            }
        }
    }

    #[test]
    fn attached_colon_values_are_still_encoded_command_switches() {
        assert_prompts_with_switch(&format!("pwsh -en:{ENCODED}"), "-en");
        assert_prompts_with_switch(&format!("pwsh -ec:{ENCODED}"), "-ec");
        assert_prompts_with_switch(&format!("pwsh /ec:{ENCODED}"), "-ec");
    }

    #[test]
    fn other_switches_do_not_raise_the_encoded_command_rule() {
        for command in [
            "pwsh -NoProfile -File build.ps1 -Encoding utf8",
            "pwsh -ExecutionPolicy Bypass -File build.ps1",
            "pwsh -ex bypass -File build.ps1",
            "pwsh -ep bypass -File build.ps1",
            "pwsh -EncodedArguments AAAA -File build.ps1",
            "pwsh -ea AAAA -File build.ps1",
        ] {
            assert_quiet(command);
        }
    }

    #[test]
    fn newly_listed_spellings_are_not_read_from_script_arguments_or_command_text() {
        for command in [
            "pwsh -File report.ps1 -en value",
            "pwsh -File&>out.txt report.ps1 -en utf8",
            "which pwsh && pwsh -File ./build.ps1 -Root $(pwd) -en utf8",
            "bash -lc \"pwsh \\\"-Command\\\" Get-Content notes.txt -En utf8\"",
            "pwsh -fi report.ps1 -ec value",
            "pwsh -Command \"Get-Content notes.txt -En utf8\"",
            "pwsh -NoProfile -c \"Get-Content notes.txt -Encod utf8\"",
            "pwsh -com \"Get-Date\" -ec x",
            "pwsh -cwa \"Get-Date\" -en x",
            "pwsh -CommandWithArgs \"Get-Date\" -en x",
            "pwsh \"-File\" report.ps1 -en utf8",
            "pwsh '-File' report.ps1 -ec value",
            "pwsh -NoProfile -'fi' report.ps1 -en utf8",
            "pwsh \"-Command\" \"Get-Content notes.txt -En utf8\"",
            "pwsh '-c' 'Get-Content notes.txt -Encod utf8'",
            "pwsh -\"cwa\" \"Get-Date\" -en x",
        ] {
            assert_quiet(command);
        }
    }

    #[test]
    fn every_command_option_prefix_terminates_the_option_walk() {
        for prefix in [
            "c",
            "co",
            "com",
            "comm",
            "comma",
            "comman",
            "command",
            "commandwithargs",
        ] {
            for leader in ['-', '/'] {
                assert_quiet(&format!(
                    "pwsh {leader}{prefix} \"Get-Content notes.txt -enc utf8\""
                ));
            }
        }
        assert_quiet("pwsh \"-Command\" \"Get-Content notes.txt -enc utf8\"");
    }

    #[test]
    fn newly_listed_spellings_end_at_the_script_and_at_the_next_command() {
        for command in [
            "pwsh ./report.ps1 -en value",
            "pwsh -NoProfile build.ps1 -enco utf8",
            "pwsh \"-nop\" -sta \"./my report.ps1\" -en utf8",
            "pwsh \"-NoProfile\" ./report.ps1 -en utf8",
            "pwsh -Login ./report.ps1 -en utf8",
            "pwsh -ExecutionPolicy Bypass ./report.ps1 -ec value",
            "pwsh -Interactive ./report.ps1 -en utf8",
            "pwsh --NoLogo ./report.ps1 -en utf8",
            "pwsh \"$HOME/report.ps1\" -en utf8",
            "pwsh $(pwd)/report.ps1 -en utf8",
            "cmd /c \"pwsh \\\"-File\\\" report.ps1 -en utf8\"",
            "ssh build-host \"pwsh \\\"-File\\\" report.ps1 -en utf8\"",
            "powershell \"Get-Content notes.txt -En utf8\"",
            "pwsh /c \"Get-Content notes.txt -En utf8\"",
            "pwsh --file report.ps1 -en value",
            "pwsh -com \"Get-Content pwsh.log -En utf8\"",
            "grep -r pwsh . | grep -ec foo",
            "which pwsh || echo -en missing",
            "P=$(which pwsh | head -1) || echo -en missing",
            "(which pwsh || true) && echo -en done",
            "pwsh -v; echo -en done",
            "pwsh -nop\necho -en done",
            "pwsh -nop>out.txt ./report.ps1 -en utf8",
            "pwsh -v>out.txt; echo -en done",
            "pwsh \"$(dirname \"my dir\")/report.ps1\" -en utf8",
            "pwsh -wd \"$(dirname \"my dir\")\" ./report.ps1 -en utf8",
            "pwsh /c>out.txt 'Get-Content notes.txt -En utf8'",
            "which pwsh || ./setup.sh $(pwd) -en utf8",
            "which pwsh && pwsh ./build.ps1 -Root $(pwd) -en utf8",
            "which pwsh || true; ./report.sh $(date +%F) -en utf8",
            "which pwsh || echo \"missing (see docs)\" -en",
            "which pwsh || echo \")\" -en missing",
            "which pwsh || grep ')' -ec notes.txt",
            "which pwsh || cat $(echo \"a)b\") -en x",
            "which pwsh && pwsh ./build.ps1 -Title \"step a)\" -en utf8",
            "ssh build-host \"which pwsh || echo none\" && ./setup.sh $(basename \"$(pwd)\") -en utf8",
            "ssh build-host \"which pwsh || echo none\" && ./setup.sh \"a)\" -en utf8",
            "pwsh -nop&>out.txt ./report.ps1 -en utf8",
            "pwsh -NoProfile& echo -en done",
            "V=`pwsh -v`\necho -en done",
            "V=`pwsh --version 2>/dev/null`\r\necho -en done",
        ] {
            assert_quiet(command);
        }
    }

    #[test]
    fn a_spelling_among_the_programs_own_options_prompts() {
        for command in [
            format!("pwsh -c \"Get-Date\"; pwsh -ec {ENCODED}"),
            format!("pwsh -File build.ps1 && powershell.exe -NoProfile -encodedc {ENCODED}"),
            format!("pwsh -ec {ENCODED} -File build.ps1"),
            format!("pwsh -WorkingDirectory \"C:/work dir\" -en {ENCODED}"),
            format!("ssh build-host 'pwsh -ec {ENCODED}'"),
            format!("pwsh \"-NoProfile\" -en {ENCODED}"),
            format!("pwsh \"-ec\" {ENCODED} \"-File\" build.ps1"),
            format!("pwsh \"-File\" build.ps1; pwsh -en {ENCODED}"),
            format!("pwsh -nop -w hidden -ep bypass -ec {ENCODED}"),
            format!("pwsh \"-wd\" \"C:/work dir\" -ec {ENCODED}"),
            format!("pwsh -WorkingDirectory:\"C:/work dir\" -en {ENCODED}"),
            format!("pwsh -WorkingDirectory \"a;b\" -en {ENCODED}"),
            format!("pwsh -WorkingDirectory \"/tmp/build -c\" -ec {ENCODED}"),
            format!("pwsh -CustomPipeName 'svc -f' -en {ENCODED}"),
            format!("pwsh -CustomPipeName -c -ec {ENCODED}"),
            format!("pwsh -nop \"-work\" -ec {ENCODED} -File build.ps1"),
            format!("pwsh -Version 5.1 -en {ENCODED}"),
            format!("cmd /c \"pwsh -wd \\\"C:/work dir\\\" -ec {ENCODED}\""),
            format!("cmd /c \"pwsh \\\"-CustomPipeName\\\" \\\"-c\\\" -ec {ENCODED}\""),
            format!("ssh build-host 'pwsh \"-ec\" {ENCODED}'"),
            format!("pwsh -config '' -ec {ENCODED}"),
            format!("pwsh -wd $(dirname $(pwd)) -ec {ENCODED}"),
            format!("pwsh {}-ec {ENCODED}", "-nop ".repeat(100)),
            format!("powershell /NoProfile /ep bypass -ec {ENCODED}"),
            format!("pwsh-preview -NoProfile -ec {ENCODED}"),
            format!("$(which pwsh) -NoProfile -ec {ENCODED}"),
            format!("$(command -v pwsh 2>/dev/null) -NoProfile -ec {ENCODED}"),
            format!("& (Get-Command pwsh).Source -NoProfile -ec {ENCODED}"),
            format!("$(which pwsh | head -1) -ec {ENCODED}"),
            format!("$(command -v pwsh 2>&1) -ec {ENCODED}"),
            format!("$(command -v pwsh || true) -ec {ENCODED}"),
            format!("$(which pwsh 2>/dev/null | head -1) -ec {ENCODED}"),
            format!("`which pwsh | head -1` -ec {ENCODED}"),
            format!("(Get-Command pwsh).Definition -en {ENCODED}"),
            format!("pwsh $OPTS&>out.txt -ec {ENCODED}"),
            format!("pwsh.bat -ec {ENCODED}"),
            format!("pwsh.com -ec {ENCODED}"),
            format!("dotnet /opt/microsoft/powershell/7/pwsh.dll -nop -ec {ENCODED}"),
            format!("pwsh -NoProfile \"$@\" -ec {ENCODED}"),
            format!("pwsh $env:PSARGS -ec {ENCODED}"),
            format!("pwsh -NoProfile @common -ec {ENCODED}"),
            format!("pwsh %PSOPTS% -ec {ENCODED}"),
            format!("pwsh $OPTS$MORE -ec {ENCODED}"),
            format!("pwsh -config \"\" -ep bypass -ec {ENCODED}"),
            format!("pwsh -NoProfile `\n  -ep bypass `\n  -ec {ENCODED}"),
            format!("powershell.exe -NoProfile ^\r\n  -ec {ENCODED}"),
            format!("powershell.exe^\r\n  -ec {ENCODED}"),
            format!("pwsh -nop 2>&1 -ec {ENCODED}"),
            format!("pwsh > out.txt -ec {ENCODED}"),
            format!("pwsh \"$OPTS\" -ec {ENCODED}"),
            format!("pwsh -wd $(pwd) -noe -ec {ENCODED}"),
            format!("pwsh -nop>out.txt -ec {ENCODED}"),
            format!("pwsh>out.txt -ec {ENCODED}"),
            format!("pwsh -ep bypass>out.txt 2>&1 -ec {ENCODED}"),
            format!("pwsh -wd $(realpath $(dirname $(pwd))) -ec {ENCODED}"),
            format!("pwsh -wd \"$(dirname \"my dir\")/sub\" -ec {ENCODED}"),
            format!("pwsh -wd \"`echo \"a b\"`\" -ec {ENCODED}"),
            format!("pwsh -wd $(echo \"a)b\") -ec {ENCODED}"),
            format!("pwsh -wd $(echo 'a)b') -ec {ENCODED}"),
            format!("pwsh -wd $(dirname \"$(pwd)\") -ec {ENCODED} && echo \"done\""),
            format!("pwsh \"${{OPTS:-$(echo -nop)}}\" -ec {ENCODED}"),
            format!("pwsh ${{OPTS:+-nop -sta}} -ec {ENCODED}"),
            format!("pwsh -nop > \"$(dirname \"my dir\")/out\" -ec {ENCODED}"),
            format!("docker exec build pwsh -nop -ec {ENCODED}"),
            format!("\"C:/Program Files/PowerShell/7/pwsh.exe\" -ec {ENCODED}"),
            format!("'/opt/my tools/pwsh' -wd \"C:/work dir\" -ec {ENCODED}"),
            format!("pwsh -wd 'C:/work dir' \"-ec\" {ENCODED}"),
        ] {
            assert_prompts(&command);
        }
    }

    #[test]
    fn a_quoted_file_or_command_still_ends_the_option_walk() {
        for command in [
            "pwsh \"-File\" report.ps1 -en utf8",
            "pwsh '-Command' \"Get-Content notes.txt -En utf8\"",
        ] {
            assert_quiet(command);
        }
    }

    #[test]
    fn a_backtick_before_a_newline_is_a_line_continuation_without_leading_space() {
        assert_quiet("V=`pwsh -v`\necho -en done");
        assert_prompts(&format!("pwsh -NoProfile `\n -ec {ENCODED}"));
        assert_prompts(&format!("pwsh -nop`\n -ec {ENCODED}"));
        assert_prompts(&format!("pwsh -nop`\r\n -ec {ENCODED}"));
    }

    #[test]
    fn the_fallback_stops_at_file_command_and_shell_separators() {
        for command in [
            "pwsh -File build.ps1 -e utf8",
            "pwsh -Command \"Get-Content notes.txt -enc utf8\"",
            "pwsh -CommandWithArgs \"Get-Date\" -en x",
            "pwsh --; -e dABvAHUAYwBoAA==",
            "pwsh -- | -ec dABvAHUAYwBoAA==",
            "pwsh -- && -e dABvAHUAYwBoAA==",
            "pwsh -- || -e dABvAHUAYwBoAA==",
            "pwsh -- & -e dABvAHUAYwBoAA==",
            "pwsh --\n-e dABvAHUAYwBoAA==",
        ] {
            assert_quiet(command);
        }
    }

    #[test]
    fn a_lookup_only_counts_when_the_bracket_is_its_own() {
        for command in [
            "which pwsh || echo -en missing",
            "which pwsh || echo \")\" -en missing",
            "which pwsh || grep ')' -ec notes.txt",
            "which pwsh || cat $(echo \"a)b\") -en x",
            "which pwsh || ./setup.sh $(pwd) -en utf8",
            "ssh build-host \"which pwsh || echo none\" && ./setup.sh \"a)\" -en utf8",
        ] {
            assert_quiet(command);
        }
        for command in [
            format!("$(which pwsh) -ec {ENCODED}"),
            format!("$(command -v pwsh 2>/dev/null) -ec {ENCODED}"),
            format!("$(command -v pwsh 2>&1) -ec {ENCODED}"),
            format!("$(command -v pwsh || true) -ec {ENCODED}"),
            format!("$(which pwsh | head -1) -ec {ENCODED}"),
            format!("`which pwsh | head -1` -ec {ENCODED}"),
            format!("(Get-Command pwsh).Definition -ec {ENCODED}"),
        ] {
            assert_prompts(&command);
        }
    }

    #[test]
    fn the_option_walk_is_bounded() {
        let command = format!("pwsh {}-ec {ENCODED}", "-nop ".repeat(100));
        assert!(detect_powershell_encoded_command(&command).is_some());
    }

    #[test]
    fn repeated_empty_invocations_scan_in_linear_time() {
        let command = "pwsh;".repeat(20_000);
        let started = std::time::Instant::now();
        assert!(detect_powershell_encoded_command(&command).is_none());
        assert!(
            started.elapsed() < std::time::Duration::from_secs(1),
            "{} bytes",
            command.len()
        );
    }

    #[test]
    fn the_option_walk_stays_cheap() {
        let pieces = [
            " -config a",
            " \"-x\" a",
            " -wd \"",
            " $(x",
            " -nop",
            " -wd -c",
            " 2>a -b",
            " pwsh -x",
            " -a \"pwsh -b\"",
            " <pwsh",
            " \"$(\"$(",
            " pwsh -a \"$(\"$(",
            " \"${",
            " $(\"a\" ",
            " pwsh |",
        ];
        for piece in pieces {
            let command = format!(
                "echo; pwsh{} done; ls",
                piece.repeat(12_000 / piece.len().max(1))
            );
            let started = std::time::Instant::now();
            let _ = detect_powershell_encoded_command(&command);
            assert!(
                started.elapsed() < std::time::Duration::from_secs(3),
                "{piece}"
            );
        }
    }
}
