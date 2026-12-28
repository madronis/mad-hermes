//! Guards around writes a shell performs: bash's `>|` force-overwrite
//! redirect, inherited git repository locations, and default-device terminal
//! arguments.
//!
//! `>|` is bash's redirect that overwrites even under `set -o noclobber`. Every
//! redirect rule anchors on `>` directly followed by its target, so the `|` hid
//! it: `echo k >| ~/.ssh/authorized_keys` ran with no prompt, and the same
//! spelling aimed at a raw disk passed the hard-stop tier.
//! [`clobber_as_plain_redirect`] respells the operator as `>` so every rule
//! sees the write, and [`with_plain_redirects`] hands a detection pass the
//! original and that copy, never the copy alone.
//!
//! Only an operator the shell would act on is rewritten: quoted text, comments,
//! an escaped `\>` and heredoc bodies stay as they are, so searching for or
//! printing `>|` gains no prompt. A backslash-newline between `>` and `|` is
//! followed, as bash does. A quote inside a heredoc body (`don't`) never changes
//! the quote state of the lines after the body: bodies are located by their
//! terminator line, and only the substitutions inside one are shell code.
//!
//! The other two guards serve the terminal. [`strip_git_repo_location_env`]
//! drops `GIT_DIR` and its siblings from an inherited environment, so a `git`
//! in the agent's shell follows its folder instead of the launcher's
//! repository. [`prepared_terminal_args_match`] lets an approval batch accept
//! the arguments dispatch hands its handler: an explicit default `device` is
//! not a changed argument, since dispatch strips it first.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::collections::BTreeMap;

use serde_json::Value;

/// Whether `byte` separates shell words in unquoted code. A brace is no
/// metacharacter to bash: `a}b#x` is one word, and its `#` opens no comment.
const fn is_word_separator(byte: u8) -> bool {
    matches!(
        byte,
        b' ' | b'\t' | b'\n' | b';' | b'|' | b'&' | b'(' | b'<' | b'>'
    )
}

/// Offset of the next line start at or after `index`, or `end`.
fn newline_end(bytes: &[u8], index: usize, end: usize) -> usize {
    bytes[index..end]
        .iter()
        .position(|byte| *byte == b'\n')
        .map_or(end, |at| index + at + 1)
}

/// The next byte and its offset after removing backslash-newline splices.
fn next_spliced(bytes: &[u8], mut index: usize, end: usize) -> Option<(u8, usize)> {
    while index < end {
        let byte = bytes[index];
        if byte == b'\\' && bytes.get(index + 1) == Some(&b'\n') {
            index += 2;
        } else {
            return Some((byte, index));
        }
    }
    None
}

/// Append one ANSI-C escape at `index`, returning the offset that follows it.
///
/// A `\c` with no following byte is no escape: bash keeps both bytes.
fn decode_ansi_c_escape(bytes: &[u8], index: usize, word: &mut Vec<u8>) -> Option<usize> {
    let escaped = *bytes.get(index + 1)?;
    let simple = match escaped {
        b'a' => Some(7),
        b'b' => Some(8),
        b'e' | b'E' => Some(27),
        b'f' => Some(12),
        b'n' => Some(b'\n'),
        b'r' => Some(b'\r'),
        b't' => Some(b'\t'),
        b'v' => Some(11),
        b'\\' => Some(b'\\'),
        b'\'' => Some(b'\''),
        b'"' => Some(b'"'),
        b'?' => Some(b'?'),
        _ => None,
    };
    if let Some(byte) = simple {
        word.push(byte);
        return Some(index + 2);
    }
    match escaped {
        b'0'..=b'7' => {
            let mut value = u32::from(escaped - b'0');
            let mut next = index + 2;
            let mut digits = 1;
            while digits < 3 {
                let Some(digit @ b'0'..=b'7') = bytes.get(next).copied() else {
                    break;
                };
                value = value * 8 + u32::from(digit - b'0');
                next += 1;
                digits += 1;
            }
            word.push(u8::try_from(value & 0xff).ok()?);
            Some(next)
        }
        b'x' => {
            let mut value = 0_u32;
            let mut next = index + 2;
            let mut digits = 0;
            while digits < 2 {
                let Some(digit) = bytes.get(next).copied().and_then(ascii_hex_value) else {
                    break;
                };
                value = value * 16 + u32::from(digit);
                next += 1;
                digits += 1;
            }
            if digits == 0 {
                word.extend_from_slice(b"\\x");
            } else {
                word.push(u8::try_from(value).ok()?);
            }
            Some(next)
        }
        b'u' | b'U' => {
            let maximum = if escaped == b'u' { 4 } else { 8 };
            let mut value = 0_u32;
            let mut next = index + 2;
            let mut digits = 0;
            while digits < maximum {
                let Some(digit) = bytes.get(next).copied().and_then(ascii_hex_value) else {
                    break;
                };
                value = value * 16 + u32::from(digit);
                next += 1;
                digits += 1;
            }
            if digits == 0 {
                word.extend_from_slice(&[b'\\', escaped]);
            } else {
                let character = char::from_u32(value)?;
                let mut encoded = [0_u8; 4];
                word.extend_from_slice(character.encode_utf8(&mut encoded).as_bytes());
            }
            Some(next)
        }
        b'c' => {
            let Some(control) = bytes.get(index + 2).copied() else {
                word.extend_from_slice(b"\\c");
                return Some(index + 2);
            };
            word.push(if control == b'?' { 127 } else { control & 0x1f });
            Some(index + 3)
        }
        _ => {
            word.extend_from_slice(&[b'\\', escaped]);
            Some(index + 2)
        }
    }
}

/// Hexadecimal value of one ASCII digit.
const fn ascii_hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Offset of the single quote closing an ANSI-C quote, before decoding it.
fn ansi_c_quote_end(bytes: &[u8], start_after_quote: usize) -> Option<usize> {
    let mut index = start_after_quote;
    while index < bytes.len() {
        match bytes[index] {
            b'\\' => {
                if index + 1 >= bytes.len() {
                    return None;
                }
                index += 2;
            }
            b'\'' => return Some(index),
            _ => index += 1,
        }
    }
    None
}

/// Offset just past the single quote that closes the one at `start - 1`.
fn single_quote_end(bytes: &[u8], start: usize, end: usize, ansi_c: bool) -> usize {
    if ansi_c {
        return ansi_c_quote_end(&bytes[..end], start).map_or(end, |quote| quote + 1);
    }
    let mut index = start;
    while index < end {
        match bytes[index] {
            b'\'' => return index + 1,
            _ => index += 1,
        }
    }
    end
}

/// Offset just past the backtick that closes the one at `start - 1`.
fn backtick_end(bytes: &[u8], start: usize, end: usize) -> usize {
    let mut index = start;
    while index < end {
        match bytes[index] {
            b'\\' => index += 2,
            b'`' => return index + 1,
            _ => index += 1,
        }
    }
    end
}

/// Offset just past the double quote that closes the one at `start - 1`;
/// substitutions inside the quoted text are scanned for clobber bars.
fn double_quote_end(bytes: &[u8], start: usize, end: usize, bars: &mut Vec<usize>) -> usize {
    let mut index = start;
    while index < end {
        let next_spliced = next_spliced(bytes, index + 1, end);
        match (bytes[index], next_spliced) {
            (b'\\', _) => index += 2,
            (b'"', _) => return index + 1,
            (b'$', Some((b'(', open))) => {
                index = substitution_end(bytes, open + 1, end, bars);
            }
            (b'`', _) => index = backtick_end(bytes, index + 1, end),
            _ => index += 1,
        }
    }
    end
}

/// Offset just past the `)` that closes the `$(` before `start`, without
/// collecting clobber bars.
fn substitution_close(bytes: &[u8], start: usize, end: usize) -> usize {
    let mut ignored = Vec::new();
    substitution_end(bytes, start, end, &mut ignored)
}

/// Offset just past the `}` that closes the `${` before `start`.
fn param_expansion_end(bytes: &[u8], start: usize, end: usize) -> usize {
    let mut index = start;
    let mut depth = 1_usize;
    let mut ignored = Vec::new();
    while index < end {
        let next_spliced = next_spliced(bytes, index + 1, end);
        match (bytes[index], next_spliced) {
            (b'\\', _) => index += 2,
            (b'$', Some((b'$', next))) => index = next + 1,
            (b'$', Some((b'\'', quote))) => {
                index = single_quote_end(bytes, quote + 1, end, true);
            }
            (b'$', Some((b'{', open))) => {
                depth += 1;
                index = open + 1;
            }
            (b'$', Some((b'(', open))) => {
                index = substitution_close(bytes, open + 1, end);
            }
            (b'\'', _) => index = single_quote_end(bytes, index + 1, end, false),
            (b'"', _) => index = double_quote_end(bytes, index + 1, end, &mut ignored),
            (b'`', _) => index = backtick_end(bytes, index + 1, end),
            (b'}', _) => {
                depth -= 1;
                index += 1;
                if depth == 0 {
                    return index;
                }
            }
            _ => index += 1,
        }
    }
    end
}

/// Offset just past the `)` that closes the `$(` before `start`; the body of
/// the substitution is scanned for clobber bars on the way.
fn substitution_end(bytes: &[u8], start: usize, end: usize, bars: &mut Vec<usize>) -> usize {
    let mut index = start;
    let mut depth = 1_usize;
    while index < end {
        let next_spliced = next_spliced(bytes, index + 1, end);
        match (bytes[index], next_spliced) {
            (b'\\', _) => index += 2,
            (b'$', Some((b'$', next))) => index = next + 1,
            (b'$', Some((b'\'', quote))) => {
                index = single_quote_end(bytes, quote + 1, end, true);
            }
            (b'$', Some((b'{', open))) => {
                index = param_expansion_end(bytes, open + 1, end);
            }
            (b'\'', _) => index = single_quote_end(bytes, index + 1, end, false),
            (b'"', _) => index = double_quote_end(bytes, index + 1, end, bars),
            (b'`', _) => index = backtick_end(bytes, index + 1, end),
            (b'(', _) => {
                depth += 1;
                index += 1;
            }
            (b')', _) => {
                depth -= 1;
                index += 1;
                if depth == 0 {
                    clobber_bars(bytes, start, index - 1, false, bars);
                    return index;
                }
            }
            _ => index += 1,
        }
    }
    clobber_bars(bytes, start, end, false, bars);
    end
}

/// Offsets of each `|` that belongs to a `>|` operator in `bytes[start..end]`.
///
/// Quoted text, comments and escaped characters are skipped, and a `$(...)`
/// or backtick substitution is scanned with its own quote state. The body of
/// a process substitution `<(...)` or `>(...)` is shell code too, and the
/// word it sits in stays open past its `)`: a `#` after it is no comment,
/// while the `)` of a subshell does start a new word. Parameter braces form
/// their own frames so their parentheses cannot close an outer shell frame.
/// Inside heredoc text only substitutions are shell code. A backslash-newline
/// right after `>` is no separator to bash, so the redirect stays pending
/// across it.
fn clobber_bars(bytes: &[u8], start: usize, end: usize, heredoc_text: bool, bars: &mut Vec<usize>) {
    enum Frame {
        Subshell,
        WordParen,
        ParamBrace,
    }

    let mut index = start;
    let mut after_redirect = false;
    let mut at_word_start = true;
    let mut frames = Vec::new();
    while index < end {
        let byte = bytes[index];
        if byte == b'\\' && bytes.get(index + 1) == Some(&b'\n') {
            index += 2;
            continue;
        }
        let next_spliced = next_spliced(bytes, index + 1, end);
        let word_start = at_word_start;
        at_word_start = false;
        match (byte, next_spliced) {
            (b'\\', _) => index += 2,
            (b'$', Some((b'$', next))) => index = next + 1,
            (b'$', Some((b'\'', quote))) if !heredoc_text => {
                index = single_quote_end(bytes, quote + 1, end, true);
            }
            (b'$', Some((b'{', open))) => {
                frames.push(Frame::ParamBrace);
                index = open + 1;
            }
            (b'$', Some((b'(', open))) => {
                index = substitution_end(bytes, open + 1, end, bars);
            }
            (b'`', _) => {
                let close = backtick_end(bytes, index + 1, end);
                clobber_bars(bytes, index + 1, close.saturating_sub(1), false, bars);
                index = close;
            }
            (b'\'', _) if !heredoc_text => {
                index = single_quote_end(bytes, index + 1, end, false);
            }
            (b'"', _) if !heredoc_text => {
                index = double_quote_end(bytes, index + 1, end, bars);
            }
            (b'#', _)
                if !heredoc_text
                    && word_start
                    && !matches!(frames.last(), Some(Frame::ParamBrace)) =>
            {
                index = newline_end(bytes, index, end);
                at_word_start = true;
            }
            (b'<' | b'>', Some((b'(', open))) if !heredoc_text => {
                frames.push(Frame::WordParen);
                at_word_start = true;
                index = open + 1;
            }
            (b'>', _) if !heredoc_text => {
                after_redirect = true;
                at_word_start = true;
                index += 1;
                continue;
            }
            (b'|', _) if !heredoc_text && after_redirect => {
                bars.push(index);
                at_word_start = true;
                index += 1;
            }
            (b'(', _) => {
                frames.push(if word_start {
                    Frame::Subshell
                } else {
                    Frame::WordParen
                });
                at_word_start = true;
                index += 1;
            }
            (b')', _) if matches!(frames.last(), Some(Frame::ParamBrace)) => {
                index += 1;
            }
            (b')', _) => {
                at_word_start = match frames.pop() {
                    Some(Frame::Subshell) | None => true,
                    Some(Frame::WordParen | Frame::ParamBrace) => false,
                };
                index += 1;
            }
            (b'}', _) if matches!(frames.last(), Some(Frame::ParamBrace)) => {
                frames.pop();
                at_word_start = false;
                index += 1;
            }
            (byte, _) if is_word_separator(byte) => {
                at_word_start = true;
                index += 1;
            }
            _ => index += 1,
        }
        after_redirect = false;
    }
}

/// A heredoc body and its terminator line.
struct HeredocBody {
    /// Offset of the first body line.
    start: usize,
    /// Offset just past the terminator line.
    end: usize,
    /// Whether the quoted or escaped delimiter makes the body literal text.
    literal: bool,
}

/// Whether `byte` ends an unquoted heredoc delimiter word.
const fn is_delimiter_word_end(byte: u8) -> bool {
    matches!(
        byte,
        b' ' | b'\t' | b'\n' | b';' | b'|' | b'&' | b'(' | b')' | b'<' | b'>'
    )
}

/// The heredoc opener at `at` (`<<`), if one starts there: its end offset,
/// whether leading tabs are stripped (`<<-`), the quote-stripped delimiter
/// word, and whether the delimiter makes the body literal.
fn heredoc_opener(command: &str, at: usize) -> Option<(usize, bool, String, bool)> {
    let bytes = command.as_bytes();
    let (b'<', second) = next_spliced(bytes, at + 1, bytes.len())? else {
        return None;
    };
    let mut index = second + 1;
    let strip_tabs = next_spliced(bytes, index, bytes.len()).is_some_and(|(byte, _)| byte == b'-');
    if strip_tabs {
        let (_, dash) = next_spliced(bytes, index, bytes.len())?;
        index = dash + 1;
    }
    while let Some(byte) = bytes.get(index).copied() {
        if matches!(byte, b' ' | b'\t') {
            index += 1;
        } else if byte == b'\\' && bytes.get(index + 1) == Some(&b'\n') {
            index += 2;
        } else {
            break;
        }
    }
    let start = index;
    let mut word = Vec::new();
    let mut literal = false;
    while let Some(byte) = bytes.get(index).copied() {
        match byte {
            b'\\' => {
                let escaped = *bytes.get(index + 1)?;
                if escaped == b'\n' {
                    index += 2;
                    continue;
                }
                literal = true;
                word.push(escaped);
                index += 2;
            }
            b'$' => match next_spliced(bytes, index + 1, bytes.len()) {
                Some((b'$', next)) => {
                    word.extend_from_slice(b"$$");
                    index = next + 1;
                }
                Some((b'"', _)) => {
                    literal = true;
                    index += 1;
                }
                Some((b'\'', quote)) => {
                    literal = true;
                    let raw_start = quote + 1;
                    let close = ansi_c_quote_end(bytes, raw_start)?;
                    let raw = &bytes[raw_start..close];
                    let mut raw_index = 0;
                    while raw_index < raw.len() {
                        match raw[raw_index] {
                            0 => break,
                            b'\n' => return None,
                            b'\\' => {
                                let mut decoded = Vec::new();
                                raw_index = decode_ansi_c_escape(raw, raw_index, &mut decoded)?;
                                if let Some(nul) = decoded.iter().position(|byte| *byte == 0) {
                                    word.extend_from_slice(&decoded[..nul]);
                                    break;
                                }
                                word.extend_from_slice(&decoded);
                            }
                            current => {
                                word.push(current);
                                raw_index += 1;
                            }
                        }
                    }
                    index = close + 1;
                }
                _ => {
                    word.push(b'$');
                    index += 1;
                }
            },
            quote @ (b'\'' | b'"') => {
                literal = true;
                index += 1;
                loop {
                    let current = *bytes.get(index)?;
                    if current == b'\n' {
                        return None;
                    }
                    if current == quote {
                        index += 1;
                        break;
                    }
                    if quote == b'"' && current == b'\\' {
                        let escaped = *bytes.get(index + 1)?;
                        if escaped == b'\n' {
                            index += 2;
                            continue;
                        }
                        if matches!(escaped, b'$' | b'`' | b'"' | b'\\') {
                            word.push(escaped);
                        } else {
                            word.extend_from_slice(&[current, escaped]);
                        }
                        index += 2;
                    } else {
                        word.push(current);
                        index += 1;
                    }
                }
            }
            byte if is_delimiter_word_end(byte) => break,
            _ => {
                word.push(byte);
                index += 1;
            }
        }
    }
    if index == start {
        return None;
    }
    Some((index, strip_tabs, String::from_utf8(word).ok()?, literal))
}

/// Offset of the first line at or after `resume` that terminates a heredoc
/// with delimiter `word` (leading tabs allowed when `strip_tabs`).
fn terminator_offset(
    lines: &[(usize, &str)],
    word: &str,
    strip_tabs: bool,
    resume: usize,
) -> Option<usize> {
    lines.iter().find_map(|(offset, text)| {
        let matches = *text == word
            || (strip_tabs
                && text
                    .strip_prefix('\t')
                    .is_some_and(|rest| rest.trim_start_matches('\t') == word));
        (matches && *offset >= resume).then_some(*offset)
    })
}

/// Record the first `<<` at or after `from` that lies in shell code, skipping
/// comments, single- and double-quoted text, and backslash escapes. The bodies
/// of `$(...)` and backtick substitutions are shell code and are searched too.
fn next_code_opener(bytes: &[u8], from: usize) -> Option<usize> {
    let mut found = None;
    scan_code_opener(bytes, 0, bytes.len(), from, &mut found);
    found
}

/// Search `bytes[start..end]` as shell code for a heredoc opener at or after
/// `from`, recording the first one in `found`.
///
/// The body of `$(...)`, `<(...)` and `>(...)` is shell code that leaves the
/// word around it open, so a `#` after it is no comment. So does a `))` that
/// closes an arithmetic expansion `$((`, while one that closes a word-start
/// `((` command starts a new word, where `#` opens a comment.
fn scan_code_opener(
    bytes: &[u8],
    start: usize,
    end: usize,
    from: usize,
    found: &mut Option<usize>,
) {
    let mut index = start;
    let mut arithmetic_depth = 0_usize;
    let mut bracket_depth = 0_usize;
    let mut paren_ends_word: Vec<bool> = Vec::new();
    let mut at_word_start = true;
    while index < end {
        if bytes[index] == b'\\' && bytes.get(index + 1) == Some(&b'\n') {
            index += 2;
            continue;
        }
        let next_token = next_spliced(bytes, index + 1, end);
        if arithmetic_depth == 0
            && bracket_depth == 0
            && index >= from
            && bytes[index] == b'<'
            && next_token.is_some_and(|(byte, _)| byte == b'<')
        {
            *found = Some(index);
            return;
        }
        if bytes[index] == b'$' {
            if let Some((b'(', first)) = next_token
                && let Some((b'(', second)) = next_spliced(bytes, first + 1, end)
            {
                arithmetic_depth += 2;
                paren_ends_word.extend([false; 2]);
                at_word_start = false;
                index = second + 1;
                continue;
            }
            if let Some((b'[', open)) = next_token {
                bracket_depth += 1;
                at_word_start = false;
                index = open + 1;
                continue;
            }
        }
        if arithmetic_depth == 0
            && bracket_depth == 0
            && bytes[index] == b'('
            && let Some((b'(', open)) = next_token
        {
            arithmetic_depth = 2;
            paren_ends_word.extend([at_word_start; 2]);
            at_word_start = false;
            index = open + 1;
            continue;
        }
        let word_start = at_word_start;
        at_word_start = false;
        match (bytes[index], next_token) {
            (b'\\', _) => index += 2,
            (b'$', Some((b'$', next))) => index = next + 1,
            (b'$', Some((b'\'', quote))) => {
                index = single_quote_end(bytes, quote + 1, end, true);
            }
            (b'$', Some((b'{', open))) => {
                index = param_expansion_end(bytes, open + 1, end);
            }
            (b'\'', _) => index = single_quote_end(bytes, index + 1, end, false),
            (b'"', _) => index = scan_double_quote_opener(bytes, index + 1, end, from, found),
            (b'`', _) => {
                let close = backtick_end(bytes, index + 1, end);
                scan_code_opener(bytes, index + 1, close.saturating_sub(1), from, found);
                index = close;
            }
            (b'$' | b'<' | b'>', Some((b'(', open))) => {
                let close = substitution_close(bytes, open + 1, end);
                scan_code_opener(bytes, open + 1, close.saturating_sub(1), from, found);
                index = close;
            }
            (b'[', _) if bracket_depth > 0 => {
                bracket_depth += 1;
                index += 1;
            }
            (b']', _) if bracket_depth > 0 => {
                bracket_depth -= 1;
                index += 1;
            }
            (b'(', _) if arithmetic_depth > 0 => {
                arithmetic_depth += 1;
                paren_ends_word.push(false);
                index += 1;
            }
            (b')', _) if arithmetic_depth > 0 => {
                arithmetic_depth -= 1;
                at_word_start = paren_ends_word.pop().unwrap_or(true);
                index += 1;
            }
            (b'(', _) => {
                paren_ends_word.push(word_start);
                at_word_start = true;
                index += 1;
            }
            (b')', _) => {
                at_word_start = paren_ends_word.pop().unwrap_or(true);
                index += 1;
            }
            (b'#', _) if word_start => {
                index = newline_end(bytes, index, end);
                at_word_start = true;
            }
            (byte, _) if is_word_separator(byte) => {
                at_word_start = true;
                index += 1;
            }
            _ => index += 1,
        }
        if found.is_some() {
            return;
        }
    }
}

/// Offset just past the `"` that closes the one at `start - 1`, searching only
/// the substitutions inside the quoted text for a heredoc opener.
fn scan_double_quote_opener(
    bytes: &[u8],
    start: usize,
    end: usize,
    from: usize,
    found: &mut Option<usize>,
) -> usize {
    let mut index = start;
    while index < end {
        let next_token = next_spliced(bytes, index + 1, end);
        if bytes[index] == b'$'
            && let Some((b'(', first)) = next_token
            && let Some((b'(', second)) = next_spliced(bytes, first + 1, end)
        {
            index = substitution_close(bytes, second, end);
            continue;
        }
        match (bytes[index], next_token) {
            (b'\\', _) => index += 2,
            (b'"', _) => return index + 1,
            (b'`', _) => {
                let close = backtick_end(bytes, index + 1, end);
                scan_code_opener(bytes, index + 1, close.saturating_sub(1), from, found);
                index = close;
            }
            (b'$', Some((b'(', open))) => {
                let close = substitution_close(bytes, open + 1, end);
                scan_code_opener(bytes, open + 1, close.saturating_sub(1), from, found);
                index = close;
            }
            _ => index += 1,
        }
        if found.is_some() {
            return end;
        }
    }
    end
}

/// Blank every byte in `masked[start..end]` except newlines.
fn blank_non_newlines(masked: &mut [u8], start: usize, end: usize) {
    for byte in &mut masked[start..end] {
        if *byte != b'\n' {
            *byte = b' ';
        }
    }
}

/// Blank a heredoc body in `masked` so its text cannot change the lexical
/// context after it. A literal body is text throughout; an unquoted body keeps
/// the `$(...)` and backtick substitutions that stay shell code.
fn mask_heredoc_body(bytes: &[u8], body: &HeredocBody, masked: &mut [u8]) {
    if body.literal {
        blank_non_newlines(masked, body.start, body.end);
        return;
    }
    let mut index = body.start;
    while index < body.end {
        let next_spliced = next_spliced(bytes, index + 1, body.end);
        match (bytes[index], next_spliced) {
            (b'\\', _) => {
                masked[index] = b' ';
                if index + 1 < body.end && bytes[index + 1] != b'\n' {
                    masked[index + 1] = b' ';
                }
                index += 2;
            }
            (b'$', Some((b'(', open))) => {
                index = substitution_close(bytes, open + 1, body.end);
            }
            (b'`', _) => index = backtick_end(bytes, index + 1, body.end),
            (b'\n', _) => index += 1,
            _ => {
                masked[index] = b' ';
                index += 1;
            }
        }
    }
}

/// Locate every heredoc body that has its terminator line, wherever the opener
/// stands (`"$(cat <<'EOF'` too), by the lines that equal the delimiter.
///
/// Only `<<` in shell code opens a body: a comment, an ordinary quoted string
/// or an escaped `<` never does, while one inside a `$(...)` or backtick
/// substitution does. Located bodies are blanked in the scanned copy, so a
/// quote or a `<<` inside one cannot affect the lines around it.
fn heredoc_bodies(command: &str) -> Vec<HeredocBody> {
    if !command.contains('<') {
        return Vec::new();
    }
    let bytes = command.as_bytes();
    let mut masked = bytes.to_vec();
    let mut at = 0_usize;
    let lines: Vec<(usize, &str)> = command
        .split('\n')
        .map(|text| {
            let entry = (at, text);
            at += text.len() + 1;
            entry
        })
        .collect();
    let mut bodies: Vec<HeredocBody> = Vec::new();
    let mut header_end: Option<usize> = None;
    let mut resume = 0_usize;
    let mut index = 0_usize;
    while let Some(opener_at) = next_code_opener(&masked, index) {
        index = opener_at + 2;
        if opener_at > 0 && bytes[opener_at - 1] == b'<' {
            continue;
        }
        let Some((end, strip_tabs, word, literal)) = heredoc_opener(command, opener_at) else {
            continue;
        };
        if header_end.is_none_or(|line_end| opener_at > line_end) {
            if opener_at < resume {
                continue;
            }
            let Some(newline) = command[end..].find('\n').map(|offset| end + offset) else {
                break;
            };
            header_end = Some(newline);
            resume = newline + 1;
        }
        if let Some(found) = terminator_offset(&lines, &word, strip_tabs, resume) {
            let terminator_end = newline_end(bytes, found, bytes.len());
            let body = HeredocBody {
                start: resume,
                end: terminator_end,
                literal,
            };
            mask_heredoc_body(bytes, &body, &mut masked);
            bodies.push(body);
            resume = terminator_end;
        }
    }
    bodies
}

/// Spell bash's noclobber-overriding `>|` as `>`, the form every redirect rule
/// anchors on.
///
/// Only an operator the shell would act on is rewritten: quoted text,
/// comments, an escaped `\>` and literal heredoc bodies stay as they are. A
/// backslash-newline between `>` and `|` is no separator to bash, so it is
/// followed. Heredoc bodies are located by their terminator line and scanned on
/// their own, so their text never changes the quote state outside them, and
/// only the substitutions inside one count.
#[must_use]
pub fn clobber_as_plain_redirect(command: &str) -> String {
    if !command.contains('>') || !command.contains('|') {
        return command.to_owned();
    }
    let bytes = command.as_bytes();
    let bodies = heredoc_bodies(command);
    let mut bars: Vec<usize> = Vec::new();
    let mut outside = bytes.to_vec();
    for body in &bodies {
        for byte in &mut outside[body.start..body.end] {
            if *byte != b'\n' {
                *byte = b' ';
            }
        }
        if !body.literal {
            clobber_bars(bytes, body.start, body.end, true, &mut bars);
        }
    }
    clobber_bars(&outside, 0, outside.len(), false, &mut bars);
    if bars.is_empty() {
        return command.to_owned();
    }
    bars.sort_unstable();
    bars.dedup();
    let mut plain = String::with_capacity(command.len() - bars.len());
    let mut cursor = 0_usize;
    for at in bars {
        plain.push_str(&command[cursor..at]);
        cursor = at + 1;
    }
    plain.push_str(&command[cursor..]);
    plain
}

/// Each source, then its copy with `>|` spelled `>` when that differs, so a
/// clobbering write goes through every pass a plain one does. The copy is
/// scanned in addition, never instead.
#[must_use]
pub fn with_plain_redirects<I, S>(sources: I) -> Vec<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut variants: Vec<String> = Vec::new();
    for source in sources {
        let source = source.as_ref();
        variants.push(source.to_owned());
        let plain = clobber_as_plain_redirect(source);
        if plain != source {
            variants.push(plain);
        }
    }
    variants
}

/// Shells whose `-c` carries a command string.
const SHELL_NAMES: [&str; 10] = [
    "sh", "bash", "zsh", "dash", "ksh", "ash", "csh", "tcsh", "fish", "pwsh",
];

/// Whether the `-c` token ending at `dash_c_end` belongs to a shell command
/// word, looking back over the options between them.
fn shell_precedes(bytes: &[u8], dash_c_end: usize) -> bool {
    let mut end = dash_c_end;
    loop {
        while end > 0 && bytes[end - 1] == b' ' {
            end -= 1;
        }
        let start = bytes[..end]
            .iter()
            .rposition(|byte| *byte == b' ')
            .map_or(0, |at| at + 1);
        let Some(word) = std::str::from_utf8(&bytes[start..end]).ok() else {
            return false;
        };
        let name = word.rsplit('/').next().unwrap_or(word);
        if SHELL_NAMES.contains(&name) {
            return true;
        }
        if !word.starts_with('-') {
            return false;
        }
        end = start;
    }
}

/// Offset of the quote that closes the one at `start - 1`, skipping the
/// backslash escapes a double-quoted string allows.
fn quoted_close(bytes: &[u8], start: usize, quote: u8) -> Option<usize> {
    let mut index = start;
    while index < bytes.len() {
        match bytes[index] {
            b'\\' if quote == b'"' => index += 2,
            byte if byte == quote => return Some(index),
            _ => index += 1,
        }
    }
    None
}

/// The command strings handed to a shell's `-c` option, for the detection
/// passes that unwrap shell carriers.
#[must_use]
pub fn shell_dash_c_payloads(command: &str) -> Vec<String> {
    let bytes = command.as_bytes();
    let mut payloads: Vec<String> = Vec::new();
    let mut index = 0_usize;
    while let Some(at) = bytes[index..]
        .windows(2)
        .position(|pair| pair[0] == b'-' && pair[1] == b'c')
        .map(|offset| index + offset)
    {
        index = at + 2;
        let bounded = (at == 0 || bytes[at - 1] == b' ') && bytes.get(at + 2) == Some(&b' ');
        if !bounded || !shell_precedes(bytes, at) {
            continue;
        }
        let mut quote_at = at + 2;
        while bytes.get(quote_at) == Some(&b' ') {
            quote_at += 1;
        }
        let Some(quote) = bytes
            .get(quote_at)
            .copied()
            .filter(|quote| matches!(quote, b'\'' | b'"'))
        else {
            continue;
        };
        let Some(close) = quoted_close(bytes, quote_at + 1, quote) else {
            continue;
        };
        let payload = String::from_utf8_lossy(&bytes[quote_at + 1..close]).replace("\\\"", "\"");
        payloads.push(payload);
    }
    payloads
}

/// Inherited repo-location variables that pin every `git` in a child to the
/// launcher's repository, whatever its working directory.
pub const GIT_REPO_LOCATION_ENV: [&str; 6] = [
    "GIT_DIR",
    "GIT_COMMON_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
];

/// Whether `key` names a repo-location variable. The lookup is case-folded on
/// Windows, whose environment block is case-insensitive.
#[must_use]
pub fn is_git_repo_location_env_key(key: &str, case_insensitive: bool) -> bool {
    GIT_REPO_LOCATION_ENV
        .iter()
        .any(|name| *name == key || (case_insensitive && name.eq_ignore_ascii_case(key)))
}

/// Drop the repo-location variables from `env`, in place.
///
/// They are dropped from the inherited base only: a caller's explicit
/// environment still sets them. `GIT_EDITOR`, `GIT_AUTHOR_*`, `GIT_CONFIG_*`
/// and the rest are user preferences and pass through.
pub fn strip_git_repo_location_env(env: &mut BTreeMap<String, String>) {
    let case_insensitive = cfg!(windows);
    env.retain(|key, _| !is_git_repo_location_env_key(key, case_insensitive));
}

/// True when a call's `device` value means the agent's own machine: the default.
///
/// Dispatch drops such a key before the handler runs, so it is never part of
/// the call. `None` is an absent key.
#[must_use]
pub fn is_agent_device(device: Option<&Value>) -> bool {
    match device {
        None | Some(Value::Null) => true,
        Some(Value::String(name)) => name.is_empty() || name == "agent",
        _ => false,
    }
}

/// The arguments as the terminal handler sees them: a default `device` is
/// dropped, since dispatch strips it before the handler runs. Any other
/// difference between two argument sets is still a difference.
#[must_use]
pub fn prepared_args_view(args: &Value) -> Cow<'_, Value> {
    let Some(device) = args.get("device") else {
        return Cow::Borrowed(args);
    };
    if !is_agent_device(Some(device)) {
        return Cow::Borrowed(args);
    }
    let Some(object) = args.as_object() else {
        return Cow::Borrowed(args);
    };
    let mut view = serde_json::Map::new();
    for (key, value) in object {
        if key != "device" {
            view.insert(key.clone(), value.clone());
        }
    }
    Cow::Owned(Value::Object(view))
}

/// Whether the arguments dispatched to the terminal handler are the ones the
/// approval was prepared for.
///
/// Dispatch strips a default `device` (`"agent"`, empty or null) before the
/// handler runs, so a prepared snapshot that spelled the default out reaches the
/// guard without that key. Both sides are compared in that shape; every other
/// change still refuses the command.
#[must_use]
pub fn prepared_terminal_args_match(prepared: &Value, dispatched: &Value) -> bool {
    prepared_args_view(prepared) == prepared_args_view(dispatched)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::{
        clobber_as_plain_redirect, decode_ansi_c_escape, heredoc_bodies, heredoc_opener,
        is_agent_device, is_git_repo_location_env_key, prepared_terminal_args_match,
        shell_dash_c_payloads, strip_git_repo_location_env, with_plain_redirects,
    };
    use std::collections::BTreeMap;

    use serde_json::{Value, json};

    #[test]
    fn a_clobber_redirect_is_spelled_as_a_plain_redirect() {
        let cases = [
            (
                "echo k >| ~/.ssh/authorized_keys",
                "echo k > ~/.ssh/authorized_keys",
            ),
            ("date >|'/etc/hosts'", "date >'/etc/hosts'"),
            ("echo x >\\\n| /etc/sudoers", "echo x >\\\n /etc/sudoers"),
            ("cat f >| /dev/sda", "cat f > /dev/sda"),
            ("cat f >\\\n| /dev/sda", "cat f >\\\n /dev/sda"),
            (
                "echo \"$(cat f >| /dev/sda)\"",
                "echo \"$(cat f > /dev/sda)\"",
            ),
            (
                "cat > n.md <<EOF\ndon't\nEOF\necho k >| ~/.ssh/authorized_keys",
                "cat > n.md <<EOF\ndon't\nEOF\necho k > ~/.ssh/authorized_keys",
            ),
            (
                "cat > n.md <<EOF\ndon't\nEOF\ncat f >| /dev/sda",
                "cat > n.md <<EOF\ndon't\nEOF\ncat f > /dev/sda",
            ),
            (
                "cat > n.md <<'EOF' && echo ok\nit's\nEOF\necho k >| ~/.bashrc",
                "cat > n.md <<'EOF' && echo ok\nit's\nEOF\necho k > ~/.bashrc",
            ),
            (
                "git commit -m \"$(cat <<'EOF'\n5\" it's\nEOF\n)\"\necho k >| ~/.bashrc",
                "git commit -m \"$(cat <<'EOF'\n5\" it's\nEOF\n)\"\necho k > ~/.bashrc",
            ),
            (
                "x=$(cat <<'EOF'\nit's\nEOF\ncat f >| /dev/sda)",
                "x=$(cat <<'EOF'\nit's\nEOF\ncat f > /dev/sda)",
            ),
            (
                "cat <<EOF\n$(cat f >| /dev/sda)\nEOF",
                "cat <<EOF\n$(cat f > /dev/sda)\nEOF",
            ),
        ];
        for (command, plain) in cases {
            assert_eq!(clobber_as_plain_redirect(command), plain, "{command}");
        }
    }

    #[test]
    fn composite_quoted_heredoc_delimiters_mask_literal_bodies() {
        for delimiter in [r#"E"O"F"#, "E'O'F", r"E\OF"] {
            let command = format!("cat <<{delimiter}\n'\nEOF\necho k >| ~/.ssh/authorized_keys");
            let plain = format!("cat <<{delimiter}\n'\nEOF\necho k > ~/.ssh/authorized_keys");
            assert_eq!(clobber_as_plain_redirect(&command), plain, "{command}");
        }
    }

    #[test]
    fn a_heredoc_opener_in_a_comment_or_quoted_text_is_not_a_body() {
        for (command, plain) in [
            (
                "# <<EOF\necho k >| ~/.ssh/authorized_keys\nEOF",
                "# <<EOF\necho k > ~/.ssh/authorized_keys\nEOF",
            ),
            (
                "echo '<<EOF'\necho k >| ~/.ssh/authorized_keys\nEOF",
                "echo '<<EOF'\necho k > ~/.ssh/authorized_keys\nEOF",
            ),
            (
                "echo \"<<EOF\"\necho k >| ~/.ssh/authorized_keys\nEOF",
                "echo \"<<EOF\"\necho k > ~/.ssh/authorized_keys\nEOF",
            ),
        ] {
            assert_eq!(clobber_as_plain_redirect(command), plain, "{command}");
        }
    }

    #[test]
    fn a_hash_inside_a_word_is_no_comment() {
        for command in [
            "echo a}b#x >| ~/.bashrc",
            "echo a{b}c#x >| ~/.bashrc",
            "echo <(printf x)#y >| ~/.bashrc",
            "echo >(printf x)#y >| ~/.bashrc",
            "echo <\\\n(printf x)#y >| ~/.bashrc",
            "echo $((1))#x >| ~/.bashrc",
        ] {
            let plain = command.replacen(">| ~/.bashrc", "> ~/.bashrc", 1);
            assert_eq!(clobber_as_plain_redirect(command), plain, "{command}");
        }
    }

    #[test]
    fn a_clobber_redirect_inside_a_process_substitution_is_a_write() {
        for (command, plain) in [
            ("echo <(echo k >| ~/.bashrc)", "echo <(echo k > ~/.bashrc)"),
            ("echo >(echo k >| ~/.bashrc)", "echo >(echo k > ~/.bashrc)"),
            ("x=$(cat <(echo k >| f))", "x=$(cat <(echo k > f))"),
            ("echo \"<(echo k >| f)\"", "echo \"<(echo k >| f)\""),
            (
                "cat <<EOF\n<(echo k >| /dev/sda)\nEOF",
                "cat <<EOF\n<(echo k >| /dev/sda)\nEOF",
            ),
        ] {
            assert_eq!(clobber_as_plain_redirect(command), plain, "{command}");
        }
    }

    #[test]
    fn a_word_element_before_a_hash_keeps_a_heredoc_opener_in_code() {
        for command in [
            "echo <(printf x)#x <<'EOF'\ndon't\nEOF\necho k >| ~/.bashrc",
            "echo >(printf x)#x <<'EOF'\ndon't\nEOF\necho k >| ~/.bashrc",
            "echo $((1))#x <<'EOF'\ndon't\nEOF\necho k >| ~/.bashrc",
        ] {
            let plain = command.replacen("echo k >|", "echo k >", 1);
            assert_eq!(clobber_as_plain_redirect(command), plain, "{command}");
        }
    }

    #[test]
    fn arithmetic_shifts_are_not_heredoc_openers() {
        for arithmetic in [
            "((1<<2))",
            "$((1<<2))",
            "$[1<<2]",
            "$[[1][0]<<2]",
            "((1 + (2<<3)))",
            "$((1 + (2<<3)))",
            "\"$((1<<2))\"",
        ] {
            let command = format!("{arithmetic}\necho k >| ~/.bashrc\n2");
            let plain = format!("{arithmetic}\necho k > ~/.bashrc\n2");
            assert_eq!(clobber_as_plain_redirect(&command), plain, "{command}");
        }
    }

    #[test]
    fn an_arithmetic_command_ends_its_word_before_a_comment() {
        for (command, plain) in [
            (
                "((1))#x <<'EOF'\ncp x y >| /dev/sda\nEOF\necho k >| ~/.bashrc",
                "((1))#x <<'EOF'\ncp x y > /dev/sda\nEOF\necho k > ~/.bashrc",
            ),
            (
                "((1))#x\necho k >| ~/.bashrc",
                "((1))#x\necho k > ~/.bashrc",
            ),
        ] {
            assert_eq!(clobber_as_plain_redirect(command), plain, "{command}");
        }
    }

    #[test]
    fn ansi_c_quote_escapes_do_not_expose_a_heredoc_opener() {
        assert_eq!(
            clobber_as_plain_redirect("printf '%s\\n' $'it\\'s <<EOF'\necho k >| ~/.bashrc\nEOF"),
            "printf '%s\\n' $'it\\'s <<EOF'\necho k > ~/.bashrc\nEOF"
        );
    }

    #[test]
    fn pid_expansion_is_consumed_before_a_following_quote() {
        assert_eq!(
            clobber_as_plain_redirect("printf '%s\\n' $$'a\\'b'c'\necho k >| ~/.bashrc"),
            "printf '%s\\n' $$'a\\'b'c'\necho k > ~/.bashrc"
        );
    }

    #[test]
    fn ansi_c_quoted_heredoc_delimiters_mask_literal_bodies() {
        for (delimiter, terminator) in [
            ("$'EOF'", "EOF"),
            (r"$'E\x4fF'", "EOF"),
            (r"$'E\117F'", "EOF"),
            (r"$'E\tOF'", "E\tOF"),
            (r"$'E\'OF'", "E'OF"),
        ] {
            let command =
                format!("cat <<{delimiter}\ndon't >| /dev/sda\n{terminator}\necho k >| ~/.bashrc");
            let plain = command.replacen("echo k >|", "echo k >", 1);
            assert_eq!(clobber_as_plain_redirect(&command), plain, "{command}");
        }
    }

    #[test]
    fn ansi_c_nul_truncates_heredoc_delimiters() {
        for escape in [r"\0x", r"\x00x", r"\u0000x", r"\U00000000x", r"\c@x"] {
            let command = format!("cat <<$'EOF{escape}'\ndon't\nEOF\necho k >| ~/.bashrc");
            let plain = command.replacen("echo k >|", "echo k >", 1);
            assert_eq!(clobber_as_plain_redirect(&command), plain, "{command}");
        }
    }

    #[test]
    fn ansi_c_post_nul_delimiters_allow_newlines_and_invalid_escapes() {
        for command in [
            "cat <<$'EOF\\0x\ny'\ndon't\nEOF\necho k >| ~/.bashrc",
            "cat <<$'EOF\\0\\U00110000'\ndon't\nEOF\necho k >| ~/.bashrc",
        ] {
            let plain = command.replacen("echo k >|", "echo k >", 1);
            assert_eq!(clobber_as_plain_redirect(command), plain, "{command}");
        }
    }

    #[test]
    fn a_control_escape_before_the_closing_quote_stays_literal() {
        for (delimiter, terminator) in [("$'EOF\\0\\c'", "EOF"), ("$'EOF\\c'", "EOF\\c")] {
            let command = format!("cat <<{delimiter}\ndon't\n{terminator}\necho k >| ~/.bashrc");
            let plain = command.replacen("echo k >|", "echo k >", 1);
            assert_eq!(clobber_as_plain_redirect(&command), plain, "{command}");
        }
    }

    #[test]
    fn ansi_c_quote_boundaries_precede_control_and_nul_decoding() {
        for command in [
            "cat <<$'EOF\\0\\c\\''\ndon't\nEOF\necho k >| ~/.bashrc",
            "cat <<$'EOF\\c\\''\ndon't\nEOF\x1c'\necho k >| ~/.bashrc",
        ] {
            let plain = command.replacen("echo k >|", "echo k >", 1);
            assert_eq!(clobber_as_plain_redirect(command), plain, "{command}");
        }
    }

    #[test]
    fn parameter_expansion_parentheses_do_not_close_shell_substitutions() {
        for command in [
            "echo <(echo ${x%)})#y >| ~/.bashrc",
            "echo $(echo ${x%)})#y >| ~/.bashrc",
            "echo ${x:-$(echo k >| ~/.bashrc)}",
        ] {
            let plain = command.replacen(">| ~/.bashrc", "> ~/.bashrc", 1);
            assert_eq!(clobber_as_plain_redirect(command), plain, "{command}");
        }
    }

    #[test]
    fn only_word_start_parentheses_end_their_word() {
        for command in [
            "a=(1 2)#x >| ~/.bashrc",
            "a=(1 2)#x <<'EOF'\ndon't\nEOF\necho k >| ~/.bashrc",
            "(echo a)# <<'EOF'\nbody\necho k >| ~/.bashrc\nEOF",
        ] {
            let plain = command.replacen(">| ~/.bashrc", "> ~/.bashrc", 1);
            assert_eq!(clobber_as_plain_redirect(command), plain, "{command}");
        }
    }

    #[test]
    fn an_unmatched_case_parenthesis_allows_a_following_comment() {
        let command = "x=a\ncase $x in\na)# <<'EOF'\necho k >| ~/.bashrc\nEOF\nesac";
        let plain = command.replacen("echo k >|", "echo k >", 1);
        assert_eq!(clobber_as_plain_redirect(command), plain);
    }

    #[test]
    fn parameter_braces_do_not_create_comments_or_brace_nesting() {
        for command in ["echo ${x:- #} >| ~/.bashrc", "echo ${x:-{a,b}>| ~/.bashrc"] {
            let plain = command.replacen(">| ~/.bashrc", "> ~/.bashrc", 1);
            assert_eq!(clobber_as_plain_redirect(command), plain, "{command}");
        }
    }

    #[test]
    fn punctuation_after_a_quoted_heredoc_delimiter_stays_in_the_word() {
        let command = "cat <<$'EOF'#\nbody\nEOF#\necho k >| ~/.bashrc\nEOF";
        let plain = command.replacen("echo k >|", "echo k >", 1);
        assert_eq!(clobber_as_plain_redirect(command), plain);
    }

    #[test]
    fn ansi_c_backslash_newline_is_preserved_without_masking_a_body() {
        let raw = b"a\\\nb";
        let mut decoded = Vec::new();
        assert_eq!(decode_ansi_c_escape(raw, 1, &mut decoded), Some(3));
        assert_eq!(decoded, b"\\\n");

        let opener = "cat <<$'a\\\nb'";
        let (_, _, word, literal) = heredoc_opener(opener, 4).unwrap();
        assert_eq!(word.as_bytes(), b"a\\\nb");
        assert!(literal);

        let command = "cat <<$'a\\\nb'\ndon't\na\\\nb\necho k >| ~/.bashrc";
        assert!(heredoc_bodies(command).is_empty());
    }

    #[test]
    fn carriage_return_does_not_start_a_comment_word() {
        let command = "echo a\r#b <<'EOF'\ndon't\nEOF\necho k >| ~/.bashrc";
        let plain = command.replacen("echo k >|", "echo k >", 1);
        assert_eq!(clobber_as_plain_redirect(command), plain);
    }

    #[test]
    fn dollar_delimiters_match_bash_quote_removal() {
        for (delimiter, terminator) in [
            ("$$'EOF'", "$$EOF"),
            ("$$$'EOF'", "$$EOF"),
            ("$\\\n$'EOF'", "$$EOF"),
            ("$\"\"EOF", "EOF"),
            ("$\"EOF\"", "EOF"),
            ("$EOF", "$EOF"),
            ("$$EOF", "$$EOF"),
        ] {
            let command =
                format!("cat <<{delimiter}\ndon't >| /dev/sda\n{terminator}\necho k >| ~/.bashrc");
            let plain = command.replacen("echo k >|", "echo k >", 1);
            assert_eq!(clobber_as_plain_redirect(&command), plain, "{command}");
        }
    }

    #[test]
    fn comment_detection_tracks_line_splices_and_physical_newlines() {
        for (command, rewrite) in [
            (
                "printf x # c\\\n# <<'EOF'\nbody\necho k >| ~/.bashrc\nEOF",
                true,
            ),
            ("echo foo\\\n#x >| ~/.bashrc", true),
            ("echo foo\\\\\n#x >| ~/.bashrc", false),
            ("echo a # comment\\\n# also comment >| ~/.bashrc", false),
            (
                "echo foo\\\n#x <<'EOF'\ndon't\nEOF\necho k >| ~/.bashrc",
                true,
            ),
            (
                "echo foo\\\\\n#x <<'EOF'\ndon't\nEOF\necho k >| ~/.bashrc",
                false,
            ),
        ] {
            let plain = if rewrite {
                command.replacen(">| ~/.bashrc", "> ~/.bashrc", 1)
            } else {
                command.to_owned()
            };
            assert_eq!(clobber_as_plain_redirect(command), plain, "{command}");
        }
    }

    #[test]
    fn line_splices_do_not_change_shell_tokens() {
        for command in [
            "printf '%s\\n' $\\\n'a\\'b>|c'\necho k >| ~/.bashrc",
            ": $\\\n(\\\n(1<<2))\necho k >| ~/.bashrc\n2",
            "(\\\n(1<<2))\necho k >| ~/.bashrc\n2",
            ": $\\\n[1<<2]\necho k >| ~/.bashrc\n2",
            "cat <\\\n<E\\\nOF\ndon't >| /dev/sda\nEOF\necho k >| ~/.bashrc",
            "cat <<$\\\n'EOF'\ndon't >| /dev/sda\nEOF\necho k >| ~/.bashrc",
        ] {
            let plain = command.replacen("echo k >|", "echo k >", 1);
            assert_eq!(clobber_as_plain_redirect(command), plain, "{command}");
        }
    }

    #[test]
    fn a_quoted_heredoc_terminator_does_not_hide_later_redirects() {
        assert_eq!(
            clobber_as_plain_redirect(
                "cat <<\\'X <<'B'\nfirst\n'X\nsecond\nB\necho k >| ~/.bashrc"
            ),
            "cat <<\\'X <<'B'\nfirst\n'X\nsecond\nB\necho k > ~/.bashrc"
        );
    }

    #[test]
    fn a_real_heredoc_opener_inside_a_backtick_substitution_still_masks_its_body() {
        assert_eq!(
            clobber_as_plain_redirect("x=`cat <<'EOF'\nuse >| /dev/sda\nEOF\necho k >| ~/.bashrc`"),
            "x=`cat <<'EOF'\nuse >| /dev/sda\nEOF\necho k > ~/.bashrc`"
        );
    }

    #[test]
    fn clobber_characters_as_text_are_not_a_write() {
        let cases = [
            "grep -P '>| /etc/passwd' file",
            "echo '>| /dev/sda'",
            "ls # >| /dev/sda",
            "cat > n.md <<'EOF'\nuse >| /dev/sda\nEOF",
            "cat > n.md <<'EOF' && echo ok\ndon't use >| /dev/sda\nEOF",
            "bash -c \"echo '>| /dev/sda'\"",
        ];
        for command in cases {
            assert_eq!(clobber_as_plain_redirect(command), command, "{command}");
        }
        assert_eq!(
            clobber_as_plain_redirect("echo hi >| out.txt"),
            "echo hi > out.txt"
        );
        assert_eq!(
            with_plain_redirects(["echo k >| f", "echo k > f"]),
            ["echo k >| f", "echo k > f", "echo k > f"]
        );
    }

    #[test]
    fn a_shell_carrier_payload_gets_its_own_plain_copy() {
        assert_eq!(
            shell_dash_c_payloads("bash -c 'cat f >| /dev/sda'"),
            ["cat f >| /dev/sda"]
        );
        assert_eq!(
            with_plain_redirects(shell_dash_c_payloads("bash -c 'cat f >| /dev/sda'")),
            ["cat f >| /dev/sda", "cat f > /dev/sda"]
        );
        assert_eq!(
            with_plain_redirects(shell_dash_c_payloads("bash -c \"echo '>| /dev/sda'\"")),
            ["echo '>| /dev/sda'"]
        );
        assert!(shell_dash_c_payloads("ssh -c 'aes128-ctr' host").is_empty());
        assert_eq!(
            shell_dash_c_payloads("/bin/zsh -eu -c \"a \\\"b\\\" c\""),
            ["a \"b\" c"]
        );
    }

    #[test]
    fn an_inherited_git_repo_location_does_not_pin_a_child_git() {
        let mut env: BTreeMap<String, String> = [
            ("GIT_DIR", "/launcher/.git"),
            ("GIT_COMMON_DIR", "/launcher/.git"),
            ("GIT_WORK_TREE", "/launcher"),
            ("GIT_INDEX_FILE", "/launcher/.git/index"),
            ("GIT_OBJECT_DIRECTORY", "/launcher/.git/objects"),
            ("GIT_ALTERNATE_OBJECT_DIRECTORIES", "/launcher/.git/objects"),
            ("GIT_EDITOR", "true"),
            ("GIT_AUTHOR_NAME", "Ada"),
            ("GIT_CONFIG_GLOBAL", "/launcher/.gitconfig"),
        ]
        .into_iter()
        .map(|(key, value)| (key.to_owned(), value.to_owned()))
        .collect();
        strip_git_repo_location_env(&mut env);
        assert_eq!(
            env.keys().map(String::as_str).collect::<Vec<_>>(),
            ["GIT_AUTHOR_NAME", "GIT_CONFIG_GLOBAL", "GIT_EDITOR"]
        );
        assert!(is_git_repo_location_env_key("git_dir", true));
        assert!(!is_git_repo_location_env_key("git_dir", false));
        assert!(!is_git_repo_location_env_key("GIT_EDITOR", true));
    }

    #[test]
    fn an_explicit_default_device_is_not_a_changed_terminal_argument() {
        for default in [json!("agent"), json!(""), json!(null)] {
            assert!(is_agent_device(Some(&default)), "{default}");
            assert!(prepared_terminal_args_match(
                &json!({"command": "hostname", "device": default.clone()}),
                &json!({"command": "hostname"})
            ));
        }
        assert!(is_agent_device(None));
        assert!(!is_agent_device(Some(&json!("user"))));
        assert!(!prepared_terminal_args_match(
            &json!({"command": "hostname", "device": "agent"}),
            &json!({"command": "rm -rf build"})
        ));
        assert!(!prepared_terminal_args_match(
            &json!({"device": "mac1"}),
            &json!({})
        ));
        assert!(prepared_terminal_args_match(
            &json!({"command": "ls", "device": "user"}),
            &json!({"command": "ls", "device": "user"})
        ));
        assert!(prepared_terminal_args_match(&Value::Null, &Value::Null));
    }
}
