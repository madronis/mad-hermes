//! Shadow terminal projections used to find secrets split by control codes.
//!
//! Redaction-only callers keep benign input byte-for-byte. Callers that need
//! plain terminal output can use [`strip_codes_as_read`] to redact overwrite
//! views before removing the codes themselves.

const ESC: char = '\u{1b}';
const MAX_COLUMN: usize = 1_000;
const REDACTED_PLACEHOLDER: &str = "[REDACTED]";

/// Return whether text contains a control or invisible character that can hide
/// a secret from an ordinary redaction pass.
///
/// Clean ASCII and ordinary Unicode text only require a linear scan and allocate
/// nothing. Tab, line feed, and the carriage return in a CRLF pair are layout.
#[must_use]
pub fn has_noise(input: &str) -> bool {
    if input.is_ascii() {
        return input
            .as_bytes()
            .iter()
            .enumerate()
            .any(|(index, &byte)| match byte {
                b'\t' | b'\n' => false,
                b'\r' => input.as_bytes().get(index + 1) != Some(&b'\n'),
                0x00..=0x1f | 0x7f => true,
                _ => false,
            });
    }
    let mut characters = input.chars().peekable();
    while let Some(character) = characters.next() {
        if is_invisible(character) || (character == '\r' && characters.peek() != Some(&'\n')) {
            return true;
        }
    }
    false
}

const fn is_invisible(character: char) -> bool {
    matches!(
        character,
        '\u{0}'..='\u{8}'
            | '\u{b}'..='\u{c}'
            | '\u{e}'..='\u{1f}'
            | '\u{7f}'..='\u{9f}'
            | '\u{ad}'
            | '\u{34f}'
            | '\u{600}'..='\u{605}'
            | '\u{61c}'
            | '\u{6dd}'
            | '\u{70f}'
            | '\u{890}'..='\u{891}'
            | '\u{8e2}'
            | '\u{115f}'..='\u{1160}'
            | '\u{17b4}'..='\u{17b5}'
            | '\u{180b}'..='\u{180f}'
            | '\u{200b}'..='\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{206f}'
            | '\u{3164}'
            | '\u{fe00}'..='\u{fe0f}'
            | '\u{feff}'
            | '\u{ffa0}'
            | '\u{fff0}'..='\u{fffb}'
            | '\u{110bd}'
            | '\u{110cd}'
            | '\u{13430}'..='\u{1343f}'
            | '\u{1bca0}'..='\u{1bca3}'
            | '\u{1d173}'..='\u{1d17a}'
            | '\u{e0000}'..='\u{e0fff}'
    )
}

fn character_at(text: &str, at: usize) -> Option<char> {
    text.get(at..)?.chars().next()
}

#[derive(Clone, Copy)]
enum StringSequence {
    Osc,
    Other,
}

#[derive(Clone, Copy)]
enum StripMode {
    AsRead,
    Terminal,
}

const fn is_terminal_control(character: char) -> bool {
    character.is_control() && !matches!(character, '\n' | '\r' | '\t')
}

/// Strip complete terminal strings while retaining malformed ones for the
/// ordinary escape pass. The rollback offset avoids rescanning an unterminated
/// string every time another opener occurs inside it.
fn strip_string_sequences(line: &str) -> String {
    let mut output = String::with_capacity(line.len());
    let mut index = 0_usize;
    let mut sequence = None;
    let mut rollback = 0_usize;
    while let Some(character) = character_at(line, index) {
        let width = character.len_utf8();
        let next = character_at(line, index + width);
        if let Some(kind) = sequence {
            let terminated = matches!(kind, StringSequence::Osc) && character == '\u{7}';
            let string_terminator =
                character == '\u{9c}' || (character == ESC && next == Some('\\'));
            if terminated || string_terminator {
                output.truncate(rollback);
                sequence = None;
                index = index.saturating_add(width);
                if string_terminator && character == ESC {
                    index = index.saturating_add(1);
                }
                continue;
            }
            output.push(character);
            index = index.saturating_add(width);
            continue;
        }

        let opener = match (character, next) {
            ('\u{9d}', _) => Some((StringSequence::Osc, 0)),
            (ESC, Some(']')) => Some((StringSequence::Osc, 1)),
            (ESC, Some('P' | 'X' | '^' | '_')) => Some((StringSequence::Other, 1)),
            _ => None,
        };
        if let Some((kind, extra)) = opener {
            rollback = output.len();
            output.push(character);
            index = index.saturating_add(width);
            if extra == 1
                && let Some(introducer) = character_at(line, index)
            {
                output.push(introducer);
                index = index.saturating_add(introducer.len_utf8());
            }
            sequence = Some(kind);
            continue;
        }
        output.push(character);
        index = index.saturating_add(width);
    }
    output
}

/// Return the end, final byte, and parameter text of a complete CSI sequence.
fn csi_parts(text: &str, start: usize) -> Option<(usize, char, &str)> {
    let bytes = text.as_bytes();
    let mut index = start;
    while bytes
        .get(index)
        .is_some_and(|&byte| matches!(byte, 0x30..=0x3f))
    {
        index = index.saturating_add(1);
    }
    let parameters_end = index;
    while bytes
        .get(index)
        .is_some_and(|&byte| matches!(byte, 0x20..=0x2f))
    {
        index = index.saturating_add(1);
    }
    let &final_byte = bytes.get(index)?;
    if !matches!(final_byte, 0x40..=0x7e) {
        return None;
    }
    Some((
        index.saturating_add(1),
        char::from(final_byte),
        text.get(start..parameters_end)?,
    ))
}

const fn is_move(final_byte: char) -> bool {
    matches!(final_byte, 'C' | 'D' | 'G' | 'K' | 'P' | 'X' | '`' | 'a')
}

const fn changes_columns(final_byte: char) -> bool {
    matches!(final_byte, 'C' | 'D' | 'G' | 'P' | 'X' | '`' | 'a')
}

/// Remove non-rendering terminal sequences, optionally retaining just the
/// operations used by the cell renderer. Redaction projections also remove
/// default-ignorable code points; terminal output preserves benign Unicode.
fn strip_escapes(text: &str, keep_moves: bool, mode: StripMode) -> String {
    let mut output = String::with_capacity(text.len());
    let mut index = 0_usize;
    while let Some(character) = character_at(text, index) {
        let width = character.len_utf8();
        let csi_start = match character {
            ESC if character_at(text, index + width) == Some('[') => {
                Some(index.saturating_add(width + 1))
            }
            '\u{9b}' => Some(index.saturating_add(width)),
            _ => None,
        };
        if let Some(start) = csi_start {
            if let Some((end, final_byte, _)) = csi_parts(text, start) {
                if keep_moves
                    && is_move(final_byte)
                    && let Some(sequence) = text.get(index..end)
                {
                    output.push_str(sequence);
                }
                index = end;
            } else {
                // An incomplete CSI is not a valid escape. Drop only its
                // non-printing introducer and retain the remaining text.
                index = index.saturating_add(width);
                if character == ESC {
                    index = index.saturating_add(1);
                }
            }
            continue;
        }
        if character == ESC {
            // Two-character escapes and escapes with intermediates, including
            // character-set designations such as ESC ( B.
            let mut end = index.saturating_add(width);
            while text
                .as_bytes()
                .get(end)
                .is_some_and(|&byte| matches!(byte, 0x20..=0x2f))
            {
                end = end.saturating_add(1);
            }
            if text
                .as_bytes()
                .get(end)
                .is_some_and(|&byte| matches!(byte, 0x30..=0x7e))
            {
                end = end.saturating_add(1);
            }
            index = end;
            continue;
        }
        let retain_move = keep_moves && matches!(character, '\u{8}' | '\r');
        let retain_character = match mode {
            StripMode::AsRead => !is_invisible(character),
            StripMode::Terminal => !is_terminal_control(character),
        };
        if retain_move || retain_character {
            output.push(character);
        }
        index = index.saturating_add(width);
    }
    output
}

/// Project one line as text after terminal controls and invisible code points
/// are removed. Cursor overwrite operations are not rendered by this function.
#[must_use]
pub fn strip_line(line: &str) -> String {
    if !has_noise(line) {
        return line.to_owned();
    }
    strip_escapes(&strip_string_sequences(line), false, StripMode::AsRead)
}

fn keep_moves(line: &str) -> String {
    strip_escapes(&strip_string_sequences(line), true, StripMode::AsRead)
}

fn first_count(parameters: &str) -> &str {
    let end = parameters
        .as_bytes()
        .iter()
        .position(|byte| !byte.is_ascii_digit())
        .unwrap_or(parameters.len());
    parameters.get(..end).unwrap_or_default()
}

fn count_or_one(parameters: &str) -> usize {
    let count = first_count(parameters);
    if count.is_empty() {
        return 1;
    }
    let bounded = count.get(..count.len().min(6)).unwrap_or(count);
    bounded
        .parse::<usize>()
        .map_or(1, |value| value.min(MAX_COLUMN))
}

fn write_character(cells: &mut Vec<char>, at: &mut usize, character: char) {
    if cells.len() < *at {
        cells.resize(*at, ' ');
    }
    if *at == cells.len() {
        cells.push(character);
    } else if let Some(cell) = cells.get_mut(*at) {
        *cell = character;
    }
    *at = at.saturating_add(1);
}

/// Render one line into terminal cells, including backspace, carriage return,
/// and the cursor or erase CSI operations `C`, `D`, `G`, `K`, `P`, `X`, and `a`.
///
/// Destructive operations share a work budget proportional to the input size.
/// Crafted input that exceeds it falls back to [`strip_line`].
#[must_use]
pub fn render_line(line: &str) -> String {
    let rendered = keep_moves(line);
    let mut cells = Vec::new();
    let mut at = 0_usize;
    let mut work = line.len().saturating_mul(20).saturating_add(100_000);
    let mut index = 0_usize;
    while let Some(character) = character_at(&rendered, index) {
        let width = character.len_utf8();
        match character {
            '\u{8}' => at = at.saturating_sub(1),
            '\r' => at = 0,
            ESC | '\u{9b}' => {
                let start = if character == ESC {
                    index.saturating_add(width + 1)
                } else {
                    index.saturating_add(width)
                };
                let Some((end, final_byte, parameters)) = csi_parts(&rendered, start) else {
                    index = index.saturating_add(width);
                    continue;
                };
                let count = first_count(parameters);
                let amount = count_or_one(parameters);
                match final_byte {
                    'C' | 'a' => {
                        let right = at.saturating_add(amount).min(cells.len().max(MAX_COLUMN));
                        at = at.max(right);
                    }
                    'D' => at = at.saturating_sub(amount),
                    'G' | '`' => at = amount.saturating_sub(1),
                    'P' => {
                        let affected = cells.len().saturating_sub(at);
                        if affected > work {
                            return strip_line(line);
                        }
                        work = work.saturating_sub(affected);
                        let end = at.saturating_add(amount).min(cells.len());
                        if at < end {
                            drop(cells.drain(at..end));
                        }
                    }
                    'X' => {
                        let end = at.saturating_add(amount).min(cells.len());
                        let fill_len = end.saturating_sub(at);
                        if fill_len > work {
                            return strip_line(line);
                        }
                        work = work.saturating_sub(fill_len);
                        if at < end {
                            cells[at..end].fill(' ');
                        }
                    }
                    'K' => {
                        if count.is_empty() || count == "0" {
                            let drained = cells.len().saturating_sub(at);
                            if drained > work {
                                return strip_line(line);
                            }
                            work = work.saturating_sub(drained);
                            if at < cells.len() {
                                drop(cells.drain(at..));
                            }
                        } else {
                            let end = if count == "2" {
                                cells.len()
                            } else {
                                at.saturating_add(1).min(cells.len())
                            };
                            if end > work {
                                return strip_line(line);
                            }
                            work = work.saturating_sub(end);
                            cells[..end].fill(' ');
                        }
                    }
                    _ => {}
                }
                index = end;
                continue;
            }
            _ => write_character(&mut cells, &mut at, character),
        }
        index = index.saturating_add(width);
    }
    cells.into_iter().collect()
}

fn lines(text: &str) -> Vec<String> {
    text.split('\n').map(str::to_owned).collect()
}

fn project_text(text: &str, project: fn(&str) -> String) -> String {
    lines(text)
        .iter()
        .map(|line| project(line))
        .collect::<Vec<_>>()
        .join("\n")
}

fn line_has_moves(line: &str) -> bool {
    let line = line.strip_suffix('\r').unwrap_or(line);
    let mut index = 0_usize;
    while let Some(character) = character_at(line, index) {
        if matches!(character, '\u{8}' | '\r') {
            return true;
        }
        let width = character.len_utf8();
        let start = match character {
            ESC if character_at(line, index + width) == Some('[') => {
                Some(index.saturating_add(width + 1))
            }
            '\u{9b}' => Some(index.saturating_add(width)),
            _ => None,
        };
        if let Some(start) = start
            && let Some((end, final_byte, _)) = csi_parts(line, start)
        {
            if is_move(final_byte) {
                return true;
            }
            index = end;
            continue;
        }
        index = index.saturating_add(width);
    }
    false
}

fn line_changes_columns(line: &str) -> bool {
    let mut index = 0_usize;
    while let Some(character) = character_at(line, index) {
        let width = character.len_utf8();
        let start = match character {
            ESC if character_at(line, index + width) == Some('[') => {
                Some(index.saturating_add(width + 1))
            }
            '\u{9b}' => Some(index.saturating_add(width)),
            _ => None,
        };
        if let Some(start) = start
            && let Some((end, final_byte, _)) = csi_parts(line, start)
        {
            if changes_columns(final_byte) {
                return true;
            }
            index = end;
            continue;
        }
        index = index.saturating_add(width);
    }
    false
}

fn common_prefix_bytes(left: &str, right: &str) -> usize {
    left.char_indices()
        .zip(right.char_indices())
        .find_map(|((left_at, left_char), (_, right_char))| {
            (left_char != right_char).then_some(left_at)
        })
        .unwrap_or(left.len().min(right.len()))
}

fn common_suffix_bytes(left: &str, right: &str) -> usize {
    let mut size = 0_usize;
    for (left_char, right_char) in left.chars().rev().zip(right.chars().rev()) {
        if left_char != right_char {
            break;
        }
        size = size.saturating_add(left_char.len_utf8());
    }
    size
}

/// Combine the raw-hidden and projected-hidden readings without retaining a
/// prefix or suffix that either view found dangerous.
fn join_readings(masked: &str, seen: &str, hidden: &str, plain: &str) -> String {
    let head = common_prefix_bytes(seen, hidden);
    let tail = common_suffix_bytes(
        seen.get(head..).unwrap_or_default(),
        hidden.get(head..).unwrap_or_default(),
    );
    let prefix = seen.get(..head).unwrap_or_default();
    let suffix = seen
        .get(seen.len().saturating_sub(tail)..)
        .unwrap_or_default();
    if [
        format!("{prefix}***{suffix}"),
        format!("{prefix}{REDACTED_PLACEHOLDER}{suffix}"),
    ]
    .iter()
    .any(|candidate| candidate == masked)
    {
        return masked.to_owned();
    }

    let plain_words = plain
        .split_whitespace()
        .collect::<std::collections::HashSet<_>>();
    let masked_words = masked
        .split_whitespace()
        .collect::<std::collections::HashSet<_>>();
    let visible_word_was_masked = seen
        .split_whitespace()
        .any(|word| plain_words.contains(word) && !masked_words.contains(word));
    if !visible_word_was_masked && (masked == plain || seen == hidden) {
        return seen.to_owned();
    }

    // Once the raw and projected readings disagree about what was hidden, no
    // suffix from only one of them is safe. Keep just the complete-word prefix
    // shared by every hidden reading, then close the conflict with a marker.
    let safe_head = common_prefix_bytes(masked, seen).min(head);
    let shown = seen.get(..safe_head).unwrap_or_default();
    let safe_end = shown.rfind(' ').map_or(0, |at| at.saturating_add(1));
    let safe_prefix = shown.get(..safe_end).unwrap_or_default();
    format!("{safe_prefix}{REDACTED_PLACEHOLDER}")
}

/// Splice a changed projected region into the raw-hidden lines, preserving
/// equal lines before and after a multiline key block.
fn swap_middle(after: &[String], read: &[String], hidden: &[String]) -> Vec<String> {
    let head = read
        .iter()
        .zip(hidden)
        .take_while(|(left, right)| left == right)
        .count();
    let tail = read
        .get(head..)
        .unwrap_or_default()
        .iter()
        .rev()
        .zip(hidden.get(head..).unwrap_or_default().iter().rev())
        .take_while(|(left, right)| left == right)
        .count();
    let hidden_end = hidden.len().saturating_sub(tail);
    let after_tail = after.len().saturating_sub(tail);
    let mut result = Vec::with_capacity(
        head.saturating_add(hidden_end.saturating_sub(head))
            .saturating_add(after.len().saturating_sub(after_tail)),
    );
    result.extend(after.iter().take(head).cloned());
    result.extend(
        hidden
            .iter()
            .skip(head)
            .take(hidden_end.saturating_sub(head))
            .cloned(),
    );
    result.extend(after.iter().skip(after_tail).cloned());
    result
}

fn hide_reading(
    before: &[String],
    after: &[String],
    noisy: fn(&str) -> bool,
    project: fn(&str) -> String,
    hide: &mut impl FnMut(&str) -> String,
) -> Vec<String> {
    let noisy = before
        .iter()
        .enumerate()
        .filter_map(|(index, line)| noisy(line.strip_suffix('\r').unwrap_or(line)).then_some(index))
        .collect::<Vec<_>>();
    if noisy.is_empty() {
        return after.to_vec();
    }

    let mut plain = before.to_vec();
    let mut masked = after.to_vec();
    for &index in &noisy {
        let Some(source) = before.get(index) else {
            continue;
        };
        let projected = project(source);
        if let Some(line) = plain.get_mut(index) {
            line.clone_from(&projected);
        }
        if let Some(line) = masked.get_mut(index) {
            *line = if after.get(index) == before.get(index) {
                projected
            } else {
                after
                    .get(index)
                    .map_or_else(String::new, |line| project(line))
            };
        }
    }
    let same = masked == plain;
    let seen = lines(&hide(&plain.join("\n")));
    if same && seen == plain {
        return after.to_vec();
    }
    let hidden = if same {
        seen.clone()
    } else {
        lines(&hide(&masked.join("\n")))
    };
    if seen.len() != after.len() {
        return swap_middle(after, &plain, &seen);
    }
    if hidden.len() != after.len() {
        return swap_middle(after, &masked, &hidden);
    }

    let mut result = after.to_vec();
    for index in 0..after.len() {
        let (Some(raw_reading), Some(source_reading), Some(projected_hidden), Some(raw_hidden)) = (
            masked.get(index),
            plain.get(index),
            seen.get(index),
            hidden.get(index),
        ) else {
            continue;
        };
        let shifted = after.get(index) != before.get(index)
            && after
                .get(index)
                .is_some_and(|text| line_changes_columns(text));
        if projected_hidden == source_reading || (projected_hidden == raw_reading && !shifted) {
            continue;
        }
        let joined = join_readings(raw_reading, projected_hidden, raw_hidden, source_reading);
        if (joined != *raw_reading || shifted)
            && let Some(output) = result.get_mut(index)
        {
            *output = joined;
        }
    }
    result
}

/// Redact both the raw input and the forms in which a terminal reader would
/// see it. A projected line replaces the raw-hidden line only when projection
/// exposes an additional secret; benign controls and escape codes are retained.
#[must_use]
pub fn hide_as_read(input: &str, mut hide: impl FnMut(&str) -> String) -> String {
    let output = hide(input);
    if !has_noise(input) {
        return output;
    }

    let mut before = lines(input);
    let mut after = lines(&output);
    if before.len() != after.len() {
        let seen = hide(&project_text(input, strip_line));
        if seen != project_text(&output, strip_line) {
            after = lines(&seen);
        }
        before.clone_from(&after);
    }

    after = hide_reading(&before, &after, has_noise, strip_line, &mut hide);
    if before.len() != after.len() {
        before.clone_from(&after);
    }
    after = hide_reading(&before, &after, line_has_moves, render_line, &mut hide);
    after.join("\n")
}

fn strip_terminal_line(line: &str) -> String {
    if !line.chars().any(is_terminal_control) {
        return line.to_owned();
    }
    strip_escapes(&strip_string_sequences(line), false, StripMode::Terminal)
}

/// Redact terminal-reader views before removing terminal codes and controls.
///
/// Invisible code points are removed in shadow readings so split secrets are
/// visible to the callback. Benign Unicode in the emitted text, including emoji
/// variation selectors and joiners, is not removed. Destinations should redact
/// this function's result once more before returning it.
#[must_use]
pub fn strip_codes_as_read(input: &str, hide: impl FnMut(&str) -> String) -> String {
    let redacted = hide_as_read(input, hide);
    project_text(&redacted, strip_terminal_line)
}
