//! Matrix mention-pill addresses, Slack rich-block fences, picker search, and
//! legacy Slack DM key recovery.
//!
//! The Matrix helpers parse a leading `matrix.to` pill without a backtracking
//! regular expression: every pass advances a cursor, so hostile markup from any
//! room member is handled in linear time. A display name is only treated as an
//! address when it is followed by a separator, by a command, or by nothing at
//! all; prose such as `Hermes Bot's reply` keeps its text.
//!
//! The rich-block helpers apply CommonMark's fence rule to Slack and TUI
//! renderers: a backtick fence's info string cannot contain a backtick, so a
//! line such as ```` ```pip install foo``` ```` is inline code and must not
//! open a block that swallows the rest of a reply. Tilde fences do not have
//! that restriction.
//!
//! `slack_picker_search_input` records the Slack static-select requirement,
//! and `LegacySlackKey` plus `recovered_row_matches_workspace` model the
//! legacy Slack DM recovery boundary: a refused or missed lookup closes the
//! ambiguous key to later rows that name no workspace.

#![forbid(unsafe_code)]

/// The visible label and linked user ID of a Matrix mention pill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MentionPill {
    /// The pill's linked user ID, percent-decoded and HTML-unescaped.
    pub user_id: String,
    /// The pill's visible label, with nested tags removed and entities decoded.
    pub label: String,
}

const MATRIX_TO_PREFIX: &str = "https://matrix.to/#/";
const MX_REPLY_OPEN: &str = "<mx-reply>";
const MX_REPLY_CLOSE: &str = "</mx-reply>";
const MAX_HTML_ENTITY_BYTES: usize = 64;

/// Parse the mention pill that opens `formatted_body`, past an optional quoted
/// reply and paragraph wrapper.
///
/// Only the first anchor is considered. The anchor must link to
/// `https://matrix.to/#/...`; its target may be percent-encoded and the visible
/// label may contain nested HTML tags and entities. Returns `None` when no
/// complete leading pill is present.
#[must_use]
pub fn parse_leading_mention_pill(formatted_body: &str) -> Option<MentionPill> {
    let mut cursor = skip_whitespace(formatted_body, 0);
    if starts_with_ascii_case_insensitive(
        formatted_body.get(cursor..).unwrap_or_default(),
        MX_REPLY_OPEN,
    ) {
        cursor += MX_REPLY_OPEN.len();
        let close = find_ascii_case_insensitive(formatted_body, MX_REPLY_CLOSE, cursor)?;
        cursor = skip_whitespace(formatted_body, close + MX_REPLY_CLOSE.len());
    }
    if starts_with_ascii_case_insensitive(formatted_body.get(cursor..).unwrap_or_default(), "<p>") {
        cursor = skip_whitespace(formatted_body, cursor + 3);
    }
    let rest = formatted_body.get(cursor..)?;
    if !starts_with_ascii_case_insensitive(rest, "<a") {
        return None;
    }
    let after_a = cursor + 2;
    let boundary = formatted_body.get(after_a..)?.chars().next()?;
    if !boundary.is_whitespace() && boundary != '>' {
        return None;
    }
    let (href, content_start) = parse_anchor_open(formatted_body, after_a)?;
    let href = html_unescape(href);
    let user_id = matrix_user_id_from_href(&href)?;
    let close = find_ascii_case_insensitive(formatted_body, "</a>", content_start)?;
    let raw_label = formatted_body.get(content_start..close)?;
    let label = html_unescape(&strip_html_tags(raw_label));
    let label = label.trim().trim_start_matches('@').trim().to_owned();
    Some(MentionPill { user_id, label })
}

/// Strip our leading display-name pill from `body` only when it is an address.
///
/// The pill must link to `own_user_id`, and its label must prefix the body.
/// A following `:` or `,` is removed with surrounding whitespace. A following
/// `!` or `/` command is returned unchanged so the command still runs. A bare
/// display-name ping keeps the original body, and any other continuation, such
/// as `Hermes Bot's reply`, is prose and is also kept unchanged.
#[must_use]
pub fn strip_leading_mention_address<'a>(
    body: &'a str,
    formatted_body: &str,
    own_user_id: &str,
) -> &'a str {
    let Some(pill) = parse_leading_mention_pill(formatted_body) else {
        return body;
    };
    if pill.user_id != own_user_id || pill.label.is_empty() {
        return body;
    }
    let trimmed = body.trim_start();
    let rest = trimmed.strip_prefix('@').map_or(trimmed, str::trim_start);
    let Some(after_name) = rest.strip_prefix(pill.label.as_str()) else {
        return body;
    };
    let remainder = after_name.trim_start();
    if remainder.is_empty() {
        return body;
    }
    if let Some(after_separator) = remainder
        .strip_prefix(':')
        .or_else(|| remainder.strip_prefix(','))
    {
        return after_separator.trim_start();
    }
    let bytes = remainder.as_bytes();
    let is_command = bytes
        .first()
        .is_some_and(|byte| matches!(*byte, b'!' | b'/'))
        && bytes.get(1).is_some_and(u8::is_ascii_alphabetic);
    if is_command {
        return remainder;
    }
    body
}

fn matrix_user_id_from_href(href: &str) -> Option<String> {
    if !starts_with_ascii_case_insensitive(href, MATRIX_TO_PREFIX) {
        return None;
    }
    let rest = href.get(MATRIX_TO_PREFIX.len()..)?;
    let target = rest.split_once('?').map_or(rest, |(before, _)| before);
    if target.is_empty() {
        return None;
    }
    Some(percent_decode(target))
}

fn parse_anchor_open(input: &str, mut cursor: usize) -> Option<(&str, usize)> {
    let mut href = None;
    loop {
        cursor = skip_whitespace(input, cursor);
        let rest = input.get(cursor..)?;
        let first = rest.chars().next()?;
        if first == '>' {
            return href.map(|value| (value, cursor + 1));
        }
        if first == '/' {
            cursor += 1;
            continue;
        }
        let name_start = cursor;
        cursor = scan_attribute_name(input, cursor);
        if cursor == name_start {
            return None;
        }
        let name = input.get(name_start..cursor)?;
        cursor = skip_whitespace(input, cursor);
        let mut value = None;
        if input
            .get(cursor..)
            .is_some_and(|rest| rest.starts_with('='))
        {
            cursor = skip_whitespace(input, cursor + 1);
            let (parsed, next) = parse_attribute_value(input, cursor)?;
            value = Some(parsed);
            cursor = next;
        }
        if name.eq_ignore_ascii_case("href") && href.is_none() {
            href = value;
        }
    }
}

fn scan_attribute_name(input: &str, mut cursor: usize) -> usize {
    while let Some(character) = input.get(cursor..).and_then(|rest| rest.chars().next()) {
        if character.is_whitespace() || matches!(character, '=' | '>' | '/') {
            break;
        }
        cursor += character.len_utf8();
    }
    cursor
}

fn parse_attribute_value(input: &str, cursor: usize) -> Option<(&str, usize)> {
    let rest = input.get(cursor..)?;
    let first = rest.chars().next()?;
    if first == '"' || first == '\'' {
        let content_start = cursor + 1;
        let close = input.get(content_start..)?.find(first)?;
        let end = content_start + close;
        return Some((input.get(content_start..end)?, end + 1));
    }
    let mut end = cursor;
    while let Some(character) = input.get(end..).and_then(|tail| tail.chars().next()) {
        if character.is_whitespace() || character == '>' {
            break;
        }
        end += character.len_utf8();
    }
    if end == cursor {
        return None;
    }
    Some((input.get(cursor..end)?, end))
}

fn strip_html_tags(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let mut in_tag = false;
    for character in input.chars() {
        match character {
            '<' => in_tag = true,
            '>' if in_tag => in_tag = false,
            _ if !in_tag => output.push(character),
            _ => {}
        }
    }
    output
}

fn html_unescape(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let mut cursor = 0;
    while let Some(rest) = input.get(cursor..) {
        let Some(character) = rest.chars().next() else {
            break;
        };
        if character == '&'
            && let Some((decoded, consumed)) = decode_html_entity(rest)
        {
            output.push(decoded);
            cursor += consumed;
            continue;
        }
        output.push(character);
        cursor += character.len_utf8();
    }
    output
}

fn decode_html_entity(rest: &str) -> Option<(char, usize)> {
    let bytes = rest.as_bytes();
    if bytes.first() != Some(&b'&') {
        return None;
    }
    let limit = bytes.len().min(MAX_HTML_ENTITY_BYTES);
    let end = (1..limit).find(|index| bytes.get(*index) == Some(&b';'))?;
    let name = rest.get(1..end)?;
    let decoded = decode_named_entity(name).or_else(|| decode_numeric_entity(name))?;
    Some((decoded, end + 1))
}

/// Decode the HTML5 named entities Matrix clients emit in display names.
///
/// The table covers the Latin-1 set (with its uppercase variants) plus the
/// punctuation and symbol spellings a display name commonly carries. Names are
/// case-sensitive, as they are in HTML.
#[allow(clippy::too_many_lines)]
fn decode_named_entity(name: &str) -> Option<char> {
    match name {
        "amp" | "AMP" => Some('&'),
        "lt" | "LT" => Some('<'),
        "gt" | "GT" => Some('>'),
        "quot" | "QUOT" => Some('"'),
        "apos" => Some('\''),
        "nbsp" => Some('\u{a0}'),
        "iexcl" => Some('\u{a1}'),
        "cent" => Some('\u{a2}'),
        "pound" => Some('\u{a3}'),
        "curren" => Some('\u{a4}'),
        "yen" => Some('\u{a5}'),
        "brvbar" => Some('\u{a6}'),
        "sect" => Some('\u{a7}'),
        "uml" => Some('\u{a8}'),
        "copy" | "COPY" => Some('\u{a9}'),
        "ordf" => Some('\u{aa}'),
        "laquo" => Some('\u{ab}'),
        "not" => Some('\u{ac}'),
        "shy" => Some('\u{ad}'),
        "reg" | "REG" => Some('\u{ae}'),
        "macr" => Some('\u{af}'),
        "deg" => Some('\u{b0}'),
        "plusmn" => Some('\u{b1}'),
        "sup2" => Some('\u{b2}'),
        "sup3" => Some('\u{b3}'),
        "acute" => Some('\u{b4}'),
        "micro" => Some('\u{b5}'),
        "para" => Some('\u{b6}'),
        "middot" => Some('\u{b7}'),
        "cedil" => Some('\u{b8}'),
        "sup1" => Some('\u{b9}'),
        "ordm" => Some('\u{ba}'),
        "raquo" => Some('\u{bb}'),
        "frac14" => Some('\u{bc}'),
        "frac12" => Some('\u{bd}'),
        "frac34" => Some('\u{be}'),
        "iquest" => Some('\u{bf}'),
        "Agrave" => Some('\u{c0}'),
        "Aacute" => Some('\u{c1}'),
        "Acirc" => Some('\u{c2}'),
        "Atilde" => Some('\u{c3}'),
        "Auml" => Some('\u{c4}'),
        "Aring" => Some('\u{c5}'),
        "AElig" => Some('\u{c6}'),
        "Ccedil" => Some('\u{c7}'),
        "Egrave" => Some('\u{c8}'),
        "Eacute" => Some('\u{c9}'),
        "Ecirc" => Some('\u{ca}'),
        "Euml" => Some('\u{cb}'),
        "Igrave" => Some('\u{cc}'),
        "Iacute" => Some('\u{cd}'),
        "Icirc" => Some('\u{ce}'),
        "Iuml" => Some('\u{cf}'),
        "ETH" => Some('\u{d0}'),
        "Ntilde" => Some('\u{d1}'),
        "Ograve" => Some('\u{d2}'),
        "Oacute" => Some('\u{d3}'),
        "Ocirc" => Some('\u{d4}'),
        "Otilde" => Some('\u{d5}'),
        "Ouml" => Some('\u{d6}'),
        "times" => Some('\u{d7}'),
        "Oslash" => Some('\u{d8}'),
        "Ugrave" => Some('\u{d9}'),
        "Uacute" => Some('\u{da}'),
        "Ucirc" => Some('\u{db}'),
        "Uuml" => Some('\u{dc}'),
        "Yacute" => Some('\u{dd}'),
        "THORN" => Some('\u{de}'),
        "szlig" => Some('\u{df}'),
        "agrave" => Some('\u{e0}'),
        "aacute" => Some('\u{e1}'),
        "acirc" => Some('\u{e2}'),
        "atilde" => Some('\u{e3}'),
        "auml" => Some('\u{e4}'),
        "aring" => Some('\u{e5}'),
        "aelig" => Some('\u{e6}'),
        "ccedil" => Some('\u{e7}'),
        "egrave" => Some('\u{e8}'),
        "eacute" => Some('\u{e9}'),
        "ecirc" => Some('\u{ea}'),
        "euml" => Some('\u{eb}'),
        "igrave" => Some('\u{ec}'),
        "iacute" => Some('\u{ed}'),
        "icirc" => Some('\u{ee}'),
        "iuml" => Some('\u{ef}'),
        "eth" => Some('\u{f0}'),
        "ntilde" => Some('\u{f1}'),
        "ograve" => Some('\u{f2}'),
        "oacute" => Some('\u{f3}'),
        "ocirc" => Some('\u{f4}'),
        "otilde" => Some('\u{f5}'),
        "ouml" => Some('\u{f6}'),
        "divide" => Some('\u{f7}'),
        "oslash" => Some('\u{f8}'),
        "ugrave" => Some('\u{f9}'),
        "uacute" => Some('\u{fa}'),
        "ucirc" => Some('\u{fb}'),
        "uuml" => Some('\u{fc}'),
        "yacute" => Some('\u{fd}'),
        "thorn" => Some('\u{fe}'),
        "yuml" => Some('\u{ff}'),
        "OElig" => Some('\u{152}'),
        "oelig" => Some('\u{153}'),
        "Scaron" => Some('\u{160}'),
        "scaron" => Some('\u{161}'),
        "Yuml" => Some('\u{178}'),
        "fnof" => Some('\u{192}'),
        "circ" => Some('\u{2c6}'),
        "tilde" => Some('\u{2dc}'),
        "ensp" => Some('\u{2002}'),
        "emsp" => Some('\u{2003}'),
        "thinsp" => Some('\u{2009}'),
        "zwnj" => Some('\u{200c}'),
        "zwj" => Some('\u{200d}'),
        "lrm" => Some('\u{200e}'),
        "rlm" => Some('\u{200f}'),
        "ndash" => Some('\u{2013}'),
        "mdash" => Some('\u{2014}'),
        "horbar" => Some('\u{2015}'),
        "lsquo" => Some('\u{2018}'),
        "rsquo" => Some('\u{2019}'),
        "sbquo" => Some('\u{201a}'),
        "ldquo" => Some('\u{201c}'),
        "rdquo" => Some('\u{201d}'),
        "bdquo" => Some('\u{201e}'),
        "dagger" => Some('\u{2020}'),
        "Dagger" => Some('\u{2021}'),
        "bullet" => Some('\u{2022}'),
        "hellip" => Some('\u{2026}'),
        "permil" => Some('\u{2030}'),
        "prime" => Some('\u{2032}'),
        "Prime" => Some('\u{2033}'),
        "lsaquo" => Some('\u{2039}'),
        "rsaquo" => Some('\u{203a}'),
        "oline" => Some('\u{203e}'),
        "frasl" => Some('\u{2044}'),
        "euro" => Some('\u{20ac}'),
        "trade" => Some('\u{2122}'),
        "larr" => Some('\u{2190}'),
        "uarr" => Some('\u{2191}'),
        "rarr" => Some('\u{2192}'),
        "darr" => Some('\u{2193}'),
        "harr" => Some('\u{2194}'),
        "spades" => Some('\u{2660}'),
        "clubs" => Some('\u{2663}'),
        "hearts" => Some('\u{2665}'),
        "diams" => Some('\u{2666}'),
        "loz" => Some('\u{25ca}'),
        "num" => Some('#'),
        "dollar" => Some('$'),
        "percnt" => Some('%'),
        "ast" | "midast" => Some('*'),
        "plus" => Some('+'),
        "comma" => Some(','),
        "period" => Some('.'),
        "sol" => Some('/'),
        "colon" => Some(':'),
        "semi" => Some(';'),
        "excl" => Some('!'),
        "quest" => Some('?'),
        "commat" => Some('@'),
        "lsqb" | "lbrack" => Some('['),
        "bsol" => Some('\\'),
        "rsqb" | "rbrack" => Some(']'),
        "Hat" => Some('^'),
        "lowbar" => Some('_'),
        "grave" => Some('`'),
        "lcub" => Some('{'),
        "verbar" | "vert" => Some('|'),
        "rcub" => Some('}'),
        "lpar" => Some('('),
        "rpar" => Some(')'),
        "hyphen" | "dash" => Some('\u{2010}'),
        "equals" => Some('='),
        _ => None,
    }
}

fn decode_numeric_entity(name: &str) -> Option<char> {
    let digits = name.strip_prefix('#')?;
    let (radix, digits) = digits
        .strip_prefix('x')
        .or_else(|| digits.strip_prefix('X'))
        .map_or((10, digits), |hex| (16, hex));
    if digits.is_empty() || !digits.chars().all(|digit| digit.is_digit(radix)) {
        return None;
    }
    let value = u32::from_str_radix(digits, radix).ok()?;
    if value == 0 {
        return Some('\u{fffd}');
    }
    Some(char::from_u32(value).unwrap_or('\u{fffd}'))
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut output = Vec::with_capacity(bytes.len());
    let mut cursor = 0;
    while let Some(byte) = bytes.get(cursor) {
        if *byte == b'%'
            && let (Some(high), Some(low)) = (
                bytes.get(cursor + 1).and_then(|value| hex_value(*value)),
                bytes.get(cursor + 2).and_then(|value| hex_value(*value)),
            )
        {
            output.push((high << 4) | low);
            cursor += 3;
            continue;
        }
        output.push(*byte);
        cursor += 1;
    }
    String::from_utf8_lossy(&output).into_owned()
}

fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn skip_whitespace(input: &str, mut cursor: usize) -> usize {
    while let Some(character) = input.get(cursor..).and_then(|rest| rest.chars().next()) {
        if !character.is_whitespace() {
            break;
        }
        cursor += character.len_utf8();
    }
    cursor
}

fn starts_with_ascii_case_insensitive(input: &str, prefix: &str) -> bool {
    input
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

fn find_ascii_case_insensitive(input: &str, needle: &str, from: usize) -> Option<usize> {
    let haystack = input.as_bytes();
    let needle = needle.as_bytes();
    if needle.is_empty() {
        return Some(from.min(haystack.len()));
    }
    let last = haystack.len().checked_sub(needle.len())?;
    (from..=last).find(|&index| {
        haystack
            .get(index..index + needle.len())
            .is_some_and(|window| window.eq_ignore_ascii_case(needle))
    })
}

/// A CommonMark code-fence opener found on one line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FenceOpener<'a> {
    /// The fence character, either a backtick or a tilde.
    pub character: char,
    /// The complete run of three or more fence characters.
    pub marker: &'a str,
    /// Everything after the marker, used as the optional info string.
    pub info: &'a str,
}

/// Parse a code-fence opener with CommonMark's info-string restriction.
///
/// Leading whitespace is allowed. A backtick run opens a fence only when no
/// later backtick appears on the same line. Tilde fences may contain any info
/// string. Returns `None` for an inline ```` ```code``` ```` line.
#[must_use]
pub fn parse_fence_opener(line: &str) -> Option<FenceOpener<'_>> {
    let rest = line.trim_start();
    let first = rest.chars().next()?;
    if !matches!(first, '`' | '~') {
        return None;
    }
    let marker_byte = if first == '`' { b'`' } else { b'~' };
    let run = rest.bytes().take_while(|byte| *byte == marker_byte).count();
    if run < 3 {
        return None;
    }
    let info = rest.get(run..)?;
    if first == '`' && info.contains('`') {
        return None;
    }
    Some(FenceOpener {
        character: first,
        marker: rest.get(..run)?,
        info,
    })
}

/// True for a line that looks like a backtick fence but is inline code.
///
/// This is the exact shape that used to swallow the rest of a Slack or TUI
/// reply: at least three leading backticks followed by another backtick.
#[must_use]
pub fn is_inline_backtick_line(line: &str) -> bool {
    let rest = line.trim_start();
    let run = rest.bytes().take_while(|byte| *byte == b'`').count();
    run >= 3 && rest.get(run..).is_some_and(|info| info.contains('`'))
}

/// Identity of an open fence, including the run length that can close it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FenceMarker {
    marker_byte: u8,
    run_len: usize,
}

impl FenceMarker {
    /// The fence character.
    #[must_use]
    pub const fn character(self) -> char {
        if self.marker_byte == b'`' { '`' } else { '~' }
    }

    /// The number of fence characters in the opening run.
    #[must_use]
    pub const fn run_len(self) -> usize {
        self.run_len
    }
}

/// Advance line-oriented fence state, mirroring Slack's rich-block scanner.
///
/// Outside a fence, only [`parse_fence_opener`] can open one. Inside, a line
/// whose trimmed prefix repeats the same fence character at least as many
/// times as the opener closes it. An inline backtick line therefore never opens
/// a block, and the paragraphs after it stay prose.
#[must_use]
pub fn fence_after_line(open: Option<FenceMarker>, line: &str) -> Option<FenceMarker> {
    if let Some(marker) = open {
        let rest = line.trim_start();
        let run = rest
            .bytes()
            .take_while(|byte| *byte == marker.marker_byte)
            .count();
        return (run < marker.run_len).then_some(marker);
    }
    parse_fence_opener(line).map(|opener| FenceMarker {
        marker_byte: if opener.character == '`' { b'`' } else { b'~' },
        run_len: opener.marker.len(),
    })
}

/// Slack `/model` picker selects that must keep their search box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlackPicker {
    /// The provider picker.
    Provider,
    /// The model picker.
    Model,
}

/// Whether a Slack static-select picker sets `show_search_input`.
///
/// Slack removes the search input from static selects that omit the field,
/// rolling out in 2027. Both `/model` pickers can hold up to 100 options, so
/// both must set it explicitly.
#[must_use]
pub const fn slack_picker_search_input(picker: SlackPicker) -> bool {
    match picker {
        SlackPicker::Provider | SlackPicker::Model => true,
    }
}

/// Whether a recovered Slack row belongs to the requested workspace.
///
/// An unscoped lookup accepts any row. A workspace-scoped lookup accepts a row
/// that records the same workspace, and a DM row that records none; a row that
/// records another workspace is refused. An unparseable origin is passed as
/// `recorded_workspace = None`.
#[must_use]
pub fn recovered_row_matches_workspace(
    source_scope: Option<&str>,
    recorded_workspace: Option<&str>,
    is_dm: bool,
) -> bool {
    let Some(scope) = source_scope else {
        return true;
    };
    match recorded_workspace {
        Some(recorded) => recorded == scope,
        None => is_dm,
    }
}

/// Lifecycle state of one ambiguous legacy Slack session key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegacySlackKeyState {
    /// The key has not been claimed or marked missed.
    Available,
    /// A lookup missed or refused a row; only a row that names its workspace
    /// may still claim it.
    Missed,
    /// The key was claimed for migration.
    Claimed,
}

/// One ambiguous legacy Slack session key.
///
/// Claiming is fail-closed. After a lookup that recovered no row, or refused a
/// row because of its workspace or profile, [`Self::note_missed`] marks the
/// key. A later row that names no workspace can no longer claim it, so another
/// workspace with the same DM id cannot pick up a row written after the
/// upgrade. A row that names its workspace may still claim the key.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct LegacySlackKey {
    claimed: bool,
    missed: bool,
}

impl LegacySlackKey {
    /// A key that has not been claimed or marked missed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            claimed: false,
            missed: false,
        }
    }

    /// The key's current state.
    #[must_use]
    pub const fn state(&self) -> LegacySlackKeyState {
        if self.claimed {
            LegacySlackKeyState::Claimed
        } else if self.missed {
            LegacySlackKeyState::Missed
        } else {
            LegacySlackKeyState::Available
        }
    }

    /// Mark the key after a lookup found no row or refused the row it found.
    pub fn note_missed(&mut self) {
        self.missed = true;
    }

    /// Atomically reserve the key for migration.
    ///
    /// Returns `false` when already claimed, or when the key was missed and the
    /// row does not name its workspace.
    pub fn claim(&mut self, names_workspace: bool) -> bool {
        if self.claimed || (!names_workspace && self.missed) {
            return false;
        }
        self.claimed = true;
        true
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::assert_is_empty,
    clippy::too_many_lines
)]
mod tests {
    use std::time::{Duration, Instant};

    use super::{
        LegacySlackKey, LegacySlackKeyState, MentionPill, SlackPicker, decode_html_entity,
        decode_named_entity, decode_numeric_entity, fence_after_line, html_unescape,
        is_inline_backtick_line, parse_fence_opener, parse_leading_mention_pill,
        recovered_row_matches_workspace, slack_picker_search_input, strip_leading_mention_address,
    };

    fn pill(label: &str, user: &str) -> String {
        format!("<a href=\"https://matrix.to/#/{user}\">{label}</a>")
    }

    #[test]
    fn multiword_pill_before_a_separator_is_an_address() {
        let formatted = pill("Hermes Bot (dev)", "@hermes:example.org");
        assert_eq!(
            strip_leading_mention_address(
                "Hermes Bot (dev): !stop",
                &formatted,
                "@hermes:example.org"
            ),
            "!stop"
        );
    }

    #[test]
    fn percent_encoded_user_and_html_entities_are_decoded() {
        let formatted = pill("Hermes &amp; Co", "%40hermes%3Aexample.org");
        assert_eq!(
            parse_leading_mention_pill(&formatted),
            Some(MentionPill {
                user_id: "@hermes:example.org".to_owned(),
                label: "Hermes & Co".to_owned(),
            })
        );
        assert_eq!(
            strip_leading_mention_address(
                "Hermes & Co: what's new?",
                &formatted,
                "@hermes:example.org"
            ),
            "what's new?"
        );
    }

    #[test]
    fn latin1_punctuation_and_uppercase_named_entities_decode() {
        for (encoded, decoded) in [
            ("&eacute;", '\u{e9}'),
            ("&egrave;", '\u{e8}'),
            ("&ecirc;", '\u{ea}'),
            ("&aacute;", '\u{e1}'),
            ("&agrave;", '\u{e0}'),
            ("&acirc;", '\u{e2}'),
            ("&auml;", '\u{e4}'),
            ("&ouml;", '\u{f6}'),
            ("&uuml;", '\u{fc}'),
            ("&ccedil;", '\u{e7}'),
            ("&ntilde;", '\u{f1}'),
            ("&szlig;", '\u{df}'),
            ("&Eacute;", '\u{c9}'),
            ("&Egrave;", '\u{c8}'),
            ("&Aacute;", '\u{c1}'),
            ("&Ntilde;", '\u{d1}'),
            ("&Ouml;", '\u{d6}'),
            ("&Uuml;", '\u{dc}'),
            ("&colon;", ':'),
            ("&sol;", '/'),
            ("&commat;", '@'),
            ("&num;", '#'),
            ("&lsqb;", '['),
            ("&rsqb;", ']'),
            ("&ndash;", '\u{2013}'),
            ("&mdash;", '\u{2014}'),
            ("&lsquo;", '\u{2018}'),
            ("&rsquo;", '\u{2019}'),
            ("&ldquo;", '\u{201c}'),
            ("&rdquo;", '\u{201d}'),
        ] {
            assert_eq!(
                decode_html_entity(encoded),
                Some((decoded, encoded.len())),
                "{encoded}"
            );
        }
        assert_eq!(decode_named_entity("eacute"), Some('\u{e9}'));
        assert_eq!(decode_named_entity("unknown"), None);
        assert_eq!(decode_numeric_entity("#0"), Some('\u{fffd}'));
        assert_eq!(decode_numeric_entity("#x0"), Some('\u{fffd}'));
        assert_eq!(decode_numeric_entity("#xD800"), Some('\u{fffd}'));
        assert_eq!(html_unescape("A&#0;B"), "A\u{fffd}B");
    }

    #[test]
    fn formatted_accented_mention_label_exposes_the_command_body() {
        let formatted = "<p><a href=\"https://matrix.to/#/@hermes:example.org\">Hermes Caf&eacute; Bot</a>: /stop</p>";
        assert_eq!(
            parse_leading_mention_pill(formatted),
            Some(MentionPill {
                user_id: "@hermes:example.org".to_owned(),
                label: "Hermes Café Bot".to_owned(),
            })
        );
        assert_eq!(
            strip_leading_mention_address(
                "Hermes Café Bot: /stop",
                formatted,
                "@hermes:example.org"
            ),
            "/stop"
        );
    }

    #[test]
    fn nested_tags_numeric_entities_and_query_are_decoded() {
        let formatted = "<p><a data-kind=\"mention\" href=\"https://matrix.to/#/%40hermes%3Aexample.org?via=example.org\"><b>Hermes</b> &#66;ot</a>";
        assert_eq!(
            parse_leading_mention_pill(formatted),
            Some(MentionPill {
                user_id: "@hermes:example.org".to_owned(),
                label: "Hermes Bot".to_owned(),
            })
        );
        assert_eq!(
            strip_leading_mention_address("Hermes Bot, hello", formatted, "@hermes:example.org"),
            "hello"
        );
    }

    #[test]
    fn multiple_words_and_commands_are_stripped_only_as_an_address() {
        let formatted = pill("Hermes Bot", "@hermes:example.org");
        assert_eq!(
            strip_leading_mention_address("Hermes Bot !stop", &formatted, "@hermes:example.org"),
            "!stop"
        );
        assert_eq!(
            strip_leading_mention_address("Hermes Bot, /stop", &formatted, "@hermes:example.org"),
            "/stop"
        );
        assert_eq!(
            strip_leading_mention_address("@Hermes Bot: hi", &formatted, "@hermes:example.org"),
            "hi"
        );
        assert_eq!(
            strip_leading_mention_address("  Hermes Bot :  hi", &formatted, "@hermes:example.org"),
            "hi"
        );
    }

    #[test]
    fn prose_and_bare_pings_keep_their_text() {
        let formatted = pill("Hermes Bot", "@hermes:example.org");
        for body in [
            "Hermes Bot's replies are slow",
            "Hermes Bot",
            "Will /stop end my jobs, Will?",
        ] {
            assert_eq!(
                strip_leading_mention_address(body, &formatted, "@hermes:example.org"),
                body
            );
        }
    }

    #[test]
    fn another_users_pill_is_not_an_address() {
        let formatted = pill("Hermes Bot", "@other:example.org");
        assert_eq!(
            strip_leading_mention_address("Hermes Bot: hi", &formatted, "@hermes:example.org"),
            "Hermes Bot: hi"
        );
        assert_eq!(
            strip_leading_mention_address(
                "Hermes Bot: hi",
                "<a href=\"https://matrix.to/#/@hermes:example.org\">Hermes Bot</a>",
                "@hermes:example.org"
            ),
            "hi"
        );
    }

    #[test]
    fn quoted_reply_and_paragraph_wrappers_are_skipped() {
        let anchor = pill("Hermes Bot", "@hermes:example.org");
        let formatted =
            format!(" \n<mx-reply><blockquote>quoted</blockquote></mx-reply>\n<p>{anchor}");
        assert_eq!(
            parse_leading_mention_pill(&formatted),
            Some(MentionPill {
                user_id: "@hermes:example.org".to_owned(),
                label: "Hermes Bot".to_owned(),
            })
        );
        assert_eq!(
            strip_leading_mention_address("Hermes Bot: run it", &formatted, "@hermes:example.org"),
            "run it"
        );
    }

    #[test]
    fn malformed_or_incomplete_pills_fail_closed() {
        for formatted in [
            "",
            "plain text",
            "<a href=\"https://example.invalid/#/@hermes:example.org\">Hermes</a>",
            "<a href=\"https://matrix.to/#/@hermes:example.org\">Hermes",
            "<a href=\"https://matrix.to/#/\">Hermes</a>",
            "<a href=\"https://matrix.to/#/@hermes:example.org\"",
        ] {
            assert_eq!(parse_leading_mention_pill(formatted), None);
            assert_eq!(
                strip_leading_mention_address("Hermes: hi", formatted, "@hermes:example.org"),
                "Hermes: hi"
            );
        }
    }

    #[test]
    fn hostile_markup_and_whitespace_stay_linear() {
        let long = "x".repeat(300_000);
        let tags = "<".repeat(300_000);
        let cases = [
            " ".repeat(300_000),
            format!("<a href=\"https://matrix.to/#/@hermes:example.org\">{long}"),
            format!("<a href=\"https://matrix.to/#/@hermes:example.org\">{tags}<</a>"),
            format!("<a href=\"https://matrix.to/#/@hermes:example.org\">Hermes</a>{long}"),
        ];
        let started = Instant::now();
        for formatted in &cases {
            let _ = strip_leading_mention_address("Hermes: hi", formatted, "@hermes:example.org");
        }
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "mention parsing must stay linear"
        );
    }

    #[test]
    fn inline_backtick_line_is_not_a_fence_opener() {
        let line = "```pip install foo```";
        assert!(is_inline_backtick_line(line));
        assert_eq!(parse_fence_opener(line), None);
        assert_eq!(fence_after_line(None, line), None);
    }

    #[test]
    fn inline_backtick_line_does_not_swallow_the_rest_of_a_reply() {
        let prose = [
            "Install it with:",
            "",
            "```pip install foo```",
            "",
            "Then **configure** it.",
        ];
        let mut open = None;
        for line in prose {
            open = fence_after_line(open, line);
            assert_eq!(open, None, "unexpected open fence at {line:?}");
        }
        open = fence_after_line(open, "```");
        assert!(open.is_some());
        open = fence_after_line(open, "real code");
        assert!(open.is_some());
        open = fence_after_line(open, "```");
        assert_eq!(open, None);
        assert_eq!(fence_after_line(open, "after"), None);
    }

    #[test]
    fn real_backtick_and_tilde_fences_open_and_close() {
        let backtick = parse_fence_opener("   ```rust").unwrap();
        assert_eq!(backtick.character, '`');
        assert_eq!(backtick.marker, "```");
        assert_eq!(backtick.info, "rust");
        let marker = fence_after_line(None, "```rust").unwrap();
        assert_eq!(
            fence_after_line(Some(marker), "let fence = \"```\";").unwrap(),
            marker
        );
        assert_eq!(fence_after_line(Some(marker), "```"), None);

        let tilde = parse_fence_opener("~~~md `ok`").unwrap();
        assert_eq!(tilde.character, '~');
        assert_eq!(tilde.info, "md `ok`");
        let marker = fence_after_line(None, "~~~md").unwrap();
        assert_eq!(
            fence_after_line(Some(marker), "text ~~~ inline").unwrap(),
            marker
        );
        assert_eq!(fence_after_line(Some(marker), "~~~"), None);
        assert_eq!(fence_after_line(Some(marker), "~~~~~"), None);
    }

    #[test]
    fn longer_backtick_run_closes_and_different_character_does_not() {
        let marker = fence_after_line(None, "````").unwrap();
        assert_eq!(fence_after_line(Some(marker), "```").unwrap(), marker);
        assert_eq!(fence_after_line(Some(marker), "````"), None);
        assert_eq!(fence_after_line(Some(marker), "`````"), None);
        assert_eq!(fence_after_line(Some(marker), "~~~~").unwrap(), marker);
    }

    #[test]
    fn long_fence_line_is_scanned_once() {
        let filler = "x".repeat(1_000_000);
        let line = format!("```{filler}");
        let started = Instant::now();
        assert!(parse_fence_opener(&line).is_some());
        let inline = format!("```{filler}`");
        assert_eq!(parse_fence_opener(&inline), None);
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn both_model_pickers_require_search_input() {
        assert!(slack_picker_search_input(SlackPicker::Provider));
        assert!(slack_picker_search_input(SlackPicker::Model));
    }

    #[test]
    fn workspace_scoped_recovery_matches_only_the_recorded_workspace() {
        assert!(recovered_row_matches_workspace(
            None,
            Some("T_ALPHA"),
            false
        ));
        assert!(recovered_row_matches_workspace(
            Some("T_ALPHA"),
            Some("T_ALPHA"),
            false
        ));
        assert!(!recovered_row_matches_workspace(
            Some("T_BETA"),
            Some("T_ALPHA"),
            false
        ));
        assert!(recovered_row_matches_workspace(Some("T_ALPHA"), None, true));
        assert!(!recovered_row_matches_workspace(
            Some("T_ALPHA"),
            None,
            false
        ));
    }

    #[test]
    fn refused_or_missed_lookup_closes_the_key_to_unowned_rows() {
        let mut key = LegacySlackKey::new();
        assert_eq!(key.state(), LegacySlackKeyState::Available);
        key.note_missed();
        assert_eq!(key.state(), LegacySlackKeyState::Missed);
        assert!(!key.claim(false));
        assert_eq!(key.state(), LegacySlackKeyState::Missed);
        assert!(key.claim(true));
        assert_eq!(key.state(), LegacySlackKeyState::Claimed);
        assert!(!key.claim(true));
    }

    #[test]
    fn a_claimed_key_is_never_claimed_twice() {
        let mut key = LegacySlackKey::new();
        assert!(key.claim(true));
        assert!(!key.claim(true));
        assert!(!key.claim(false));
    }
}
