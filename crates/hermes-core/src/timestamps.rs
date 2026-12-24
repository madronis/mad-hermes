//! Pure leading gateway message-timestamp prefix matching.
//!
//! Gateway rows may prepend one or more timestamps before the persisted text.
//! This module parses the two supported shapes with a linear character scan, so
//! matching is allocation-free and cannot backtrack.
//!
//! Digit and whitespace matching follow the reference implementation's regular
//! expressions rather than ASCII assumptions: `\d` accepts every Unicode
//! General Category `Nd` decimal digit, and `\s` also covers the
//! `U+001C..=U+001F` information separators that `char::is_whitespace` rejects.

#![forbid(unsafe_code)]

/// Zero codepoints of every Unicode `Nd` decimal-digit set, sorted ascending.
///
/// Every `Nd` set is exactly ten consecutive code points, so `zero..=zero + 9`
/// is the complete digit set for each entry. This mirrors Python `\d` without a
/// `regex` or `unicode-properties` dependency; the module tests check each
/// listed set.
const UNICODE_DECIMAL_ZEROS: [char; 76] = [
    '\u{0030}',
    '\u{0660}',
    '\u{06F0}',
    '\u{07C0}',
    '\u{0966}',
    '\u{09E6}',
    '\u{0A66}',
    '\u{0AE6}',
    '\u{0B66}',
    '\u{0BE6}',
    '\u{0C66}',
    '\u{0CE6}',
    '\u{0D66}',
    '\u{0DE6}',
    '\u{0E50}',
    '\u{0ED0}',
    '\u{0F20}',
    '\u{1040}',
    '\u{1090}',
    '\u{17E0}',
    '\u{1810}',
    '\u{1946}',
    '\u{19D0}',
    '\u{1A80}',
    '\u{1A90}',
    '\u{1B50}',
    '\u{1BB0}',
    '\u{1C40}',
    '\u{1C50}',
    '\u{A620}',
    '\u{A8D0}',
    '\u{A900}',
    '\u{A9D0}',
    '\u{A9F0}',
    '\u{AA50}',
    '\u{ABF0}',
    '\u{FF10}',
    '\u{104A0}',
    '\u{10D30}',
    '\u{10D40}',
    '\u{11066}',
    '\u{110F0}',
    '\u{11136}',
    '\u{111D0}',
    '\u{112F0}',
    '\u{11450}',
    '\u{114D0}',
    '\u{11650}',
    '\u{116C0}',
    '\u{116D0}',
    '\u{116DA}',
    '\u{11730}',
    '\u{118E0}',
    '\u{11950}',
    '\u{11BF0}',
    '\u{11C50}',
    '\u{11D50}',
    '\u{11DA0}',
    '\u{11F50}',
    '\u{16130}',
    '\u{16A60}',
    '\u{16AC0}',
    '\u{16B50}',
    '\u{16D70}',
    '\u{1CCF0}',
    '\u{1D7CE}',
    '\u{1D7D8}',
    '\u{1D7E2}',
    '\u{1D7EC}',
    '\u{1D7F6}',
    '\u{1E140}',
    '\u{1E2F0}',
    '\u{1E4F0}',
    '\u{1E5F1}',
    '\u{1E950}',
    '\u{1FBF0}',
];

/// Return `content` with every leading gateway timestamp prefix removed.
///
/// The recognized shapes match the persisted gateway formats:
///
/// - `[Dow YYYY-MM-DD HH:MM:SS]`
/// - `[Dow YYYY-MM-DD HH:MM:SS <timezone>]`, where the timezone is one or more
///   characters other than `]`, carriage return, or newline, so multi-word
///   Windows zone names are accepted.
/// - `[YYYY-MM-DDTHH:MM:SStimezone]`, where one or more non-`]` characters
///   follow `T`.
///
/// Every numeric field accepts the full Unicode `Nd` digit set, exactly like the
/// reference `\d`. Each prefix is followed by Python `\s` whitespace, and
/// matching repeats until no leading prefix remains. Text without a leading
/// prefix is returned unchanged.
#[must_use]
pub fn strip_leading_timestamp_prefixes(content: &str) -> &str {
    let mut text = content;
    while let Some(stripped) = strip_one_prefix(text) {
        text = stripped;
    }
    text
}

/// Strip one leading timestamp prefix plus its trailing whitespace.
fn strip_one_prefix(text: &str) -> Option<&str> {
    if !text.starts_with('[') {
        return None;
    }
    let end = human_prefix_end(text).or_else(|| iso_prefix_end(text))?;
    let rest = text.get(end..)?;
    Some(rest.trim_start_matches(is_python_whitespace))
}

/// Return whether `character` is a Unicode `Nd` decimal digit.
///
/// The ASCII fast path keeps the common case branch-only; everything else is an
/// `O(log N)` lookup in [`UNICODE_DECIMAL_ZEROS`] followed by an offset check
/// inside the matched ten-digit set.
fn is_unicode_decimal_digit(character: char) -> bool {
    if character.is_ascii_digit() {
        return true;
    }
    match UNICODE_DECIMAL_ZEROS.binary_search(&character) {
        Ok(_) => true,
        // `Err(index)` guarantees every earlier entry is smaller, so the nearest
        // lower zero is at `index - 1` and its ten-digit set is a safe bound.
        Err(index) => index
            .checked_sub(1)
            .and_then(|previous| UNICODE_DECIMAL_ZEROS.get(previous).copied())
            .is_some_and(|zero| u32::from(character).saturating_sub(u32::from(zero)) <= 9),
    }
}

/// Return whether `character` counts as Python `\s` whitespace.
///
/// Python's `\s` matches every Unicode `White_Space` character plus the
/// `U+001C..=U+001F` information separators, which Unicode does not classify as
/// whitespace and `char::is_whitespace` therefore rejects.
fn is_python_whitespace(character: char) -> bool {
    character.is_whitespace() || matches!(character, '\u{001C}'..='\u{001F}')
}

/// Return the byte offset just past a human-format prefix, if present.
fn human_prefix_end(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let day_of_week = bytes.get(1..4)?;
    if !(day_of_week[0].is_ascii_uppercase()
        && day_of_week[1].is_ascii_lowercase()
        && day_of_week[2].is_ascii_lowercase())
    {
        return None;
    }
    let mut index = 4;
    if bytes.get(index) != Some(&b' ') {
        return None;
    }
    index = date_end(text, index + 1)?;
    if bytes.get(index) != Some(&b' ') {
        return None;
    }
    index = time_end(text, index + 1)?;
    match bytes.get(index).copied() {
        Some(b']') => Some(index + 1),
        Some(b' ') => {
            let zone_start = index + 1;
            let mut cursor = zone_start;
            loop {
                match bytes.get(cursor).copied() {
                    Some(b']') => break,
                    Some(b'\r' | b'\n') | None => return None,
                    Some(_) => cursor += 1,
                }
            }
            (cursor > zone_start).then_some(cursor + 1)
        }
        _ => None,
    }
}

/// Return the byte offset just past an ISO-format prefix, if present.
fn iso_prefix_end(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut index = date_end(text, 1)?;
    if bytes.get(index) != Some(&b'T') {
        return None;
    }
    index += 1;
    let payload_start = index;
    while let Some(byte) = bytes.get(index).copied() {
        if byte == b']' {
            break;
        }
        index += 1;
    }
    if index == payload_start || bytes.get(index) != Some(&b']') {
        return None;
    }
    Some(index + 1)
}

/// Match exactly `count` decimal digits at byte offset `start`.
///
/// Matching walks whole characters, so a multi-byte digit can never be split
/// and the returned offset is always a valid UTF-8 boundary.
fn fixed_digits(text: &str, start: usize, count: usize) -> Option<usize> {
    let mut rest = text.get(start..)?;
    let mut offset = start;
    for _ in 0..count {
        let character = rest.chars().next()?;
        if !is_unicode_decimal_digit(character) {
            return None;
        }
        offset = offset.checked_add(character.len_utf8())?;
        rest = rest.get(character.len_utf8()..)?;
    }
    Some(offset)
}

/// Match `YYYY-MM-DD`, returning the offset after it.
fn date_end(text: &str, start: usize) -> Option<usize> {
    let mut index = fixed_digits(text, start, 4)?;
    if text.as_bytes().get(index) != Some(&b'-') {
        return None;
    }
    index = fixed_digits(text, index + 1, 2)?;
    if text.as_bytes().get(index) != Some(&b'-') {
        return None;
    }
    fixed_digits(text, index + 1, 2)
}

/// Match `HH:MM:SS`, returning the offset after it.
fn time_end(text: &str, start: usize) -> Option<usize> {
    let mut index = fixed_digits(text, start, 2)?;
    if text.as_bytes().get(index) != Some(&b':') {
        return None;
    }
    index = fixed_digits(text, index + 1, 2)?;
    if text.as_bytes().get(index) != Some(&b':') {
        return None;
    }
    fixed_digits(text, index + 1, 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HUMAN_CEST: &str = "[Tue 2026-04-28 13:40:53 CEST] ";
    const ISO_OFFSET: &str = "[2026-12-05T01:26:54+02:00] ";
    const ISO_Z: &str = "[2026-12-05T01:26:54Z] ";
    const WINDOWS_ZONE: &str = "[Sat 2026-12-05 01:26:54 Pacific Daylight Time] ";
    const FULLWIDTH_HUMAN: &str = "[Sat \u{FF12}\u{FF10}\u{FF12}\u{FF16}-\u{FF11}\u{FF12}-\u{FF10}\u{FF15} \u{FF10}\u{FF11}:\u{FF12}\u{FF16}:\u{FF15}\u{FF14} UTC]";
    const PYTHON_SEPARATORS: &str = "\u{001C}\u{001D}\u{001E}\u{001F}";

    #[test]
    fn empty_and_prefixless_text_is_unchanged() {
        assert_eq!(strip_leading_timestamp_prefixes(""), "");
        assert_eq!(strip_leading_timestamp_prefixes("plain text"), "plain text");
        assert_eq!(
            strip_leading_timestamp_prefixes("prefix [Tue 2026-04-28 13:40:53 CEST] body"),
            "prefix [Tue 2026-04-28 13:40:53 CEST] body"
        );
    }

    #[test]
    fn single_human_prefix_is_stripped() {
        assert_eq!(
            strip_leading_timestamp_prefixes(&format!("{HUMAN_CEST}deploy status")),
            "deploy status"
        );
        assert_eq!(
            strip_leading_timestamp_prefixes("[Sat 2026-12-05 01:26:54]deploy status"),
            "deploy status"
        );
    }

    #[test]
    fn stacked_prefixes_are_all_stripped() {
        let stacked = format!("{HUMAN_CEST}{ISO_OFFSET}{WINDOWS_ZONE}{ISO_Z}payload");
        assert_eq!(strip_leading_timestamp_prefixes(&stacked), "payload");
    }

    #[test]
    fn multi_word_windows_timezone_is_accepted() {
        let content = format!("{WINDOWS_ZONE}deploy status");
        assert_eq!(strip_leading_timestamp_prefixes(&content), "deploy status");
        assert_eq!(
            strip_leading_timestamp_prefixes(
                "[Sat 2026-12-05 01:26:54 W. Europe Standard Time] deploy status"
            ),
            "deploy status"
        );
    }

    #[test]
    fn iso_offsets_and_z_suffix_are_accepted() {
        assert_eq!(
            strip_leading_timestamp_prefixes(&format!("{ISO_OFFSET}run tests")),
            "run tests"
        );
        assert_eq!(
            strip_leading_timestamp_prefixes(&format!("{ISO_Z}run tests")),
            "run tests"
        );
    }

    #[test]
    fn malformed_brackets_are_unchanged() {
        for malformed in [
            "[Sat 2026-12-5 01:26:54] body",
            "[Sat 2026-12-05 1:26:54] body",
            "[Sat 2026-12-05 01:26:54 ] body",
            "[Sat 2026-12-05 01:26:54 UTC body",
            "[Sat 2026-12-05 01:26:54 UTC\n] body",
            "[sat 2026-12-05 01:26:54 UTC] body",
            "[2026-12-05T] body",
            "[2026-12-05T+02:00 body",
            "[Sun 2026-12-05T01:26:54] body",
        ] {
            assert_eq!(
                strip_leading_timestamp_prefixes(malformed),
                malformed,
                "expected {malformed:?} to remain unchanged"
            );
        }
    }

    #[test]
    fn non_ascii_boundaries_are_preserved() {
        assert_eq!(
            strip_leading_timestamp_prefixes("[Sat 2026-12-05 01:26:54 中欧时间] 部署完成"),
            "部署完成"
        );
        assert_eq!(
            strip_leading_timestamp_prefixes("[2026-12-05T01:26:54+02:00] 状態を確認"),
            "状態を確認"
        );
        assert_eq!(
            strip_leading_timestamp_prefixes(
                "[Sat 2026-12-05 01:26:54 UTC]\u{00a0}\u{3000}payload"
            ),
            "payload"
        );
        assert_eq!(
            strip_leading_timestamp_prefixes("[Sat 2026-12-05 01:26:54 UTC] 🚀 launch"),
            "🚀 launch"
        );
    }

    #[test]
    fn fullwidth_digits_match_every_numeric_field() {
        assert_eq!(
            strip_leading_timestamp_prefixes(&format!("{FULLWIDTH_HUMAN} deploy status")),
            "deploy status"
        );
        assert_eq!(
            strip_leading_timestamp_prefixes(&format!("{FULLWIDTH_HUMAN}deploy status")),
            "deploy status"
        );
        assert_eq!(
            strip_leading_timestamp_prefixes(
                "[2026-12-05T\u{FF10}\u{FF11}:\u{FF12}\u{FF16}:\u{FF15}\u{FF14}Z] 部署完成"
            ),
            "部署完成"
        );
        assert_eq!(
            strip_leading_timestamp_prefixes(
                "[Sat \u{0662}\u{0660}\u{0662}\u{0666}-\u{0661}\u{0662}-\u{0660}\u{0665} \u{0661}\u{0660}:\u{0662}\u{0665}:\u{0665}\u{0664} UTC] deploy status"
            ),
            "deploy status"
        );
        assert_eq!(
            strip_leading_timestamp_prefixes(
                "[Sat \u{0968}\u{0966}\u{0968}\u{096C}-\u{0967}\u{0968}-\u{0966}\u{096B} \u{0967}\u{0966}:\u{0968}\u{096D}:\u{096D}\u{096A} UTC] deploy status"
            ),
            "deploy status"
        );
        assert_eq!(
            strip_leading_timestamp_prefixes(
                "[Sat \u{1D7D8}\u{1D7CE}\u{1D7D8}\u{1D7D6}-\u{1D7CF}\u{1D7D8}-\u{1D7CE}\u{1D7D5} \u{1D7CF}\u{1D7CE}:\u{1D7D8}\u{1D7D6}:\u{1D7D5}\u{1D7D4} UTC] deploy status"
            ),
            "deploy status"
        );
    }

    #[test]
    fn non_decimal_forms_are_rejected() {
        // `No` superscripts, `Nl` Roman numerals, and letters are not `Nd`.
        for malformed in [
            "[Sat \u{00B2}026-12-05 01:26:54 UTC] body",
            "[Sat \u{216B}026-12-05 01:26:54 UTC] body",
            "[Sat \u{56DB}026-12-05 01:26:54 UTC] body",
        ] {
            assert_eq!(
                strip_leading_timestamp_prefixes(malformed),
                malformed,
                "expected {malformed:?} to remain unchanged"
            );
        }
        for rejected in [
            '\u{00B2}', // SUPERSCRIPT TWO (`No`)
            '\u{216B}', // ROMAN NUMERAL TWELVE (`Nl`)
            '\u{2469}', // CIRCLED NUMBER TEN (`No`)
            '\u{56DB}', // CJK ideograph four (`Lo`)
            '\u{00BD}', // VULGAR FRACTION ONE HALF (`No`)
            'A', ' ', '\u{001C}',
        ] {
            assert!(
                !is_unicode_decimal_digit(rejected),
                "expected {rejected:?} to be rejected"
            );
        }
        for accepted in [
            '0',
            '9',
            '\u{FF10}',
            '\u{FF19}',
            '\u{0664}',
            '\u{096A}',
            '\u{1D7D8}',
            '\u{1D7FF}',
            '\u{118E0}',
        ] {
            assert!(
                is_unicode_decimal_digit(accepted),
                "expected {accepted:?} to be accepted"
            );
        }
    }

    #[test]
    fn decimal_zero_table_covers_every_listed_digit_set() {
        assert!(
            UNICODE_DECIMAL_ZEROS
                .windows(2)
                .all(|pair| pair[0] < pair[1]),
            "the zero table must stay sorted and duplicate-free"
        );
        for zero in UNICODE_DECIMAL_ZEROS {
            for offset in 0..10_u32 {
                let character = char::from_u32(u32::from(zero).saturating_add(offset))
                    .unwrap_or_else(|| panic!("{zero:?} + {offset} is not a scalar value"));
                assert!(
                    is_unicode_decimal_digit(character),
                    "expected {character:?} from zero {zero:?} to be accepted"
                );
            }
        }
    }

    #[test]
    fn python_information_separators_are_consumed_after_a_prefix() {
        assert_eq!(
            strip_leading_timestamp_prefixes(&format!(
                "[Sat 2026-12-05 01:26:54 UTC]{PYTHON_SEPARATORS}runtime notice"
            )),
            "runtime notice"
        );
        assert_eq!(
            strip_leading_timestamp_prefixes("[2026-12-05T01:26:54Z]\u{001E}payload"),
            "payload"
        );
        assert_eq!(
            strip_leading_timestamp_prefixes(&format!(
                "{FULLWIDTH_HUMAN}{PYTHON_SEPARATORS}notice"
            )),
            "notice"
        );
        // Rust's own trim only covers `White_Space`, so these separators alone
        // must not be stripped without the Python-compatible rule.
        assert!(!'\u{001C}'.is_whitespace());
        assert!(is_python_whitespace('\u{001C}'));
        assert!(is_python_whitespace('\u{001F}'));
        assert!(is_python_whitespace('\u{00A0}'));
        assert!(!is_python_whitespace('x'));
        assert!(!is_python_whitespace('\u{001B}'));
    }
}
