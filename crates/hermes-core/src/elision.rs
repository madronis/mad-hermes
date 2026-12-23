//! Shared head-and-tail text elision with a visible, counted notice.
//!
//! One wording for every cut a model or a person reads: past its limit the
//! kept head and tail surround a single ASCII marker naming the omitted and
//! total amounts, so a reader can always tell a cut from a whole text and a
//! copied marker is stale by its own counts. The notice is budget-inclusive:
//! kept text plus marker never exceeds the requested limit, so hard byte caps
//! can reserve room for it exactly.
//!
//! Redaction is the caller's job and must happen before elision, so a secret
//! straddling the dropped middle is never emitted as loose fragments.

/// Characters one tool result may occupy in a model's context.
///
/// The same whole-text ceiling applies to injected text a model reads whole -
/// hook output and block reasons, cron job context, webhook payloads - before
/// a visible cut takes over.
pub const DEFAULT_RESULT_SIZE_CHARS: usize = 100_000;

/// Share of the kept budget given to the head; the tail keeps the rest.
///
/// Errors surface early while the most recent lines matter most, matching the
/// 40/60 head/tail split of the terminal capture buffers.
const HEAD_RATIO_NUMERATOR: usize = 2;
const HEAD_RATIO_DENOMINATOR: usize = 5;

/// Rounds of head/tail re-splitting allowed while reserving notice room.
///
/// The notice width can only grow as the kept text shrinks, so the budget
/// converges in a couple of rounds; the cap keeps a hostile input bounded.
const MAX_NOTICE_FIT_ROUNDS: usize = 4;

/// Render the shared truncation notice with comma-grouped counts.
///
/// The label names what was cut (`OUTPUT`, `STDERR`, ...), the unit is
/// `chars` or `bytes`, and both counts ride inside one bracketed marker so
/// downstream readers recognize exactly one shape.
#[must_use]
pub fn truncation_notice(omitted: usize, total: usize, label: &str, unit: &str) -> String {
    format!(
        "\n\n... [{label} TRUNCATED - {} {unit} omitted out of {} total] ...\n\n",
        grouped_digits(omitted),
        grouped_digits(total)
    )
}

/// Whole up to `max_chars` characters; past it a head and tail around a
/// visible, counted notice, all together within `max_chars`.
#[must_use]
pub fn elide_long_text(text: &str, max_chars: usize, label: &str) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_owned();
    }
    if max_chars == 0 {
        return String::new();
    }
    let mut keep = max_chars;
    for _ in 0..MAX_NOTICE_FIT_ROUNDS {
        let head_cap = keep.saturating_mul(HEAD_RATIO_NUMERATOR) / HEAD_RATIO_DENOMINATOR;
        let tail_cap = keep.saturating_sub(head_cap);
        let omitted = total.saturating_sub(keep);
        let notice = truncation_notice(omitted, total, label, "chars");
        let notice_chars = notice.chars().count();
        if keep.saturating_add(notice_chars) <= max_chars {
            let head: String = text.chars().take(head_cap).collect();
            let tail: String = text.chars().skip(total.saturating_sub(tail_cap)).collect();
            return format!("{head}{notice}{tail}");
        }
        let next = max_chars.saturating_sub(notice_chars);
        if next == 0 || next >= keep {
            break;
        }
        keep = next;
    }
    // No budget holds text and notice together: a plain head cut stays bounded
    // rather than faking a guard there is no room for.
    text.chars().take(max_chars).collect()
}

/// Whole up to `max_bytes` bytes; past it a head and tail around a visible,
/// counted notice, all together within `max_bytes`.
///
/// Both cuts land on UTF-8 character boundaries, so the elided text is always
/// valid UTF-8 even when the byte budget falls inside a multi-byte scalar.
#[must_use]
pub fn elide_long_bytes(text: &str, max_bytes: usize, label: &str) -> String {
    let total = text.len();
    if total <= max_bytes {
        return text.to_owned();
    }
    if max_bytes == 0 {
        return String::new();
    }
    let mut keep = max_bytes;
    for _ in 0..MAX_NOTICE_FIT_ROUNDS {
        let head_cap = keep.saturating_mul(HEAD_RATIO_NUMERATOR) / HEAD_RATIO_DENOMINATOR;
        let tail_cap = keep.saturating_sub(head_cap);
        let head_end = floor_char_boundary(text, head_cap);
        let tail_start = ceil_char_boundary(text, total.saturating_sub(tail_cap));
        let omitted = tail_start.saturating_sub(head_end);
        let notice = truncation_notice(omitted, total, label, "bytes");
        let kept = head_end.saturating_add(total.saturating_sub(tail_start));
        if kept.saturating_add(notice.len()) <= max_bytes {
            return format!("{}{}{}", &text[..head_end], notice, &text[tail_start..]);
        }
        let next = max_bytes.saturating_sub(notice.len());
        if next == 0 || next >= keep {
            break;
        }
        keep = next;
    }
    // No budget holds text and notice together: a plain head cut stays bounded
    // rather than faking a guard there is no room for.
    text[..floor_char_boundary(text, max_bytes)].to_owned()
}

/// Largest character-boundary byte index at or below `index`.
fn floor_char_boundary(text: &str, index: usize) -> usize {
    let mut end = index.min(text.len());
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    end
}

/// Smallest character-boundary byte index at or above `index`.
fn ceil_char_boundary(text: &str, index: usize) -> usize {
    let mut start = index.min(text.len());
    while start < text.len() && !text.is_char_boundary(start) {
        start += 1;
    }
    start
}

/// Decimal digits with ASCII comma group separators (`1234567` -> `1,234,567`).
fn grouped_digits(value: usize) -> String {
    let digits = value.to_string();
    let len = digits.len();
    let mut grouped = String::with_capacity(len + len / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (len - index).is_multiple_of(3) {
            grouped.push(',');
        }
        grouped.push(digit);
    }
    grouped
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn whole_text_under_the_limit_is_unchanged() {
        assert_eq!(elide_long_text("hello", 10, "OUTPUT"), "hello");
        assert_eq!(elide_long_bytes("hello", 10, "OUTPUT"), "hello");
        assert_eq!(elide_long_text("hello", 0, "OUTPUT"), "");
        assert_eq!(elide_long_bytes("hello", 0, "OUTPUT"), "");
    }

    #[test]
    fn chars_elision_keeps_both_ends_and_a_counted_notice() {
        let total = 600 + "-MIDDLE-".len() + 300;
        let text = format!("{}-MIDDLE-{}", "H".repeat(600), "J".repeat(300));
        let elided = elide_long_text(&text, 200, "OUTPUT");
        assert!(elided.starts_with("HHHH"), "{elided}");
        assert!(elided.ends_with("JJJJ"), "{elided}");
        assert!(elided.chars().count() <= 200, "{}", elided.chars().count());
        assert!(!elided.contains("MIDDLE"));
        let (omitted, reported_total) = parse_notice_counts(&elided);
        assert_eq!(reported_total, total);
        let kept = count_of(&elided, 'H') + count_of(&elided, 'J');
        assert_eq!(kept.saturating_add(omitted), total);
    }

    #[test]
    fn bytes_elision_keeps_both_ends_and_a_counted_notice() {
        let total = 600 + "-MIDDLE-".len() + 300;
        let text = format!("{}-MIDDLE-{}", "H".repeat(600), "J".repeat(300));
        let elided = elide_long_bytes(&text, 200, "STDERR");
        assert!(elided.starts_with("HHHH"), "{elided}");
        assert!(elided.ends_with("JJJJ"), "{elided}");
        assert!(elided.len() <= 200, "{}", elided.len());
        assert!(!elided.contains("MIDDLE"));
        let (omitted, reported_total) = parse_notice_counts(&elided);
        assert_eq!(reported_total, total);
        let kept = count_of(&elided, 'H') + count_of(&elided, 'J');
        assert_eq!(kept.saturating_add(omitted), total);
    }

    #[test]
    fn bytes_elision_never_splits_a_utf8_scalar() {
        let text = format!("{}{}", "🙂".repeat(300), "END");
        let elided = elide_long_bytes(&text, 137, "OUTPUT");
        assert!(elided.len() <= 137, "{}", elided.len());
        assert!(elided.starts_with("🙂"), "{elided}");
        assert!(elided.ends_with("END"), "{elided}");
        assert!(elided.contains("TRUNCATED"), "{elided}");
        assert!(
            elided.chars().all(|ch| ch == '🙂'
                || ch == 'E'
                || ch == 'N'
                || ch == 'D'
                || ch.is_ascii()),
            "{elided}"
        );
    }

    fn count_of(text: &str, needle: char) -> usize {
        text.chars().filter(|ch| *ch == needle).count()
    }

    #[test]
    fn a_budget_too_small_for_the_notice_keeps_a_bounded_head() {
        let text = "abcdef".repeat(64);
        let elided = elide_long_text(&text, 20, "OUTPUT");
        assert!(elided.chars().count() <= 20);
        assert!(elided.starts_with("abcdef"), "{elided}");

        let bytes = elide_long_bytes(&text, 20, "OUTPUT");
        assert!(bytes.len() <= 20);
        assert!(bytes.starts_with("abcdef"), "{bytes}");
    }

    #[test]
    fn large_budgets_converge_with_exact_counts() {
        let total = DEFAULT_RESULT_SIZE_CHARS + 123_456;
        let text = "z".repeat(total);
        let elided = elide_long_text(&text, DEFAULT_RESULT_SIZE_CHARS, "HOOK OUTPUT");
        assert!(elided.chars().count() <= DEFAULT_RESULT_SIZE_CHARS);
        assert!(elided.starts_with("zzzz") && elided.ends_with("zzzz"));

        // The notice's own counts must describe exactly what is missing: the
        // kept `z` characters plus the reported omitted amount is the whole.
        let (omitted, reported_total) = parse_notice_counts(&elided);
        assert_eq!(reported_total, total);
        assert_eq!(
            count_of(&elided, 'z').saturating_add(omitted),
            total,
            "kept plus omitted must equal the whole text"
        );
    }

    /// Extract the two comma-grouped counts from a rendered notice.
    fn parse_notice_counts(elided: &str) -> (usize, usize) {
        let marker = elided
            .lines()
            .find(|line| line.contains("TRUNCATED"))
            .unwrap_or_default();
        let numbers: Vec<&str> = marker
            .split(|ch: char| !ch.is_ascii_digit() && ch != ',')
            .filter(|part| !part.is_empty())
            .collect();
        let parse = |text: &str| {
            text.chars()
                .filter(char::is_ascii_digit)
                .collect::<String>()
                .parse::<usize>()
                .unwrap_or(0)
        };
        match numbers.as_slice() {
            [omitted, total] => (parse(omitted), parse(total)),
            _ => (0, 0),
        }
    }

    #[test]
    fn grouped_digits_match_the_thousands_separator_shape() {
        assert_eq!(grouped_digits(0), "0");
        assert_eq!(grouped_digits(999), "999");
        assert_eq!(grouped_digits(1_000), "1,000");
        assert_eq!(grouped_digits(12_345_678), "12,345,678");
    }

    #[test]
    fn notice_shape_is_stable_and_ascii() {
        let notice = truncation_notice(1_234, 56_789, "OUTPUT", "chars");
        assert_eq!(
            notice,
            "\n\n... [OUTPUT TRUNCATED - 1,234 chars omitted out of 56,789 total] ...\n\n"
        );
        assert!(notice.is_ascii());
        assert!(!notice.contains('\u{2014}'));
    }
}
