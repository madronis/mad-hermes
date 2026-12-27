#![forbid(unsafe_code)]
//! Integration tests for stripping leading gateway timestamp prefixes.

use hermes_core::strip_leading_timestamp_prefixes;

#[test]
fn strips_human_bracketed_date_time_prefix() {
    let content = "[Mon 2024-01-02 03:04:05] persisted message";

    assert_eq!(
        strip_leading_timestamp_prefixes(content),
        "persisted message"
    );
}

#[test]
fn strips_human_prefixes_with_timezone_suffixes() {
    let cases = [
        ("[Tue 2024-02-03 04:05:06 UTC] first", "first"),
        (
            "[Wed 2024-02-03 04:05:06 Coordinated Universal Time]\nsecond",
            "second",
        ),
        ("[Thu 2024-02-03 04:05:06 +05:30]\tthird", "third"),
    ];

    for (content, expected) in cases {
        assert_eq!(strip_leading_timestamp_prefixes(content), expected);
    }
}

#[test]
fn strips_repeated_stacked_prefixes() {
    let content = concat!(
        "[Mon 2024-01-02 03:04:05] \n",
        "[Tue 2024-01-02 03:04:06 UTC]\t",
        "[2024-01-02T03:04:07+00:00]  final text"
    );

    assert_eq!(strip_leading_timestamp_prefixes(content), "final text");
}

#[test]
fn strips_iso_bracketed_prefix_with_timezone() {
    let cases = [
        ("[2024-03-04T05:06:07Z] zulu", "zulu"),
        ("[2024-03-04T05:06:07-07:00] offset", "offset"),
    ];

    for (content, expected) in cases {
        assert_eq!(strip_leading_timestamp_prefixes(content), expected);
    }
}

#[test]
fn accepts_unicode_decimal_digits_in_numeric_fields() {
    let content = "[Mon ٢٠٢٤-٠١-٠٢ ٠٣:٠٤:٠٥] unicode digits";

    assert_eq!(strip_leading_timestamp_prefixes(content), "unicode digits");
}

#[test]
fn consumes_python_whitespace_after_prefix() {
    let content = "[Fri 2024-04-05 06:07:08]\u{001c}\u{001d}\u{001e}\u{001f}\t\nbody";

    assert_eq!(strip_leading_timestamp_prefixes(content), "body");
}

#[test]
fn returns_non_matching_leading_text_unchanged() {
    let cases = [
        "",
        "plain leading text",
        " [Mon 2024-01-02 03:04:05] indented",
        "[not a timestamp] body",
        "[Mon 2024-01-02 03:04:05 UTC\n] malformed",
    ];

    for content in cases {
        assert_eq!(strip_leading_timestamp_prefixes(content), content);
    }
}
