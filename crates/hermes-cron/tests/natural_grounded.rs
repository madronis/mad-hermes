#![forbid(unsafe_code)]
//! Grounded integration tests for natural-language schedule parsing.

use hermes_cron::parse_schedule_input;

fn parsed(input: &str) -> String {
    match parse_schedule_input(input) {
        Ok(schedule) => schedule,
        Err(error) => panic!("valid schedule input was rejected: {error}"),
    }
}

#[test]
fn preserves_and_normalizes_five_field_expressions() {
    assert_eq!(parsed("0 9 * * 1-5"), "0 9 * * 1-5");
    assert_eq!(parsed("  15\t  8   * *   1,3,5  "), "15 8 * * 1,3,5");
    assert_eq!(parsed("*/10 6-18 * * 1-5"), "*/10 6-18 * * 1-5");
}

#[test]
fn accepts_supported_macros_case_insensitively() {
    for (input, expected) in [
        ("@hourly", "@hourly"),
        (" @DAILY ", "@daily"),
        ("@Weekly", "@weekly"),
        ("@MONTHLY", "@monthly"),
        ("@yearly", "@yearly"),
        ("@Annually", "@annually"),
    ] {
        assert_eq!(parsed(input), expected);
    }
}

#[test]
fn converts_interval_phrases_and_normalizes_spacing() {
    assert_eq!(parsed("every minute"), "* * * * *");
    assert_eq!(parsed("every hour"), "0 * * * *");
    assert_eq!(parsed("every 5 minutes"), "*/5 * * * *");
    assert_eq!(parsed("  EVERY   2   HOURS  "), "0 */2 * * *");
}

#[test]
fn converts_daily_and_weekday_phrases() {
    assert_eq!(parsed("every day at 09:30"), "30 9 * * *");
    assert_eq!(parsed("daily at 23:15"), "15 23 * * *");
    assert_eq!(parsed("every monday at 09:00"), "0 9 * * 1");
    assert_eq!(parsed("EVERY FRIDAY AT 18:45"), "45 18 * * 5");
}

#[test]
fn rejects_empty_malformed_and_unknown_inputs() {
    for input in [
        "",
        "   \t  ",
        "every 5",
        "at 09:30",
        "@sometimes",
        "* * * *",
        "* * * * * *",
    ] {
        assert!(parse_schedule_input(input).is_err(), "accepted {input:?}");
    }
}

#[test]
fn rejects_zero_out_of_range_and_multi_day_inputs() {
    for input in [
        "every 0 minutes",
        "every 0 hours",
        "every 61 minutes",
        "every 25 hours",
        "daily at 24:00",
        "every monday at 09:61",
        "61 * * * *",
        "0 25 * * *",
        "every monday and tuesday at 09:00",
        "every monday,wednesday at 09:00",
    ] {
        assert!(parse_schedule_input(input).is_err(), "accepted {input:?}");
    }
}
