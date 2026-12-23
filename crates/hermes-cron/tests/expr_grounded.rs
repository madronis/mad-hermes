#![forbid(unsafe_code)]
//! Deterministic integration tests for cron expression parsing and scheduling.

use hermes_cron::CronExpr;
use hermes_cron::expr::MAX_CRON_EXPR_BYTES;
use time::{Date, Month, OffsetDateTime, PrimitiveDateTime, Time};

fn dt(
    year: i32,
    month: Month,
    day: u8,
    hour: u8,
    minute: u8,
    second: u8,
) -> Result<OffsetDateTime, time::error::ComponentRange> {
    let date = Date::from_calendar_date(year, month, day)?;
    let time = Time::from_hms(hour, minute, second)?;
    Ok(PrimitiveDateTime::new(date, time).assume_utc())
}

fn parse_valid(input: &str) -> CronExpr {
    match CronExpr::parse(input) {
        Ok(expr) => expr,
        Err(error) => panic!("expected a valid cron expression {input}: {error}"),
    }
}

#[test]
fn parses_fields_and_preserves_source() {
    let source = "*/15 9-17 1,15 * 1-5";
    assert_eq!(parse_valid(source).as_str(), source);
    let trimmed = CronExpr::parse("  * * * * *  ").map(|expr| expr.as_str().to_owned());
    assert_eq!(trimmed.ok().as_deref(), Some("* * * * *"));
}

#[test]
fn rejects_zero_steps_and_field_limit_violations() {
    let invalid = [
        "*/0 * * * *",
        "0 */0 * * *",
        "60 * * * *",
        "* 24 * * *",
        "* * 0 * *",
        "* * 32 * *",
        "* * * 0 *",
        "* * * 13 *",
        "* * * * 8",
    ];
    for input in invalid {
        assert!(
            CronExpr::parse(input).is_err(),
            "accepted invalid expression: {input}"
        );
    }
}

#[test]
fn matches_fields_and_advances_strictly() -> Result<(), time::error::ComponentRange> {
    let expr = parse_valid("*/15 9-17 * * 1-5");
    let nine = dt(2024, Month::January, 1, 9, 0, 0)?;
    let quarter = dt(2024, Month::January, 1, 9, 15, 0)?;
    assert!(expr.matches(nine));
    assert!(expr.matches(quarter));
    assert!(!expr.matches(dt(2024, Month::January, 1, 9, 16, 0)?));
    assert!(!expr.matches(dt(2024, Month::January, 6, 9, 0, 0)?));
    assert_eq!(expr.next_after(nine), Some(quarter));
    let before = dt(2024, Month::January, 1, 8, 59, 30)?;
    assert_eq!(expr.next_after(before), Some(nine));
    Ok(())
}

#[test]
fn handles_leap_day_and_impossible_february_dates() -> Result<(), time::error::ComponentRange> {
    let leap = parse_valid("0 0 29 2 *");
    let after = dt(2023, Month::March, 1, 0, 0, 0)?;
    let expected = dt(2024, Month::February, 29, 0, 0, 0)?;
    assert_eq!(leap.next_after(after), Some(expected));
    assert!(leap.matches(expected));
    assert!(!leap.matches(dt(2023, Month::February, 28, 0, 0, 0)?));
    assert_eq!(parse_valid("0 0 30 2 *").next_after(after), None);
    Ok(())
}

#[test]
fn preview_is_ordered_and_honors_zero_count() -> Result<(), time::error::ComponentRange> {
    let expr = parse_valid("0 * * * *");
    let from = dt(2024, Month::January, 1, 0, 0, 0)?;
    let expected = vec![
        dt(2024, Month::January, 1, 1, 0, 0)?,
        dt(2024, Month::January, 1, 2, 0, 0)?,
        dt(2024, Month::January, 1, 3, 0, 0)?,
    ];
    assert_eq!(expr.preview_next(from, 3), expected);
    assert_eq!(expr.preview_next(from, 0), Vec::<OffsetDateTime>::new());
    Ok(())
}

#[test]
fn enforces_expression_byte_limit() {
    assert_eq!(MAX_CRON_EXPR_BYTES, 1024);
    let minutes = ["0,".repeat(507), "00".to_owned()].concat();
    let at_limit = format!("{minutes} * * * *");
    assert_eq!(at_limit.len(), MAX_CRON_EXPR_BYTES);
    assert_eq!(parse_valid(&at_limit).as_str(), at_limit.as_str());
    let oversized = "x".repeat(MAX_CRON_EXPR_BYTES + 1);
    assert!(CronExpr::parse(&oversized).is_err());
}
