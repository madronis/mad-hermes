//! Cronie's rule for the repeated fall-back hour, and the output a chained job
//! reads from the run before it.
//!
//! When daylight saving ends, a named zone's wall clocks repeat: 02:00 EDT
//! becomes 01:00 EST, so the hour 01:00-01:59 happens twice. A schedule read on
//! naive wall clocks either goes silent for that hour (from 01:30 EDT, `*/30 * * * *`
//! next matches 02:00, and the strictly later 01:00 and 01:30 EST are never
//! candidates) or fires a fixed-time job twice (`30 1 * * *`, rescheduled from
//! a run ending at 01:15 EST, lands on 01:30 EST and runs a second time).
//!
//! Following cronie, [`runs_both_passes`] decides per expression: a job whose
//! minute or hour field starts with `*` (cronie's MIN_STAR/HR_STAR), or
//! `@hourly`, runs on the wall clock both times through the repeated hour; a
//! fixed-time job fires once, in the first pass. [`compute_next_run`] applies
//! that rule on a [`ZoneTransitions`] model of the zone and returns the
//! earliest matching instant strictly after the base, so a fixed slot list
//! inside the repeated hour never schedules the past.
//!
//! The second half selects the output a chained job reads from the previous
//! run (`context_from`). A run whose agent returned nothing is archived as
//! `## Response` followed by the [`NO_RESPONSE_PLACEHOLDER`] text and is never
//! delivered; like a silent answer it is not an answer, so [`archive_answer`]
//! skips it and the selector falls through to the last real one.

#![forbid(unsafe_code)]

use time::{OffsetDateTime, PrimitiveDateTime, UtcOffset};

use crate::expr::CronExpr;

/// Candidate wall clocks tried before the search gives up: the repeated hour
/// holds at most 60 minute slots.
const MAX_SLOT_CANDIDATES: usize = 62;

/// A wall clock in a zone, with whether it is the later pass of a repeated one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalTime {
    /// The wall clock: the calendar date and time as the zone shows it.
    pub wall: PrimitiveDateTime,
    /// True when this wall clock repeats in the zone and this is its later pass.
    pub fold: bool,
}

/// A zone modelled by the instants at which its UTC offset changes.
///
/// This is the part of a timezone database a schedule needs: for a wall clock,
/// the instants it names (one, two in the repeated fall-back hour, none in the
/// spring-forward gap), and for an instant, the wall clock it shows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZoneTransitions {
    initial: UtcOffset,
    transitions: Vec<(OffsetDateTime, UtcOffset)>,
}

impl ZoneTransitions {
    /// Collect the zone from the offset in effect before any change and the
    /// changes themselves, given in any order.
    pub fn new(
        initial: UtcOffset,
        transitions: impl IntoIterator<Item = (OffsetDateTime, UtcOffset)>,
    ) -> Self {
        let mut transitions: Vec<(OffsetDateTime, UtcOffset)> = transitions.into_iter().collect();
        transitions.sort_by_key(|(at, _)| *at);
        Self {
            initial,
            transitions,
        }
    }

    /// Collect the offsets the zone ever uses, starting with the initial one.
    fn offsets(&self) -> Vec<UtcOffset> {
        let mut offsets = vec![self.initial];
        for (_, offset) in &self.transitions {
            if !offsets.contains(offset) {
                offsets.push(*offset);
            }
        }
        offsets
    }

    /// The offset in effect at `instant`.
    #[must_use]
    pub fn offset_at(&self, instant: OffsetDateTime) -> UtcOffset {
        let mut offset = self.initial;
        for (at, next) in &self.transitions {
            if *at > instant {
                break;
            }
            offset = *next;
        }
        offset
    }

    /// The instants `wall` names, earliest first: two in the repeated
    /// fall-back hour, one normally, none in the spring-forward gap.
    #[must_use]
    pub fn instants_for(&self, wall: PrimitiveDateTime) -> Vec<OffsetDateTime> {
        let mut found: Vec<OffsetDateTime> = Vec::new();
        for offset in self.offsets() {
            let candidate = wall.assume_offset(offset);
            if self.offset_at(candidate) == offset && !found.contains(&candidate) {
                found.push(candidate);
            }
        }
        found.sort();
        found
    }

    /// The wall clock of `instant` in this zone.
    #[must_use]
    pub fn local(&self, instant: OffsetDateTime) -> LocalTime {
        let shown = instant.to_offset(self.offset_at(instant));
        let wall = PrimitiveDateTime::new(shown.date(), shown.time());
        let instants = self.instants_for(wall);
        let fold = instants.len() > 1 && instants.last() == Some(&instant);
        LocalTime { wall, fold }
    }

    /// The instant `wall` names in pass `fold` (`false` is the first pass,
    /// `true` the second), when that pass exists.
    #[must_use]
    pub fn instant_for(&self, wall: PrimitiveDateTime, fold: bool) -> Option<OffsetDateTime> {
        self.instants_for(wall).get(usize::from(fold)).copied()
    }
}

/// Cronie's MIN_STAR/HR_STAR rule: `*` leads the minute or hour field, or the
/// expression is the `@hourly` alias. Such a job keeps its real-time cadence
/// through the repeated hour; a fixed-time job runs once per wall clock.
#[must_use]
pub fn runs_both_passes(expr: &str) -> bool {
    let lower = expr.to_lowercase();
    let fields: Vec<&str> = lower.split_whitespace().collect();
    fields == ["@hourly"] || fields.iter().take(2).any(|field| field.starts_with('*'))
}

/// The passes (fold values) of a repeated wall clock that `expr` runs in.
#[must_use]
pub fn repeated_hour_folds(expr: &str) -> &'static [bool] {
    if runs_both_passes(expr) {
        &[false, true]
    } else {
        &[false]
    }
}

/// The next wall clock matching `expr` strictly after `after`, read as a wall
/// clock rather than an instant.
fn next_wall(expr: &CronExpr, after: PrimitiveDateTime) -> Option<PrimitiveDateTime> {
    let next = expr.next_after(after.assume_utc())?;
    Some(PrimitiveDateTime::new(next.date(), next.time()))
}

/// Earliest second-pass occurrence of the repeated fall-back hour that a
/// first-pass base sits in, or `None`.
///
/// Read on naive wall clocks, the next match after a first-pass base is
/// already past the repeated hour, so the strictly later second-pass instants
/// were never candidates. Every wall clock of the repeated span up to the base
/// is tried in its second pass; only a job that runs both passes gets one.
#[must_use]
pub fn repeated_hour_second_pass(
    expr: &CronExpr,
    base: OffsetDateTime,
    zone: &ZoneTransitions,
) -> Option<OffsetDateTime> {
    let local = zone.local(base);
    if local.fold || !runs_both_passes(expr.as_str()) {
        return None;
    }
    let passes = zone.instants_for(local.wall);
    let (first, second) = passes.first().zip(passes.get(1))?;
    let shift = *second - *first;
    let mut wall = next_wall(expr, local.wall.checked_sub(shift)?)?;
    for _ in 0..MAX_SLOT_CANDIDATES {
        if wall > local.wall {
            break;
        }
        if let Some(candidate) = zone.instant_for(wall, true)
            && candidate > base
        {
            return Some(candidate);
        }
        wall = next_wall(expr, wall)?;
    }
    None
}

/// The earliest instant at which `expr` (written `raw`) next runs, strictly
/// after `base`, in `zone`.
///
/// Each candidate wall clock is tried in the passes the job runs in; a
/// fixed-time job only has the first, so a base inside the second pass
/// schedules the next day. When the base sits in the first pass of the
/// repeated hour and the job runs both passes, the second-pass match earlier
/// than the naive next one is taken.
#[must_use]
pub fn compute_next_run(
    expr: &CronExpr,
    raw: &str,
    base: OffsetDateTime,
    zone: &ZoneTransitions,
) -> Option<OffsetDateTime> {
    let repeat = repeated_hour_second_pass(expr, base, zone);
    let mut wall = next_wall(expr, zone.local(base).wall)?;
    for _ in 0..MAX_SLOT_CANDIDATES {
        for fold in repeated_hour_folds(raw) {
            let Some(candidate) = zone.instant_for(wall, *fold) else {
                continue;
            };
            if candidate > base {
                return Some(repeat.map_or(candidate, |earlier| earlier.min(candidate)));
            }
        }
        wall = next_wall(expr, wall)?;
    }
    None
}

/// Archive text for a run whose agent produced no reply (nothing is delivered
/// for it).
pub const NO_RESPONSE_PLACEHOLDER: &str = "(No response generated)";

/// Length frame the run-document writer stamps above the prompt.
const PROMPT_FRAME: &str = "**Prompt Characters:** ";
/// Length frame the run-document writer stamps above the response.
const RESPONSE_FRAME: &str = "**Response Characters:** ";
/// Heading that opens the stored prompt.
const PROMPT_HEADING: &str = "## Prompt\n\n";
/// Heading that opens the stored response.
const RESPONSE_HEADING: &str = "## Response\n\n";

/// The framed length and the offset just past `heading` for a `frame` stamp
/// that opens a line, when it is followed by the length and that heading.
#[must_use]
fn length_frame(archive: &str, frame: &str, heading: &str) -> Option<(usize, usize)> {
    for (start, _) in archive.match_indices(frame) {
        if start > 0 && !archive[..start].ends_with('\n') {
            continue;
        }
        let digits = start + frame.len();
        let digits_end = archive[digits..]
            .find(|ch: char| !ch.is_ascii_digit())
            .map_or(archive.len(), |at| digits + at);
        let Ok(length) = archive[digits..digits_end].parse::<usize>() else {
            continue;
        };
        let heading_start = digits_end + 1;
        if archive
            .get(heading_start..)
            .is_some_and(|rest| rest.starts_with(heading))
        {
            return Some((length, heading_start + heading.len()));
        }
    }
    None
}

enum FramedArchive {
    Unframed,
    Truncated,
    Framed(String),
}

/// The answer of a framed archive: `Unframed` when the archive carries no
/// prompt frame (the legacy reading applies), `Truncated` when the writer-owned
/// boundary is missing or truncated, or `Framed(text)` when intact.
#[must_use]
fn framed_answer(archive: &str) -> FramedArchive {
    let Some((prompt_length, after_heading)) = length_frame(archive, PROMPT_FRAME, PROMPT_HEADING)
    else {
        return FramedArchive::Unframed;
    };
    let Some(heading_at) = archive.find(PROMPT_HEADING) else {
        return FramedArchive::Unframed;
    };
    if heading_at != after_heading - PROMPT_HEADING.len() {
        return FramedArchive::Unframed;
    }
    let Some(response_start) = after_heading
        .checked_add(prompt_length)
        .and_then(|start| start.checked_add(2))
    else {
        return FramedArchive::Truncated;
    };
    let Some(rest) = archive.get(response_start..) else {
        return FramedArchive::Truncated;
    };
    if !rest.starts_with(RESPONSE_FRAME) {
        return FramedArchive::Truncated;
    }
    let digits = RESPONSE_FRAME.len();
    let digits_end = rest[digits..]
        .find(|ch: char| !ch.is_ascii_digit())
        .map_or(rest.len(), |at| digits + at);
    let Ok(response_length) = rest[digits..digits_end].parse::<usize>() else {
        return FramedArchive::Truncated;
    };
    let heading_start = digits_end + 1;
    if !rest
        .get(heading_start..)
        .is_some_and(|after| after.starts_with(RESPONSE_HEADING))
    {
        return FramedArchive::Truncated;
    }
    let tail = &rest[heading_start + RESPONSE_HEADING.len()..];
    let complete = response_length
        .checked_add(1)
        .is_some_and(|length| tail.len() == length)
        && tail.ends_with('\n');
    if complete {
        FramedArchive::Framed(tail[..tail.len() - 1].trim().to_owned())
    } else {
        FramedArchive::Truncated
    }
}

/// Exact whole-response markers meaning "the agent intentionally chose not to
/// reply", and the forms a lane translates the sentinel into.
const SILENT_MARKERS: [&str; 10] = [
    "[SILENT]",
    "SILENT",
    "NO_REPLY",
    "NO REPLY",
    "[\u{9759}\u{9ED8}]",
    "\u{9759}\u{9ED8}",
    "[\u{6C89}\u{9ED8}]",
    "\u{6C89}\u{9ED8}",
    "[\u{5BA1}\u{6838}]",
    "\u{5BA1}\u{6838}",
];

/// Drop the invisible format characters a model can paste into a marker
/// (zero-width characters, the soft hyphen, the byte-order mark and the
/// bidirectional marks) and fold whitespace and bracket padding.
#[must_use]
fn canonical_marker(text: &str) -> String {
    const FORMAT_RANGES: [(char, char); 5] = [
        ('\u{00AD}', '\u{00AD}'),
        ('\u{200B}', '\u{200F}'),
        ('\u{202A}', '\u{202E}'),
        ('\u{2060}', '\u{2064}'),
        ('\u{FEFF}', '\u{FEFF}'),
    ];
    let visible: String = text
        .chars()
        .filter(|ch| {
            !FORMAT_RANGES
                .iter()
                .any(|(low, high)| *low <= *ch && *ch <= *high)
        })
        .collect();
    let collapsed = visible.split_whitespace().collect::<Vec<_>>().join(" ");
    collapsed
        .replace("[ ", "[")
        .replace(" ]", "]")
        .to_uppercase()
}

/// True when a cron answer should suppress delivery: a silence marker as the
/// whole response, as its own first or last line, or opening the response in
/// its bracketed form. A token buried mid-sentence is real content.
#[must_use]
pub fn is_cron_silence_response(text: &str) -> bool {
    let stripped = text.trim();
    if stripped.is_empty() {
        return false;
    }
    let whole = canonical_marker(stripped);
    if SILENT_MARKERS
        .iter()
        .any(|marker| marker.starts_with('[') && whole.starts_with(marker))
    {
        return true;
    }
    let lines: Vec<&str> = stripped
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    [
        Some(stripped),
        lines.first().copied(),
        lines.last().copied(),
    ]
    .into_iter()
    .flatten()
    .any(|candidate| SILENT_MARKERS.contains(&canonical_marker(candidate).as_str()))
}

/// The reusable answer of a stored run, or `None` when the run holds none: a
/// blank, the empty-reply placeholder, or a silent response, so the caller
/// falls through to an older archive instead of injecting noise the job
/// already has.
///
/// A framed archive (length stamps written by the run-document writer) is read
/// through its frame, so quoted stamps inside the prompt or the answer can
/// never become boundaries, and a truncated write is refused. An archive
/// without the response heading stays whole. For a legacy archive the last
/// `## Response` is the writer's boundary. Lengths are counted in bytes, as
/// the writer of this port stamps them.
#[must_use]
pub fn archive_answer(archive: &str) -> Option<String> {
    let answer = match framed_answer(archive) {
        FramedArchive::Truncated => return None,
        FramedArchive::Framed(framed) => framed,
        FramedArchive::Unframed if !archive.contains("## Response") => archive.trim().to_owned(),
        FramedArchive::Unframed => archive
            .rsplit_once("## Response")
            .map_or("", |(_, tail)| tail)
            .trim()
            .to_owned(),
    };
    let unusable =
        answer.is_empty() || answer == NO_RESPONSE_PLACEHOLDER || is_cron_silence_response(&answer);
    (!unusable).then_some(answer)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::{
        NO_RESPONSE_PLACEHOLDER, ZoneTransitions, archive_answer, compute_next_run,
        is_cron_silence_response, repeated_hour_folds, runs_both_passes,
    };
    use time::{Date, Duration, Month, OffsetDateTime, PrimitiveDateTime, Time, UtcOffset};

    use crate::expr::CronExpr;

    /// America/New_York around 2026: EDT from March 8 and EST again from November 1.
    fn new_york() -> ZoneTransitions {
        ZoneTransitions::new(
            UtcOffset::from_hms(-5, 0, 0).unwrap(),
            [
                (
                    utc(2026, Month::March, 8, 7, 0),
                    UtcOffset::from_hms(-4, 0, 0).unwrap(),
                ),
                (
                    utc(2026, Month::November, 1, 6, 0),
                    UtcOffset::from_hms(-5, 0, 0).unwrap(),
                ),
            ],
        )
    }

    fn utc(year: i32, month: Month, day: u8, hour: u8, minute: u8) -> OffsetDateTime {
        OffsetDateTime::new_in_offset(
            Date::from_calendar_date(year, month, day).unwrap(),
            Time::from_hms(hour, minute, 0).unwrap(),
            UtcOffset::UTC,
        )
    }

    fn wall(zone: &ZoneTransitions, day: u8, hour: u8, minute: u8, fold: bool) -> OffsetDateTime {
        let wall = PrimitiveDateTime::new(
            Date::from_calendar_date(2026, Month::November, day).unwrap(),
            Time::from_hms(hour, minute, 0).unwrap(),
        );
        zone.instant_for(wall, fold).unwrap()
    }

    #[test]
    fn wildcard_jobs_run_through_the_repeated_hour_and_fixed_jobs_once() {
        let zone = new_york();
        let start = wall(&zone, 1, 0, 0, false);
        let end = wall(&zone, 1, 3, 0, false);
        let expected = [
            ("*/30 * * * *", 4),
            ("0 * * * *", 2),
            ("*/15 1 * * *", 8),
            ("30 1 * * *", 1),
            ("@hourly", 2),
            ("@daily", 0),
        ];
        for (raw, count) in expected {
            let expr = CronExpr::parse(raw).unwrap();
            let (mut last, mut runs) = (start, 0_usize);
            loop {
                let next = compute_next_run(&expr, raw, last, &zone).unwrap();
                assert!(next > last, "{raw}: {next} is not after {last}");
                if next >= end {
                    break;
                }
                runs += usize::from(zone.local(next).wall.hour() == 1);
                last = next;
            }
            assert_eq!(runs, count, "{raw}");
        }
        assert_eq!(
            [true, false, false, true, true],
            [
                runs_both_passes("*/30 * * * *"),
                runs_both_passes("30 1 * * *"),
                runs_both_passes("@daily"),
                runs_both_passes("@hourly"),
                runs_both_passes("30 * * * *"),
            ]
        );
        assert_eq!(repeated_hour_folds("30 1 * * *"), [false].as_slice());
        assert_eq!(repeated_hour_folds("*/5 * * * *"), [false, true].as_slice());
    }

    #[test]
    fn a_fixed_time_job_runs_once_whatever_the_length_of_its_run() {
        let zone = new_york();
        for (expr, run_minutes, expected_hour, expected_minute) in
            [(30, 45, 1, 30), (59, 1, 1, 59), (30, 1, 1, 30)]
        {
            let raw = format!("{expr} 1 * * *");
            let parsed = CronExpr::parse(&raw).unwrap();
            let mut fires = Vec::new();
            let mut next = compute_next_run(&parsed, &raw, wall(&zone, 1, 0, 0, false), &zone);
            while let Some(fire) = next
                && fire < wall(&zone, 2, 0, 0, false)
            {
                fires.push(fire);
                next =
                    compute_next_run(&parsed, &raw, fire + Duration::minutes(run_minutes), &zone);
            }
            assert_eq!(fires.len(), 1, "{raw}");
            let shown = zone.local(fires[0]).wall;
            assert_eq!(
                (shown.hour(), shown.minute()),
                (expected_hour, expected_minute)
            );
            assert_eq!(
                zone.offset_at(fires[0]),
                UtcOffset::from_hms(-4, 0, 0).unwrap(),
                "{raw} fired in the second pass"
            );
        }
    }

    #[test]
    fn a_fixed_slot_list_in_the_repeated_hour_never_schedules_the_past() {
        let zone = new_york();
        for raw in ["0,15,30,45 1 * * *", "10-50/10 1 * * *"] {
            let base = wall(&zone, 1, 1, 1, true);
            let next = compute_next_run(&CronExpr::parse(raw).unwrap(), raw, base, &zone).unwrap();
            assert!(next > base, "{raw}");
            assert_eq!(
                zone.local(next).wall.date(),
                Date::from_calendar_date(2026, Month::November, 2).unwrap()
            );
        }
    }

    #[test]
    fn wildcard_jobs_still_run_in_the_second_pass() {
        let zone = new_york();
        let base = wall(&zone, 1, 1, 15, true);
        for (raw, hour, minute) in [
            ("*/15 * * * *", 1, 30),
            ("30 * * * *", 1, 30),
            ("@hourly", 2, 0),
        ] {
            let next = compute_next_run(&CronExpr::parse(raw).unwrap(), raw, base, &zone).unwrap();
            let shown = zone.local(next).wall;
            assert_eq!((shown.hour(), shown.minute()), (hour, minute), "{raw}");
            assert_eq!(zone.offset_at(next), UtcOffset::from_hms(-5, 0, 0).unwrap());
        }
        let spring = compute_next_run(
            &CronExpr::parse("30 2 * * *").unwrap(),
            "30 2 * * *",
            utc(2026, Month::March, 8, 6, 0),
            &zone,
        )
        .unwrap();
        assert_eq!(
            spring,
            utc(2026, Month::March, 9, 6, 30),
            "02:30 does not exist on March 8"
        );
    }

    #[test]
    fn a_half_hour_shift_repeats_only_the_overlapping_half_hour() {
        let lord_howe = ZoneTransitions::new(
            UtcOffset::from_hms(10, 30, 0).unwrap(),
            [
                (
                    utc(2025, Month::October, 5, 15, 30),
                    UtcOffset::from_hms(11, 0, 0).unwrap(),
                ),
                (
                    utc(2026, Month::April, 4, 15, 0),
                    UtcOffset::from_hms(10, 30, 0).unwrap(),
                ),
            ],
        );
        let expr = CronExpr::parse("*/15 * * * *").unwrap();
        let april = |hour: u8, minute: u8, fold: bool| {
            lord_howe
                .instant_for(
                    PrimitiveDateTime::new(
                        Date::from_calendar_date(2026, Month::April, 5).unwrap(),
                        Time::from_hms(hour, minute, 0).unwrap(),
                    ),
                    fold,
                )
                .unwrap()
        };
        let (mut last, mut seen) = (april(1, 0, false), Vec::new());
        while let Some(next) = compute_next_run(&expr, "*/15 * * * *", last, &lord_howe)
            && next < april(2, 0, false)
        {
            seen.push(lord_howe.local(next).wall.minute());
            last = next;
        }
        assert_eq!(seen, [15, 30, 45, 30, 45]);
    }

    #[test]
    fn an_empty_reply_archive_is_skipped_when_selecting_context() {
        let header = "# Cron Job: Report\n\n**Mode:** agent\n\n";
        assert_eq!(
            archive_answer(&format!("{header}## Response\n\nOLDER-REAL-ANSWER\n")).as_deref(),
            Some("OLDER-REAL-ANSWER")
        );
        assert_eq!(
            archive_answer(&format!(
                "{header}## Response\n\n{NO_RESPONSE_PLACEHOLDER}\n"
            )),
            None
        );
        assert_eq!(
            archive_answer(&format!("{header}## Response\n\n[SILENT]\n")),
            None
        );
        assert_eq!(
            archive_answer("script-mode output without a heading").as_deref(),
            Some("script-mode output without a heading")
        );
        assert_eq!(archive_answer("   "), None);
        assert_eq!(
            archive_answer("prompt noise ## Response\n\nreal answer").as_deref(),
            Some("real answer")
        );
        let prompt = "the prompt mentions ## Response in its text";
        let response = "real answer";
        let framed = format!(
            "**Prompt Characters:** {}\n## Prompt\n\n{prompt}\n\n**Response Characters:** {}\n## Response\n\n{response}\n",
            prompt.len(),
            response.len()
        );
        assert_eq!(archive_answer(&framed).as_deref(), Some("real answer"));
        let truncated = framed.strip_suffix("\n").unwrap().to_owned();
        assert_eq!(
            archive_answer(&truncated),
            None,
            "a truncated write is refused"
        );
    }

    #[test]
    fn framed_lengths_that_overflow_archive_offsets_are_invalid() {
        let prompt_overflow = format!(
            "**Prompt Characters:** {}\n## Prompt\n\nx\n\n**Response Characters:** 1\n## Response\n\ny\n",
            usize::MAX
        );
        assert_eq!(archive_answer(&prompt_overflow), None);

        let response_overflow = format!(
            "**Prompt Characters:** 1\n## Prompt\n\nx\n\n**Response Characters:** {}\n## Response\n\ny\n",
            usize::MAX
        );
        assert_eq!(archive_answer(&response_overflow), None);
    }

    #[test]
    fn silence_is_recognized_as_a_whole_line_or_line_of_its_own() {
        for silent in [
            "[SILENT]",
            " silent ",
            "no_reply",
            "Report ready\nNO REPLY",
            "[ SILENT ] nothing new this tick",
        ] {
            assert!(is_cron_silence_response(silent), "{silent}");
        }
        for content in [
            "the token [SILENT] appears mid-sentence",
            "SILENT retry succeeded with findings",
            "no changes detected",
        ] {
            assert!(!is_cron_silence_response(content), "{content}");
        }
        assert!(!is_cron_silence_response("  "));
    }
}
