//! Bounded, fail-closed parsing of provider usage-window reset instants.

#![forbid(unsafe_code)]

use std::fs::File;
use std::io::Read;
use std::time::{SystemTime, UNIX_EPOCH};

use time::{Date, Month, OffsetDateTime, PrimitiveDateTime, Time, UtcOffset};

/// Longest provider error body inspected by either parser.
pub const MAX_RESET_MESSAGE_BYTES: usize = 65_536;
/// Largest accepted named-zone file.
pub const MAX_ZONE_INFO_BYTES: u64 = 1024 * 1024;
/// Furthest future reset accepted as evidence for the current request.
pub const MAX_RESET_HORIZON_SECONDS: f64 = 14.0 * 86_400.0;
const RESET_LOOKBACK_SECONDS: f64 = 86_400.0;
const LIMIT_CONTEXT_BYTES: usize = 90;

/// Parse a reset instant using the host zone from `/etc/localtime`.
#[must_use]
pub fn reset_instant_from_message(message: &str, now_unix_seconds: f64) -> Option<f64> {
    reset_instant_with_zone(message, now_unix_seconds, &ZoneLocation::Local)
}

/// Parse a reset instant using an explicit IANA zone for zone-less wall clocks.
#[must_use]
pub fn reset_instant_from_message_in_zone(
    message: &str,
    now_unix_seconds: f64,
    host_zone: &str,
) -> Option<f64> {
    reset_instant_with_zone(
        message,
        now_unix_seconds,
        &ZoneLocation::Named(host_zone.to_owned()),
    )
}

/// Parse a reset instant using the current wall clock and host zone.
#[must_use]
pub fn reset_instant_from_message_now(message: &str) -> Option<f64> {
    let elapsed = SystemTime::now().duration_since(UNIX_EPOCH).ok()?;
    reset_instant_from_message(message, elapsed.as_secs_f64())
}

/// Parse a provider-declared delay used for in-turn retry handling.
#[must_use]
pub fn reset_delay_from_message(message: &str) -> Option<f64> {
    let elapsed = SystemTime::now().duration_since(UNIX_EPOCH).ok()?;
    reset_delay_at(message, elapsed.as_secs_f64(), &ZoneLocation::Local)
}

fn reset_delay_at(message: &str, now_unix_seconds: f64, host_zone: &ZoneLocation) -> Option<f64> {
    if !supported_message(message) || !now_unix_seconds.is_finite() {
        return None;
    }
    if let Some(delay) = quota_reset_delay(message)
        .or_else(|| retry_after_delay(message))
        .or_else(|| resets_in_seconds_field(message))
    {
        return Some(delay);
    }
    if let Some(delay) = for_each_reset(message, |_, after| {
        parse_relative_delay(after)
            .or_else(|| parse_absolute_delay(after, now_unix_seconds, host_zone))
    }) {
        return Some(delay);
    }
    for marker in ["try again", "retry", "available again", "available"] {
        if let Some(delay) = for_each_ascii_case_insensitive_match(message, marker, |matched| {
            let after = matched.get(marker.len()..)?;
            parse_relative_delay(after)
                .or_else(|| parse_absolute_delay(after, now_unix_seconds, host_zone))
        }) {
            return Some(delay);
        }
    }
    None
}

fn for_each_ascii_case_insensitive_match(
    text: &str,
    marker: &str,
    mut parse: impl FnMut(&str) -> Option<f64>,
) -> Option<f64> {
    let mut offset = 0_usize;
    while offset < text.len() {
        let index =
            find_ascii_case_insensitive(text.get(offset..)?, marker)?.checked_add(offset)?;
        if let Some(delay) = parse(text.get(index..)?) {
            return Some(delay);
        }
        offset = index.checked_add(1)?;
    }
    None
}

fn quota_reset_delay(message: &str) -> Option<f64> {
    const MARKER: &str = "quotaResetDelay";
    let index = find_ascii_case_insensitive(message, MARKER)?;
    let after = message.get(index.saturating_add(MARKER.len())..)?;
    let delimiters = after
        .bytes()
        .take_while(|byte| byte.is_ascii_whitespace() || matches!(byte, b':' | b'"'))
        .count();
    if delimiters == 0 {
        return None;
    }
    let mut scanner = Scanner::new(after.get(delimiters..)?);
    let value = scanner.parse_decimal()?;
    scanner.skip_whitespace();
    let unit_length = scanner
        .remaining()
        .bytes()
        .take_while(u8::is_ascii_alphabetic)
        .count();
    let unit = scanner.remaining().get(..unit_length)?;
    if unit.eq_ignore_ascii_case("ms") {
        finite_delay(value / 1_000.0)
    } else if unit.eq_ignore_ascii_case("s") {
        finite_delay(value)
    } else {
        None
    }
}

fn retry_after_delay(message: &str) -> Option<f64> {
    for_each_ascii_case_insensitive_match(message, "retry", |matched| {
        let mut scanner = Scanner::new(matched);
        if !scanner.consume_word("retry") {
            return None;
        }
        let _ = scanner.consume_word("after");
        let value = scanner.parse_decimal()?;
        scanner.skip_whitespace();
        let unit_length = scanner
            .remaining()
            .bytes()
            .take_while(u8::is_ascii_alphabetic)
            .count();
        let unit = scanner.remaining().get(..unit_length)?;
        if !["s", "sec", "secs", "seconds"]
            .iter()
            .any(|candidate| unit.eq_ignore_ascii_case(candidate))
        {
            return None;
        }
        finite_delay(value)
    })
}

fn resets_in_seconds_field(message: &str) -> Option<f64> {
    const MARKER: &str = "resets_in_seconds";
    let index = find_ascii_case_insensitive(message, MARKER)?;
    if message
        .get(..index)
        .and_then(|prefix| prefix.chars().next_back())
        .is_some_and(|character| character.is_alphanumeric() || character == '_')
    {
        return None;
    }
    let mut scanner = Scanner::new(message.get(index.saturating_add(MARKER.len())..)?);
    scanner.skip_whitespace();
    if scanner
        .peek()
        .is_some_and(|byte| matches!(byte, b'\'' | b'"'))
    {
        scanner.position = scanner.position.checked_add(1)?;
    }
    scanner.skip_whitespace();
    if !scanner
        .peek()
        .is_some_and(|byte| matches!(byte, b':' | b'='))
    {
        return None;
    }
    scanner.position = scanner.position.checked_add(1)?;
    scanner.skip_whitespace();
    let quote = scanner.peek().filter(|byte| matches!(byte, b'\'' | b'"'));
    if quote.is_some() {
        scanner.position = scanner.position.checked_add(1)?;
    }
    let value = scanner.parse_decimal()?;
    if let Some(quote) = quote {
        scanner.consume(quote)?;
    }
    scanner.skip_whitespace();
    if !scanner
        .peek()
        .is_none_or(|byte| matches!(byte, b',' | b'}' | b']'))
    {
        return None;
    }
    finite_delay(value)
}

fn finite_delay(value: f64) -> Option<f64> {
    (value.is_finite() && value >= 0.0).then_some(value)
}

fn parse_absolute_delay(
    text: &str,
    now_unix_seconds: f64,
    host_zone: &ZoneLocation,
) -> Option<f64> {
    let mut scanner = Scanner::new(text);
    scanner.skip_whitespace();
    if !scanner.consume_word("at") && !scanner.consume_word("on") {
        return None;
    }
    let now = from_unix_nanos(now_unix_seconds)?;
    let instant = if scanner
        .peek()
        .is_some_and(|byte| byte.is_ascii_alphabetic())
    {
        parse_month_first(&mut scanner, now, host_zone)
    } else if looks_like_iso_date(scanner.remaining()) {
        parse_iso_reset(&mut scanner, now, host_zone)
    } else {
        parse_clock_reset(&mut scanner, now, host_zone)
    }?;
    let delay = instant - now_unix_seconds;
    delay.is_finite().then_some(delay.max(0.0))
}

fn parse_relative_delay(text: &str) -> Option<f64> {
    let mut scanner = Scanner::new(text);
    scanner.skip_whitespace();
    if !scanner.consume_word("in") && !scanner.consume_word("after") {
        return None;
    }
    parse_duration(scanner.remaining(), true)
}

fn reset_instant_with_zone(
    message: &str,
    now_unix_seconds: f64,
    host_zone: &ZoneLocation,
) -> Option<f64> {
    if !supported_message(message) || !now_unix_seconds.is_finite() {
        return None;
    }
    let now = from_unix_nanos(now_unix_seconds)?;
    for_each_reset(message, |before, after| {
        if !has_limit_context(before) {
            return None;
        }
        parse_reset_candidate(after, now, host_zone).filter(|instant| {
            now_unix_seconds - RESET_LOOKBACK_SECONDS < *instant
                && *instant <= now_unix_seconds + MAX_RESET_HORIZON_SECONDS
        })
    })
}

fn supported_message(message: &str) -> bool {
    !message.is_empty() && message.len() <= MAX_RESET_MESSAGE_BYTES
}

fn for_each_reset(text: &str, mut parse: impl FnMut(&str, &str) -> Option<f64>) -> Option<f64> {
    let mut offset = 0_usize;
    while offset < text.len() {
        let found = find_ascii_case_insensitive(text.get(offset..)?, "reset")? + offset;
        let before_ok = text.get(..found).is_none_or(|prefix| {
            prefix
                .chars()
                .next_back()
                .is_none_or(|character| !character.is_alphanumeric() && character != '_')
        });
        let verb_end = if text
            .get(found.saturating_add(5)..)
            .is_some_and(|rest| rest.starts_with('s'))
        {
            found.saturating_add(6)
        } else {
            found.saturating_add(5)
        };
        let after_ok = text.get(verb_end..).is_some_and(|rest| {
            rest.chars()
                .next()
                .is_none_or(|character| !character.is_alphanumeric() && character != '_')
        });
        let after = text.get(verb_end..).unwrap_or_default();
        if before_ok && after_ok {
            let context_start = found.saturating_sub(LIMIT_CONTEXT_BYTES);
            let context_start = (context_start..=found)
                .find(|index| text.is_char_boundary(*index))
                .unwrap_or(0);
            let before = text.get(context_start..found).unwrap_or_default();
            if let Some(instant) = parse(before, after) {
                return Some(instant);
            }
        }
        offset = verb_end;
    }
    None
}

fn has_limit_context(context: &str) -> bool {
    let lower = context.to_ascii_lowercase();
    [
        "rate limit",
        "rate_limit",
        "rate-limit",
        "limit",
        "quota",
        "usage",
        "window",
    ]
    .iter()
    .any(|word| lower.contains(word))
}

#[derive(Debug, Clone)]
enum ZoneLocation {
    Local,
    Named(String),
}

impl ZoneLocation {
    fn offset_at(&self, instant: OffsetDateTime) -> Option<UtcOffset> {
        match self {
            Self::Local => Zone::load_local().and_then(|zone| zone.offset_at(instant)),
            Self::Named(name) => Zone::load_named(name).and_then(|zone| zone.offset_at(instant)),
        }
    }
}

struct Zone {
    transitions: Vec<i64>,
    transition_types: Vec<u8>,
    offsets: Vec<i32>,
    abbreviations: Vec<String>,
    posix_footer: String,
    posix_rules: Option<PosixRules>,
}

/// Report whether a canonicalized `/etc/localtime` target lives in a tzdb tree
/// the host controls. macOS resolves `/var` to `/private/var` and points its
/// zoneinfo directory at a versioned `tz/<version>/` tree, so every spelling
/// those two indirections can produce must stay trusted.
fn is_trusted_localtime_target(path: &std::path::Path) -> bool {
    [
        "/usr/share/zoneinfo",
        "/var/db/timezone/zoneinfo",
        "/var/db/timezone/tz",
        "/private/var/db/timezone/zoneinfo",
        "/private/var/db/timezone/tz",
    ]
    .iter()
    .any(|root| path.starts_with(std::path::Path::new(root)))
}

impl Zone {
    fn load_local() -> Option<Self> {
        let path = std::path::Path::new("/etc/localtime");
        if let Ok(metadata) = std::fs::symlink_metadata(path) {
            if !metadata.file_type().is_symlink() {
                return Self::load(path);
            }
            let resolved = std::fs::canonicalize(path).ok()?;
            if !is_trusted_localtime_target(&resolved) {
                return None;
            }
            return Self::load(&resolved);
        }
        if let Ok(tz) = std::env::var("TZ") {
            let tz = tz.trim().trim_start_matches(':');
            if !tz.is_empty()
                && let Some(zone) = Self::load_named(tz).or_else(|| Self::from_posix(tz))
            {
                return Some(zone);
            }
        }
        Some(Self::fixed())
    }

    fn load_named(name: &str) -> Option<Self> {
        if matches!(name, "UTC" | "GMT" | "Z" | "Etc/UTC" | "Etc/GMT") {
            return Some(Self::fixed());
        }
        if name.is_empty()
            || name.starts_with('/')
            || name
                .split('/')
                .any(|component| component.is_empty() || component == "..")
            || !name.bytes().all(|byte| {
                byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'+' | b'-' | b'/')
            })
        {
            return None;
        }
        for zoneinfo_root in ["/usr/share/zoneinfo", "/var/db/timezone/zoneinfo"] {
            let path = std::path::Path::new(zoneinfo_root).join(name);
            if let Some(zone) = Self::load(&path) {
                return Some(zone);
            }
        }
        Self::builtin_posix_zone(name)
    }

    fn fixed() -> Self {
        Self {
            transitions: Vec::new(),
            transition_types: Vec::new(),
            offsets: vec![0],
            abbreviations: vec!["UTC".to_owned()],
            posix_footer: String::new(),
            posix_rules: None,
        }
    }

    /// Build a zone directly from a POSIX TZ rule string.
    ///
    /// The runtime uses this for the built-in table when the host has no
    /// system tzfile (Windows). Its transition-free representation delegates
    /// every lookup to the parsed POSIX rules, including daylight transitions.
    fn from_posix(spec: &str) -> Option<Self> {
        let rules = PosixRules::parse(spec)?;
        let mut abbreviations = vec![rules.standard_name.clone()];
        if let Some(daylight) = &rules.daylight {
            abbreviations.push(daylight.name.clone());
        }
        Some(Self {
            transitions: Vec::new(),
            transition_types: Vec::new(),
            offsets: vec![rules.standard_offset],
            abbreviations,
            posix_footer: spec.to_owned(),
            posix_rules: Some(rules),
        })
    }

    /// Built-in POSIX TZ rules for major IANA zones when no system tzfile exists.
    ///
    /// Unknown names return `None` so malformed or attacker-supplied zone
    /// spellings still fail closed instead of guessing an offset.
    fn builtin_posix_zone(name: &str) -> Option<Self> {
        if let Some(suffix) = name.strip_prefix("Etc/GMT") {
            return Self::builtin_etc_gmt_zone(suffix);
        }
        let spec = match name {
            "Asia/Tokyo" => "JST-9",
            "Asia/Seoul" => "KST-9",
            "Asia/Shanghai" | "Asia/Taipei" => "CST-8",
            "Asia/Hong_Kong" => "HKT-8",
            "Asia/Singapore" | "Asia/Manila" => "SGT-8",
            "Asia/Kolkata" | "Asia/Calcutta" => "IST-5:30",
            "Asia/Dubai" => "GST-4",
            "Asia/Bangkok" | "Asia/Jakarta" => "ICT-7",
            "Asia/Karachi" => "PKT-5",
            "Asia/Kathmandu" => "<+0545>-5:45",
            "America/New_York" | "America/Toronto" => "EST5EDT,M3.2.0,M11.1.0",
            "America/Chicago" => "CST6CDT,M3.2.0,M11.1.0",
            "America/Denver" => "MST7MDT,M3.2.0,M11.1.0",
            "America/Los_Angeles" | "America/Vancouver" => "PST8PDT,M3.2.0,M11.1.0",
            "America/Phoenix" => "MST7",
            "America/Anchorage" => "AKST9AKDT,M3.2.0,M11.1.0",
            "Pacific/Honolulu" => "HST10",
            "America/Sao_Paulo" | "America/Argentina/Buenos_Aires" => "<-03>3",
            "America/Mexico_City" => "CST6",
            "America/Bogota" | "America/Lima" => "<-05>5",
            "Europe/London" => "GMT0BST,M3.5.0/1,M10.5.0",
            "Europe/Paris" | "Europe/Berlin" | "Europe/Amsterdam" | "Europe/Zurich"
            | "Europe/Madrid" | "Europe/Rome" | "Europe/Stockholm" | "Europe/Warsaw"
            | "Europe/Prague" | "Europe/Vienna" | "Europe/Brussels" | "Europe/Copenhagen"
            | "Europe/Oslo" => "CET-1CEST,M3.5.0,M10.5.0/3",
            "Europe/Athens" | "Europe/Helsinki" | "Europe/Bucharest" | "Europe/Kyiv"
            | "Europe/Riga" | "Europe/Tallinn" | "Europe/Vilnius" | "Europe/Sofia" => {
                "EET-2EEST,M3.5.0/3,M10.5.0/4"
            }
            "Europe/Lisbon" => "WET0WEST,M3.5.0/1,M10.5.0",
            "Europe/Moscow" => "MSK-3",
            "Europe/Istanbul" => "<+03>-3",
            "Australia/Sydney" | "Australia/Melbourne" => "AEST-10AEDT,M10.1.0,M4.1.0/3",
            "Australia/Brisbane" => "AEST-10",
            "Australia/Perth" => "AWST-8",
            "Australia/Adelaide" => "ACST-9:30ACDT,M10.1.0,M4.1.0/3",
            "Pacific/Auckland" => "NZST-12NZDT,M9.5.0,M4.1.0/3",
            "Africa/Johannesburg" => "SAST-2",
            "Africa/Lagos" => "WAT-1",
            "Africa/Nairobi" => "EAT-3",
            _ => return None,
        };
        Self::from_posix(spec)
    }

    /// Built-in `Etc/GMT+N` and `Etc/GMT-N` zones.
    ///
    /// IANA uses the POSIX sign convention here: `Etc/GMT+N` is UTC-N and
    /// `Etc/GMT-N` is UTC+N, so the POSIX rule carries the same signed number.
    fn builtin_etc_gmt_zone(suffix: &str) -> Option<Self> {
        let (negative, digits) = match suffix.as_bytes().first()? {
            b'+' => (false, suffix.get(1..)?),
            b'-' => (true, suffix.get(1..)?),
            _ => return None,
        };
        if digits.is_empty()
            || digits.len() > 2
            || !digits.bytes().all(|byte| byte.is_ascii_digit())
        {
            return None;
        }
        let hours: i32 = digits.parse().ok()?;
        if hours > 14 {
            return None;
        }
        if hours == 0 {
            return Some(Self::fixed());
        }
        let spec = if negative {
            format!("GMT-{hours}")
        } else {
            format!("GMT{hours}")
        };
        Self::from_posix(&spec)
    }

    fn load(path: &std::path::Path) -> Option<Self> {
        let file = Self::open_file(path)?;
        let metadata = file.metadata().ok()?;
        if !metadata.is_file() || metadata.len() > MAX_ZONE_INFO_BYTES {
            return None;
        }
        let mut data = Vec::with_capacity(usize::try_from(metadata.len()).ok()?);
        file.take(MAX_ZONE_INFO_BYTES.saturating_add(1))
            .read_to_end(&mut data)
            .ok()?;
        if u64::try_from(data.len()).ok()? > MAX_ZONE_INFO_BYTES {
            return None;
        }
        Self::parse(&data)
    }

    fn open_file(path: &std::path::Path) -> Option<File> {
        #[cfg(unix)]
        let file = {
            use std::os::unix::fs::OpenOptionsExt;
            std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(crate::checkpoints::unix_o_nofollow() | unix_o_nonblock())
                .open(path)
                .ok()?
        };
        #[cfg(not(unix))]
        let file = {
            if std::fs::symlink_metadata(path)
                .ok()?
                .file_type()
                .is_symlink()
            {
                return None;
            }
            File::open(path).ok()?
        };
        Some(file)
    }

    fn parse(data: &[u8]) -> Option<Self> {
        let mut reader = BinaryReader::new(data);
        let first_header = TzHeader::read(&mut reader)?;
        let mut zone = Self::parse_block(&mut reader, &first_header, 4)?;
        if first_header.version >= b'2' {
            let second_header = TzHeader::read(&mut reader)?;
            zone = Self::parse_block(&mut reader, &second_header, 8)?;
            String::from_utf8_lossy(reader.remaining())
                .trim_matches(['\0', '\n', '\r'])
                .clone_into(&mut zone.posix_footer);
            zone.posix_rules = PosixRules::parse(&zone.posix_footer);
        }
        Some(zone)
    }

    fn parse_block(
        reader: &mut BinaryReader<'_>,
        header: &TzHeader,
        time_width: usize,
    ) -> Option<Self> {
        let leap_width = time_width.checked_add(4)?;
        let transition_bytes = header.time_count.checked_mul(time_width.checked_add(1)?)?;
        let type_bytes = header.type_count.checked_mul(6)?;
        let leap_bytes = header.leap_count.checked_mul(leap_width)?;
        let block_bytes = transition_bytes
            .checked_add(type_bytes)?
            .checked_add(header.char_count)?
            .checked_add(leap_bytes)?
            .checked_add(header.standard_count)?
            .checked_add(header.gmt_count)?;
        if block_bytes > reader.remaining().len() {
            return None;
        }
        let mut transitions = Vec::with_capacity(header.time_count);
        for _ in 0..header.time_count {
            transitions.push(reader.read_signed(time_width)?);
        }
        let transition_types = reader.take(header.time_count)?.to_vec();
        if transition_types
            .iter()
            .any(|index| usize::from(*index) >= header.type_count)
        {
            return None;
        }
        let mut offsets = Vec::with_capacity(header.type_count);
        let mut abbreviation_indices = Vec::with_capacity(header.type_count);
        for _ in 0..header.type_count {
            let info = reader.take(6)?;
            offsets.push(read_i32(info.get(..4)?)?);
            abbreviation_indices.push(usize::from(*info.get(5)?));
        }
        let abbreviation_data = reader.take(header.char_count)?;
        let mut abbreviations = Vec::with_capacity(header.type_count);
        for index in abbreviation_indices {
            let tail = abbreviation_data.get(index..)?;
            let length = tail
                .iter()
                .position(|byte| *byte == 0)
                .unwrap_or(tail.len());
            let name = std::str::from_utf8(tail.get(..length)?).ok()?;
            if name.is_empty() || !name.bytes().all(|byte| byte.is_ascii_graphic()) {
                return None;
            }
            abbreviations.push(name.to_owned());
        }
        reader.take(leap_bytes)?;
        reader.take(header.standard_count)?;
        reader.take(header.gmt_count)?;
        Some(Self {
            transitions,
            transition_types,
            offsets,
            abbreviations,
            posix_footer: String::new(),
            posix_rules: None,
        })
    }

    fn offset_at(&self, instant: OffsetDateTime) -> Option<UtcOffset> {
        if self.transitions.is_empty() && !self.posix_footer.is_empty() {
            return self.footer_offset_at(instant);
        }
        let timestamp = instant.unix_timestamp();
        let type_index = match self
            .transitions
            .partition_point(|transition| *transition <= timestamp)
        {
            0 => 0,
            count if count < self.transitions.len() => {
                usize::from(*self.transition_types.get(count.checked_sub(1)?)?)
            }
            _ if !self.posix_footer.is_empty() => {
                return self.footer_offset_at(instant);
            }
            _ => usize::from(*self.transition_types.last()?),
        };
        let offset = *self
            .offsets
            .get(type_index)
            .or_else(|| self.offsets.first())?;
        UtcOffset::from_whole_seconds(offset).ok()
    }

    fn footer_offset_at(&self, instant: OffsetDateTime) -> Option<UtcOffset> {
        if let Some(rules) = &self.posix_rules {
            if !self.transitions.is_empty() && !self.footer_is_consistent(rules) {
                return None;
            }
            return rules.offset_at(instant);
        }
        let fixed = parse_posix_fixed_offset(&self.posix_footer)?;
        if self.transitions.is_empty()
            || self
                .transition_types
                .last()
                .and_then(|index| self.offsets.get(usize::from(*index)))
                .is_some_and(|offset| fixed.whole_seconds() == *offset)
        {
            Some(fixed)
        } else {
            None
        }
    }

    fn footer_is_consistent(&self, rules: &PosixRules) -> bool {
        let Some(daylight) = &rules.daylight else {
            return self.transitions.is_empty()
                || self
                    .transition_types
                    .last()
                    .and_then(|index| self.offsets.get(usize::from(*index)))
                    .is_some_and(|offset| *offset == rules.standard_offset);
        };
        if self.transitions.is_empty() {
            return false;
        }
        let Some(last) = self.transitions.last() else {
            return false;
        };
        let start = self
            .transitions
            .partition_point(|transition| last.saturating_sub(*transition) > 370 * 86_400);
        if self.transitions.len().saturating_sub(start) < 2 {
            return false;
        }
        let mut standard_seen = false;
        let mut daylight_seen = false;
        for (transition, type_index) in self.transitions[start..]
            .iter()
            .zip(&self.transition_types[start..])
        {
            let Some(after) = transition
                .checked_add(1)
                .and_then(|timestamp| OffsetDateTime::from_unix_timestamp(timestamp).ok())
            else {
                return false;
            };
            let Some(expected) = rules.offset_at(after) else {
                return false;
            };
            let Some(actual) = self.offsets.get(usize::from(*type_index)) else {
                return false;
            };
            if *actual != expected.whole_seconds() {
                return false;
            }
            match self.abbreviations.get(usize::from(*type_index)) {
                Some(abbreviation) if abbreviation == &rules.standard_name => standard_seen = true,
                Some(abbreviation) if abbreviation == &daylight.name => daylight_seen = true,
                _ => return false,
            }
        }
        standard_seen && daylight_seen
    }
}

#[cfg(unix)]
const fn unix_o_nonblock() -> i32 {
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "mips", target_arch = "mips64")
    ))]
    const VALUE: i32 = 0x80;
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        not(any(target_arch = "mips", target_arch = "mips64"))
    ))]
    const VALUE: i32 = 0o4000;
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "visionos",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd"
    ))]
    const VALUE: i32 = 0x4;
    #[cfg(any(target_os = "solaris", target_os = "illumos", target_os = "haiku"))]
    const VALUE: i32 = 0x80;
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "visionos",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "solaris",
        target_os = "illumos",
        target_os = "haiku"
    )))]
    compile_error!("unsupported Unix target for O_NONBLOCK");
    VALUE
}

#[derive(Debug)]
struct TzHeader {
    version: u8,
    gmt_count: usize,
    standard_count: usize,
    leap_count: usize,
    time_count: usize,
    type_count: usize,
    char_count: usize,
}

impl TzHeader {
    fn read(reader: &mut BinaryReader<'_>) -> Option<Self> {
        let header = reader.take(44)?;
        if header.get(..4)? != b"TZif" {
            return None;
        }
        let version = *header.get(4)?;
        if !matches!(version, 0 | b'1' | b'2' | b'3' | b'4') {
            return None;
        }
        let count = |index: usize| {
            read_u32(header.get(20 + index * 4..24 + index * 4)?)
                .and_then(|value| usize::try_from(value).ok())
        };
        Some(Self {
            version,
            gmt_count: count(0)?,
            standard_count: count(1)?,
            leap_count: count(2)?,
            time_count: count(3)?,
            type_count: count(4)?,
            char_count: count(5)?,
        })
    }
}

struct BinaryReader<'a> {
    data: &'a [u8],
    position: usize,
}

impl<'a> BinaryReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, position: 0 }
    }

    fn take(&mut self, count: usize) -> Option<&'a [u8]> {
        let end = self.position.checked_add(count)?;
        let bytes = self.data.get(self.position..end)?;
        self.position = end;
        Some(bytes)
    }

    fn read_signed(&mut self, width: usize) -> Option<i64> {
        match width {
            4 => Some(i64::from(read_i32(self.take(4)?)?)),
            8 => read_i64(self.take(8)?),
            _ => None,
        }
    }

    fn remaining(&self) -> &'a [u8] {
        self.data.get(self.position..).unwrap_or_default()
    }
}

fn read_u32(bytes: &[u8]) -> Option<u32> {
    Some(u32::from_be_bytes(bytes.try_into().ok()?))
}

fn read_i32(bytes: &[u8]) -> Option<i32> {
    Some(i32::from_be_bytes(bytes.try_into().ok()?))
}

fn read_i64(bytes: &[u8]) -> Option<i64> {
    Some(i64::from_be_bytes(bytes.try_into().ok()?))
}

struct PosixRules {
    standard_name: String,
    standard_offset: i32,
    daylight: Option<PosixDaylight>,
}

struct PosixDaylight {
    name: String,
    offset: i32,
    start: PosixRule,
    end: PosixRule,
}

#[derive(Clone, Copy)]
struct PosixRule {
    day: PosixRuleDay,
    local_seconds: i64,
}

#[derive(Clone, Copy)]
enum PosixRuleDay {
    MonthWeek { month: u8, week: u8, weekday: u8 },
    JulianNoLeap(u16),
    Julian(u16),
}

impl PosixRules {
    fn parse(footer: &str) -> Option<Self> {
        let text = footer.trim();
        let (standard_name, standard_text) = parse_posix_name(text)?;
        let (standard_seconds, rest) = parse_signed_clock(standard_text)?;
        let standard_offset = standard_seconds.checked_neg()?;
        if rest.is_empty() {
            return Some(Self {
                standard_name: standard_name.to_owned(),
                standard_offset,
                daylight: None,
            });
        }
        let (daylight_name, daylight_text) = parse_posix_name(rest)?;
        let (daylight_seconds, rest) = if daylight_text.starts_with(',') {
            (None, daylight_text)
        } else {
            let (seconds, rest) = parse_signed_clock(daylight_text)?;
            (Some(seconds), rest)
        };
        let offset = daylight_seconds
            .map_or_else(|| standard_offset.checked_add(3_600), i32::checked_neg)?;
        let (start_text, end_text) = rest.strip_prefix(',')?.split_once(',')?;
        Some(Self {
            standard_name: standard_name.to_owned(),
            standard_offset,
            daylight: Some(PosixDaylight {
                name: daylight_name.to_owned(),
                offset,
                start: PosixRule::parse(start_text)?,
                end: PosixRule::parse(end_text)?,
            }),
        })
    }

    fn offset_at(&self, instant: OffsetDateTime) -> Option<UtcOffset> {
        let Some(daylight) = &self.daylight else {
            return UtcOffset::from_whole_seconds(self.standard_offset).ok();
        };
        let year = instant.year();
        let start = daylight.start.transition_utc(year, self.standard_offset)?;
        let end = daylight.end.transition_utc(year, daylight.offset)?;
        let timestamp = instant.unix_timestamp();
        let daylight_active = if start < end {
            start <= timestamp && timestamp < end
        } else {
            start <= timestamp || timestamp < end
        };
        UtcOffset::from_whole_seconds(if daylight_active {
            daylight.offset
        } else {
            self.standard_offset
        })
        .ok()
    }
}

impl PosixRule {
    fn parse(text: &str) -> Option<Self> {
        let (day_text, time_text) = text
            .split_once('/')
            .map_or((text, None), |(day, time)| (day, Some(time)));
        let local_seconds = time_text.map_or(Some(7_200_i32), |time| {
            parse_signed_clock(time)
                .filter(|(_, rest)| rest.is_empty())
                .map(|(seconds, _)| seconds)
        })?;
        let day = if let Some(body) = day_text.strip_prefix('M') {
            let (month, rest) = body.split_once('.')?;
            let (week, weekday) = rest.split_once('.')?;
            let month = u8::try_from(month.parse::<u32>().ok()?).ok()?;
            let week = u8::try_from(week.parse::<u32>().ok()?).ok()?;
            let weekday = u8::try_from(weekday.parse::<u32>().ok()?).ok()?;
            if !(1..=12).contains(&month) || !(1..=5).contains(&week) || weekday > 6 {
                return None;
            }
            PosixRuleDay::MonthWeek {
                month,
                week,
                weekday,
            }
        } else if let Some(body) = day_text.strip_prefix('J') {
            let ordinal = body.parse::<u16>().ok()?;
            if !(1..=365).contains(&ordinal) {
                return None;
            }
            PosixRuleDay::JulianNoLeap(ordinal)
        } else {
            let ordinal = day_text.parse::<u16>().ok()?;
            if ordinal > 365 {
                return None;
            }
            PosixRuleDay::Julian(ordinal)
        };
        Some(Self {
            day,
            local_seconds: i64::from(local_seconds),
        })
    }

    fn transition_utc(self, year: i32, offset_before: i32) -> Option<i64> {
        let date = match self.day {
            PosixRuleDay::MonthWeek {
                month,
                week,
                weekday,
            } => month_week_date(year, month, week, weekday)?,
            PosixRuleDay::JulianNoLeap(ordinal) => {
                let ordinal = if is_leap_year(year) && ordinal >= 60 {
                    ordinal.checked_add(1)?
                } else {
                    ordinal
                };
                Date::from_ordinal_date(year, ordinal).ok()?
            }
            PosixRuleDay::Julian(ordinal) => {
                Date::from_ordinal_date(year, ordinal.checked_add(1)?).ok()?
            }
        };
        PrimitiveDateTime::new(date, Time::MIDNIGHT)
            .assume_utc()
            .unix_timestamp()
            .checked_add(self.local_seconds)?
            .checked_sub(i64::from(offset_before))
    }
}

fn month_week_date(year: i32, month: u8, week: u8, weekday: u8) -> Option<Date> {
    let month = Month::try_from(month).ok()?;
    let first = Date::from_calendar_date(year, month, 1).ok()?;
    let first_weekday = weekday_number(first.weekday());
    let offset = u16::from((7 + weekday - first_weekday) % 7);
    let mut day = 1_u8.saturating_add(u8::try_from(offset).ok()?);
    day = day.checked_add((week.saturating_sub(1)).checked_mul(7)?)?;
    let last_day = match month {
        Month::January
        | Month::March
        | Month::May
        | Month::July
        | Month::August
        | Month::October
        | Month::December => 31,
        Month::April | Month::June | Month::September | Month::November => 30,
        Month::February if is_leap_year(year) => 29,
        Month::February => 28,
    };
    if day > last_day {
        day = day.checked_sub(7)?;
    }
    Date::from_calendar_date(year, month, day).ok()
}

fn weekday_number(weekday: time::Weekday) -> u8 {
    match weekday {
        time::Weekday::Sunday => 0,
        time::Weekday::Monday => 1,
        time::Weekday::Tuesday => 2,
        time::Weekday::Wednesday => 3,
        time::Weekday::Thursday => 4,
        time::Weekday::Friday => 5,
        time::Weekday::Saturday => 6,
    }
}

const fn is_leap_year(year: i32) -> bool {
    year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
}

fn parse_posix_name(text: &str) -> Option<(&str, &str)> {
    if text.starts_with('<') {
        let close = text.find('>')?;
        if close <= 1
            || !text
                .get(1..close)?
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'-'))
        {
            return None;
        }
        return Some((text.get(1..close)?, text.get(close.checked_add(1)?..)?));
    }
    let end = text
        .find(|character: char| character.is_ascii_digit() || matches!(character, '+' | '-' | ','))
        .unwrap_or(text.len());
    let name = text.get(..end)?;
    if name.is_empty() || !name.bytes().all(|byte| byte.is_ascii_alphabetic()) {
        return None;
    }
    Some((name, text.get(end..)?))
}

fn parse_posix_fixed_offset(footer: &str) -> Option<UtcOffset> {
    let body = footer.trim();
    let digit =
        body.find(|character: char| character.is_ascii_digit() || matches!(character, '+' | '-'))?;
    let (name, offset) = body.split_at(digit);
    if name.is_empty()
        || !name.chars().all(|character| {
            character.is_ascii_alphabetic()
                || character == '<'
                || character == '>'
                || character == '+'
                || character == '-'
        })
    {
        return None;
    }
    let (seconds, remainder) = parse_signed_clock(offset)?;
    if !remainder.is_empty() {
        return None;
    }
    UtcOffset::from_whole_seconds(seconds.checked_neg()?).ok()
}

fn parse_signed_clock(text: &str) -> Option<(i32, &str)> {
    let (sign, unsigned) = match text.as_bytes().first() {
        Some(b'-') => (-1, text.get(1..)?),
        Some(b'+') => (1, text.get(1..)?),
        _ => (1, text),
    };
    let digit_count = unsigned.bytes().take_while(u8::is_ascii_digit).count();
    if digit_count == 0 || digit_count > 2 {
        return None;
    }
    let hours: i32 = unsigned.get(..digit_count)?.parse().ok()?;
    if hours > 24 {
        return None;
    }
    let mut rest = unsigned.get(digit_count..)?;
    let mut components = [0_i32; 2];
    for target in &mut components {
        if !rest.starts_with(':') {
            break;
        }
        let digits = rest.get(1..3)?;
        if digits.len() != 2 || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        let component: i32 = digits.parse().ok()?;
        if component > 59 {
            return None;
        }
        *target = component;
        rest = rest.get(3..)?;
    }
    let seconds = hours
        .checked_mul(3_600)?
        .checked_add(components[0].checked_mul(60)?)?
        .checked_add(components[1])?;
    Some((sign * seconds, rest))
}

#[derive(Clone, Copy)]
struct Clock {
    hour: u8,
    minute: u8,
}

impl Clock {
    fn parse(scanner: &mut Scanner<'_>) -> Option<Self> {
        let hour = scanner.parse_u32(2)?;
        if scanner.peek() == Some(b':') {
            scanner.position = scanner.position.checked_add(1)?;
        } else {
            let meridiem = scanner.consume_meridiem();
            return Self::from_parts(hour, None, meridiem);
        }
        let minute = scanner.parse_fixed_digits(2)?;
        let meridiem = scanner.consume_meridiem();
        Self::from_parts(hour, Some(minute), meridiem)
    }

    fn from_parts(hour: u32, minute: Option<u32>, meridiem: Option<bool>) -> Option<Self> {
        if minute.is_none() && meridiem.is_none() {
            return None;
        }
        let minute = minute.unwrap_or(0);
        if minute > 59 {
            return None;
        }
        let hour = match meridiem {
            Some(pm) => {
                if !(1..=12).contains(&hour) {
                    return None;
                }
                (hour % 12) + if pm { 12 } else { 0 }
            }
            None if hour <= 23 => hour,
            None => return None,
        };
        Some(Self {
            hour: u8::try_from(hour).ok()?,
            minute: u8::try_from(minute).ok()?,
        })
    }

    fn time(self) -> Option<Time> {
        Time::from_hms(self.hour, self.minute, 0).ok()
    }
}

fn parse_reset_candidate(text: &str, now: OffsetDateTime, host_zone: &ZoneLocation) -> Option<f64> {
    let mut scanner = Scanner::new(text);
    scanner.skip_whitespace();
    let _ = scanner.consume_word("at");
    if scanner
        .peek()
        .is_some_and(|byte| byte.is_ascii_alphabetic())
    {
        return parse_month_first(&mut scanner, now, host_zone);
    }
    if looks_like_iso_date(scanner.remaining()) {
        return parse_iso_reset(&mut scanner, now, host_zone);
    }
    parse_clock_reset(&mut scanner, now, host_zone)
}

fn parse_month_first(
    scanner: &mut Scanner<'_>,
    now: OffsetDateTime,
    host_zone: &ZoneLocation,
) -> Option<f64> {
    let month = scanner.parse_month()?;
    scanner.skip_whitespace();
    let day = scanner.parse_u32(2)?;
    let _ = scanner.consume(b',');
    scanner.skip_whitespace();
    let _ = scanner.consume_word("at");
    let clock = Clock::parse(scanner)?;
    let zone = scanner.parse_zone_parentheses().ok()?;
    if scanner.peek().is_some_and(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let location = zone.as_deref().map_or_else(
        || host_zone.clone(),
        |name| ZoneLocation::Named(name.to_owned()),
    );
    resolve_dated(now, &location, month, day, clock)
}

fn looks_like_iso_date(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.len() >= 10
        && bytes
            .get(..4)
            .is_some_and(|digits| digits.iter().all(u8::is_ascii_digit))
        && bytes.get(4) == Some(&b'-')
        && bytes.get(7) == Some(&b'-')
}

fn parse_iso_reset(
    scanner: &mut Scanner<'_>,
    now: OffsetDateTime,
    host_zone: &ZoneLocation,
) -> Option<f64> {
    let year = scanner.parse_fixed_digits(4)?;
    scanner.consume(b'-')?;
    let month = scanner.parse_fixed_digits(2)?;
    scanner.consume(b'-')?;
    let day = scanner.parse_fixed_digits(2)?;
    if !scanner
        .peek()
        .is_some_and(|byte| matches!(byte, b'T' | b't' | b' '))
    {
        return None;
    }
    scanner.position = scanner.position.checked_add(1)?;
    let time = scanner.parse_fixed_time()?;
    let month = Month::try_from(u8::try_from(month).ok()?).ok()?;
    let date =
        Date::from_calendar_date(i32::try_from(year).ok()?, month, u8::try_from(day).ok()?).ok()?;
    let wall = PrimitiveDateTime::new(date, time);
    if scanner.peek() == Some(b'Z') || scanner.peek() == Some(b'z') {
        scanner.position = scanner.position.checked_add(1)?;
        return Some(to_unix_seconds(wall.assume_utc()));
    }
    if scanner
        .peek()
        .is_some_and(|byte| matches!(byte, b'+' | b'-'))
    {
        let offset = scanner.parse_numeric_zone()?;
        return Some(to_unix_seconds(wall.assume_offset(offset)));
    }
    let zone = scanner.parse_zone_parentheses().ok()?;
    let location = zone.map_or_else(|| host_zone.clone(), ZoneLocation::Named);
    resolve_wall(wall, now, &location)
}

fn parse_clock_reset(
    scanner: &mut Scanner<'_>,
    now: OffsetDateTime,
    host_zone: &ZoneLocation,
) -> Option<f64> {
    let clock = Clock::parse(scanner)?;
    let zone = scanner.parse_zone_parentheses().ok()?;
    let before_on = scanner.position;
    if scanner.consume_on_date() {
        if looks_like_iso_date(scanner.remaining()) {
            return None;
        }
        if looks_like_month_day(scanner.remaining()) {
            let month = scanner.parse_month()?;
            scanner.skip_whitespace();
            let day = scanner.parse_u32(2)?;
            let after_zone = scanner.parse_zone_parentheses().ok()?;
            let location = zone
                .or(after_zone)
                .map_or_else(|| host_zone.clone(), ZoneLocation::Named);
            return resolve_dated(now, &location, month, day, clock);
        }
        scanner.position = before_on;
    }
    if let Some(delta) = scanner.parse_announced_delta() {
        return Some(to_unix_seconds(now) + delta);
    }
    let location = zone.map_or_else(|| host_zone.clone(), ZoneLocation::Named);
    resolve_next_clock(now, &location, clock)
}

fn looks_like_month_day(text: &str) -> bool {
    let bytes = text.as_bytes();
    let letters = bytes
        .iter()
        .take_while(|byte| byte.is_ascii_alphabetic())
        .count();
    if !(3..=9).contains(&letters) {
        return false;
    }
    let mut index = letters;
    if bytes.get(index) == Some(&b'.') {
        index = index.saturating_add(1);
    }
    while bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
        index = index.saturating_add(1);
    }
    let digits = bytes
        .get(index..)
        .unwrap_or_default()
        .iter()
        .take(2)
        .take_while(|byte| byte.is_ascii_digit())
        .count();
    digits > 0
        && !bytes
            .get(index.saturating_add(digits))
            .is_some_and(u8::is_ascii_digit)
}

fn resolve_dated(
    now: OffsetDateTime,
    location: &ZoneLocation,
    month: u8,
    day: u32,
    clock: Clock,
) -> Option<f64> {
    let offset = location.offset_at(now)?;
    let local_now = now.to_offset(offset);
    let month = Month::try_from(month).ok()?;
    let mut year = local_now.year();
    let date = Date::from_calendar_date(year, month, u8::try_from(day).ok()?).ok()?;
    let wall = PrimitiveDateTime::new(date, clock.time()?);
    let mut instant = resolve_wall(wall, now, location)?;
    if instant < to_unix_seconds(now) - RESET_LOOKBACK_SECONDS {
        year = year.checked_add(1)?;
        let date = Date::from_calendar_date(year, month, u8::try_from(day).ok()?).ok()?;
        instant = resolve_wall(PrimitiveDateTime::new(date, clock.time()?), now, location)?;
    }
    Some(instant)
}

fn resolve_next_clock(now: OffsetDateTime, location: &ZoneLocation, clock: Clock) -> Option<f64> {
    let offset = location.offset_at(now)?;
    let local_now = now.to_offset(offset);
    let wall = PrimitiveDateTime::new(local_now.date(), clock.time()?);
    let mut instant = resolve_wall(wall, now, location)?;
    if instant < to_unix_seconds(now) - 60.0 {
        let tomorrow = local_now.date().next_day()?;
        instant = resolve_wall(
            PrimitiveDateTime::new(tomorrow, clock.time()?),
            now,
            location,
        )?;
    }
    Some(instant)
}

fn resolve_wall(
    wall: PrimitiveDateTime,
    _now: OffsetDateTime,
    location: &ZoneLocation,
) -> Option<f64> {
    let naive = wall.assume_utc();
    let offset = location.offset_at(naive)?;
    Some(to_unix_seconds(wall.assume_offset(offset)))
}

#[allow(clippy::cast_possible_truncation)]
fn from_unix_nanos(seconds: f64) -> Option<OffsetDateTime> {
    if !seconds.is_finite() {
        return None;
    }
    let nanos = seconds * 1_000_000_000.0;
    OffsetDateTime::from_unix_timestamp_nanos(nanos.round() as i128).ok()
}

#[allow(clippy::cast_precision_loss)]
fn to_unix_seconds(instant: OffsetDateTime) -> f64 {
    instant.unix_timestamp() as f64 + f64::from(instant.nanosecond()) / 1_000_000_000.0
}

struct MalformedZone;

struct Scanner<'a> {
    text: &'a str,
    position: usize,
}

impl<'a> Scanner<'a> {
    const fn new(text: &'a str) -> Self {
        Self { text, position: 0 }
    }

    fn remaining(&self) -> &'a str {
        self.text.get(self.position..).unwrap_or_default()
    }

    fn peek(&self) -> Option<u8> {
        self.text.as_bytes().get(self.position).copied()
    }

    fn consume(&mut self, byte: u8) -> Option<()> {
        if self.peek()? == byte {
            self.position = self.position.checked_add(1)?;
            Some(())
        } else {
            None
        }
    }

    fn skip_whitespace(&mut self) {
        while let Some(character) = self.remaining().chars().next() {
            if !character.is_whitespace() {
                break;
            }
            self.position = self.position.saturating_add(character.len_utf8());
        }
    }

    fn consume_word(&mut self, word: &str) -> bool {
        self.skip_whitespace();
        let Some(rest) = self.text.get(self.position..) else {
            return false;
        };
        let Some(prefix) = rest.get(..word.len()) else {
            return false;
        };
        if !prefix.eq_ignore_ascii_case(word)
            || rest
                .get(word.len()..)
                .and_then(|tail| tail.chars().next())
                .is_some_and(|character| character.is_alphanumeric() || character == '_')
        {
            return false;
        }
        self.position = self.position.saturating_add(word.len());
        self.skip_whitespace();
        true
    }

    fn parse_u32(&mut self, max_digits: usize) -> Option<u32> {
        let count = self
            .remaining()
            .bytes()
            .take(max_digits)
            .take_while(u8::is_ascii_digit)
            .count();
        if count == 0 {
            return None;
        }
        let value = self.remaining().get(..count)?.parse().ok()?;
        self.position = self.position.checked_add(count)?;
        Some(value)
    }

    fn parse_fixed_digits(&mut self, count: usize) -> Option<u32> {
        let digits = self.remaining().get(..count)?;
        if !digits.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        self.position = self.position.checked_add(count)?;
        digits.parse().ok()
    }

    fn parse_fixed_time(&mut self) -> Option<Time> {
        let hour = self.parse_fixed_digits(2)?;
        self.consume(b':')?;
        let minute = self.parse_fixed_digits(2)?;
        let (second, nanosecond) = if self.peek() == Some(b':') {
            self.position = self.position.checked_add(1)?;
            let second = self.parse_fixed_digits(2)?;
            let nanosecond = if self.peek() == Some(b'.') {
                self.position = self.position.checked_add(1)?;
                let count = self
                    .remaining()
                    .bytes()
                    .take_while(u8::is_ascii_digit)
                    .count();
                if count == 0 {
                    return None;
                }
                let digits = self.remaining().get(..count)?.as_bytes();
                let mut nanosecond = 0_u32;
                for index in 0..9 {
                    nanosecond *= 10;
                    if let Some(digit) = digits.get(index) {
                        nanosecond += u32::from(digit.saturating_sub(b'0'));
                    }
                }
                self.position = self.position.checked_add(count)?;
                nanosecond
            } else {
                0
            };
            (second, nanosecond)
        } else {
            (0, 0)
        };
        Time::from_hms_nano(
            u8::try_from(hour).ok()?,
            u8::try_from(minute).ok()?,
            u8::try_from(second).ok()?,
            nanosecond,
        )
        .ok()
    }

    fn consume_meridiem(&mut self) -> Option<bool> {
        self.skip_whitespace();
        let rest = self.remaining();
        if rest.len() >= 2
            && rest
                .get(..2)
                .is_some_and(|value| value.eq_ignore_ascii_case("am"))
        {
            self.position = self.position.saturating_add(2);
            return Some(false);
        }
        if rest.len() >= 2
            && rest
                .get(..2)
                .is_some_and(|value| value.eq_ignore_ascii_case("pm"))
        {
            self.position = self.position.saturating_add(2);
            return Some(true);
        }
        None
    }

    fn parse_month(&mut self) -> Option<u8> {
        self.skip_whitespace();
        let prefix = self.remaining().get(..3)?;
        let month = [
            "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
        ]
        .into_iter()
        .position(|month| prefix.eq_ignore_ascii_case(month))?;
        let count = self
            .remaining()
            .bytes()
            .take_while(u8::is_ascii_alphabetic)
            .count();
        self.position = self.position.checked_add(count)?;
        if self.peek() == Some(b'.') {
            self.position = self.position.checked_add(1)?;
        }
        u8::try_from(month.checked_add(1)?).ok()
    }

    fn parse_zone_parentheses(&mut self) -> Result<Option<String>, MalformedZone> {
        let checkpoint = self.position;
        self.skip_whitespace();
        if self.peek() != Some(b'(') {
            for zone in ["UTC", "GMT", "Z"] {
                self.position = checkpoint;
                if self.consume_word(zone) {
                    return Ok(Some("UTC".to_owned()));
                }
            }
            self.position = checkpoint;
            return Ok(None);
        }
        let Some(rest) = self.remaining().get(1..) else {
            self.position = checkpoint;
            return Err(MalformedZone);
        };
        let Some(close) = rest.find(')') else {
            self.position = checkpoint;
            return Err(MalformedZone);
        };
        if close == 0 || close > 128 {
            self.position = checkpoint;
            return Err(MalformedZone);
        }
        let Some(name) = rest.get(..close) else {
            self.position = checkpoint;
            return Err(MalformedZone);
        };
        let announced_delta = name
            .get(..2)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("in"))
            && name
                .get(2..)
                .and_then(|tail| tail.chars().next())
                .is_some_and(|character| character.is_whitespace() || character == '~');
        if announced_delta {
            self.position = checkpoint;
            return Ok(None);
        }
        if !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'+' | b'-' | b'/'))
        {
            self.position = checkpoint;
            return Err(MalformedZone);
        }
        self.position = self.position.saturating_add(close).saturating_add(2);
        Ok(Some(name.to_owned()))
    }

    fn consume_on_date(&mut self) -> bool {
        let checkpoint = self.position;
        if self.consume_word("on") {
            return true;
        }
        self.position = checkpoint;
        false
    }

    fn parse_announced_delta(&mut self) -> Option<f64> {
        self.skip_whitespace();
        let rest = self.remaining().get(1..)?;
        if self.peek() != Some(b'(') {
            return None;
        }
        let close = rest.find(')')?;
        let body = rest.get(..close)?;
        let mut scanner = Scanner::new(body);
        if !scanner.consume_word("in") {
            return None;
        }
        let _ = scanner.consume(b'~');
        scanner.skip_whitespace();
        parse_duration(scanner.remaining(), false)
    }

    fn parse_numeric_zone(&mut self) -> Option<UtcOffset> {
        let rest = self.remaining();
        let sign = match rest.as_bytes().first()? {
            b'-' => -1,
            b'+' => 1,
            _ => return None,
        };
        let hour: i32 = rest.get(1..3)?.parse().ok()?;
        let (minute_text, offset_length) = if rest.as_bytes().get(3) == Some(&b':') {
            (rest.get(4..6)?, 6)
        } else {
            (rest.get(3..5)?, 5)
        };
        if !rest.get(1..3)?.bytes().all(|byte| byte.is_ascii_digit())
            || !minute_text.bytes().all(|byte| byte.is_ascii_digit())
        {
            return None;
        }
        let minute: i32 = minute_text.parse().ok()?;
        // ISO-8601 numeric offsets stop at 23:59, while the `time` crate accepts
        // wider values, so reject out-of-range components explicitly.
        if hour > 23 || minute > 59 {
            return None;
        }
        self.position = self.position.checked_add(offset_length)?;
        UtcOffset::from_hms(
            i8::try_from(sign * hour).ok()?,
            i8::try_from(sign * minute).ok()?,
            0,
        )
        .ok()
    }
}

fn parse_duration(text: &str, allow_fraction: bool) -> Option<f64> {
    let mut scanner = Scanner::new(text);
    let mut total = 0.0_f64;
    let mut terms = 0_usize;
    loop {
        scanner.skip_whitespace();
        let _ = scanner.consume(b',');
        scanner.skip_whitespace();
        if scanner.peek().is_none() {
            break;
        }
        let number = if allow_fraction {
            scanner.parse_decimal()?
        } else {
            f64::from(scanner.parse_u32(9)?)
        };
        scanner.skip_whitespace();
        let unit_length = scanner
            .remaining()
            .bytes()
            .take_while(u8::is_ascii_alphabetic)
            .count();
        let unit = scanner.remaining().get(..unit_length)?.to_ascii_lowercase();
        let scale = match unit.as_str() {
            "d" | "day" | "days" => 86_400.0,
            "h" | "hr" | "hrs" | "hour" | "hours" => 3_600.0,
            "m" | "min" | "mins" | "minute" | "minutes" => 60.0,
            "s" | "sec" | "secs" | "second" | "seconds" => 1.0,
            "ms" | "msec" | "milliseconds" if allow_fraction => 0.001,
            _ => break,
        };
        if !number.is_finite() || number < 0.0 {
            return None;
        }
        total += number * scale;
        scanner.position = scanner.position.checked_add(unit_length)?;
        terms = terms.saturating_add(1);
        if terms > 5 {
            return None;
        }
    }
    (terms > 0 && total.is_finite()).then_some(total)
}

trait DecimalScanner {
    fn parse_decimal(&mut self) -> Option<f64>;
}

impl DecimalScanner for Scanner<'_> {
    fn parse_decimal(&mut self) -> Option<f64> {
        let count = self
            .remaining()
            .bytes()
            .take_while(|byte| byte.is_ascii_digit() || matches!(byte, b'.'))
            .count();
        if count == 0 || self.remaining().as_bytes().get(count) == Some(&b'.') {
            return None;
        }
        let value = self.remaining().get(..count)?.parse::<f64>().ok()?;
        self.position = self.position.checked_add(count)?;
        Some(value)
    }
}

fn find_ascii_case_insensitive(text: &str, needle: &str) -> Option<usize> {
    if needle.is_empty() || text.len() < needle.len() {
        return None;
    }
    text.as_bytes()
        .windows(needle.len())
        .position(|window| window.eq_ignore_ascii_case(needle.as_bytes()))
}

#[cfg(test)]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::expect_used,
    clippy::float_cmp
)]
mod tests {
    use time::{Date, Month, PrimitiveDateTime, Time, UtcOffset};

    use super::{
        MAX_RESET_MESSAGE_BYTES, reset_delay_from_message, reset_instant_from_message,
        reset_instant_from_message_in_zone, reset_instant_from_message_now,
    };

    fn epoch(year: i32, month: Month, day: u8, hour: u8, minute: u8, offset_hours: i8) -> f64 {
        let result = PrimitiveDateTime::new(
            Date::from_calendar_date(year, month, day).expect("valid date"),
            Time::from_hms(hour, minute, 0).expect("valid time"),
        )
        .assume_offset(UtcOffset::from_hms(offset_hours, 0, 0).expect("valid offset"));
        result.unix_timestamp() as f64
    }

    fn jst(year: i32, month: Month, day: u8, hour: u8, minute: u8) -> f64 {
        epoch(year, month, day, hour, minute, 9)
    }

    fn tokyo(text: &str, now: f64) -> Option<f64> {
        reset_instant_from_message_in_zone(text, now, "Asia/Tokyo")
    }

    #[test]
    fn weekly_wall_sentence_and_iso_instants_resolve_exactly() {
        let now = jst(2026, Month::November, 19, 9, 0);
        let text = "Provider said: HTTP 429: This request would exceed your account's rate limit. Please try again later.): You've hit your weekly limit \u{b7} resets Nov 20, 3pm (Asia/Tokyo)";
        assert_eq!(
            tokyo(text, now),
            Some(jst(2026, Month::November, 20, 15, 0))
        );
        assert_eq!(
            tokyo("quota exhausted; resets 2026-11-20T06:00:00Z", now),
            Some(jst(2026, Month::November, 20, 15, 0))
        );
        assert_eq!(
            tokyo("quota exhausted; resets 2026-11-20t06:00:00.5Z", now),
            Some(jst(2026, Month::November, 20, 15, 0) + 0.5)
        );
        assert_eq!(
            tokyo("quota exhausted; resets 2026-11-20T15:00:00+09:00", now),
            Some(jst(2026, Month::November, 20, 15, 0))
        );
        assert_eq!(
            tokyo("rate limit resets 2026-11-20 06:00", now),
            Some(jst(2026, Month::November, 20, 6, 0))
        );
        assert_eq!(
            tokyo("quota exhausted; resets 2026-11-20T15:00:00+0900", now),
            Some(jst(2026, Month::November, 20, 15, 0))
        );
    }

    #[test]
    fn twelve_hour_clock_conversion_matches_every_boundary() {
        let now = jst(2026, Month::November, 19, 9, 0);
        for (hour, minute, meridiem, expected_hour) in [
            (12, 0, "am", 0),
            (12, 0, "pm", 12),
            (3, 0, "pm", 15),
            (3, 30, "am", 3),
            (11, 5, "am", 11),
        ] {
            let text = format!(
                "rate limit resets Nov 20, {hour}{meridiem} (Asia/Tokyo)",
                hour = if minute == 0 {
                    format!("{hour}")
                } else {
                    format!("{hour}:{minute:02}")
                },
            );
            assert_eq!(
                tokyo(&text, now),
                Some(jst(2026, Month::November, 20, expected_hour, minute)),
                "{text}"
            );
        }
    }

    #[test]
    fn relative_wall_stays_with_the_relative_parser() {
        let now = jst(2026, Month::November, 19, 9, 0);
        let text = "You've hit your weekly limit \u{b7} resets in 4hr";
        assert_eq!(tokyo(text, now), None);
        assert_eq!(reset_delay_from_message(text), Some(4.0 * 3_600.0));
        assert_eq!(
            reset_delay_from_message("please retry in 33.4s"),
            Some(33.4)
        );
    }

    #[test]
    fn untrustworthy_shapes_and_out_of_horizon_hints_return_none() {
        let now = jst(2026, Month::November, 19, 9, 0);
        for text in [
            "the parser flag resets Nov 20, 3pm (Asia/Tokyo)",
            "rate limit resets Nov 20, 3pm (Not/AZone)",
            "rate limit resets Nov 20",
            "rate limit resets Nov 20, 25pm (Asia/Tokyo)",
            "rate limit resets Nov 32, 3pm (Asia/Tokyo)",
            "rate limit resets Nov 12, 3pm (Asia/Tokyo)",
            "rate limit resets Dec 30, 3pm (Asia/Tokyo)",
            "build succeeded in 42s",
            "",
        ] {
            assert_eq!(tokyo(text, now), None, "{text}");
        }
    }

    #[test]
    fn year_rollover_uses_the_next_occurrence() {
        let now = jst(2026, Month::December, 31, 9, 0);
        assert_eq!(
            tokyo("rate limit resets Jan 2, 3pm (Asia/Tokyo)", now),
            Some(jst(2027, Month::January, 2, 15, 0))
        );
    }

    #[test]
    fn now_default_reads_iso_but_refuses_missing_month() {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("current time")
            .as_secs_f64();
        let current = time::OffsetDateTime::from_unix_timestamp((now + 7_200.0) as i64)
            .expect("current instant")
            .to_offset(UtcOffset::UTC);
        let iso = format!(
            "rate limit resets {:04}-{:02}-{:02}T{:02}:{:02}",
            current.year(),
            u8::from(current.month()),
            current.day(),
            current.hour(),
            current.minute()
        );
        assert!(reset_instant_from_message_now(&iso).is_some());
        let no_month = format!(
            "rate limit resets {:02} {:02}:00",
            current.day(),
            current.hour()
        );
        assert_eq!(
            reset_instant_from_message_in_zone(&no_month, now, "UTC"),
            None
        );
    }

    #[test]
    fn localtime_trust_covers_every_macos_tzdb_spelling() {
        for trusted in [
            "/usr/share/zoneinfo/Europe/Paris",
            "/var/db/timezone/zoneinfo/Europe/Paris",
            "/var/db/timezone/tz/2025a.1.0/zoneinfo/Europe/Paris",
            "/private/var/db/timezone/zoneinfo/Europe/Paris",
            "/private/var/db/timezone/tz/2025a.1.0/zoneinfo/Europe/Paris",
        ] {
            assert!(
                super::is_trusted_localtime_target(std::path::Path::new(trusted)),
                "{trusted}"
            );
        }
        for untrusted in [
            "/etc/localtime",
            "/tmp/zoneinfo/Europe/Paris",
            "/usr/share/zoneinfo-evil/Europe/Paris",
            "/var/db/timezone/tzinfo/Europe/Paris",
        ] {
            assert!(
                !super::is_trusted_localtime_target(std::path::Path::new(untrusted)),
                "{untrusted}"
            );
        }
    }

    #[test]
    fn dateless_clock_uses_next_occurrence_and_announced_delta_wins() {
        let text = "You've hit your weekly limit \u{b7} resets 3pm (Asia/Tokyo)";
        assert_eq!(
            tokyo(text, jst(2026, Month::November, 19, 12, 0)),
            Some(jst(2026, Month::November, 19, 15, 0))
        );
        assert_eq!(
            tokyo(text, jst(2026, Month::November, 19, 16, 0)),
            Some(jst(2026, Month::November, 20, 15, 0))
        );
        let now = jst(2026, Month::November, 20, 8, 53);
        assert_eq!(
            tokyo(
                "Provider said: HTTP 429: The usage limit has been reached\n\nLimit resets at 09:31 (in 38m).",
                now
            ),
            Some(now + 38.0 * 60.0)
        );
        assert_eq!(
            tokyo("rate limit resets at 00:31 (in 38m)", now),
            Some(now + 38.0 * 60.0)
        );
        assert_eq!(
            tokyo("rate limit resets 3pm (Not/AZone) (in 30m)", now),
            Some(now + 30.0 * 60.0)
        );
    }

    #[test]
    fn bare_and_malformed_clocks_are_rejected() {
        let now = jst(2026, Month::November, 19, 8, 53);
        for text in [
            "the nightly job resets 3pm (Asia/Tokyo)",
            "rate limit resets 2026-11-20",
            "rate limit resets at 25:00",
            "rate limit resets 5 times per hour",
            "quota resets 0",
            "rate limit resets 12 days later",
            "rate limit resets at 15",
            "rate limit resets Nov 20, 5 requests",
        ] {
            assert_eq!(tokyo(text, now), None, "{text}");
        }
    }

    #[test]
    fn compound_announced_deltas_take_precedence() {
        let now = jst(2026, Month::November, 20, 8, 53);
        for (text, seconds) in [
            ("Limit resets at 09:31 (in 1h 38m).", 98.0 * 60.0),
            ("Limit resets at 09:31 (in 2hr, 15min).", 135.0 * 60.0),
            ("Limit resets at 09:31 (in 1d 4h).", 28.0 * 3_600.0),
            ("Limit resets at 04:04 (in 1m).", 60.0),
        ] {
            assert_eq!(tokyo(text, now), Some(now + seconds), "{text}");
        }
    }

    #[test]
    fn bare_daily_clock_parses_next_host_occurrence() {
        let now = jst(2026, Month::December, 25, 13, 0);
        let text = "You've hit your daily limit \u{b7} resets 23:52 \u{b7} add credits and turn on Keep going in /billing topup";
        assert_eq!(
            tokyo(text, now),
            Some(jst(2026, Month::December, 25, 23, 52))
        );
    }

    #[test]
    fn time_first_dates_never_downgrade_or_accept_invalid_dates() {
        let now = jst(2026, Month::November, 19, 9, 0);
        let first = "You've hit your weekly limit \u{b7} resets at 3pm (Asia/Tokyo) on Nov 20";
        let second = "You've hit your weekly limit \u{b7} resets 3pm on Nov 20 (Asia/Tokyo)";
        for text in [first, second] {
            assert_eq!(
                tokyo(text, now),
                Some(jst(2026, Month::November, 20, 15, 0))
            );
        }
        assert_eq!(tokyo(first, jst(2026, Month::December, 25, 13, 0)), None);
        assert_eq!(
            tokyo("rate limit resets at 3pm (Asia/Tokyo) on Nov 32", now),
            None
        );
        assert_eq!(tokyo("rate limit resets at 3pm on 2026-12-30", now), None);
        assert_eq!(
            tokyo(
                "You've hit your weekly limit \u{b7} resets 3pm (Asia/Tokyo) on your account",
                jst(2026, Month::November, 19, 12, 0)
            ),
            Some(jst(2026, Month::November, 19, 15, 0))
        );
    }

    #[test]
    fn general_iana_zones_use_transition_data_not_fixed_offset_guesses() {
        let summer = epoch(2026, Month::July, 8, 9, 0, -4);
        let winter = epoch(2026, Month::January, 8, 9, 0, -5);
        let summer_reset = reset_instant_from_message_in_zone(
            "rate limit resets Jul 9, 3pm (America/New_York)",
            summer,
            "UTC",
        );
        let winter_reset = reset_instant_from_message_in_zone(
            "rate limit resets Jan 9, 3pm (America/New_York)",
            winter,
            "UTC",
        );
        assert_eq!(summer_reset, Some(epoch(2026, Month::July, 9, 15, 0, -4)));
        assert_eq!(
            winter_reset,
            Some(epoch(2026, Month::January, 9, 15, 0, -5))
        );

        let future = epoch(2045, Month::July, 8, 9, 0, -4);
        assert_eq!(
            reset_instant_from_message_in_zone(
                "rate limit resets Jul 9, 3pm (America/New_York)",
                future,
                "UTC",
            ),
            Some(epoch(2045, Month::July, 9, 15, 0, -4))
        );
        assert_eq!(
            reset_instant_from_message_in_zone(
                "rate limit resets Jul 9, 3pm (Asia/Tokyo)",
                future,
                "UTC",
            ),
            Some(epoch(2045, Month::July, 9, 15, 0, 9))
        );
    }

    #[test]
    fn contradictory_footer_abbreviations_or_offsets_fail_closed() {
        let authoritative = || super::Zone {
            transitions: vec![
                epoch(2037, Month::July, 9, 15, 0, -4) as i64,
                epoch(2038, Month::January, 9, 15, 0, -5) as i64,
            ],
            transition_types: vec![0, 1],
            offsets: vec![-4 * 3_600, -5 * 3_600],
            abbreviations: vec!["EDT".to_owned(), "EST".to_owned()],
            posix_footer: "EST5EDT,M3.2.0,M11.1.0".to_owned(),
            posix_rules: super::PosixRules::parse("EST5EDT,M3.2.0,M11.1.0"),
        };
        let valid = authoritative();
        assert!(
            valid
                .posix_rules
                .as_ref()
                .is_some_and(|rules| valid.footer_is_consistent(rules))
        );

        let mut wrong_name = authoritative();
        wrong_name.abbreviations[0] = "WRONG".to_owned();
        assert!(
            wrong_name
                .posix_rules
                .as_ref()
                .is_some_and(|rules| !wrong_name.footer_is_consistent(rules))
        );

        let mut wrong_offset = authoritative();
        wrong_offset.posix_rules = super::PosixRules::parse("EST6EDT,M3.2.0,M11.1.0");
        assert!(
            wrong_offset
                .posix_rules
                .as_ref()
                .is_some_and(|rules| !wrong_offset.footer_is_consistent(rules))
        );
    }

    #[test]
    fn hostile_sizes_nonfinite_clocks_and_out_of_range_values_fail_closed() {
        let now = jst(2026, Month::November, 19, 9, 0);
        assert_eq!(tokyo(&"x".repeat(MAX_RESET_MESSAGE_BYTES + 1), now), None);
        assert_eq!(tokyo("rate limit resets 3pm", f64::NAN), None);
        assert_eq!(tokyo("rate limit resets 3pm", f64::INFINITY), None);
        assert_eq!(
            reset_instant_from_message("unrelated prose resets 3pm", now),
            None
        );
        for text in [
            "rate limit resets at 3pm on Nov 2 (UTC)",
            "rate limit resets 3pm (../../UTC)",
            "rate limit resets 3pm (Asia/Tokyo",
            "rate limit resets 2026-13-20T06:00Z",
            "rate limit resets 2026-11-20T25:00Z",
            "rate limit resets 2026-11-20T06:00+25:00",
            "rate limit resets 2026-11-20t06:00:00.Z",
        ] {
            assert_eq!(tokyo(text, now), None, "{text}");
        }
    }

    #[test]
    fn every_relative_field_and_absolute_delay_grammar_is_covered() {
        let now = epoch(2026, Month::November, 20, 8, 53, 0);
        let utc = super::ZoneLocation::Named("UTC".to_owned());
        for (text, expected) in [
            ("quotaResetDelay: \"5000ms\"", 5.0),
            ("quotaResetDelay: 2.5s", 2.5),
            ("please retry 12.5 seconds", 12.5),
            ("retry later; retry after 2.5 seconds", 2.5),
            ("'resets_in_seconds': 30995}", 30_995.0),
            ("\"resets_in_seconds\": \"12.5\"", 12.5),
            ("resets_in_seconds=42,", 42.0),
            ("available again in 15m", 900.0),
            ("available again at 09:31 UTC", 2_280.0),
            ("try again soon; try again in 15m", 900.0),
            ("available again soon; available again in 15m", 900.0),
            ("available soon; available in 20s", 20.0),
            ("rate limit resets at 09:31 UTC", 2_280.0),
            ("try again at 2026-11-20T10:00:00Z", 4_020.0),
            ("rate limit resets at 2026-11-19T10:00:00Z", 0.0),
        ] {
            assert_eq!(
                super::reset_delay_at(text, now, &utc),
                Some(expected),
                "{text}"
            );
        }
        for text in [
            "resets_in_seconds: -1",
            "resets_in_seconds: 12seconds",
            "resets_in_seconds: 12 trailing",
            "quotaResetDelay5000ms",
            "rate limit resets at 15",
        ] {
            assert_eq!(super::reset_delay_at(text, now, &utc), None, "{text}");
        }
    }

    #[test]
    fn tzif_counts_are_bounded_by_the_remaining_block_before_allocation() {
        let mut valid = vec![0_u8; 54];
        valid[..4].copy_from_slice(b"TZif");
        valid[36..40].copy_from_slice(&1_u32.to_be_bytes());
        valid[40..44].copy_from_slice(&4_u32.to_be_bytes());
        valid[50..54].copy_from_slice(b"UTC\0");
        assert!(super::Zone::parse(&valid).is_some());

        for offset in [20_usize, 24, 28, 32, 36, 40] {
            let mut hostile = valid.clone();
            hostile[offset..offset + 4].copy_from_slice(&u32::MAX.to_be_bytes());
            assert!(super::Zone::parse(&hostile).is_none(), "offset {offset}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn zone_file_open_refuses_symlinks_but_accepts_a_regular_file() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("zoneinfo");
        std::fs::write(&path, b"TZif").expect("write fixture");
        assert!(super::Zone::open_file(&path).is_some());
        let link = directory.path().join("zone-link");
        std::os::unix::fs::symlink(&path, &link).expect("symlink fixture");
        assert!(super::Zone::open_file(&link).is_none());
    }

    #[test]
    fn builtin_posix_zones_resolve_fixed_offsets_and_dst_on_every_platform() {
        fn instant(month: Month, day: u8) -> time::OffsetDateTime {
            super::from_unix_nanos(epoch(2026, month, day, 12, 0, 0)).expect("valid instant")
        }

        let tokyo = super::Zone::builtin_posix_zone("Asia/Tokyo").expect("builtin Asia/Tokyo");
        assert_eq!(
            tokyo.offset_at(instant(Month::July, 8)),
            Some(UtcOffset::from_hms(9, 0, 0).expect("valid offset"))
        );

        let kolkata =
            super::Zone::builtin_posix_zone("Asia/Kolkata").expect("builtin Asia/Kolkata");
        assert_eq!(
            kolkata.offset_at(instant(Month::July, 8)),
            Some(UtcOffset::from_hms(5, 30, 0).expect("valid offset"))
        );

        let new_york =
            super::Zone::builtin_posix_zone("America/New_York").expect("builtin America/New_York");
        assert_eq!(
            new_york.offset_at(instant(Month::July, 8)),
            Some(UtcOffset::from_hms(-4, 0, 0).expect("valid offset"))
        );
        assert_eq!(
            new_york.offset_at(instant(Month::January, 8)),
            Some(UtcOffset::from_hms(-5, 0, 0).expect("valid offset"))
        );

        let london =
            super::Zone::builtin_posix_zone("Europe/London").expect("builtin Europe/London");
        assert_eq!(
            london.offset_at(instant(Month::July, 8)),
            Some(UtcOffset::from_hms(1, 0, 0).expect("valid offset"))
        );
        assert_eq!(
            london.offset_at(instant(Month::January, 8)),
            Some(UtcOffset::from_hms(0, 0, 0).expect("valid offset"))
        );

        let etc_plus = super::Zone::builtin_posix_zone("Etc/GMT+5").expect("builtin Etc/GMT+5");
        assert_eq!(
            etc_plus.offset_at(instant(Month::July, 8)),
            Some(UtcOffset::from_hms(-5, 0, 0).expect("valid offset"))
        );
        let etc_minus = super::Zone::builtin_posix_zone("Etc/GMT-5").expect("builtin Etc/GMT-5");
        assert_eq!(
            etc_minus.offset_at(instant(Month::July, 8)),
            Some(UtcOffset::from_hms(5, 0, 0).expect("valid offset"))
        );

        assert!(super::Zone::builtin_posix_zone("Not/AZone").is_none());
        assert!(super::Zone::builtin_posix_zone("Etc/GMT+15").is_none());
    }
}
