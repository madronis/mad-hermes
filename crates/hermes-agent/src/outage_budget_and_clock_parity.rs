//! Durable route-outage budgets and clock-safe retry waits.
//!
//! Records use wall-clock time so time away from the process consumes the
//! budget. Active waits also measure a monotonic clock so wall-clock
//! corrections cannot extend a retry beyond its deadline or its requested
//! delay. Durable writes use compare-and-set and all store failures degrade to
//! an unavailable durable budget rather than interrupting the turn.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::fmt;
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Number, Value};
use sha2::{Digest, Sha256};
use time::OffsetDateTime;
use uuid::Uuid;

/// Key prefix shared by persisted outage records.
pub const PROVIDER_OUTAGE_PREFIX: &str = "provider_outage:";
/// Duration of one outage budget in seconds.
pub const OUTAGE_DEADLINE_S: f64 = 3600.0;
/// Pause before restarting after request compression.
pub const COMPRESSION_RETRY_PAUSE_S: f64 = 2.0;
/// Maximum uninterrupted sleep slice used by retry waits.
pub const SLEEP_SLICE_S: f64 = 0.2;
/// Number of sleep slices between activity updates.
pub const TOUCH_EVERY_SLICES: u64 = 150;

const RECORD_VERSION: i64 = 1;
const CAS_TRIES: usize = 4;
const DEADLINE_MARGIN_S: f64 = 1.0;
const GAVE_UP_REASONS: [&str; 2] = ["expired", "exhausted"];

/// Failure returned by a state metadata store.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StoreError {
    message: String,
}

impl StoreError {
    /// Construct a store failure with a safe diagnostic.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for StoreError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for StoreError {}

/// Text store with compare-and-set replacement semantics.
pub trait StateMetaStore {
    /// Return the stored text for `key`, or `None` when it is absent.
    fn get(&self, key: &str) -> Result<Option<String>, StoreError>;

    /// Insert or replace `key` unconditionally.
    fn set(&self, key: &str, value: &str) -> Result<(), StoreError>;

    /// Replace `key` only when its current text equals `expected`.
    fn replace(&self, key: &str, expected: &str, value: &str) -> Result<bool, StoreError>;
}

/// Thread-safe in-memory reference implementation of the metadata store.
#[derive(Debug, Default)]
pub struct MemoryStateMetaStore {
    entries: Mutex<HashMap<String, String>>,
}

impl MemoryStateMetaStore {
    /// Construct an empty store.
    pub fn new() -> Self {
        Self::default()
    }

    fn entries(&self) -> MutexGuard<'_, HashMap<String, String>> {
        match self.entries.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

impl StateMetaStore for MemoryStateMetaStore {
    fn get(&self, key: &str) -> Result<Option<String>, StoreError> {
        Ok(self.entries().get(key).cloned())
    }

    fn set(&self, key: &str, value: &str) -> Result<(), StoreError> {
        self.entries().insert(key.to_owned(), value.to_owned());
        Ok(())
    }

    fn replace(&self, key: &str, expected: &str, value: &str) -> Result<bool, StoreError> {
        let mut entries = self.entries();
        if entries.get(key).map(String::as_str) != Some(expected) {
            return Ok(false);
        }
        entries.insert(key.to_owned(), value.to_owned());
        Ok(true)
    }
}

/// The conversation and provider route owning an outage record.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OutageRoute {
    /// Conversation identifier.
    pub session_id: String,
    /// Provider identifier.
    pub provider: String,
    /// Provider base URL.
    pub base_url: String,
    /// Route-specific deployment identifier.
    pub model: String,
}

impl OutageRoute {
    /// Return the stable stored key for this conversation and route.
    pub fn key(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(self.provider.as_bytes());
        hasher.update([0]);
        hasher.update(self.base_url.as_bytes());
        hasher.update([0]);
        hasher.update(self.model.as_bytes());
        let digest = format!("{:x}", hasher.finalize());
        format!(
            "{PROVIDER_OUTAGE_PREFIX}{}:{}",
            self.session_id,
            &digest[..16]
        )
    }

    /// Return the route fields persisted with each record.
    pub fn fields(&self) -> BTreeMap<&'static str, &str> {
        BTreeMap::from([
            ("base_url", self.base_url.as_str()),
            ("model", self.model.as_str()),
            ("provider", self.provider.as_str()),
        ])
    }
}

/// One durable outage record.
#[derive(Clone, Debug, PartialEq)]
pub struct OutageRecord {
    /// Wall-clock time of the first charge in this outage.
    pub first_outage_at: f64,
    /// Wall-clock deadline for further charges.
    pub deadline_at: f64,
    /// Attempts available when the outage opened.
    pub total_attempts: i64,
    /// Attempts still available after the latest charge.
    pub remaining_attempts: i64,
    /// Wall-clock time of the latest charge.
    pub last_attempt_at: Option<f64>,
    /// Wall-clock time of closure.
    pub closed_at: Option<f64>,
    /// Closure reason, absent while the outage is open.
    pub closed_reason: Option<String>,
    /// Stable identity across clock corrections.
    pub outage_id: Option<String>,
}

impl OutageRecord {
    /// Return the one-based number of the latest charged attempt.
    pub fn attempt(&self) -> i64 {
        self.total_attempts.saturating_sub(self.remaining_attempts)
    }

    /// Encode this record as deterministic compact JSON.
    ///
    /// Non-finite timestamps and timestamps outside the representable date
    /// range are rejected instead of producing an unreadable record.
    pub fn encode(&self, route: &OutageRoute) -> Option<String> {
        let value = record_value(self, route)?;
        serde_json::to_string(&value).ok()
    }
}

fn record_value(record: &OutageRecord, route: &OutageRoute) -> Option<Value> {
    let mut object = Map::new();
    object.insert("v".to_owned(), Value::from(RECORD_VERSION));
    object.insert(
        "session_id".to_owned(),
        Value::String(route.session_id.clone()),
    );
    object.insert("route".to_owned(), route_value(route));
    object.insert(
        "first_outage_at".to_owned(),
        stamp_value(record.first_outage_at)?,
    );
    object.insert("deadline_at".to_owned(), stamp_value(record.deadline_at)?);
    object.insert(
        "total_attempts".to_owned(),
        Value::from(record.total_attempts),
    );
    object.insert(
        "remaining_attempts".to_owned(),
        Value::from(record.remaining_attempts),
    );
    object.insert(
        "last_attempt_at".to_owned(),
        optional_stamp_value(record.last_attempt_at)?,
    );
    object.insert(
        "closed_at".to_owned(),
        optional_stamp_value(record.closed_at)?,
    );
    object.insert(
        "closed_reason".to_owned(),
        record
            .closed_reason
            .as_ref()
            .map_or(Value::Null, |reason| Value::String(reason.clone())),
    );
    object.insert(
        "outage_id".to_owned(),
        record
            .outage_id
            .as_ref()
            .map_or(Value::Null, |id| Value::String(id.clone())),
    );
    Some(Value::Object(object))
}

fn route_value(route: &OutageRoute) -> Value {
    Value::Object(
        route
            .fields()
            .into_iter()
            .map(|(key, value)| (key.to_owned(), Value::String(value.to_owned())))
            .collect(),
    )
}

fn stamp_value(stamp: f64) -> Option<Value> {
    validate_stamp(stamp)?;
    Number::from_f64(stamp).map(Value::Number)
}

fn optional_stamp_value(stamp: Option<f64>) -> Option<Value> {
    stamp.map_or(Some(Value::Null), stamp_value)
}

/// Decode the record belonging to `route`.
///
/// Absent, malformed, non-finite, foreign, and out-of-range values return
/// `None`, allowing the caller to replace them without trusting partial data.
pub fn decode(raw: Option<&str>, route: &OutageRoute) -> Option<OutageRecord> {
    let raw = raw.filter(|text| !text.is_empty())?;
    let value: Value = serde_json::from_str(raw).ok()?;
    let object = value.as_object()?;
    let valid_version = object.get("v").is_some_and(|version| match version {
        Value::Number(number) => number.as_f64() == Some(1.0),
        Value::Bool(value) => *value,
        _ => false,
    });
    if !valid_version
        || object.get("session_id").and_then(Value::as_str) != Some(&route.session_id)
        || object.get("route") != Some(&route_value(route))
    {
        return None;
    }
    let closed_reason = match object.get("closed_reason") {
        None | Some(Value::Null) => None,
        Some(Value::String(reason)) => Some(reason.clone()),
        Some(_) => return None,
    };
    Some(OutageRecord {
        first_outage_at: decode_stamp(object.get("first_outage_at"))?,
        deadline_at: decode_stamp(object.get("deadline_at"))?,
        total_attempts: decode_integer(object.get("total_attempts"))?,
        remaining_attempts: decode_integer(object.get("remaining_attempts"))?,
        last_attempt_at: match decode_optional_stamp(object.get("last_attempt_at")) {
            DecodedOptionalStamp::Absent => None,
            DecodedOptionalStamp::Present(stamp) => Some(stamp),
            DecodedOptionalStamp::Invalid => return None,
        },
        closed_at: match decode_optional_stamp(object.get("closed_at")) {
            DecodedOptionalStamp::Absent => None,
            DecodedOptionalStamp::Present(stamp) => Some(stamp),
            DecodedOptionalStamp::Invalid => return None,
        },
        closed_reason,
        outage_id: object
            .get("outage_id")
            .and_then(Value::as_str)
            .map(str::to_owned),
    })
}

fn decode_stamp(value: Option<&Value>) -> Option<f64> {
    let stamp = match value? {
        Value::Number(number) => number.as_f64()?,
        Value::String(text) => text.parse::<f64>().ok()?,
        Value::Bool(value) => {
            if *value {
                1.0
            } else {
                0.0
            }
        }
        _ => return None,
    };
    validate_stamp(stamp)
}

enum DecodedOptionalStamp {
    Absent,
    Present(f64),
    Invalid,
}

fn decode_optional_stamp(value: Option<&Value>) -> DecodedOptionalStamp {
    match value {
        None | Some(Value::Null) => DecodedOptionalStamp::Absent,
        Some(value) => decode_stamp(Some(value))
            .map_or(DecodedOptionalStamp::Invalid, DecodedOptionalStamp::Present),
    }
}

#[allow(clippy::cast_possible_truncation)]
fn datetime_from_unix_seconds(stamp: f64) -> Option<OffsetDateTime> {
    if !stamp.is_finite() {
        return None;
    }
    let nanos = stamp * 1_000_000_000.0;
    if !nanos.is_finite() {
        return None;
    }
    OffsetDateTime::from_unix_timestamp_nanos(nanos as i128).ok()
}

fn validate_stamp(stamp: f64) -> Option<f64> {
    datetime_from_unix_seconds(stamp)?;
    Some(stamp)
}

fn decode_integer(value: Option<&Value>) -> Option<i64> {
    match value? {
        Value::Number(number) => number.as_i64().or_else(|| {
            number
                .as_u64()
                .and_then(|value| i64::try_from(value).ok())
                .or_else(|| number.as_f64().and_then(float_integer))
        }),
        Value::String(text) => text.parse::<f64>().ok().and_then(float_integer),
        Value::Bool(value) => Some(i64::from(*value)),
        _ => None,
    }
}

#[allow(clippy::cast_possible_truncation)]
fn float_integer(value: f64) -> Option<i64> {
    if !value.is_finite()
        || !(-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&value)
    {
        return None;
    }
    Some(value.trunc() as i64)
}

/// Charge verdict for a route outage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Verdict {
    /// One attempt was consumed and its retry may proceed.
    Allowed,
    /// The outage deadline elapsed.
    Expired,
    /// No attempts remain.
    Exhausted,
    /// The wait was explicitly stopped.
    Stopped,
}

impl Verdict {
    /// Return the stable lowercase representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Allowed => "allowed",
            Self::Expired => "expired",
            Self::Exhausted => "exhausted",
            Self::Stopped => "stopped",
        }
    }
}

/// Reason supplied when explicitly closing a record.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CloseReason {
    /// The route answered.
    Recovered,
    /// The person stopped the turn.
    Stopped,
    /// The deadline elapsed.
    Expired,
    /// No attempts remain.
    Exhausted,
}

impl CloseReason {
    /// Return the stable lowercase representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Recovered => "recovered",
            Self::Stopped => "stopped",
            Self::Expired => "expired",
            Self::Exhausted => "exhausted",
        }
    }
}

/// The result of charging one attempt.
#[derive(Clone, Debug)]
pub struct OutageCharge {
    /// Whether the retry is allowed or refused.
    pub verdict: Verdict,
    /// Record as it stood after the decision.
    pub record: OutageRecord,
    /// Route owning the record.
    pub route: OutageRoute,
    /// Process-local monotonic reading when the charge was decided.
    pub charged_clock: f64,
}

impl OutageCharge {
    fn new(
        verdict: Verdict,
        record: OutageRecord,
        route: &OutageRoute,
        charged_clock: f64,
    ) -> Self {
        Self {
            verdict,
            record,
            route: route.clone(),
            charged_clock,
        }
    }

    /// Return whether this charge permits the retry.
    pub const fn allowed(&self) -> bool {
        matches!(self.verdict, Verdict::Allowed)
    }

    /// Return budget left using both wall and monotonic elapsed time.
    pub fn time_left_at(&self, now: f64, deadline_now: f64) -> f64 {
        let charged_at = self
            .record
            .last_attempt_at
            .unwrap_or(self.record.first_outage_at);
        let elapsed = 0.0_f64
            .max(now - charged_at)
            .max(deadline_now - self.charged_clock);
        self.record.deadline_at - charged_at - elapsed
    }

    /// Return budget left using the current clock readings.
    pub fn time_left(&self) -> f64 {
        self.time_left_at(wall_now(), deadline_now())
    }

    /// Cap a retry wait so it finishes before the deadline margin.
    pub fn capped_wait_at(&self, wait_s: f64, now: f64, deadline_now: f64) -> f64 {
        0.0_f64.max(wait_s.min(self.time_left_at(now, deadline_now) - DEADLINE_MARGIN_S))
    }

    /// Cap a retry wait using the current clock readings.
    pub fn capped_wait(&self, wait_s: f64) -> f64 {
        self.capped_wait_at(wait_s, wall_now(), deadline_now())
    }

    /// Return the user-facing refusal notice.
    pub fn refusal_notice(&self) -> String {
        let since = format_hour_minute(self.record.first_outage_at)
            .unwrap_or_else(|| "an unknown time".to_owned());
        match self.verdict {
            Verdict::Expired => format!(
                "⏳ Automatic recovery stopped - the provider has been unavailable since {since} and the 60-minute outage budget ran out."
            ),
            Verdict::Stopped => {
                "⏳ Automatic recovery stopped - the wait was cancelled.".to_owned()
            }
            Verdict::Allowed | Verdict::Exhausted => format!(
                "⏳ Automatic recovery gave up after {} cycles - the provider is still unavailable (since {since}).",
                self.record.total_attempts
            ),
        }
    }
}

fn format_hour_minute(stamp: f64) -> Option<String> {
    let datetime = datetime_from_unix_seconds(stamp)?;
    Some(format!("{:02}:{:02}", datetime.hour(), datetime.minute()))
}

fn rebased(record: &OutageRecord, now: f64) -> Option<OutageRecord> {
    let newest = record
        .last_attempt_at
        .into_iter()
        .chain(record.closed_at)
        .fold(record.first_outage_at, f64::max);
    let ahead = newest - now;
    if ahead <= 0.0 {
        return None;
    }
    let shift = if record.first_outage_at > now {
        ahead
    } else {
        0.0
    };
    Some(OutageRecord {
        first_outage_at: record.first_outage_at - shift,
        deadline_at: record.deadline_at - shift,
        last_attempt_at: record.last_attempt_at.map(|stamp| stamp.min(now)),
        closed_at: record.closed_at.map(|stamp| stamp.min(now)),
        ..record.clone()
    })
}

fn is_past_outage(record: &OutageRecord, now: f64) -> bool {
    let last = record.last_attempt_at.unwrap_or(record.first_outage_at);
    record.closed_reason.is_none() && now - last >= OUTAGE_DEADLINE_S
}

fn gave_up_until(record: &OutageRecord) -> f64 {
    record.closed_at.unwrap_or(record.deadline_at) + OUTAGE_DEADLINE_S
}

fn gave_up(record: &OutageRecord) -> bool {
    record
        .closed_reason
        .as_deref()
        .is_some_and(|reason| GAVE_UP_REASONS.contains(&reason))
}

fn write(
    store: &dyn StateMetaStore,
    key: &str,
    raw: Option<&str>,
    value: &str,
) -> Result<bool, StoreError> {
    match raw {
        None => store.set(key, value).map(|()| true),
        Some(expected) => store.replace(key, expected, value),
    }
}

fn new_record(total: i64, now: f64) -> OutageRecord {
    OutageRecord {
        first_outage_at: now,
        deadline_at: now + OUTAGE_DEADLINE_S,
        total_attempts: total.max(0),
        remaining_attempts: total.max(0),
        last_attempt_at: None,
        closed_at: None,
        closed_reason: None,
        outage_id: Some(Uuid::new_v4().simple().to_string()),
    }
}

/// Charge one attempt using the current wall and monotonic clocks.
pub fn charge(store: &dyn StateMetaStore, route: &OutageRoute, total: i64) -> Option<OutageCharge> {
    charge_at(store, route, total, wall_now(), deadline_now())
}

/// Charge one attempt at explicit clock readings.
///
/// The first write is an upsert. Later writes replace the exact text read and
/// retry a bounded number of times when another writer wins. Any store error
/// returns `None`.
pub fn charge_at(
    store: &dyn StateMetaStore,
    route: &OutageRoute,
    total: i64,
    now: f64,
    deadline_now: f64,
) -> Option<OutageCharge> {
    if !now.is_finite() || !deadline_now.is_finite() {
        return None;
    }
    for _ in 0..CAS_TRIES {
        let Ok(raw) = store.get(&route.key()) else {
            return None;
        };
        let stored = decode(raw.as_deref(), route);
        let rebased_record = stored.as_ref().and_then(|record| rebased(record, now));
        let was_rebased = rebased_record.is_some();
        let mut record = rebased_record.or(stored);
        if let Some(current) = record.as_ref()
            && gave_up(current)
            && now < gave_up_until(current)
        {
            if was_rebased {
                let encoded = current.encode(route)?;
                let saved = match write(store, &route.key(), raw.as_deref(), &encoded) {
                    Ok(saved) => saved,
                    Err(error) => {
                        tracing::debug!(%error, "Could not save a corrected provider-outage give-up");
                        false
                    }
                };
                if !saved {
                    match store.get(&route.key()) {
                        // Only another writer's newer record (an answer, a fresh outage) overrides
                        // the known refusal; a failed save alone does not, or the in-memory ladder
                        // would retry a route the store gave up.
                        Ok(stored) if stored == raw => {}
                        Ok(_) => continue,
                        Err(_) => return None,
                    }
                }
            }
            let verdict = if current.closed_reason.as_deref() == Some("expired") {
                Verdict::Expired
            } else {
                Verdict::Exhausted
            };
            let charged = OutageCharge::new(verdict, current.clone(), route, deadline_now);
            return Some(charged);
        }
        if record
            .as_ref()
            .is_none_or(|current| current.closed_reason.is_some() || is_past_outage(current, now))
        {
            record = Some(new_record(total, now));
        } else if let Some(current) = record.as_mut()
            && current.outage_id.is_none()
        {
            current.outage_id = Some(Uuid::new_v4().simple().to_string());
        }
        let current = record?;
        let (verdict, mut updated) = if now >= current.deadline_at {
            (Verdict::Expired, current)
        } else if current.remaining_attempts <= 0 {
            (Verdict::Exhausted, current)
        } else {
            (Verdict::Allowed, current)
        };
        match verdict {
            Verdict::Allowed => {
                updated.remaining_attempts = updated.remaining_attempts.saturating_sub(1);
                updated.last_attempt_at = Some(now);
            }
            Verdict::Expired | Verdict::Exhausted => {
                updated.closed_at = Some(now);
                updated.closed_reason = Some(verdict.as_str().to_owned());
            }
            Verdict::Stopped => return None,
        }
        let encoded = updated.encode(route)?;
        match write(store, &route.key(), raw.as_deref(), &encoded) {
            Ok(true) => return Some(OutageCharge::new(verdict, updated, route, deadline_now)),
            Ok(false) => {}
            Err(_) => return None,
        }
    }
    None
}

/// Recheck a charged retry using the current wall and monotonic clocks.
pub fn recheck(store: &dyn StateMetaStore, charged: &OutageCharge) -> Option<OutageCharge> {
    recheck_at(store, charged, wall_now(), deadline_now())
}

/// Recheck a charged retry at explicit clock readings.
///
/// An unreadable store still expires the retry when the charge's own time is
/// exhausted. A record belonging to a different outage is ignored.
pub fn recheck_at(
    store: &dyn StateMetaStore,
    charged: &OutageCharge,
    now: f64,
    deadline_now: f64,
) -> Option<OutageCharge> {
    let raw = store.get(&charged.route.key()).ok().flatten();
    let decoded = decode(raw.as_deref(), &charged.route);
    let record = decoded.filter(|record| record.outage_id == charged.record.outage_id);
    if let Some(current) = record.as_ref()
        && let Some(reason) = current.closed_reason.as_deref()
    {
        if reason == CloseReason::Recovered.as_str() {
            return None;
        }
        let verdict = match reason {
            "stopped" => Verdict::Stopped,
            "exhausted" => Verdict::Exhausted,
            _ => Verdict::Expired,
        };
        return Some(OutageCharge::new(
            verdict,
            current.clone(),
            &charged.route,
            deadline_now,
        ));
    }
    let has_current_record = record.is_some();
    let current = record.unwrap_or_else(|| charged.record.clone());
    if charged.time_left_at(now, deadline_now) > 0.0 {
        return None;
    }
    let mut expired = current;
    expired.closed_at = Some(now);
    expired.closed_reason = Some(Verdict::Expired.as_str().to_owned());
    if has_current_record
        && let Some(raw) = raw
        && let Some(encoded) = expired.encode(&charged.route)
    {
        let _ = store.replace(&charged.route.key(), &raw, &encoded);
    }
    Some(OutageCharge::new(
        Verdict::Expired,
        expired,
        &charged.route,
        deadline_now,
    ))
}

/// Close an open record using the current wall clock.
pub fn close(store: &dyn StateMetaStore, route: &OutageRoute, reason: CloseReason) -> bool {
    close_at(store, route, reason, wall_now())
}

/// Close an open record at an explicit wall-clock reading.
///
/// Recovery may also close an expired or exhausted record. Other closures
/// leave an already-closed record untouched. Shutdown interrupts deliberately
/// do not call this operation, leaving the outage open for the next resume.
pub fn close_at(
    store: &dyn StateMetaStore,
    route: &OutageRoute,
    reason: CloseReason,
    now: f64,
) -> bool {
    for _ in 0..CAS_TRIES {
        let Ok(Some(raw)) = store.get(&route.key()) else {
            return false;
        };
        let Some(record) = decode(Some(&raw), route) else {
            return false;
        };
        if record.closed_reason.is_some() && !(reason == CloseReason::Recovered && gave_up(&record))
        {
            return false;
        }
        let mut closed = record;
        closed.closed_at = Some(now);
        closed.closed_reason = Some(reason.as_str().to_owned());
        let Some(encoded) = closed.encode(route) else {
            return false;
        };
        match store.replace(&route.key(), &raw, &encoded) {
            Ok(true) => return true,
            Ok(false) => {}
            Err(_) => return false,
        }
    }
    false
}

/// Give up a spent open outage using the current wall and monotonic clocks.
pub fn close_spent(store: &dyn StateMetaStore, route: &OutageRoute) -> Option<OutageCharge> {
    close_spent_at(store, route, wall_now(), deadline_now())
}

/// Give up a spent or expired open outage at explicit clock readings.
pub fn close_spent_at(
    store: &dyn StateMetaStore,
    route: &OutageRoute,
    now: f64,
    deadline_now: f64,
) -> Option<OutageCharge> {
    for _ in 0..CAS_TRIES {
        let Ok(Some(raw)) = store.get(&route.key()) else {
            return None;
        };
        let stored = decode(Some(&raw), route)?;
        let record = rebased(&stored, now).unwrap_or(stored);
        if record.closed_reason.is_some()
            || (record.remaining_attempts > 0 && now < record.deadline_at)
            || is_past_outage(&record, now)
        {
            return None;
        }
        let verdict = if now >= record.deadline_at {
            Verdict::Expired
        } else {
            Verdict::Exhausted
        };
        let mut updated = record;
        updated.closed_at = Some(now);
        updated.closed_reason = Some(verdict.as_str().to_owned());
        let encoded = updated.encode(route)?;
        match store.replace(&route.key(), &raw, &encoded) {
            Ok(true) => {
                return Some(OutageCharge::new(verdict, updated, route, deadline_now));
            }
            Ok(false) => {}
            Err(_) => return None,
        }
    }
    None
}

fn wall_now() -> f64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(duration) => duration.as_secs_f64(),
        Err(error) => -error.duration().as_secs_f64(),
    }
}

fn deadline_now() -> f64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

/// Injectable monotonic deadline clock and sleeper.
pub trait DeadlineClock {
    /// Return the current monotonic reading in seconds.
    fn now(&self) -> f64;

    /// Sleep for one bounded wait slice.
    fn sleep(&self, duration: Duration);
}

/// Monotonic clock backed by the process's steady system timer.
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemDeadlineClock;

impl DeadlineClock for SystemDeadlineClock {
    fn now(&self) -> f64 {
        deadline_now()
    }

    fn sleep(&self, duration: Duration) {
        std::thread::sleep(duration);
    }
}

/// Terminal result of an interruptible backoff.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BackoffOutcome {
    /// The requested wait completed.
    Completed,
    /// The turn was stopped by an interrupt.
    Stopped,
    /// The interrupt carried a restart rather than a stop.
    Restarted,
}

/// Callbacks surrounding one bounded interruptible wait.
pub trait BackoffHandler {
    /// Return whether an interrupt is pending.
    fn interrupt_requested(&self) -> bool;

    /// Record the actual monotonic time spent waiting.
    fn note_attempt(&mut self, waited_s: f64);

    /// Finish an interrupt and return its disposition.
    fn end_turn_on_interrupt(&mut self) -> BackoffOutcome;

    /// Mark a stopped retry receipt resolved.
    fn resolve_stopped(&mut self) {}

    /// Publish an activity message.
    fn touch_activity(&mut self, _message: String) {}

    /// Refresh state that may expire during a long wait.
    fn after_wait(&mut self) {}
}

/// Sleep in bounded slices, honoring interrupts before checking the deadline.
///
/// The deadline uses only monotonic time. Activity remaining time is clamped
/// at zero, and a pending interrupt is honored even for a zero-length wait.
pub fn interruptible_backoff_sleep<C: DeadlineClock + ?Sized>(
    clock: &C,
    wait_time: f64,
    activity_label: &str,
    handler: &mut dyn BackoffHandler,
) -> BackoffOutcome {
    let started = clock.now();
    let sleep_end = started + wait_time;
    let mut touch_counter = 0_u64;
    loop {
        if handler.interrupt_requested() {
            handler.note_attempt(clock.now() - started);
            let outcome = handler.end_turn_on_interrupt();
            if outcome == BackoffOutcome::Stopped {
                handler.resolve_stopped();
            }
            return outcome;
        }
        let now = clock.now();
        if now >= sleep_end {
            handler.note_attempt(now - started);
            break;
        }
        clock.sleep(Duration::from_millis(200));
        touch_counter = touch_counter.saturating_add(1);
        if touch_counter.is_multiple_of(TOUCH_EVERY_SLICES) {
            let remaining = (sleep_end - clock.now()).max(0.0).trunc();
            handler.touch_activity(format!("{activity_label}, {remaining}s remaining"));
        }
    }
    handler.after_wait();
    BackoffOutcome::Completed
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::collections::VecDeque;

    use serde_json::{Value, json};

    use super::*;

    const T0: f64 = 1_700_000_000.0;
    const FAST: f64 = 86_400.0;
    const MONO: f64 = 1000.0;

    fn route() -> OutageRoute {
        OutageRoute {
            session_id: "session-1".to_owned(),
            provider: "provider".to_owned(),
            base_url: "https://route.invalid".to_owned(),
            model: "route-a".to_owned(),
        }
    }

    fn sample_record() -> OutageRecord {
        OutageRecord {
            first_outage_at: T0,
            deadline_at: T0 + OUTAGE_DEADLINE_S,
            total_attempts: 5,
            remaining_attempts: 4,
            last_attempt_at: Some(T0),
            closed_at: None,
            closed_reason: None,
            outage_id: Some("outage-1".to_owned()),
        }
    }

    fn charged(store: &dyn StateMetaStore, total: i64, now: f64) -> OutageCharge {
        charge_at(store, &route(), total, now, MONO).expect("charge should succeed")
    }

    fn stored(store: &dyn StateMetaStore) -> Value {
        let raw = store
            .get(&route().key())
            .unwrap()
            .expect("record should exist");
        serde_json::from_str(&raw).unwrap()
    }

    fn assert_seconds(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-8, "{actual} != {expected}");
    }

    #[test]
    fn route_key_uses_the_canonical_sha256_prefix() {
        let route = route();
        let key = route.key();
        let expected_digest = format!(
            "{:x}",
            Sha256::digest(b"provider\0https://route.invalid\0route-a")
        );
        assert_eq!(
            key,
            format!(
                "{PROVIDER_OUTAGE_PREFIX}session-1:{}",
                &expected_digest[..16]
            )
        );
        assert_eq!(
            key.len(),
            PROVIDER_OUTAGE_PREFIX.len() + "session-1".len() + 17
        );
        assert_ne!(
            key,
            OutageRoute {
                session_id: "session-2".to_owned(),
                ..route
            }
            .key()
        );
    }

    #[test]
    fn canonical_record_round_trip_uses_sorted_compact_json() {
        let route = OutageRoute {
            session_id: "s".to_owned(),
            provider: "p".to_owned(),
            base_url: "https://base".to_owned(),
            model: "m".to_owned(),
        };
        let record = OutageRecord {
            first_outage_at: 10.0,
            deadline_at: 3610.0,
            total_attempts: 5,
            remaining_attempts: 5,
            last_attempt_at: None,
            closed_at: None,
            closed_reason: None,
            outage_id: None,
        };
        let encoded = record.encode(&route).unwrap();
        assert_eq!(
            encoded,
            "{\"closed_at\":null,\"closed_reason\":null,\"deadline_at\":3610.0,\"first_outage_at\":10.0,\"last_attempt_at\":null,\"outage_id\":null,\"remaining_attempts\":5,\"route\":{\"base_url\":\"https://base\",\"model\":\"m\",\"provider\":\"p\"},\"session_id\":\"s\",\"total_attempts\":5,\"v\":1}"
        );
        assert_eq!(decode(Some(&encoded), &route), Some(record.clone()));
        assert_eq!(record.attempt(), 0);
        let mut spent = record;
        spent.remaining_attempts = 2;
        assert_eq!(spent.attempt(), 3);
    }

    #[test]
    fn decoding_rejects_foreign_malformed_and_non_finite_records() {
        let route = route();
        assert_eq!(decode(None, &route), None);
        assert_eq!(decode(Some(""), &route), None);
        assert_eq!(decode(Some("not json"), &route), None);
        assert_eq!(decode(Some("[]"), &route), None);
        let valid = sample_record().encode(&route).unwrap();
        let foreign = OutageRoute {
            model: "route-b".to_owned(),
            ..route.clone()
        };
        assert_eq!(decode(Some(&valid), &foreign), None);

        for field in [
            "first_outage_at",
            "deadline_at",
            "last_attempt_at",
            "closed_at",
        ] {
            let mut value: Value = serde_json::from_str(&valid).unwrap();
            value[field] = Value::String("NaN".to_owned());
            let raw = serde_json::to_string(&value).unwrap();
            assert_eq!(decode(Some(&raw), &route), None, "{field}");
            value[field] = Value::String("inf".to_owned());
            let raw = serde_json::to_string(&value).unwrap();
            assert_eq!(decode(Some(&raw), &route), None, "{field}");
        }
        let mut non_finite = sample_record();
        non_finite.deadline_at = f64::INFINITY;
        assert!(non_finite.encode(&route).is_none());
    }

    #[test]
    fn decoding_preserves_legacy_missing_outage_identity() {
        let route = route();
        let raw = sample_record().encode(&route).unwrap();
        let mut value: Value = serde_json::from_str(&raw).unwrap();
        value.as_object_mut().unwrap().remove("outage_id");
        let raw = serde_json::to_string(&value).unwrap();
        assert_eq!(decode(Some(&raw), &route).unwrap().outage_id, None);
        value["outage_id"] = json!(42);
        let raw = serde_json::to_string(&value).unwrap();
        assert_eq!(decode(Some(&raw), &route).unwrap().outage_id, None);
    }

    #[test]
    fn memory_store_upserts_and_replaces_only_matching_text() {
        let store = MemoryStateMetaStore::new();
        assert_eq!(store.get("key").unwrap(), None);
        store.set("key", "one").unwrap();
        assert!(!store.replace("key", "wrong", "two").unwrap());
        assert_eq!(store.get("key").unwrap().as_deref(), Some("one"));
        assert!(store.replace("key", "one", "two").unwrap());
        assert_eq!(store.get("key").unwrap().as_deref(), Some("two"));
        store.set("key", "three").unwrap();
        assert_eq!(store.get("key").unwrap().as_deref(), Some("three"));
    }

    #[test]
    fn charge_counts_attempts_and_closes_expiration_and_exhaustion() {
        let store = MemoryStateMetaStore::new();
        let first = charged(&store, 2, T0);
        assert!(first.allowed());
        assert_eq!(first.record.remaining_attempts, 1);
        assert_eq!(first.record.attempt(), 1);
        let second = charged(&store, 2, T0 + 1.0);
        assert!(second.allowed());
        assert_eq!(second.record.remaining_attempts, 0);
        let exhausted = charged(&store, 2, T0 + 2.0);
        assert_eq!(exhausted.verdict, Verdict::Exhausted);
        assert_eq!(exhausted.record.closed_at, Some(T0 + 2.0));

        let expiration_route = OutageRoute {
            session_id: "expiration".to_owned(),
            ..route()
        };
        charge_at(&store, &expiration_route, 3, T0, MONO).unwrap();
        let mid_window = charge_at(&store, &expiration_route, 3, T0 + 1800.0, MONO).unwrap();
        assert!(mid_window.allowed());
        let expired =
            charge_at(&store, &expiration_route, 3, T0 + OUTAGE_DEADLINE_S, MONO).unwrap();
        assert_eq!(expired.verdict, Verdict::Expired);
        assert_eq!(expired.record.closed_at, Some(T0 + OUTAGE_DEADLINE_S));

        let fresh = OutageRoute {
            session_id: "fresh".to_owned(),
            ..route()
        };
        charge_at(&store, &fresh, 1, T0, MONO).unwrap();
        let reopened = charge_at(&store, &fresh, 1, T0 + OUTAGE_DEADLINE_S, MONO).unwrap();
        assert!(reopened.allowed());
        assert_eq!(reopened.record.first_outage_at, T0 + OUTAGE_DEADLINE_S);
    }

    #[test]
    fn recovered_and_stopped_routes_reopen_but_shutdown_leaves_them_open() {
        for reason in [CloseReason::Recovered, CloseReason::Stopped] {
            let store = MemoryStateMetaStore::new();
            charged(&store, 5, T0);
            assert!(close_at(&store, &route(), reason, T0 + 1.0));
            assert!(!close_at(&store, &route(), reason, T0 + 2.0));
            assert_eq!(charged(&store, 5, T0 + 3.0).record.attempt(), 1);
        }

        let store = MemoryStateMetaStore::new();
        let charge = charged(&store, 5, T0);
        let after_interrupt = recheck_at(&store, &charge, T0 + 1.0, MONO + 1.0);
        assert!(after_interrupt.is_none());
        assert_eq!(stored(&store)["closed_reason"], Value::Null);
    }

    struct FailingStore;

    impl StateMetaStore for FailingStore {
        fn get(&self, _key: &str) -> Result<Option<String>, StoreError> {
            Err(StoreError::new("store unavailable"))
        }

        fn set(&self, _key: &str, _value: &str) -> Result<(), StoreError> {
            Err(StoreError::new("store unavailable"))
        }

        fn replace(&self, _key: &str, _expected: &str, _value: &str) -> Result<bool, StoreError> {
            Err(StoreError::new("store unavailable"))
        }
    }

    #[test]
    fn store_failures_degrade_without_refusing_a_live_charge() {
        let failing = FailingStore;
        assert!(charge_at(&failing, &route(), 5, T0, MONO).is_none());
        assert!(!close_at(&failing, &route(), CloseReason::Stopped, T0));
        assert!(close_spent_at(&failing, &route(), T0, MONO).is_none());

        let store = MemoryStateMetaStore::new();
        let charge = charged(&store, 5, T0);
        assert!(recheck_at(&failing, &charge, T0 + 1.0, MONO + 1.0).is_none());
    }

    #[test]
    fn a_give_up_stamped_by_a_fast_clock_refuses_for_one_window_after_the_correction() {
        let store = MemoryStateMetaStore::new();
        for _ in 0..2 {
            let given_up = charged(&store, 1, T0 + FAST);
            assert!(given_up.record.outage_id.is_some());
        }
        for later in [0.0, 1.0, OUTAGE_DEADLINE_S / 2.0, OUTAGE_DEADLINE_S - 1.0] {
            let refused = charged(&store, 1, T0 + later);
            assert_eq!(refused.verdict, Verdict::Exhausted);
            assert_eq!(stored(&store)["closed_at"], json!(T0));
        }
        let reopened = charged(&store, 1, T0 + OUTAGE_DEADLINE_S);
        assert!(reopened.allowed());
        assert_eq!(reopened.record.first_outage_at, T0 + OUTAGE_DEADLINE_S);
    }

    #[test]
    fn an_open_outage_stamped_by_a_fast_clock_keeps_its_spent_time_and_attempts() {
        let store = MemoryStateMetaStore::new();
        charged(&store, 5, T0 + FAST);
        let waiting = charged(&store, 5, T0 + FAST + 600.0);
        assert!(waiting.capped_wait_at(10.0 * FAST, T0, MONO) <= OUTAGE_DEADLINE_S);
        assert!(recheck_at(&store, &waiting, T0, MONO).is_none());
        let third = charged(&store, 5, T0);
        assert!(third.allowed());
        assert_eq!(third.record.remaining_attempts, 2);
        assert_eq!(third.record.deadline_at, T0 + OUTAGE_DEADLINE_S - 600.0);
        assert!(charged(&store, 5, T0 + OUTAGE_DEADLINE_S - 601.0).allowed());
        let expired = charged(&store, 5, T0 + OUTAGE_DEADLINE_S - 600.0);
        assert_eq!(expired.verdict, Verdict::Expired);
    }

    #[test]
    fn a_spent_outage_stamped_by_a_fast_clock_is_given_up_on_the_corrected_clock() {
        let store = MemoryStateMetaStore::new();
        charged(&store, 1, T0 + FAST);
        let spent = close_spent_at(&store, &route(), T0, MONO).unwrap();
        assert_eq!(spent.verdict, Verdict::Exhausted);
        let stored = stored(&store);
        let first = stored["first_outage_at"].as_f64().unwrap();
        let last = stored["last_attempt_at"].as_f64().unwrap();
        let closed = stored["closed_at"].as_f64().unwrap();
        assert_eq!(first.max(last).max(closed), T0);
        assert_eq!(
            charged(&store, 1, T0 + OUTAGE_DEADLINE_S - 1.0).verdict,
            Verdict::Exhausted
        );
        assert!(charged(&store, 1, T0 + OUTAGE_DEADLINE_S).allowed());
    }

    #[test]
    fn an_outage_charged_on_both_sides_of_a_correction_keeps_its_attempts() {
        let store = MemoryStateMetaStore::new();
        charged(&store, 5, T0 + FAST);
        let mut mixed = stored(&store);
        mixed["last_attempt_at"] = json!(T0);
        mixed["remaining_attempts"] = json!(3);
        store
            .set(&route().key(), &serde_json::to_string(&mixed).unwrap())
            .unwrap();
        let charge = charged(&store, 5, T0 + 60.0);
        assert!(charge.allowed());
        assert_eq!(charge.record.remaining_attempts, 2);
        assert_eq!(charge.record.deadline_at, T0 + 60.0 + OUTAGE_DEADLINE_S);
    }

    struct AnsweredFirst<'a> {
        inner: &'a dyn StateMetaStore,
        reads: Cell<usize>,
    }

    impl StateMetaStore for AnsweredFirst<'_> {
        fn get(&self, key: &str) -> Result<Option<String>, StoreError> {
            self.reads.set(self.reads.get() + 1);
            self.inner.get(key)
        }

        fn set(&self, key: &str, value: &str) -> Result<(), StoreError> {
            self.inner.set(key, value)
        }

        fn replace(&self, key: &str, expected: &str, value: &str) -> Result<bool, StoreError> {
            if self.reads.get() == 1 {
                close_at(self.inner, &route(), CloseReason::Recovered, T0);
            }
            self.inner.replace(key, expected, value)
        }
    }

    #[test]
    fn a_refusal_whose_corrected_stamp_loses_the_write_race_reads_the_winner() {
        let store = MemoryStateMetaStore::new();
        for _ in 0..2 {
            charged(&store, 1, T0 + FAST);
        }
        let racing = AnsweredFirst {
            inner: &store,
            reads: Cell::new(0),
        };
        assert!(charged(&racing, 1, T0).allowed());
    }

    /// A one-attempt route charged at `T0` and given up at `T0 + 1`; the clock then steps back
    /// to `T0 - 2`, so the stored give-up is rebased before it can be re-saved.
    fn corrected_give_up(store: &MemoryStateMetaStore) {
        charged(store, 1, T0);
        assert_eq!(charged(store, 1, T0 + 1.0).verdict, Verdict::Exhausted);
    }

    struct FailingReplace<'a> {
        inner: &'a dyn StateMetaStore,
        locked: bool,
    }

    impl StateMetaStore for FailingReplace<'_> {
        fn get(&self, key: &str) -> Result<Option<String>, StoreError> {
            self.inner.get(key)
        }

        fn set(&self, key: &str, value: &str) -> Result<(), StoreError> {
            self.inner.set(key, value)
        }

        fn replace(&self, _key: &str, _expected: &str, _value: &str) -> Result<bool, StoreError> {
            if self.locked {
                Err(StoreError::new("database is locked"))
            } else {
                Ok(false)
            }
        }
    }

    #[test]
    fn a_refusal_whose_corrected_stamp_cannot_be_saved_still_refuses() {
        // A failed save of the corrected give-up is no refill: the in-memory ladder must not
        // retry the route the store gave up.
        for locked in [true, false] {
            let store = MemoryStateMetaStore::new();
            corrected_give_up(&store);
            let before = store.get(&route().key()).unwrap().unwrap();
            let failing = FailingReplace {
                inner: &store,
                locked,
            };
            let refused = charge_at(&failing, &route(), 1, T0 - 2.0, MONO).unwrap();
            assert_eq!(refused.verdict, Verdict::Exhausted, "{locked}");
            assert_eq!(store.get(&route().key()).unwrap().unwrap(), before);
        }
    }

    struct ReplacedFirst<'a> {
        inner: &'a dyn StateMetaStore,
        reads: Cell<usize>,
    }

    impl StateMetaStore for ReplacedFirst<'_> {
        fn get(&self, key: &str) -> Result<Option<String>, StoreError> {
            self.reads.set(self.reads.get() + 1);
            self.inner.get(key)
        }

        fn set(&self, key: &str, value: &str) -> Result<(), StoreError> {
            self.inner.set(key, value)
        }

        fn replace(&self, key: &str, expected: &str, value: &str) -> Result<bool, StoreError> {
            if self.reads.get() == 1 {
                assert!(close_at(
                    self.inner,
                    &route(),
                    CloseReason::Recovered,
                    T0 - 2.0
                ));
                charged(self.inner, 3, T0 - 2.0);
                return Err(StoreError::new("database is locked"));
            }
            self.inner.replace(key, expected, value)
        }
    }

    #[test]
    fn a_refusal_whose_corrected_stamp_cannot_be_saved_reads_a_newer_outage() {
        // Another writer opened a fresh outage meanwhile: the charge spends that one, not the
        // stale refusal.
        let store = MemoryStateMetaStore::new();
        corrected_give_up(&store);
        let replaced = ReplacedFirst {
            inner: &store,
            reads: Cell::new(0),
        };
        let retried = charge_at(&replaced, &route(), 1, T0 - 2.0, MONO).unwrap();
        let stored = stored(&store);
        assert!(retried.allowed());
        assert_eq!(stored["outage_id"], json!(retried.record.outage_id));
        assert_eq!(stored["remaining_attempts"], json!(1));
    }

    struct LockedThenUnreadable<'a> {
        inner: &'a dyn StateMetaStore,
        reads: Cell<usize>,
    }

    impl StateMetaStore for LockedThenUnreadable<'_> {
        fn get(&self, key: &str) -> Result<Option<String>, StoreError> {
            if self.reads.get() > 0 {
                return Err(StoreError::new("store unavailable"));
            }
            self.reads.set(self.reads.get() + 1);
            self.inner.get(key)
        }

        fn set(&self, key: &str, value: &str) -> Result<(), StoreError> {
            self.inner.set(key, value)
        }

        fn replace(&self, _key: &str, _expected: &str, _value: &str) -> Result<bool, StoreError> {
            Err(StoreError::new("database is locked"))
        }
    }

    #[test]
    fn an_unreadable_store_after_a_failed_corrected_save_yields_no_charge() {
        let store = MemoryStateMetaStore::new();
        corrected_give_up(&store);
        let failing = LockedThenUnreadable {
            inner: &store,
            reads: Cell::new(0),
        };
        assert!(charge_at(&failing, &route(), 1, T0 - 2.0, MONO).is_none());
    }

    #[test]
    fn a_fast_charge_between_correct_ones_keeps_the_opening_and_deadline() {
        let store = MemoryStateMetaStore::new();
        charged(&store, 5, T0);
        charged(&store, 5, T0 + 3560.0);
        let third = charged(&store, 5, T0 + 120.0);
        assert!(third.allowed());
        assert_eq!(third.record.remaining_attempts, 2);
        assert_eq!(third.record.first_outage_at, T0);
        assert_eq!(third.record.deadline_at, T0 + OUTAGE_DEADLINE_S);
        assert_seconds(third.capped_wait_at(60.0, T0 + 120.0, MONO), 60.0);
        assert!(recheck_at(&store, &third, T0 + 180.0, MONO).is_none());
    }

    #[test]
    fn a_wait_capped_right_after_a_correction_keeps_its_retry_after() {
        let store = MemoryStateMetaStore::new();
        let charge = charged(&store, 5, T0 + 3500.0);
        assert_seconds(charge.capped_wait_at(90.0, T0, MONO), 90.0);
    }

    #[test]
    fn a_give_up_whose_only_future_stamp_is_a_charge_keeps_its_opening() {
        let store = MemoryStateMetaStore::new();
        charged(&store, 2, T0);
        charged(&store, 2, T0 + 600.0);
        let spent = close_spent_at(&store, &route(), T0 + 60.0, MONO).unwrap();
        assert_eq!(spent.verdict, Verdict::Exhausted);
        assert_eq!(spent.record.first_outage_at, T0);
        assert_eq!(stored(&store)["first_outage_at"], json!(T0));
        assert_eq!(stored(&store)["last_attempt_at"], json!(T0 + 60.0));
    }

    #[test]
    fn a_replayed_refusal_whose_only_future_stamp_is_the_give_up_keeps_its_opening() {
        let store = MemoryStateMetaStore::new();
        charged(&store, 1, T0);
        let spent = close_spent_at(&store, &route(), T0 + 600.0, MONO).unwrap();
        assert_eq!(spent.verdict, Verdict::Exhausted);
        let refused = charged(&store, 1, T0 + 60.0);
        assert_eq!(refused.verdict, Verdict::Exhausted);
        assert_eq!(refused.record.first_outage_at, T0);
        assert_eq!(stored(&store)["first_outage_at"], json!(T0));
        assert_eq!(stored(&store)["closed_at"], json!(T0 + 60.0));
    }

    #[test]
    fn recheck_honors_a_give_up_whose_opening_another_process_moved_back() {
        let store = MemoryStateMetaStore::new();
        let charge = charged(&store, 1, T0);
        let spent = close_spent_at(&store, &route(), T0 - 5.0, MONO).unwrap();
        assert_eq!(spent.record.first_outage_at, T0 - 5.0);
        let refused = recheck_at(&store, &charge, T0 - 4.0, MONO).unwrap();
        assert_eq!(refused.verdict, Verdict::Exhausted);
    }

    #[test]
    fn recheck_honors_a_stop_after_another_process_moved_the_opening_back() {
        let store = MemoryStateMetaStore::new();
        let charge = charged(&store, 5, T0);
        assert_eq!(
            charged(&store, 5, T0 - 5.0).record.first_outage_at,
            T0 - 5.0
        );
        assert!(close_at(&store, &route(), CloseReason::Stopped, T0 - 5.0));
        let refused = recheck_at(&store, &charge, T0 - 4.0, MONO).unwrap();
        assert_eq!(refused.verdict, Verdict::Stopped);
    }

    #[test]
    fn recheck_ignores_a_new_outage_opened_after_a_backward_step() {
        let store = MemoryStateMetaStore::new();
        let charge = charged(&store, 5, T0);
        assert!(close_at(
            &store,
            &route(),
            CloseReason::Recovered,
            T0 - 10.0
        ));
        let newer = charged(&store, 5, T0 - 10.0);
        assert_eq!(newer.record.first_outage_at, T0 - 10.0);
        assert_ne!(newer.record.outage_id, charge.record.outage_id);
        assert!(close_at(&store, &route(), CloseReason::Stopped, T0 - 9.0));
        assert!(recheck_at(&store, &charge, T0 - 8.0, MONO).is_none());
        assert_eq!(stored(&store)["closed_reason"], json!("stopped"));
    }

    #[test]
    fn an_outage_opened_before_outages_were_named_is_named_by_its_next_charge() {
        let store = MemoryStateMetaStore::new();
        charged(&store, 5, T0);
        let mut legacy = stored(&store);
        legacy.as_object_mut().unwrap().remove("outage_id");
        store
            .set(&route().key(), &serde_json::to_string(&legacy).unwrap())
            .unwrap();
        let charge = charged(&store, 5, T0 + 10.0);
        assert_eq!(charge.record.first_outage_at, T0);
        assert!(charge.record.outage_id.is_some());
        assert_eq!(stored(&store)["outage_id"], json!(charge.record.outage_id));
        assert!(close_at(&store, &route(), CloseReason::Stopped, T0 + 11.0));
        assert_eq!(
            recheck_at(&store, &charge, T0 + 12.0, MONO)
                .unwrap()
                .verdict,
            Verdict::Stopped
        );
    }

    #[test]
    fn a_backward_step_and_late_wakeup_expire_even_with_an_unreadable_store() {
        for readable in [true, false] {
            let store = MemoryStateMetaStore::new();
            charged(&store, 5, T0);
            let charge = charged(&store, 5, T0 + OUTAGE_DEADLINE_S - 10.0);
            assert_seconds(
                charge.capped_wait_at(60.0, T0 + OUTAGE_DEADLINE_S - 1010.0, MONO),
                9.0,
            );
            let failing = FailingStore;
            let meta: &dyn StateMetaStore = if readable { &store } else { &failing };
            let refused =
                recheck_at(meta, &charge, T0 + OUTAGE_DEADLINE_S - 990.0, MONO + 20.0).unwrap();
            assert_eq!(refused.verdict, Verdict::Expired, "{readable}");
        }
    }

    #[test]
    fn an_answer_after_the_correction_clears_a_fast_stamped_give_up_at_once() {
        let store = MemoryStateMetaStore::new();
        for _ in 0..2 {
            charged(&store, 1, T0 + FAST);
        }
        assert!(close_at(&store, &route(), CloseReason::Recovered, T0));
        assert!(charged(&store, 1, T0 + 1.0).allowed());
    }

    #[test]
    fn refusal_notices_cover_expired_stopped_and_exhausted_charges() {
        let expired = OutageCharge::new(Verdict::Expired, sample_record(), &route(), MONO);
        assert!(expired.refusal_notice().contains("60-minute outage budget"));
        let stopped = OutageCharge::new(Verdict::Stopped, sample_record(), &route(), MONO);
        assert!(stopped.refusal_notice().contains("cancelled"));
        let exhausted = OutageCharge::new(Verdict::Exhausted, sample_record(), &route(), MONO);
        let notice = exhausted.refusal_notice();
        assert!(notice.contains("after 5 cycles"));
        assert!(!notice.contains('\u{2014}'));
    }

    #[derive(Clone, Copy)]
    enum HostEvent {
        WallStep(f64),
        Suspend(f64),
        Interrupt,
    }

    struct Host {
        awake: Cell<f64>,
        suspended: Cell<f64>,
        wall: Cell<f64>,
        events: RefCell<VecDeque<(f64, HostEvent)>>,
        sleep_calls: Cell<usize>,
        interrupted: Cell<bool>,
    }

    impl Host {
        fn new() -> Self {
            Self {
                awake: Cell::new(0.0),
                suspended: Cell::new(0.0),
                wall: Cell::new(T0),
                events: RefCell::new(VecDeque::new()),
                sleep_calls: Cell::new(0),
                interrupted: Cell::new(false),
            }
        }

        fn at(&self, awake_s: f64, event: HostEvent) {
            self.events.borrow_mut().push_back((awake_s, event));
        }

        fn elapsed(&self) -> f64 {
            self.awake.get() + self.suspended.get()
        }

        fn slices(&self) -> usize {
            self.sleep_calls.get()
        }
    }

    impl DeadlineClock for Host {
        fn now(&self) -> f64 {
            MONO + self.elapsed()
        }

        fn sleep(&self, duration: Duration) {
            self.awake.set(self.awake.get() + duration.as_secs_f64());
            self.sleep_calls.set(self.sleep_calls.get() + 1);
            loop {
                let due = self
                    .events
                    .borrow()
                    .front()
                    .is_some_and(|(when, _)| self.awake.get() >= *when);
                if !due {
                    break;
                }
                let (_, event) = self.events.borrow_mut().pop_front().unwrap();
                match event {
                    HostEvent::WallStep(seconds) => self.wall.set(self.wall.get() + seconds),
                    HostEvent::Suspend(seconds) => {
                        self.wall.set(self.wall.get() + seconds);
                        self.suspended.set(self.suspended.get() + seconds);
                    }
                    HostEvent::Interrupt => self.interrupted.set(true),
                }
            }
        }
    }

    struct TestBackoffHandler<'a> {
        host: &'a Host,
        waited_s: Option<f64>,
        resolution: Option<&'static str>,
        labels: Vec<String>,
        after_wait_calls: usize,
        interrupt_outcome: BackoffOutcome,
    }

    impl<'a> TestBackoffHandler<'a> {
        fn new(host: &'a Host) -> Self {
            Self {
                host,
                waited_s: None,
                resolution: None,
                labels: Vec::new(),
                after_wait_calls: 0,
                interrupt_outcome: BackoffOutcome::Stopped,
            }
        }
    }

    impl BackoffHandler for TestBackoffHandler<'_> {
        fn interrupt_requested(&self) -> bool {
            self.host.interrupted.get()
        }

        fn note_attempt(&mut self, waited_s: f64) {
            self.waited_s = Some(waited_s);
        }

        fn end_turn_on_interrupt(&mut self) -> BackoffOutcome {
            self.host.interrupted.set(false);
            self.interrupt_outcome
        }

        fn resolve_stopped(&mut self) {
            self.resolution = Some("stopped");
        }

        fn touch_activity(&mut self, message: String) {
            self.labels.push(message);
        }

        fn after_wait(&mut self) {
            self.after_wait_calls += 1;
        }
    }

    fn wait(host: &Host, seconds: f64) -> (BackoffOutcome, TestBackoffHandler<'_>) {
        let mut handler = TestBackoffHandler::new(host);
        let outcome = interruptible_backoff_sleep(host, seconds, "retry backoff", &mut handler);
        (outcome, handler)
    }

    #[test]
    fn wall_clock_steps_do_not_change_the_wait() {
        for step_s in [3600.0, -3600.0] {
            let host = Host::new();
            host.at(5.0, HostEvent::WallStep(step_s));
            let (outcome, handler) = wait(&host, 60.0);
            assert_eq!(outcome, BackoffOutcome::Completed);
            assert!((60.0 - SLEEP_SLICE_S..=60.0 + 2.0 * SLEEP_SLICE_S).contains(&host.elapsed()));
            assert_seconds(handler.waited_s.unwrap(), host.elapsed());
            assert!(matches!(
                handler.labels.first().map(String::as_str),
                Some("retry backoff, 29s remaining" | "retry backoff, 30s remaining")
            ));
            assert_seconds(host.wall.get(), T0 + step_s);
            assert_eq!(handler.after_wait_calls, 1);
        }
    }

    #[test]
    fn stop_after_a_backward_step_reports_the_time_really_waited() {
        let host = Host::new();
        host.at(5.0, HostEvent::WallStep(-600.0));
        host.at(30.0, HostEvent::Interrupt);
        let (outcome, handler) = wait(&host, 60.0);
        assert_eq!(outcome, BackoffOutcome::Stopped);
        assert!(host.elapsed() <= 30.0 + 2.0 * SLEEP_SLICE_S);
        assert!(host.elapsed() >= 30.0 - 2.0 * SLEEP_SLICE_S);
        assert_eq!(handler.resolution, Some("stopped"));
        assert_seconds(handler.waited_s.unwrap(), host.elapsed());
        assert_eq!(handler.after_wait_calls, 0);
    }

    #[test]
    fn wait_that_ran_out_during_suspend_ends_on_wake() {
        let host = Host::new();
        host.at(5.0, HostEvent::Suspend(3600.0));
        let (outcome, handler) = wait(&host, 60.0);
        assert_eq!(outcome, BackoffOutcome::Completed);
        assert!(host.awake.get() <= 5.0 + 2.0 * SLEEP_SLICE_S);
        assert!(host.awake.get() >= 5.0 - 2.0 * SLEEP_SLICE_S);
        assert_seconds(handler.waited_s.unwrap(), host.elapsed());
        assert!(handler.waited_s.unwrap() >= 3600.0);
    }

    #[test]
    fn activity_label_never_counts_below_zero() {
        let host = Host::new();
        host.at(30.0 - SLEEP_SLICE_S / 2.0, HostEvent::Suspend(3600.0));
        let (_outcome, handler) = wait(&host, 60.0);
        assert_eq!(handler.labels, ["retry backoff, 0s remaining"]);
    }

    #[test]
    fn zero_wait_honors_a_pending_stop_without_sleeping() {
        let host = Host::new();
        host.interrupted.set(true);
        let (outcome, handler) = wait(&host, 0.0);
        assert_eq!(outcome, BackoffOutcome::Stopped);
        assert_eq!(handler.resolution, Some("stopped"));
        assert_seconds(handler.waited_s.unwrap(), 0.0);
        assert_eq!(host.slices(), 0);
    }

    #[test]
    fn redirected_interrupt_returns_without_resolving_a_stop() {
        let host = Host::new();
        host.interrupted.set(true);
        let mut handler = TestBackoffHandler::new(&host);
        handler.interrupt_outcome = BackoffOutcome::Restarted;
        let outcome = interruptible_backoff_sleep(&host, 60.0, "retry backoff", &mut handler);
        assert_eq!(outcome, BackoffOutcome::Restarted);
        assert_eq!(handler.resolution, None);
        assert_eq!(handler.after_wait_calls, 0);
        assert_eq!(host.slices(), 0);
    }
}
