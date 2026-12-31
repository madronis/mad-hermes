//! External drain-control marker contract (dashboard -> gateway).
//!
//! No control channel exists into a running gateway, so begin/cancel-drain writes
//! (or removes) `{HERMES_HOME}/.drain_request.json` and the gateway reads it live.
//! An active marker means `gateway_state -> "draining"`. Two lenient staleness
//! signals (either suffices): epoch mismatch and expiry past
//! [`DRAIN_REQUEST_MAX_AGE_SECONDS`]. Reading never raises: a malformed file
//! reads as `{}` - still drain-active (fail-safe toward quiescing). Staleness
//! rejects only on a definite verdict.

#![forbid(unsafe_code)]

use std::io::Read as _;
use std::path::{Path, PathBuf};

use hermes_core::{HermesError, HermesResult, open_regular_nofollow};
use hermes_security::PathPolicy;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use time::format_description::well_known::Rfc3339;
use time::{Date, Month, OffsetDateTime, PrimitiveDateTime, Time, UtcOffset};

/// Maximum bytes accepted when reading the drain-request marker.
pub const MAX_DRAIN_MARKER_BYTES: usize = 64 * 1024;

/// `drain_reason` a graceful restart publishes for its after-turn wait.
pub const RESTART_WAIT_REASON: &str = "restart_wait";

/// Notice returned when the Webapp must wait for an already pending restart.
pub const WEBAPP_RESTART_PENDING_NOTICE: &str = concat!(
    "The gateway is waiting for running work to finish before it restarts, usually for an update. ",
    "Your Webapp settings are saved and apply after that restart. Run this command again then."
);

/// Process identity captured before an update asks a gateway to drain.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct UpdateProcessIdentity {
    /// Operating-system process identifier.
    pub pid: u32,
    /// Process birth stamp that distinguishes reused process identifiers.
    pub ct: String,
}

/// A gateway whose running process and home were captured for an update wait.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct WaitingGatewayEntry {
    /// Operating-system process identifier.
    pub pid: u32,
    /// Process birth stamp captured before the drain request.
    pub ct: String,
    /// Hermes home served by this gateway incarnation.
    pub home: PathBuf,
}

/// The update's bounded wait, expressed on the updater's monotonic clock.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct UpdateWaitingSection {
    /// Monotonic deadline at which admission through this record ends.
    #[serde(rename = "until")]
    pub until_monotonic_secs: f64,
    /// Gateways that still serve clients during the wait.
    pub gateways: Vec<WaitingGatewayEntry>,
}

/// Record or withdraw the gateways admitted during an update's bounded wait.
///
/// A non-empty entry list replaces `waiting` with the supplied monotonic
/// deadline and the pre-captured process identities. An empty list withdraws
/// the key and reports whether it was present, allowing callers to avoid a
/// redundant persistence write.
pub fn mark_pause_waiting(
    token: &mut Map<String, Value>,
    entries: &[WaitingGatewayEntry],
    deadline_monotonic_secs: f64,
) -> bool {
    if entries.is_empty() {
        return token.remove("waiting").is_some();
    }
    let gateways = entries
        .iter()
        .map(|entry| {
            json!({
                "pid": entry.pid,
                "ct": entry.ct,
                "home": entry.home.to_string_lossy(),
            })
        })
        .collect::<Vec<_>>();
    token.insert(
        "waiting".to_owned(),
        json!({"until": deadline_monotonic_secs, "gateways": gateways}),
    );
    true
}

/// Merge recoverable state from a previous pause without inheriting its wait.
pub fn merge_pause_token(target: &mut Map<String, Value>, previous: &Map<String, Value>) {
    for key in [
        "stop_sent",
        "identities",
        "posix_units",
        "unmapped",
        "resume_needed",
    ] {
        if let Some(value) = previous.get(key) {
            target.insert(key.to_owned(), value.clone());
        }
    }
}

/// Withdraw a recorded update wait on every scope exit, including early errors.
pub struct ScopedPauseWaitGuard<'a> {
    token: &'a mut Map<String, Value>,
}

impl<'a> ScopedPauseWaitGuard<'a> {
    /// Guard `token` so its `waiting` key is removed before later rollback I/O.
    #[must_use]
    pub fn new(token: &'a mut Map<String, Value>) -> Self {
        Self { token }
    }
}

impl Drop for ScopedPauseWaitGuard<'_> {
    fn drop(&mut self) {
        let _ = mark_pause_waiting(self.token, &[], 0.0);
    }
}

/// Whether a raw `paused.json` record admits new clients for `target_home`.
///
/// Every malformed, expired, dead, or replaced identity fails closed. The
/// supplied time must come from the same monotonic clock as the recorded
/// deadline, never from wall-clock time.
pub fn waiting_for_gateway_at(
    record_raw: &[u8],
    target_home: &Path,
    now_monotonic_secs: f64,
    is_live: impl Fn(u32, &str) -> bool,
) -> bool {
    if record_raw.len() > MAX_DRAIN_MARKER_BYTES || !now_monotonic_secs.is_finite() {
        return false;
    }
    let Ok(Value::Object(body)) = serde_json::from_slice::<Value>(record_raw) else {
        return false;
    };
    let Some(owner_raw) = body.get("owner") else {
        return false;
    };
    let Ok(owner) = serde_json::from_value::<UpdateProcessIdentity>(owner_raw.clone()) else {
        return false;
    };
    if !is_live(owner.pid, &owner.ct) {
        return false;
    }
    let Some(waiting_raw) = body
        .get("token")
        .and_then(Value::as_object)
        .and_then(|token| token.get("waiting"))
    else {
        return false;
    };
    let Ok(waiting) = serde_json::from_value::<UpdateWaitingSection>(waiting_raw.clone()) else {
        return false;
    };
    if !waiting.until_monotonic_secs.is_finite()
        || now_monotonic_secs >= waiting.until_monotonic_secs
    {
        return false;
    }
    waiting
        .gateways
        .iter()
        .any(|entry| is_live(entry.pid, &entry.ct) && same_hermes_home(&entry.home, target_home))
}

/// Read a bounded, no-follow `paused.json` and apply the update-wait verdict.
pub fn waiting_for_gateway_file(
    record_path: &Path,
    target_home: &Path,
    now_monotonic_secs: f64,
    is_live: impl Fn(u32, &str) -> bool,
) -> bool {
    let Some(raw) = read_pause_record_bounded(record_path) else {
        return false;
    };
    waiting_for_gateway_at(&raw, target_home, now_monotonic_secs, is_live)
}

fn read_pause_record_bounded(record_path: &Path) -> Option<Vec<u8>> {
    let (file, metadata) = open_regular_nofollow(record_path, "update pause record", false)
        .ok()
        .flatten()?;
    let max_bytes = u64::try_from(MAX_DRAIN_MARKER_BYTES).unwrap_or(u64::MAX);
    if metadata.len() > max_bytes {
        return None;
    }
    let mut bytes = Vec::new();
    if file
        .take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .is_err()
        || bytes.len() > MAX_DRAIN_MARKER_BYTES
    {
        return None;
    }
    Some(bytes)
}

fn same_hermes_home(left: &Path, right: &Path) -> bool {
    match (std::fs::canonicalize(left), std::fs::canonicalize(right)) {
        (Ok(left), Ok(right)) => left == right,
        _ => lexical_absolute_home(left) == lexical_absolute_home(right),
    }
}

fn lexical_absolute_home(path: &Path) -> PathBuf {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().map_or_else(|_| path.to_path_buf(), |cwd| cwd.join(path))
    };
    let mut normalized = PathBuf::new();
    for component in absolute.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                let _ = normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

/// Discovery facts observed while an update fence is active.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FencedGatewayObservation {
    /// Reported gateway discovery state.
    pub state: String,
    /// Connectable endpoint, when one was discovered.
    pub endpoint: Option<String>,
    /// Whether the observed owner can still accept terminal clients.
    pub attachable: bool,
    /// Reason supplied by discovery, if any.
    pub reason_code: Option<String>,
}

/// Client admission verdict while an update owns the installation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FencedGatewayVerdict {
    /// State presented to the client.
    pub state: String,
    /// Endpoint the client may still use.
    pub endpoint: Option<String>,
    /// Machine-readable reason for the verdict.
    pub reason_code: String,
}

/// Decide whether an update-fenced gateway may still accept terminal clients.
pub fn fenced_gateway_verdict(
    observed: &FencedGatewayObservation,
    profile_runs_elsewhere: bool,
    update_waiting_for_home: bool,
) -> FencedGatewayVerdict {
    if profile_runs_elsewhere {
        return update_paused_verdict();
    }
    if observed.state == "draining" && observed.attachable {
        return FencedGatewayVerdict {
            state: observed.state.clone(),
            endpoint: observed.endpoint.clone(),
            reason_code: observed
                .reason_code
                .clone()
                .unwrap_or_else(|| RESTART_WAIT_REASON.to_owned()),
        };
    }
    if observed.state == "ready" && observed.endpoint.is_some() && update_waiting_for_home {
        return FencedGatewayVerdict {
            state: "draining".to_owned(),
            endpoint: observed.endpoint.clone(),
            reason_code: RESTART_WAIT_REASON.to_owned(),
        };
    }
    update_paused_verdict()
}

fn update_paused_verdict() -> FencedGatewayVerdict {
    FencedGatewayVerdict {
        state: "draining".to_owned(),
        endpoint: None,
        reason_code: "update_paused".to_owned(),
    }
}

/// Defer a Webapp restart when an update wait already scheduled one.
pub fn webapp_should_defer_second_restart(
    restart_pending: bool,
    needs_restart_for_bind_or_enable: bool,
) -> Option<&'static str> {
    if restart_pending && needs_restart_for_bind_or_enable {
        Some(WEBAPP_RESTART_PENDING_NOTICE)
    } else {
        None
    }
}

/// Name of the drain-request marker inside `HERMES_HOME`.
pub const DRAIN_REQUEST_FILENAME: &str = ".drain_request.json";

/// Maximum age of a same-epoch drain marker before it is treated as stale.
pub const DRAIN_REQUEST_MAX_AGE_SECONDS: f64 = 3600.0;

/// WebSocket verbs an interactive client may still call during a restart wait.
pub const RESTART_WAIT_WS_METHODS: &[&str] = &[
    "ping",
    "runtime.describe",
    "session.resume",
    "session.detach",
    "session.events.since",
    "session.info",
    "session.list",
    "prompt.submit",
    "prompt.receipt",
    "session.interrupt",
    "approval.pending",
    "approval.received",
    "approval.respond",
    "clarify.respond",
    "clarify.lock",
    "clarify.activity",
    "client.hello",
    "client.capabilities",
    "client.activity",
];

/// Result of evaluating a drain marker against the current epoch and clock.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrainMarkerState {
    /// Whether an active (present, same-epoch, unexpired) marker is present.
    pub active: bool,
    /// Whether the active marker asks to suppress the shutdown broadcast.
    pub suppress_notification: bool,
}

impl DrainMarkerState {
    const INACTIVE: Self = Self {
        active: false,
        suppress_notification: false,
    };
}

/// True while `draining`, still `running`, and in a restart's after-turn wait.
pub fn restart_wait_open(draining: bool, running: bool, drain_reason: Option<&str>) -> bool {
    draining && running && drain_reason == Some(RESTART_WAIT_REASON)
}

/// True when `path` is one of the read routes allowed during a restart wait.
///
/// A session identifier must be a plain path segment: dot segments (`.` or
/// `..`), percent-encoding, backslashes, query or fragment delimiters, and
/// whitespace or control bytes are refused before the tail is matched.
pub fn restart_wait_read_path_allowed(path: &str) -> bool {
    if matches!(
        path,
        "/api/health"
            | "/api/status"
            | "/api/actions/hermes-update/status"
            | "/api/hermes/update/active-work"
            | "/api/profiles/sessions"
            | "/api/profiles/sessions/sidebar"
    ) {
        return true;
    }
    let Some(rest) = path.strip_prefix("/api/sessions/") else {
        return false;
    };
    let (session_id, tail) = match rest.split_once('/') {
        Some((session_id, tail)) => (session_id, Some(tail)),
        None => (rest, None),
    };
    if session_id.is_empty()
        || matches!(session_id, "." | "..")
        || session_id.bytes().any(|byte| {
            matches!(byte, b'%' | b'\\' | b'?' | b'#')
                || byte.is_ascii_control()
                || byte.is_ascii_whitespace()
        })
    {
        return false;
    }
    match tail {
        None | Some("messages" | "messages/around" | "timeline") => true,
        Some(tail) => match tail.strip_prefix("messages/") {
            Some(digits) => !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit()),
            None => false,
        },
    }
}

/// True for an allowlisted read request while the gateway is in a restart wait.
pub fn restart_wait_read(
    method: &str,
    path: Option<&str>,
    draining: bool,
    running: bool,
    drain_reason: Option<&str>,
) -> bool {
    method == "GET"
        && path.is_some_and(restart_wait_read_path_allowed)
        && restart_wait_open(draining, running, drain_reason)
}

/// True when an interactive WebSocket verb must be refused because the gateway drains.
pub fn ws_method_refused_while_draining(draining: bool, method: &str) -> bool {
    draining && !RESTART_WAIT_WS_METHODS.contains(&method)
}

/// True when an interactive WebSocket verb must be refused during a live drain.
///
/// [`ws_method_refused_while_draining`] preserves upstream
/// `gateway/drain_control.py` semantics, where `prompt.submit` stays allowed
/// during a restart wait because the successor owner queues new turns. This
/// runtime executes turns immediately rather than queueing them for a successor
/// owner, so live dispatch must also refuse `prompt.submit` while draining
/// unless `supports_queued_successor_turns` is true.
pub fn ws_method_refused_in_live_drain(
    draining: bool,
    method: &str,
    supports_queued_successor_turns: bool,
) -> bool {
    ws_method_refused_while_draining(draining, method)
        || (draining && !supports_queued_successor_turns && method == "prompt.submit")
}

/// Identity of this container/VM instantiation (`"<boot_id>:<pid1_start>"`).
///
/// Stable for the life of PID 1 (a gateway-only respawn keeps honouring an
/// in-flight drain) but changes when the machine is recreated. Returns `""`
/// when neither `/proc` source is readable.
pub fn current_instantiation_epoch() -> String {
    let boot_id = match std::fs::read_to_string("/proc/sys/kernel/random/boot_id") {
        Ok(text) => text.trim().to_owned(),
        Err(_) => String::new(),
    };
    let pid1_start = match std::fs::read_to_string("/proc/1/stat") {
        Ok(text) => match text.rsplit_once(')') {
            Some((_, tail)) => tail
                .split_whitespace()
                .nth(19)
                .map_or_else(String::new, str::to_owned),
            None => String::new(),
        },
        Err(_) => String::new(),
    };
    if boot_id.is_empty() && pid1_start.is_empty() {
        String::new()
    } else {
        format!("{boot_id}:{pid1_start}")
    }
}

/// Evaluate a raw drain marker against `current_epoch` and `now`.
///
/// `None` is inactive. Malformed or non-object JSON falls back to `{}` and stays
/// active (fail-safe toward quiescing). A definite epoch mismatch or an age
/// strictly greater than [`DRAIN_REQUEST_MAX_AGE_SECONDS`] is inactive; missing,
/// unparseable, or future timestamps remain active.
pub fn evaluate_drain_marker(
    raw: Option<&str>,
    current_epoch: &str,
    now: OffsetDateTime,
) -> DrainMarkerState {
    let Some(raw) = raw else {
        return DrainMarkerState::INACTIVE;
    };
    let body = parse_marker_body(raw);
    if let Some(marker_epoch) = body.get("epoch").and_then(Value::as_str)
        && !current_epoch.is_empty()
        && !marker_epoch.is_empty()
        && marker_epoch != current_epoch
    {
        return DrainMarkerState::INACTIVE;
    }
    if let Some(requested_at) = body
        .get("requested_at")
        .and_then(Value::as_str)
        .and_then(parse_iso_timestamp)
        && is_marker_expired(requested_at, now)
    {
        return DrainMarkerState::INACTIVE;
    }
    let suppress_notification = body
        .get("suppress_notification")
        .is_some_and(json_value_is_truthy);
    DrainMarkerState {
        active: true,
        suppress_notification,
    }
}

/// Python `bool(...)` truthiness for a parsed JSON value.
fn json_value_is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number
            .as_i64()
            .map(|value| value != 0)
            .or_else(|| number.as_u64().map(|value| value != 0))
            .or_else(|| number.as_f64().map(|value| value != 0.0))
            .unwrap_or(false),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// Absolute path to the drain-request marker under `home`.
pub fn drain_request_path(home: &Path) -> PathBuf {
    home.join(DRAIN_REQUEST_FILENAME)
}

/// Write the begin-drain marker atomically with owner-only `0o600` permissions.
///
/// Re-writing refreshes `requested_at` (a keep-alive past the max-age). Returns
/// the exact payload written.
pub fn write_drain_request(
    home: &Path,
    principal: &str,
    suppress_notification: bool,
) -> HermesResult<Value> {
    let requested_at = OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .map_err(|error| HermesError::Validation(format!("invalid drain timestamp: {error}")))?;
    let payload = json!({
        "action": "drain",
        "requested_at": requested_at,
        "principal": principal,
        "epoch": current_instantiation_epoch(),
        "suppress_notification": suppress_notification,
    });
    let bytes = serde_json::to_vec(&payload)?;
    write_marker_atomic(home, &bytes)?;
    Ok(payload)
}

#[cfg(unix)]
fn write_marker_atomic(home: &Path, bytes: &[u8]) -> HermesResult<()> {
    let dir_fd = PathPolicy::open_or_create_private_dir(home)?;
    PathPolicy::write_atomic_in_dir(&dir_fd, DRAIN_REQUEST_FILENAME, bytes)?;
    Ok(())
}

#[cfg(not(unix))]
fn write_marker_atomic(home: &Path, bytes: &[u8]) -> HermesResult<()> {
    std::fs::create_dir_all(home)?;
    let policy = PathPolicy::new(home)?;
    policy.write_atomic(Path::new(DRAIN_REQUEST_FILENAME), bytes, false)?;
    Ok(())
}

/// Remove the drain marker without following a symlink or blocking on a FIFO.
///
/// The home directory is pinned with a no-follow descriptor and the marker is
/// unlinked relative to that descriptor, so a concurrent swap of `home`
/// cannot redirect the removal. Returns `true` when a regular marker file
/// existed and was removed, `false` when it was already absent (idempotent)
/// or when the entry is not a regular file (a directory, symlink, or FIFO
/// entry is left untouched). A symlinked home is refused with
/// [`HermesError::Security`].
#[cfg(unix)]
pub fn cancel_drain_request(home: &Path) -> HermesResult<bool> {
    match PathPolicy::open_existing_dir_nofollow(home) {
        Ok(dir_fd) => match PathPolicy::unlink_regular_in_dir(&dir_fd, DRAIN_REQUEST_FILENAME) {
            Ok(removed) => Ok(removed),
            Err(error) if error.kind() == std::io::ErrorKind::InvalidData => Ok(false),
            Err(error) => Err(error.into()),
        },
        Err(HermesError::Validation(_)) => Ok(false),
        Err(HermesError::Io(error))
            if matches!(
                error.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
            ) =>
        {
            Ok(false)
        }
        Err(error) => Err(error),
    }
}

/// Remove the drain marker without following a symlink or blocking on a FIFO.
///
/// Returns `true` when a marker entry existed and was removed, `false` when it
/// was already absent (idempotent) or when the entry is a directory.
#[cfg(not(unix))]
pub fn cancel_drain_request(home: &Path) -> HermesResult<bool> {
    match std::fs::symlink_metadata(home) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(HermesError::Security(format!(
                "refusing symlink hermes home: {}",
                home.display()
            )));
        }
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
            ) =>
        {
            return Ok(false);
        }
        _ => {}
    }
    let path = drain_request_path(home);
    match std::fs::symlink_metadata(&path) {
        Ok(meta) if meta.is_dir() => Ok(false),
        Ok(_) => match std::fs::remove_file(&path) {
            Ok(()) => Ok(true),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(error) => Err(error.into()),
        },
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
            ) =>
        {
            Ok(false)
        }
        Err(error) => Err(error.into()),
    }
}

/// Return the marker payload, `{}` when present but unparseable, `None` when
/// absent or refused (symlink, FIFO, oversized, or unreadable).
pub fn read_drain_request(home: &Path) -> Option<Value> {
    let raw = read_marker_text(home)?;
    let stripped = match raw.strip_prefix('\u{feff}') {
        Some(rest) => rest,
        None => raw.as_str(),
    };
    match serde_json::from_str::<Value>(stripped) {
        Ok(Value::Object(map)) => Some(Value::Object(map)),
        _ => Some(Value::Object(Map::new())),
    }
}

/// True iff an active (present, same-epoch, unexpired) drain marker exists.
pub fn drain_requested(home: &Path) -> bool {
    let raw = read_marker_text(home);
    evaluate_drain_marker(
        raw.as_deref(),
        &current_instantiation_epoch(),
        OffsetDateTime::now_utc(),
    )
    .active
}

/// True iff an active marker asks to suppress the shutdown broadcast.
pub fn drain_notification_suppressed(home: &Path) -> bool {
    let raw = read_marker_text(home);
    let state = evaluate_drain_marker(
        raw.as_deref(),
        &current_instantiation_epoch(),
        OffsetDateTime::now_utc(),
    );
    state.active && state.suppress_notification
}

fn parse_marker_body(raw: &str) -> Map<String, Value> {
    let stripped = match raw.strip_prefix('\u{feff}') {
        Some(rest) => rest,
        None => raw,
    };
    match serde_json::from_str::<Value>(stripped) {
        Ok(Value::Object(body)) => body,
        _ => Map::new(),
    }
}

fn read_marker_text(home: &Path) -> Option<String> {
    let bytes = read_bounded_marker(home)?;
    match String::from_utf8(bytes) {
        Ok(text) => Some(text),
        // Invalid UTF-8 is an unparseable marker: fail safe toward quiescing.
        Err(_) => Some("{".to_owned()),
    }
}

/// Read the marker through a no-follow pinned descriptor of `home`, bounded
/// by [`MAX_DRAIN_MARKER_BYTES`].
#[cfg(unix)]
fn read_bounded_marker(home: &Path) -> Option<Vec<u8>> {
    let dir_fd = PathPolicy::open_existing_dir_nofollow(home).ok()?;
    let file = PathPolicy::open_regular_read_in_dir(&dir_fd, DRAIN_REQUEST_FILENAME)
        .ok()
        .flatten()?;
    let max_bytes = u64::try_from(MAX_DRAIN_MARKER_BYTES).unwrap_or(u64::MAX);
    if file.metadata().ok()?.len() > max_bytes {
        return None;
    }
    let mut limited = file.take(max_bytes.saturating_add(1));
    let mut bytes = Vec::new();
    if limited.read_to_end(&mut bytes).is_err() || bytes.len() > MAX_DRAIN_MARKER_BYTES {
        return None;
    }
    Some(bytes)
}

/// Read the marker by absolute path, bounded by [`MAX_DRAIN_MARKER_BYTES`].
#[cfg(not(unix))]
fn read_bounded_marker(home: &Path) -> Option<Vec<u8>> {
    match std::fs::symlink_metadata(home) {
        Ok(meta) if meta.file_type().is_symlink() => return None,
        _ => {}
    }
    let path = drain_request_path(home);
    let Ok(Some((file, meta))) = open_regular_nofollow(&path, "drain request marker", false) else {
        return None;
    };
    let max_bytes = u64::try_from(MAX_DRAIN_MARKER_BYTES).unwrap_or(u64::MAX);
    if meta.len() > max_bytes {
        return None;
    }
    let mut limited = file.take(max_bytes.saturating_add(1));
    let mut bytes = Vec::new();
    if limited.read_to_end(&mut bytes).is_err() || bytes.len() > MAX_DRAIN_MARKER_BYTES {
        return None;
    }
    Some(bytes)
}

#[allow(clippy::cast_precision_loss)]
fn is_marker_expired(requested_at: OffsetDateTime, now: OffsetDateTime) -> bool {
    let age = now - requested_at;
    let age_seconds =
        age.whole_seconds() as f64 + f64::from(age.subsec_nanoseconds()) / 1_000_000_000.0;
    age_seconds > DRAIN_REQUEST_MAX_AGE_SECONDS
}

fn parse_iso_timestamp(raw: &str) -> Option<OffsetDateTime> {
    if raw.is_empty() || !raw.is_ascii() {
        return None;
    }
    let bytes = raw.as_bytes();
    let (body, trailing_z) = match bytes.last().copied() {
        Some(b'Z' | b'z') => {
            let end = bytes.len().saturating_sub(1);
            (bytes.get(..end)?, true)
        }
        _ => (bytes, false),
    };
    if body.len() < 10 || body.get(4) != Some(&b'-') || body.get(7) != Some(&b'-') {
        return None;
    }
    let year_value = parse_ascii_digits(body, 0, 4)?;
    if year_value == 0 {
        return None;
    }
    let year = i32::try_from(year_value).ok()?;
    let month_number = u8::try_from(parse_ascii_digits(body, 5, 2)?).ok()?;
    let day = u8::try_from(parse_ascii_digits(body, 8, 2)?).ok()?;
    let month = month_from_number(month_number)?;
    let date = Date::from_calendar_date(year, month, day).ok()?;

    let mut cursor = 10_usize;
    let mut time = Time::MIDNIGHT;
    let mut offset_minutes = 0_i32;
    if cursor < body.len() {
        let separator = *body.get(cursor)?;
        if !matches!(separator, b'T' | b't' | b' ') {
            return None;
        }
        cursor += 1;
        let hour = u8::try_from(parse_ascii_digits(body, cursor, 2)?).ok()?;
        cursor += 2;
        let mut minute = 0_u8;
        let mut second = 0_u8;
        let mut nanosecond = 0_u32;
        if body.get(cursor) == Some(&b':') {
            cursor += 1;
            minute = u8::try_from(parse_ascii_digits(body, cursor, 2)?).ok()?;
            cursor += 2;
            if body.get(cursor) == Some(&b':') {
                cursor += 1;
                second = u8::try_from(parse_ascii_digits(body, cursor, 2)?).ok()?;
                cursor += 2;
                if matches!(body.get(cursor).copied(), Some(b'.' | b',')) {
                    cursor += 1;
                    let (parsed_nanos, next) = parse_fraction_nanos(body, cursor)?;
                    nanosecond = parsed_nanos;
                    cursor = next;
                }
            }
        }
        time = Time::from_hms_nano(hour, minute, second, nanosecond).ok()?;
        if trailing_z {
            if cursor != body.len() {
                return None;
            }
        } else if cursor < body.len() {
            offset_minutes = parse_offset_minutes(body, cursor)?;
        }
    } else if trailing_z {
        return None;
    }
    let offset_seconds = offset_minutes.checked_mul(60)?;
    let offset = UtcOffset::from_whole_seconds(offset_seconds).ok()?;
    Some(PrimitiveDateTime::new(date, time).assume_offset(offset))
}

fn parse_ascii_digits(bytes: &[u8], start: usize, count: usize) -> Option<u32> {
    let end = start.checked_add(count)?;
    let digits = bytes.get(start..end)?;
    let mut value = 0_u32;
    for &byte in digits {
        if !byte.is_ascii_digit() {
            return None;
        }
        value = value.checked_mul(10)?.checked_add(u32::from(byte - b'0'))?;
    }
    Some(value)
}

fn parse_fraction_nanos(bytes: &[u8], start: usize) -> Option<(u32, usize)> {
    let mut cursor = start;
    let mut nanos = 0_u32;
    let mut digits = 0_usize;
    while let Some(&byte) = bytes.get(cursor) {
        if !byte.is_ascii_digit() {
            break;
        }
        if digits < 9 {
            nanos = nanos.checked_mul(10)?.checked_add(u32::from(byte - b'0'))?;
        }
        digits += 1;
        cursor += 1;
    }
    if digits == 0 {
        return None;
    }
    for _ in digits..9 {
        nanos = nanos.checked_mul(10)?;
    }
    Some((nanos, cursor))
}

fn parse_offset_minutes(bytes: &[u8], start: usize) -> Option<i32> {
    let sign = match bytes.get(start).copied()? {
        b'+' => 1_i32,
        b'-' => -1_i32,
        _ => return None,
    };
    let mut cursor = start.checked_add(1)?;
    let hour = parse_ascii_digits(bytes, cursor, 2)?;
    cursor = cursor.checked_add(2)?;
    let minute = match bytes.get(cursor).copied() {
        None => 0_u32,
        Some(b':') => {
            cursor = cursor.checked_add(1)?;
            let value = parse_ascii_digits(bytes, cursor, 2)?;
            cursor = cursor.checked_add(2)?;
            value
        }
        Some(byte) if byte.is_ascii_digit() => {
            let value = parse_ascii_digits(bytes, cursor, 2)?;
            cursor = cursor.checked_add(2)?;
            value
        }
        Some(_) => return None,
    };
    if cursor != bytes.len() || hour > 23 || minute > 59 {
        return None;
    }
    let total = i32::try_from(hour.checked_mul(60)?.checked_add(minute)?).ok()?;
    sign.checked_mul(total)
}

fn month_from_number(number: u8) -> Option<Month> {
    match number {
        1 => Some(Month::January),
        2 => Some(Month::February),
        3 => Some(Month::March),
        4 => Some(Month::April),
        5 => Some(Month::May),
        6 => Some(Month::June),
        7 => Some(Month::July),
        8 => Some(Month::August),
        9 => Some(Month::September),
        10 => Some(Month::October),
        11 => Some(Month::November),
        12 => Some(Month::December),
        _ => None,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use serde_json::json;
    use tempfile::tempdir;

    const OWNER_PID: u32 = 400;
    const OWNER_CT: &str = "owner-ct";
    const GATEWAY_PID: u32 = 500;
    const GATEWAY_CT: &str = "gateway-ct";
    const WAIT_DEADLINE: f64 = 1_000.0;
    const ENDPOINT: &str = "http://127.0.0.1:41817";

    fn process_is_live(pid: u32, ct: &str) -> bool {
        (pid == OWNER_PID && ct == OWNER_CT) || (pid == GATEWAY_PID && ct == GATEWAY_CT)
    }

    fn pause_token(home: &Path) -> Map<String, Value> {
        let mut token = json!({
            "pause_id": "pause-1",
            "stop_sent": [GATEWAY_PID.to_string()],
            "identities": {(GATEWAY_PID.to_string()): GATEWAY_CT},
            "posix_units": [],
            "unmapped": [{"pid": GATEWAY_PID, "home": home}],
            "resume_needed": true,
        })
        .as_object()
        .cloned()
        .unwrap();
        let entries = [WaitingGatewayEntry {
            pid: GATEWAY_PID,
            ct: GATEWAY_CT.to_owned(),
            home: home.to_path_buf(),
        }];
        assert!(mark_pause_waiting(&mut token, &entries, WAIT_DEADLINE));
        token
    }

    fn record_with_owner(token: &Map<String, Value>, owner: Value) -> Vec<u8> {
        let mut record = Map::new();
        record.insert("owner".to_owned(), owner);
        record.insert("token".to_owned(), Value::Object(token.clone()));
        serde_json::to_vec(&record).unwrap()
    }

    fn pause_record(token: &Map<String, Value>) -> Vec<u8> {
        record_with_owner(token, json!({"pid": OWNER_PID, "ct": OWNER_CT}))
    }

    fn ready_observation() -> FencedGatewayObservation {
        FencedGatewayObservation {
            state: "ready".to_owned(),
            endpoint: Some(ENDPOINT.to_owned()),
            attachable: true,
            reason_code: None,
        }
    }

    fn expected_restart_wait() -> FencedGatewayVerdict {
        FencedGatewayVerdict {
            state: "draining".to_owned(),
            endpoint: Some(ENDPOINT.to_owned()),
            reason_code: RESTART_WAIT_REASON.to_owned(),
        }
    }

    fn expected_update_paused() -> FencedGatewayVerdict {
        FencedGatewayVerdict {
            state: "draining".to_owned(),
            endpoint: None,
            reason_code: "update_paused".to_owned(),
        }
    }

    fn verdict_for(
        record_raw: &[u8],
        target_home: &Path,
        now_monotonic_secs: f64,
        observed: &FencedGatewayObservation,
        profile_runs_elsewhere: bool,
    ) -> FencedGatewayVerdict {
        let waiting =
            waiting_for_gateway_at(record_raw, target_home, now_monotonic_secs, process_is_live);
        fenced_gateway_verdict(observed, profile_runs_elsewhere, waiting)
    }

    #[test]
    fn ready_owner_during_live_update_wait_remains_reachable() {
        let home = Path::new("/update-pause/profile");
        let raw = pause_record(&pause_token(home));

        assert_eq!(
            verdict_for(&raw, home, WAIT_DEADLINE - 1.0, &ready_observation(), false),
            expected_restart_wait()
        );
    }

    #[test]
    fn every_non_waiting_or_stale_update_record_fails_closed() {
        let home = Path::new("/update-pause/profile");
        let other_home = Path::new("/update-pause/other");
        let valid_token = pause_token(home);
        let valid_raw = pause_record(&valid_token);
        let observed = ready_observation();

        let mut unasked = valid_token.clone();
        unasked.insert("force".to_owned(), json!(true));
        unasked.remove("waiting");
        assert_eq!(
            verdict_for(&pause_record(&unasked), home, 900.0, &observed, false),
            expected_update_paused()
        );

        let mut inherited = json!({"pause_id": "pause-2", "resume_needed": false})
            .as_object()
            .cloned()
            .unwrap();
        merge_pause_token(&mut inherited, &valid_token);
        assert!(!inherited.contains_key("waiting"));
        assert_eq!(inherited.get("stop_sent"), valid_token.get("stop_sent"));
        assert_eq!(
            verdict_for(&pause_record(&inherited), home, 900.0, &observed, false),
            expected_update_paused()
        );

        assert_eq!(
            verdict_for(&valid_raw, home, WAIT_DEADLINE, &observed, false),
            expected_update_paused()
        );
        assert_eq!(
            verdict_for(
                &pause_record(&pause_token(other_home)),
                home,
                900.0,
                &observed,
                false,
            ),
            expected_update_paused()
        );

        let dead_owner = record_with_owner(&valid_token, json!({"pid": 0, "ct": null}));
        assert_eq!(
            verdict_for(&dead_owner, home, 900.0, &observed, false),
            expected_update_paused()
        );

        let mut replaced = valid_token.clone();
        replaced["waiting"]["gateways"][0]["ct"] = json!("replacement-ct");
        assert_eq!(
            verdict_for(&pause_record(&replaced), home, 900.0, &observed, false),
            expected_update_paused()
        );
        assert_eq!(
            verdict_for(&valid_raw, home, 900.0, &observed, true),
            expected_update_paused()
        );
        assert_eq!(
            verdict_for(b"{", home, 900.0, &observed, false),
            expected_update_paused()
        );

        let stopped = FencedGatewayObservation {
            state: "draining".to_owned(),
            endpoint: Some(ENDPOINT.to_owned()),
            attachable: false,
            reason_code: Some(RESTART_WAIT_REASON.to_owned()),
        };
        assert_eq!(
            verdict_for(&valid_raw, home, 900.0, &stopped, false),
            expected_update_paused()
        );
    }

    #[test]
    fn attachable_draining_owner_preserves_discovery_and_default_reason() {
        let mut observed = FencedGatewayObservation {
            state: "draining".to_owned(),
            endpoint: Some(ENDPOINT.to_owned()),
            attachable: true,
            reason_code: Some("custom_restart".to_owned()),
        };
        let preserved = fenced_gateway_verdict(&observed, false, false);
        assert_eq!(preserved.reason_code, "custom_restart");
        assert_eq!(preserved.endpoint.as_deref(), Some(ENDPOINT));
        observed.reason_code = None;
        assert_eq!(
            fenced_gateway_verdict(&observed, false, false),
            expected_restart_wait()
        );
    }

    #[test]
    fn monotonic_wait_survives_wall_clock_sleep_jump() {
        let home = Path::new("/update-pause/sleeping-laptop");
        let raw = pause_record(&pause_token(home));
        let wall_clock_after_sleep = WAIT_DEADLINE + 6.0 * 60.0 * 60.0;
        assert!(wall_clock_after_sleep > WAIT_DEADLINE);

        assert!(waiting_for_gateway_at(
            &raw,
            home,
            WAIT_DEADLINE - 0.1,
            process_is_live,
        ));
        assert_eq!(
            verdict_for(&raw, home, WAIT_DEADLINE - 0.1, &ready_observation(), false,),
            expected_restart_wait()
        );
        assert!(!waiting_for_gateway_at(
            &raw,
            home,
            WAIT_DEADLINE,
            process_is_live,
        ));
    }

    #[test]
    fn early_error_drops_pause_wait_before_rollback() {
        let home = Path::new("/update-pause/early-error");
        let mut token = pause_token(home);
        assert!(waiting_for_gateway_at(
            &pause_record(&token),
            home,
            900.0,
            process_is_live,
        ));

        let early_error: Result<(), &str> = {
            let _guard = ScopedPauseWaitGuard::new(&mut token);
            Err("unit stop failed")
        };

        assert_eq!(early_error, Err("unit stop failed"));
        assert!(!token.contains_key("waiting"));
        assert!(!waiting_for_gateway_at(
            &pause_record(&token),
            home,
            900.0,
            process_is_live,
        ));
    }

    #[test]
    fn marking_and_withdrawing_pause_wait_reports_token_changes() {
        let home = Path::new("/update-pause/mark");
        let entry = WaitingGatewayEntry {
            pid: GATEWAY_PID,
            ct: GATEWAY_CT.to_owned(),
            home: home.to_path_buf(),
        };
        let mut token = Map::new();
        assert!(mark_pause_waiting(
            &mut token,
            std::slice::from_ref(&entry),
            123.5,
        ));
        assert_eq!(
            token.get("waiting"),
            Some(&json!({
                "until": 123.5,
                "gateways": [{"pid": GATEWAY_PID, "ct": GATEWAY_CT, "home": home}],
            }))
        );
        assert!(mark_pause_waiting(&mut token, &[], 0.0));
        assert!(!mark_pause_waiting(&mut token, &[], 0.0));
    }

    #[test]
    fn pause_record_file_is_bounded_no_follow_and_fail_closed() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        let record_path = directory.path().join("paused.json");
        let raw = pause_record(&pause_token(&home));
        assert!(!waiting_for_gateway_file(
            &record_path,
            &home,
            900.0,
            process_is_live,
        ));

        std::fs::write(&record_path, &raw).unwrap();
        assert!(waiting_for_gateway_file(
            &record_path,
            &home,
            900.0,
            process_is_live,
        ));
        std::fs::write(&record_path, b"{").unwrap();
        assert!(!waiting_for_gateway_file(
            &record_path,
            &home,
            900.0,
            process_is_live,
        ));

        let oversized = vec![b' '; MAX_DRAIN_MARKER_BYTES + 1];
        std::fs::write(&record_path, &oversized).unwrap();
        assert!(!waiting_for_gateway_file(
            &record_path,
            &home,
            900.0,
            process_is_live,
        ));
        assert!(!waiting_for_gateway_at(
            &oversized,
            &home,
            900.0,
            process_is_live,
        ));

        #[cfg(unix)]
        {
            let target = directory.path().join("record-target.json");
            std::fs::write(&target, &raw).unwrap();
            std::fs::remove_file(&record_path).unwrap();
            std::os::unix::fs::symlink(&target, &record_path).unwrap();
            assert!(!waiting_for_gateway_file(
                &record_path,
                &home,
                900.0,
                process_is_live,
            ));
        }
    }

    #[test]
    fn hermes_home_matching_uses_canonical_and_lexical_paths() {
        let directory = tempdir().unwrap();
        let missing = directory.path().join("missing/home");
        let normalized = directory.path().join("missing/other/../home");
        assert!(same_hermes_home(&missing, &normalized));
        assert!(!same_hermes_home(
            &missing,
            &directory.path().join("different"),
        ));

        #[cfg(unix)]
        {
            let real_home = directory.path().join("real-home");
            let linked_home = directory.path().join("linked-home");
            std::fs::create_dir(&real_home).unwrap();
            std::os::unix::fs::symlink(&real_home, &linked_home).unwrap();
            assert!(same_hermes_home(&real_home, &linked_home));
        }
    }

    #[test]
    fn webapp_defers_both_restart_reasons_when_update_restart_is_pending() {
        for why in ["new port", "just turned on"] {
            assert_eq!(
                webapp_should_defer_second_restart(true, true),
                Some(WEBAPP_RESTART_PENDING_NOTICE),
                "{why}"
            );
        }
        for (restart_pending, needs_restart) in [(false, true), (true, false), (false, false)] {
            assert_eq!(
                webapp_should_defer_second_restart(restart_pending, needs_restart),
                None
            );
        }
    }

    #[test]
    fn suppress_notification_uses_python_truthiness() {
        let now = OffsetDateTime::now_utc();
        for value in [
            json!(true),
            json!(1),
            json!(-1),
            json!(i64::MIN),
            json!(u64::MAX),
            json!(0.5),
            json!("yes"),
            json!([1]),
            json!({"a": 1}),
        ] {
            let raw = json!({ "suppress_notification": value }).to_string();
            let state = evaluate_drain_marker(Some(&raw), "", now);
            assert!(state.active, "{raw}");
            assert!(state.suppress_notification, "{raw}");
        }
        for value in [
            json!(false),
            json!(0),
            json!(0.0),
            json!(-0.0),
            json!(""),
            json!([]),
            json!({}),
            Value::Null,
        ] {
            let raw = json!({ "suppress_notification": value }).to_string();
            let state = evaluate_drain_marker(Some(&raw), "", now);
            assert!(state.active, "{raw}");
            assert!(!state.suppress_notification, "{raw}");
        }
        let missing = evaluate_drain_marker(Some("{}"), "", now);
        assert!(missing.active);
        assert!(!missing.suppress_notification);
    }

    #[test]
    fn live_drain_refuses_prompt_submit_unless_queued_successor_turns_supported() {
        assert!(ws_method_refused_in_live_drain(
            true,
            "prompt.submit",
            false
        ));
        assert!(!ws_method_refused_in_live_drain(
            true,
            "prompt.submit",
            true
        ));
        assert!(!ws_method_refused_in_live_drain(
            false,
            "prompt.submit",
            false
        ));
        assert!(ws_method_refused_in_live_drain(true, "config.set", false));
        assert!(ws_method_refused_in_live_drain(true, "config.set", true));
        for allowed in [
            "ping",
            "session.interrupt",
            "approval.respond",
            "clarify.activity",
        ] {
            assert!(!ws_method_refused_in_live_drain(true, allowed, false));
        }
    }

    #[test]
    fn restart_wait_read_path_allowed_rejects_malformed_session_ids() {
        for path in [
            "/api/sessions/.",
            "/api/sessions/..",
            "/api/sessions/../status",
            "/api/sessions/..%2f..%2fadmin",
            "/api/sessions/a%2fb/messages",
            "/api/sessions/a\\b",
            "/api/sessions/abc?x=1",
            "/api/sessions/abc#frag",
            "/api/sessions/a b",
            "/api/sessions/abc\n",
        ] {
            assert!(!restart_wait_read_path_allowed(path), "{path:?}");
        }
    }

    #[test]
    fn restart_wait_read_path_allowed_accepts_valid_session_ids() {
        for path in [
            "/api/sessions/sess-123_abc/messages",
            "/api/sessions/sess-123/messages/42",
            "/api/sessions/sess-123",
            "/api/sessions/sess-123/messages",
            "/api/sessions/sess-123/messages/around",
            "/api/sessions/sess-123/timeline",
        ] {
            assert!(restart_wait_read_path_allowed(path), "{path:?}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn read_drain_request_refuses_a_symlinked_home() {
        let directory = tempdir().unwrap();
        let real_home = directory.path().join("real-home");
        std::fs::create_dir(&real_home).unwrap();
        write_drain_request(&real_home, "dashboard", false).unwrap();
        let linked_home = directory.path().join("linked-home");
        std::os::unix::fs::symlink(&real_home, &linked_home).unwrap();

        assert!(read_drain_request(&linked_home).is_none());
        assert!(read_drain_request(&real_home).is_some());
    }

    #[cfg(unix)]
    #[test]
    fn cancel_drain_request_refuses_a_symlinked_home() {
        let directory = tempdir().unwrap();
        let real_home = directory.path().join("real-home");
        std::fs::create_dir(&real_home).unwrap();
        write_drain_request(&real_home, "dashboard", false).unwrap();
        let linked_home = directory.path().join("linked-home");
        std::os::unix::fs::symlink(&real_home, &linked_home).unwrap();

        let refusal = cancel_drain_request(&linked_home).unwrap_err();

        assert!(matches!(refusal, HermesError::Security(_)), "{refusal}");
        assert!(drain_request_path(&real_home).is_file());
    }

    #[cfg(unix)]
    #[test]
    fn regular_marker_reads_and_cancels_cleanly() {
        let home = tempdir().unwrap();
        assert!(read_drain_request(home.path()).is_none());
        write_drain_request(home.path(), "dashboard", false).unwrap();

        let marker = read_drain_request(home.path()).unwrap();
        assert_eq!(marker["action"], json!("drain"));

        assert!(cancel_drain_request(home.path()).unwrap());
        assert!(!drain_request_path(home.path()).exists());
        assert!(!cancel_drain_request(home.path()).unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_marker_entry_is_refused_and_its_target_survives() {
        let home = tempdir().unwrap();
        let target = home.path().join("marker-target.json");
        std::fs::write(&target, br#"{"action":"drain"}"#).unwrap();
        std::os::unix::fs::symlink(&target, drain_request_path(home.path())).unwrap();

        assert!(read_drain_request(home.path()).is_none());
        assert!(!cancel_drain_request(home.path()).unwrap());

        assert!(target.is_file());
        assert_eq!(std::fs::read(&target).unwrap(), br#"{"action":"drain"}"#);
        assert!(
            std::fs::symlink_metadata(drain_request_path(home.path()))
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }

    #[cfg(unix)]
    #[test]
    fn missing_home_reads_and_cancels_as_absent() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("absent-home");

        assert!(read_drain_request(&home).is_none());
        assert!(!cancel_drain_request(&home).unwrap());
    }
}
