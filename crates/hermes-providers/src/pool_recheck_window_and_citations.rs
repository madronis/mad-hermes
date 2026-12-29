//! Signed-out credential rechecks, overflow-window learning, and Codex citation cleanup.
//!
//! External-process credential checks can invoke a CLI, so they run only when a
//! selection would otherwise be refused. Per-profile, per-row flights prevent a
//! concurrent refusal from overtaking a successful repair. Non-blocking resolution
//! schedules that work and returns its current refusal for this call.

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Minimum interval between checks of the same profile, provider, and row.
pub const SIGNED_OUT_RECHECK_INTERVAL: Duration = Duration::from_secs(300);
/// Smallest provider window accepted by the overflow parser.
pub const MIN_STATED_CONTEXT_WINDOW: usize = 1_024;
/// Largest provider window accepted by the overflow parser.
pub const MAX_STATED_CONTEXT_WINDOW: usize = 10_000_000;
/// Minimum context window persisted for use with a fresh, unpinned session.
pub const MINIMUM_PERSISTABLE_CONTEXT_WINDOW: usize = 64_000;

/// Full identity of one pooled row. Cloned profiles may reuse row ids safely.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct CredentialRecheckKey {
    profile: String,
    provider: String,
    row_id: String,
}

impl CredentialRecheckKey {
    /// Build a profile-qualified recheck key.
    #[must_use]
    pub fn new(
        profile: impl Into<String>,
        provider: impl Into<String>,
        row_id: impl Into<String>,
    ) -> Self {
        Self {
            profile: profile.into(),
            provider: provider.into(),
            row_id: row_id.into(),
        }
    }

    /// Profile whose external process owns this login.
    #[must_use]
    pub fn profile(&self) -> &str {
        &self.profile
    }

    /// Provider plugin name.
    #[must_use]
    pub fn provider(&self) -> &str {
        &self.provider
    }

    /// Pool-local row id.
    #[must_use]
    pub fn row_id(&self) -> &str {
        &self.row_id
    }
}

impl fmt::Debug for CredentialRecheckKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CredentialRecheckKey")
            .field("profile", &"<redacted>")
            .field("provider", &"<redacted>")
            .field("row_id", &"<redacted>")
            .finish()
    }
}

/// Selectable state of one external-process login.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExternalLoginState {
    /// Eligible for ordinary selection.
    SignedIn,
    /// Previously refused authentication and currently out of rotation.
    SignedOut,
}

/// A pool snapshot row with a generation used to reject stale check results.
#[derive(Clone, PartialEq, Eq)]
pub struct ExternalLoginRow {
    key: CredentialRecheckKey,
    generation: u64,
    state: ExternalLoginState,
}

impl ExternalLoginRow {
    /// Full profile-qualified row identity.
    #[must_use]
    pub const fn key(&self) -> &CredentialRecheckKey {
        &self.key
    }

    /// Pool generation at the time this snapshot was taken.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Current selectable state.
    #[must_use]
    pub const fn state(&self) -> ExternalLoginState {
        self.state
    }

    /// Whether this row can be selected without a recheck.
    #[must_use]
    pub const fn is_signed_in(&self) -> bool {
        matches!(self.state, ExternalLoginState::SignedIn)
    }
}

impl fmt::Debug for ExternalLoginRow {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ExternalLoginRow")
            .field("key", &self.key)
            .field("generation", &self.generation)
            .field("state", &self.state)
            .finish()
    }
}

/// Error used by pool and recheck operations rather than panicking on poisoned locks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CredentialRecheckError {
    /// A previous panic poisoned the pool snapshot lock.
    PoolUnavailable,
    /// A previous panic poisoned the flight registry.
    RecheckRegistryUnavailable,
}

impl fmt::Display for CredentialRecheckError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PoolUnavailable => formatter.write_str("credential pool is unavailable"),
            Self::RecheckRegistryUnavailable => {
                formatter.write_str("credential recheck registry is unavailable")
            }
        }
    }
}

impl std::error::Error for CredentialRecheckError {}

/// In-memory pool contract needed by the recheck coordinator.
#[derive(Default)]
pub struct ExternalLoginPool {
    rows: HashMap<CredentialRecheckKey, ExternalLoginRow>,
    next_generation: u64,
}

impl fmt::Debug for ExternalLoginPool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ExternalLoginPool")
            .field("row_count", &self.rows.len())
            .finish_non_exhaustive()
    }
}

impl ExternalLoginPool {
    /// Create an empty pool.
    #[must_use]
    pub fn new() -> Self {
        Self {
            rows: HashMap::new(),
            next_generation: 1,
        }
    }

    /// Insert or replace a row, advancing its generation so old checks cannot revive it.
    pub fn upsert(
        &mut self,
        key: CredentialRecheckKey,
        state: ExternalLoginState,
    ) -> ExternalLoginRow {
        let generation = self.next_generation;
        self.next_generation = self.next_generation.saturating_add(1);
        let row = ExternalLoginRow {
            key: key.clone(),
            generation,
            state,
        };
        self.rows.insert(key, row.clone());
        row
    }

    /// Remove a row, making any result from its older snapshot inapplicable.
    pub fn remove(&mut self, key: &CredentialRecheckKey) -> Option<ExternalLoginRow> {
        self.rows.remove(key)
    }

    /// Mark an existing row changed, invalidating a check that started before the change.
    pub fn mark_signed_out(&mut self, key: &CredentialRecheckKey) -> Option<ExternalLoginRow> {
        let generation = self.next_generation;
        let row = self.rows.get_mut(key)?;
        self.next_generation = self.next_generation.saturating_add(1);
        row.generation = generation;
        row.state = ExternalLoginState::SignedOut;
        Some(row.clone())
    }

    /// Return the first currently selectable row in deterministic key order.
    #[must_use]
    pub fn first_signed_in(&self) -> Option<ExternalLoginRow> {
        let mut rows: Vec<&ExternalLoginRow> = self.rows.values().collect();
        rows.sort_by(|left, right| {
            left.key
                .profile
                .cmp(&right.key.profile)
                .then_with(|| left.key.provider.cmp(&right.key.provider))
                .then_with(|| left.key.row_id.cmp(&right.key.row_id))
        });
        rows.into_iter().find(|row| row.is_signed_in()).cloned()
    }

    /// Snapshot all currently signed-out rows.
    #[must_use]
    pub fn signed_out_rows(&self) -> Vec<ExternalLoginRow> {
        self.rows
            .values()
            .filter(|row| matches!(row.state, ExternalLoginState::SignedOut))
            .cloned()
            .collect()
    }

    /// Number of rows, including signed-out rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Whether this pool has no rows at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    fn revive_if_unchanged(&mut self, expected: &ExternalLoginRow) -> bool {
        let Some(current) = self.rows.get_mut(&expected.key) else {
            return false;
        };
        if current.generation != expected.generation || current.is_signed_in() {
            return false;
        }
        current.state = ExternalLoginState::SignedIn;
        true
    }
}

/// Shared pool snapshots used across gateway resolutions.
pub type SharedExternalLoginPool = Arc<Mutex<ExternalLoginPool>>;

/// Provider-owned external-process signed-in check.
///
/// Implementations should impose their own deadline. This operation may spawn an
/// external CLI and is therefore never called by a read-only lookup.
pub trait SignedOutProbe: fmt::Debug + Send + Sync {
    /// Return `true` only when the external login works again.
    fn recheck(&self, row: &ExternalLoginRow) -> Result<bool, String>;
}

#[derive(Debug, Default)]
struct FlightState {
    last_completed: Option<Instant>,
}

#[derive(Debug, Default)]
struct RecheckFlight {
    state: Mutex<FlightState>,
}

#[derive(Debug, Default)]
struct FlightRegistry {
    rows: HashMap<CredentialRecheckKey, Arc<RecheckFlight>>,
}

/// How a refusal-path recheck was handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecheckDisposition {
    /// A selectable row existed or the lookup was read-only.
    NotRequested,
    /// Checks ran synchronously and the pool was re-read.
    Completed {
        /// Whether at least one unchanged row returned to rotation.
        revived: bool,
    },
    /// A background check was newly scheduled; this call still refuses.
    Scheduled,
    /// The profile already has a background check; this call still refuses.
    AlreadyRunning,
    /// The background worker could not be started.
    ScheduleFailed,
}

/// Result of selecting an external-process login.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExternalLoginResolution {
    /// A currently usable row was selected.
    Available(ExternalLoginRow),
    /// No row is currently usable.
    Unavailable(RecheckDisposition),
}

/// Per-profile signed-out recheck coordinator.
#[derive(Default)]
pub struct SignedOutRecheckCoordinator {
    flights: Mutex<FlightRegistry>,
    background_profiles: Mutex<HashSet<(String, String)>>,
}

impl fmt::Debug for SignedOutRecheckCoordinator {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SignedOutRecheckCoordinator")
            .finish_non_exhaustive()
    }
}

struct BackgroundProfileGuard {
    coordinator: Arc<SignedOutRecheckCoordinator>,
    profile: (String, String),
}

impl Drop for BackgroundProfileGuard {
    fn drop(&mut self) {
        self.coordinator
            .background_profiles
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&self.profile);
    }
}

impl SignedOutRecheckCoordinator {
    /// Create a coordinator with independent state per profile, provider, and row.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn flight(
        &self,
        key: &CredentialRecheckKey,
    ) -> Result<Arc<RecheckFlight>, CredentialRecheckError> {
        let mut registry = self
            .flights
            .lock()
            .map_err(|_| CredentialRecheckError::RecheckRegistryUnavailable)?;
        Ok(registry.rows.entry(key.clone()).or_default().clone())
    }

    /// Recheck every signed-out snapshot row, at most once per interval and row.
    ///
    /// A row's flight lock is held through probe completion and the guarded pool
    /// update. Another caller therefore waits, observes the completed timestamp,
    /// reloads its pool, and cannot refuse past a successful concurrent repair.
    pub fn revive_signed_back_in(
        &self,
        pool: &SharedExternalLoginPool,
        probe: &dyn SignedOutProbe,
    ) -> Result<bool, CredentialRecheckError> {
        let rows = pool
            .lock()
            .map_err(|_| CredentialRecheckError::PoolUnavailable)?
            .signed_out_rows();
        let mut revived = false;
        for row in rows {
            let flight = self.flight(row.key())?;
            let mut state = flight.state.lock().unwrap_or_else(PoisonError::into_inner);
            let now = Instant::now();
            if state.last_completed.is_some_and(|completed| {
                now.saturating_duration_since(completed) < SIGNED_OUT_RECHECK_INTERVAL
            }) {
                continue;
            }
            let signed_in = probe.recheck(&row).unwrap_or(false);
            state.last_completed = Some(Instant::now());
            if !signed_in {
                continue;
            }
            let mut current = pool
                .lock()
                .map_err(|_| CredentialRecheckError::PoolUnavailable)?;
            if current.revive_if_unchanged(&row) {
                revived = true;
            }
        }
        Ok(revived)
    }

    /// Select a login, waiting for refusal-path checks in the current worker.
    ///
    /// Read-only lookups (`refuse = false`) never invoke the provider probe.
    pub fn resolve_before_refusal(
        &self,
        pool: &SharedExternalLoginPool,
        probe: &dyn SignedOutProbe,
        refuse: bool,
    ) -> Result<ExternalLoginResolution, CredentialRecheckError> {
        if let Some(row) = pool
            .lock()
            .map_err(|_| CredentialRecheckError::PoolUnavailable)?
            .first_signed_in()
        {
            return Ok(ExternalLoginResolution::Available(row));
        }
        if !refuse
            || pool
                .lock()
                .map_err(|_| CredentialRecheckError::PoolUnavailable)?
                .is_empty()
        {
            return Ok(ExternalLoginResolution::Unavailable(
                RecheckDisposition::NotRequested,
            ));
        }
        let revived = self.revive_signed_back_in(pool, probe)?;
        let selected = pool
            .lock()
            .map_err(|_| CredentialRecheckError::PoolUnavailable)?
            .first_signed_in();
        Ok(selected.map_or(
            ExternalLoginResolution::Unavailable(RecheckDisposition::Completed { revived }),
            ExternalLoginResolution::Available,
        ))
    }

    /// Select without waiting for an external process or another caller's check.
    ///
    /// The current call still refuses when all rows are out. One background job
    /// per profile and provider rechecks for the next resolution. The full pool
    /// is captured by `Arc`, including its profile credentials context.
    #[must_use]
    pub fn resolve_nonblocking(
        self: &Arc<Self>,
        pool: SharedExternalLoginPool,
        probe: Arc<dyn SignedOutProbe>,
        refuse: bool,
    ) -> ExternalLoginResolution {
        let snapshot = pool.lock();
        let Ok(snapshot) = snapshot else {
            return ExternalLoginResolution::Unavailable(RecheckDisposition::ScheduleFailed);
        };
        if let Some(row) = snapshot.first_signed_in() {
            return ExternalLoginResolution::Available(row);
        }
        if !refuse || snapshot.is_empty() {
            return ExternalLoginResolution::Unavailable(RecheckDisposition::NotRequested);
        }
        let Some(profile) = snapshot
            .signed_out_rows()
            .first()
            .map(|row| (row.key.profile.clone(), row.key.provider.clone()))
        else {
            return ExternalLoginResolution::Unavailable(RecheckDisposition::NotRequested);
        };
        drop(snapshot);

        let mut profiles = self
            .background_profiles
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !profiles.insert(profile.clone()) {
            return ExternalLoginResolution::Unavailable(RecheckDisposition::AlreadyRunning);
        }
        drop(profiles);

        let coordinator = Arc::clone(self);
        let worker_profile = profile.clone();
        let spawned = std::thread::Builder::new()
            .name("signed-out-recheck".to_owned())
            .spawn(move || coordinator.run_background_recheck(&pool, &probe, worker_profile));
        if spawned.is_ok() {
            ExternalLoginResolution::Unavailable(RecheckDisposition::Scheduled)
        } else {
            self.background_profiles
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .remove(&profile);
            ExternalLoginResolution::Unavailable(RecheckDisposition::ScheduleFailed)
        }
    }

    fn run_background_recheck(
        self: &Arc<Self>,
        pool: &SharedExternalLoginPool,
        probe: &Arc<dyn SignedOutProbe>,
        profile: (String, String),
    ) {
        let _guard = BackgroundProfileGuard {
            coordinator: Arc::clone(self),
            profile,
        };
        let _ = self.revive_signed_back_in(pool, probe.as_ref());
    }
}

/// Return whether an LM Studio `n_keep` message and similar context errors
/// should enter overflow recovery rather than ordinary error handling.
#[must_use]
pub fn is_context_overflow_message(message: &str) -> bool {
    bounded_scan_slices(message).into_iter().any(|scan| {
        let lower = scan.to_ascii_lowercase();
        [
            "context length",
            "context size",
            "context window",
            "context overflow",
            "max_model_len",
            "maximum model length",
            "prompt too long",
            "prompt is too long",
            "input length",
            "input is too long",
            "max input token",
            "max_tokens",
            "slot context",
            "n_ctx",
            "cannot truncate prompt with n_keep",
            "range of input length should be",
            "less than max_seq_len",
            "`inputs` must have less than",
        ]
        .iter()
        .any(|marker| lower.contains(marker))
    })
}

/// Extract only the server's own context-window number from an overflow error.
///
/// Parenthesized context numbers are accepted only in the provider phrases that
/// identify them as the available limit. Character and byte caps are skipped.
#[must_use]
pub fn stated_context_window(message: &str) -> Option<usize> {
    for scan in bounded_scan_slices(message) {
        let normalized = scan.replace('\u{2019}', "'");
        let lower = normalized.to_ascii_lowercase();
        if !lower.contains("context")
            && ["output limit", "output tokens", "output token"]
                .iter()
                .any(|marker| lower.contains(marker))
        {
            continue;
        }
        if let Some(window) = stated_window_in_slice(&lower) {
            return Some(window);
        }
    }
    None
}

fn bounded_scan_slices(message: &str) -> Vec<&str> {
    const SLICE_BYTES: usize = 1_048_576;
    if message.len() <= SLICE_BYTES.saturating_mul(2) {
        return vec![message];
    }
    let mut slices = Vec::with_capacity(2);
    let mut start = SLICE_BYTES.min(message.len());
    while !message.is_char_boundary(start) && start > 0 {
        start -= 1;
    }
    slices.push(message.get(..start).unwrap_or_default());
    let mut end = message.len().saturating_sub(SLICE_BYTES);
    while !message.is_char_boundary(end) && end < message.len() {
        end += 1;
    }
    slices.push(message.get(end..).unwrap_or_default());
    slices
}

#[derive(Clone, Copy)]
enum NumberStyle {
    Plain,
    Delimited,
}

fn stated_window_in_slice(text: &str) -> Option<usize> {
    for marker in ["max_model_len", "maximum model length"] {
        if let Some(window) = window_after_markers(text, &[marker], NumberStyle::Delimited) {
            return Some(window);
        }
    }
    for marker in [
        "available context length",
        "available context size",
        "available context window",
        "max context length",
        "max context size",
        "max context window",
        "maximum context length",
        "maximum context size",
        "maximum context window",
        "model's context length",
        "model's context size",
        "model's context window",
    ] {
        if let Some(window) = window_after_markers(text, &[marker], NumberStyle::Delimited) {
            return Some(window);
        }
    }
    if let Some(window) = window_after_markers(text, &["n_ctx"], NumberStyle::Delimited) {
        return Some(window);
    }
    for marker in [
        "maximum allowed input length",
        "max allowed input length",
        "maximum input length",
        "max input length",
        "supports only up to",
        "supports up to",
        "`inputs` must have less than",
    ] {
        if let Some(window) = window_after_markers(text, &[marker], NumberStyle::Plain) {
            return Some(window);
        }
    }
    if let Some(window) =
        window_after_markers(text, &["less than max_seq_len"], NumberStyle::Delimited)
    {
        return Some(window);
    }
    if let Some(window) = window_in_dashscope_range(text) {
        return Some(window);
    }
    for marker in [
        "maximum context length",
        "max context length",
        "context length",
        "context size",
        "context window",
    ] {
        if let Some(window) = window_after_markers(text, &[marker], NumberStyle::Plain) {
            return Some(window);
        }
    }
    if let Some(window) = window_after_greater_than(text) {
        return Some(window);
    }
    window_before_limit_word(text).or_else(|| window_before_context_word(text))
}

fn window_after_markers(text: &str, markers: &[&str], style: NumberStyle) -> Option<usize> {
    for marker in markers {
        let mut offset = 0;
        while let Some(found) = text.get(offset..)?.find(marker) {
            let start = offset.saturating_add(found);
            let tail_start = start.saturating_add(marker.len());
            let tail = text.get(tail_start..)?;
            if let Some(window) = parse_window_after(tail, style) {
                return Some(window);
            }
            offset = tail_start;
        }
    }
    None
}

fn parse_window_after(tail: &str, style: NumberStyle) -> Option<usize> {
    let mut rest = tail.trim_start();
    match style {
        NumberStyle::Plain => {
            for word in ["is", "of", "only"] {
                if let Some(after) = rest.strip_prefix(word)
                    && after.starts_with(char::is_whitespace)
                {
                    rest = after.trim_start();
                }
            }
            if rest.starts_with('(') {
                return None;
            }
        }
        NumberStyle::Delimited => {
            let mut progressed = true;
            while progressed {
                progressed = false;
                for word in ["is", "of"] {
                    if let Some(after) = rest.strip_prefix(word)
                        && after.starts_with(char::is_whitespace)
                    {
                        rest = after.trim_start();
                        progressed = true;
                    }
                }
            }
            let first = rest.chars().next()?;
            if !first.is_ascii_digit() {
                if !matches!(first, ':' | '=' | '(') {
                    return None;
                }
                rest = rest.get(first.len_utf8()..)?.trim_start();
            }
        }
    }
    let digits_len = rest
        .as_bytes()
        .iter()
        .take_while(|byte| byte.is_ascii_digit())
        .count();
    if digits_len < 4 {
        return None;
    }
    let digits = rest.get(..digits_len)?;
    let suffix = rest.get(digits_len..)?.trim_start();
    if suffix.starts_with("char") || suffix.starts_with("byte") {
        return None;
    }
    digits
        .parse::<usize>()
        .ok()
        .filter(|window| (MIN_STATED_CONTEXT_WINDOW..=MAX_STATED_CONTEXT_WINDOW).contains(window))
}

fn window_after_greater_than(text: &str) -> Option<usize> {
    let mut offset = 0;
    while let Some(found) = text.get(offset..)?.find('>') {
        let start = offset.saturating_add(found).saturating_add(1);
        let tail = text.get(start..)?;
        if let Some(window) = parse_window_after(tail, NumberStyle::Plain) {
            let suffix = tail
                .trim_start()
                .trim_start_matches(|character: char| character.is_ascii_digit())
                .trim_start();
            if suffix.starts_with("max")
                || suffix.starts_with("limit")
                || suffix.starts_with("token")
            {
                return Some(window);
            }
        }
        offset = start;
    }
    None
}

fn window_in_dashscope_range(text: &str) -> Option<usize> {
    let marker = "range of input length should be";
    let tail = text.split_once(marker)?.1;
    let bracket = tail.find('[')?;
    let range = tail.get(bracket..)?;
    let comma = range.find(',')?;
    parse_window_after(range.get(comma + 1..)?, NumberStyle::Plain)
}

fn window_before_limit_word(text: &str) -> Option<usize> {
    for_each_decimal(text, |digits, suffix| {
        let suffix = suffix.trim_start();
        if suffix.starts_with("maximum")
            || suffix.starts_with("max ")
            || suffix.starts_with("max)")
            || suffix.starts_with("max,")
        {
            return digits.parse::<usize>().ok().filter(|window| {
                (MIN_STATED_CONTEXT_WINDOW..=MAX_STATED_CONTEXT_WINDOW).contains(window)
            });
        }
        None
    })
}

fn window_before_context_word(text: &str) -> Option<usize> {
    for_each_decimal(text, |digits, suffix| {
        let mut suffix = suffix.trim_start();
        for word in ["tokens", "token"] {
            if let Some(after) = suffix.strip_prefix(word) {
                suffix = after.trim_start();
                break;
            }
        }
        if suffix.starts_with("context") || suffix.starts_with("limit") {
            return digits.parse::<usize>().ok().filter(|window| {
                (MIN_STATED_CONTEXT_WINDOW..=MAX_STATED_CONTEXT_WINDOW).contains(window)
            });
        }
        None
    })
}

fn for_each_decimal<F>(text: &str, mut visit: F) -> Option<usize>
where
    F: FnMut(&str, &str) -> Option<usize>,
{
    let mut offset = 0;
    while offset < text.len() {
        let rest = text.get(offset..)?;
        let digit_offset = rest.find(|character: char| character.is_ascii_digit())?;
        let start = offset.saturating_add(digit_offset);
        let digits = text.get(start..)?;
        let count = digits
            .as_bytes()
            .iter()
            .take_while(|byte| byte.is_ascii_digit())
            .count();
        if count >= 4
            && let Some(found) = visit(
                digits.get(..count)?,
                digits.get(count..).unwrap_or_default(),
            )
        {
            return Some(found);
        }
        offset = start.saturating_add(count.max(1));
    }
    None
}

/// A smaller window adopted for the running session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LearnedWindow {
    /// Window used immediately by compaction.
    pub window: usize,
    /// Same window when it is safe to persist, otherwise `None`.
    pub persist: Option<usize>,
}

/// Window learner that never grows a configured/pinned window on overflow.
#[derive(Debug, Clone)]
pub struct CompactionWindowLearner {
    current_window: usize,
    elective_cooldown_until: Option<Instant>,
}

impl CompactionWindowLearner {
    /// Start from a configured or deliberately pinned window, clamped to parser bounds.
    #[must_use]
    pub fn new(configured_window: usize) -> Self {
        Self {
            current_window: configured_window
                .clamp(MIN_STATED_CONTEXT_WINDOW, MAX_STATED_CONTEXT_WINDOW),
            elective_cooldown_until: None,
        }
    }

    /// Current running-session window.
    #[must_use]
    pub const fn current_window(&self) -> usize {
        self.current_window
    }

    /// Adopt only a smaller, usable server-stated window.
    ///
    /// A normal session never adopts or persists a sub-64K server window. A
    /// deliberately pinned smaller session can keep shrinking, but those values
    /// remain session-local. Overflow learning never changes the cooldown latch.
    pub fn learn(&mut self, stated: usize) -> Option<LearnedWindow> {
        if stated >= self.current_window
            || !(MIN_STATED_CONTEXT_WINDOW..=MAX_STATED_CONTEXT_WINDOW).contains(&stated)
        {
            return None;
        }
        let floor = if self.current_window < MINIMUM_PERSISTABLE_CONTEXT_WINDOW {
            MIN_STATED_CONTEXT_WINDOW
        } else {
            MINIMUM_PERSISTABLE_CONTEXT_WINDOW
        };
        if stated < floor {
            return None;
        }
        self.current_window = stated;
        Some(LearnedWindow {
            window: stated,
            persist: (stated >= MINIMUM_PERSISTABLE_CONTEXT_WINDOW).then_some(stated),
        })
    }

    /// Set or replace only the elective compaction cooldown.
    pub fn set_elective_cooldown(&mut self, until: Instant) {
        self.elective_cooldown_until = Some(until);
    }

    /// Whether elective compaction may run at `now`.
    #[must_use]
    pub fn elective_compaction_allowed(&self, now: Instant) -> bool {
        self.elective_cooldown_until
            .is_none_or(|until| now >= until)
    }

    /// Overflow bypasses elective cooldown, never an open circuit breaker.
    #[must_use]
    pub const fn overflow_recovery_allowed(&self, circuit_breaker_open: bool) -> bool {
        !circuit_breaker_open
    }
}

const CITATION_OPEN: char = '\u{e200}';
const CITATION_SEPARATOR: char = '\u{e202}';
const CITATION_CLOSE: char = '\u{e201}';
const REF_OPEN: char = '\u{e002}';
const REF_CLOSE: char = '\u{e003}';

/// Strip whole ChatGPT citation tokens from one complete answer or commentary.
///
/// Spaces and tabs before a token are removed only when ordinary text precedes
/// them on that line. Lone private-use glyphs and malformed tokens survive.
#[must_use]
pub fn strip_citation_markers(text: &str) -> String {
    if !text.contains(CITATION_OPEN) && !text.contains(REF_OPEN) {
        return text.to_owned();
    }
    let mut output = String::with_capacity(text.len());
    let mut cursor = 0;
    while cursor < text.len() {
        let Some((start, opener)) = next_citation_opener(text, cursor) else {
            output.push_str(text.get(cursor..).unwrap_or_default());
            break;
        };
        output.push_str(text.get(cursor..start).unwrap_or_default());
        let Some(end) = citation_token_end(text, start, opener) else {
            output.push(opener);
            cursor = start.saturating_add(opener.len_utf8());
            continue;
        };
        let preceding = text.get(..start).unwrap_or_default();
        let without_horizontal_space = preceding.trim_end_matches([' ', '\t']);
        if without_horizontal_space.len() < preceding.len()
            && without_horizontal_space
                .chars()
                .next_back()
                .is_some_and(|character| !matches!(character, '\n' | '\r'))
        {
            let trailing_space = start.saturating_sub(without_horizontal_space.len());
            let new_len = output.len().saturating_sub(trailing_space);
            output.truncate(new_len);
        }
        cursor = end;
    }
    output
}

fn next_citation_opener(text: &str, cursor: usize) -> Option<(usize, char)> {
    let remaining = text.get(cursor..)?;
    let cite = remaining.find(CITATION_OPEN);
    let reference = remaining.find(REF_OPEN);
    let (relative, opener) = match (cite, reference) {
        (Some(cite), Some(reference)) if cite <= reference => (cite, CITATION_OPEN),
        (Some(_), Some(reference)) => (reference, REF_OPEN),
        (Some(cite), None) => (cite, CITATION_OPEN),
        (None, Some(reference)) => (reference, REF_OPEN),
        (None, None) => return None,
    };
    Some((cursor.saturating_add(relative), opener))
}

fn citation_token_end(text: &str, start: usize, opener: char) -> Option<usize> {
    let after_opener = start.saturating_add(opener.len_utf8());
    let rest = text.get(after_opener..)?;
    if opener == CITATION_OPEN {
        let body = rest.strip_prefix("cite")?;
        let body = body.strip_prefix(CITATION_SEPARATOR).unwrap_or(body);
        let body_start = after_opener.saturating_add(rest.len().saturating_sub(body.len()));
        for (index, character) in body.char_indices() {
            match character {
                CITATION_CLOSE => {
                    return Some(
                        body_start
                            .saturating_add(index)
                            .saturating_add(character.len_utf8()),
                    );
                }
                CITATION_OPEN | '\n' | '\r' => return None,
                _ => {}
            }
        }
        return None;
    }
    let body = rest.strip_prefix("REF")?;
    let mut count = 0;
    for (index, character) in body.char_indices() {
        if character == REF_CLOSE && count > 0 {
            return Some(
                after_opener
                    .saturating_add(3)
                    .saturating_add(index)
                    .saturating_add(character.len_utf8()),
            );
        }
        if !(character.is_ascii_alphanumeric() || matches!(character, '_' | '+' | '/' | '=' | '-'))
        {
            return None;
        }
        count += 1;
    }
    None
}

/// Stateful citation scrubber for live answer and commentary deltas.
#[derive(Default, Clone)]
pub struct CitationStreamScrubber {
    pending: String,
    previous_raw: Option<char>,
}

impl fmt::Debug for CitationStreamScrubber {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CitationStreamScrubber")
            .field("pending_chars", &self.pending.chars().count())
            .finish_non_exhaustive()
    }
}

impl CitationStreamScrubber {
    /// Maximum ambiguous single-line token tail held back across deltas.
    const MAX_TOKEN_CHARS: usize = 256;

    /// Create an empty streaming scrubber.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear state before a fresh physical stream.
    pub fn reset(&mut self) {
        self.pending.clear();
        self.previous_raw = None;
    }

    fn release(&mut self, chunk: &str) -> String {
        let with_previous = self
            .previous_raw
            .map_or_else(|| chunk.to_owned(), |previous| format!("{previous}{chunk}"));
        let cleaned = strip_citation_markers(&with_previous);
        let output = match self.previous_raw {
            Some(previous) if cleaned.starts_with(previous) => cleaned
                .get(previous.len_utf8()..)
                .unwrap_or_default()
                .to_owned(),
            _ => strip_citation_markers(chunk),
        };
        // Judge a following token's preceding space against the original stream,
        // not against output whose preceding citation may already be gone.
        self.previous_raw = chunk.chars().next_back().or(self.previous_raw);
        output
    }

    /// Release text that cannot change meaning in a later delta.
    pub fn feed(&mut self, delta: &str) -> String {
        self.pending.push_str(delta);
        let mut cut = self.pending.trim_end_matches([' ', '\t']).len();
        for (opener, closer) in [(CITATION_OPEN, CITATION_CLOSE), (REF_OPEN, REF_CLOSE)] {
            let Some(start) = self.pending.rfind(opener) else {
                continue;
            };
            let tail = self.pending.get(start..).unwrap_or_default();
            if !tail.is_empty()
                && !tail.contains(closer)
                && !tail.contains(['\n', '\r'])
                && tail.chars().count() <= Self::MAX_TOKEN_CHARS
            {
                let before = self.pending.get(..start).unwrap_or_default();
                cut = cut.min(before.trim_end_matches([' ', '\t']).len());
            }
        }
        if cut == 0 {
            return String::new();
        }
        let tail = self.pending.split_off(cut);
        let release = std::mem::replace(&mut self.pending, tail);
        self.release(&release)
    }

    /// Release the final tail, preserving any still-incomplete private-use text.
    pub fn flush(&mut self) -> String {
        let tail = std::mem::take(&mut self.pending);
        self.release(&tail)
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::assert_is_empty
)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Barrier, mpsc};

    use super::*;

    #[derive(Debug)]
    struct CountingProbe {
        calls: Arc<AtomicUsize>,
        signed_in: bool,
    }

    impl SignedOutProbe for CountingProbe {
        fn recheck(&self, _row: &ExternalLoginRow) -> Result<bool, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(self.signed_in)
        }
    }

    fn signed_out_pool(
        profile: &str,
        row_id: &str,
    ) -> (SharedExternalLoginPool, CredentialRecheckKey) {
        let mut pool = ExternalLoginPool::new();
        let key = CredentialRecheckKey::new(profile, "external-test", row_id);
        pool.upsert(key.clone(), ExternalLoginState::SignedOut);
        (Arc::new(Mutex::new(pool)), key)
    }

    #[test]
    fn read_only_lookup_never_rechecks_and_signed_in_row_rejoins() {
        let coordinator = SignedOutRecheckCoordinator::new();
        let (pool, _) = signed_out_pool("default", "main");
        let calls = Arc::new(AtomicUsize::new(0));
        let probe = CountingProbe {
            calls: Arc::clone(&calls),
            signed_in: true,
        };
        let read_only = coordinator
            .resolve_before_refusal(&pool, &probe, false)
            .unwrap();
        assert!(matches!(
            read_only,
            ExternalLoginResolution::Unavailable(RecheckDisposition::NotRequested)
        ));
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        let first = coordinator
            .resolve_before_refusal(&pool, &probe, true)
            .unwrap();
        assert!(matches!(first, ExternalLoginResolution::Available(_)));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let _ = pool
            .lock()
            .unwrap()
            .mark_signed_out(&CredentialRecheckKey::new(
                "default",
                "external-test",
                "main",
            ));
        let throttled = coordinator
            .resolve_before_refusal(&pool, &probe, true)
            .unwrap();
        assert!(matches!(
            throttled,
            ExternalLoginResolution::Unavailable(RecheckDisposition::Completed { revived: false })
        ));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    struct BlockingProbe {
        calls: Arc<AtomicUsize>,
        started: Arc<Barrier>,
        release: Arc<Barrier>,
    }

    impl fmt::Debug for BlockingProbe {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("BlockingProbe(<redacted>)")
        }
    }

    impl SignedOutProbe for BlockingProbe {
        fn recheck(&self, _row: &ExternalLoginRow) -> Result<bool, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.started.wait();
            self.release.wait();
            Ok(true)
        }
    }

    #[test]
    fn concurrent_recheck_is_single_flight_and_both_waiters_see_repair() {
        let coordinator = Arc::new(SignedOutRecheckCoordinator::new());
        let (pool, _) = signed_out_pool("default", "shared");
        let probe = Arc::new(BlockingProbe {
            calls: Arc::new(AtomicUsize::new(0)),
            started: Arc::new(Barrier::new(2)),
            release: Arc::new(Barrier::new(2)),
        });
        let first_coordinator = Arc::clone(&coordinator);
        let first_pool = Arc::clone(&pool);
        let first_probe = Arc::clone(&probe);
        let first = std::thread::spawn(move || {
            first_coordinator.resolve_before_refusal(&first_pool, first_probe.as_ref(), true)
        });
        probe.started.wait();
        let second_coordinator = Arc::clone(&coordinator);
        let second_pool = Arc::clone(&pool);
        let second_probe = Arc::clone(&probe);
        let second = std::thread::spawn(move || {
            second_coordinator.resolve_before_refusal(&second_pool, second_probe.as_ref(), true)
        });
        std::thread::sleep(Duration::from_millis(20));
        probe.release.wait();
        for result in [
            first.join().unwrap().unwrap(),
            second.join().unwrap().unwrap(),
        ] {
            assert!(matches!(result, ExternalLoginResolution::Available(_)));
        }
        assert_eq!(probe.calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn cloned_profile_rows_do_not_share_throttle_state() {
        let coordinator = SignedOutRecheckCoordinator::new();
        let calls = Arc::new(AtomicUsize::new(0));
        let probe = CountingProbe {
            calls: Arc::clone(&calls),
            signed_in: false,
        };
        for profile in ["default", "ops"] {
            let (pool, _) = signed_out_pool(profile, "same-row");
            let result = coordinator
                .resolve_before_refusal(&pool, &probe, true)
                .unwrap();
            assert!(matches!(result, ExternalLoginResolution::Unavailable(_)));
        }
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[derive(Debug)]
    struct FailedProbe;
    impl SignedOutProbe for FailedProbe {
        fn recheck(&self, _row: &ExternalLoginRow) -> Result<bool, String> {
            Err("probe failed without credential details".to_owned())
        }
    }

    #[test]
    fn changed_or_removed_row_is_not_revived_by_stale_probe() {
        let coordinator = SignedOutRecheckCoordinator::new();
        let (pool, key) = signed_out_pool("default", "main");
        let stale = pool.lock().unwrap().signed_out_rows().remove(0);
        pool.lock().unwrap().remove(&key);
        assert!(!pool.lock().unwrap().revive_if_unchanged(&stale));
        pool.upsert(key, ExternalLoginState::SignedOut);
        assert!(!pool.lock().unwrap().revive_if_unchanged(&stale));
        let result = coordinator
            .resolve_before_refusal(&pool, &FailedProbe, true)
            .unwrap();
        assert!(matches!(result, ExternalLoginResolution::Unavailable(_)));
    }

    #[test]
    fn removed_row_is_not_resurrected_by_signout_or_a_later_probe() {
        let coordinator = SignedOutRecheckCoordinator::new();
        let (pool, key) = signed_out_pool("default", "removed");
        assert!(pool.lock().unwrap().remove(&key).is_some());
        assert!(pool.lock().unwrap().mark_signed_out(&key).is_none());
        assert!(pool.lock().unwrap().is_empty());

        let calls = Arc::new(AtomicUsize::new(0));
        let probe = CountingProbe {
            calls: Arc::clone(&calls),
            signed_in: true,
        };
        assert!(!coordinator.revive_signed_back_in(&pool, &probe).unwrap());
        assert!(pool.lock().unwrap().is_empty());
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert!(matches!(
            coordinator
                .resolve_before_refusal(&pool, &probe, true)
                .unwrap(),
            ExternalLoginResolution::Unavailable(RecheckDisposition::NotRequested)
        ));
        assert!(pool.lock().unwrap().is_empty());
    }

    #[derive(Debug)]
    struct PanickingProbe;

    impl SignedOutProbe for PanickingProbe {
        fn recheck(&self, _row: &ExternalLoginRow) -> Result<bool, String> {
            panic!("simulated provider probe panic");
        }
    }

    #[test]
    fn panicking_background_probe_cleans_up_and_recovers_poisoned_flight() {
        let coordinator = Arc::new(SignedOutRecheckCoordinator::new());
        let (pool, _) = signed_out_pool("default", "panicking");
        let profile = ("default".to_owned(), "external-test".to_owned());
        coordinator
            .background_profiles
            .lock()
            .unwrap()
            .insert(profile.clone());

        let worker_coordinator = Arc::clone(&coordinator);
        let worker_pool = Arc::clone(&pool);
        let worker_probe: Arc<dyn SignedOutProbe> = Arc::new(PanickingProbe);
        let worker_profile = profile.clone();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            worker_coordinator.run_background_recheck(&worker_pool, &worker_probe, worker_profile);
        }));
        assert!(panicked.is_err());
        assert!(
            !coordinator
                .background_profiles
                .lock()
                .unwrap()
                .contains(&profile)
        );

        let calls = Arc::new(AtomicUsize::new(0));
        let recovered_probe = CountingProbe {
            calls: Arc::clone(&calls),
            signed_in: true,
        };
        assert!(
            coordinator
                .revive_signed_back_in(&pool, &recovered_probe)
                .unwrap()
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(matches!(
            coordinator.resolve_nonblocking(
                pool,
                Arc::new(CountingProbe {
                    calls,
                    signed_in: true,
                }),
                true,
            ),
            ExternalLoginResolution::Available(_)
        ));
    }

    #[test]
    fn oversized_errors_are_normalized_only_at_bounded_edges() {
        let padding = "x".repeat(3 * 1_048_576);
        let error = "(n_keep: 14558 >= n_ctx: 8192)";
        for message in [format!("{error}{padding}"), format!("{padding}{error}")] {
            assert_eq!(stated_context_window(&message), Some(8_192));
            assert!(is_context_overflow_message(&message));
        }
    }

    struct NonblockingProbe {
        entered: mpsc::Sender<()>,
        release: Mutex<mpsc::Receiver<()>>,
        calls: Arc<AtomicUsize>,
    }

    impl fmt::Debug for NonblockingProbe {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("NonblockingProbe(<redacted>)")
        }
    }

    impl SignedOutProbe for NonblockingProbe {
        fn recheck(&self, _row: &ExternalLoginRow) -> Result<bool, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let _ = self.entered.send(());
            let received = self
                .release
                .lock()
                .map_err(|_| "release unavailable".to_owned())?;
            received.recv().map_err(|_| "release closed".to_owned())?;
            Ok(true)
        }
    }

    #[test]
    fn nonblocking_lookup_refuses_first_then_serves_without_event_loop_wait() {
        let coordinator = Arc::new(SignedOutRecheckCoordinator::new());
        let (pool, _) = signed_out_pool("default", "main");
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let probe = Arc::new(NonblockingProbe {
            entered: entered_tx,
            release: Mutex::new(release_rx),
            calls: Arc::new(AtomicUsize::new(0)),
        });
        let first = coordinator.resolve_nonblocking(Arc::clone(&pool), probe.clone(), true);
        assert!(matches!(
            first,
            ExternalLoginResolution::Unavailable(RecheckDisposition::Scheduled)
        ));
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let second = coordinator.resolve_nonblocking(Arc::clone(&pool), probe.clone(), true);
        assert!(matches!(
            second,
            ExternalLoginResolution::Unavailable(RecheckDisposition::AlreadyRunning)
        ));
        release_tx.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let pool_is_ready = pool.lock().unwrap().first_signed_in().is_some();
            let worker_is_done = !coordinator
                .background_profiles
                .lock()
                .unwrap()
                .contains(&("default".to_owned(), "external-test".to_owned()));
            if pool_is_ready && worker_is_done {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "background recheck did not finish"
            );
            std::thread::yield_now();
        }
        let third = coordinator.resolve_nonblocking(pool, probe.clone(), true);
        assert!(matches!(third, ExternalLoginResolution::Available(_)));
        assert_eq!(probe.calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn recheck_debug_output_redacts_row_identity() {
        let key = CredentialRecheckKey::new("private-profile", "private-provider", "private-row");
        let rendered = format!("{key:?}");
        for secret in ["private-profile", "private-provider", "private-row"] {
            assert!(!rendered.contains(secret));
        }
    }

    #[test]
    fn llama_and_lmstudio_windows_are_read_from_server_limit_only() {
        for (message, expected) in [
            (
                "request (999999 tokens) exceeds the available context size (32768 tokens), try increasing it",
                32_768,
            ),
            (
                "input (999999 tokens) is larger than the max context size (65536 tokens). skipping",
                65_536,
            ),
            (
                "Your request is longer than the model's context length (131072 tokens)",
                131_072,
            ),
            (
                "the model is loaded with context length of only 65536 tokens",
                65_536,
            ),
            ("(n_keep: 14558 >= n_ctx: 8192)", 8_192),
            (
                "Cannot truncate prompt with n_keep (999999) >= n_ctx (7424)",
                7_424,
            ),
            (
                "Input length 999999 exceeds the maximum allowed input length of 65536 tokens.",
                65_536,
            ),
            (
                "requested input length 999999 exceeds maximum input length 65536",
                65_536,
            ),
            (
                "length of prompt_tokens (999999) must be less than max_seq_len (65536)",
                65_536,
            ),
            ("Range of input length should be [1, 65536]", 65_536),
            (
                "`inputs` must have less than 65536 tokens. Given: 999999",
                65_536,
            ),
        ] {
            assert_eq!(stated_context_window(message), Some(expected), "{message}");
            assert!(is_context_overflow_message(message), "{message}");
        }
    }

    #[test]
    fn request_size_character_caps_and_output_limits_are_not_windows() {
        for message in [
            "Your context length (90000 tokens) plus max_tokens (60000) exceeds what this model can hold",
            "The input exceeds maximum input length 100000 characters",
            "This request exceeds the limit of 100000 bytes; the context window is unaffected",
            "exceeded output token limit of 8192",
            "context length is 1000",
            "context length is 10000001",
        ] {
            assert_eq!(stated_context_window(message), None, "{message}");
        }
        assert!(is_context_overflow_message(
            "Cannot truncate prompt with n_keep (999999) >= n_ctx (65536)"
        ));
    }

    #[test]
    fn usable_windows_shrink_without_growth_and_cooldown_invariants_hold() {
        let now = Instant::now();
        let mut learner = CompactionWindowLearner::new(262_144);
        learner.set_elective_cooldown(now + Duration::from_secs(60));
        let learned = learner.learn(65_536).unwrap();
        assert_eq!(
            learned,
            LearnedWindow {
                window: 65_536,
                persist: Some(65_536)
            }
        );
        assert_eq!(learner.learn(8_192), None);
        assert_eq!(learner.learn(131_072), None);
        assert_eq!(learner.current_window(), 65_536);
        assert!(!learner.elective_compaction_allowed(now));
        assert!(learner.overflow_recovery_allowed(false));
        assert!(!learner.overflow_recovery_allowed(true));
        assert!(!learner.elective_compaction_allowed(now + Duration::from_secs(59)));
        assert!(learner.elective_compaction_allowed(now + Duration::from_secs(60)));
    }

    #[test]
    fn deliberately_pinned_small_window_adapts_but_is_never_persisted() {
        let mut learner = CompactionWindowLearner::new(32_768);
        assert_eq!(
            learner.learn(16_384),
            Some(LearnedWindow {
                window: 16_384,
                persist: None
            })
        );
        assert_eq!(learner.current_window(), 16_384);
        assert_eq!(
            CompactionWindowLearner::new(0).current_window(),
            MIN_STATED_CONTEXT_WINDOW
        );
        assert_eq!(
            CompactionWindowLearner::new(usize::MAX).current_window(),
            MAX_STATED_CONTEXT_WINDOW
        );
    }

    const CITE: &str = "\u{e200}cite\u{e202}turn0search1\u{e201}";
    const CITE_WITHOUT_SEPARATOR: &str = "\u{e200}citeturn0search0\u{e201}";
    const REF: &str = "\u{e002}REFab12\u{e003}";

    #[test]
    fn complete_answers_drop_only_whole_citations_and_their_preceding_space() {
        let text = format!(
            "Price is 89 EUR {CITE} today.\nSee the table{CITE_WITHOUT_SEPARATOR}.\n    {REF}indented\nglyph \u{e0a0} kept"
        );
        assert_eq!(
            strip_citation_markers(&text),
            "Price is 89 EUR today.\nSee the table.\n    indented\nglyph \u{e0a0} kept"
        );
        for unchanged in [
            "lone \u{e200} and \u{e201} plus \u{e202}",
            "not citations \u{e200}wrong\u{e202}id\u{e201}",
            "unterminated \u{e200}cite\u{e202}turn0search1",
            "icon \u{e002} kept",
        ] {
            assert_eq!(strip_citation_markers(unchanged), unchanged);
        }
    }

    #[test]
    fn every_split_of_a_citation_stream_matches_complete_text_scrubbing() {
        let text = format!("two {CITE} {CITE_WITHOUT_SEPARATOR} done\n{REF} end");
        for left in 0..=text.len() {
            if !text.is_char_boundary(left) {
                continue;
            }
            for right in left..=text.len() {
                if !text.is_char_boundary(right) {
                    continue;
                }
                let mut scrubber = CitationStreamScrubber::new();
                let mut streamed = scrubber.feed(text.get(..left).unwrap());
                streamed.push_str(&scrubber.feed(text.get(left..right).unwrap()));
                streamed.push_str(&scrubber.feed(text.get(right..).unwrap()));
                streamed.push_str(&scrubber.flush());
                assert_eq!(streamed, strip_citation_markers(&text), "{left} {right}");
            }
        }
    }

    #[test]
    fn whitespace_between_two_dropped_tokens_does_not_survive_streaming() {
        let text = format!("{CITE} {CITE}x");
        let mut scrubber = CitationStreamScrubber::new();
        let streamed =
            scrubber.feed(CITE) + &scrubber.feed(&format!(" {CITE}x")) + &scrubber.flush();
        assert_eq!(streamed, "x");
        assert_eq!(strip_citation_markers(&text), "x");
    }

    #[test]
    fn lone_private_use_glyphs_survive_every_single_character_delta() {
        let text = "icon \u{e200} and \u{e202}, tabs\t and spaces \u{e0a0}";
        let mut scrubber = CitationStreamScrubber::new();
        let mut streamed = String::new();
        for character in text.chars() {
            streamed.push_str(&scrubber.feed(&character.to_string()));
        }
        streamed.push_str(&scrubber.flush());
        assert_eq!(streamed, text);
        assert_eq!(strip_citation_markers(text), text);
    }

    #[test]
    fn commentary_and_answer_paths_share_the_same_cleaning_rule() {
        let answer = format!("Found it {CITE}.");
        let commentary = format!("Still working{CITE_WITHOUT_SEPARATOR}.");
        assert_eq!(strip_citation_markers(&answer), "Found it.");
        assert_eq!(strip_citation_markers(&commentary), "Still working.");
        let mut scrubber = CitationStreamScrubber::new();
        let split = commentary.len() / 2;
        let split = (0..=commentary.len())
            .find(|index| commentary.is_char_boundary(*index) && *index >= split)
            .unwrap();
        let streamed = scrubber.feed(commentary.get(..split).unwrap())
            + &scrubber.feed(commentary.get(split..).unwrap())
            + &scrubber.flush();
        assert_eq!(streamed, strip_citation_markers(&commentary));
    }
}
