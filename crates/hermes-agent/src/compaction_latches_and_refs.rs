//! Compaction latch persistence, guarded git references, and write-approval safety.
//!
//! This module ports four cohesive upstream fixes into pure, side-effect checked Rust:
//!
//! - In-place compaction commits flush memory without ending the session, so the rapid-refill
//!   watch and the ineffective-compaction breaker survive; a real session boundary wipes them.
//!   A provider-proven overflow spends the breaker's probation probe instead of being refused.
//! - Git-backed `@diff`, `@staged`, and `@git:N` references judge the paths printed with the raw
//!   patch record before attaching it, refusing credential files even when repository config
//!   respells patch headers or another process mutates the repository between git runs.
//! - Smart approval verdicts that arrive after the tool call was stopped are reported as
//!   cancelled rather than starting the command; approval cards keep their bounded job selection.
//! - Skill diff previews apply the same target validation that approval would apply before they
//!   read a file, and memory/skills write-approval switches follow their own slash-access keys.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};

use hermes_core::{DEFAULT_PROFILE, PROFILES_DIR_NAME, validate_profile_name};
use hermes_security::{OutboundSafetyPolicy, is_project_env_basename};
use serde_json::{Map, Value};

use crate::compaction::{
    GuardDecision, GuardSnapshot, INEFFECTIVE_BREAKER_STRIKES, RAPID_REFILL_REASON, is_tripped,
};

// ---------------------------------------------------------------------------
// Compaction latches and transcript-owned summary cache
// ---------------------------------------------------------------------------

/// Post-compaction headroom under this share of the threshold is marginal.
pub const MARGINAL_HEADROOM_FRACTION: (u32, u32) = (1, 10);
/// Crossing the threshold again within this many provider calls is a rapid refill.
pub const RAPID_REFILL_CALLS: u32 = 3;
/// Consecutive marginal rapid refills that pause elective compaction.
pub const RAPID_REFILL_STRIKES: u32 = 3;
/// One step this large (share of the threshold) is new input, not refill pressure.
pub const LARGE_INPUT_FRACTION: (u32, u32) = (1, 4);

fn below_fraction(value: usize, threshold: usize, fraction: (u32, u32)) -> bool {
    let lhs = u128::try_from(value).unwrap_or(u128::MAX);
    let rhs = u128::try_from(threshold).unwrap_or(u128::MAX);
    lhs.saturating_mul(u128::from(fraction.1)) < rhs.saturating_mul(u128::from(fraction.0))
}

fn at_least_fraction(value: usize, threshold: usize, fraction: (u32, u32)) -> bool {
    let lhs = u128::try_from(value).unwrap_or(u128::MAX);
    let rhs = u128::try_from(threshold).unwrap_or(u128::MAX);
    lhs.saturating_mul(u128::from(fraction.1)) >= rhs.saturating_mul(u128::from(fraction.0))
}

/// Per-session rapid-refill bookkeeping for elective compaction.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct RefillWatch {
    strikes: u32,
    tripped: bool,
    warned: bool,
    armed: bool,
    marginal: bool,
    large_step: bool,
    calls: u32,
    last_reading: usize,
    floor: usize,
    calls_at_trip: u32,
}

impl RefillWatch {
    /// Construct an unarmed watch.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear every counter, flag, and recorded reading.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Record the first real reading after a completed compaction.
    pub fn note_cleared(&mut self, tokens: usize, threshold: usize) {
        self.armed = true;
        self.calls = 0;
        self.last_reading = tokens;
        self.large_step = false;
        let headroom = threshold.saturating_sub(tokens);
        self.marginal =
            threshold > 0 && below_fraction(headroom, threshold, MARGINAL_HEADROOM_FRACTION);
        if self.marginal {
            self.floor = tokens;
        } else {
            self.strikes = 0;
            self.tripped = false;
            self.warned = false;
        }
    }

    /// Record a compaction that failed to clear the threshold.
    pub fn note_not_cleared(&mut self) {
        self.armed = false;
        if !self.tripped {
            self.strikes = 0;
        }
    }

    /// Record one more useful provider call since the last compaction.
    pub fn note_reading(&mut self, tokens: usize, threshold: usize) {
        if !self.armed {
            return;
        }
        let step = tokens.saturating_sub(self.last_reading);
        if threshold > 0 && at_least_fraction(step, threshold, LARGE_INPUT_FRACTION) {
            self.large_step = true;
        }
        self.calls = self.calls.saturating_add(1);
        self.last_reading = tokens;
    }

    /// Score a threshold crossing at `tokens` against the armed compaction.
    ///
    /// A crossing at or past the whole context `window` lifts the pause: the request can no
    /// longer be sent as is, and a provider that truncates silently never rejects it, so nothing
    /// else would start recovery. Pausing is only safe while the request still fits.
    pub fn note_over_threshold(&mut self, tokens: usize, threshold: usize, window: usize) {
        if self.tripped && window > 0 && tokens >= window {
            self.strikes = 0;
            self.tripped = false;
            self.warned = false;
        }
        if !self.armed {
            return;
        }
        self.armed = false;
        let step = tokens.saturating_sub(self.last_reading);
        if self.large_step
            || (threshold > 0 && at_least_fraction(step, threshold, LARGE_INPUT_FRACTION))
        {
            return;
        }
        if !self.marginal || self.calls > RAPID_REFILL_CALLS {
            self.strikes = 0;
            return;
        }
        self.strikes = self.strikes.saturating_add(1);
        if self.strikes >= RAPID_REFILL_STRIKES && !self.tripped {
            self.tripped = true;
            self.calls_at_trip = self.calls;
        }
    }

    /// Return whether elective compaction is paused by this watch.
    #[must_use]
    pub const fn is_tripped(&self) -> bool {
        self.tripped
    }

    /// Return the current streak of consecutive marginal rapid refills.
    #[must_use]
    pub const fn strikes(&self) -> u32 {
        self.strikes
    }

    /// Take the one-time warning once per trip.
    pub fn take_warning(&mut self, threshold: usize) -> Option<String> {
        if self.warned {
            return None;
        }
        self.warned = true;
        Some(self.warning(threshold))
    }

    /// Format the rapid-refill warning without naming a provider, model, or agent.
    #[must_use]
    pub fn warning(&self, threshold: usize) -> String {
        format!(
            "Automatic summaries keep refilling: the last {} each left ~{} of {} tokens in use, \
             and context crossed the threshold again within {} call(s). Pausing automatic \
             summaries; overflow recovery still runs.",
            RAPID_REFILL_STRIKES, self.floor, threshold, self.calls_at_trip
        )
    }
}

/// Highest-priority active block reason, or `None` when no latch blocks.
///
/// A provider-proven overflow (`ignore_cooldown = true`) bypasses cooldown, rapid refill, and
/// the ineffective breaker, because it takes the breaker's probation probe instead. Structural
/// backoff still blocks every pass.
#[must_use]
pub fn block_reason(
    snapshot: &GuardSnapshot,
    now_monotonic: f64,
    ignore_cooldown: bool,
) -> Option<String> {
    if !ignore_cooldown
        && let Some((reason, _)) = timed_block(
            "cooldown",
            snapshot.summary_failure_cooldown_until,
            now_monotonic,
        )
    {
        return Some(reason);
    }
    if let Some((reason, _)) = timed_block(
        "structural_backoff",
        snapshot.structural_no_op_backoff_until,
        now_monotonic,
    ) {
        return Some(reason);
    }
    if is_tripped(snapshot.ineffective_count) && !ignore_cooldown {
        return Some("ineffective".to_owned());
    }
    (snapshot.refill_tripped && !ignore_cooldown).then(|| RAPID_REFILL_REASON.to_owned())
}

/// Evaluate all guard latches with explicit monotonic and wall clocks.
///
/// A provider-proven overflow spends the tripped breaker's probation probe immediately: one
/// strike is dropped and the recovery deadline is disarmed, so a probe that again proves
/// ineffective re-trips the breaker for elective passes.
#[must_use]
pub fn evaluate_local(
    snapshot: &GuardSnapshot,
    now_monotonic: f64,
    now_wall: f64,
    ignore_cooldown: bool,
) -> GuardDecision {
    if !ignore_cooldown
        && let Some((reason, remaining)) = timed_block(
            "cooldown",
            snapshot.summary_failure_cooldown_until,
            now_monotonic,
        )
    {
        return block_decision(reason, remaining);
    }
    if let Some((reason, remaining)) = timed_block(
        "structural_backoff",
        snapshot.structural_no_op_backoff_until,
        now_monotonic,
    ) {
        return block_decision(reason, remaining);
    }

    if is_tripped(snapshot.ineffective_count) {
        if ignore_cooldown {
            return GuardDecision {
                allow: true,
                reason: None,
                remaining_seconds: 0.0,
                probe_released: true,
                new_recovery_deadline: Some(0.0),
                new_ineffective_count: Some(INEFFECTIVE_BREAKER_STRIKES - 1),
            };
        }
        let deadline = snapshot.anti_thrash_recovery_deadline;
        let window = snapshot.anti_thrash_recovery_seconds;
        if deadline <= 0.0 || deadline - now_wall > window {
            let armed = now_wall + window;
            let mut decision =
                block_decision("ineffective".to_owned(), (armed - now_wall).max(0.0));
            decision.new_recovery_deadline = Some(armed);
            return decision;
        }
        if now_wall >= deadline {
            return GuardDecision {
                allow: true,
                reason: None,
                remaining_seconds: 0.0,
                probe_released: true,
                new_recovery_deadline: Some(0.0),
                new_ineffective_count: Some(INEFFECTIVE_BREAKER_STRIKES - 1),
            };
        }
        return block_decision("ineffective".to_owned(), (deadline - now_wall).max(0.0));
    }

    let disarm = (snapshot.anti_thrash_recovery_deadline != 0.0).then_some(0.0);
    if snapshot.refill_tripped && !ignore_cooldown {
        let mut decision = block_decision(RAPID_REFILL_REASON.to_owned(), 0.0);
        decision.new_recovery_deadline = disarm;
        return decision;
    }
    let mut decision = allow_decision();
    decision.new_recovery_deadline = disarm;
    decision
}

fn timed_block(label: &str, until: f64, now_monotonic: f64) -> Option<(String, f64)> {
    let remaining = until - now_monotonic;
    (remaining > 0.0).then(|| (format!("{label}:{remaining:.0}"), remaining))
}

fn allow_decision() -> GuardDecision {
    GuardDecision {
        allow: true,
        reason: None,
        remaining_seconds: 0.0,
        probe_released: false,
        new_recovery_deadline: None,
        new_ineffective_count: None,
    }
}

fn block_decision(reason: String, remaining_seconds: f64) -> GuardDecision {
    GuardDecision {
        allow: false,
        reason: Some(reason),
        remaining_seconds,
        probe_released: false,
        new_recovery_deadline: None,
        new_ineffective_count: None,
    }
}

/// Whether this turn's compression-attempt budget admits another pass.
///
/// Elective and overflow passes share the full configured cap; nothing reserves a trailing
/// attempt away from a silently truncating provider.
#[must_use]
pub const fn compression_attempt_allowed(attempts: usize, cap: usize) -> bool {
    attempts < cap
}

/// Apply one guard evaluation to a durable snapshot, returning the decision.
pub fn apply_guard_decision(snapshot: &mut GuardSnapshot, decision: &GuardDecision) {
    if let Some(deadline) = decision.new_recovery_deadline {
        snapshot.anti_thrash_recovery_deadline = deadline;
    }
    if let Some(count) = decision.new_ineffective_count {
        snapshot.ineffective_count = count;
    }
}

/// Durable latch owner whose state survives in-place commits and clears at session boundaries.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CompactionLatchOwner {
    /// Rapid-refill watch for elective compaction.
    pub refill_watch: RefillWatch,
    /// Guard latches shared with the checker.
    pub guard: GuardSnapshot,
}

impl CompactionLatchOwner {
    /// Construct an owner with fresh latches.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Flush memory for an in-place commit without touching the latches.
    pub const fn flush_memory_session(&mut self) {}

    /// End the session at a real boundary, wiping every latch.
    pub fn commit_memory_session(&mut self) {
        self.refill_watch.reset();
        self.guard = GuardSnapshot::default();
    }

    /// Evaluate the guard for a trigger and apply any latch mutations.
    ///
    /// `trigger` uses the stable compaction vocabulary; `"overflow"` bypasses cooldown and the
    /// breaker while still honouring structural backoff.
    pub fn evaluate_guard(
        &mut self,
        trigger: &str,
        now_monotonic: f64,
        now_wall: f64,
    ) -> GuardDecision {
        let ignore_cooldown = trigger.trim().eq_ignore_ascii_case("overflow");
        let decision = evaluate_local(&self.guard, now_monotonic, now_wall, ignore_cooldown);
        apply_guard_decision(&mut self.guard, &decision);
        decision
    }
}

/// Cached previous summary and its human-turn provenance.
///
/// The transcript owns the newest handoff; a compressor must drop this cache after an in-place
/// commit so another writer's newer summary is re-read instead of a stale copy winning.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct TranscriptSummaryCache {
    /// Cached previous summary text.
    pub previous_summary: Option<String>,
    /// Whether the cached summary carried a real human user turn.
    pub summary_has_user_turn: Option<bool>,
    /// Last summary error text.
    pub last_summary_error: Option<String>,
    /// Last auxiliary model failure error text.
    pub last_aux_model_failure_error: Option<String>,
    /// Last auxiliary model failure model identifier.
    pub last_aux_model_failure_model: Option<String>,
}

fn redacted_optional_text(value: Option<&str>) -> Option<String> {
    value.map(|text| format!("<redacted {} bytes>", text.len()))
}

impl std::fmt::Debug for TranscriptSummaryCache {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TranscriptSummaryCache")
            .field(
                "previous_summary",
                &redacted_optional_text(self.previous_summary.as_deref()),
            )
            .field("summary_has_user_turn", &self.summary_has_user_turn)
            .field(
                "last_summary_error",
                &redacted_optional_text(self.last_summary_error.as_deref()),
            )
            .field(
                "last_aux_model_failure_error",
                &redacted_optional_text(self.last_aux_model_failure_error.as_deref()),
            )
            .field(
                "last_aux_model_failure_model",
                &self.last_aux_model_failure_model,
            )
            .finish()
    }
}

impl TranscriptSummaryCache {
    /// Drop the cached summary and its user-turn provenance.
    pub fn forget_transcript_summary(&mut self) {
        self.previous_summary = None;
        self.summary_has_user_turn = None;
    }

    /// Shared per-session reset for `/new`, `/reset`, and session end.
    pub fn reset_session_compaction_state(&mut self) {
        self.forget_transcript_summary();
        self.last_summary_error = None;
        self.last_aux_model_failure_error = None;
        self.last_aux_model_failure_model = None;
    }
}

// ---------------------------------------------------------------------------
// Git reference read deny-list
// ---------------------------------------------------------------------------

/// Per-git-run pathspec character budget: half of a Windows command line.
pub const MAX_PATHSPEC_CHARS: usize = 15_000;
/// Per-command stdout/stderr ceiling used by the quiet git helper.
pub const MAX_QUIET_OUTPUT_BYTES: usize = 4 * 1024 * 1024;
/// Return code reported for output capped by the quiet helper.
pub const OUTPUT_CAP_EXCEEDED_RETURNCODE: i32 = 137;

const SENSITIVE_HOME_FILES: [&str; 12] = [
    ".ssh/authorized_keys",
    ".ssh/id_rsa",
    ".ssh/id_ed25519",
    ".ssh/config",
    ".bashrc",
    ".zshrc",
    ".profile",
    ".bash_profile",
    ".zprofile",
    ".netrc",
    ".pgpass",
    ".npmrc",
];
const SENSITIVE_HOME_FILES_TAIL: [&str; 1] = [".pypirc"];
const HOME_CREDENTIAL_DIRS: [&str; 9] = [
    ".ssh",
    ".aws",
    ".gnupg",
    ".kube",
    ".docker",
    ".azure",
    concat!(".", "co", "dex"),
    ".config/gh",
    ".config/gcloud",
];
const SENSITIVE_HERMES_DIRS: [&str; 1] = ["skills/.hub"];

fn deny_key(path: &Path) -> String {
    let text = path.to_string_lossy().into_owned();
    #[cfg(any(target_os = "macos", windows))]
    {
        text.to_lowercase()
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        text
    }
}

/// Whether `resolved` equals `base` or lies below it, compared as a deny-list path.
#[must_use]
pub fn deny_path_under(resolved: &Path, base: &Path) -> bool {
    let target = deny_key(resolved);
    let root = deny_key(base);
    let root = root.trim_end_matches(std::path::MAIN_SEPARATOR);
    let prefix = format!("{root}{}", std::path::MAIN_SEPARATOR);
    target == root || target.starts_with(prefix.as_str())
}

/// Policy that refuses sensitive credential and internal Hermes paths from context references.
#[derive(Debug, Clone)]
pub struct ReferenceDenyPolicy {
    home: PathBuf,
    hermes_home: PathBuf,
    hermes_root: PathBuf,
    outbound: OutboundSafetyPolicy,
}

impl ReferenceDenyPolicy {
    /// Build a policy from the operator home and the active Hermes home.
    #[must_use]
    pub fn new(home: impl Into<PathBuf>, hermes_home: impl Into<PathBuf>) -> Self {
        let home = home.into();
        let hermes_home = hermes_home.into();
        let hermes_root = hermes_home
            .parent()
            .filter(|parent| {
                parent
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name == PROFILES_DIR_NAME)
            })
            .and_then(Path::parent)
            .map_or_else(|| hermes_home.clone(), Path::to_path_buf);
        let outbound =
            OutboundSafetyPolicy::new([home.clone()], [hermes_home.clone(), hermes_root.clone()]);
        Self {
            home,
            hermes_home,
            hermes_root,
            outbound,
        }
    }

    /// Replace the Hermes root used to anchor credential checks.
    #[must_use]
    pub fn with_root(mut self, hermes_root: impl Into<PathBuf>) -> Self {
        self.hermes_root = hermes_root.into();
        self.outbound = OutboundSafetyPolicy::new(
            [self.home.clone()],
            [self.hermes_home.clone(), self.hermes_root.clone()],
        );
        self
    }

    /// The configured operator home.
    #[must_use]
    pub fn home(&self) -> &Path {
        &self.home
    }

    /// The configured active Hermes home.
    #[must_use]
    pub fn hermes_home(&self) -> &Path {
        &self.hermes_home
    }

    /// Refuse credential or internal paths, failing closed when verification cannot complete.
    pub fn ensure_path_allowed(&self, path: &Path) -> Result<(), String> {
        let blocked_exact = home_blocked_exact(&self.home, &self.hermes_home);
        if blocked_exact
            .iter()
            .any(|blocked| deny_key(path) == deny_key(blocked))
        {
            return Err("path is a sensitive credential file and cannot be attached".to_owned());
        }
        let blocked_dirs = home_blocked_dirs(&self.home, &self.hermes_home);
        if blocked_dirs
            .iter()
            .any(|blocked| deny_path_under(path, blocked))
        {
            return Err(
                "path is a sensitive credential or internal Hermes path and cannot be attached"
                    .to_owned(),
            );
        }
        self.outbound.check_read_path(path).map_err(|_| {
            "path is a sensitive credential or internal Hermes path and cannot be attached"
                .to_owned()
        })?;
        Ok(())
    }

    /// Refuse a path in another profile's home when `own_home` confines the turn.
    pub fn ensure_own_profile_allowed(&self, path: &Path, own_home: &Path) -> Result<(), String> {
        let resolved_path = resolve_path_through_existing_ancestor(path);
        let resolved_own_home = resolve_path_through_existing_ancestor(own_home);
        let others = other_profile_homes(&self.hermes_root, &resolved_own_home);
        if others
            .iter()
            .any(|home| deny_path_under(&resolved_path, home))
            && !deny_path_under(&resolved_path, &resolved_own_home)
        {
            return Err("path belongs to another Hermes profile and cannot be attached".to_owned());
        }
        Ok(())
    }

    /// Judge and strip the raw records from a git patch before attaching it.
    pub fn allowed_git_patch<F>(
        &self,
        output: &str,
        cwd: &Path,
        work_tree: &str,
        relative: bool,
        args: &[String],
        run: F,
    ) -> Result<String, String>
    where
        F: FnMut(&[String]) -> GitRunOutput,
    {
        allowed_git_patch_with(
            output,
            cwd,
            work_tree,
            relative,
            args,
            run,
            |target, name| {
                is_project_env_basename(name) || self.ensure_path_allowed(target).is_err()
            },
        )
    }
}

fn expand_tilde_path(path: &Path, home: &Path) -> PathBuf {
    let text = path.to_string_lossy();
    if text == "~" {
        return home.to_path_buf();
    }
    if let Some(rest) = text.strip_prefix("~/").or_else(|| text.strip_prefix("~\\")) {
        return home.join(rest);
    }
    path.to_path_buf()
}

fn home_blocked_exact(home: &Path, hermes_home: &Path) -> Vec<PathBuf> {
    let mut blocked: Vec<PathBuf> = SENSITIVE_HOME_FILES
        .iter()
        .chain(SENSITIVE_HOME_FILES_TAIL.iter())
        .map(|relative| expand_tilde_path(&home.join(*relative), home))
        .collect();
    blocked.push(hermes_home.join(".env"));
    blocked
}

fn home_blocked_dirs(home: &Path, hermes_home: &Path) -> Vec<PathBuf> {
    let mut blocked: Vec<PathBuf> = HOME_CREDENTIAL_DIRS
        .iter()
        .map(|relative| home.join(relative))
        .collect();
    blocked.extend(
        SENSITIVE_HERMES_DIRS
            .iter()
            .map(|relative| hermes_home.join(relative)),
    );
    blocked
}

fn normalize_lexical_path_components(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    normalized.push("..");
                }
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

fn resolve_path_through_existing_ancestor(path: &Path) -> PathBuf {
    if let Ok(resolved) = std::fs::canonicalize(path) {
        return resolved;
    }
    let mut suffix: Vec<std::ffi::OsString> = Vec::new();
    let mut ancestor = path.to_path_buf();
    loop {
        if let Ok(resolved) = std::fs::canonicalize(&ancestor) {
            let mut combined = resolved;
            for component in suffix.iter().rev() {
                combined.push(component);
            }
            return normalize_lexical_path_components(&combined);
        }
        match ancestor.file_name() {
            Some(name) => {
                suffix.push(name.to_os_string());
                if !ancestor.pop() {
                    break;
                }
            }
            None => {
                if !ancestor.pop() {
                    break;
                }
            }
        }
    }
    normalize_lexical_path_components(path)
}

fn other_profile_homes(root: &Path, own_home: &Path) -> Vec<PathBuf> {
    let profiles = root.join(PROFILES_DIR_NAME);
    let mut homes = vec![resolve_path_through_existing_ancestor(root)];
    if let Ok(entries) = std::fs::read_dir(&profiles) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let resolved = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            if resolved != own_home {
                homes.push(resolved);
            }
        }
    }
    homes
}

/// One raw `git --raw -z` record found in patch output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitRawRecord {
    /// Byte offset of the record start.
    pub start: usize,
    /// Byte offset just past the record.
    pub end: usize,
    /// Whether this record describes a merge-conflicted path.
    pub conflicted: bool,
    /// Paths named by the record (old and new for rename/copy, otherwise the new path).
    pub paths: Vec<String>,
}

/// Captured result of one git invocation.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct GitRunOutput {
    /// Process exit status.
    pub returncode: i32,
    /// Captured standard output.
    pub stdout: String,
    /// Captured standard error.
    pub stderr: String,
}

impl std::fmt::Debug for GitRunOutput {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GitRunOutput")
            .field("returncode", &self.returncode)
            .field("stdout", &format!("<redacted {} bytes>", self.stdout.len()))
            .field("stderr", &format!("<redacted {} bytes>", self.stderr.len()))
            .finish()
    }
}

fn is_octal(byte: u8) -> bool {
    matches!(byte, b'0'..=b'7')
}

fn is_hex_lower(byte: u8) -> bool {
    byte.is_ascii_digit() || matches!(byte, b'a'..=b'f')
}

#[allow(clippy::too_many_lines)]
fn parse_git_raw_record_at(bytes: &[u8], start: usize) -> Option<GitRawRecord> {
    if bytes.get(start) != Some(&b':') {
        return None;
    }
    let mut colon_end = start + 1;
    let conflicted = bytes.get(colon_end) == Some(&b':');
    if conflicted {
        colon_end += 1;
    }
    let first_mode_start = colon_end;
    if first_mode_start + 6 > bytes.len()
        || !bytes[first_mode_start..first_mode_start + 6]
            .iter()
            .all(|byte| is_octal(*byte))
    {
        return None;
    }

    for mode_count in (1..=2).rev() {
        let mut cursor = first_mode_start + 6;
        let mut modes_ok = true;
        for _ in 1..mode_count {
            if bytes.get(cursor) != Some(&b' ') {
                modes_ok = false;
                break;
            }
            let token_start = cursor + 1;
            let token_end = token_start + 6;
            if token_end > bytes.len()
                || !bytes[token_start..token_end]
                    .iter()
                    .all(|byte| is_octal(*byte))
            {
                modes_ok = false;
                break;
            }
            cursor = token_end;
        }
        if !modes_ok {
            continue;
        }
        for hash_count in (2..=3).rev() {
            let mut hash_cursor = cursor;
            let mut hashes_ok = true;
            for _ in 0..hash_count {
                if bytes.get(hash_cursor) != Some(&b' ') {
                    hashes_ok = false;
                    break;
                }
                let token_start = hash_cursor + 1;
                let mut token_end = token_start;
                if bytes.get(token_end).is_none_or(|byte| !is_hex_lower(*byte)) {
                    hashes_ok = false;
                    break;
                }
                while bytes.get(token_end).is_some_and(|byte| is_hex_lower(*byte)) {
                    token_end += 1;
                }
                while bytes.get(token_end) == Some(&b'.') {
                    token_end += 1;
                }
                hash_cursor = token_end;
            }
            if !hashes_ok {
                continue;
            }
            if bytes.get(hash_cursor) != Some(&b' ') {
                continue;
            }
            let status_start = hash_cursor + 1;
            let Some(first_status) = bytes.get(status_start).copied() else {
                continue;
            };
            if matches!(first_status, b'R' | b'C') {
                let mut cursor = status_start + 1;
                let digits_start = cursor;
                while bytes.get(cursor).is_some_and(u8::is_ascii_digit) {
                    cursor += 1;
                }
                if cursor == digits_start || bytes.get(cursor) != Some(&0) {
                    continue;
                }
                cursor += 1;
                let old_start = cursor;
                let Some(old_end) = bytes[old_start..].iter().position(|byte| *byte == 0) else {
                    continue;
                };
                if old_end == 0 {
                    continue;
                }
                let old_end = old_start + old_end;
                let new_start = old_end + 1;
                let Some(new_end_rel) = bytes[new_start..].iter().position(|byte| *byte == 0)
                else {
                    continue;
                };
                if new_end_rel == 0 {
                    continue;
                }
                let new_end = new_start + new_end_rel;
                let old = std::str::from_utf8(&bytes[old_start..old_end]).ok()?;
                let new = std::str::from_utf8(&bytes[new_start..new_end]).ok()?;
                return Some(GitRawRecord {
                    start,
                    end: new_end + 1,
                    conflicted,
                    paths: vec![old.to_owned(), new.to_owned()],
                });
            }
            if !first_status.is_ascii_uppercase() {
                continue;
            }
            let mut cursor = status_start;
            while bytes.get(cursor).is_some_and(u8::is_ascii_uppercase) {
                cursor += 1;
            }
            while bytes.get(cursor).is_some_and(u8::is_ascii_digit) {
                cursor += 1;
            }
            if bytes.get(cursor) != Some(&0) {
                continue;
            }
            let path_start = cursor + 1;
            let Some(path_end_rel) = bytes[path_start..].iter().position(|byte| *byte == 0) else {
                continue;
            };
            if path_end_rel == 0 {
                continue;
            }
            let path_end = path_start + path_end_rel;
            let path = std::str::from_utf8(&bytes[path_start..path_end]).ok()?;
            return Some(GitRawRecord {
                start,
                end: path_end + 1,
                conflicted,
                paths: vec![path.to_owned()],
            });
        }
    }
    None
}

/// Find every raw record starting at any byte offset, mimicking a lookahead match.
#[must_use]
pub fn find_git_raw_records(output: &str) -> Vec<GitRawRecord> {
    let bytes = output.as_bytes();
    let mut records = Vec::new();
    for start in 0..bytes.len() {
        if let Some(record) = parse_git_raw_record_at(bytes, start) {
            records.push(record);
        }
    }
    records
}

fn find_first_record_at(bytes: &[u8], start: usize) -> Option<GitRawRecord> {
    parse_git_raw_record_at(bytes, start)
}

fn has_malformed_git_raw_record(output: &str) -> bool {
    let bytes = output.as_bytes();
    for index in 0..bytes.len() {
        if bytes[index] != b':' {
            continue;
        }
        if index > 0 && !matches!(bytes[index - 1], b'\n' | b'\r' | 0) {
            continue;
        }
        let mode_start = if bytes.get(index + 1) == Some(&b':') {
            index + 2
        } else {
            index + 1
        };
        if mode_start + 6 > bytes.len()
            || !bytes[mode_start..mode_start + 6]
                .iter()
                .all(|byte| is_octal(*byte))
        {
            continue;
        }
        if parse_git_raw_record_at(bytes, index).is_none() {
            return true;
        }
    }
    false
}

fn consume_record_sequence(bytes: &[u8], start: usize) -> Option<usize> {
    let first = find_first_record_at(bytes, start)?;
    let mut end = first.end;
    while let Some(next) = find_first_record_at(bytes, end) {
        end = next.end;
    }
    if bytes.get(end) == Some(&0) {
        end += 1;
    }
    Some(end)
}

fn strip_records(output: &str, is_log: bool) -> String {
    let bytes = output.as_bytes();
    if !is_log {
        for start in 0..bytes.len() {
            if let Some(end) = consume_record_sequence(bytes, start) {
                return format!("{}{}", &output[..start], &output[end..]);
            }
        }
        return output.to_owned();
    }
    let mut kept = String::with_capacity(output.len());
    let mut index = 0;
    while index < bytes.len() {
        if let Some(end) = consume_record_sequence(bytes, index) {
            index = end;
            continue;
        }
        let Some(character) = output[index..].chars().next() else {
            break;
        };
        if character == '\0' {
            kept.push('\n');
        } else {
            kept.push(character);
        }
        index += character.len_utf8();
    }
    kept
}

/// Split conflicted paths into pathspec batches that stay under the command-line budget.
#[must_use]
pub fn conflict_pathspecs(names: &[String], max_chars: usize) -> Vec<Vec<String>> {
    let mut batches = Vec::new();
    let mut batch: Vec<String> = Vec::new();
    let mut size = 0_usize;
    for name in names {
        let mut below = String::with_capacity(name.len() + 8);
        for character in name.chars() {
            if matches!(character, '*' | '?' | '[' | '\\') {
                below.push('\\');
            }
            below.push(character);
        }
        below.push_str("/**");
        let pair = [
            format!(":(top,literal){name}"),
            format!(":(top,exclude,glob){below}"),
        ];
        let length: usize = pair.iter().map(|spec| spec.len() + 3).sum();
        if !batch.is_empty() && size + length > max_chars {
            batches.push(std::mem::take(&mut batch));
            size = 0;
        }
        batch.extend(pair);
        size += length;
    }
    if !batch.is_empty() {
        batches.push(batch);
    }
    batches
}

fn parse_git_quoted_token(input: &str) -> Option<(String, String)> {
    let rest = input.strip_prefix('"')?;
    let mut value = String::new();
    let mut escaped = false;
    for (offset, character) in rest.char_indices() {
        if escaped {
            match character {
                'n' => value.push('\n'),
                'r' => value.push('\r'),
                't' => value.push('\t'),
                '"' => value.push('"'),
                '\\' => value.push('\\'),
                other => value.push(other),
            }
            escaped = false;
            continue;
        }
        match character {
            '\\' => escaped = true,
            '"' => {
                let consumed = 1 + offset + character.len_utf8();
                return Some((value, input[consumed..].to_owned()));
            }
            other => value.push(other),
        }
    }
    None
}

fn parse_git_plain_token(input: &str) -> Option<(String, String)> {
    let input = input.trim_start();
    if input.is_empty() {
        return None;
    }
    if input.starts_with('"') {
        return parse_git_quoted_token(input);
    }
    let end = input.find(char::is_whitespace).unwrap_or(input.len());
    Some((input[..end].to_owned(), input[end..].to_owned()))
}

fn strip_git_header_prefix(path: &str, prefix: &str) -> Option<String> {
    let stripped = path.strip_prefix(prefix)?;
    (!stripped.is_empty()).then(|| stripped.to_owned())
}

fn parse_diff_header_paths(line: &str) -> Option<Vec<String>> {
    let line = line.trim_end_matches('\r');
    if let Some(rest) = line.strip_prefix("diff --git ") {
        let rest = rest.trim();
        if rest.is_empty() {
            return None;
        }
        if rest.starts_with('"') {
            let (old, remainder) = parse_git_plain_token(rest)?;
            let (new, remainder) = parse_git_plain_token(&remainder)?;
            if !remainder.trim().is_empty() {
                return None;
            }
            let old = strip_git_header_prefix(&old, "a/")?;
            let new = strip_git_header_prefix(&new, "b/")?;
            return Some(vec![old, new]);
        }
        if let Some(separator) = rest.rfind(" b/") {
            let old = strip_git_header_prefix(&rest[..separator], "a/")?;
            let new = strip_git_header_prefix(&rest[separator + 1..], "b/")?;
            return Some(vec![old, new]);
        }
        let (old, remainder) = parse_git_plain_token(rest)?;
        let (new, remainder) = parse_git_plain_token(&remainder)?;
        if !remainder.trim().is_empty() {
            return None;
        }
        let old = strip_git_header_prefix(&old, "a/")?;
        let new = strip_git_header_prefix(&new, "b/")?;
        return Some(vec![old, new]);
    }
    if let Some(rest) = line
        .strip_prefix("diff --cc ")
        .or_else(|| line.strip_prefix("diff --combined "))
    {
        let rest = rest.trim();
        if rest.is_empty() {
            return None;
        }
        if rest.starts_with('"') {
            let (path, remainder) = parse_git_plain_token(rest)?;
            if !remainder.trim().is_empty() {
                return None;
            }
            return Some(vec![path]);
        }
        return Some(vec![rest.to_owned()]);
    }
    None
}

fn parse_diff_headers(output: &str) -> Result<Vec<Vec<String>>, String> {
    let mut headers = Vec::new();
    for line in output.split(['\n', '\0']) {
        let line = line.trim_end_matches('\r');
        if line.starts_with("diff --") {
            let Some(paths) = parse_diff_header_paths(line) else {
                return Err("the paths of the git patch could not be read".to_owned());
            };
            headers.push(paths);
        }
    }
    Ok(headers)
}

/// Judge and strip the raw records from a git patch with explicit path refusal and runner.
///
/// `path_refused` receives the target path and the raw record name, returning true when the
/// path must not be attached.
pub fn allowed_git_patch_with<F, V>(
    output: &str,
    cwd: &Path,
    work_tree: &str,
    relative: bool,
    args: &[String],
    mut run: F,
    mut path_refused: V,
) -> Result<String, String>
where
    F: FnMut(&[String]) -> GitRunOutput,
    V: FnMut(&Path, &str) -> bool,
{
    let is_log = args.iter().any(|arg| arg == "log");
    let records = find_git_raw_records(output);
    let diff_headers = parse_diff_headers(output)?;
    let mut patch = strip_records(output, is_log);
    let patch_headers = parse_diff_headers(&patch)?;
    let (inside, toplevel) = work_tree
        .split_once('\n')
        .map_or((work_tree, ""), |(inside, rest)| (inside, rest));
    let toplevel = toplevel.trim_end_matches('\n');
    let work_tree_valid = !(toplevel.is_empty() && inside != "false");
    let top = if toplevel.is_empty() {
        cwd.to_path_buf()
    } else {
        cwd.join(toplevel)
    };
    let root = if relative { cwd } else { top.as_path() };

    let mut conflicted: BTreeSet<String> = BTreeSet::new();
    let mut listed: BTreeSet<(PathBuf, String)> = BTreeSet::new();
    for record in &records {
        if record.conflicted {
            for name in &record.paths {
                conflicted.insert(name.clone());
            }
        }
        for name in &record.paths {
            listed.insert((root.to_path_buf(), name.clone()));
        }
    }
    for header_paths in &diff_headers {
        for name in header_paths {
            listed.insert((root.to_path_buf(), name.clone()));
        }
    }
    for name in &conflicted {
        listed.insert((top.clone(), name.clone()));
    }

    for (base, name) in &listed {
        let last = name.rsplit('/').next().unwrap_or(name);
        if is_project_env_basename(last) || path_refused(&base.join(name.as_str()), name) {
            return Err(format!(
                "git patch touches a sensitive credential path ({name}) and cannot be attached"
            ));
        }
    }
    if !patch.trim().is_empty() && patch_headers.is_empty() {
        return Err("the paths of the git patch could not be read".to_owned());
    }
    if patch_headers
        .iter()
        .any(|header| !diff_headers.contains(header))
    {
        return Err("the paths of the git patch could not be read".to_owned());
    }
    if has_malformed_git_raw_record(output) {
        return Err("the paths of the git patch could not be read".to_owned());
    }
    if records.is_empty() && !diff_headers.is_empty() {
        return Err("the paths of the git patch could not be read".to_owned());
    }
    let mut used_records = vec![false; records.len()];
    for header_paths in &diff_headers {
        let unique_paths: BTreeSet<&str> = header_paths.iter().map(String::as_str).collect();
        let matched = records.iter().enumerate().position(|(index, record)| {
            !used_records[index]
                && unique_paths
                    .iter()
                    .all(|path| record.paths.iter().any(|record_path| record_path == *path))
        });
        let Some(matched) = matched else {
            return Err("the paths of the git patch could not be read".to_owned());
        };
        used_records[matched] = true;
    }
    if !work_tree_valid {
        return Err("the work tree root of the git patch could not be read".to_owned());
    }

    let mut conflict_patch = String::new();
    let names: Vec<String> = conflicted.into_iter().collect();
    for pathspecs in conflict_pathspecs(&names, MAX_PATHSPEC_CHARS) {
        let mut command: Vec<String> = args.to_vec();
        command.push("--diff-filter=U".to_owned());
        command.push("--".to_owned());
        command.extend(pathspecs);
        let conflicts = run(&command);
        if conflicts.returncode != 0 {
            let message = conflicts.stderr.trim();
            return Err(if message.is_empty() {
                "git command failed".to_owned()
            } else {
                message.to_owned()
            });
        }
        conflict_patch.push_str(&conflicts.stdout);
        if conflict_patch.len().saturating_add(patch.len()) > MAX_QUIET_OUTPUT_BYTES {
            return Err("git command failed".to_owned());
        }
    }
    patch = format!("{conflict_patch}{patch}");
    Ok(patch)
}

/// Git-backed reference kinds and their bounded git arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GitReferenceKind {
    /// `@diff`: working tree changes.
    Diff,
    /// `@staged`: index changes.
    Staged,
    /// `@git:N`: last N commits with patches, capped to 1..=10.
    CommitHistory {
        /// Requested depth after clamping.
        commits: usize,
    },
}

impl GitReferenceKind {
    /// Parse `@diff`, `@staged`, or `@git:<N>` into a bounded kind.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        let raw = raw.trim().trim_start_matches('@');
        match raw {
            "diff" => Some(Self::Diff),
            "staged" => Some(Self::Staged),
            other => {
                let digits = other.strip_prefix("git:")?.trim();
                let requested = digits.parse::<usize>().unwrap_or(1);
                Some(Self::CommitHistory {
                    commits: requested.clamp(1, 10),
                })
            }
        }
    }

    /// Git arguments for this reference kind.
    #[must_use]
    pub fn git_args(self) -> Vec<String> {
        match self {
            Self::Diff => vec!["diff".to_owned()],
            Self::Staged => vec!["diff".to_owned(), "--staged".to_owned()],
            Self::CommitHistory { commits } => {
                vec!["log".to_owned(), format!("-{commits}"), "-p".to_owned()]
            }
        }
    }
}

/// Result of examining paths for another profile's home.
#[must_use]
pub fn is_other_profile_path(path: &Path, own_home: &Path, root: &Path) -> bool {
    let resolved_path = resolve_path_through_existing_ancestor(path);
    let resolved_own_home = resolve_path_through_existing_ancestor(own_home);
    other_profile_homes(root, &resolved_own_home)
        .iter()
        .any(|home| deny_path_under(&resolved_path, home))
        && !deny_path_under(&resolved_path, &resolved_own_home)
}

/// Validate a context-reference path against an explicit deny policy and workspace root.
pub fn check_reference_path(
    path: &Path,
    policy: &ReferenceDenyPolicy,
    own_home: &Path,
) -> Result<(), String> {
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err("path traversal is not allowed".to_owned());
    }
    policy.ensure_path_allowed(path)?;
    policy.ensure_own_profile_allowed(path, own_home)
}

// ---------------------------------------------------------------------------
// Approval verdicts, cards, turn flags, and env stripping
// ---------------------------------------------------------------------------

/// Smart-approval verdict vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmartVerdict {
    /// Guardian approved the command.
    Approve,
    /// Guardian denied the command.
    Deny,
    /// Guardian escalated to a person.
    Escalate,
    /// The tool call was stopped or timed out before the review finished.
    Cancelled,
}

impl SmartVerdict {
    /// Stable lowercase wire spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Approve => "approve",
            Self::Deny => "deny",
            Self::Escalate => "escalate",
            Self::Cancelled => "cancelled",
        }
    }
}

/// One observer hook emission recorded while preparing a smart verdict.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApprovalHookRecord {
    /// Hook event name.
    pub name: String,
    /// Selected choice, when the hook carries one.
    pub choice: Option<String>,
    /// Decision owner (`aux_llm` for a guardian verdict).
    pub decided_by: Option<String>,
}

/// Outcome of running the smart-approval guardian and observer hooks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmartReviewOutcome {
    /// Final verdict after cancellation handling.
    pub verdict: SmartVerdict,
    /// Observer hook calls emitted in order.
    pub hooks: Vec<ApprovalHookRecord>,
}

/// Whether the tool call behind a review was stopped or timed out.
#[must_use]
pub const fn call_stopped(interrupted: bool, abandoned: bool) -> bool {
    interrupted || abandoned
}

/// Drop a guardian verdict that arrived after the call was stopped.
#[must_use]
pub const fn finalize_smart_verdict(
    guardian: SmartVerdict,
    interrupted: bool,
    abandoned: bool,
) -> SmartVerdict {
    if call_stopped(interrupted, abandoned) {
        SmartVerdict::Cancelled
    } else {
        guardian
    }
}

/// Run one smart review result through observer-hook recording and cancellation handling.
#[must_use]
pub fn finish_smart_review(
    guardian: SmartVerdict,
    interrupted: bool,
    abandoned: bool,
    redaction_ok: bool,
) -> SmartReviewOutcome {
    let mut hooks = Vec::new();
    if redaction_ok {
        hooks.push(ApprovalHookRecord {
            name: "pre_approval_request".to_owned(),
            choice: None,
            decided_by: None,
        });
    }
    let verdict = finalize_smart_verdict(guardian, interrupted, abandoned);
    if verdict == SmartVerdict::Cancelled {
        if redaction_ok {
            hooks.push(ApprovalHookRecord {
                name: "post_approval_response".to_owned(),
                choice: Some("cancelled".to_owned()),
                decided_by: None,
            });
        }
        return SmartReviewOutcome { verdict, hooks };
    }
    if redaction_ok && matches!(guardian, SmartVerdict::Approve | SmartVerdict::Deny) {
        hooks.push(ApprovalHookRecord {
            name: "post_approval_response".to_owned(),
            choice: Some(format!("smart_{}", guardian.as_str())),
            decided_by: Some("aux_llm".to_owned()),
        });
    }
    SmartReviewOutcome { verdict, hooks }
}

/// What the approval gate does with one smart verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmartGateDisposition {
    /// Approve immediately, resetting denial counts.
    Approve,
    /// Ask a person, escalating to the human path.
    AskHuman,
    /// Deny immediately without recording a denial strike.
    Cancelled {
        /// Human-readable reason shown to the caller.
        stop_reason: &'static str,
    },
}

/// Map a smart verdict to the gate disposition.
///
/// A stopped review is cancelled before any approve branch, never asks a person, never records a
/// denial strike, and never draws a card.
#[must_use]
pub const fn smart_gate_disposition(verdict: SmartVerdict) -> SmartGateDisposition {
    match verdict {
        SmartVerdict::Approve => SmartGateDisposition::Approve,
        SmartVerdict::Deny | SmartVerdict::Escalate => SmartGateDisposition::AskHuman,
        SmartVerdict::Cancelled => SmartGateDisposition::Cancelled {
            stop_reason: "was stopped before its safety review finished",
        },
    }
}

/// Format the cancelled smart-gate denial message.
#[must_use]
pub fn cancelled_gate_message(reason: &str, description: &str) -> String {
    format!("Approval {reason} (for {description}).")
}

/// The card fields for an approval: command cards stay unchanged, others carry `kind`, and
/// batched cards carry their job list.
#[must_use]
pub fn kind_field(kind: &str, jobs: Option<&[String]>) -> Map<String, Value> {
    let mut fields = Map::new();
    if kind != "command" {
        fields.insert("kind".to_owned(), Value::String(kind.to_owned()));
    }
    if let Some(jobs) = jobs
        && !jobs.is_empty()
    {
        fields.insert(
            "jobs".to_owned(),
            Value::Array(jobs.iter().cloned().map(Value::String).collect()),
        );
    }
    fields
}

/// Record the 1-based jobs a batched card's answer kept in `result["include"]`.
pub fn kept_jobs(result: &mut Map<String, Value>, job_count: usize, include: Option<&[i64]>) {
    if job_count == 0 {
        return;
    }
    let Some(include) = include else {
        return;
    };
    let max = i64::try_from(job_count).unwrap_or(i64::MAX);
    let kept: BTreeSet<i64> = include
        .iter()
        .copied()
        .filter(|index| (1..=max).contains(index))
        .collect();
    result.insert(
        "include".to_owned(),
        Value::Array(kept.into_iter().map(Value::from).collect()),
    );
}

/// Finite-turn admission flags carried by one scoped turn.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FiniteTurnFlags {
    /// Whether this turn ends its run.
    pub finite: bool,
    /// Whether `hermes -z` requested unattended auto-approval.
    pub unattended: bool,
    /// Whether a Hermes turn launched this one-shot run.
    pub hermes_launched: bool,
}

impl FiniteTurnFlags {
    /// Normalize scoped flags: unattended and launched only have meaning on a finite turn.
    #[must_use]
    pub const fn scoped(finite: bool, unattended: bool, hermes_launched: bool) -> Self {
        Self {
            finite,
            unattended: finite && unattended,
            hermes_launched: finite && hermes_launched,
        }
    }

    /// Whether `hermes -z` turns are unattended but not Hermes-launched.
    #[must_use]
    pub const fn yolo_active(self, frozen_yolo: bool, session_yolo: bool) -> bool {
        frozen_yolo || session_yolo || (self.unattended && !self.hermes_launched)
    }
}

/// Validate submission flags the way finite admission does.
///
/// `unattended` and `hermes_launched` are only accepted on a finite turn; a wire submitter may
/// ask for an unattended turn only as the local CLI principal on its own CLI session.
pub fn admit_finite_flags(
    finite: Option<bool>,
    unattended: Option<bool>,
    hermes_launched: Option<bool>,
    wire_cli_owner: Option<bool>,
) -> Result<FiniteTurnFlags, String> {
    if unattended == Some(true) && finite != Some(true) {
        return Err("invalid_params".to_owned());
    }
    if unattended == Some(true) && wire_cli_owner != Some(true) {
        return Err("invalid_params".to_owned());
    }
    if hermes_launched == Some(true) && finite != Some(true) {
        return Err("invalid_params".to_owned());
    }
    let Some(finite) = finite else {
        return Ok(FiniteTurnFlags::default());
    };
    Ok(FiniteTurnFlags {
        finite,
        unattended: unattended.unwrap_or(false),
        hermes_launched: hermes_launched.unwrap_or(false),
    })
}

/// Single-query approval mode deciding flagged commands for finite turns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SingleQueryMode {
    /// Deny flagged commands.
    Deny,
    /// Approve flagged commands.
    Approve,
}

/// Whether one command may run in a finite single-query turn.
///
/// A `hermes -z` launched by a Hermes turn follows `single_query_mode` like `-q`, while a
/// person's own `-z` keeps the unattended auto-approval contract.
#[must_use]
pub const fn single_query_command_allowed(
    mode: SingleQueryMode,
    hermes_launched: bool,
    requires_approval: bool,
) -> bool {
    if !requires_approval {
        return true;
    }
    if hermes_launched {
        return matches!(mode, SingleQueryMode::Approve);
    }
    true
}

/// Human-readable scope of the Hermes-launched single-query approval context.
pub const HERMES_LAUNCHED_SINGLE_QUERY_REASON: &str = "this one-shot run (-q or -z) was started by a Hermes turn, not by a user present to approve it";

/// Environment variable carrying turn lineage.
pub const TURN_LINEAGE_ENV: &str = "HERMES_TURN_LINEAGE";
/// Environment variable carrying delegated-child context.
pub const DELEGATED_CHILD_CONTEXT_ENV: &str = "HERMES_DELEGATED_CHILD_CONTEXT";

/// Supervisor identity markers stripped from a detached daemon environment.
pub const SUPERVISOR_MARKER_ENV: [&str; 10] = [
    "INVOCATION_ID",
    "JOURNAL_STREAM",
    "XPC_SERVICE_NAME",
    "LAUNCHD_SOCKET",
    "HERMES_LAUNCHD_LABEL",
    "HERMES_GATEWAY_EXTERNAL_SUPERVISOR",
    "HERMES_SUPERVISED_CHILD",
    "NOTIFY_SOCKET",
    "WATCHDOG_USEC",
    "WATCHDOG_PID",
];

/// Environment variables stripped from a detached daemon launch.
pub const DAEMON_STRIPPED_ENV: [&str; 44] = [
    "HERMES_PROFILE",
    "HERMES_YOLO_MODE",
    "HERMES_IGNORE_RULES",
    "HERMES_SAFE_MODE",
    "HERMES_IGNORE_USER_CONFIG",
    "HERMES_ACCEPT_HOOKS",
    "HERMES_SESSION_SOURCE",
    "TERMINAL_CWD",
    "HERMES_KANBAN_TASK",
    "HERMES_KANBAN_WORKSPACE",
    "HERMES_KANBAN_BRANCH",
    "HERMES_KANBAN_RUN_ID",
    "HERMES_KANBAN_CLAIM_LOCK",
    "HERMES_KANBAN_CLAIM_TTL_SECONDS",
    "HERMES_KANBAN_GOAL_MODE",
    "HERMES_KANBAN_GOAL_MAX_TURNS",
    "HERMES_KANBAN_DB",
    "HERMES_KANBAN_WORKSPACES_ROOT",
    "HERMES_KANBAN_BOARD",
    "HERMES_TENANT",
    "HERMES_SESSION_SOURCE_EXPLICIT",
    "HERMES_TURN_AUTHOR",
    "HERMES_INTERACTIVE",
    "HERMES_GATEWAY_SESSION",
    "HERMES_SINGLE_QUERY_SESSION",
    "HERMES_CRON_SCRIPT",
    "HERMES_TURN_LINEAGE",
    "HERMES_DELEGATED_CHILD_CONTEXT",
    "HERMES_EPHEMERAL_SYSTEM_PROMPT",
    "HERMES_PREFILL_MESSAGES_FILE",
    "HERMES_INFERENCE_PROVIDER",
    "HERMES_ENABLE_PROJECT_PLUGINS",
    "HERMES_TUI_CLIENT_ENV",
    "HERMES_SERVE_HEADLESS",
    "INVOCATION_ID",
    "JOURNAL_STREAM",
    "XPC_SERVICE_NAME",
    "LAUNCHD_SOCKET",
    "HERMES_LAUNCHD_LABEL",
    "HERMES_GATEWAY_EXTERNAL_SUPERVISOR",
    "HERMES_SUPERVISED_CHILD",
    "NOTIFY_SOCKET",
    "WATCHDOG_USEC",
    "WATCHDOG_PID",
];

/// Settle process-wide environment owned by a gateway starting in its own process.
///
/// The gateway drops inherited serve-headless flags and the initiating turn's lineage stamp, but
/// keeps `HERMES_DELEGATED_CHILD_CONTEXT` so a board pin inherited from a delegate remains fenced.
pub fn settle_gateway_own_process_env(env: &mut BTreeMap<String, String>) {
    env.insert("HERMES_EXEC_ASK".to_owned(), "1".to_owned());
    let serve_keys: Vec<String> = env
        .keys()
        .filter(|key| key.eq_ignore_ascii_case("HERMES_SERVE_HEADLESS"))
        .cloned()
        .collect();
    for key in serve_keys {
        env.remove(&key);
    }
    env.remove(TURN_LINEAGE_ENV);
}

/// Strip daemon launch environment in place, including turn lineage and delegate markers.
pub fn strip_daemon_launch_env(env: &mut BTreeMap<String, String>) {
    for key in DAEMON_STRIPPED_ENV {
        env.remove(key);
    }
    for key in SUPERVISOR_MARKER_ENV {
        env.remove(key);
    }
}

// ---------------------------------------------------------------------------
// Memory/skills write-approval toggle and help metadata
// ---------------------------------------------------------------------------

/// Supported write-approval subsystems.
pub const WRITE_APPROVAL_SUBSYSTEMS: [&str; 2] = ["memory", "skills"];

fn truthy_write_approval(text: &str) -> bool {
    matches!(
        text.trim().to_ascii_lowercase().as_str(),
        "on" | "true" | "yes" | "1" | "approve" | "enabled"
    )
}

/// Coerce a raw config value for a subsystem's `write_approval` flag; unknown fails closed.
#[must_use]
pub fn normalize_write_approval(value: &Value) -> bool {
    match value {
        Value::Bool(value) => *value,
        Value::String(text) => truthy_write_approval(text),
        _ => false,
    }
}

/// Read `<subsystem>.write_approval` from a config mapping; unset or invalid means off.
#[must_use]
pub fn write_approval_enabled(config: &Value, subsystem: &str) -> bool {
    if !WRITE_APPROVAL_SUBSYSTEMS.contains(&subsystem) {
        return false;
    }
    config
        .get(subsystem)
        .and_then(|section| section.get("write_approval"))
        .is_some_and(normalize_write_approval)
}

/// Update `<subsystem>.write_approval` in a config mapping, preserving unrelated keys.
pub fn set_write_approval(
    config: &mut Value,
    subsystem: &str,
    enabled: bool,
) -> Result<(), String> {
    if !WRITE_APPROVAL_SUBSYSTEMS.contains(&subsystem) {
        return Err(format!("unknown write-approval subsystem '{subsystem}'"));
    }
    let Some(root) = config.as_object_mut() else {
        return Err("config must be a mapping".to_owned());
    };
    let section = root
        .entry(subsystem.to_owned())
        .or_insert_with(|| Value::Object(Map::new()));
    let Some(section) = section.as_object_mut() else {
        return Err(format!("config section '{subsystem}' must be a mapping"));
    };
    section.insert("write_approval".to_owned(), Value::Bool(enabled));
    Ok(())
}

/// Parse an approval switch invocation into a clear request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalSwitchRequest {
    /// No switch argument: show the review or the setting.
    Show,
    /// `approval`/`mode` with a value: switch the setting on or off.
    Set {
        /// Requested new boolean value.
        enabled: bool,
    },
    /// The first argument is not an approval switch.
    NotSwitch,
}

/// Parse `<section> [approval|mode] [on|off]` for a review command.
#[must_use]
pub fn parse_approval_switch(args: &str) -> ApprovalSwitchRequest {
    let words: Vec<&str> = args.split_whitespace().collect();
    let Some(first) = words.first() else {
        return ApprovalSwitchRequest::Show;
    };
    if !first.eq_ignore_ascii_case("approval") && !first.eq_ignore_ascii_case("mode") {
        return ApprovalSwitchRequest::NotSwitch;
    }
    let Some(value) = words.get(1) else {
        return ApprovalSwitchRequest::Show;
    };
    let normalized = value.to_ascii_lowercase();
    match normalized.as_str() {
        "on" | "true" | "enable" | "enabled" => ApprovalSwitchRequest::Set { enabled: true },
        "off" | "false" | "disable" | "disabled" => ApprovalSwitchRequest::Set { enabled: false },
        _ => ApprovalSwitchRequest::NotSwitch,
    }
}

/// Permission keys, any one of which admits `/<canonical> <args>`.
///
/// `/memory approval on|off` and `/skills approval on|off` write configuration, so review grants
/// alone never admit them. Without a value they only show the setting, so either entry admits
/// them. `mode` is an alias for `approval`.
#[must_use]
pub fn invocation_keys(canonical: &str, args: &str) -> Vec<String> {
    match canonical {
        "memory" | "skills" => {
            let words: Vec<&str> = args.split_whitespace().collect();
            if let Some(first) = words.first()
                && (first.eq_ignore_ascii_case("approval") || first.eq_ignore_ascii_case("mode"))
            {
                if words.len() > 1 {
                    return vec![format!("{canonical} approval")];
                }
                return vec![canonical.to_owned(), format!("{canonical} approval")];
            }
            vec![canonical.to_owned()]
        }
        "goal" => {
            let first = args
                .split_whitespace()
                .next()
                .unwrap_or_default()
                .to_ascii_lowercase();
            if matches!(first.as_str(), "add" | "remove" | "subgoals") {
                vec!["goal-add".to_owned()]
            } else {
                vec!["goal".to_owned()]
            }
        }
        "model" => {
            let runtime = args
                .split_whitespace()
                .any(|word| word == "--runtime" || word.starts_with("--runtime="));
            if runtime {
                vec!["model-runtime".to_owned()]
            } else {
                vec!["model".to_owned()]
            }
        }
        "status" => vec!["status".to_owned(), "status-egress".to_owned()],
        "reload" => {
            let first = args
                .split_whitespace()
                .next()
                .unwrap_or_default()
                .to_ascii_lowercase();
            match first.as_str() {
                "mcp" => vec!["reload".to_owned(), "reload-mcp".to_owned()],
                "skills" => vec!["reload".to_owned(), "reload-skills".to_owned()],
                _ => vec!["reload".to_owned()],
            }
        }
        other => vec![other.to_owned()],
    }
}

/// Display form of a folded permission key.
#[must_use]
pub fn display_command(key: &str) -> String {
    match key {
        "goal-add" => "/goal add|remove|subgoals".to_owned(),
        "model-runtime" => "/model --runtime".to_owned(),
        "status-egress" => "/status (egress)".to_owned(),
        "help-pages" => "/help <page>".to_owned(),
        "reload-mcp" => "/reload mcp".to_owned(),
        "reload-skills" => "/reload skills".to_owned(),
        "memory approval" => "/memory approval".to_owned(),
        "skills approval" => "/skills approval".to_owned(),
        other => format!("/{other}"),
    }
}

/// Folded permission forms that keep their own slash-access key.
pub const FOLDED_PERMISSION_FORMS: [(&str, &str); 8] = [
    ("goal-add", "/goal add|remove|subgoals"),
    ("model-runtime", "/model --runtime"),
    ("status-egress", "/status (egress)"),
    ("help-pages", "/help <page>"),
    ("reload-mcp", "/reload mcp"),
    ("reload-skills", "/reload skills"),
    ("memory approval", "/memory approval"),
    ("skills approval", "/skills approval"),
];

/// Slash-access policy result for one invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlashDecision {
    /// The sender may run the command.
    Allowed,
    /// The sender may not; carries the user-facing denial line.
    Denied(String),
}

/// Decide a memory or skills review/switch invocation under admin and grant lists.
///
/// `policy_enabled == false` reproduces the ungated legacy behavior (everyone is admin).
#[must_use]
pub fn slash_approval_decision(
    policy_enabled: bool,
    is_admin: bool,
    granted_commands: &[String],
    canonical: &str,
    args: &str,
) -> SlashDecision {
    if !policy_enabled || is_admin {
        return SlashDecision::Allowed;
    }
    let keys = invocation_keys(canonical, args);
    let floor = ["help", "whoami"];
    let granted: BTreeSet<String> = granted_commands
        .iter()
        .map(|entry| {
            let normalized = entry.trim().trim_start_matches('/').to_ascii_lowercase();
            normalized.replace('_', "-")
        })
        .collect();
    let allowed = keys.iter().any(|key| {
        floor.contains(&key.as_str()) || granted.contains(key.replace('_', "-").as_str())
    });
    if allowed {
        SlashDecision::Allowed
    } else {
        let display = keys
            .first()
            .map_or_else(|| format!("/{canonical}"), |key| display_command(key));
        SlashDecision::Denied(format!("{display} is admin-only here"))
    }
}

/// Build one gateway help line, omitting folded alternatives a restricted caller lacks.
#[must_use]
pub fn filtered_hint(
    args_hint: &str,
    folded_hints: &[(&str, &str)],
    allowed: Option<&BTreeSet<String>>,
) -> String {
    let Some(allowed) = allowed else {
        return args_hint.to_owned();
    };
    let mut hint = args_hint.to_owned();
    for (key, alternative) in folded_hints {
        if allowed.contains(*key) {
            continue;
        }
        let escaped = alternative.replace('|', "\\|");
        let suffix = format!(" | {escaped}");
        let prefix = format!("{escaped} | ");
        if let Some(rest) = hint.strip_suffix(suffix.as_str()) {
            hint = rest.to_owned();
        } else if let Some(rest) = hint.strip_prefix(prefix.as_str()) {
            hint = rest.to_owned();
        } else if hint.as_str() == *alternative {
            hint.clear();
        }
    }
    hint
}

// ---------------------------------------------------------------------------
// Skills diff staged path safety
// ---------------------------------------------------------------------------

/// Allowed supporting file subdirectories inside a skill.
pub const ALLOWED_SKILL_SUBDIRS: [&str; 4] = ["assets", "references", "scripts", "templates"];

/// The raw `file_path` value from a staged skill write payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SkillFilePathArg {
    /// No `file_path` key was supplied.
    Missing,
    /// A text path was supplied.
    Text(String),
    /// A non-text value was supplied (a flat call is staged before type checking).
    NonText,
}

impl SkillFilePathArg {
    /// Classify a JSON `file_path` field.
    #[must_use]
    pub fn from_json(value: Option<&Value>) -> Self {
        match value {
            None | Some(Value::Null) => Self::Missing,
            Some(Value::String(text)) => Self::Text(text.clone()),
            Some(_) => Self::NonText,
        }
    }

    fn as_text(&self) -> Option<&str> {
        match self {
            Self::Missing => Some(""),
            Self::Text(text) => Some(text),
            Self::NonText => None,
        }
    }
}

/// Resolve a path beneath a root without following a missing leaf, keeping symlinks confined.
fn resolve_within_root(root: &Path, relative: &Path) -> Result<PathBuf, String> {
    let root_resolved = std::fs::canonicalize(root)
        .map_err(|error| format!("Path escapes allowed directory: {error}"))?;
    let mut existing = root.join(relative);
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    while std::fs::symlink_metadata(&existing).is_err() {
        let Some(name) = existing.file_name().map(std::ffi::OsStr::to_os_string) else {
            break;
        };
        tail.push(name);
        let Some(parent) = existing.parent() else {
            break;
        };
        existing = parent.to_path_buf();
    }
    let mut resolved = std::fs::canonicalize(&existing)
        .map_err(|error| format!("Path escapes allowed directory: {error}"))?;
    for part in tail.into_iter().rev() {
        resolved.push(PathBuf::from(part));
    }
    let lexical_check = resolved.starts_with(&root_resolved);
    if !lexical_check {
        return Err(format!(
            "Path escapes allowed directory: {}",
            resolved.display()
        ));
    }
    Ok(resolved)
}

fn validate_skill_file_path(file_path: &str) -> Option<String> {
    if file_path.is_empty() {
        return Some("file_path is required.".to_owned());
    }
    let path = Path::new(file_path);
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Some("Path traversal ('..') is not allowed.".to_owned());
    }
    let parts: Vec<String> = path
        .components()
        .filter_map(|component| match component {
            Component::Normal(value) => Some(value.to_string_lossy().into_owned()),
            Component::RootDir | Component::Prefix(_) => Some("/".to_owned()),
            _ => None,
        })
        .collect();
    if parts.len() == 1 && parts[0] == "SKILL.md" {
        return None;
    }
    if parts.len() == 2 && parts[0] != "/" && parts[1] == "SKILL.md" {
        return None;
    }
    let Some(first) = parts.first() else {
        return Some(format!(
            "File must be under one of: {}. Got: '{file_path}'",
            ALLOWED_SKILL_SUBDIRS.join(", ")
        ));
    };
    if !ALLOWED_SKILL_SUBDIRS.contains(&first.as_str()) {
        return Some(format!(
            "File must be under one of: {}. Got: '{file_path}'",
            ALLOWED_SKILL_SUBDIRS.join(", ")
        ));
    }
    if parts.len() < 2 {
        return Some(format!(
            "Provide a file path, not just a directory. Example: '{first}/myfile.md'"
        ));
    }
    None
}

/// Why approval would refuse this skill `write_file`/`patch` target, or `None` when allowed.
///
/// The path is staged before the write handler checks it, so the preview applies the same check
/// before it reads anything.
#[must_use]
pub fn refused_skill_target(
    skill_dir: Option<&Path>,
    action: &str,
    file_path: &SkillFilePathArg,
) -> Option<String> {
    if action == "patch" && matches!(file_path, SkillFilePathArg::Missing) {
        return None;
    }
    if action == "patch" && matches!(file_path, SkillFilePathArg::Text(text) if text.is_empty()) {
        return None;
    }
    let Some(file_path) = file_path.as_text() else {
        return Some("file_path must be a string.".to_owned());
    };
    let skill_dir = skill_dir?;
    if let Some(error) = validate_skill_file_path(file_path) {
        return Some(error);
    }
    if let Err(error) = resolve_within_root(skill_dir, Path::new(file_path)) {
        return Some(error);
    }
    None
}

/// Preview text for one staged skill write op.
///
/// For `write_file` and `patch` the target is validated before reading the on-disk base file; a
/// refused target renders `(<action> would fail: <reason>)` and never shows the file's content.
#[must_use]
pub fn preview_skill_write(
    action: &str,
    skill_name: &str,
    skill_dir: Option<&Path>,
    file_path: &SkillFilePathArg,
    current: &str,
    new_content: &str,
) -> String {
    use std::fmt::Write as _;

    if (action == "write_file" || action == "patch")
        && let Some(refusal) = refused_skill_target(skill_dir, action, file_path)
    {
        return format!("({action} would fail: {refusal})");
    }
    if action == "create" || action == "edit" {
        return new_content.to_owned();
    }
    if action == "patch" {
        if current.is_empty() {
            return format!("(patch in '{skill_name}' has no base text)");
        }
        let target_label = match file_path {
            SkillFilePathArg::Text(text) if !text.is_empty() => text.as_str(),
            _ => "SKILL.md",
        };
        let old_lines: Vec<&str> = current.lines().collect();
        let new_lines: Vec<&str> = new_content.lines().collect();
        let mut rendered = String::new();
        let _ = write!(rendered, "--- a/{target_label}\n+++ b/{target_label}\n");
        for line in &old_lines {
            rendered.push('-');
            rendered.push_str(line);
            rendered.push('\n');
        }
        for line in &new_lines {
            rendered.push('+');
            rendered.push_str(line);
            rendered.push('\n');
        }
        return rendered;
    }
    if action == "write_file" {
        let target_label = match file_path {
            SkillFilePathArg::Text(text) if !text.is_empty() => text.as_str(),
            _ => "SKILL.md",
        };
        let old_lines: Vec<&str> = current.lines().collect();
        let new_lines: Vec<&str> = new_content.lines().collect();
        let mut rendered = String::new();
        let _ = write!(rendered, "--- a/{target_label}\n+++ b/{target_label}\n");
        for line in old_lines {
            rendered.push('-');
            rendered.push_str(line);
            rendered.push('\n');
        }
        for line in new_lines {
            rendered.push('+');
            rendered.push_str(line);
            rendered.push('\n');
        }
        return rendered;
    }
    format!("({action} on '{skill_name}')")
}

/// Result of approving one staged skill write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillApprovalResult {
    /// Number of ops that committed.
    pub approved: usize,
    /// One-line summary for the caller.
    pub message: String,
}

/// Approve one staged skill write after re-validating its target.
#[must_use]
pub fn approve_skill_write(
    action: &str,
    skill_name: &str,
    skill_dir: Option<&Path>,
    file_path: &SkillFilePathArg,
) -> SkillApprovalResult {
    if (action == "write_file" || action == "patch")
        && let Some(refusal) = refused_skill_target(skill_dir, action, file_path)
    {
        return SkillApprovalResult {
            approved: 0,
            message: format!("Approved 0 pending skill write(s): {refusal}"),
        };
    }
    SkillApprovalResult {
        approved: 1,
        message: format!("Approved 1 pending skill write(s) for '{skill_name}'."),
    }
}

/// Check whether a profile name would escape or collide with a reserved path.
#[must_use]
pub fn valid_profile_component(name: &str) -> bool {
    let canon = name.trim().to_ascii_lowercase();
    canon == DEFAULT_PROFILE || validate_profile_name(&canon).is_ok()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::fs;

    use hermes_core::HermesHome;
    use serde_json::json;

    use super::*;

    fn tripped_watch(threshold: usize) -> RefillWatch {
        let mut watch = RefillWatch::new();
        for _ in 0..RAPID_REFILL_STRIKES {
            watch.note_cleared(threshold - threshold / 50, threshold);
            watch.note_reading(threshold - threshold / 60, threshold);
            watch.note_over_threshold(threshold + threshold / 100, threshold, 0);
        }
        assert!(watch.is_tripped());
        watch
    }

    #[test]
    fn overflow_takes_the_probation_probe_whatever_the_breaker_clock() {
        for strikes in INEFFECTIVE_BREAKER_STRIKES..INEFFECTIVE_BREAKER_STRIKES + 5 {
            let snapshot = GuardSnapshot {
                ineffective_count: strikes,
                anti_thrash_recovery_deadline: 9_999.0,
                anti_thrash_recovery_seconds: 600.0,
                ..GuardSnapshot::default()
            };
            let decision = evaluate_local(&snapshot, 10.0, 10.0, true);
            assert!(decision.allow);
            assert!(decision.reason.is_none());
            assert!(decision.probe_released);
            assert_eq!(
                decision.new_ineffective_count,
                Some(INEFFECTIVE_BREAKER_STRIKES - 1)
            );
            assert_eq!(decision.new_recovery_deadline, Some(0.0));
            assert!(block_reason(&snapshot, 10.0, true).is_none());
        }
    }

    #[test]
    fn elective_passes_still_honour_the_tripped_breaker() {
        let snapshot = GuardSnapshot {
            ineffective_count: INEFFECTIVE_BREAKER_STRIKES + 2,
            anti_thrash_recovery_deadline: 100.0,
            anti_thrash_recovery_seconds: 600.0,
            ..GuardSnapshot::default()
        };
        let decision = evaluate_local(&snapshot, 10.0, 10.0, false);
        assert!(!decision.allow);
        assert_eq!(decision.reason.as_deref(), Some("ineffective"));
        assert_eq!(
            block_reason(&snapshot, 10.0, false).as_deref(),
            Some("ineffective")
        );
    }

    #[test]
    fn structural_backoff_still_holds_an_overflow() {
        let snapshot = GuardSnapshot {
            structural_no_op_backoff_until: 50.0,
            ineffective_count: INEFFECTIVE_BREAKER_STRIKES,
            ..GuardSnapshot::default()
        };
        let decision = evaluate_local(&snapshot, 10.0, 10.0, true);
        assert!(!decision.allow);
        assert!(
            decision
                .reason
                .as_deref()
                .is_some_and(|reason| reason.starts_with("structural_backoff:"))
        );
    }

    #[test]
    fn session_owner_applies_the_probe_then_elective_sees_one_strike() {
        let mut owner = CompactionLatchOwner::new();
        owner.guard.ineffective_count = INEFFECTIVE_BREAKER_STRIKES + 2;
        assert!(owner.evaluate_guard("overflow", 1.0, 1.0).allow);
        assert_eq!(
            owner.guard.ineffective_count,
            INEFFECTIVE_BREAKER_STRIKES - 1
        );
        assert!(owner.evaluate_guard("pre_api", 1.0, 1.0).allow);
    }

    #[test]
    fn refill_pause_lifts_past_the_whole_window_only() {
        let threshold = 40_000_usize;
        let window = 100_000_usize;
        let mut held = tripped_watch(threshold);
        held.note_over_threshold(window - 1, threshold, window);
        assert!(held.is_tripped());
        let mut lifted = tripped_watch(threshold);
        lifted.note_over_threshold(window + 2_000, threshold, window);
        assert!(!lifted.is_tripped());
        assert_eq!(lifted.strikes(), 0);
    }

    #[test]
    fn memory_flush_keeps_latches_and_session_end_wipes_them() {
        let mut owner = CompactionLatchOwner::new();
        let threshold = 40_000_usize;
        for _ in 0..RAPID_REFILL_STRIKES {
            owner
                .refill_watch
                .note_cleared(threshold - threshold / 50, threshold);
            owner
                .refill_watch
                .note_reading(threshold - threshold / 60, threshold);
            owner
                .refill_watch
                .note_over_threshold(threshold + 1, threshold, 0);
        }
        owner.guard.ineffective_count = 3;
        assert!(owner.refill_watch.is_tripped());
        owner.flush_memory_session();
        assert!(owner.refill_watch.is_tripped());
        assert_eq!(owner.guard.ineffective_count, 3);
        owner.commit_memory_session();
        assert!(!owner.refill_watch.is_tripped());
        assert_eq!(owner.refill_watch.strikes(), 0);
        assert_eq!(owner.guard.ineffective_count, 0);
    }

    #[test]
    fn elective_passes_keep_the_full_attempt_cap() {
        for cap in 1..=5_usize {
            assert!(compression_attempt_allowed(cap - 1, cap));
            assert!(!compression_attempt_allowed(cap, cap));
        }
    }

    #[test]
    fn transcript_summary_cache_is_forgotten_after_in_place_commit() {
        let mut cache = TranscriptSummaryCache {
            previous_summary: Some("SUMMARY-1 marker".to_owned()),
            summary_has_user_turn: Some(true),
            last_summary_error: Some("boom".to_owned()),
            last_aux_model_failure_error: Some("aux".to_owned()),
            last_aux_model_failure_model: Some("m".to_owned()),
        };
        cache.forget_transcript_summary();
        assert!(cache.previous_summary.is_none());
        assert!(cache.summary_has_user_turn.is_none());
        assert!(cache.last_summary_error.is_some());
        cache.reset_session_compaction_state();
        assert!(cache.last_summary_error.is_none());
        assert!(cache.last_aux_model_failure_error.is_none());
    }

    #[test]
    fn git_reference_kinds_clamp_the_commit_depth() {
        assert_eq!(
            GitReferenceKind::parse("@diff"),
            Some(GitReferenceKind::Diff)
        );
        assert_eq!(
            GitReferenceKind::parse("@staged"),
            Some(GitReferenceKind::Staged)
        );
        assert_eq!(
            GitReferenceKind::parse("@git:99"),
            Some(GitReferenceKind::CommitHistory { commits: 10 })
        );
        assert_eq!(
            GitReferenceKind::parse("@git:0"),
            Some(GitReferenceKind::CommitHistory { commits: 1 })
        );
        assert_eq!(GitReferenceKind::parse("@other"), None);
        assert_eq!(
            GitReferenceKind::Staged.git_args(),
            vec!["diff".to_owned(), "--staged".to_owned()]
        );
    }

    #[test]
    fn raw_record_parser_reads_rename_and_conflict_paths() {
        let output = ":100644 100644 1111111 2222222 R100\0.env\0notes.txt\0";
        let records = find_git_raw_records(output);
        assert!(
            records
                .iter()
                .any(|record| record.paths == vec![".env", "notes.txt"])
        );
        let conflict = "::100644 100644 1111111 2222222 3333333 MM\0sub/file.txt\0";
        let records = find_git_raw_records(conflict);
        assert!(
            records
                .iter()
                .any(|record| record.conflicted && record.paths == vec!["sub/file.txt"])
        );
    }

    #[test]
    fn staged_patch_touching_env_is_refused_without_leaking_secret() {
        let dir = tempfile::tempdir().unwrap();
        let cwd = dir.path();
        let work_tree = format!("true\n{}\n", cwd.display());
        let output = ":100644 100644 1111111 2222222 M\0.env\0diff --git a/.env b/.env\n+SECRET=placeholder\n";
        let args = vec!["diff".to_owned(), "--staged".to_owned()];
        let error = allowed_git_patch_with(
            output,
            cwd,
            &work_tree,
            false,
            &args,
            |_command| GitRunOutput::default(),
            |_target, name| {
                let path = Path::new(name);
                path.file_name()
                    .is_some_and(|file_name| file_name.eq_ignore_ascii_case(".env"))
                    || path
                        .extension()
                        .is_some_and(|extension| extension.eq_ignore_ascii_case("env"))
            },
        )
        .unwrap_err();
        assert!(error.contains("sensitive credential path (.env)"));
        assert!(!error.contains("placeholder"));
    }

    #[test]
    fn partially_parsed_patch_refuses_unaccounted_diff_headers() {
        let dir = tempfile::tempdir().unwrap();
        let cwd = dir.path();
        let work_tree = format!("true\n{}\n", cwd.display());
        let args = vec!["diff".to_owned()];
        let mixed = ":100644 100644 1111111 2222222 M\0src/main.py\0diff --git a/src/main.py b/src/main.py\n+ok\ndiff --git a/.env b/.env\n+SECRET=placeholder\n";
        let error = allowed_git_patch_with(
            mixed,
            cwd,
            &work_tree,
            false,
            &args,
            |_command| GitRunOutput::default(),
            |_target, _name| false,
        )
        .unwrap_err();
        assert!(error.contains("sensitive credential path (.env)"));
        assert!(!error.contains("placeholder"));

        let malformed = ":100644 100644 1111111 2222222 M\0src/main.py\0diff --git a/.env\n+SECRET=placeholder\n";
        let error = allowed_git_patch_with(
            malformed,
            cwd,
            &work_tree,
            false,
            &args,
            |_command| GitRunOutput::default(),
            |_target, _name| false,
        )
        .unwrap_err();
        assert_eq!(error, "the paths of the git patch could not be read");

        let malformed_record = ":100644 100644 1111111 2222222 M\0src/main.py\0:100644 100644 badhash badhash M\0.env\0diff --git a/src/main.py b/src/main.py\n+ok\n";
        let error = allowed_git_patch_with(
            malformed_record,
            cwd,
            &work_tree,
            false,
            &args,
            |_command| GitRunOutput::default(),
            |_target, _name| false,
        )
        .unwrap_err();
        assert_eq!(error, "the paths of the git patch could not be read");
    }

    #[test]
    fn nul_delimited_diff_header_touching_env_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let cwd = dir.path();
        let work_tree = format!("true\n{}\n", cwd.display());
        let args = vec!["diff".to_owned()];
        let mixed = ":100644 100644 1111111 2222222 M\0src/main.py\0diff --git a/.env b/.env\n+SECRET=placeholder\n";
        let error = allowed_git_patch_with(
            mixed,
            cwd,
            &work_tree,
            false,
            &args,
            |_command| GitRunOutput::default(),
            |_target, _name| false,
        )
        .unwrap_err();
        assert!(error.contains("sensitive credential path (.env)"));
        assert!(!error.contains("placeholder"));
    }

    #[test]
    fn allowed_patch_keeps_exact_content_and_conflict_order() {
        let dir = tempfile::tempdir().unwrap();
        let cwd = dir.path();
        let work_tree = format!("true\n{}\n", cwd.display());
        let output = ":100644 100644 1111111 2222222 M\0src/main.py\0diff --git a/src/main.py b/src/main.py\n+VALUE = 2\n";
        let args = vec!["diff".to_owned()];
        let patch = allowed_git_patch_with(
            output,
            cwd,
            &work_tree,
            false,
            &args,
            |_command| GitRunOutput::default(),
            |_target, _name| false,
        )
        .unwrap();
        assert_eq!(
            patch,
            "diff --git a/src/main.py b/src/main.py\n+VALUE = 2\n"
        );
    }

    #[test]
    fn conflicted_files_get_their_patch_from_a_second_bounded_run() {
        let dir = tempfile::tempdir().unwrap();
        let cwd = dir.path();
        let output = "::100644 100644 1111111 2222222 3333333 MM\0sub/notes.txt\0";
        let args = vec!["diff".to_owned()];
        let mut calls = 0_usize;
        let patch = allowed_git_patch_with(
            output,
            cwd,
            &format!("true\n{}\n", cwd.display()),
            false,
            &args,
            |command| {
                calls += 1;
                assert!(command.contains(&"--diff-filter=U".to_owned()));
                assert!(command.contains(&":(top,literal)sub/notes.txt".to_owned()));
                GitRunOutput {
                    returncode: 0,
                    stdout: "++<<<<<<< HEAD\n".to_owned(),
                    stderr: String::new(),
                }
            },
            |_target, _name| false,
        )
        .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(patch, "++<<<<<<< HEAD\n");
    }

    #[test]
    fn conflict_pathspecs_split_under_the_budget_and_exclude_directory_matches() {
        let names: Vec<String> = (0..100)
            .map(|index| format!("conflicts/a_file_with_a_typical_name_{index:03}.txt"))
            .collect();
        let batches = conflict_pathspecs(&names, 1_000);
        assert!(batches.len() > 1);
        assert!(batches.iter().all(|batch| batch.len().is_multiple_of(2)));
        assert_eq!(batches.iter().map(Vec::len).sum::<usize>(), names.len() * 2);
        let escaped = conflict_pathspecs(&["conf[1]".to_owned()], MAX_PATHSPEC_CHARS);
        assert!(escaped[0].contains(&":(top,exclude,glob)conf\\[1]/**".to_owned()));
    }

    #[test]
    fn patch_without_records_is_refused_but_large_failure_is_left_to_the_caller() {
        let dir = tempfile::tempdir().unwrap();
        let args = vec!["diff".to_owned()];
        let error = allowed_git_patch_with(
            "diff --git a/a b/a\n+x\n",
            dir.path(),
            "true\n",
            false,
            &args,
            |_command| GitRunOutput::default(),
            |_target, _name| false,
        )
        .unwrap_err();
        assert_eq!(error, "the paths of the git patch could not be read");

        let output = ":100644 100644 1111111 2222222 M\0src/main.py\0";
        let error = allowed_git_patch_with(
            output,
            dir.path(),
            "",
            false,
            &args,
            |_command| GitRunOutput::default(),
            |_target, _name| false,
        )
        .unwrap_err();
        assert_eq!(
            error,
            "the work tree root of the git patch could not be read"
        );
    }

    #[test]
    fn file_content_initiating_a_record_does_not_hide_a_real_one() {
        let dir = tempfile::tempdir().unwrap();
        let work_tree = format!("true\n{}\n", dir.path().display());
        let args = vec!["log".to_owned(), "-2".to_owned(), "-p".to_owned()];
        let output = "failure\n:100644 100644 1111111 2222222 R100\0\n:100644 100644 1111111 2222222 M\0.env\0";
        let error = allowed_git_patch_with(
            output,
            dir.path(),
            &work_tree,
            false,
            &args,
            |_command| GitRunOutput::default(),
            |_target, name| name == ".env",
        )
        .unwrap_err();
        assert!(error.contains("sensitive credential path (.env)"));
    }

    #[test]
    fn output_cap_holds_for_all_conflicted_patches_together() {
        let dir = tempfile::tempdir().unwrap();
        let work_tree = format!("true\n{}\n", dir.path().display());
        let output = "::100644 100644 1111111 2222222 3333333 MM\0notes.txt\0";
        let args = vec!["diff".to_owned()];
        let huge = "x".repeat(MAX_QUIET_OUTPUT_BYTES + 1);
        let error = allowed_git_patch_with(
            output,
            dir.path(),
            &work_tree,
            false,
            &args,
            |_command| GitRunOutput {
                returncode: 0,
                stdout: huge.clone(),
                stderr: String::new(),
            },
            |_target, _name| false,
        )
        .unwrap_err();
        assert_eq!(error, "git command failed");
    }

    #[test]
    fn deny_policy_refuses_credential_and_sibling_profile_paths() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("host_home");
        let hermes_home = dir.path().join(".hermes");
        let active = hermes_home.join("profiles/active");
        let sibling = hermes_home.join("profiles/other");
        fs::create_dir_all(home.join(".ssh")).unwrap();
        fs::create_dir_all(&active).unwrap();
        fs::create_dir_all(&sibling).unwrap();
        fs::write(home.join(".ssh/config"), "placeholder\n").unwrap();
        fs::write(sibling.join("config.yaml"), "{}\n").unwrap();
        let policy = ReferenceDenyPolicy::new(&home, &hermes_home);
        assert!(
            policy
                .ensure_path_allowed(&home.join(".ssh/config"))
                .is_err()
        );
        assert!(
            policy
                .ensure_path_allowed(&hermes_home.join("notes/todo.txt"))
                .is_ok()
        );
        assert!(
            policy
                .ensure_own_profile_allowed(&sibling.join("config.yaml"), &active)
                .is_err()
        );
        assert!(
            policy
                .ensure_own_profile_allowed(&active.join("notes/todo.txt"), &active)
                .is_ok()
        );
        #[cfg(unix)]
        {
            let alias = active.join("sibling-link");
            std::os::unix::fs::symlink(sibling.join("config.yaml"), &alias).unwrap();
            assert!(policy.ensure_own_profile_allowed(&alias, &active).is_err());
            assert!(check_reference_path(&alias, &policy, &active).is_err());
            assert!(is_other_profile_path(&alias, &active, &hermes_home));
        }
    }

    #[test]
    fn sensitive_structs_redact_debug_output() {
        let cache = TranscriptSummaryCache {
            previous_summary: Some("SECRET-SUMMARY-CONTENT".to_owned()),
            summary_has_user_turn: Some(true),
            last_summary_error: Some("SECRET-ERROR".to_owned()),
            last_aux_model_failure_error: Some("AUX-SECRET".to_owned()),
            last_aux_model_failure_model: Some("m".to_owned()),
        };
        let debug = format!("{cache:?}");
        assert!(!debug.contains("SECRET-SUMMARY-CONTENT"));
        assert!(!debug.contains("SECRET-ERROR"));
        assert!(!debug.contains("AUX-SECRET"));
        assert!(debug.contains("<redacted 22 bytes>"));
        assert!(debug.contains("<redacted 12 bytes>"));

        let output = GitRunOutput {
            returncode: 0,
            stdout: "SECRET-STDOUT".to_owned(),
            stderr: "SECRET-STDERR".to_owned(),
        };
        let debug = format!("{output:?}");
        assert!(!debug.contains("SECRET-STDOUT"));
        assert!(!debug.contains("SECRET-STDERR"));
        assert!(debug.contains("<redacted 13 bytes>"));
    }

    #[test]
    fn smart_review_stopped_after_guardian_is_cancelled_and_fires_cancelled_hook() {
        let during = finish_smart_review(SmartVerdict::Approve, true, false, true);
        assert_eq!(during.verdict, SmartVerdict::Cancelled);
        assert_eq!(
            during.hooks.last().and_then(|hook| hook.choice.as_deref()),
            Some("cancelled")
        );
        let after_turn = finish_smart_review(SmartVerdict::Approve, false, true, true);
        assert_eq!(after_turn.verdict, SmartVerdict::Cancelled);
        assert_eq!(
            smart_gate_disposition(after_turn.verdict),
            SmartGateDisposition::Cancelled {
                stop_reason: "was stopped before its safety review finished"
            }
        );
        let denied = finish_smart_review(SmartVerdict::Deny, true, false, true);
        assert_eq!(denied.verdict, SmartVerdict::Cancelled);
        assert_eq!(
            denied.hooks.last().and_then(|hook| hook.choice.as_deref()),
            Some("cancelled")
        );
    }

    #[test]
    fn uninterrupted_approval_still_runs_and_records_aux_decision() {
        let outcome = finish_smart_review(SmartVerdict::Approve, false, false, true);
        assert_eq!(outcome.verdict, SmartVerdict::Approve);
        assert_eq!(outcome.hooks.len(), 2);
        assert_eq!(outcome.hooks[1].decided_by.as_deref(), Some("aux_llm"));
        assert_eq!(outcome.hooks[1].choice.as_deref(), Some("smart_approve"));
    }

    #[test]
    fn approval_cards_shape_kind_and_keep_bounded_jobs() {
        assert!(kind_field("command", None).is_empty());
        let batch = kind_field("batch", Some(&["one".to_owned(), "two".to_owned()]));
        assert_eq!(batch["kind"], json!("batch"));
        assert_eq!(batch["jobs"], json!(["one", "two"]));
        let mut result = Map::new();
        kept_jobs(&mut result, 3, Some(&[3, 0, 1, 2, 9, 1]));
        assert_eq!(result["include"], json!([1, 2, 3]));
    }

    #[test]
    fn launched_oneshot_follows_single_query_mode_but_person_own_approves() {
        let flags = FiniteTurnFlags::scoped(true, true, true);
        assert!(!flags.yolo_active(false, false));
        assert!(FiniteTurnFlags::scoped(true, true, false).yolo_active(false, false));
        assert!(FiniteTurnFlags::scoped(true, true, true).yolo_active(true, false));
        assert!(!single_query_command_allowed(
            SingleQueryMode::Deny,
            true,
            true
        ));
        assert!(single_query_command_allowed(
            SingleQueryMode::Approve,
            true,
            true
        ));
        assert!(single_query_command_allowed(
            SingleQueryMode::Deny,
            true,
            false
        ));
        assert!(admit_finite_flags(Some(true), Some(true), Some(true), Some(true)).is_ok());
        assert!(admit_finite_flags(Some(false), Some(true), None, Some(true)).is_err());
        assert!(admit_finite_flags(Some(true), Some(true), None, Some(false)).is_err());
        assert!(admit_finite_flags(Some(true), Some(true), None, None).is_err());
        assert!(admit_finite_flags(Some(true), Some(true), Some(true), None).is_err());
        assert!(admit_finite_flags(Some(true), Some(false), None, None).is_ok());
    }

    #[test]
    fn gateway_own_process_env_drops_lineage_but_keeps_delegate_board_fence() {
        let mut env = BTreeMap::new();
        env.insert("HERMES_EXEC_ASK".to_owned(), "0".to_owned());
        env.insert("hermes_serve_headless".to_owned(), "1".to_owned());
        env.insert("HERMES_TURN_LINEAGE".to_owned(), "1".to_owned());
        env.insert(
            "HERMES_DELEGATED_CHILD_CONTEXT".to_owned(),
            "/board".to_owned(),
        );
        settle_gateway_own_process_env(&mut env);
        assert_eq!(env.get("HERMES_EXEC_ASK").map(String::as_str), Some("1"));
        assert!(!env.contains_key("hermes_serve_headless"));
        assert!(!env.contains_key("HERMES_TURN_LINEAGE"));
        assert_eq!(
            env.get("HERMES_DELEGATED_CHILD_CONTEXT")
                .map(String::as_str),
            Some("/board")
        );

        let mut daemon = env.clone();
        daemon.insert("HERMES_TURN_LINEAGE".to_owned(), "1".to_owned());
        daemon.insert(
            "HERMES_DELEGATED_CHILD_CONTEXT".to_owned(),
            "/board".to_owned(),
        );
        strip_daemon_launch_env(&mut daemon);
        assert!(!daemon.contains_key("HERMES_TURN_LINEAGE"));
        assert!(!daemon.contains_key("HERMES_DELEGATED_CHILD_CONTEXT"));
    }

    #[test]
    fn write_approval_toggle_requires_its_own_grant_but_show_admits_either() {
        let grants = vec!["memory".to_owned()];
        assert!(matches!(
            slash_approval_decision(true, false, &grants, "memory", "approval off"),
            SlashDecision::Denied(message) if message == "/memory approval is admin-only here"
        ));
        assert!(matches!(
            slash_approval_decision(true, false, &grants, "memory", "approval"),
            SlashDecision::Allowed
        ));
        assert!(matches!(
            slash_approval_decision(true, false, &grants, "memory", "pending"),
            SlashDecision::Allowed
        ));
        let approval_grant = vec!["memory approval".to_owned()];
        assert!(matches!(
            slash_approval_decision(true, false, &approval_grant, "memory", "approval"),
            SlashDecision::Allowed
        ));
        assert!(matches!(
            slash_approval_decision(true, false, &approval_grant, "memory", "approval off"),
            SlashDecision::Allowed
        ));
        assert!(matches!(
            slash_approval_decision(true, false, &approval_grant, "memory", "pending"),
            SlashDecision::Denied(message) if message == "/memory is admin-only here"
        ));
        assert!(matches!(
            slash_approval_decision(true, true, &[], "memory", "approval off"),
            SlashDecision::Allowed
        ));
        assert!(matches!(
            slash_approval_decision(false, false, &[], "skills", "mode off"),
            SlashDecision::Allowed
        ));
    }

    #[test]
    fn write_approval_config_validation_and_mutation_preserve_other_keys() {
        let mut config = json!({
            "memory": {"write_approval": "on", "enabled": true},
            "skills": {"write_approval": "bogus", "other": 1},
            "model": "m"
        });
        assert!(write_approval_enabled(&config, "memory"));
        assert!(!write_approval_enabled(&config, "skills"));
        assert!(!write_approval_enabled(&config, "other"));
        set_write_approval(&mut config, "skills", true).unwrap();
        assert!(write_approval_enabled(&config, "skills"));
        assert_eq!(config["skills"]["other"], json!(1));
        assert_eq!(config["model"], json!("m"));
        assert!(set_write_approval(&mut config, "unknown", true).is_err());
    }

    #[test]
    fn skills_diff_refuses_traversal_absolute_link_and_non_text_targets() {
        let dir = tempfile::tempdir().unwrap();
        let skill = dir.path().join("skills/demo");
        let references = skill.join("references");
        fs::create_dir_all(&references).unwrap();
        fs::write(references.join("notes.md"), "PRIVATE to the skill\n").unwrap();
        let outside = dir.path().join("outside.txt");
        fs::write(&outside, "PRIVATE-LINE\n").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, references.join("link.md")).unwrap();

        let traversal = SkillFilePathArg::Text("../outside.txt".to_owned());
        let absolute = SkillFilePathArg::Text(outside.to_string_lossy().into_owned());
        let missing = SkillFilePathArg::Missing;
        let non_text = SkillFilePathArg::NonText;

        for arg in [&traversal, &absolute] {
            let preview = preview_skill_write("write_file", "demo", Some(&skill), arg, "", "new\n");
            assert!(preview.contains("(write_file would fail: "), "{preview}");
        }
        #[cfg(unix)]
        {
            let link = SkillFilePathArg::Text("references/link.md".to_owned());
            let preview = preview_skill_write(
                "write_file",
                "demo",
                Some(&skill),
                &link,
                "PRIVATE",
                "new\n",
            );
            assert!(preview.contains("(write_file would fail: "), "{preview}");
            assert!(!preview.contains("PRIVATE"));
        }
        let missing_preview =
            preview_skill_write("write_file", "demo", Some(&skill), &missing, "", "new\n");
        assert!(missing_preview.contains("(write_file would fail: file_path is required.)"));
        let non_text_preview =
            preview_skill_write("patch", "demo", Some(&skill), &non_text, "PRIVATE", "X");
        assert!(non_text_preview.contains("(patch would fail: file_path must be a string.)"));
        let allowed = SkillFilePathArg::Text("references/notes.md".to_owned());
        let preview = preview_skill_write(
            "patch",
            "demo",
            Some(&skill),
            &allowed,
            "PRIVATE to the skill",
            "X",
        );
        assert!(preview.contains("-PRIVATE to the skill"));
        assert_eq!(
            approve_skill_write("write_file", "demo", Some(&skill), &traversal).approved,
            0
        );
        assert_eq!(
            approve_skill_write("write_file", "demo", Some(&skill), &allowed).approved,
            1
        );
        assert!(refused_skill_target(Some(&skill), "patch", &missing).is_none());
    }

    #[test]
    fn valid_profile_components_reject_traversal_and_reserved_names() {
        assert!(valid_profile_component("ops"));
        assert!(valid_profile_component("default"));
        assert!(!valid_profile_component("../escape"));
        assert!(!valid_profile_component("a/b"));
        assert!(HermesHome::new("/host/state", "ops").is_ok());
    }
}
