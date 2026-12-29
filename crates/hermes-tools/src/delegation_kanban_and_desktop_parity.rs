//! Delegation results, provider interoperability, learning skills, review retention,
//! bounded output, Kanban worktrees, and Desktop subagent-control parity.
//!
//! The helpers in this module are deliberately independent of any transport or UI
//! framework. Final-result projection rejects schema claims from failed runs,
//! Anthropic reasons are normalized at input boundaries, skill bytes are decoded
//! lossily, muted reviews retain their records, and output limits fail to a default.
//! Kanban paths are confined both lexically and physically without rewriting an
//! existing card's path. Desktop controls distinguish missing methods, refusals,
//! and unconfirmed delivery, while the fade-scroll contract contains its layout.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};
use std::fmt;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

/// Translation key for an explicitly refused subagent request.
pub const SUBAGENT_REQUEST_REJECTED_KEY: &str = "agents.requestRejected";
/// Translation key for a subagent request whose delivery is unconfirmed.
pub const SUBAGENT_REQUEST_UNCONFIRMED_KEY: &str = "agents.requestUnconfirmed";
/// Translation key for a successfully queued steering request.
pub const SUBAGENT_STEER_QUEUED_KEY: &str = "agents.steerQueued";
/// Translation key for an accepted interruption request.
pub const SUBAGENT_STOP_REQUESTED_KEY: &str = "agents.stopRequested";
/// Translation key for a backend without steering support.
pub const SUBAGENT_STEER_UNAVAILABLE_KEY: &str = "agents.steerUnavailable";
/// Translation key for a backend without interruption support.
pub const SUBAGENT_STOP_UNAVAILABLE_KEY: &str = "agents.stopUnavailable";

/// Every locale that must carry the subagent-control notices.
pub const SUBAGENT_DESKTOP_LOCALES: [&str; 9] =
    ["ar", "de", "en", "es", "fr", "ja", "ru", "zh", "zh-hant"];

/// Translation keys used by the subagent-control state machine.
pub const SUBAGENT_CONTROL_TRANSLATION_KEYS: [&str; 6] = [
    SUBAGENT_REQUEST_REJECTED_KEY,
    SUBAGENT_REQUEST_UNCONFIRMED_KEY,
    SUBAGENT_STEER_QUEUED_KEY,
    SUBAGENT_STOP_REQUESTED_KEY,
    SUBAGENT_STEER_UNAVAILABLE_KEY,
    SUBAGENT_STOP_UNAVAILABLE_KEY,
];

/// Four-stop CSS for the edge-faded scroller, including the legacy Chromium fix.
pub const SCROLL_FADE_Y_FALLBACK_CSS: &str = concat!(
    "@utility scroll-fade-y {\n",
    "  contain: layout;\n",
    "  mask-image: linear-gradient(\n",
    "    to bottom,\n",
    "    transparent,\n",
    "    black var(--scroll-fade-top, 2rem),\n",
    "    black calc(100% - var(--scroll-fade-bottom, 2rem)),\n",
    "    transparent\n",
    "  );\n",
    "}"
);

/// Maximum number of decoded Unicode scalar values retained per skill preview.
pub const LEARNING_SKILL_PREVIEW_CHARS: usize = 4_000;

const FAILED_RUN_SCHEMA_ERROR: &str = "The run failed before giving an answer.";
const UTF8_BOM: [u8; 3] = [0xEF, 0xBB, 0xBF];

/// Final execution state of a delegated child.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DelegationRunStatus {
    /// The child supplied its final answer.
    Completed,
    /// The provider or child failed before supplying an answer.
    Failed,
    /// A policy or provider refusal prevented a final answer.
    Refused,
}

/// Schema fields projected into a final delegated result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DelegationResult {
    /// Final child execution state.
    pub status: DelegationRunStatus,
    /// Optional verdict emitted by output validation or redaction.
    pub schema_valid: Option<bool>,
    /// Validation failures, if the projection has any.
    pub schema_errors: Option<Vec<String>>,
    /// Optional guidance associated with a validation pass.
    pub schema_note: Option<String>,
}

/// Apply the final schema verdict after validation, redaction, and annotations.
///
/// A failed or refused run never has an answer that can satisfy the output
/// contract. In particular, JSON quoted by a refusal notice remains invalid even
/// if secret redaction happens to validate that JSON again. Completed runs keep
/// the verdict already chosen by the output-schema owner.
pub fn finalize_delegation_schema_verdict(result: &mut DelegationResult) {
    let has_no_answer = matches!(
        result.status,
        DelegationRunStatus::Failed | DelegationRunStatus::Refused
    );
    if has_no_answer && result.schema_valid.is_some() {
        result.schema_valid = Some(false);
        if result.schema_errors.is_none() {
            result.schema_errors = Some(vec![FAILED_RUN_SCHEMA_ERROR.to_owned()]);
        }
        result.schema_note = None;
    }
}

/// Normalize one Anthropic stop-reason slot at a response-input boundary.
///
/// Both non-streaming Messages and streaming `message_delta` deltas must pass
/// through this function before transport normalization compares their values.
pub fn normalize_anthropic_stop_reason_slot(stop_reason: &mut Option<String>) {
    if let Some(reason) = stop_reason.as_mut() {
        let folded = reason.to_lowercase();
        if *reason != folded {
            *reason = folded;
        }
    }
}

/// Whether an Anthropic stop reason denotes a reply that should continue.
///
/// `max_tokens` and `model_context_window_exceeded` indicate a cut reply that
/// requires continuation. Every other reason, including `pause_turn`, ends the
/// turn.
#[must_use]
pub fn anthropic_stop_reason_requires_continuation(stop_reason: &str) -> bool {
    matches!(
        stop_reason.to_lowercase().as_str(),
        "max_tokens" | "model_context_window_exceeded"
    )
}

/// Decode a skill preview using the same replacement behavior as skill readers.
///
/// An optional UTF-8 byte-order mark is removed. Invalid subsequences become
/// replacement characters, and truncation never splits a UTF-8 code point.
#[must_use]
pub fn decode_learning_skill_preview(bytes: &[u8]) -> String {
    let body = bytes.strip_prefix(&UTF8_BOM).unwrap_or(bytes);
    String::from_utf8_lossy(body)
        .chars()
        .take(LEARNING_SKILL_PREVIEW_CHARS)
        .collect()
}

/// Read a learning-graph skill without allowing invalid UTF-8 to lose the graph.
///
/// Filesystem errors remain errors so the graph walker can skip only that file.
pub fn read_learning_skill_preview(path: &Path) -> io::Result<String> {
    fs::read(path).map(|bytes| decode_learning_skill_preview(&bytes))
}

/// A durable action discovered while summarizing a background review.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReviewAction {
    /// Persistent memory was updated.
    MemoryUpdated,
    /// A skill was created or changed.
    SkillSaved,
}

/// Classification recorded in the background-review completion log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReviewOutcome {
    /// No durable action occurred.
    None,
    /// Only memory activity occurred.
    Memory,
    /// Only skill activity occurred.
    Skill,
    /// Both memory and skill activity occurred.
    Mixed,
}

/// Usage retained for a completed background review.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ReviewUsage {
    /// Tokens supplied to the review model.
    pub input_tokens: u64,
    /// Tokens produced by the review model.
    pub output_tokens: u64,
}

/// Durable review completion plus its independent notification decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackgroundReviewCompletion {
    /// Classification derived from retained actions.
    pub outcome: ReviewOutcome,
    /// Token accounting retained even when notifications are muted.
    pub usage: ReviewUsage,
    /// Durable actions retained even when notifications are muted.
    pub actions: Vec<ReviewAction>,
    /// Whether a user-facing summary should be delivered.
    pub publish_summary: bool,
}

/// Record background-review results and suppress only their delivery when muted.
#[must_use]
pub fn finalize_background_review(
    actions: Vec<ReviewAction>,
    usage: ReviewUsage,
    notification_mode: Option<&str>,
) -> BackgroundReviewCompletion {
    let memory = actions.contains(&ReviewAction::MemoryUpdated);
    let skill = actions.contains(&ReviewAction::SkillSaved);
    let outcome = match (memory, skill) {
        (false, false) => ReviewOutcome::None,
        (true, false) => ReviewOutcome::Memory,
        (false, true) => ReviewOutcome::Skill,
        (true, true) => ReviewOutcome::Mixed,
    };
    let muted = notification_mode.unwrap_or("on").to_lowercase().as_str() == "off";
    let publish_summary = !actions.is_empty() && !muted;
    BackgroundReviewCompletion {
        outcome,
        usage,
        actions,
        publish_summary,
    }
}

/// Coerce a configured output limit to an integer at least `minimum`.
///
/// Missing, non-finite, negative, zero-below-minimum, fractional-zero, and
/// out-of-range values all select `default`. Finite fractional values truncate
/// toward zero, matching integer configuration coercion, before the minimum is
/// checked. No float-to-integer cast is used.
#[must_use]
pub fn coerce_tool_output_limit(value: Option<f64>, default: usize, minimum: usize) -> usize {
    let Some(value) = value.filter(|number| number.is_finite()) else {
        return default;
    };
    let integer = format!("{:.0}", value.trunc());
    match integer.parse::<usize>() {
        Ok(limit) if limit >= minimum => limit,
        _ => default,
    }
}

/// Stable category for a refused Kanban worktree path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KanbanWorktreeErrorKind {
    /// Repository and target paths must be absolute.
    NotAbsolute,
    /// The target is equal to or escapes the lexical worktrees root.
    OutsideWorktreesRoot,
    /// A symlink redirects the target outside its physical worktrees root.
    PhysicalEscape,
    /// The physical parent belongs to a different Git repository.
    DifferentRepository,
    /// Filesystem inspection failed, so confinement cannot be proven.
    Filesystem,
}

/// Error returned when a Kanban worktree path cannot be confined safely.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KanbanWorktreeError {
    kind: KanbanWorktreeErrorKind,
    message: String,
}

impl KanbanWorktreeError {
    fn new(kind: KanbanWorktreeErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    /// Machine-readable error category.
    #[must_use]
    pub const fn kind(&self) -> KanbanWorktreeErrorKind {
        self.kind
    }
}

impl fmt::Display for KanbanWorktreeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for KanbanWorktreeError {}

fn filesystem_error(path: &Path, error: &io::Error) -> KanbanWorktreeError {
    KanbanWorktreeError::new(
        KanbanWorktreeErrorKind::Filesystem,
        format!("cannot inspect {}: {error}", path.display()),
    )
}

fn lexical_normalize(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(_) | Component::RootDir | Component::Normal(_) => {
                normalized.push(component.as_os_str());
            }
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() && !normalized.has_root() {
                    normalized.push(component.as_os_str());
                }
            }
        }
    }
    normalized
}

fn nearest_existing_path(path: &Path) -> Result<PathBuf, KanbanWorktreeError> {
    for candidate in path.ancestors() {
        match fs::symlink_metadata(candidate) {
            Ok(_) => return Ok(candidate.to_path_buf()),
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                ) => {}
            Err(error) => return Err(filesystem_error(candidate, &error)),
        }
    }
    Err(KanbanWorktreeError::new(
        KanbanWorktreeErrorKind::Filesystem,
        format!("{} has no existing ancestor", path.display()),
    ))
}

fn physical_resolution(path: &Path) -> Result<PathBuf, KanbanWorktreeError> {
    let existing = nearest_existing_path(path)?;
    let suffix = path.strip_prefix(&existing).map_err(|_| {
        KanbanWorktreeError::new(
            KanbanWorktreeErrorKind::Filesystem,
            format!("cannot relate {} to {}", path.display(), existing.display()),
        )
    })?;
    fs::canonicalize(&existing)
        .map(|base| base.join(suffix))
        .map_err(|error| filesystem_error(&existing, &error))
}

fn path_is_symlink(path: &Path) -> Result<bool, KanbanWorktreeError> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => Ok(metadata.file_type().is_symlink()),
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
            ) =>
        {
            Ok(false)
        }
        Err(error) => Err(filesystem_error(path, &error)),
    }
}

fn path_has_git(path: &Path) -> Result<bool, KanbanWorktreeError> {
    path.join(".git")
        .try_exists()
        .map_err(|error| filesystem_error(path, &error))
}

fn nearest_physical_repo(path: &Path) -> Result<Option<PathBuf>, KanbanWorktreeError> {
    for candidate in path.ancestors() {
        if path_has_git(candidate)? {
            return physical_resolution(candidate).map(Some);
        }
    }
    Ok(None)
}

/// Find the repository owning a worktree target without moving a symlink anchor.
///
/// The lexical walk skips ancestors that are themselves symlinks. If it finds no
/// repository, a physical walk preserves support for an alias into a repository.
pub fn kanban_repo_anchor(target: &Path) -> Result<Option<PathBuf>, KanbanWorktreeError> {
    if !target.is_absolute() {
        return Err(KanbanWorktreeError::new(
            KanbanWorktreeErrorKind::NotAbsolute,
            "worktree target must be absolute",
        ));
    }
    let lexical = lexical_normalize(target);
    for candidate in lexical.ancestors() {
        if !path_is_symlink(candidate)? && path_has_git(candidate)? {
            return Ok(Some(candidate.to_path_buf()));
        }
    }
    let physical = physical_resolution(&lexical)?;
    nearest_physical_repo(&physical)
}

fn refuse_different_repo(
    repo_root: &Path,
    target_parent: &Path,
) -> Result<(), KanbanWorktreeError> {
    let expected = physical_resolution(repo_root)?;
    let physical_parent = physical_resolution(target_parent)?;
    if let Some(actual) = nearest_physical_repo(&physical_parent)?
        && actual != expected
    {
        return Err(KanbanWorktreeError::new(
            KanbanWorktreeErrorKind::DifferentRepository,
            format!(
                "worktree target lands in a different git repo ({}) than {}",
                actual.display(),
                expected.display()
            ),
        ));
    }
    Ok(())
}

/// Resolve a fresh or existing card while returning its path exactly as written.
///
/// The lexical target must be a descendant of `<repo>/.worktrees`. Independently,
/// its longest existing ancestor is canonicalized and the unresolved suffix is
/// restored; that physical target must remain under the canonical worktrees
/// root. This permits `<repo>/.worktrees` to link to unowned storage while still
/// rejecting traversal, nested-link escapes, and links into another repository.
pub fn resolve_kanban_worktree_path(
    repo_root: &Path,
    requested: &Path,
) -> Result<PathBuf, KanbanWorktreeError> {
    if !repo_root.is_absolute() || !requested.is_absolute() {
        return Err(KanbanWorktreeError::new(
            KanbanWorktreeErrorKind::NotAbsolute,
            "repository and worktree target must be absolute",
        ));
    }
    if requested
        .components()
        .any(|c| matches!(c, Component::ParentDir | Component::CurDir))
    {
        return Err(KanbanWorktreeError::new(
            KanbanWorktreeErrorKind::OutsideWorktreesRoot,
            "worktree target must not contain '.' or '..' segments",
        ));
    }
    let lexical_repo = lexical_normalize(repo_root);
    let lexical_root = lexical_repo.join(".worktrees");
    let lexical_target = lexical_normalize(requested);
    if lexical_target == lexical_root || !lexical_target.starts_with(&lexical_root) {
        return Err(KanbanWorktreeError::new(
            KanbanWorktreeErrorKind::OutsideWorktreesRoot,
            format!(
                "worktree target {} escapes {}",
                requested.display(),
                lexical_root.display()
            ),
        ));
    }
    let physical_root = physical_resolution(&lexical_root)?;
    let physical_target = physical_resolution(&lexical_target)?;
    if physical_target == physical_root || !physical_target.starts_with(&physical_root) {
        return Err(KanbanWorktreeError::new(
            KanbanWorktreeErrorKind::PhysicalEscape,
            format!(
                "worktree target {} resolves outside its worktrees root",
                requested.display()
            ),
        ));
    }
    let target_parent = lexical_target.parent().ok_or_else(|| {
        KanbanWorktreeError::new(
            KanbanWorktreeErrorKind::OutsideWorktreesRoot,
            "worktree target has no parent",
        )
    })?;
    refuse_different_repo(&lexical_repo, target_parent)?;
    Ok(requested.to_path_buf())
}

/// Current state of a child discovered by a cold or already-attached viewer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemoteSubagentStatus {
    /// The child can still receive controls.
    Running,
    /// The child completed normally.
    Completed,
    /// The child ended after an interruption.
    Interrupted,
}

/// Public list row returned to a client that attached after a batch started.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteSubagentSummary {
    /// Opaque generation-specific child identifier.
    pub subagent_id: String,
    /// User-visible child goal.
    pub goal: String,
    /// Current execution state.
    pub status: RemoteSubagentStatus,
    /// Whether steering can currently be queued.
    pub accepting_steer: bool,
}

#[derive(Debug, Clone)]
struct RemoteSubagent {
    goal: String,
    status: RemoteSubagentStatus,
    pending_steer: Vec<String>,
}

/// Explicit refusal to control a child identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemoteControlRefusal {
    /// No child with this identifier exists in the current registry.
    NotFound,
    /// The child exists but its generation has already ended.
    NotRunning,
}

/// Gateway-backed registry for children started before a viewer attached.
#[derive(Debug, Default)]
pub struct RemoteSubagentRegistry {
    children: BTreeMap<String, RemoteSubagent>,
}

impl RemoteSubagentRegistry {
    /// Start one child generation, refusing to replace an existing identifier.
    pub fn start(&mut self, subagent_id: impl Into<String>, goal: impl Into<String>) -> bool {
        let Entry::Vacant(entry) = self.children.entry(subagent_id.into()) else {
            return false;
        };
        entry.insert(RemoteSubagent {
            goal: goal.into(),
            status: RemoteSubagentStatus::Running,
            pending_steer: Vec::new(),
        });
        true
    }

    /// List current state without depending on frames a cold viewer never saw.
    #[must_use]
    pub fn cold_list(&self) -> Vec<RemoteSubagentSummary> {
        self.children
            .iter()
            .map(|(subagent_id, child)| RemoteSubagentSummary {
                subagent_id: subagent_id.clone(),
                goal: child.goal.clone(),
                status: child.status,
                accepting_steer: child.status == RemoteSubagentStatus::Running,
            })
            .collect()
    }

    /// Queue steering text only for the specified running child generation.
    pub fn steer(
        &mut self,
        subagent_id: &str,
        text: impl Into<String>,
    ) -> Result<(), RemoteControlRefusal> {
        let child = self.running_child_mut(subagent_id)?;
        child.pending_steer.push(text.into());
        Ok(())
    }

    /// Interrupt only the specified running child generation.
    pub fn interrupt(&mut self, subagent_id: &str) -> Result<(), RemoteControlRefusal> {
        self.running_child_mut(subagent_id)?.status = RemoteSubagentStatus::Interrupted;
        Ok(())
    }

    /// Mark a running child complete, returning false for an unknown or ended id.
    pub fn complete(&mut self, subagent_id: &str) -> bool {
        let Some(child) = self.children.get_mut(subagent_id) else {
            return false;
        };
        if child.status != RemoteSubagentStatus::Running {
            return false;
        }
        child.status = RemoteSubagentStatus::Completed;
        true
    }

    /// Read steering queued for one child, leaving unrelated successors untouched.
    #[must_use]
    pub fn pending_steer(&self, subagent_id: &str) -> &[String] {
        self.children
            .get(subagent_id)
            .map_or(&[], |child| child.pending_steer.as_slice())
    }

    fn running_child_mut(
        &mut self,
        subagent_id: &str,
    ) -> Result<&mut RemoteSubagent, RemoteControlRefusal> {
        let child = self
            .children
            .get_mut(subagent_id)
            .ok_or(RemoteControlRefusal::NotFound)?;
        if child.status != RemoteSubagentStatus::Running {
            return Err(RemoteControlRefusal::NotRunning);
        }
        Ok(child)
    }
}

/// A child-scoped Desktop control.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubagentAction {
    /// Queue guidance for the next model checkpoint.
    Steer,
    /// Stop this child without affecting its siblings.
    Interrupt,
}

/// Gateway result used to settle one control request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubagentControlReply {
    /// The owning gateway accepted.
    Accepted,
    /// The gateway explicitly rejected this request.
    Refused,
    /// The request may have arrived, but no confirming reply arrived.
    NoReply,
    /// JSON-RPC reported a missing method, proving this action is unsupported.
    MissingMethod,
}

/// JSON-RPC error code that proves a method is unavailable.
pub const JSON_RPC_METHOD_NOT_FOUND_CODE: i32 = -32_601;

/// Whether an RPC code or message proves that the method is unavailable.
#[must_use]
pub fn is_missing_rpc_method(rpc_code: Option<i32>, message: &str) -> bool {
    if matches!(rpc_code, Some(JSON_RPC_METHOD_NOT_FOUND_CODE)) {
        return true;
    }
    let folded = message.to_lowercase();
    [
        "method not found",
        "-32601",
        "unknown method",
        "no such method",
    ]
    .into_iter()
    .any(|needle| folded.contains(needle))
}

/// Classify an RPC failure using capability evidence before transport ambiguity.
///
/// A `-32601` code or equivalent message marks an action unsupported. Other RPC
/// errors are refusals unless the transport reports `no_reply`, in which case
/// delivery is unknown.
#[must_use]
pub fn classify_subagent_control_error(
    rpc_code: Option<i32>,
    rpc_message: &str,
    no_reply: bool,
) -> SubagentControlReply {
    if is_missing_rpc_method(rpc_code, rpc_message) {
        SubagentControlReply::MissingMethod
    } else if no_reply {
        SubagentControlReply::NoReply
    } else {
        SubagentControlReply::Refused
    }
}

/// User-visible outcome after settling a control request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubagentControlOutcome {
    /// Steering was queued for the next checkpoint.
    SteerQueued,
    /// Interruption was requested.
    StopRequested,
    /// The subagent explicitly refused the request.
    Refused,
    /// Delivery is unknown and requires inspection before any retry.
    Unconfirmed,
    /// This action is unsupported by the owning backend.
    UnsupportedByBackend,
}

/// Presentation effects for one completed control request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubagentControlFeedback {
    /// Stable semantic outcome.
    pub outcome: SubagentControlOutcome,
    /// Required catalog key for the notice.
    pub notice_key: &'static str,
    /// Whether an accepted steer should clear its draft.
    pub clear_steer_draft: bool,
    /// Whether the user may deliberately retry after inspecting state.
    pub can_retry: bool,
}

/// Per-child Desktop capability state; absence of one method never disables another.
#[derive(Debug, Default)]
pub struct SubagentControlState {
    steer_unsupported: bool,
    interrupt_unsupported: bool,
}

impl SubagentControlState {
    /// Whether an action remains enabled for a deliberate request.
    #[must_use]
    pub const fn is_control_enabled(&self, action: SubagentAction) -> bool {
        match action {
            SubagentAction::Steer => !self.steer_unsupported,
            SubagentAction::Interrupt => !self.interrupt_unsupported,
        }
    }

    /// Settle a request without inferring backend versions or auto-resending it.
    pub fn settle(
        &mut self,
        action: SubagentAction,
        reply: SubagentControlReply,
    ) -> SubagentControlFeedback {
        if reply == SubagentControlReply::MissingMethod {
            match action {
                SubagentAction::Steer => self.steer_unsupported = true,
                SubagentAction::Interrupt => self.interrupt_unsupported = true,
            }
        }
        let (outcome, notice_key) = match (action, reply) {
            (SubagentAction::Steer, SubagentControlReply::Accepted) => (
                SubagentControlOutcome::SteerQueued,
                SUBAGENT_STEER_QUEUED_KEY,
            ),
            (SubagentAction::Interrupt, SubagentControlReply::Accepted) => (
                SubagentControlOutcome::StopRequested,
                SUBAGENT_STOP_REQUESTED_KEY,
            ),
            (_, SubagentControlReply::Refused) => (
                SubagentControlOutcome::Refused,
                SUBAGENT_REQUEST_REJECTED_KEY,
            ),
            (_, SubagentControlReply::NoReply) => (
                SubagentControlOutcome::Unconfirmed,
                SUBAGENT_REQUEST_UNCONFIRMED_KEY,
            ),
            (SubagentAction::Steer, SubagentControlReply::MissingMethod) => (
                SubagentControlOutcome::UnsupportedByBackend,
                SUBAGENT_STEER_UNAVAILABLE_KEY,
            ),
            (SubagentAction::Interrupt, SubagentControlReply::MissingMethod) => (
                SubagentControlOutcome::UnsupportedByBackend,
                SUBAGENT_STOP_UNAVAILABLE_KEY,
            ),
        };
        SubagentControlFeedback {
            outcome,
            notice_key,
            clear_steer_draft: action == SubagentAction::Steer
                && reply == SubagentControlReply::Accepted,
            can_retry: matches!(
                outcome,
                SubagentControlOutcome::Refused | SubagentControlOutcome::Unconfirmed
            ),
        }
    }
}

/// Return required subagent-control keys absent from one locale catalog.
#[must_use]
pub fn missing_subagent_control_translation_keys(
    locale_keys: &BTreeSet<&str>,
) -> Vec<&'static str> {
    SUBAGENT_CONTROL_TRANSLATION_KEYS
        .into_iter()
        .filter(|required| !locale_keys.contains(required))
        .collect()
}

/// English source text for one subagent-control catalog key.
///
/// Unsupported-control text describes capability only and never guesses that an
/// older gateway version caused a missing method.
#[must_use]
pub fn subagent_control_english_notice(key: &str) -> Option<&'static str> {
    match key {
        SUBAGENT_REQUEST_REJECTED_KEY => Some("The subagent did not accept the request"),
        SUBAGENT_REQUEST_UNCONFIRMED_KEY => {
            Some("Delivery unconfirmed. Check the subagent's progress before sending again.")
        }
        SUBAGENT_STEER_QUEUED_KEY => Some("Queued for the next checkpoint"),
        SUBAGENT_STOP_REQUESTED_KEY => Some("Stop requested"),
        SUBAGENT_STEER_UNAVAILABLE_KEY => Some(
            "The Hermes running this chat cannot steer subagents. Update it where this chat runs.",
        ),
        SUBAGENT_STOP_UNAVAILABLE_KEY => Some(
            "The Hermes running this chat cannot stop one subagent. Update it where this chat runs, or stop the whole turn.",
        ),
        _ => None,
    }
}

/// Verify the source contract for the `scroll-fade-y` utility.
///
/// Layout containment keeps Chromium 124 through 136 from painting a composited
/// child's mask as a black rectangle. `content` and `strict` also imply layout.
#[must_use]
pub fn scroll_fade_y_has_safe_containment(css: &str) -> bool {
    let Some((_, after_utility)) = css.split_once("@utility scroll-fade-y") else {
        return false;
    };
    let Some((_, after_open)) = after_utility.split_once('{') else {
        return false;
    };
    let Some((body, _)) = after_open.split_once('}') else {
        return false;
    };
    let has_mask = body
        .split(';')
        .any(|decl| decl.trim().starts_with("mask-image:"));
    let has_containment = body.split(';').any(|decl| {
        decl.trim()
            .strip_prefix("contain:")
            .is_some_and(|value| matches!(value.trim(), "layout" | "content" | "strict"))
    });
    has_mask && has_containment
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn failed_and_refused_runs_never_project_a_valid_schema() {
        for status in [DelegationRunStatus::Failed, DelegationRunStatus::Refused] {
            let mut result = DelegationResult {
                status,
                schema_valid: Some(true),
                schema_errors: None,
                schema_note: Some("Extract the quoted answer".to_owned()),
            };
            finalize_delegation_schema_verdict(&mut result);
            result.schema_valid = Some(true);
            finalize_delegation_schema_verdict(&mut result);
            assert_eq!(result.schema_valid, Some(false));
            assert_eq!(
                result.schema_errors,
                Some(vec![FAILED_RUN_SCHEMA_ERROR.to_owned()])
            );
            assert_eq!(result.schema_note, None);
        }
    }

    #[test]
    fn completed_run_keeps_its_final_validation_verdict() {
        let original = DelegationResult {
            status: DelegationRunStatus::Completed,
            schema_valid: Some(true),
            schema_errors: None,
            schema_note: Some("Validated after the final allowed call".to_owned()),
        };
        let mut result = original.clone();
        finalize_delegation_schema_verdict(&mut result);
        assert_eq!(result, original);
    }

    #[test]
    fn anthropic_non_stream_and_stream_reasons_fold_at_input_boundaries() {
        for original in [
            "MAX_TOKENS",
            "Max_Tokens",
            "PAUSE_TURN",
            "END_TURN",
            "TOOL_USE",
        ] {
            let expected = original.to_lowercase();
            let mut non_stream = Some(original.to_owned());
            let mut message_delta = Some(original.to_owned());
            normalize_anthropic_stop_reason_slot(&mut non_stream);
            normalize_anthropic_stop_reason_slot(&mut message_delta);
            assert_eq!(non_stream.as_deref(), Some(expected.as_str()));
            assert_eq!(message_delta.as_deref(), Some(expected.as_str()));
        }
        let mut absent = None;
        normalize_anthropic_stop_reason_slot(&mut absent);
        assert_eq!(absent, None);
    }

    #[test]
    fn anthropic_cut_replies_continue_in_any_reason_case() {
        for reason in [
            "max_tokens",
            "MAX_TOKENS",
            "model_context_window_exceeded",
            "MODEL_CONTEXT_WINDOW_EXCEEDED",
        ] {
            assert!(anthropic_stop_reason_requires_continuation(reason));
        }
        for reason in [
            "pause_turn",
            "PAUSE_TURN",
            "END_TURN",
            "TOOL_USE",
            "REFUSAL",
            "other",
        ] {
            assert!(!anthropic_stop_reason_requires_continuation(reason));
        }
    }

    #[test]
    fn lossy_skill_reads_keep_both_nodes_and_trim_on_char_boundaries() {
        let temp = tempfile::TempDir::new().unwrap();
        let legacy = temp.path().join("legacy.md");
        let plain = temp.path().join("plain.md");
        fs::write(&legacy, b"name: legacy-notes\ndescription: Cr\xe8me\n").unwrap();
        fs::write(&plain, b"name: plain-notes\n").unwrap();
        let legacy_text = read_learning_skill_preview(&legacy).unwrap();
        let plain_text = read_learning_skill_preview(&plain).unwrap();
        assert!(legacy_text.contains("legacy-notes"));
        assert!(legacy_text.contains('\u{fffd}'));
        assert!(plain_text.contains("plain-notes"));

        let mut encoded = UTF8_BOM.to_vec();
        encoded.extend_from_slice("é".repeat(LEARNING_SKILL_PREVIEW_CHARS + 1).as_bytes());
        let preview = decode_learning_skill_preview(&encoded);
        assert_eq!(preview.chars().count(), LEARNING_SKILL_PREVIEW_CHARS);
        assert!(preview.starts_with('é'));
    }

    #[test]
    fn muted_reviews_retain_outcomes_actions_and_usage() {
        for mode in ["off", "OFF", "on", "verbose"] {
            let completion = finalize_background_review(
                vec![ReviewAction::SkillSaved],
                ReviewUsage {
                    input_tokens: 17,
                    output_tokens: 5,
                },
                Some(mode),
            );
            assert_eq!(completion.outcome, ReviewOutcome::Skill);
            assert_eq!(completion.actions, vec![ReviewAction::SkillSaved]);
            assert_eq!(completion.usage.input_tokens, 17);
            assert_eq!(completion.usage.output_tokens, 5);
            assert_eq!(
                completion.publish_summary,
                !mode.eq_ignore_ascii_case("off")
            );
        }
        let mixed = finalize_background_review(
            vec![ReviewAction::MemoryUpdated, ReviewAction::SkillSaved],
            ReviewUsage::default(),
            None,
        );
        assert_eq!(mixed.outcome, ReviewOutcome::Mixed);
        assert!(mixed.publish_summary);
    }

    #[test]
    fn output_limit_coercion_handles_non_finite_and_unbounded_values() {
        for value in [
            None,
            Some(f64::INFINITY),
            Some(f64::NEG_INFINITY),
            Some(f64::NAN),
            Some(-1.0),
            Some(0.0),
            Some(1.0e300),
        ] {
            assert_eq!(coerce_tool_output_limit(value, 32_768, 1), 32_768);
        }
        assert_eq!(coerce_tool_output_limit(Some(64.0), 32_768, 1), 64);
        assert_eq!(coerce_tool_output_limit(Some(64.9), 32_768, 1), 64);
        assert_eq!(coerce_tool_output_limit(Some(0.9), 32_768, 1), 32_768);
        assert_eq!(coerce_tool_output_limit(Some(1.0e30), 7, 1), 7);
    }

    #[test]
    fn kanban_lexical_paths_preserve_shape_and_refuse_parent_traversal() {
        let temp = tempfile::TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        let root = repo.join(".worktrees");
        fs::create_dir_all(repo.join(".git")).unwrap();
        fs::create_dir_all(&root).unwrap();
        let target = root.join("feature");
        assert_eq!(
            resolve_kanban_worktree_path(&repo, &target).unwrap(),
            target
        );
        assert_eq!(kanban_repo_anchor(&target).unwrap(), Some(repo.clone()));

        let traversal = root.join("..").join("outside");
        let error = resolve_kanban_worktree_path(&repo, &traversal).unwrap_err();
        assert_eq!(error.kind(), KanbanWorktreeErrorKind::OutsideWorktreesRoot);
        let root_error = resolve_kanban_worktree_path(&repo, &root).unwrap_err();
        assert_eq!(
            root_error.kind(),
            KanbanWorktreeErrorKind::OutsideWorktreesRoot
        );
        let relative_error = resolve_kanban_worktree_path(&repo, Path::new("relative"));
        assert_eq!(
            relative_error.unwrap_err().kind(),
            KanbanWorktreeErrorKind::NotAbsolute
        );
    }

    #[cfg(unix)]
    #[test]
    fn kanban_parent_segment_after_symlink_is_rejected_lexically() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        let root = repo.join(".worktrees");
        let outside = temp.path().join("outside");
        fs::create_dir_all(repo.join(".git")).unwrap();
        fs::create_dir_all(&root).unwrap();
        fs::create_dir(&outside).unwrap();
        symlink(&outside, root.join("lt")).unwrap();

        let requested = root.join("lt").join("..").join("x");
        let error = resolve_kanban_worktree_path(&repo, &requested).unwrap_err();
        assert_eq!(error.kind(), KanbanWorktreeErrorKind::OutsideWorktreesRoot);
    }

    #[cfg(unix)]
    #[test]
    fn kanban_symlink_anchor_and_existing_card_keep_as_written_path() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        let volume = temp.path().join("volume").join("worktrees");
        fs::create_dir_all(repo.join(".git")).unwrap();
        fs::create_dir_all(&volume).unwrap();
        symlink(&volume, repo.join(".worktrees")).unwrap();
        let target = repo.join(".worktrees").join("feature");

        assert_eq!(kanban_repo_anchor(&target).unwrap(), Some(repo.clone()));
        assert_eq!(
            resolve_kanban_worktree_path(&repo, &target).unwrap(),
            target
        );
        fs::create_dir(&target).unwrap();
        let existing = resolve_kanban_worktree_path(&repo, &target).unwrap();
        assert_eq!(existing, target);
        assert_eq!(
            fs::canonicalize(existing).unwrap(),
            fs::canonicalize(volume.join("feature")).unwrap()
        );
    }

    #[cfg(unix)]
    #[test]
    fn kanban_symlink_into_another_repository_fails_closed() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        let other = temp.path().join("other");
        fs::create_dir_all(repo.join(".git")).unwrap();
        fs::create_dir_all(other.join(".git")).unwrap();
        fs::create_dir(other.join("sub")).unwrap();
        symlink(other.join("sub"), repo.join(".worktrees")).unwrap();
        let target = repo.join(".worktrees").join("feature");
        let error = resolve_kanban_worktree_path(&repo, &target).unwrap_err();
        assert_eq!(error.kind(), KanbanWorktreeErrorKind::DifferentRepository);
        assert!(!other.join("sub").join("feature").exists());
    }

    #[cfg(unix)]
    #[test]
    fn kanban_nested_symlink_cannot_escape_the_physical_root() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        let root = repo.join(".worktrees");
        let outside = temp.path().join("outside");
        fs::create_dir_all(repo.join(".git")).unwrap();
        fs::create_dir_all(&root).unwrap();
        fs::create_dir(&outside).unwrap();
        symlink(&outside, root.join("escape")).unwrap();
        let target = root.join("escape").join("feature");
        let error = resolve_kanban_worktree_path(&repo, &target).unwrap_err();
        assert_eq!(error.kind(), KanbanWorktreeErrorKind::PhysicalEscape);
    }

    #[test]
    fn cold_remote_control_reaches_preexisting_children_but_not_successors() {
        let mut registry = RemoteSubagentRegistry::default();
        assert!(registry.start("alpha", "ALPHA_GOAL"));
        assert!(registry.start("bravo", "BRAVO_GOAL"));
        let cold = registry.cold_list();
        assert_eq!(cold.len(), 2);
        assert!(cold.iter().all(|child| child.accepting_steer));

        registry.steer("alpha", "STEER_MARK").unwrap();
        registry.interrupt("bravo").unwrap();
        assert!(registry.complete("alpha"));
        assert_eq!(registry.pending_steer("alpha"), &["STEER_MARK"]);
        let owner_terminal = registry.cold_list();
        let cold_terminal = registry.cold_list();
        assert_eq!(owner_terminal, cold_terminal);
        assert!(owner_terminal.iter().any(|child| {
            child.subagent_id == "alpha" && child.status == RemoteSubagentStatus::Completed
        }));
        assert!(owner_terminal.iter().any(|child| {
            child.subagent_id == "bravo" && child.status == RemoteSubagentStatus::Interrupted
        }));

        assert!(registry.start("charlie", "CHARLIE_GOAL"));
        assert_eq!(
            registry.steer("alpha", "stale"),
            Err(RemoteControlRefusal::NotRunning)
        );
        assert_eq!(
            registry.interrupt("bravo"),
            Err(RemoteControlRefusal::NotRunning)
        );
        assert_eq!(registry.pending_steer("charlie").len(), 0);
        assert!(registry.complete("charlie"));
        assert!(!registry.complete("charlie"));
    }

    #[test]
    fn missing_rpc_method_messages_work_without_numeric_codes() {
        assert_eq!(
            classify_subagent_control_error(Some(JSON_RPC_METHOD_NOT_FOUND_CODE), "", true),
            SubagentControlReply::MissingMethod
        );
        for message in [
            "Method Not Found",
            "JSON-RPC error -32601",
            "UNKNOWN METHOD: steer",
            "No Such Method",
        ] {
            assert!(is_missing_rpc_method(None, message));
            assert_eq!(
                classify_subagent_control_error(None, message, false),
                SubagentControlReply::MissingMethod
            );
        }
        assert_eq!(
            classify_subagent_control_error(Some(-32_000), "", true),
            SubagentControlReply::NoReply
        );
        assert_eq!(
            classify_subagent_control_error(Some(-32_000), "", false),
            SubagentControlReply::Refused
        );
    }

    #[test]
    fn missing_method_disables_only_that_action_without_version_guessing() {
        let mut state = SubagentControlState::default();
        let feedback = state.settle(SubagentAction::Steer, SubagentControlReply::MissingMethod);
        assert_eq!(
            feedback.outcome,
            SubagentControlOutcome::UnsupportedByBackend
        );
        assert_eq!(feedback.notice_key, SUBAGENT_STEER_UNAVAILABLE_KEY);
        assert!(!feedback.clear_steer_draft);
        assert!(!feedback.can_retry);
        assert!(!state.is_control_enabled(SubagentAction::Steer));
        assert!(state.is_control_enabled(SubagentAction::Interrupt));
        let notice = subagent_control_english_notice(feedback.notice_key).unwrap();
        assert!(notice.contains("cannot steer subagents"));
        assert!(!notice.contains("too old"));
        assert!(!notice.contains("version"));

        let refused = state.settle(SubagentAction::Interrupt, SubagentControlReply::Refused);
        assert_eq!(refused.outcome, SubagentControlOutcome::Refused);
        assert!(refused.can_retry);
        assert!(state.is_control_enabled(SubagentAction::Interrupt));
    }

    #[test]
    fn no_reply_is_unconfirmed_not_refused_and_never_clears_the_draft() {
        let mut state = SubagentControlState::default();
        let unconfirmed = state.settle(SubagentAction::Steer, SubagentControlReply::NoReply);
        assert_eq!(unconfirmed.outcome, SubagentControlOutcome::Unconfirmed);
        assert_ne!(unconfirmed.outcome, SubagentControlOutcome::Refused);
        assert_eq!(unconfirmed.notice_key, SUBAGENT_REQUEST_UNCONFIRMED_KEY);
        assert!(!unconfirmed.clear_steer_draft);
        assert!(unconfirmed.can_retry);
        assert!(state.is_control_enabled(SubagentAction::Steer));
        assert_eq!(
            state.settle(SubagentAction::Steer, SubagentControlReply::NoReply),
            unconfirmed
        );

        let accepted = state.settle(SubagentAction::Steer, SubagentControlReply::Accepted);
        assert_eq!(accepted.outcome, SubagentControlOutcome::SteerQueued);
        assert!(accepted.clear_steer_draft);
        assert!(!accepted.can_retry);
    }

    #[test]
    fn desktop_control_catalog_lists_expected_keys_and_unconfirmed_notice() {
        assert_eq!(
            SUBAGENT_CONTROL_TRANSLATION_KEYS,
            [
                SUBAGENT_REQUEST_REJECTED_KEY,
                SUBAGENT_REQUEST_UNCONFIRMED_KEY,
                SUBAGENT_STEER_QUEUED_KEY,
                SUBAGENT_STOP_REQUESTED_KEY,
                SUBAGENT_STEER_UNAVAILABLE_KEY,
                SUBAGENT_STOP_UNAVAILABLE_KEY,
            ]
        );
        assert!(SUBAGENT_CONTROL_TRANSLATION_KEYS.contains(&SUBAGENT_REQUEST_UNCONFIRMED_KEY));
        let keys = BTreeSet::from(SUBAGENT_CONTROL_TRANSLATION_KEYS);
        assert_eq!(
            missing_subagent_control_translation_keys(&keys),
            Vec::<&str>::new()
        );
        for key in SUBAGENT_CONTROL_TRANSLATION_KEYS {
            assert!(subagent_control_english_notice(key).is_some(), "{key}");
        }
        let mut incomplete = BTreeSet::from(SUBAGENT_CONTROL_TRANSLATION_KEYS);
        assert!(incomplete.remove(SUBAGENT_REQUEST_UNCONFIRMED_KEY));
        assert_eq!(
            missing_subagent_control_translation_keys(&incomplete),
            vec![SUBAGENT_REQUEST_UNCONFIRMED_KEY]
        );
    }

    #[test]
    fn fade_scroll_contains_layout_and_masks_for_legacy_chromium() {
        assert!(scroll_fade_y_has_safe_containment(
            SCROLL_FADE_Y_FALLBACK_CSS
        ));
        assert!(scroll_fade_y_has_safe_containment(
            "@utility scroll-fade-y { contain: content; mask-image: none; }"
        ));
        assert!(!scroll_fade_y_has_safe_containment(
            "@utility scroll-fade-y { mask-image: none; }"
        ));
        assert!(!scroll_fade_y_has_safe_containment(
            "@utility scroll-fade-y { contain: paint; mask-image: none; }"
        ));
        assert!(!scroll_fade_y_has_safe_containment(
            "@utility scroll-fade-y { contain: layout; }"
        ));
    }
}
