//! Application state, commands, events, and keyboard actions for the TUI.

#![forbid(unsafe_code)]

use std::collections::{BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use hermes_core::{
    AgentEvent, ApprovalChoice, HermesError, SecretScope, SessionId, SessionMetadata, ThemeName,
    TokenUsage,
};
use hermes_security::Redactor;
use hermes_security::approval::RiskLevel;
use time::OffsetDateTime;

use crate::paste::{PasteDecision, PasteLimits, PastePlaceholder, paste_decision};
use crate::reasoning::{
    LeadingReasoningTracker, split_reasoning, starts_with_partial_opening_tag,
    visible_junction_opens_reasoning, visible_stream_projection,
};
use crate::schedule_card::{
    SuggestionKey, SuggestionKeyGate, SuggestionKeyRoute, typing_past_suggestion, writing_past_card,
};
use crate::theme::Palette;

/// Default selection in [`ModalKind::Approval`]: index `2` (`Deny`, fail closed).
pub const DEFAULT_APPROVAL_SELECTION: usize = 2;

/// Delay after an approval panel's first draw during which keys that would
/// approve it are ignored.
///
/// A keystroke intended for the composer can land on a panel that has just
/// painted. For this window only deny, cancel, and navigation act; approving
/// keys are swallowed and do not move the highlight, so a later deliberate
/// Enter cannot commit a stray selection.
pub const APPROVAL_KEY_GRACE: Duration = Duration::from_millis(500);

/// Maximum committed entries retained in [`AppState::transcript`].
pub const MAX_TRANSCRIPT_ENTRIES: usize = 2_000;

/// Maximum UTF-8 byte length retained in each streaming buffer (`1 MiB`).
pub const MAX_STREAMING_BYTES: usize = 1024 * 1024;

/// Maximum prompts retained in [`AppState::input_history`].
pub const MAX_INPUT_HISTORY: usize = 500;

/// Maximum UTF-8 bytes retained in the unexpanded interactive composer.
pub const MAX_COMPOSER_BYTES: usize = 64 * 1024;

/// Maximum UTF-8 bytes submitted after collapsed-paste tokens are expanded.
///
/// The composer itself stays small so terminal editing remains responsive, but
/// a collapsed paste must reach the agent as the text the person pasted. This
/// matches the store's per-message bound and leaves ordinary pastes far below
/// it.
const MAX_SUBMISSION_BYTES: usize = 32 * 1024 * 1024;

/// Maximum collapsed pastes retained for one composer.
///
/// Each placeholder keeps its full original text so submitting its token sends
/// the whole paste. The bound only reclaims placeholders a person abandoned.
const MAX_PASTE_PLACEHOLDERS: usize = 64;

/// Maximum prompts queued to run after the active turn.
pub const MAX_PENDING_NEXT_PROMPTS: usize = 32;

/// Maximum images attached to one composer submission.
pub const MAX_ATTACHED_IMAGES: usize = 16;

/// Maximum UTF-8 byte length of one staged or queued image reference.
///
/// An attachment is a path or `data:` URI reference, not the decoded image,
/// so the bound keeps a hostile paste from parking unbounded bytes in
/// composer state while leaving ordinary references and inline data URIs far
/// below it.
pub const MAX_ATTACHED_IMAGE_BYTES: usize = 256 * 1024;

/// Maximum combined UTF-8 bytes of every staged and queued image reference.
pub const MAX_TOTAL_QUEUED_IMAGE_BYTES: usize = 4 * 1024 * 1024;

/// Keep the images that fit the per-image and total byte budgets.
///
/// An oversized reference is never retained; later entries are dropped once
/// the count or the running total budget is exhausted, so the oldest
/// attachments a person staged survive first.
fn bounded_images(images: impl IntoIterator<Item = String>, queued_bytes: usize) -> Vec<String> {
    let mut kept = Vec::new();
    let mut total = queued_bytes.min(MAX_TOTAL_QUEUED_IMAGE_BYTES);
    for image in images {
        if kept.len() >= MAX_ATTACHED_IMAGES || total >= MAX_TOTAL_QUEUED_IMAGE_BYTES {
            break;
        }
        if image.len() > MAX_ATTACHED_IMAGE_BYTES
            || total.saturating_add(image.len()) > MAX_TOTAL_QUEUED_IMAGE_BYTES
        {
            continue;
        }
        total = total.saturating_add(image.len());
        kept.push(image);
    }
    kept
}

/// One queued prompt plus the images submitted on the same Enter.
///
/// A slash command that runs a turn carries its attached images here instead
/// of dropping them, and `/queue` keeps them behind the command's own turn.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QueuedPrompt {
    /// Prompt text to submit.
    pub text: String,
    /// Image references attached to the same submission.
    pub images: Vec<String>,
    /// Whether the text is literal user input, never a slash command.
    pub literal: bool,
}

impl QueuedPrompt {
    /// Build a plain queued prompt without images.
    #[must_use]
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            images: Vec::new(),
            literal: false,
        }
    }

    /// Attach images, retaining at most [`MAX_ATTACHED_IMAGES`] and dropping
    /// any reference over [`MAX_ATTACHED_IMAGE_BYTES`].
    #[must_use]
    pub fn with_images(mut self, images: Vec<String>) -> Self {
        self.images = images
            .into_iter()
            .filter(|image| image.len() <= MAX_ATTACHED_IMAGE_BYTES)
            .take(MAX_ATTACHED_IMAGES)
            .collect();
        self
    }
}

/// Maximum child-agent rows retained in [`AppState::subagents`].
pub const MAX_SUBAGENTS: usize = 128;

/// Maximum superseded approval `call_id`s queued for explicit denial.
const MAX_PENDING_DENIALS: usize = 256;

/// Usage line shown when `/approvals` receives no or an unknown subcommand,
/// matching the shared control-command contract.
const APPROVALS_USAGE: &str =
    "Usage: /approvals preapproved | off | disable | ask | safe | smart | yolo";

/// Usage line shown when `/yolo` receives an argument it does not know.
///
/// A mistyped "off" must not toggle approvals off, so any argument outside
/// `on` / `off` is answered with this text and changes nothing.
const YOLO_USAGE: &str = "Usage: /yolo [on|off]";

/// The `/reasoning` usage line, naming the valid argument forms.
///
/// Any argument outside one canonical effort level, one display setting, or
/// the scope flags is answered with this text and changes nothing.
fn reasoning_usage_line() -> String {
    format!(
        "Usage: /reasoning [--global|--session] <{}> | show | hide | full | clamp",
        CANONICAL_REASONING_EFFORTS.join("|")
    )
}

/// A `/reasoning` display setting: whether reasoning is shown, and whether an
/// expanded block carries its full text or stays clamped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningDisplay {
    /// Show reasoning blocks (`show`).
    Show,
    /// Hide reasoning blocks (`hide`).
    Hide,
    /// Show reasoning blocks without clamping their text (`full`).
    Full,
    /// Show reasoning blocks clamped to their line cap (`clamp`).
    Clamp,
}

impl ReasoningDisplay {
    /// Whether this setting keeps reasoning blocks visible.
    #[must_use]
    pub const fn shows(self) -> bool {
        !matches!(self, Self::Hide)
    }

    /// Whether this setting lifts the reasoning line clamp.
    #[must_use]
    pub const fn full(self) -> bool {
        matches!(self, Self::Full)
    }

    /// The status message the setting reports once applied.
    #[must_use]
    pub fn notice(self) -> String {
        match self {
            Self::Show => "Reasoning display ON.".to_owned(),
            Self::Hide => "Reasoning display OFF.".to_owned(),
            Self::Full => "Reasoning display ON (full text).".to_owned(),
            Self::Clamp => "Reasoning display ON (clamped).".to_owned(),
        }
    }
}

/// The display setting a `/reasoning` value names, or `None` when it is not
/// one.
fn reasoning_display_setting(value: &str) -> Option<ReasoningDisplay> {
    match value {
        "show" => Some(ReasoningDisplay::Show),
        "hide" => Some(ReasoningDisplay::Hide),
        "full" => Some(ReasoningDisplay::Full),
        "clamp" => Some(ReasoningDisplay::Clamp),
        _ => None,
    }
}

/// Maximum Unicode scalar values accepted for a `/fork <label>` argument.
pub const MAX_FORK_LABEL_CHARS: usize = 120;

/// Errors produced by terminal setup, rendering, and interactive state.
#[derive(Debug, thiserror::Error)]
pub enum TuiError {
    /// Terminal or operating-system I/O failure.
    #[error("terminal I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Terminal capability or rendering failure.
    #[error("terminal error: {0}")]
    Terminal(String),
    /// Session loading or persistence failure.
    #[error("session error: {0}")]
    Session(String),
    /// Invalid interactive input or state transition.
    #[error("invalid TUI input: {0}")]
    InvalidInput(String),
}

impl From<TuiError> for HermesError {
    fn from(value: TuiError) -> Self {
        match value {
            TuiError::Io(error) => Self::Io(error),
            TuiError::Terminal(message) => Self::Protocol(message),
            TuiError::Session(message) => Self::Storage(message),
            TuiError::InvalidInput(message) => Self::Validation(message),
        }
    }
}

/// Static help text for one interactive slash command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlashCommandSpec {
    /// Command name including its leading slash.
    pub name: &'static str,
    /// Short description displayed in completion and palette views.
    pub description: &'static str,
}

/// Slash commands offered by completion and the command palette.
pub const SLASH_COMMANDS: &[SlashCommandSpec] = &[
    SlashCommandSpec {
        name: "/help",
        description: "Show keyboard shortcuts and command help",
    },
    SlashCommandSpec {
        name: "/new",
        description: "Start a new conversation",
    },
    SlashCommandSpec {
        name: "/sessions",
        description: "Browse and switch sessions",
    },
    SlashCommandSpec {
        name: "/theme",
        description: "Cycle themes or select a theme by name",
    },
    SlashCommandSpec {
        name: "/model",
        description: "Show or change the active model",
    },
    SlashCommandSpec {
        name: "/reasoning",
        description: "Show or change the live reasoning effort",
    },
    SlashCommandSpec {
        name: "/skills",
        description: "Show information about available skills",
    },
    SlashCommandSpec {
        name: "/memory",
        description: "Show information about persistent memory",
    },
    SlashCommandSpec {
        name: "/clear",
        description: "Clear the visible transcript",
    },
    SlashCommandSpec {
        name: "/compact",
        description: "Compact conversation context now",
    },
    SlashCommandSpec {
        name: "/undo",
        description: "Roll back workspace to the last checkpoint",
    },
    SlashCommandSpec {
        name: "/retry",
        description: "Take back the last exchange and run it again",
    },
    SlashCommandSpec {
        name: "/fork",
        description: "Fork the active session into a new branch",
    },
    SlashCommandSpec {
        name: "/plan",
        description: "Toggle read-only plan mode",
    },
    SlashCommandSpec {
        name: "/approvals",
        description: "Toggle preapproved-only approval behavior",
    },
    SlashCommandSpec {
        name: "/yolo",
        description: "Toggle yolo mode (per-session approvals)",
    },
    SlashCommandSpec {
        name: "/status",
        description: "Show active session, model, and mode status",
    },
    SlashCommandSpec {
        name: "/cron",
        description: "Show scheduled cron jobs summary",
    },
    SlashCommandSpec {
        name: "/hooks",
        description: "Show configured tool hook status",
    },
    SlashCommandSpec {
        name: "/agents",
        description: "Show live, queued, and finished subagent work",
    },
    SlashCommandSpec {
        name: "/queue",
        description: "Queue the next message after the active turn",
    },
    SlashCommandSpec {
        name: "/steer",
        description: "Redirect the active agent turn",
    },
    SlashCommandSpec {
        name: "/stop",
        description: "Cancel the active agent turn",
    },
    SlashCommandSpec {
        name: "/quit",
        description: "Exit the terminal interface",
    },
];

/// The active modal overlay, if any.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ModalKind {
    /// No modal is displayed; keys go to the composer.
    #[default]
    None,
    /// A security approval awaiting an explicit human decision.
    Approval {
        /// Tool call to which the decision applies.
        call_id: String,
        /// Name of the tool requesting approval.
        tool: String,
        /// Redacted short preview of the gated invocation.
        command: String,
        /// Assessed security risk.
        risk: RiskLevel,
        /// Human-readable policy reason.
        reason: String,
        /// Selected choice: once, session, or deny (zero through two; defaults to deny).
        selected: usize,
        /// A job suggestion the person may dismiss by typing a message.
        optional: bool,
    },
    /// Searchable slash-command picker.
    CommandPalette {
        /// Current case-insensitive command filter.
        query: String,
        /// Index in the filtered command list.
        selected: usize,
    },
    /// Searchable session picker.
    SessionPicker {
        /// Current case-insensitive title or ID filter.
        query: String,
        /// Index in the filtered session list.
        selected: usize,
    },
    /// Keyboard and slash-command help overlay.
    Help,
}

/// Display state for a single tool invocation in the transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCard {
    /// Provider-assigned call identifier.
    pub call_id: String,
    /// Registered tool name.
    pub name: String,
    /// Redacted short argument summary.
    pub summary: String,
    /// Whether the invocation is still executing.
    pub running: bool,
    /// Success or failure, absent while no result is available.
    pub ok: Option<bool>,
    /// Wall-clock execution time in milliseconds.
    pub duration_ms: Option<u64>,
    /// Short tool-result preview.
    pub preview: String,
    /// Whether detailed output is collapsed.
    pub collapsed: bool,
}

/// One subagent row in the sidebar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubagentItem {
    /// Child session identifier.
    pub child_id: SessionId,
    /// Role or task label.
    pub label: String,
    /// Current lifecycle state.
    pub state: String,
}

/// A timestamped entry in the visible conversation transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TranscriptEntry {
    /// A user-authored prompt or steering message.
    User {
        /// Message body.
        content: String,
        /// Creation time in UTC.
        timestamp: OffsetDateTime,
    },
    /// An assistant response with optional reasoning.
    Assistant {
        /// Final or incrementally committed response text.
        content: String,
        /// Optional reasoning trace.
        reasoning: Option<String>,
        /// Whether this entry's reasoning is expanded.
        show_reasoning: bool,
        /// Creation time in UTC.
        timestamp: OffsetDateTime,
    },
    /// A tool invocation card.
    Tool(ToolCard),
    /// A local informational, warning, or error notice.
    SystemNotice {
        /// Severity label such as `info`, `warn`, or `error`.
        level: String,
        /// Notice body.
        message: String,
    },
}

/// Session-only flag a model picker appends after its choice.
pub const TUI_SESSION_MODEL_FLAG: &str = "--tui-session";

/// Reasoning levels a typed or picked `/model --reasoning` argument may name.
pub const CANONICAL_REASONING_EFFORTS: &[&str] = &[
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "ultra",
    "persistent",
    "false",
    "disabled",
    "max",
];

/// Option names a phone or chat app may spell with a Unicode dash instead of `--`.
const TYPED_MODEL_OPTION_NAMES: &[&str] = &[
    "provider",
    "reasoning",
    "global",
    "session",
    "refresh",
    "once",
];

fn is_typed_option_dash(character: char) -> bool {
    matches!(character, '\u{2010}'..='\u{2015}' | '\u{2212}')
}

fn is_normalizable_dash(character: char) -> bool {
    matches!(character, '\u{2012}'..='\u{2015}')
}

/// Whether a typed word starts with a dash of any kind and is therefore an
/// option, never part of a model id.
#[must_use]
pub fn is_model_option_word(word: &str) -> bool {
    word.chars()
        .next()
        .is_some_and(|first| first == '-' || is_typed_option_dash(first))
}

fn normalize_typed_model_word(word: &str) -> String {
    let Some(first) = word.chars().next() else {
        return String::new();
    };
    if !is_normalizable_dash(first) {
        return word.to_owned();
    }
    let rest = word.get(first.len_utf8()..).unwrap_or_default();
    if TYPED_MODEL_OPTION_NAMES.contains(&rest) {
        format!("--{rest}")
    } else {
        word.to_owned()
    }
}

/// Split a typed `/model` argument into words.
///
/// A phone or chat app turns a typed `--provider` into a Unicode dash followed
/// by the option name; that spelling is read back as the canonical option.
#[must_use]
pub fn typed_model_words(arg: &str) -> Vec<String> {
    arg.split_whitespace()
        .map(normalize_typed_model_word)
        .collect()
}

/// Why a typed or picked `/model` argument was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelArgumentError {
    /// No model id preceded the first option.
    MissingModel,
    /// An option outside the canonical control contract.
    UnsupportedOption(String),
    /// A value-taking option had no value.
    MissingOptionValue(String),
    /// A reasoning level outside [`CANONICAL_REASONING_EFFORTS`].
    InvalidReasoning(String),
}

/// A parsed canonical `/model` mutation payload.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CanonicalModelPayload {
    /// Model id; a local catalog id may contain spaces.
    pub model: String,
    /// Explicit provider, when the argument named one.
    pub provider: Option<String>,
    /// Reasoning level, when the argument named one.
    pub reasoning: Option<String>,
}

/// Parse a typed `/model` argument.
///
/// Everything before the first option is the model id, so a local gateway's
/// ids can contain spaces. `--provider` and `--reasoning` take one non-option
/// value; any other option, including an unsupported session scope, is
/// refused rather than silently folded into the model id.
pub fn parse_typed_model_payload(arg: &str) -> Result<CanonicalModelPayload, ModelArgumentError> {
    let mut words = typed_model_words(arg);
    let option_at = words
        .iter()
        .position(|word| is_model_option_word(word.as_str()))
        .unwrap_or(words.len());
    let options = words.split_off(option_at);
    let model = words.join(" ");
    if model.is_empty() {
        return Err(ModelArgumentError::MissingModel);
    }
    let mut payload = CanonicalModelPayload {
        model,
        ..CanonicalModelPayload::default()
    };
    let mut options = options.into_iter();
    while let Some(flag) = options.next() {
        if flag == TUI_SESSION_MODEL_FLAG {
            // The picker's session scope is already this chat's scope.
        } else if flag == "--provider" {
            let Some(value) = options.next() else {
                return Err(ModelArgumentError::MissingOptionValue(flag));
            };
            if is_model_option_word(&value) {
                return Err(ModelArgumentError::MissingOptionValue(flag));
            }
            payload.provider = Some(value);
        } else if flag == "--reasoning" {
            let Some(value) = options.next() else {
                return Err(ModelArgumentError::MissingOptionValue(flag));
            };
            if is_model_option_word(&value) {
                return Err(ModelArgumentError::MissingOptionValue(flag));
            }
            let level = value.to_ascii_lowercase();
            if !CANONICAL_REASONING_EFFORTS.contains(&level.as_str()) {
                return Err(ModelArgumentError::InvalidReasoning(value));
            }
            payload.reasoning = Some(level);
        } else {
            return Err(ModelArgumentError::UnsupportedOption(flag));
        }
    }
    Ok(payload)
}

fn strip_session_flag(arg: &str) -> Option<&str> {
    let trimmed = arg.trim_end();
    for flag in [TUI_SESSION_MODEL_FLAG, "--session"] {
        let marker = format!(" {flag}");
        if let Some(head) = trimmed.strip_suffix(&marker) {
            return Some(head);
        }
    }
    None
}

fn take_trailing_value<'a>(rest: &'a str, flag: &str) -> Option<(&'a str, String)> {
    let trimmed = rest.trim_end();
    let marker = format!(" {flag} ");
    let index = trimmed.rfind(&marker)?;
    let value = trimmed.get(index.saturating_add(marker.len())..)?;
    if value.is_empty() || value.chars().any(char::is_whitespace) {
        return None;
    }
    let head = trimmed.get(..index)?;
    Some((head, value.to_owned()))
}

/// Whether a candidate model id still carries an unconsumed value-taking
/// option.
///
/// A picker trails its flags after the id in a fixed order, so an option word
/// left inside the id only happens when `--reasoning` was spelled before
/// `--provider`; the typed parser reads that spelling instead.
fn model_candidate_has_unconsumed_option(model: &str) -> bool {
    typed_model_words(model)
        .iter()
        .any(|word| matches!(word.as_str(), "--provider" | "--reasoning"))
}

/// Parse a model picker's choice.
///
/// A picker appends `--provider`, `--reasoning`, and the session flag after a
/// listed id; the id may itself contain spaces and Unicode dashes. Flags that
/// arrive out of the picker's order fall back to the typed parser cleanly.
pub fn parse_picked_model_payload(arg: &str) -> Result<CanonicalModelPayload, ModelArgumentError> {
    let Some(session_stripped) = strip_session_flag(arg) else {
        return Err(ModelArgumentError::MissingModel);
    };
    let mut rest = session_stripped;
    let mut reasoning = None;
    if let Some((head, value)) = take_trailing_value(rest, "--reasoning") {
        let level = value.to_ascii_lowercase();
        if !CANONICAL_REASONING_EFFORTS.contains(&level.as_str()) {
            return Err(ModelArgumentError::InvalidReasoning(value));
        }
        reasoning = Some(level);
        rest = head;
    }
    let mut provider = None;
    if let Some((head, value)) = take_trailing_value(rest, "--provider") {
        provider = Some(value);
        rest = head;
    }
    let model = rest.trim();
    if model.is_empty() {
        return Err(ModelArgumentError::MissingModel);
    }
    if model_candidate_has_unconsumed_option(model) {
        return parse_typed_model_payload(session_stripped);
    }
    Ok(CanonicalModelPayload {
        model: model.to_owned(),
        provider,
        reasoning,
    })
}

/// Parse a `/model` argument the way the canonical session-control contract does.
///
/// A picker's choice ends with the session flag and is read as a listed id;
/// everything else is read as typed words.
pub fn parse_canonical_model_arg(arg: &str) -> Result<CanonicalModelPayload, ModelArgumentError> {
    if strip_session_flag(arg).is_some() {
        parse_picked_model_payload(arg)
    } else {
        parse_typed_model_payload(arg)
    }
}

fn model_argument_has_options(arg: &str) -> bool {
    strip_session_flag(arg).is_some()
        || typed_model_words(arg)
            .iter()
            .any(|word| is_model_option_word(word.as_str()))
}

fn model_argument_error_message(error: &ModelArgumentError) -> String {
    match error {
        ModelArgumentError::MissingModel => {
            "Usage: /model <model> [--provider <name>] [--reasoning <level>]".to_owned()
        }
        ModelArgumentError::UnsupportedOption(option) => {
            format!("Unsupported model option '{option}'.")
        }
        ModelArgumentError::MissingOptionValue(option) => format!("{option} needs a value."),
        ModelArgumentError::InvalidReasoning(level) => {
            format!("Unknown reasoning level '{level}'.")
        }
    }
}

/// One `/approvals` subcommand, matching the shared control-command contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalsCommand {
    /// Enable preapproved-only behavior for the active session (`preapproved`).
    Preapproved,
    /// Disable preapproved-only behavior (`off`, `disable`).
    Off,
    /// Disable preapproved-only behavior and report that the requested profile
    /// approval mode was not applied (`ask`, `safe`, `smart`, `yolo`).
    ProfileMode,
}

/// An action delegated by the UI to its agent or application controller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UiAction {
    /// Submit an ordinary user prompt.
    SubmitPrompt(String),
    /// Submit a prompt together with the images attached to it.
    SubmitPromptWithImages(QueuedPrompt),
    /// Redirect an active turn with additional instructions.
    Steer(String),
    /// Redirect an active turn while carrying its attached images.
    SteerWithImages(QueuedPrompt),
    /// Switch to an existing session.
    SwitchSession(SessionId),
    /// Create and activate a new session.
    NewSession,
    /// Persist and apply a theme selection.
    ChangeTheme(ThemeName),
    /// Switch the active model and forward its full route to the driver.
    ChangeModel(CanonicalModelPayload),
    /// Compact the active session's conversation context.
    Compact,
    /// Roll back the workspace to the most recent checkpoint.
    Undo,
    /// Take back the last user exchange and run its prompt again.
    Retry,
    /// Fork the active session into a new branch with an optional label.
    ForkSession(Option<String>),
    /// Enable or disable read-only plan mode.
    SetPlanMode(bool),
    /// Change the session-scoped preapproved-only approval behavior.
    Approvals(ApprovalsCommand),
    /// Update the live session's reasoning effort through the driver's
    /// `slash.exec` route (`/reasoning [--global|--session] <effort>`).
    ///
    /// The update reaches the live session's agent immediately, never a
    /// slash-worker copy, so the very next turn uses the new effort. `global`
    /// names the upstream `--global` scope, which persists the pick in the
    /// profile configuration instead of the live session only.
    SetReasoningEffort {
        /// Canonical effort level the argument named.
        effort: String,
        /// Whether the argument spelled `--global`.
        global: bool,
    },
    /// Apply a `/reasoning` display setting (`show`, `hide`, `full`, `clamp`).
    ///
    /// The display is this interface's own state: the command handler has
    /// already applied it and reported the outcome, so the dispatcher has
    /// nothing further to forward.
    SetReasoningDisplay(ReasoningDisplay),
    /// Set or toggle the live session's yolo approvals through the driver's
    /// `slash.exec` route (`/yolo [on|off]`).
    ///
    /// `None` toggles the session's current approval state; `Some(true)` and
    /// `Some(false)` set it explicitly. The update reaches the live session's
    /// approval gate immediately, never a slash-worker copy.
    SetSessionYolo(Option<bool>),
    /// Display active session, model, and mode status.
    ShowStatus,
    /// Display a summary of scheduled cron jobs.
    ShowCron,
    /// Display the configured tool-hook status.
    ShowHooks,
    /// Display live and queued delegated subagent work.
    ShowAgents,
    /// Request cancellation of the active turn.
    CancelTurn,
    /// Return an approval decision for a gated invocation.
    ApprovalDecision {
        /// Tool call to which the decision applies.
        call_id: String,
        /// Human approval choice.
        choice: ApprovalChoice,
    },
    /// Exit the application.
    Quit,
}

/// Complete mutable state required by the terminal renderer and event loop.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct AppState {
    /// Active Hermes profile name.
    pub profile: String,
    /// Active provider identifier.
    pub provider: String,
    /// Active model identifier.
    pub model: String,
    available_models: Vec<String>,
    /// Selected visual theme.
    pub theme: ThemeName,
    /// Whether terminal colors are disabled.
    pub no_color: bool,
    /// Resolved semantic palette.
    pub palette: Palette,
    /// Optional translation catalog; `None` renders all labels verbatim.
    pub i18n: Option<hermes_core::I18nCatalog>,
    /// Active session identifier.
    pub session_id: SessionId,
    /// Human-readable active session title.
    pub session_title: String,
    /// Cumulative session token usage.
    pub usage: TokenUsage,
    /// Committed transcript entries.
    pub transcript: Vec<TranscriptEntry>,
    /// Visible assistant text accumulated for the current stream.
    pub streaming_text: String,
    /// Raw assistant text accumulated for the current stream, including inline
    /// reasoning tags.
    streaming_raw: String,
    /// Reasoning accumulated from structured reasoning deltas for the current stream.
    pub streaming_reasoning: String,
    /// Terminal-safe projection of the streaming reply, carrying a sequence
    /// split across two deltas until the rest arrives.
    terminal: TerminalText,
    /// Whether the current turn/segment has painted its first visible reply text.
    pub visible_shown: bool,
    /// Whether the first visible reply delta must bypass the event-drain batch.
    immediate_paint: bool,
    /// Incremental fast-path state for a leading unclosed reasoning block.
    leading_reasoning: LeadingReasoningTracker,
    /// Transcript scroll offset in rendered lines.
    pub scroll_offset: usize,
    /// Whether rendering should keep following new output.
    pub auto_follow: bool,
    pub(crate) terminal_transcript_size: Option<(u16, u16)>,
    /// Current composer text.
    pub composer: String,
    /// Line threshold at which a paste collapses to a placeholder.
    pub paste_collapse_lines: usize,
    /// Character threshold at which a paste collapses to a placeholder.
    pub paste_collapse_chars: usize,
    /// Collapsed pastes whose full text is sent when their token is submitted.
    pasted_texts: VecDeque<PastePlaceholder>,
    /// Next paste placeholder number used to keep tokens unique.
    paste_counter: usize,
    /// Whether the composer currently holds pasted command-looking text that
    /// must be sent as a prompt rather than executed as a slash command.
    pasted_command_pending: bool,
    /// Images staged for the next composer submission.
    pub attached_images: Vec<String>,
    /// Submitted prompts and commands, oldest first.
    pub input_history: Vec<String>,
    /// Current history index, or `None` when not navigating history.
    pub history_index: Option<usize>,
    /// Slash commands matching the current composer prefix.
    pub slash_suggestions: Vec<SlashCommandSpec>,
    /// The composer text the held slash suggestions answer; differs from the
    /// typed text while a refresh is in flight.
    pub slash_suggestions_for: String,
    /// Selected slash-completion index.
    pub slash_selected: usize,
    /// Images the slash command currently running will consume.
    slash_submit_images: Option<Vec<String>>,
    /// Whether the session/subagent sidebar is visible.
    pub show_sidebar: bool,
    /// Whether reasoning should be shown for newly committed entries.
    pub show_thinking: bool,
    /// Reasoning effort the live session currently runs under, when known.
    ///
    /// Reported by the bare `/reasoning` form and kept current by every
    /// successful live effort update (`/reasoning <effort>`,
    /// `/model <model> --reasoning <level>`).
    pub reasoning_effort: Option<String>,
    /// Whether an expanded reasoning block carries its full text instead of
    /// staying clamped to the line cap (`/reasoning full` vs `clamp`).
    pub reasoning_full: bool,
    /// Known child-agent lifecycle rows.
    pub subagents: Vec<SubagentItem>,
    /// Session metadata used by the picker and sidebar.
    pub sessions: Vec<SessionMetadata>,
    /// Active modal overlay.
    pub modal: ModalKind,
    /// Monotonically advancing spinner frame counter.
    pub spinner_tick: usize,
    /// Whether an agent turn is currently active.
    pub is_busy: bool,
    /// Whether a cancelled turn must keep rejecting its late agent events.
    turn_output_sealed: bool,
    /// Whether read-only plan mode is currently enabled.
    pub plan_mode: bool,
    /// Optional `(level, message)` status banner.
    pub status_banner: Option<(String, String)>,
    /// Whether the application should terminate.
    pub should_quit: bool,
    /// Superseded approval call identifiers awaiting an explicit deny reply.
    pending_denials: Vec<String>,
    /// Routes keys typed over an optional job-suggestion card.
    approval_key_gate: SuggestionKeyGate,
    /// Monotonic origin for the suggestion gate's repeat-Enter window.
    approval_clock_origin: Instant,
    /// First-draw instant of the active approval panel, if it has painted.
    approval_drawn_at: Option<Instant>,
    /// Prompts queued to run after the active turn ends.
    pending_next_prompts: VecDeque<QueuedPrompt>,
}

/// Convenience alias for [`AppState`] for callers referring to `TuiState`.
pub type TuiState = AppState;

impl AppState {
    /// Creates an empty application state for an existing `session_id`.
    pub fn new(
        profile: impl Into<String>,
        provider: impl Into<String>,
        model: impl Into<String>,
        theme: ThemeName,
        no_color: bool,
        session_id: SessionId,
    ) -> Self {
        Self {
            profile: profile.into(),
            provider: provider.into(),
            model: model.into(),
            available_models: Vec::new(),
            theme,
            no_color,
            palette: Palette::for_theme(theme, no_color),
            i18n: None,
            session_id,
            session_title: "New session".to_owned(),
            usage: TokenUsage::default(),
            transcript: Vec::new(),
            streaming_text: String::new(),
            streaming_raw: String::new(),
            streaming_reasoning: String::new(),
            terminal: TerminalText::new(),
            visible_shown: false,
            immediate_paint: false,
            leading_reasoning: LeadingReasoningTracker::default(),
            scroll_offset: 0,
            auto_follow: true,
            terminal_transcript_size: None,
            composer: String::new(),
            paste_collapse_lines: crate::paste::DEFAULT_PASTE_COLLAPSE_LINES,
            paste_collapse_chars: crate::paste::DEFAULT_PASTE_COLLAPSE_CHARS,
            pasted_texts: VecDeque::new(),
            paste_counter: 0,
            pasted_command_pending: false,
            attached_images: Vec::new(),
            input_history: Vec::new(),
            history_index: None,
            slash_suggestions: Vec::new(),
            slash_suggestions_for: String::new(),
            slash_selected: 0,
            slash_submit_images: None,
            show_sidebar: true,
            show_thinking: false,
            reasoning_effort: None,
            reasoning_full: false,
            subagents: Vec::new(),
            sessions: Vec::new(),
            modal: ModalKind::None,
            spinner_tick: 0,
            is_busy: false,
            turn_output_sealed: false,
            plan_mode: false,
            status_banner: None,
            should_quit: false,
            pending_denials: Vec::new(),
            approval_key_gate: SuggestionKeyGate::new(),
            approval_clock_origin: Instant::now(),
            approval_drawn_at: None,
            pending_next_prompts: VecDeque::new(),
        }
    }

    /// Replace the model catalog used to rank `/model` queries.
    pub fn set_available_models(&mut self, models: Vec<String>) {
        self.available_models = models;
    }

    fn resolve_model_query<'a>(&'a self, query: &'a str) -> &'a str {
        crate::model_search::rank_models(&self.available_models, query)
            .first()
            .copied()
            .unwrap_or(query)
    }

    /// Queue a prompt to submit once the active turn ends.
    pub fn queue_next_prompt(&mut self, prompt: String) {
        self.queue_prompt(QueuedPrompt::text(prompt));
    }

    /// Queue one prompt entry after the active turn.
    pub fn queue_prompt(&mut self, mut prompt: QueuedPrompt) {
        truncate_to_bytes(&mut prompt.text, MAX_SUBMISSION_BYTES);
        if prompt.text.trim().is_empty() {
            return;
        }
        self.push_prompt_entry(prompt, false);
    }

    /// Queue the turn a slash command asked for, carrying its attached images.
    ///
    /// When input is already waiting, the command's own turn runs in place
    /// ahead of that queue; otherwise it joins the back. Only the input loop
    /// calls this, so a command's turn is never overtaken by a later prompt.
    pub fn queue_slash_turn(&mut self, text: String, images: Vec<String>) {
        let mut prompt = QueuedPrompt {
            text,
            images,
            literal: true,
        };
        truncate_to_bytes(&mut prompt.text, MAX_SUBMISSION_BYTES);
        if prompt.text.trim().is_empty() {
            return;
        }
        let front = !self.pending_next_prompts.is_empty();
        self.push_prompt_entry(prompt, front);
    }

    /// Insert one entry at the front or back of the bounded queue.
    ///
    /// The entry's images are bounded against the per-image and total byte
    /// budgets, so a queued prompt can never grow composer memory without
    /// bound.
    fn push_prompt_entry(&mut self, mut prompt: QueuedPrompt, front: bool) {
        prompt.images = bounded_images(prompt.images, self.queued_image_bytes());
        if self.pending_next_prompts.len() >= MAX_PENDING_NEXT_PROMPTS {
            if front {
                let _ = self.pending_next_prompts.pop_back();
            } else {
                let _ = self.pending_next_prompts.pop_front();
            }
        }
        if front {
            self.pending_next_prompts.push_front(prompt);
        } else {
            self.pending_next_prompts.push_back(prompt);
        }
    }

    /// Combined UTF-8 bytes of the composer's staged image references.
    fn attached_image_bytes(&self) -> usize {
        self.attached_images.iter().map(String::len).sum()
    }

    /// Combined UTF-8 bytes of every queued prompt's image references.
    fn pending_image_bytes(&self) -> usize {
        self.pending_next_prompts
            .iter()
            .map(|prompt| prompt.images.iter().map(String::len).sum::<usize>())
            .sum()
    }

    /// Combined UTF-8 bytes of every staged and queued image reference.
    fn queued_image_bytes(&self) -> usize {
        self.attached_image_bytes()
            .saturating_add(self.pending_image_bytes())
    }

    /// Take the oldest prompt queued for after the active turn.
    pub fn take_next_prompt(&mut self) -> Option<String> {
        self.take_next_prompt_entry().map(|prompt| prompt.text)
    }

    /// Take the oldest queued prompt with its images and literal flag intact.
    pub fn take_next_prompt_entry(&mut self) -> Option<QueuedPrompt> {
        self.pending_next_prompts.pop_front()
    }

    /// Whether any prompt is queued for after the active turn.
    #[must_use]
    pub fn has_queued_next_prompt(&self) -> bool {
        !self.pending_next_prompts.is_empty()
    }

    /// Stage one image for the next submission.
    ///
    /// Returns whether the image fit under [`MAX_ATTACHED_IMAGES`], the
    /// per-image byte bound, and the total queued byte budget.
    pub fn attach_image(&mut self, image: impl Into<String>) -> bool {
        let image = image.into();
        if self.attached_images.len() >= MAX_ATTACHED_IMAGES
            || image.len() > MAX_ATTACHED_IMAGE_BYTES
            || self.queued_image_bytes().saturating_add(image.len()) > MAX_TOTAL_QUEUED_IMAGE_BYTES
        {
            return false;
        }
        self.attached_images.push(image);
        true
    }

    /// Take every image staged for the current submission.
    pub fn take_attached_images(&mut self) -> Vec<String> {
        std::mem::take(&mut self.attached_images)
    }

    /// Put images back at the front of the composer's attached set.
    ///
    /// A slash command that fails or does not run a turn returns its images
    /// here, ahead of anything attached while it was running. The restored
    /// references are bounded against the same per-image and total byte
    /// budgets as a fresh attachment.
    pub fn restore_attached_images(&mut self, images: impl IntoIterator<Item = String>) {
        let mut restored: Vec<String> = bounded_images(images, self.queued_image_bytes());
        restored.append(&mut self.attached_images);
        restored.truncate(MAX_ATTACHED_IMAGES);
        self.attached_images = restored;
    }

    /// Images the slash command currently running may consume.
    fn take_slash_submit_images(&mut self) -> Vec<String> {
        self.slash_submit_images.take().unwrap_or_default()
    }

    /// Set the composer's paste-collapse thresholds.
    ///
    /// `0` turns a check off. A value that is not the shipped default is
    /// always honored instead of being tightened for command-looking pastes.
    pub fn set_paste_limits(&mut self, lines: usize, chars: usize) {
        self.paste_collapse_lines = lines;
        self.paste_collapse_chars = chars;
    }

    /// Insert one paste read into the composer.
    ///
    /// A read below the thresholds stays editable text. A larger read, a
    /// command-looking read that reaches the tighter command thresholds, or a
    /// split read that ended inside `{!...}` becomes an inert placeholder
    /// whose full original text is sent when the token is submitted.
    ///
    /// A placeholder label is inserted atomically: when it cannot fit whole
    /// in the composer, the label and its payload are dropped rather than
    /// leaving a half-token that can never be expanded. Abandoned placeholders
    /// whose token is no longer in the draft are reclaimed first; a live token
    /// is never evicted. When every slot is live, an inline paste is accepted
    /// only if it fits whole; a larger one is refused with a status warning
    /// rather than silently truncated. Inserting a collapsed placeholder never
    /// clears an earlier command-paste suppression.
    pub fn insert_paste(&mut self, text: &str, partial: bool) -> PasteDecision {
        let index = self.paste_counter.saturating_add(1);
        let mut decision = paste_decision(
            text,
            PasteLimits::new(self.paste_collapse_lines, self.paste_collapse_chars),
            partial,
            index,
        );
        let placeholder_label = decision.label.clone().filter(|_| decision.collapse);
        if let Some(label) = placeholder_label {
            self.reclaim_abandoned_paste_placeholders();
            let label_fits = self.composer.len().saturating_add(label.len()) <= MAX_COMPOSER_BYTES;
            if label_fits && self.pasted_texts.len() < MAX_PASTE_PLACEHOLDERS {
                self.paste_counter = index;
                self.composer.push_str(&label);
                self.pasted_texts.push_back(PastePlaceholder {
                    token: label,
                    text: text.to_owned(),
                });
            } else if !label_fits {
                // The label cannot be represented whole, so drop this paste
                // atomically instead of inserting a token prefix that could
                // never expand back to its payload.
                decision.collapse = false;
                decision.reason = None;
                decision.label = None;
            } else {
                // All retained slots are still live in the draft. Inline text
                // is acceptable only in full, because appending through the
                // bounded writer would otherwise discard an oversized tail.
                decision.collapse = false;
                decision.reason = None;
                decision.label = None;
                if self.composer.len().saturating_add(text.len()) <= MAX_COMPOSER_BYTES {
                    self.append_composer(text);
                    if decision.command {
                        self.pasted_command_pending = true;
                    }
                } else {
                    self.set_status(
                        "warning",
                        format!(
                            "Paste not inserted: all {MAX_PASTE_PLACEHOLDERS} paste slots are live \
                             and the draft cannot hold the full text. Delete a placeholder or \
                             shorten the draft before pasting again."
                        ),
                    );
                }
            }
        } else {
            self.append_composer(text);
            if decision.command {
                // A short command-looking paste stays text, but Enter must
                // send it as the person's message instead of running it.
                self.pasted_command_pending = true;
            }
        }
        self.history_index = None;
        self.refresh_slash_suggestions();
        decision
    }

    /// Append text to the composer without exceeding its UTF-8 byte bound.
    fn append_composer(&mut self, text: &str) {
        append_bounded_str(&mut self.composer, text, MAX_COMPOSER_BYTES);
    }

    /// Reclaim placeholders whose token no longer appears in the draft.
    ///
    /// A person may delete a placeholder, or history recall may replace the
    /// draft. Those payloads can never be expanded again, so their slots are
    /// reusable without touching a token that is still visible.
    fn reclaim_abandoned_paste_placeholders(&mut self) {
        let composer = &self.composer;
        self.pasted_texts
            .retain(|placeholder| composer.contains(&placeholder.token));
    }

    /// Replace composer-created paste tokens with their original text.
    ///
    /// Each folded payload expands at most once in a call. The scan is
    /// single-pass over the original string, so pasted text and a forged copy
    /// of a token can never trigger recursive expansion.
    fn expand_paste_tokens(&self, text: &str) -> String {
        if self.pasted_texts.is_empty() || !text.contains("[Pasted text #") {
            return text.to_owned();
        }
        let mut expanded = String::with_capacity(text.len());
        let mut used = BTreeSet::new();
        let mut remaining = text;
        while !remaining.is_empty() {
            let matched = self
                .pasted_texts
                .iter()
                .enumerate()
                .find(|(_, placeholder)| remaining.starts_with(&placeholder.token));
            if let Some((index, placeholder)) = matched
                && used.insert(index)
            {
                expanded.push_str(&placeholder.text);
                remaining = remaining.get(placeholder.token.len()..).unwrap_or_default();
                continue;
            }
            let Some(ch) = remaining.chars().next() else {
                break;
            };
            expanded.push(ch);
            remaining = remaining.get(ch.len_utf8()..).unwrap_or_default();
        }
        expanded
    }

    /// Expand a clarify "Other" answer when it changed. An unchanged earlier
    /// answer is already expanded and is never scanned again.
    #[must_use]
    pub fn expand_clarify_other_answer(&self, text: &str, earlier: Option<&str>) -> String {
        if earlier == Some(text) {
            text.to_owned()
        } else {
            self.expand_paste_tokens(text)
        }
    }

    /// Replace the composer with text truncated at a UTF-8 boundary.
    ///
    /// A recalled history entry is already expanded text, so paste tokens and
    /// their pending command flag are retired with the old draft.
    fn set_composer(&mut self, text: &str) {
        self.clear_composer_draft();
        self.append_composer(text);
    }

    /// Clear the draft together with every paste token and suppression flag.
    fn clear_composer_draft(&mut self) {
        self.composer.clear();
        self.pasted_texts.clear();
        self.pasted_command_pending = false;
    }

    /// Drop paste bookkeeping once the person has erased the whole composer.
    ///
    /// A placeholder token that is no longer in the composer can never be
    /// submitted, so its full text is no longer needed.
    fn clear_paste_state_if_composer_empty(&mut self) {
        if self.composer.is_empty() {
            self.pasted_texts.clear();
            self.pasted_command_pending = false;
        }
    }

    /// Attaches a loaded translation catalog to this state.
    pub fn with_i18n_catalog(mut self, catalog: hermes_core::I18nCatalog) -> Self {
        self.i18n = Some(catalog);
        self
    }

    /// Replaces or clears the translation catalog attached to this state.
    pub fn set_i18n_catalog(&mut self, catalog: Option<hermes_core::I18nCatalog>) {
        self.i18n = catalog;
    }

    /// Replaces the active session title after redacting credential shapes and
    /// stripping terminal control and Unicode bidi/format characters.
    pub fn set_session_title(&mut self, title: &str) {
        self.set_session_title_with_secrets(title, None);
    }

    /// Replaces the active session title after redacting registered secret
    /// values, credential shapes, and terminal control or Unicode bidi/format
    /// characters.
    pub fn set_session_title_with_secrets(&mut self, title: &str, secrets: Option<&SecretScope>) {
        self.session_title = redact_and_sanitize_inline_with_secrets(title, secrets);
    }

    /// Translates `key` with the attached catalog, returning `fallback` verbatim
    /// when no catalog is attached or `key` is absent.
    pub fn translate<'a>(&'a self, key: &'a str, fallback: &'a str) -> &'a str {
        let Some(catalog) = self.i18n.as_ref() else {
            return fallback;
        };
        catalog.get(key).unwrap_or(fallback)
    }

    /// Drains approval call identifiers superseded by a newer prompt or session switch.
    pub fn take_pending_denials(&mut self) -> Vec<String> {
        std::mem::take(&mut self.pending_denials)
    }

    /// Consumes the pending first-visible-delta paint request.
    ///
    /// The runner checks this after applying each event and stops draining the
    /// batch when it is set, so the first visible reply words reach the terminal
    /// without waiting for later queued deltas.
    pub fn take_immediate_paint(&mut self) -> bool {
        std::mem::take(&mut self.immediate_paint)
    }

    /// Clears per-turn/per-segment streaming text and paint state.
    fn reset_streaming(&mut self) {
        self.streaming_text.clear();
        self.streaming_raw.clear();
        self.streaming_reasoning.clear();
        self.terminal.clear();
        self.reset_stream_paint();
    }

    /// Shows the text a terminal still holds back, once, as its own reply.
    fn flush_terminal_held(&mut self) {
        let held = self.terminal.feed("", true);
        if held.is_empty() {
            return;
        }
        self.push_transcript(TranscriptEntry::Assistant {
            content: held,
            reasoning: None,
            show_reasoning: false,
            timestamp: OffsetDateTime::now_utc(),
        });
    }

    /// Clears the first-paint latch and leading-reasoning fast path.
    fn reset_stream_paint(&mut self) {
        self.visible_shown = false;
        self.immediate_paint = false;
        self.leading_reasoning.reset();
    }

    /// Appends one visible-model text delta, stripping inline reasoning from
    /// the painted projection and latching the first visible words.
    fn apply_text_delta(&mut self, delta: &str) {
        if delta.is_empty() {
            return;
        }
        if self.streaming_raw.is_empty() {
            self.streaming_text.clear();
            self.terminal.clear();
            self.reset_stream_paint();
        }

        append_bounded_str(&mut self.streaming_raw, delta, MAX_STREAMING_BYTES);
        let raw = self.streaming_raw.trim_start();

        if self.leading_reasoning.is_in_reasoning() {
            if self.leading_reasoning.should_rescan(raw) {
                let projection = visible_stream_projection(raw);
                self.leading_reasoning.observe_projection(raw, &projection);
                self.replace_streaming_visible(&projection.text);
            }
            return;
        }

        if self.visible_shown {
            if self.leading_reasoning.should_rescan(raw)
                || visible_junction_opens_reasoning(&self.streaming_text, delta)
            {
                let projection = visible_stream_projection(raw);
                self.leading_reasoning.observe_projection(raw, &projection);
                self.replace_streaming_visible(&projection.text);
            } else {
                let safe = self.terminal.feed(delta, false);
                append_bounded_str(&mut self.streaming_text, &safe, MAX_STREAMING_BYTES);
            }
            return;
        }

        if starts_with_partial_opening_tag(raw) {
            self.leading_reasoning.observe_partial(raw);
            self.streaming_text.clear();
            self.visible_shown = false;
            self.immediate_paint = false;
            return;
        }

        let projection = visible_stream_projection(raw);
        self.leading_reasoning.observe_projection(raw, &projection);
        self.replace_streaming_visible(&projection.text);
    }

    /// Replaces the painted streaming projection and updates the first-paint
    /// latch.  An empty projection always clears the latch so a later delta
    /// cannot inherit immediate paint from an earlier partial tag.
    fn replace_streaming_visible(&mut self, visible: &str) {
        self.streaming_text.clear();
        self.terminal.clear();
        let safe = terminal_text(visible);
        append_bounded_str(&mut self.streaming_text, &safe, MAX_STREAMING_BYTES);
        if self.streaming_text.is_empty() {
            self.visible_shown = false;
            self.immediate_paint = false;
        } else if !self.visible_shown {
            self.visible_shown = true;
            self.immediate_paint = true;
        }
    }

    /// Applies one structured agent event to the visible state.
    ///
    /// After an in-flight cancellation, only the current session's next
    /// `TurnStarted` or a `SessionSwitched` event can reopen the general event
    /// path. Driver statuses remain visible, and the next submitted turn's early
    /// `TurnFailed` can settle its optimistic busy state.
    #[allow(clippy::too_many_lines)]
    pub fn apply_agent_event(&mut self, event: AgentEvent) {
        if self.turn_output_sealed {
            match &event {
                AgentEvent::TurnStarted { session_id, .. } if session_id == &self.session_id => {
                    self.turn_output_sealed = false;
                }
                AgentEvent::SessionSwitched { .. } => {
                    self.turn_output_sealed = false;
                }
                AgentEvent::Status { .. } => {}
                AgentEvent::TurnFailed { session_id, .. }
                    if session_id == &self.session_id && self.is_busy => {}
                _ => return,
            }
        }
        match event {
            AgentEvent::TurnStarted { session_id, .. } => {
                if session_id != self.session_id {
                    return;
                }
                self.is_busy = true;
                self.reset_streaming();
                self.status_banner = None;
            }
            AgentEvent::TextDelta { delta } => {
                self.apply_text_delta(&delta);
            }
            AgentEvent::ReasoningDelta { delta } => {
                append_bounded_str(&mut self.streaming_reasoning, &delta, MAX_STREAMING_BYTES);
            }
            AgentEvent::ToolStarted {
                call_id,
                name,
                summary,
            } => {
                self.commit_streaming(None);
                let summary = redact_and_sanitize_inline(&summary);
                if let Some(card) = self.find_tool_card_mut(&call_id) {
                    card.name = name;
                    card.summary = summary;
                    card.running = true;
                    card.ok = None;
                } else {
                    self.push_transcript(TranscriptEntry::Tool(ToolCard {
                        call_id,
                        name,
                        summary,
                        running: true,
                        ok: None,
                        duration_ms: None,
                        preview: String::new(),
                        collapsed: false,
                    }));
                }
            }
            AgentEvent::ToolCompleted {
                call_id,
                name,
                ok,
                duration_ms,
                preview,
            } => {
                let preview = redact_and_sanitize_inline(&preview);
                if let Some(card) = self.find_tool_card_mut(&call_id) {
                    card.name = name;
                    card.running = false;
                    card.ok = Some(ok);
                    card.duration_ms = Some(duration_ms);
                    card.preview = preview;
                } else {
                    self.push_transcript(TranscriptEntry::Tool(ToolCard {
                        call_id,
                        name,
                        summary: String::new(),
                        running: false,
                        ok: Some(ok),
                        duration_ms: Some(duration_ms),
                        preview,
                        collapsed: false,
                    }));
                }
            }
            AgentEvent::ContextCompressed {
                before_messages,
                after_messages,
            } => {
                self.push_transcript(TranscriptEntry::SystemNotice {
                    level: "info".to_owned(),
                    message: format!(
                        "Context compressed from {before_messages} to {after_messages} messages."
                    ),
                });
            }
            AgentEvent::SubagentUpdated {
                child_id,
                label,
                state,
                ..
            } => {
                if let Some(item) = self
                    .subagents
                    .iter_mut()
                    .find(|item| item.child_id == child_id)
                {
                    item.label = label;
                    item.state = state;
                } else {
                    push_bounded(
                        &mut self.subagents,
                        SubagentItem {
                            child_id,
                            label,
                            state,
                        },
                        MAX_SUBAGENTS,
                    );
                }
            }
            AgentEvent::TurnCompleted {
                session_id,
                final_response,
                usage,
            } => {
                if session_id != self.session_id {
                    return;
                }
                self.commit_streaming(Some(final_response));
                self.usage.add_assign(usage);
                self.is_busy = false;
                self.auto_follow = true;
            }
            AgentEvent::Status { level, message } => {
                self.status_banner = Some((level, redact_and_sanitize_inline(&message)));
            }
            AgentEvent::ApprovalRequested {
                call_id,
                tool,
                command_preview,
                risk,
                reason,
                optional,
            } => {
                let command_preview = redact_and_sanitize_inline(&command_preview);
                let reason = redact_and_sanitize_inline(&reason);
                if let ModalKind::Approval {
                    call_id: previous, ..
                } = &self.modal
                    && *previous != call_id
                {
                    let previous = previous.clone();
                    self.queue_approval_denial(previous);
                }
                self.approval_key_gate = SuggestionKeyGate::new();
                self.approval_drawn_at = None;
                self.modal = ModalKind::Approval {
                    call_id,
                    tool,
                    command: command_preview,
                    reason,
                    risk: parse_risk_level(&risk),
                    selected: DEFAULT_APPROVAL_SELECTION,
                    optional,
                };
            }
            AgentEvent::SessionSwitched {
                session_id,
                title,
                usage,
            } => {
                if matches!(self.modal, ModalKind::Approval { .. })
                    && let ModalKind::Approval { call_id, .. } = std::mem::take(&mut self.modal)
                {
                    self.queue_approval_denial(call_id);
                }
                self.approval_drawn_at = None;
                self.session_id = session_id;
                self.reasoning_effort = None;
                // A replaced session owns its own title; never keep an older
                // session's cached title, and normalize untrusted title text
                // (including bidi/control marks) before it reaches a renderer.
                self.set_session_title(&title);
                self.usage = usage;
                self.transcript.clear();
                self.flush_terminal_held();
                self.reset_streaming();
                self.is_busy = false;
                self.scroll_offset = 0;
                self.auto_follow = true;
                self.pending_next_prompts.clear();
            }
            AgentEvent::ReplySegmentSealed { .. } => {
                self.commit_streaming(None);
            }
            AgentEvent::TurnFailed { session_id, error } => {
                if session_id != self.session_id {
                    return;
                }
                self.is_busy = false;
                self.flush_terminal_held();
                self.reset_streaming();
                // A failed turn is untrusted terminal text: redact first,
                // consume ANSI/OSC sequences and bidi controls, then redact the
                // reassembled remainder so a split credential cannot survive
                // the single first pass.
                let error = redact_and_sanitize_error_multiline(&error);
                self.set_status("error", error.clone());
                let (error_line, guidance) = split_turn_failed_guidance(&error);
                self.push_transcript(TranscriptEntry::SystemNotice {
                    level: "error".to_owned(),
                    message: error_line,
                });
                // Guidance the agent appended to the failure (retry advice,
                // verify-effects advice, or a steered correction's delivery
                // evidence) reads as its own warning line, never as more error.
                for line in guidance {
                    self.push_transcript(TranscriptEntry::SystemNotice {
                        level: "warn".to_owned(),
                        message: line,
                    });
                }
            }
            AgentEvent::TurnFinishing => {}
        }
    }

    /// Handles one terminal key and returns an action for the application
    /// controller when the key requests work outside the UI.
    pub fn handle_key(&mut self, key: KeyEvent) -> Option<UiAction> {
        self.handle_key_at(key, Instant::now())
    }

    /// Handles one terminal key at the supplied monotonic instant.
    ///
    /// The caller supplies the clock so approval grace-window behavior is
    /// deterministic in tests. Production callers use [`Self::handle_key`].
    #[allow(clippy::too_many_lines)]
    pub fn handle_key_at(&mut self, key: KeyEvent, now: Instant) -> Option<UiAction> {
        if key.kind == KeyEventKind::Release {
            return None;
        }

        let approval_active = matches!(self.modal, ModalKind::Approval { .. });
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            match key.code {
                KeyCode::Char('q' | 'c') => return Some(self.quit()),
                KeyCode::Char('k') => {
                    if !approval_active {
                        self.modal = ModalKind::CommandPalette {
                            query: String::new(),
                            selected: 0,
                        };
                    }
                    return None;
                }
                _ => {}
            }
        }
        if key.code == KeyCode::F(1) {
            if !approval_active {
                self.modal = ModalKind::Help;
            }
            return None;
        }
        if !matches!(self.modal, ModalKind::None) {
            return self.handle_modal_key(key, now);
        }

        if key.modifiers.contains(KeyModifiers::CONTROL) {
            match key.code {
                KeyCode::Char('b') => {
                    self.show_sidebar = !self.show_sidebar;
                    return None;
                }
                KeyCode::Char('t') => {
                    self.show_thinking = !self.show_thinking;
                    return None;
                }
                KeyCode::Char('n') => return Some(UiAction::NewSession),
                KeyCode::Char('s') => {
                    self.modal = ModalKind::SessionPicker {
                        query: String::new(),
                        selected: 0,
                    };
                    return None;
                }
                _ => {}
            }
        }

        match key.code {
            KeyCode::F(2) => {
                self.show_sidebar = !self.show_sidebar;
                None
            }
            KeyCode::F(3) => {
                self.show_thinking = !self.show_thinking;
                None
            }
            KeyCode::F(4) => {
                self.cycle_theme();
                None
            }
            KeyCode::Esc => {
                if self.is_busy {
                    Some(self.cancel_turn())
                } else {
                    self.clear_composer_draft();
                    self.history_index = None;
                    self.refresh_slash_suggestions();
                    None
                }
            }
            KeyCode::Enter => {
                if key.modifiers.contains(KeyModifiers::SHIFT) {
                    self.append_composer("\n");
                    self.refresh_slash_suggestions();
                    None
                } else {
                    self.submit_composer()
                }
            }
            KeyCode::Tab => {
                if let Some(command) = self.fresh_slash_row(&self.composer) {
                    self.apply_slash_suggestion(command, false);
                }
                None
            }
            KeyCode::BackTab => {
                if !self.slash_suggestions.is_empty() {
                    self.slash_selected =
                        previous_selection(self.slash_selected, self.slash_suggestions.len());
                }
                None
            }
            KeyCode::Backspace => {
                let _ = self.composer.pop();
                self.clear_paste_state_if_composer_empty();
                self.history_index = None;
                self.refresh_slash_suggestions();
                None
            }
            KeyCode::Up => {
                if self.slash_suggestions.is_empty() {
                    self.history_previous();
                } else {
                    self.slash_selected =
                        previous_selection(self.slash_selected, self.slash_suggestions.len());
                }
                None
            }
            KeyCode::Down => {
                if self.slash_suggestions.is_empty() {
                    self.history_next();
                } else {
                    self.slash_selected =
                        next_selection(self.slash_selected, self.slash_suggestions.len());
                }
                None
            }
            KeyCode::PageUp => {
                self.scroll_offset = self.scroll_offset.saturating_add(10);
                self.auto_follow = false;
                None
            }
            KeyCode::PageDown => {
                self.scroll_offset = self.scroll_offset.saturating_sub(10);
                if self.scroll_offset == 0 {
                    self.auto_follow = true;
                }
                None
            }
            KeyCode::Home => {
                self.scroll_offset = self.scroll_offset.saturating_add(1);
                self.auto_follow = false;
                None
            }
            KeyCode::End => {
                self.scroll_offset = 0;
                self.auto_follow = true;
                None
            }
            KeyCode::Char(ch)
                if !key
                    .modifiers
                    .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
            {
                self.append_composer(&ch.to_string());
                self.history_index = None;
                self.refresh_slash_suggestions();
                None
            }
            _ => None,
        }
    }

    /// Advances to the next theme and rebuilds the palette with the current
    /// `NO_COLOR` setting.
    pub fn cycle_theme(&mut self) {
        self.theme = self.theme.next();
        self.palette = Palette::for_theme(self.theme, self.no_color);
    }

    /// Returns commands whose names begin with `query`, ignoring case and an
    /// optional leading slash. An empty query returns every command.
    #[must_use]
    pub fn filtered_commands(query: &str) -> Vec<SlashCommandSpec> {
        let query = query.trim().trim_start_matches('/').to_ascii_lowercase();
        SLASH_COMMANDS
            .iter()
            .copied()
            .filter(|command| {
                command
                    .name
                    .trim_start_matches('/')
                    .to_ascii_lowercase()
                    .starts_with(&query)
            })
            .collect()
    }

    /// Advances the spinner by one frame, wrapping at `usize::MAX`.
    pub fn tick_spinner(&mut self) {
        self.spinner_tick = self.spinner_tick.wrapping_add(1);
    }

    /// Formats a compact one-line summary of the active session, model, and mode.
    #[must_use]
    pub fn status_summary(&self) -> String {
        let mode = if self.plan_mode {
            "plan (read-only)"
        } else {
            "standard"
        };
        let activity = if self.is_busy { "busy" } else { "idle" };
        let session_id = sanitize_terminal_inline(self.session_id.as_str());
        let provider = sanitize_terminal_inline(&self.provider);
        let model = sanitize_terminal_inline(&self.model);
        format!("Session {session_id} · {provider}/{model} · mode: {mode} · {activity}")
    }

    fn find_tool_card_mut(&mut self, call_id: &str) -> Option<&mut ToolCard> {
        self.transcript
            .iter_mut()
            .rev()
            .find_map(|entry| match entry {
                TranscriptEntry::Tool(card) if card.call_id == call_id => Some(card),
                _ => None,
            })
    }

    fn commit_streaming(&mut self, final_response: Option<String>) {
        let streamed = std::mem::take(&mut self.streaming_text);
        let raw = std::mem::take(&mut self.streaming_raw);
        let structured = std::mem::take(&mut self.streaming_reasoning);
        let held = self.terminal.feed("", true);

        let final_split = final_response
            .filter(|response| !response.is_empty())
            .map(|response| split_reasoning(&response));
        let (content, final_reasoning) = match final_split {
            Some(split) => (split.text, Some(split.reasoning)),
            None if streamed.trim_end().is_empty() => (held.clone(), None),
            None => {
                let mut content = streamed.trim_end().to_owned();
                content.push_str(&held);
                (content, None)
            }
        };
        let mut content = terminal_text(&content);
        truncate_to_bytes(&mut content, MAX_STREAMING_BYTES);
        content = terminal_text(&content);

        // Prefer explicit structured reasoning, then reasoning in the
        // authoritative final response, then reasoning recovered from the raw
        // stream.  Selecting one source avoids duplicating the same block.
        let reasoning = if !structured.is_empty() {
            Some(structured)
        } else if let Some(reasoning) = final_reasoning.filter(|reasoning| !reasoning.is_empty()) {
            Some(reasoning)
        } else {
            let inline = split_reasoning(raw.trim_start()).reasoning;
            (!inline.is_empty()).then_some(inline)
        };

        self.reset_stream_paint();
        if content.is_empty() && reasoning.is_none() {
            return;
        }
        self.push_transcript(TranscriptEntry::Assistant {
            content,
            reasoning,
            show_reasoning: self.show_thinking,
            timestamp: OffsetDateTime::now_utc(),
        });
    }

    fn push_transcript(&mut self, entry: TranscriptEntry) {
        push_bounded(&mut self.transcript, entry, MAX_TRANSCRIPT_ENTRIES);
    }

    fn queue_approval_denial(&mut self, call_id: String) {
        push_bounded(&mut self.pending_denials, call_id, MAX_PENDING_DENIALS);
    }

    fn handle_modal_key(&mut self, key: KeyEvent, now: Instant) -> Option<UiAction> {
        match self.modal.clone() {
            ModalKind::None => None,
            ModalKind::Help => {
                if matches!(key.code, KeyCode::Esc | KeyCode::Enter | KeyCode::Char('q')) {
                    self.modal = ModalKind::None;
                }
                None
            }
            ModalKind::Approval {
                call_id,
                selected,
                optional,
                ..
            } => self.handle_approval_modal_key(key, call_id, selected, optional, now),
            ModalKind::CommandPalette { query, selected } => match key.code {
                KeyCode::Esc => {
                    self.modal = ModalKind::None;
                    None
                }
                KeyCode::Up | KeyCode::BackTab => {
                    let length = Self::filtered_commands(&query).len();
                    self.set_palette_selection(previous_selection(selected, length));
                    None
                }
                KeyCode::Down | KeyCode::Tab => {
                    let length = Self::filtered_commands(&query).len();
                    self.set_palette_selection(next_selection(selected, length));
                    None
                }
                KeyCode::Backspace => {
                    self.edit_palette_query(query, PaletteQueryEdit::Backspace);
                    None
                }
                KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    self.edit_palette_query(query, PaletteQueryEdit::Clear);
                    None
                }
                KeyCode::Char(ch)
                    if !key
                        .modifiers
                        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
                {
                    self.edit_palette_query(query, PaletteQueryEdit::Push(ch));
                    None
                }
                KeyCode::Enter => {
                    let commands = Self::filtered_commands(&query);
                    let command = commands.get(selected).copied();
                    self.modal = ModalKind::None;
                    if let Some(command) = command {
                        self.execute_slash_command(command.name)
                    } else {
                        None
                    }
                }
                _ => None,
            },
            ModalKind::SessionPicker { query, selected } => match key.code {
                KeyCode::Esc => {
                    self.modal = ModalKind::None;
                    None
                }
                KeyCode::Up | KeyCode::BackTab => {
                    let length = self.filtered_sessions(&query).len();
                    self.set_session_selection(previous_selection(selected, length));
                    None
                }
                KeyCode::Down | KeyCode::Tab => {
                    let length = self.filtered_sessions(&query).len();
                    self.set_session_selection(next_selection(selected, length));
                    None
                }
                KeyCode::Backspace => {
                    self.edit_session_query(query, PaletteQueryEdit::Backspace);
                    None
                }
                KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    self.edit_session_query(query, PaletteQueryEdit::Clear);
                    None
                }
                KeyCode::Char(ch)
                    if !key
                        .modifiers
                        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
                {
                    self.edit_session_query(query, PaletteQueryEdit::Push(ch));
                    None
                }
                KeyCode::Enter => {
                    let session_id = self
                        .filtered_sessions(&query)
                        .get(selected)
                        .map(|session| session.id.clone());
                    self.modal = ModalKind::None;
                    session_id.map(UiAction::SwitchSession)
                }
                _ => None,
            },
        }
    }

    /// Records that the active approval panel has just been drawn.
    ///
    /// This is a no-op unless an approval modal is active and has not already
    /// been drawn, so repeated repaints never restart the grace window.
    pub fn mark_approval_drawn(&mut self) {
        self.mark_approval_drawn_at(Instant::now());
    }

    /// Records `drawn_at` as the active approval panel's first-draw instant.
    ///
    /// Supplying the clock keeps the grace window deterministic in tests. A
    /// later call does not replace an earlier first-draw instant.
    pub fn mark_approval_drawn_at(&mut self, drawn_at: Instant) {
        if matches!(self.modal, ModalKind::Approval { .. }) && self.approval_drawn_at.is_none() {
            self.approval_drawn_at = Some(drawn_at);
        }
    }

    /// Whether an approving key is still inside the panel's grace window.
    ///
    /// Optional job-suggestion cards keep their own composer-routing gate and
    /// are never delayed here. A mandatory panel that has not painted yet
    /// treats every approving key as too early.
    fn approval_key_too_early(&self, optional: bool, now: Instant) -> bool {
        if optional {
            return false;
        }
        self.approval_drawn_at
            .is_none_or(|drawn_at| now.saturating_duration_since(drawn_at) < APPROVAL_KEY_GRACE)
    }

    fn set_approval_selection(&mut self, selection: usize) {
        if let ModalKind::Approval { selected, .. } = &mut self.modal {
            *selected = selection;
        }
    }

    fn handle_approval_modal_key(
        &mut self,
        key: KeyEvent,
        call_id: String,
        selected: usize,
        optional: bool,
        now: Instant,
    ) -> Option<UiAction> {
        if optional {
            let now_ms =
                u64::try_from(self.approval_clock_origin.elapsed().as_millis()).unwrap_or(u64::MAX);
            let key_text = match key.code {
                KeyCode::Char(ch) => ch.to_string(),
                _ => String::new(),
            };
            let suggestion = SuggestionKey {
                text: &key_text,
                enter: matches!(key.code, KeyCode::Enter),
                ctrl: key.modifiers.contains(KeyModifiers::CONTROL),
                meta: key.modifiers.contains(KeyModifiers::ALT),
                escape: matches!(key.code, KeyCode::Esc),
            };
            let composing = !self.composer.is_empty();
            let route = if writing_past_card(optional, composing)
                && !matches!(key.code, KeyCode::Esc)
                && matches!(
                    key.code,
                    KeyCode::Char(_) | KeyCode::Backspace | KeyCode::Enter
                ) {
                SuggestionKeyRoute::Composer
            } else {
                self.approval_key_gate.route(optional, suggestion, now_ms)
            };
            match route {
                SuggestionKeyRoute::Ignore => return None,
                SuggestionKeyRoute::Composer => match key.code {
                    KeyCode::Enter => {
                        let composed = self.composer.trim().to_owned();
                        if !composed.is_empty()
                            && typing_past_suggestion(optional, true, false, &composed)
                        {
                            match self.submit_composer() {
                                Some(UiAction::SubmitPrompt(prompt)) => {
                                    self.queue_next_prompt(prompt);
                                    self.approval_key_gate.writing_ended(now_ms);
                                    return Some(
                                        self.decide_approval(call_id, ApprovalChoice::Deny),
                                    );
                                }
                                Some(action) => return Some(action),
                                None => {}
                            }
                        }
                        return None;
                    }
                    KeyCode::Char(ch)
                        if !key
                            .modifiers
                            .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
                    {
                        self.append_composer(&ch.to_string());
                        self.history_index = None;
                        self.refresh_slash_suggestions();
                        return None;
                    }
                    KeyCode::Backspace => {
                        let _ = self.composer.pop();
                        self.clear_paste_state_if_composer_empty();
                        self.history_index = None;
                        self.refresh_slash_suggestions();
                        return None;
                    }
                    _ => return None,
                },
                SuggestionKeyRoute::Card => {}
            }
        }
        // A key meant for the composer can land with the first paint. Until
        // the panel has been on screen for the grace window, only deny,
        // cancel, and navigation act; approving keys are swallowed without
        // moving the selection.
        let too_early = self.approval_key_too_early(optional, now);
        match key.code {
            KeyCode::Left | KeyCode::Up => {
                self.set_approval_selection(previous_selection(selected, 3));
                None
            }
            KeyCode::Right | KeyCode::Down | KeyCode::Tab => {
                self.set_approval_selection(next_selection(selected, 3));
                None
            }
            KeyCode::Enter => {
                let choice = match selected {
                    0 => ApprovalChoice::ApproveOnce,
                    1 => ApprovalChoice::ApproveSession,
                    _ => ApprovalChoice::Deny,
                };
                if too_early && choice != ApprovalChoice::Deny {
                    return None;
                }
                self.modal = ModalKind::None;
                self.approval_drawn_at = None;
                Some(UiAction::ApprovalDecision { call_id, choice })
            }
            KeyCode::Char('1') if !too_early => {
                Some(self.decide_approval(call_id, ApprovalChoice::ApproveOnce))
            }
            KeyCode::Char('2') if !too_early => {
                Some(self.decide_approval(call_id, ApprovalChoice::ApproveSession))
            }
            KeyCode::Esc | KeyCode::Char('3') => {
                Some(self.decide_approval(call_id, ApprovalChoice::Deny))
            }
            // `1` and `2` during the approval grace window are swallowed here
            // without moving the highlight.
            _ => None,
        }
    }

    fn decide_approval(&mut self, call_id: String, choice: ApprovalChoice) -> UiAction {
        self.modal = ModalKind::None;
        self.approval_drawn_at = None;
        UiAction::ApprovalDecision { call_id, choice }
    }

    fn set_palette_selection(&mut self, selection: usize) {
        if let ModalKind::CommandPalette { selected, .. } = &mut self.modal {
            *selected = selection;
        }
    }

    fn set_session_selection(&mut self, selection: usize) {
        if let ModalKind::SessionPicker { selected, .. } = &mut self.modal {
            *selected = selection;
        }
    }

    fn edit_palette_query(&mut self, mut updated: String, edit: PaletteQueryEdit) {
        edit.apply(&mut updated);
        if let ModalKind::CommandPalette { query, selected } = &mut self.modal {
            *query = updated;
            *selected = 0;
        }
    }

    fn edit_session_query(&mut self, mut updated: String, edit: PaletteQueryEdit) {
        edit.apply(&mut updated);
        if let ModalKind::SessionPicker { query, selected } = &mut self.modal {
            *query = updated;
            *selected = 0;
        }
    }

    fn filtered_sessions(&self, query: &str) -> Vec<&SessionMetadata> {
        let query = query.trim().to_lowercase();
        self.sessions
            .iter()
            .filter(|session| {
                query.is_empty()
                    || session.title.to_lowercase().contains(&query)
                    || session.id.as_str().to_lowercase().contains(&query)
            })
            .collect()
    }

    fn refresh_slash_suggestions(&mut self) {
        let eligible =
            self.composer.starts_with('/') && !self.composer.chars().any(char::is_whitespace);
        if eligible {
            self.slash_suggestions = Self::filtered_commands(&self.composer);
            self.slash_suggestions_for = self.composer.clone();
            if self.slash_selected >= self.slash_suggestions.len() {
                self.slash_selected = 0;
            }
        } else {
            self.slash_suggestions.clear();
            self.slash_suggestions_for.clear();
            self.slash_selected = 0;
        }
    }

    /// The highlighted slash row, or `None` while the held rows answer older
    /// text than `typed` (keys typed faster than the refresh).
    ///
    /// Enter then submits what was typed and Tab waits for the fresh menu,
    /// instead of applying a row picked for a prefix of it.
    fn fresh_slash_row(&self, typed: &str) -> Option<SlashCommandSpec> {
        if self.slash_suggestions_for != typed {
            return None;
        }
        self.slash_suggestions.get(self.slash_selected).copied()
    }

    #[cfg(test)]
    fn accept_slash_suggestion(&mut self, keep_argument_space: bool) {
        let Some(command) = self.fresh_slash_row(&self.composer) else {
            return;
        };
        self.apply_slash_suggestion(command, keep_argument_space);
    }

    fn apply_slash_suggestion(&mut self, command: SlashCommandSpec, keep_argument_space: bool) {
        self.set_composer(command.name);
        if keep_argument_space
            && matches!(
                command.name,
                "/theme"
                    | "/model"
                    | "/reasoning"
                    | "/steer"
                    | "/fork"
                    | "/plan"
                    | "/approvals"
                    | "/yolo"
            )
        {
            self.append_composer(" ");
        }
        self.refresh_slash_suggestions();
    }

    /// Whether a typed partial command name would run as another registered
    /// command (`/und` expands to `/undo`).
    ///
    /// An exact registered spelling runs as typed, several matches are
    /// ambiguous, and a name with no match is left to the unknown-command
    /// notice. Only one best match that differs from the typed name counts.
    fn runs_another_command(value: &str) -> bool {
        let trimmed = value.trim();
        let Some(name) = trimmed.strip_prefix('/') else {
            return false;
        };
        if name.is_empty() || name.chars().any(char::is_whitespace) {
            return false;
        }
        let needle = format!("/{}", name.to_ascii_lowercase().replace('_', "-"));
        if SLASH_COMMANDS
            .iter()
            .any(|command| command.name.eq_ignore_ascii_case(&needle))
        {
            return false;
        }
        let matches: Vec<&str> = SLASH_COMMANDS
            .iter()
            .map(|command| command.name)
            .filter(|command| command.to_ascii_lowercase().starts_with(&needle))
            .collect();
        match matches.as_slice() {
            [only] => only.to_ascii_lowercase() != needle,
            _ => false,
        }
    }

    fn history_previous(&mut self) {
        if self.input_history.is_empty() {
            return;
        }
        let index = self.history_index.map_or_else(
            || self.input_history.len().saturating_sub(1),
            |index| index.saturating_sub(1),
        );
        if let Some(value) = self.input_history.get(index).cloned() {
            self.set_composer(&value);
            self.history_index = Some(index);
            self.refresh_slash_suggestions();
        }
    }

    fn history_next(&mut self) {
        let Some(index) = self.history_index else {
            return;
        };
        let next = index.saturating_add(1);
        if let Some(value) = self.input_history.get(next).cloned() {
            self.set_composer(&value);
            self.history_index = Some(next);
        } else {
            self.clear_composer_draft();
            self.history_index = None;
        }
        self.refresh_slash_suggestions();
    }

    fn submit_composer(&mut self) -> Option<UiAction> {
        // A paste that stayed text but looks like a command is still the
        // person's message: Enter must send it, never run it. A collapsed
        // placeholder label is inert, so a command-looking paste that later
        // collapsed keeps the suppression it set when it first arrived.
        let typed_command = !self.pasted_command_pending && {
            let trimmed = self.composer.trim_start();
            trimmed.starts_with('/') || trimmed.starts_with('!')
        };
        let typed = self.composer.clone();
        let fresh_row = self.fresh_slash_row(&typed);
        let earlier = self.input_history.last().map(String::as_str);
        self.composer = self.expand_clarify_other_answer(&self.composer, earlier);
        truncate_to_bytes(&mut self.composer, MAX_SUBMISSION_BYTES);
        if typed_command
            && self.composer.starts_with('/')
            && !self.composer.chars().any(char::is_whitespace)
        {
            if let Some(command) = fresh_row {
                self.apply_slash_suggestion(command, false);
            } else if Self::runs_another_command(&typed) {
                // The menu is behind the text: keep the partial name the
                // person typed instead of running the command it expands to.
                return None;
            }
        }
        let input = self.composer.trim().to_owned();
        self.clear_composer_draft();
        self.history_index = None;
        self.refresh_slash_suggestions();
        if input.is_empty() {
            return None;
        }
        let differs_from_last = self
            .input_history
            .last()
            .is_none_or(|previous| previous != &input);
        if differs_from_last {
            push_bounded(&mut self.input_history, input.clone(), MAX_INPUT_HISTORY);
        }
        if typed_command && input.starts_with('/') {
            let staged = self.take_attached_images();
            self.slash_submit_images = Some(staged);
            let action = self.execute_slash_command(&input);
            let leftover = self.take_slash_submit_images();
            self.restore_attached_images(leftover);
            action
        } else {
            let images = self.take_attached_images();
            self.push_transcript(TranscriptEntry::User {
                content: input.clone(),
                timestamp: OffsetDateTime::now_utc(),
            });
            self.reset_streaming();
            self.is_busy = true;
            self.auto_follow = true;
            let prompt = QueuedPrompt {
                text: input,
                images,
                literal: false,
            };
            if prompt.images.is_empty() {
                Some(UiAction::SubmitPrompt(prompt.text))
            } else {
                Some(UiAction::SubmitPromptWithImages(prompt))
            }
        }
    }

    fn execute_theme_slash(&mut self, arguments: &str) -> Option<UiAction> {
        if arguments.is_empty() {
            self.cycle_theme();
            return Some(UiAction::ChangeTheme(self.theme));
        }
        if let Some(theme) = ThemeName::parse(arguments) {
            self.theme = theme;
            self.palette = Palette::for_theme(theme, self.no_color);
            Some(UiAction::ChangeTheme(theme))
        } else {
            self.set_status(
                "warn",
                format!("Unknown theme '{arguments}'. Use dark, light, hc-dark, or hc-light."),
            );
            None
        }
    }

    pub(crate) fn execute_slash_command(&mut self, input: &str) -> Option<UiAction> {
        let mut parts = input.trim().splitn(2, char::is_whitespace);
        let command = parts.next().unwrap_or("").to_ascii_lowercase();
        let arguments = parts.next().map_or("", str::trim);
        match command.as_str() {
            "/help" => {
                self.modal = ModalKind::Help;
                None
            }
            "/new" => Some(UiAction::NewSession),
            "/sessions" => {
                self.modal = ModalKind::SessionPicker {
                    query: String::new(),
                    selected: 0,
                };
                None
            }
            "/theme" => self.execute_theme_slash(arguments),
            "/model" => {
                if arguments.is_empty() {
                    let active = self.model.clone();
                    self.set_status("info", format!("Active model: {active}"));
                    None
                } else if model_argument_has_options(arguments) {
                    match parse_canonical_model_arg(arguments) {
                        Ok(payload) => {
                            self.model.clone_from(&payload.model);
                            if let Some(provider) = payload.provider.as_ref() {
                                self.provider.clone_from(provider);
                            }
                            let mut message = format!("Active model set to {}.", payload.model);
                            if let Some(provider) = payload.provider.as_ref() {
                                let _ = write!(message, " Provider: {provider}.");
                            }
                            if let Some(reasoning) = payload.reasoning.as_ref() {
                                let _ = write!(message, " Reasoning: {reasoning}.");
                            }
                            self.set_status("info", message);
                            Some(UiAction::ChangeModel(payload))
                        }
                        Err(error) => {
                            self.set_status("warn", model_argument_error_message(&error));
                            None
                        }
                    }
                } else {
                    let selected = self.resolve_model_query(arguments).to_owned();
                    self.model.clone_from(&selected);
                    self.set_status("info", format!("Active model set to {selected}."));
                    Some(UiAction::ChangeModel(CanonicalModelPayload {
                        model: selected,
                        ..CanonicalModelPayload::default()
                    }))
                }
            }
            "/skills" => {
                self.set_status("info", "Skills are provided by the active agent runtime.");
                None
            }
            "/memory" => {
                self.set_status(
                    "info",
                    "Persistent memory is managed by the active profile.",
                );
                None
            }
            "/clear" => {
                self.transcript.clear();
                self.reset_streaming();
                self.scroll_offset = 0;
                self.auto_follow = true;
                self.status_banner = None;
                None
            }
            "/compact" => self.no_arg_action(arguments, "/compact", UiAction::Compact),
            "/undo" => self.no_arg_action(arguments, "/undo", UiAction::Undo),
            "/retry" => self.no_arg_action(arguments, "/retry", UiAction::Retry),
            "/fork" => self.handle_fork_command(arguments),
            "/plan" => self.handle_plan_command(arguments),
            "/approvals" => self.handle_approvals_command(arguments),
            "/reasoning" => self.handle_reasoning_command(arguments),
            "/yolo" => self.handle_yolo_command(arguments),
            "/status" => self.no_arg_action(arguments, "/status", UiAction::ShowStatus),
            "/cron" => self.no_arg_action(arguments, "/cron", UiAction::ShowCron),
            "/hooks" => self.no_arg_action(arguments, "/hooks", UiAction::ShowHooks),
            "/agents" => self.no_arg_action(arguments, "/agents", UiAction::ShowAgents),
            "/queue" => {
                if arguments.is_empty() {
                    self.set_status("warn", "Usage: /queue <message>");
                    None
                } else {
                    let images = self.take_slash_submit_images();
                    self.queue_slash_turn(arguments.to_owned(), images);
                    self.set_status("info", "Queued as the next message.");
                    None
                }
            }
            "/steer" => {
                if arguments.is_empty() {
                    self.set_status("warn", "Usage: /steer <instructions>");
                    None
                } else if self.is_busy {
                    let images = self.take_slash_submit_images();
                    self.push_transcript(TranscriptEntry::User {
                        content: arguments.to_owned(),
                        timestamp: OffsetDateTime::now_utc(),
                    });
                    self.auto_follow = true;
                    let prompt = QueuedPrompt {
                        text: arguments.to_owned(),
                        images,
                        literal: true,
                    };
                    if prompt.images.is_empty() {
                        Some(UiAction::Steer(prompt.text))
                    } else {
                        Some(UiAction::SteerWithImages(prompt))
                    }
                } else {
                    let images = self.take_slash_submit_images();
                    self.queue_slash_turn(arguments.to_owned(), images);
                    self.set_status("info", "Steer queued as the next message.");
                    None
                }
            }
            "/stop" => Some(self.cancel_turn()),
            "/quit" => Some(self.quit()),
            _ => {
                self.set_status("warn", format!("Unknown command '{command}'."));
                None
            }
        }
    }

    fn no_arg_action(
        &mut self,
        arguments: &str,
        command: &str,
        action: UiAction,
    ) -> Option<UiAction> {
        if arguments.is_empty() {
            Some(action)
        } else {
            self.set_status("warn", format!("Usage: {command}"));
            None
        }
    }

    fn handle_fork_command(&mut self, arguments: &str) -> Option<UiAction> {
        if arguments.is_empty() {
            return Some(UiAction::ForkSession(None));
        }
        if arguments
            .chars()
            .any(|ch| ch.is_control() || is_format_char(ch))
        {
            self.set_status(
                "warn",
                "Fork label must not contain control or bidi characters.",
            );
            return None;
        }
        if arguments.chars().count() > MAX_FORK_LABEL_CHARS {
            self.set_status(
                "warn",
                format!("Fork label must be at most {MAX_FORK_LABEL_CHARS} characters."),
            );
            return None;
        }
        Some(UiAction::ForkSession(Some(arguments.to_owned())))
    }

    fn handle_plan_command(&mut self, arguments: &str) -> Option<UiAction> {
        match arguments.to_ascii_lowercase().as_str() {
            "" => Some(UiAction::SetPlanMode(!self.plan_mode)),
            "on" => Some(UiAction::SetPlanMode(true)),
            "off" => Some(UiAction::SetPlanMode(false)),
            "status" => {
                self.announce_plan_mode();
                None
            }
            _ => {
                self.set_status("warn", "Usage: /plan [on|off|status]");
                None
            }
        }
    }

    fn handle_approvals_command(&mut self, arguments: &str) -> Option<UiAction> {
        match arguments.trim().to_ascii_lowercase().as_str() {
            "preapproved" => Some(UiAction::Approvals(ApprovalsCommand::Preapproved)),
            "off" | "disable" => Some(UiAction::Approvals(ApprovalsCommand::Off)),
            "ask" | "safe" | "smart" | "yolo" => {
                Some(UiAction::Approvals(ApprovalsCommand::ProfileMode))
            }
            _ => {
                self.set_status("warn", APPROVALS_USAGE);
                None
            }
        }
    }

    /// `/reasoning` changes the LIVE session's reasoning settings.
    ///
    /// The bare form only reports the current effort and display state and
    /// issues no action. Valid arguments are one canonical effort level -
    /// optionally scoped with `--global` or `--session` - or one display
    /// setting (`show`, `hide`, `full`, `clamp`). Any argument outside those
    /// forms, including an unknown flag, is answered with the usage text and
    /// changes nothing: an unknown level is never silently applied to the
    /// session.
    fn handle_reasoning_command(&mut self, arguments: &str) -> Option<UiAction> {
        let tokens: Vec<String> = arguments
            .split_whitespace()
            .map(str::to_ascii_lowercase)
            .collect();
        if tokens.is_empty() {
            self.announce_reasoning_settings();
            return None;
        }
        let mut global = false;
        let mut session = false;
        let mut values = Vec::new();
        for token in &tokens {
            match token.as_str() {
                "--global" if !global => global = true,
                "--session" if !session => session = true,
                // A repeated scope flag or any unknown flag is refused before
                // anything is read as a value.
                value if value.starts_with('-') => {
                    self.set_status("warn", reasoning_usage_line());
                    return None;
                }
                value => values.push(value.to_owned()),
            }
        }
        if global && session {
            // The two scopes contradict each other; upstream applies one, so
            // the ambiguous spelling is refused instead of guessed.
            self.set_status("warn", reasoning_usage_line());
            return None;
        }
        let [value] = values.as_slice() else {
            self.set_status("warn", reasoning_usage_line());
            return None;
        };
        if let Some(display) = reasoning_display_setting(value) {
            // The display is this interface's own state; a scope flag cannot
            // redirect it, so the flag is accepted and the setting applies
            // here.
            self.apply_reasoning_display(display);
            return Some(UiAction::SetReasoningDisplay(display));
        }
        if !CANONICAL_REASONING_EFFORTS.contains(&value.as_str()) {
            self.set_status("warn", reasoning_usage_line());
            return None;
        }
        Some(UiAction::SetReasoningEffort {
            effort: value.to_owned(),
            global,
        })
    }

    /// Report the live reasoning settings the bare `/reasoning` form shows.
    fn announce_reasoning_settings(&mut self) {
        let effort = self
            .reasoning_effort
            .clone()
            .unwrap_or_else(|| "default (unset)".to_owned());
        let display = if self.show_thinking { "on" } else { "off" };
        let full = if self.reasoning_full {
            "full"
        } else {
            "clamped"
        };
        self.set_status(
            "info",
            format!(
                "Reasoning effort: {effort}. Display: {display}, {full}. {}",
                reasoning_usage_line()
            ),
        );
    }

    /// Apply one `/reasoning` display setting to the live interface state.
    fn apply_reasoning_display(&mut self, display: ReasoningDisplay) {
        self.show_thinking = display.shows();
        self.reasoning_full = display.full();
        self.set_status("info", display.notice());
    }

    /// `/yolo` changes the LIVE session's per-session approvals.
    ///
    /// The bare form toggles; `on` and `off` set the mode explicitly. A
    /// mistyped argument - "of" above all - is answered with the usage text
    /// and changes nothing: approvals are never silently toggled by an
    /// argument the command does not know.
    fn handle_yolo_command(&mut self, arguments: &str) -> Option<UiAction> {
        let value = arguments.trim().to_ascii_lowercase();
        if !value.is_empty() && value != "on" && value != "off" {
            self.set_status("warn", YOLO_USAGE);
            return None;
        }
        let enabled = match value.as_str() {
            "on" => Some(true),
            "off" => Some(false),
            _ => None,
        };
        Some(UiAction::SetSessionYolo(enabled))
    }

    fn announce_plan_mode(&mut self) {
        let message = if self.plan_mode {
            "Plan mode is ON (read-only)."
        } else {
            "Plan mode is OFF."
        };
        self.set_status("info", message);
    }

    fn set_status(&mut self, level: impl Into<String>, message: impl Into<String>) {
        let message: String = message.into();
        self.status_banner = Some((level.into(), redact_and_sanitize_inline(&message)));
    }

    fn settle_cancelled_work(&mut self) {
        for entry in &mut self.transcript {
            if let TranscriptEntry::Tool(card) = entry
                && card.running
            {
                card.running = false;
                card.ok = Some(false);
                "Cancelled before completion.".clone_into(&mut card.preview);
            }
        }
        for agent in &mut self.subagents {
            let normalized = agent.state.to_ascii_lowercase();
            if normalized.contains("run")
                || normalized.contains("active")
                || normalized.contains("pending")
                || normalized.contains("working")
            {
                "cancelled".clone_into(&mut agent.state);
            }
        }
    }

    /// Seal the active turn's late output, settle running UI work, and request
    /// driver cancellation.
    pub fn cancel_turn(&mut self) -> UiAction {
        if self.is_busy {
            self.turn_output_sealed = true;
            self.flush_terminal_held();
            self.reset_streaming();
            self.settle_cancelled_work();
            self.set_status("info", "Cancellation requested.");
        }
        self.is_busy = false;
        UiAction::CancelTurn
    }

    fn quit(&mut self) -> UiAction {
        if matches!(self.modal, ModalKind::Approval { .. })
            && let ModalKind::Approval { call_id, .. } = std::mem::take(&mut self.modal)
        {
            self.queue_approval_denial(call_id);
        }
        self.approval_drawn_at = None;
        self.should_quit = true;
        UiAction::Quit
    }
}

#[derive(Debug, Clone, Copy)]
enum PaletteQueryEdit {
    Push(char),
    Backspace,
    Clear,
}

impl PaletteQueryEdit {
    fn apply(self, query: &mut String) {
        match self {
            Self::Push(ch) => query.push(ch),
            Self::Backspace => {
                let _ = query.pop();
            }
            Self::Clear => query.clear(),
        }
    }
}

fn previous_selection(selected: usize, length: usize) -> usize {
    if length == 0 {
        0
    } else if selected == 0 || selected >= length {
        length - 1
    } else {
        selected - 1
    }
}

/// Parse a wire risk label into a [`RiskLevel`].
///
/// Unrecognized tiers fail closed to [`RiskLevel::Medium`] so an unknown
/// label still gates the invocation behind approval.
fn parse_risk_level(raw: &str) -> RiskLevel {
    match raw.trim().to_ascii_lowercase().as_str() {
        "low" => RiskLevel::Low,
        "high" => RiskLevel::High,
        "critical" => RiskLevel::Critical,
        _ => RiskLevel::Medium,
    }
}

fn next_selection(selected: usize, length: usize) -> usize {
    if length == 0 || selected.saturating_add(1) >= length {
        0
    } else {
        selected + 1
    }
}

fn push_bounded<T>(items: &mut Vec<T>, item: T, max: usize) {
    if max == 0 {
        return;
    }
    if items.len() >= max {
        let excess = items.len() - max + 1;
        items.drain(..excess);
    }
    items.push(item);
}

/// Split a failed turn's message into its error line and appended guidance.
///
/// The agent formats a failed turn as the redacted error followed by zero or
/// more guidance lines (retry advice, verify-effects advice, or a steered
/// correction's delivery evidence); every line after the first is guidance,
/// not error, so the transcript reads it as its own warning entry.
fn split_turn_failed_guidance(message: &str) -> (String, Vec<String>) {
    let mut lines = message.split('\n');
    let Some(first) = lines.next() else {
        return (String::new(), Vec::new());
    };
    let guidance = lines
        .map(str::to_owned)
        .filter(|line| !line.trim().is_empty())
        .collect();
    (first.to_owned(), guidance)
}

fn append_bounded_str(buffer: &mut String, delta: &str, max_bytes: usize) {
    let remaining = max_bytes.saturating_sub(buffer.len());
    if remaining == 0 {
        return;
    }
    if delta.len() <= remaining {
        buffer.push_str(delta);
    } else {
        let mut end = remaining;
        while end > 0 && !delta.is_char_boundary(end) {
            end -= 1;
        }
        buffer.push_str(&delta[..end]);
    }
}

/// Returns whether `ch` is a Unicode bidirectional formatting character.
pub(crate) const fn is_bidi_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{061C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
    )
}

/// Returns whether `ch` is a Unicode bidirectional, format (`Cf`), or
/// invisible separator/filler character that can alter terminal display order
/// or hide content.
const fn is_format_char(ch: char) -> bool {
    is_bidi_char(ch)
        || matches!(
            ch,
            '\u{00AD}'
                | '\u{034F}'
                | '\u{0600}'..='\u{0605}'
                | '\u{06DD}'
                | '\u{070F}'
                | '\u{0890}'..='\u{0891}'
                | '\u{08E2}'
                | '\u{115F}'..='\u{1160}'
                | '\u{17B4}'..='\u{17B5}'
                | '\u{180E}'
                | '\u{200B}'..='\u{200D}'
                | '\u{2028}'..='\u{2029}'
                | '\u{2060}'..='\u{2064}'
                | '\u{206A}'..='\u{206F}'
                | '\u{3164}'
                | '\u{FEFF}'
                | '\u{FFA0}'
                | '\u{FFF9}'..='\u{FFFB}'
                | '\u{E0000}'..='\u{E001F}'
                | '\u{110BD}'
                | '\u{110CD}'
                | '\u{13430}'..='\u{1343F}'
                | '\u{1BCA0}'..='\u{1BCA3}'
                | '\u{1D173}'..='\u{1D17A}'
                | '\u{E0020}'..='\u{E007F}'
        )
}

/// Strips Unicode C0/C1 control characters (including ESC, CSI, OSC), DEL, and
/// bidirectional/format characters from single-line terminal text.
pub(crate) fn sanitize_terminal_inline(text: &str) -> String {
    if !text.chars().any(|ch| ch.is_control() || is_format_char(ch)) {
        return text.to_owned();
    }
    text.chars()
        .filter(|ch| !ch.is_control() && !is_format_char(*ch))
        .collect()
}

/// Strips terminal control characters and bidirectional/format characters from
/// multi-line terminal text while preserving `\n` line breaks.
pub(crate) fn sanitize_terminal_multiline(text: &str) -> String {
    if !text
        .chars()
        .any(|ch| ch != '\n' && (ch.is_control() || is_format_char(ch)))
    {
        return text.to_owned();
    }
    text.chars()
        .filter(|ch| *ch == '\n' || (!ch.is_control() && !is_format_char(*ch)))
        .collect()
}

/// Model text bound for the user's terminal, across chunk boundaries.
///
/// Every escape sequence is consumed: CSI, OSC, DCS, and C0/C1 controls other
/// than the safe whitespace `\n`, `\r`, and `\t` never reach the screen. A
/// sequence split across two deltas is held until it is whole; at the end of a
/// turn an unfinished sequence loses its introducer and the words after it stay
/// visible.
#[derive(Debug, Clone, Default)]
pub struct TerminalText {
    held: String,
}

impl TerminalText {
    /// A fresh filter with nothing held.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Filter one chunk, returning the text that may be painted now.
    pub fn feed(&mut self, text: &str, final_chunk: bool) -> String {
        let combined = if self.held.is_empty() {
            text.to_owned()
        } else {
            let mut combined = self.held.clone();
            combined.push_str(text);
            combined
        };
        if final_chunk {
            self.held.clear();
            return terminal_safe_text(&combined);
        }
        let mut show_end = combined.len();
        if combined.ends_with('\r') {
            show_end = combined.len().saturating_sub(1);
        }
        if let Some(start) = open_sequence_start(&combined) {
            show_end = show_end.min(start);
        }
        combined
            .get(show_end..)
            .unwrap_or_default()
            .clone_into(&mut self.held);
        terminal_safe_text(combined.get(..show_end).unwrap_or_default())
    }

    /// The text a terminal still holds back.
    #[must_use]
    pub fn held(&self) -> &str {
        &self.held
    }

    /// Drop any held sequence.
    pub fn clear(&mut self) {
        self.held.clear();
    }
}

/// Filter one whole model text for the terminal.
#[must_use]
pub fn terminal_text(text: &str) -> String {
    TerminalText::new().feed(text, true)
}

fn terminal_safe_text(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut index = 0_usize;
    while index < text.len() {
        if let Some((end, complete)) = terminal_sequence_end(text, index) {
            if complete {
                index = end;
                continue;
            }
            index = terminal_introducer_end(text, index).max(index + 1);
            continue;
        }
        let Some(character) = text.get(index..).and_then(|rest| rest.chars().next()) else {
            break;
        };
        match character {
            '\n' | '\r' | '\t' => output.push(character),
            other if other.is_control() || is_format_char(other) => {}
            other => output.push(other),
        }
        index += character.len_utf8();
    }
    output
}

fn terminal_introducer_end(text: &str, start: usize) -> usize {
    let Some(first) = text.get(start..).and_then(|rest| rest.chars().next()) else {
        return text.len();
    };
    if first != '\u{1b}' {
        return start + first.len_utf8();
    }
    let Some(next) = text
        .get(start + first.len_utf8()..)
        .and_then(|rest| rest.chars().next())
    else {
        return start + first.len_utf8();
    };
    if matches!(next, '[' | ']' | 'P' | '^' | '_' | 'X') {
        start + first.len_utf8() + next.len_utf8()
    } else {
        start + first.len_utf8()
    }
}

fn open_sequence_start(text: &str) -> Option<usize> {
    let mut index = 0_usize;
    while index < text.len() {
        if let Some((end, complete)) = terminal_sequence_end(text, index) {
            if !complete {
                return Some(index);
            }
            index = end;
            continue;
        }
        index += text
            .get(index..)
            .and_then(|rest| rest.chars().next())
            .map_or(1, char::len_utf8);
    }
    None
}

fn terminal_sequence_end(text: &str, start: usize) -> Option<(usize, bool)> {
    let mut characters = text.get(start..)?.char_indices();
    let (_, first) = characters.next()?;
    let after_first = start + first.len_utf8();
    match first {
        '\u{1b}' => {
            let Some((offset, next)) = characters.next() else {
                return Some((text.len(), false));
            };
            let after_next = start + offset + next.len_utf8();
            match next {
                '[' => Some(scan_csi_sequence(text, after_next)),
                ']' => Some(scan_control_string(text, after_next, true)),
                'P' | '^' | '_' | 'X' => Some(scan_control_string(text, after_next, false)),
                character if character.is_ascii() && ('\u{20}'..='\u{2f}').contains(&character) => {
                    let mut index = after_next;
                    while let Some(intermediate) =
                        text.get(index..).and_then(|rest| rest.chars().next())
                    {
                        if intermediate.is_ascii() && ('\u{20}'..='\u{2f}').contains(&intermediate)
                        {
                            index += intermediate.len_utf8();
                        } else {
                            break;
                        }
                    }
                    if let Some(final_byte) = text.get(index..).and_then(|rest| rest.chars().next())
                        && final_byte.is_ascii()
                        && ('\u{30}'..='\u{7e}').contains(&final_byte)
                    {
                        return Some((index + final_byte.len_utf8(), true));
                    }
                    Some((text.len(), false))
                }
                character if character.is_ascii() && ('\u{30}'..='\u{7e}').contains(&character) => {
                    Some((after_next, true))
                }
                _ => Some((after_next, true)),
            }
        }
        '\u{9b}' => Some(scan_csi_sequence(text, after_first)),
        '\u{9d}' => Some(scan_control_string(text, after_first, true)),
        '\u{90}' | '\u{98}' | '\u{9e}' | '\u{9f}' => {
            Some(scan_control_string(text, after_first, false))
        }
        '\u{9c}' => Some((after_first, true)),
        _ => None,
    }
}

fn scan_csi_sequence(text: &str, start: usize) -> (usize, bool) {
    let mut index = start;
    while let Some(character) = text.get(index..).and_then(|rest| rest.chars().next()) {
        if character.is_ascii() && ('\u{40}'..='\u{7e}').contains(&character) {
            return (index + character.len_utf8(), true);
        }
        if matches!(character, '\r' | '\n') {
            return (index, false);
        }
        index += character.len_utf8();
    }
    (text.len(), false)
}

fn scan_control_string(text: &str, start: usize, bel_terminates: bool) -> (usize, bool) {
    let mut index = start;
    while let Some(character) = text.get(index..).and_then(|rest| rest.chars().next()) {
        if (bel_terminates && character == '\u{7}') || character == '\u{9c}' {
            return (index + character.len_utf8(), true);
        }
        if character == '\u{1b}'
            && text
                .get(index + character.len_utf8()..)
                .is_some_and(|rest| rest.starts_with('\\'))
        {
            return (index + character.len_utf8() + 1, true);
        }
        index += character.len_utf8();
    }
    (text.len(), false)
}

/// Redacts credential shapes before and after terminal sanitization.
///
/// A control or format character can split a credential so the first pass
/// misses it; stripping that character reassembles the secret, and the second
/// pass redacts the normalized value.
pub(crate) fn redact_and_sanitize_inline(text: &str) -> String {
    redact_and_sanitize_inline_with_secrets(text, None)
}

/// Redacts registered secret values and credential shapes before and after
/// terminal sanitization.
pub(crate) fn redact_and_sanitize_inline_with_secrets(
    text: &str,
    secrets: Option<&SecretScope>,
) -> String {
    let redacted = Redactor::redact_text(text, secrets);
    let stripped = sanitize_terminal_inline(&redacted);
    Redactor::redact_text(&stripped, secrets)
}

/// Redact and normalize a multi-line failed-turn message.
///
/// Unlike the ordinary transcript sanitizers, this consumes the full body of
/// ANSI/OSC/CSI/DCS sequences instead of leaving their printable payload in the
/// transcript. Line breaks are preserved for the guidance split; every other
/// control or format character is removed. Both redaction passes use the
/// complete redactor, so a credential split by a stripped sequence is caught.
pub(crate) fn redact_and_sanitize_error_multiline(text: &str) -> String {
    let redacted = Redactor::redact_text(text, None);
    let stripped = strip_terminal_escape_sequences(&redacted, true);
    Redactor::redact_text(&stripped, None)
}

/// Consume ANSI/OSC/CSI/DCS sequences and forbidden format characters.
fn strip_terminal_escape_sequences(text: &str, preserve_newlines: bool) -> String {
    let mut output = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(character) = chars.next() {
        match character {
            '\u{1b}' => skip_escape_sequence(&mut chars),
            '\u{9b}' => skip_csi_sequence(&mut chars),
            '\u{90}' | '\u{98}' | '\u{9d}' | '\u{9e}' | '\u{9f}' => {
                skip_control_string(&mut chars);
            }
            '\n' if preserve_newlines => output.push('\n'),
            other if other.is_control() || is_format_char(other) => {}
            other => output.push(other),
        }
    }
    output
}

/// Consume one ESC-prefixed sequence from the remaining character stream.
fn skip_escape_sequence(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    match chars.peek().copied() {
        Some('[') => {
            let _ = chars.next();
            skip_csi_sequence(chars);
        }
        Some(']' | 'P' | '^' | '_' | 'X') => {
            let _ = chars.next();
            skip_control_string(chars);
        }
        Some(next) if next.is_ascii() && ('\u{20}'..='\u{2f}').contains(&next) => {
            while chars
                .peek()
                .is_some_and(|peeked| peeked.is_ascii() && ('\u{20}'..='\u{2f}').contains(peeked))
            {
                let _ = chars.next();
            }
            if chars
                .peek()
                .is_some_and(|peeked| peeked.is_ascii() && ('\u{30}'..='\u{7e}').contains(peeked))
            {
                let _ = chars.next();
            }
        }
        Some(next) if next.is_ascii() && ('\u{30}'..='\u{7e}').contains(&next) => {
            let _ = chars.next();
        }
        Some('\u{9c}') => {
            let _ = chars.next();
        }
        _ => {}
    }
}

/// Consume a CSI sequence through its final byte.
fn skip_csi_sequence(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    for character in chars.by_ref() {
        if character.is_ascii() && ('\u{40}'..='\u{7e}').contains(&character) {
            break;
        }
        if character == '\r' || character == '\n' {
            break;
        }
    }
}

/// Consume an OSC/DCS/SOS/PM/APC string through BEL, ST, or a line break.
fn skip_control_string(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    while let Some(character) = chars.next() {
        match character {
            '\u{07}' | '\u{9c}' | '\r' | '\n' => break,
            '\u{1b}' => {
                if chars.peek() == Some(&'\\') {
                    let _ = chars.next();
                }
                break;
            }
            _ => {}
        }
    }
}

fn truncate_to_bytes(buffer: &mut String, max_bytes: usize) {
    if buffer.len() <= max_bytes {
        return;
    }
    let mut end = max_bytes;
    while end > 0 && !buffer.is_char_boundary(end) {
        end -= 1;
    }
    buffer.truncate(end);
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn test_state() -> AppState {
        AppState::new(
            "default",
            "openai",
            "gpt-5",
            ThemeName::Dark,
            false,
            SessionId("sess-1".to_owned()),
        )
    }

    fn begin_turn(state: &mut AppState) {
        state.apply_agent_event(AgentEvent::TurnStarted {
            session_id: state.session_id.clone(),
            turn: 1,
        });
    }

    fn push_text(state: &mut AppState, delta: &str) {
        state.apply_agent_event(AgentEvent::TextDelta {
            delta: delta.to_owned(),
        });
    }

    #[test]
    fn cancelled_turn_seals_every_late_event_until_the_next_turn_starts() {
        let mut state = test_state();
        begin_turn(&mut state);
        push_text(&mut state, "abandoned partial reply");
        assert_eq!(state.cancel_turn(), UiAction::CancelTurn);
        assert!(!state.is_busy);
        assert!(state.turn_output_sealed);
        assert_eq!(state.streaming_text, "");

        for event in [
            AgentEvent::TextDelta {
                delta: "late text".to_owned(),
            },
            AgentEvent::ReasoningDelta {
                delta: "late reasoning".to_owned(),
            },
            AgentEvent::ToolStarted {
                call_id: "late-call".to_owned(),
                name: "terminal".to_owned(),
                summary: "late tool".to_owned(),
            },
            AgentEvent::ToolCompleted {
                call_id: "late-call".to_owned(),
                name: "terminal".to_owned(),
                ok: true,
                duration_ms: 1,
                preview: "late result".to_owned(),
            },
            AgentEvent::TurnCompleted {
                session_id: SessionId("sess-1".to_owned()),
                final_response: "abandoned response".to_owned(),
                usage: TokenUsage::default(),
            },
            AgentEvent::TurnFailed {
                session_id: SessionId("sess-1".to_owned()),
                error: "abandoned failure".to_owned(),
            },
        ] {
            state.apply_agent_event(event);
        }
        assert_eq!(state.transcript.len(), 0);
        assert_eq!(
            state.status_banner,
            Some(("info".to_owned(), "Cancellation requested.".to_owned()))
        );
        assert_eq!(state.streaming_text, "");
        assert_eq!(state.streaming_reasoning, "");

        state.apply_agent_event(AgentEvent::Status {
            level: "info".to_owned(),
            message: "post-cancel driver status".to_owned(),
        });
        assert_eq!(
            state.status_banner,
            Some(("info".to_owned(), "post-cancel driver status".to_owned()))
        );

        state.apply_agent_event(AgentEvent::TurnStarted {
            session_id: SessionId("elsewhere".to_owned()),
            turn: 2,
        });
        assert!(state.turn_output_sealed);
        state.apply_agent_event(AgentEvent::TurnStarted {
            session_id: SessionId("sess-1".to_owned()),
            turn: 2,
        });
        assert!(!state.turn_output_sealed);
        assert!(state.is_busy);
        push_text(&mut state, "fresh text");
        state.apply_agent_event(AgentEvent::TurnCompleted {
            session_id: SessionId("sess-1".to_owned()),
            final_response: "fresh response".to_owned(),
            usage: TokenUsage::default(),
        });
        assert!(state.transcript.iter().any(|entry| matches!(
            entry,
            TranscriptEntry::Assistant { content, .. } if content == "fresh response"
        )));
        assert!(state.transcript.iter().all(|entry| match entry {
            TranscriptEntry::Assistant { content, .. } => content != "abandoned response",
            _ => true,
        }));
    }

    #[test]
    fn early_failure_of_the_next_turn_settles_the_sealed_busy_state() {
        let mut state = test_state();
        begin_turn(&mut state);
        assert_eq!(state.cancel_turn(), UiAction::CancelTurn);
        state.is_busy = true;

        state.apply_agent_event(AgentEvent::TurnFailed {
            session_id: state.session_id.clone(),
            error: "next turn could not start".to_owned(),
        });

        assert!(!state.is_busy);
        assert!(state.turn_output_sealed);
        assert_eq!(
            state.status_banner,
            Some(("error".to_owned(), "next turn could not start".to_owned()))
        );
        push_text(&mut state, "still stale");
        assert_eq!(state.streaming_text, "");
    }

    #[test]
    fn cancellation_finalizes_running_tools_and_subagents_only() {
        let mut state = test_state();
        begin_turn(&mut state);
        for (call_id, ok) in [("running", None), ("completed", Some(true))] {
            state.apply_agent_event(AgentEvent::ToolStarted {
                call_id: call_id.to_owned(),
                name: "terminal".to_owned(),
                summary: call_id.to_owned(),
            });
            if let Some(ok) = ok {
                state.apply_agent_event(AgentEvent::ToolCompleted {
                    call_id: call_id.to_owned(),
                    name: "terminal".to_owned(),
                    ok,
                    duration_ms: 1,
                    preview: "done".to_owned(),
                });
            }
        }
        for (child_id, lifecycle) in [("child-running", "running"), ("child-done", "completed")] {
            state.apply_agent_event(AgentEvent::SubagentUpdated {
                child_id: SessionId(child_id.to_owned()),
                label: "worker".to_owned(),
                state: lifecycle.to_owned(),
                delegation_id: None,
            });
        }

        assert_eq!(state.cancel_turn(), UiAction::CancelTurn);

        for card in state.transcript.iter().filter_map(|entry| match entry {
            TranscriptEntry::Tool(card) => Some(card),
            _ => None,
        }) {
            assert!(!card.running);
            assert_eq!(card.ok, Some(card.call_id != "running"));
        }
        assert!(state.subagents.iter().all(|agent| {
            agent.state
                == if agent.child_id.as_str() == "child-running" {
                    "cancelled"
                } else {
                    "completed"
                }
        }));
    }

    #[test]
    fn turn_failed_renders_appended_guidance_as_warning_entries() {
        let mut state = test_state();
        begin_turn(&mut state);

        state.apply_agent_event(AgentEvent::TurnFailed {
            session_id: state.session_id.clone(),
            error: "provider timeout\nQueued correction steered into a turn that stopped. \
                    Sent to the model but unanswered; do not resend. Check what changed first."
                .to_owned(),
        });

        assert!(!state.is_busy);
        let notices: Vec<(String, String)> = state
            .transcript
            .iter()
            .filter_map(|entry| match entry {
                TranscriptEntry::SystemNotice { level, message } => {
                    Some((level.clone(), message.clone()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            notices,
            vec![
                ("error".to_owned(), "provider timeout".to_owned(),),
                (
                    "warn".to_owned(),
                    "Queued correction steered into a turn that stopped. Sent to the model \
                     but unanswered; do not resend. Check what changed first."
                        .to_owned(),
                ),
            ],
            "the error and the steered correction's evidence read as separate entries"
        );
    }

    #[test]
    fn turn_failed_single_line_message_stays_one_error_entry() {
        let mut state = test_state();
        begin_turn(&mut state);

        state.apply_agent_event(AgentEvent::TurnFailed {
            session_id: state.session_id.clone(),
            error: "provider timeout".to_owned(),
        });

        let notices: Vec<(String, String)> = state
            .transcript
            .iter()
            .filter_map(|entry| match entry {
                TranscriptEntry::SystemNotice { level, message } => {
                    Some((level.clone(), message.clone()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            notices,
            vec![("error".to_owned(), "provider timeout".to_owned())]
        );
    }

    #[test]
    fn first_visible_text_skips_the_batch_after_blanks_and_reasoning() {
        let mut state = test_state();
        begin_turn(&mut state);

        push_text(&mut state, "\n\n");
        assert!(!state.visible_shown);
        assert!(!state.take_immediate_paint());
        assert_eq!(state.streaming_text, "");

        push_text(&mut state, "Hi");
        assert!(state.visible_shown);
        assert!(state.take_immediate_paint());
        assert_eq!(state.streaming_text, "Hi");

        push_text(&mut state, "!");
        assert!(!state.take_immediate_paint());
        assert_eq!(state.streaming_text, "Hi!");

        state.apply_agent_event(AgentEvent::ReplySegmentSealed {
            session_id: state.session_id.clone(),
            next_segment: 2,
        });
        assert!(!state.visible_shown);

        push_text(&mut state, "  <THINK>plan");
        assert!(!state.visible_shown);
        assert!(!state.take_immediate_paint());
        assert_eq!(state.streaming_text, "");

        push_text(&mut state, " more");
        assert!(!state.visible_shown);
        assert!(!state.take_immediate_paint());
        assert_eq!(state.streaming_text, "");

        push_text(&mut state, "</tHiNk>\nAnswer");
        assert!(state.visible_shown);
        assert!(state.take_immediate_paint());
        assert_eq!(state.streaming_text, "Answer");
    }

    #[test]
    fn sixteen_thousand_reasoning_deltas_skip_full_buffer_rescans() {
        let mut state = test_state();
        begin_turn(&mut state);

        push_text(&mut state, "<THINK>plan");
        for _ in 0..16_000 {
            push_text(&mut state, "still planning the next step, word by word. ");
        }

        assert!(!state.visible_shown);
        assert_eq!(state.streaming_text, "");
        assert_eq!(state.leading_reasoning.scan_count(), 1);

        push_text(&mut state, "</ThInK>Done");
        assert!(state.visible_shown);
        assert!(state.take_immediate_paint());
        assert_eq!(state.streaming_text, "Done");
        assert_eq!(state.leading_reasoning.scan_count(), 2);
    }

    #[test]
    fn inline_reasoning_is_stripped_from_the_visible_projection_and_commit() {
        let mut state = test_state();
        begin_turn(&mut state);

        push_text(&mut state, "<REASONING_SCRATCHPAD>private");
        assert_eq!(state.streaming_text, "");
        push_text(&mut state, "</reasoning_scratchpad>public");
        assert_eq!(state.streaming_text, "public");

        state.apply_agent_event(AgentEvent::TurnCompleted {
            session_id: state.session_id.clone(),
            final_response: String::new(),
            usage: TokenUsage::default(),
        });
        let Some(TranscriptEntry::Assistant {
            content, reasoning, ..
        }) = state.transcript.last()
        else {
            panic!("expected committed assistant entry");
        };
        assert_eq!(content, "public");
        assert_eq!(reasoning.as_deref(), Some("private"));
    }

    #[test]
    fn final_response_reasoning_is_stripped_and_not_duplicated_from_raw() {
        let mut state = test_state();
        state.streaming_raw = concat!("<", "think>private</", "think>").to_owned();
        state.commit_streaming(Some(
            concat!("<", "think>private</", "think>public").to_owned(),
        ));

        let Some(TranscriptEntry::Assistant {
            content, reasoning, ..
        }) = state.transcript.last()
        else {
            panic!("expected committed assistant entry");
        };
        assert_eq!(content, "public");
        assert_eq!(reasoning.as_deref(), Some("private"));
    }

    #[test]
    fn commit_prefers_explicit_streaming_reasoning_over_inline_blocks() {
        let mut state = test_state();
        state.streaming_reasoning = "structured".to_owned();
        state.commit_streaming(Some(
            concat!("<", "think>private</", "think>public").to_owned(),
        ));

        let Some(TranscriptEntry::Assistant {
            content, reasoning, ..
        }) = state.transcript.last()
        else {
            panic!("expected committed assistant entry");
        };
        assert_eq!(content, "public");
        assert_eq!(reasoning.as_deref(), Some("structured"));
    }

    #[test]
    fn split_opening_tag_stays_hidden_until_the_first_visible_word() {
        let mut state = test_state();
        begin_turn(&mut state);

        for delta in ["<thi", "nk>", "secret"] {
            push_text(&mut state, delta);
            assert_eq!(state.streaming_text, "", "{delta}");
            assert!(!state.visible_shown, "{delta}");
            assert!(!state.take_immediate_paint(), "{delta}");
        }

        push_text(&mut state, concat!("</", "think>"));
        assert_eq!(state.streaming_text, "");
        assert!(!state.visible_shown);
        assert!(!state.take_immediate_paint());
        assert!(!state.streaming_text.contains("secret"));

        push_text(&mut state, "Hello");
        assert_eq!(state.streaming_text, "Hello");
        assert!(state.visible_shown);
        assert!(state.take_immediate_paint());
    }

    #[test]
    fn gt_in_every_reasoning_delta_does_not_rescan_the_full_buffer() {
        let mut state = test_state();
        begin_turn(&mut state);

        push_text(&mut state, concat!("<", "think>"));
        for _ in 0..16_000 {
            push_text(&mut state, "> reasoning ");
        }

        assert_eq!(state.streaming_text, "");
        assert!(!state.visible_shown);
        assert!(state.leading_reasoning.scan_count() <= 2);

        push_text(&mut state, concat!("</", "think>Hello"));
        assert_eq!(state.streaming_text, "Hello");
        assert!(state.visible_shown);
        assert!(state.take_immediate_paint());
    }

    #[test]
    fn lt_in_every_visible_delta_does_not_rescan_the_full_buffer() {
        let mut state = test_state();
        begin_turn(&mut state);

        push_text(&mut state, "Answer");
        let scans = state.leading_reasoning.scan_count();
        for _ in 0..16_000 {
            push_text(&mut state, "<");
        }

        assert!(state.visible_shown);
        assert!(state.streaming_text.starts_with("Answer"));
        assert!(state.leading_reasoning.scan_count() <= scans + 1);
    }

    #[test]
    fn mid_stream_reasoning_after_visible_prefix_never_leaks() {
        let mut state = test_state();
        begin_turn(&mut state);

        for delta in [
            "Answer",
            concat!("<", "reasoning>secret"),
            " still hidden",
            concat!("</", "reasoning> done"),
        ] {
            push_text(&mut state, delta);
            assert!(
                !state.streaming_text.contains("secret"),
                "{delta}: {:?}",
                state.streaming_text
            );
            assert!(
                !state.streaming_text.contains("hidden"),
                "{delta}: {:?}",
                state.streaming_text
            );
        }

        assert_eq!(state.streaming_text, "Answer done");
    }

    #[test]
    fn split_mid_stream_reasoning_tags_after_visible_prefix_never_leak() {
        let mut state = test_state();
        begin_turn(&mut state);

        for delta in ["Answer<th", "ink>secret", " hidden</th", "ink> tail"] {
            push_text(&mut state, delta);
            assert!(
                !state.streaming_text.contains("secret"),
                "{delta}: {:?}",
                state.streaming_text
            );
            assert!(
                !state.streaming_text.contains("hidden"),
                "{delta}: {:?}",
                state.streaming_text
            );
        }

        assert_eq!(state.streaming_text, "Answer tail");
    }

    #[test]
    fn spliced_mid_stream_reasoning_never_leaks_on_later_deltas() {
        let mut state = test_state();
        begin_turn(&mut state);

        let reason_open = concat!("<", "reasoning>");
        let reason_close = concat!("</", "reasoning>");
        let think_close = concat!("</", "think>");

        push_text(&mut state, &format!("Answer<th{reason_open}x"));
        push_text(&mut state, &format!("{reason_close}ink>secret"));
        assert_eq!(state.streaming_text, "Answer");

        push_text(&mut state, " still hidden");
        assert_eq!(state.streaming_text, "Answer");
        assert!(!state.streaming_text.contains("hidden"));

        push_text(&mut state, &format!("{think_close} done"));
        assert_eq!(state.streaming_text, "Answer done");
    }

    #[test]
    fn exhausted_splice_payload_after_visible_text_stays_fail_closed() {
        let mut state = test_state();
        begin_turn(&mut state);

        push_text(&mut state, "Answer");
        assert_eq!(state.streaming_text, "Answer");

        let reason_open = concat!("<", "reasoning>");
        let reason_close = concat!("</", "reasoning>");
        let think_open = concat!("<", "think>");
        let think_close = concat!("</", "think>");
        let mut payload = format!("<th{reason_open}x{reason_close}ink>secret{think_close}");
        for _ in 1..10 {
            payload = format!("<re{think_open}x{think_close}{payload}asoning>secret{reason_close}");
        }

        push_text(&mut state, &payload);
        assert!(state.leading_reasoning.is_quarantined());
        assert!(state.leading_reasoning.is_in_reasoning());
        assert!(!state.streaming_text.contains("secret"));

        for delta in [
            " still hidden",
            " more secret",
            concat!("</", "reasoning> exposed"),
        ] {
            push_text(&mut state, delta);
            assert!(
                !state.streaming_text.contains("hidden"),
                "{delta}: {:?}",
                state.streaming_text
            );
            assert!(
                !state.streaming_text.contains("secret"),
                "{delta}: {:?}",
                state.streaming_text
            );
        }

        state.leading_reasoning.reset();
        assert!(!state.leading_reasoning.is_quarantined());
        assert!(!state.leading_reasoning.is_in_reasoning());
    }

    #[test]
    fn exhausted_splice_payload_streamed_byte_by_byte_never_leaks() {
        let mut state = test_state();
        begin_turn(&mut state);

        push_text(&mut state, "Answer");

        let reason_open = concat!("<", "reasoning>");
        let reason_close = concat!("</", "reasoning>");
        let think_open = concat!("<", "think>");
        let think_close = concat!("</", "think>");
        let mut payload = format!("<th{reason_open}x{reason_close}ink>secret{think_close}");
        for _ in 1..10 {
            payload = format!("<re{think_open}x{think_close}{payload}asoning>secret{reason_close}");
        }

        for ch in payload.chars() {
            let delta = ch.to_string();
            push_text(&mut state, &delta);
            assert!(
                !state.streaming_text.contains("secret"),
                "{delta:?}: {:?}",
                state.streaming_text
            );
            assert!(
                !state.streaming_text.contains("hidden"),
                "{delta:?}: {:?}",
                state.streaming_text
            );
        }

        for delta in [" still hidden", " more secret"] {
            push_text(&mut state, delta);
            assert!(
                !state.streaming_text.contains("hidden"),
                "{delta}: {:?}",
                state.streaming_text
            );
            assert!(
                !state.streaming_text.contains("secret"),
                "{delta}: {:?}",
                state.streaming_text
            );
        }
    }

    #[test]
    fn split_closing_tag_closes_reasoning_and_exposes_visible_text() {
        let mut state = test_state();
        begin_turn(&mut state);

        push_text(&mut state, concat!("<", "think>secret"));
        push_text(&mut state, "</thi");
        assert_eq!(state.streaming_text, "");
        assert!(!state.visible_shown);
        assert!(!state.take_immediate_paint());

        push_text(&mut state, "nk>Hello");
        assert_eq!(state.streaming_text, "Hello");
        assert!(state.visible_shown);
        assert!(state.take_immediate_paint());
    }

    #[test]
    fn streaming_visible_text_preserves_word_separating_space() {
        let mut state = test_state();
        begin_turn(&mut state);

        push_text(&mut state, concat!("<", "think>x</", "think>Hello "));
        assert_eq!(state.streaming_text, "Hello ");
        push_text(&mut state, "world");
        assert_eq!(state.streaming_text, "Hello world");

        state.commit_streaming(None);
        let Some(TranscriptEntry::Assistant {
            content, reasoning, ..
        }) = state.transcript.last()
        else {
            panic!("expected committed assistant entry");
        };
        assert_eq!(content, "Hello world");
        assert_eq!(reasoning.as_deref(), Some("x"));
    }

    #[test]
    fn slash_commands_dispatch_new_actions_and_validate_arguments() {
        let mut state = test_state();
        assert_eq!(
            state.execute_slash_command("/compact"),
            Some(UiAction::Compact)
        );
        assert_eq!(state.execute_slash_command("/compact extra"), None);
        assert_eq!(
            state.status_banner.as_ref().map(|(l, _)| l.as_str()),
            Some("warn")
        );

        assert_eq!(state.execute_slash_command("/undo"), Some(UiAction::Undo));
        assert_eq!(state.execute_slash_command("/undo 1"), None);

        assert_eq!(state.execute_slash_command("/retry"), Some(UiAction::Retry));
        assert_eq!(state.execute_slash_command("/retry now"), None);
        assert_eq!(
            state.status_banner.as_ref().map(|(l, _)| l.as_str()),
            Some("warn")
        );
        state.status_banner = None;

        assert_eq!(
            state.execute_slash_command("/fork"),
            Some(UiAction::ForkSession(None))
        );
        assert_eq!(
            state.execute_slash_command("/fork my branch"),
            Some(UiAction::ForkSession(Some("my branch".to_owned())))
        );
        let exact = "é".repeat(MAX_FORK_LABEL_CHARS);
        assert_eq!(
            state.execute_slash_command(&format!("/fork {exact}")),
            Some(UiAction::ForkSession(Some(exact)))
        );
        let too_long = "é".repeat(MAX_FORK_LABEL_CHARS + 1);
        assert_eq!(
            state.execute_slash_command(&format!("/fork {too_long}")),
            None
        );
        assert_eq!(
            state.status_banner.as_ref().map(|(l, _)| l.as_str()),
            Some("warn")
        );
        assert_eq!(state.execute_slash_command("/fork bad\x1b[31mlabel"), None);
        assert_eq!(state.execute_slash_command("/fork bad\nlabel"), None);
        assert_eq!(state.execute_slash_command("/fork bad\u{202E}label"), None);

        // `/plan` requests a driver change without optimistically flipping `plan_mode`.
        state.status_banner = None;
        assert!(!state.plan_mode);
        assert_eq!(
            state.execute_slash_command("/plan"),
            Some(UiAction::SetPlanMode(true))
        );
        assert!(!state.plan_mode);
        assert_eq!(state.status_banner, None);
        assert_eq!(
            state.execute_slash_command("/plan On"),
            Some(UiAction::SetPlanMode(true))
        );
        assert!(!state.plan_mode);
        assert_eq!(
            state.execute_slash_command("/plan OFF"),
            Some(UiAction::SetPlanMode(false))
        );
        assert!(!state.plan_mode);
        assert_eq!(state.execute_slash_command("/plan status"), None);
        assert_eq!(
            state
                .status_banner
                .as_ref()
                .map(|(l, m)| (l.as_str(), m.contains("OFF"))),
            Some(("info", true))
        );

        state.plan_mode = true;
        assert_eq!(
            state.execute_slash_command("/plan"),
            Some(UiAction::SetPlanMode(false))
        );
        assert!(state.plan_mode);
        assert_eq!(state.execute_slash_command("/plan status"), None);
        assert_eq!(
            state
                .status_banner
                .as_ref()
                .map(|(l, m)| (l.as_str(), m.contains("ON"))),
            Some(("info", true))
        );
        assert_eq!(state.execute_slash_command("/plan bogus"), None);
        assert_eq!(
            state.status_banner.as_ref().map(|(l, _)| l.as_str()),
            Some("warn")
        );
        assert!(state.plan_mode);

        assert_eq!(
            state.execute_slash_command("/status"),
            Some(UiAction::ShowStatus)
        );
        assert_eq!(
            state.execute_slash_command("/cron"),
            Some(UiAction::ShowCron)
        );
        assert_eq!(
            state.execute_slash_command("/hooks"),
            Some(UiAction::ShowHooks)
        );
        assert_eq!(
            state.execute_slash_command("/agents"),
            Some(UiAction::ShowAgents)
        );
    }

    #[test]
    fn every_slash_command_dispatches_without_unknown_command_warning() {
        for spec in SLASH_COMMANDS {
            let mut state = test_state();
            let _ = state.execute_slash_command(spec.name);
            let banner = state
                .status_banner
                .as_ref()
                .map_or("", |(_, message)| message.as_str());
            assert!(
                !banner.starts_with("Unknown command"),
                "{} reported unknown command: {banner}",
                spec.name
            );
        }

        // `/fork` and `/plan` preserve a trailing space when argument space is requested.
        for prefix in ["/fork", "/plan"] {
            let mut state = test_state();
            prefix.clone_into(&mut state.composer);
            state.refresh_slash_suggestions();
            assert_ne!(state.slash_suggestions.len(), 0);
            state.accept_slash_suggestion(true);
            assert_eq!(state.composer, format!("{prefix} "));
        }
    }

    #[test]
    fn approvals_slash_command_lists_autocompletes_and_parses_subcommands() {
        // Catalog listing and composer autocomplete expose the command.
        assert!(SLASH_COMMANDS.iter().any(|spec| spec.name == "/approvals"));
        let filtered = AppState::filtered_commands("/approvals");
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].name, "/approvals");

        let mut state = test_state();
        assert_eq!(
            state.execute_slash_command("/approvals preapproved"),
            Some(UiAction::Approvals(ApprovalsCommand::Preapproved))
        );
        for input in ["/approvals off", "/approvals disable", "/approvals OFF"] {
            assert_eq!(
                state.execute_slash_command(input),
                Some(UiAction::Approvals(ApprovalsCommand::Off)),
                "{input}"
            );
        }
        for input in [
            "/approvals ask",
            "/approvals safe",
            "/approvals smart",
            "/approvals YOLO",
        ] {
            assert_eq!(
                state.execute_slash_command(input),
                Some(UiAction::Approvals(ApprovalsCommand::ProfileMode)),
                "{input}"
            );
        }
        // Valid subcommands dispatch without raising a banner.
        assert_eq!(state.status_banner, None);

        // Completion keeps a trailing space for the subcommand argument.
        state.composer = "/approvals".to_owned();
        state.refresh_slash_suggestions();
        assert_eq!(state.slash_suggestions.len(), 1);
        state.accept_slash_suggestion(true);
        assert_eq!(state.composer, "/approvals ");
    }

    #[test]
    fn approvals_slash_command_rejects_unknown_subcommands_without_action() {
        let mut state = test_state();
        for input in [
            "/approvals",
            "/approvals status",
            "/approvals on",
            "/approvals preapproved extra",
            "/approvals off now",
            "/approvals bogus",
        ] {
            assert_eq!(state.execute_slash_command(input), None, "{input}");
            assert_eq!(
                state
                    .status_banner
                    .as_ref()
                    .map(|(level, _)| level.as_str()),
                Some("warn"),
                "{input}"
            );
            assert_eq!(
                state
                    .status_banner
                    .as_ref()
                    .map(|(_, message)| message.as_str()),
                Some(APPROVALS_USAGE),
                "{input}"
            );
            state.status_banner = None;
        }
    }

    #[test]
    fn yolo_slash_command_lists_autocompletes_and_parses_arguments() {
        // Catalog listing and composer autocomplete expose the command.
        assert!(SLASH_COMMANDS.iter().any(|spec| spec.name == "/yolo"));
        let filtered = AppState::filtered_commands("/yolo");
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].name, "/yolo");

        let mut state = test_state();
        assert_eq!(
            state.execute_slash_command("/yolo"),
            Some(UiAction::SetSessionYolo(None))
        );
        assert_eq!(
            state.execute_slash_command("/yolo on"),
            Some(UiAction::SetSessionYolo(Some(true)))
        );
        assert_eq!(
            state.execute_slash_command("/yolo off"),
            Some(UiAction::SetSessionYolo(Some(false)))
        );
        assert_eq!(
            state.execute_slash_command("/yolo OFF"),
            Some(UiAction::SetSessionYolo(Some(false)))
        );
        // Valid arguments dispatch without raising a banner.
        assert_eq!(state.status_banner, None);

        // Completion keeps a trailing space for the argument.
        state.composer = "/yolo".to_owned();
        state.refresh_slash_suggestions();
        assert_eq!(state.slash_suggestions.len(), 1);
        state.accept_slash_suggestion(true);
        assert_eq!(state.composer, "/yolo ");
    }

    #[test]
    fn a_mistyped_yolo_argument_answers_usage_and_changes_nothing() {
        let mut state = test_state();
        for input in ["/yolo of", "/yolo OFFF", "/yolo no", "/yolo on off"] {
            assert_eq!(state.execute_slash_command(input), None, "{input}");
            assert_eq!(
                state
                    .status_banner
                    .as_ref()
                    .map(|(level, _)| level.as_str()),
                Some("warn"),
                "{input}"
            );
            assert_eq!(
                state
                    .status_banner
                    .as_ref()
                    .map(|(_, message)| message.as_str()),
                Some(YOLO_USAGE),
                "{input}"
            );
            state.status_banner = None;
        }
    }

    #[test]
    fn reasoning_slash_command_lists_and_dispatches_canonical_efforts() {
        // Catalog listing and composer autocomplete expose the command.
        assert!(SLASH_COMMANDS.iter().any(|spec| spec.name == "/reasoning"));
        let filtered = AppState::filtered_commands("/reasoning");
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].name, "/reasoning");

        let mut state = test_state();
        for level in CANONICAL_REASONING_EFFORTS {
            assert_eq!(
                state.execute_slash_command(&format!("/reasoning {level}")),
                Some(UiAction::SetReasoningEffort {
                    effort: (*level).to_owned(),
                    global: false,
                }),
                "{level}"
            );
        }
        assert_eq!(state.status_banner, None);
    }

    #[test]
    fn reasoning_scope_flags_and_display_settings_dispatch_the_upstream_forms() {
        let mut state = test_state();
        assert_eq!(
            state.execute_slash_command("/reasoning --global high"),
            Some(UiAction::SetReasoningEffort {
                effort: "high".to_owned(),
                global: true,
            })
        );
        assert_eq!(
            state.execute_slash_command("/reasoning --session low"),
            Some(UiAction::SetReasoningEffort {
                effort: "low".to_owned(),
                global: false,
            })
        );
        assert_eq!(
            state.execute_slash_command("/reasoning --GLOBAL High"),
            Some(UiAction::SetReasoningEffort {
                effort: "high".to_owned(),
                global: true,
            })
        );
        // Display settings apply to the interface's own state and report it.
        assert_eq!(
            state.execute_slash_command("/reasoning show"),
            Some(UiAction::SetReasoningDisplay(ReasoningDisplay::Show))
        );
        assert!(state.show_thinking);
        assert!(!state.reasoning_full);
        assert_eq!(
            state.execute_slash_command("/reasoning hide"),
            Some(UiAction::SetReasoningDisplay(ReasoningDisplay::Hide))
        );
        assert!(!state.show_thinking);
        assert_eq!(
            state.execute_slash_command("/reasoning full"),
            Some(UiAction::SetReasoningDisplay(ReasoningDisplay::Full))
        );
        assert!(state.show_thinking);
        assert!(state.reasoning_full);
        assert_eq!(
            state.execute_slash_command("/reasoning clamp"),
            Some(UiAction::SetReasoningDisplay(ReasoningDisplay::Clamp))
        );
        assert!(state.show_thinking);
        assert!(!state.reasoning_full);
        // Valid arguments raise no warning banner.
        assert_eq!(
            state
                .status_banner
                .as_ref()
                .map(|(level, _)| level.as_str()),
            Some("info")
        );
    }

    #[test]
    fn a_mistyped_reasoning_argument_answers_usage_and_changes_nothing() {
        let mut state = test_state();
        let usage = reasoning_usage_line();
        for input in [
            "/reasoning hihg",
            "/reasoning high med",
            "/reasoning bogus",
            "/reasoning --bogus high",
            "/reasoning --global",
            "/reasoning --global --session high",
            "/reasoning --global high low",
            "/reasoning -high",
        ] {
            assert_eq!(state.execute_slash_command(input), None, "{input}");
            assert_eq!(
                state
                    .status_banner
                    .as_ref()
                    .map(|(level, _)| level.as_str()),
                Some("warn"),
                "{input}"
            );
            assert_eq!(
                state
                    .status_banner
                    .as_ref()
                    .map(|(_, message)| message.as_str()),
                Some(usage.as_str()),
                "{input}"
            );
            state.status_banner = None;
        }
        assert_eq!(state.reasoning_effort, None);
    }

    #[test]
    fn bare_reasoning_reports_the_live_settings_and_issues_no_action() {
        let mut state = test_state();
        state.reasoning_effort = Some("high".to_owned());
        state.show_thinking = true;
        assert_eq!(state.execute_slash_command("/reasoning"), None);
        let (_, message) = state.status_banner.clone().unwrap();
        assert!(message.contains("high"), "{message}");
        assert!(message.contains("on"), "{message}");
        assert!(message.contains("clamped"), "{message}");
        assert_eq!(state.reasoning_effort, Some("high".to_owned()));

        // The full-text state is reported in the same line.
        state.reasoning_full = true;
        state.status_banner = None;
        assert_eq!(state.execute_slash_command("/reasoning"), None);
        let (_, message) = state.status_banner.clone().unwrap();
        assert!(message.contains("full"), "{message}");
    }

    fn load_test_catalog() -> hermes_core::I18nCatalog {
        let dir = tempfile::tempdir().unwrap();
        let home = hermes_core::HermesHome::new(dir.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        std::fs::write(
            home.locales_dir().join("fr.yaml"),
            "tui:\n  status:\n    ready: \"Prêt\"\n",
        )
        .unwrap();
        hermes_core::I18nCatalog::load(&home, None, "fr").unwrap()
    }

    #[test]
    fn default_state_translate_returns_exact_fallback_bytes() {
        let state = test_state();
        assert!(state.i18n.is_none());
        let fallback = " Context ";
        let translated = state.translate("tui.panel.context", fallback);
        assert_eq!(translated, fallback);
        assert_eq!(translated.as_bytes(), fallback.as_bytes());
        assert_eq!(
            state.translate("tui.missing.key", "Fallback é"),
            "Fallback é"
        );
    }

    #[test]
    fn i18n_catalog_overrides_known_key_and_falls_back_for_missing_keys() {
        let state = test_state().with_i18n_catalog(load_test_catalog());
        assert!(state.i18n.is_some());
        assert_eq!(state.translate("tui.status.ready", "Ready"), "Prêt");
        assert_eq!(
            state.translate("tui.missing.label", "Exact fallback"),
            "Exact fallback"
        );

        let mut state = test_state();
        state.set_i18n_catalog(Some(load_test_catalog()));
        assert_eq!(state.translate("tui.status.ready", "Ready"), "Prêt");
        state.set_i18n_catalog(None);
        assert!(state.i18n.is_none());
        assert_eq!(state.translate("tui.status.ready", "Ready"), "Ready");
    }

    #[test]
    fn explicit_translation_equal_to_key_beats_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let home = hermes_core::HermesHome::new(dir.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        std::fs::write(
            home.locales_dir().join("fr.yaml"),
            "tui:\n  status:\n    same: \"tui.status.same\"\n",
        )
        .unwrap();
        let catalog = hermes_core::I18nCatalog::load(&home, None, "fr").unwrap();
        let state = test_state().with_i18n_catalog(catalog);
        let key = "tui.status.same";
        let fallback = "Fallback";
        let translated = state.translate(key, fallback);
        assert_eq!(translated, key);
        assert_ne!(translated, fallback);
    }

    /// Assemble a credential-shaped value at runtime so the source tree never
    /// carries a literal token.
    fn split_credential() -> (String, String) {
        (
            ["s", "k-", "abcdefghij"].concat(),
            ["1234567890", "XYZ"].concat(),
        )
    }

    fn assert_clean_inline(text: &str) {
        assert!(
            !text.chars().any(|ch| ch.is_control() || is_format_char(ch)),
            "inline text kept control or format characters: {text:?}"
        );
    }

    fn assert_redacted_and_clean(text: &str, head: &str, tail: &str) {
        assert!(text.contains("[REDACTED]"), "{text:?}");
        assert!(!text.contains(head), "{text:?}");
        assert!(!text.contains(tail), "{text:?}");
        assert_clean_inline(text);
    }

    #[test]
    fn terminal_sanitizers_strip_c0_c1_escape_cr_and_format_chars() {
        let dirty = "a\x00b\x1b]52;c;ZGF0YQ==\x07c\u{9b}31md\r\ne\tf\u{7f}g\u{202E}h\u{202C}i\u{2066}j\u{2069}k\u{200B}l\u{FEFF}m";
        let inline = sanitize_terminal_inline(dirty);
        assert_clean_inline(&inline);
        assert!(inline.contains("ab]52;c;ZGF0YQ==c31m"), "{inline:?}");
        assert!(inline.contains("ghijklm"), "{inline:?}");
        assert!(!inline.contains('\n'));

        let multiline = sanitize_terminal_multiline(
            "line1\r\nline2\t\x1b]52;c;x\x07\u{9b}\r\u{202E}\u{200B}end\u{7f}",
        );
        assert_eq!(multiline, "line1\nline2]52;c;xend");
        assert!(
            !multiline
                .chars()
                .any(|ch| ch != '\n' && (ch.is_control() || is_format_char(ch)))
        );
    }

    #[test]
    fn turn_failed_consumes_escape_payloads_and_redacts_a_reassembled_secret() {
        let mut state = test_state();
        let (head, tail) = split_credential();
        let error = format!(
            "turn failed {head}\u{202E}\x1b]52;c;ZXZpbA==\x07\x1b[31m{tail}\nretry \x1b]0;title\x07later"
        );

        state.apply_agent_event(AgentEvent::TurnFailed {
            session_id: state.session_id.clone(),
            error,
        });

        let (level, banner) = state.status_banner.clone().unwrap();
        assert_eq!(level, "error");
        assert_redacted_and_clean(&banner, &head, &tail);

        let notices: Vec<(&str, &str)> = state
            .transcript
            .iter()
            .filter_map(|entry| match entry {
                TranscriptEntry::SystemNotice { level, message } => {
                    Some((level.as_str(), message.as_str()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(notices.len(), 2, "{notices:?}");
        assert_eq!(notices[0].0, "error");
        assert_redacted_and_clean(notices[0].1, &head, &tail);
        assert_eq!(notices[1].0, "warn");
        let guidance = notices[1].1;
        assert_clean_inline(guidance);
        assert!(
            !guidance.contains(head.as_str()) && !guidance.contains(tail.as_str()),
            "{guidance:?}"
        );
        for (_, message) in notices {
            assert!(
                !message.contains("ZXZpbA=="),
                "OSC payload leaked: {message:?}"
            );
            assert!(
                !message.contains("title"),
                "OSC title payload leaked: {message:?}"
            );
            assert!(!message.contains("31m"), "CSI payload leaked: {message:?}");
        }
        assert!(state.transcript.iter().all(|entry| match entry {
            TranscriptEntry::SystemNotice { message, .. } => !message.contains('\n'),
            _ => true,
        }));
    }

    #[test]
    fn apply_agent_event_redacts_and_sanitizes_ingested_payloads() {
        let mut state = test_state();
        let (head, tail) = split_credential();
        let split_secret = format!("{head}\u{202E}{tail}");

        state.apply_agent_event(AgentEvent::Status {
            level: "info".to_owned(),
            message: format!("status {split_secret} \x1b]52;c;x\x07\u{9b}\r"),
        });
        let (level, message) = state.status_banner.clone().unwrap();
        assert_eq!(level, "info");
        assert_redacted_and_clean(&message, &head, &tail);

        state.apply_agent_event(AgentEvent::ToolStarted {
            call_id: "call-1".to_owned(),
            name: "terminal".to_owned(),
            summary: format!("run {split_secret}\x1b]52;c;y\x07\u{9b}\r\nend"),
        });
        let summary = match state.transcript.last() {
            Some(TranscriptEntry::Tool(card)) => card.summary.clone(),
            _ => panic!("expected tool card"),
        };
        assert_redacted_and_clean(&summary, &head, &tail);

        state.apply_agent_event(AgentEvent::ToolCompleted {
            call_id: "call-1".to_owned(),
            name: "terminal".to_owned(),
            ok: true,
            duration_ms: 5,
            preview: format!("out {split_secret}\x1b[31m\u{9b}\r\nend"),
        });
        let preview = match state.transcript.last() {
            Some(TranscriptEntry::Tool(card)) => card.preview.clone(),
            _ => panic!("expected completed tool card"),
        };
        assert_redacted_and_clean(&preview, &head, &tail);

        state.apply_agent_event(AgentEvent::ApprovalRequested {
            call_id: "call-2".to_owned(),
            tool: "terminal".to_owned(),
            optional: false,
            command_preview: format!("rm {split_secret}\x1b]52;c;z\x07\u{9b}\r\n--force"),
            risk: "high".to_owned(),
            reason: format!("why {split_secret}\u{202E}\u{9b}\r\n"),
        });
        let ModalKind::Approval {
            command, reason, ..
        } = &state.modal
        else {
            panic!("expected approval modal");
        };
        assert_redacted_and_clean(command, &head, &tail);
        assert!(command.contains("--force"), "{command:?}");
        assert_redacted_and_clean(reason, &head, &tail);
    }

    #[test]
    fn session_title_redacts_registered_secrets_when_a_scope_is_supplied() {
        let secret = "opaque-custom-val-999";
        let mut secrets = SecretScope::in_memory();
        secrets.set("CUSTOM_TEST_TOKEN", secret).unwrap();

        let mut state = test_state();
        state.set_session_title_with_secrets(
            &format!("chat about {secret} settings"),
            Some(&secrets),
        );
        assert!(state.session_title.contains("[REDACTED]"), "{state:?}");
        assert!(!state.session_title.contains(secret), "{state:?}");
        assert!(
            state.session_title.contains("chat about") && state.session_title.contains("settings"),
            "{state:?}"
        );

        // Without a scope only credential shapes are redacted; the opaque
        // value survives, matching the previous contract.  Live session
        // switches rely on the driver's scope-aware scrub before the event is
        // emitted; the persisted startup title is the TUI-side gap.
        let mut unscoped = test_state();
        unscoped.set_session_title(&format!("chat about {secret} settings"));
        assert!(unscoped.session_title.contains(secret), "{unscoped:?}");
    }

    #[test]
    fn typing_over_an_optional_card_routes_to_the_composer_and_never_approves() {
        let mut state = test_state();
        state.apply_agent_event(AgentEvent::ApprovalRequested {
            call_id: "optional-card".to_owned(),
            tool: "cronjob".to_owned(),
            command_preview: "schedule".to_owned(),
            risk: "medium".to_owned(),
            reason: "routine offer".to_owned(),
            optional: true,
        });
        for ch in ['w', 'h', 'a', 't', ' ', '1'] {
            let action = state.handle_key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
            assert_eq!(action, None);
        }
        assert_eq!(state.composer, "what 1");
        assert!(matches!(state.modal, ModalKind::Approval { .. }));
        let action = state.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(
            action,
            Some(UiAction::ApprovalDecision {
                call_id: "optional-card".to_owned(),
                choice: ApprovalChoice::Deny,
            })
        );
        assert_eq!(state.modal, ModalKind::None);
        assert_eq!(state.take_next_prompt().as_deref(), Some("what 1"));
    }

    #[test]
    fn pending_next_prompts_keep_only_the_newest_bounded_window() {
        let mut state = test_state();
        for index in 0..(MAX_PENDING_NEXT_PROMPTS + 20) {
            state.queue_next_prompt(format!("prompt-{index}"));
        }

        let mut prompts = Vec::new();
        while let Some(prompt) = state.take_next_prompt() {
            prompts.push(prompt);
        }
        assert_eq!(prompts.len(), MAX_PENDING_NEXT_PROMPTS);
        assert_eq!(
            prompts.first().map(String::as_str),
            Some("prompt-20"),
            "the oldest overflow entries must be evicted first"
        );
        assert_eq!(
            prompts.last().map(String::as_str),
            Some("prompt-51"),
            "the newest prompt must survive"
        );
    }

    #[test]
    fn slash_queue_and_failed_commands_preserve_attached_images() {
        let mut state = test_state();
        assert!(state.attach_image("image-a"));
        state.set_composer("/queue keep this");
        assert_eq!(state.submit_composer(), None);
        let Some(entry) = state.take_next_prompt_entry() else {
            panic!("the queue command must enqueue its message");
        };
        assert_eq!(entry.text, "keep this");
        assert_eq!(entry.images, vec!["image-a"]);
        assert!(entry.literal);
        assert_eq!(state.attached_images, Vec::<String>::new());

        let mut failing = test_state();
        assert!(failing.attach_image("image-b"));
        failing.set_composer("/not-a-command");
        assert_eq!(failing.submit_composer(), None);
        assert_eq!(failing.attached_images, vec!["image-b"]);
    }

    #[test]
    fn idle_steer_queues_with_images_and_busy_steer_carries_them() {
        let mut idle = test_state();
        assert!(idle.attach_image("image-idle"));
        idle.set_composer("/steer take the short route");
        assert_eq!(idle.submit_composer(), None);
        let Some(entry) = idle.take_next_prompt_entry() else {
            panic!("an idle steer must queue its message");
        };
        assert_eq!(entry.text, "take the short route");
        assert_eq!(entry.images, vec!["image-idle"]);

        let mut busy = test_state();
        busy.is_busy = true;
        assert!(busy.attach_image("image-busy"));
        busy.set_composer("/steer keep the tone");
        let Some(UiAction::SteerWithImages(prompt)) = busy.submit_composer() else {
            panic!("a busy steer with an image must carry it");
        };
        assert_eq!(prompt.text, "keep the tone");
        assert_eq!(prompt.images, vec!["image-busy"]);
        assert!(prompt.literal);
    }

    #[test]
    fn an_ordinary_prompt_forwards_its_attached_image() {
        let mut state = test_state();
        assert!(state.attach_image("image-c"));
        state.set_composer("please inspect this");
        let Some(UiAction::SubmitPromptWithImages(prompt)) = state.submit_composer() else {
            panic!("an attached image must reach the submitted turn");
        };
        assert_eq!(prompt.text, "please inspect this");
        assert_eq!(prompt.images, vec!["image-c"]);
        assert!(!prompt.literal);
        assert!(state.attach_image("kept"));
        assert_eq!(state.attached_images, vec!["kept"]);
    }

    #[test]
    fn oversized_image_attachments_are_rejected_and_capped() {
        let mut state = test_state();
        // A reference over the per-image byte bound is never staged.
        let oversized = "x".repeat(MAX_ATTACHED_IMAGE_BYTES + 1);
        assert!(!state.attach_image(oversized.clone()));
        assert_eq!(state.attached_images, Vec::<String>::new());
        assert!(state.attach_image("fits"));
        assert_eq!(state.attached_images, vec!["fits"]);

        // A queued prompt drops oversized references and keeps the rest.
        state.queue_prompt(QueuedPrompt {
            text: "with images".to_owned(),
            images: vec![oversized.clone(), "kept-too".to_owned()],
            literal: false,
        });
        let Some(entry) = state.take_next_prompt_entry() else {
            panic!("the queued prompt must be retained");
        };
        assert_eq!(entry.images, vec!["kept-too"]);

        // The total queued byte budget bounds every staged and queued
        // reference together.
        let mut budgeted = test_state();
        let chunk = "y".repeat(MAX_ATTACHED_IMAGE_BYTES);
        for _ in 0..(MAX_TOTAL_QUEUED_IMAGE_BYTES / MAX_ATTACHED_IMAGE_BYTES) {
            assert!(budgeted.attach_image(chunk.clone()));
        }
        assert!(
            !budgeted.attach_image(chunk),
            "the total queued byte budget must hold"
        );
        assert_eq!(budgeted.queued_image_bytes(), MAX_TOTAL_QUEUED_IMAGE_BYTES);

        // A restored attachment runs under the same budget.
        let mut restored = test_state();
        assert!(restored.attach_image("staged"));
        restored.restore_attached_images([oversized]);
        assert_eq!(restored.attached_images, vec!["staged"]);
    }

    #[test]
    fn composer_append_is_bounded_and_never_splits_utf8() {
        let mut state = test_state();
        state.append_composer(&"a".repeat(MAX_COMPOSER_BYTES + 100));
        assert_eq!(state.composer.len(), MAX_COMPOSER_BYTES);
        assert!(state.composer.is_char_boundary(state.composer.len()));

        state.composer = "a".repeat(MAX_COMPOSER_BYTES - 1);
        state.append_composer("é");
        assert_eq!(state.composer.len(), MAX_COMPOSER_BYTES - 1);
        assert!(state.composer.is_char_boundary(state.composer.len()));
    }

    #[test]
    fn only_composer_pastes_expand_and_each_token_expands_at_most_once() {
        let mut state = test_state();
        state.set_paste_limits(1, 1);
        assert!(state.insert_paste("actual payload", false).collapse);
        let token = state
            .pasted_texts
            .front()
            .map_or_default(|placeholder| placeholder.token.clone());
        state.composer = format!("{token}{token}");
        let expanded = state.expand_paste_tokens(&state.composer);
        assert_eq!(expanded, format!("actual payload{token}"));

        let forged = "[Pasted text #99: 1 lines, 8 chars: forged]";
        assert_eq!(state.expand_paste_tokens(forged), forged);
        assert!(
            state
                .insert_paste(&format!("inside {token}"), false)
                .collapse
        );
        let nested = state.expand_paste_tokens(&state.composer);
        assert!(nested.contains(&format!("inside {token}")));
    }

    #[test]
    fn slash_parsing_precedes_expansion_and_other_answers_expand_only_when_changed() {
        let mut state = test_state();
        state.set_paste_limits(1, 1);
        state.composer = "/theme ".to_owned();
        assert!(state.insert_paste("light", false).collapse);
        assert!(matches!(
            state.submit_composer(),
            Some(UiAction::ChangeTheme(ThemeName::Light))
        ));

        let mut other = test_state();
        other.set_paste_limits(1, 1);
        assert!(other.insert_paste("free answer", false).collapse);
        let expanded = other.expand_clarify_other_answer(&other.composer, None);
        assert_eq!(expanded, "free answer");
        assert_eq!(
            other.expand_clarify_other_answer(&expanded, Some(&expanded)),
            "free answer"
        );
        let untouched = "plain answer without a placeholder";
        assert_eq!(
            other.expand_clarify_other_answer(untouched, None),
            untouched
        );

        let token = other.composer.clone();
        other.input_history.push("free answer".to_owned());
        other.composer = token;
        assert!(matches!(
            other.submit_composer(),
            Some(UiAction::SubmitPrompt(prompt)) if prompt == "free answer"
        ));
    }

    #[test]
    fn a_collapsed_paste_submits_its_whole_text_and_never_runs_a_slash_command() {
        let mut state = test_state();
        let text = format!(
            "/new\n{}",
            (0..30)
                .map(|index| format!("line {index}"))
                .collect::<Vec<_>>()
                .join("\n")
        );

        let decision = state.insert_paste(&text, false);

        assert!(decision.collapse);
        assert!(state.composer.starts_with("[Pasted text #1"));
        assert!(!state.composer.contains("{!"));
        match state.submit_composer() {
            Some(UiAction::SubmitPrompt(prompt)) => assert_eq!(prompt, text.trim()),
            other => panic!("a collapsed slash paste must be sent as a prompt: {other:?}"),
        }
        assert_eq!(state.pasted_texts.len(), 0);
    }

    #[test]
    fn a_split_paste_inside_interpolation_keeps_an_inert_token() {
        let mut state = test_state();

        let decision = state.insert_paste("const view = {!load", true);

        assert!(decision.collapse);
        assert!(!state.composer.contains("{!"));
        assert!(state.composer.starts_with("[Pasted text #1"));
        let expanded = state.expand_paste_tokens(&state.composer);
        assert_eq!(expanded, "const view = {!load");
    }

    #[test]
    fn a_short_command_paste_stays_text_but_submits_as_a_prompt() {
        let mut state = test_state();

        let decision = state.insert_paste("/new", false);

        assert!(!decision.collapse);
        assert!(decision.command);
        assert_eq!(state.composer, "/new");
        match state.submit_composer() {
            Some(UiAction::SubmitPrompt(prompt)) => assert_eq!(prompt, "/new"),
            other => panic!("a pasted command must be sent as a prompt: {other:?}"),
        }
    }

    #[test]
    fn a_collapsed_paste_never_clears_pasted_command_suppression() {
        let mut state = test_state();
        assert!(state.insert_paste("/new", false).command);
        assert!(state.pasted_command_pending);

        let body = format!("{}\npayload", "\n".repeat(49));
        let decision = state.insert_paste(&body, false);

        assert!(decision.collapse, "the second paste must collapse");
        assert!(
            state.pasted_command_pending,
            "collapsing another paste must not release the pasted command"
        );
        let expected = format!("/new{body}");
        match state.submit_composer() {
            Some(UiAction::SubmitPrompt(prompt)) => assert_eq!(prompt, expected),
            other => panic!("a mixed pasted command must stay a prompt: {other:?}"),
        }
    }

    #[test]
    fn a_collapsed_paste_larger_than_the_composer_expands_completely_on_submit() {
        let mut state = test_state();
        let text = "z".repeat(MAX_COMPOSER_BYTES + 4_096);

        let decision = state.insert_paste(&text, false);

        assert!(decision.collapse);
        assert!(
            state.composer.len() < text.len(),
            "the unexpanded composer keeps only the bounded label"
        );
        match state.submit_composer() {
            Some(UiAction::SubmitPrompt(prompt)) => assert_eq!(prompt, text),
            other => panic!("the full expanded paste must be submitted: {other:?}"),
        }
    }

    #[test]
    fn a_placeholder_label_that_does_not_fit_is_never_inserted_in_part() {
        let mut state = test_state();
        state.composer = "a".repeat(MAX_COMPOSER_BYTES - 8);
        let before = state.composer.clone();

        let decision = state.insert_paste(&"z".repeat(10_000), false);

        assert!(!decision.collapse);
        assert!(decision.label.is_none());
        assert_eq!(state.pasted_texts.len(), 0);
        assert!(!state.composer.contains("[Pasted text"));
        assert_eq!(
            state.composer, before,
            "a label that cannot fit whole must be dropped atomically"
        );
    }

    #[test]
    fn abandoned_placeholders_are_reclaimed_but_live_tokens_are_never_broken() {
        let mut state = test_state();
        state.set_paste_limits(1, 0);
        for index in 0..MAX_PASTE_PLACEHOLDERS {
            assert!(
                state
                    .insert_paste(&format!("payload-{index}"), false)
                    .collapse
            );
        }
        assert_eq!(state.pasted_texts.len(), MAX_PASTE_PLACEHOLDERS);

        let abandoned = state
            .pasted_texts
            .front()
            .map_or_default(|placeholder| placeholder.token.clone());
        state.composer = state.composer.replacen(abandoned.as_str(), "", 1);
        let decision = state.insert_paste("payload-reclaimed", false);

        assert!(decision.collapse);
        assert_eq!(state.pasted_texts.len(), MAX_PASTE_PLACEHOLDERS);
        assert!(
            state
                .pasted_texts
                .iter()
                .all(|placeholder| placeholder.token != abandoned),
            "the abandoned placeholder must be gone"
        );
        assert!(
            state
                .pasted_texts
                .iter()
                .all(|placeholder| state.composer.contains(&placeholder.token)),
            "every retained placeholder must still have its token in the draft"
        );
        assert_eq!(
            state
                .pasted_texts
                .back()
                .map(|placeholder| placeholder.text.as_str()),
            Some("payload-reclaimed")
        );

        let live_tokens: Vec<String> = state
            .pasted_texts
            .iter()
            .map(|placeholder| placeholder.token.clone())
            .collect();
        let decision = state.insert_paste("payload-inline", false);

        assert!(!decision.collapse);
        assert_eq!(state.pasted_texts.len(), MAX_PASTE_PLACEHOLDERS);
        assert!(
            live_tokens
                .iter()
                .all(|token| state.composer.contains(token)),
            "a full live set must not evict a token still in the composer"
        );
        assert!(state.composer.ends_with("payload-inline"));
    }

    #[test]
    fn a_full_live_placeholder_set_refuses_an_oversized_paste_without_truncation() {
        let mut state = test_state();
        state.set_paste_limits(1, 0);
        for index in 0..MAX_PASTE_PLACEHOLDERS {
            assert!(
                state
                    .insert_paste(&format!("payload-{index}"), false)
                    .collapse
            );
        }
        let composer_before = state.composer.clone();
        let placeholders_before = state.pasted_texts.clone();
        let oversized = "z".repeat(68 * 1024);

        let decision = state.insert_paste(&oversized, false);

        assert!(!decision.collapse);
        assert!(decision.label.is_none());
        assert_eq!(state.composer, composer_before);
        assert_eq!(state.pasted_texts, placeholders_before);
        assert_eq!(state.pasted_texts.len(), MAX_PASTE_PLACEHOLDERS);
        assert!(
            state
                .pasted_texts
                .iter()
                .all(|placeholder| state.composer.contains(&placeholder.token)),
            "every pre-existing live placeholder must remain intact"
        );
        assert!(
            state
                .status_banner
                .as_ref()
                .is_some_and(|(level, message)| {
                    level == "warning" && message.contains("Paste not inserted")
                }),
            "an oversized paste must produce an explicit refusal"
        );
    }

    /// Leave the held menu answering `/` while the composer holds `typed`,
    /// the way a refresh that has not landed yet looks to Enter and Tab.
    fn stale_menu(state: &mut AppState, typed: &str, row: SlashCommandSpec) {
        state.composer = typed.to_owned();
        state.refresh_slash_suggestions();
        state.slash_suggestions_for = "/".to_owned();
        state.slash_suggestions = vec![row];
        state.slash_selected = 0;
    }

    fn slash_row(name: &'static str) -> SlashCommandSpec {
        SLASH_COMMANDS
            .iter()
            .find(|command| command.name == name)
            .copied()
            .unwrap_or(SlashCommandSpec {
                name,
                description: "test row",
            })
    }

    fn enter(state: &mut AppState) -> Option<UiAction> {
        state.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
    }

    fn tab(state: &mut AppState) {
        let _ = state.handle_key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
    }

    #[test]
    fn enter_on_a_stale_slash_menu_submits_plain_typed_text() {
        let mut state = test_state();
        stale_menu(&mut state, "zzqx", slash_row("/new"));

        assert_eq!(
            enter(&mut state),
            Some(UiAction::SubmitPrompt("zzqx".to_owned()))
        );
        assert_eq!(state.composer, "");
    }

    #[test]
    fn enter_on_a_stale_slash_menu_runs_the_typed_slash_text() {
        let mut state = test_state();
        stale_menu(&mut state, "/zzqx", slash_row("/new"));

        assert_eq!(enter(&mut state), None);
        assert_eq!(state.composer, "");
        assert!(
            state
                .status_banner
                .as_ref()
                .is_some_and(|(level, message)| { level == "warn" && message.contains("/zzqx") }),
            "the typed slash text must reach the command dispatcher: {:?}",
            state.status_banner
        );
    }

    #[test]
    fn tab_on_a_stale_slash_menu_does_not_apply_the_older_row() {
        let mut state = test_state();
        stale_menu(&mut state, "/zzqx", slash_row("/new"));

        tab(&mut state);

        assert_eq!(state.composer, "/zzqx");
        assert_eq!(state.slash_suggestions_for, "/");
    }

    #[test]
    fn tab_on_a_fresh_slash_menu_completes_the_typed_text() {
        let mut state = test_state();
        state.composer = "/und".to_owned();
        state.refresh_slash_suggestions();
        assert_eq!(state.slash_suggestions.len(), 1);

        tab(&mut state);

        assert_eq!(state.composer, "/undo");
        assert_eq!(state.slash_suggestions_for, "/undo");
    }

    #[test]
    fn enter_on_a_fresh_slash_menu_completes_the_highlighted_row() {
        let mut state = test_state();
        state.composer = "/und".to_owned();
        state.refresh_slash_suggestions();

        assert_eq!(enter(&mut state), Some(UiAction::Undo));
        assert_eq!(state.composer, "");
    }

    #[test]
    fn enter_on_a_stale_menu_keeps_a_partial_command_name() {
        let mut state = test_state();
        stale_menu(&mut state, "/und", slash_row("/new"));

        assert_eq!(enter(&mut state), None);
        assert_eq!(state.composer, "/und");
        assert_eq!(state.transcript.len(), 0);
    }

    #[test]
    fn enter_on_a_stale_menu_submits_a_non_unique_partial_name() {
        let mut state = test_state();
        stale_menu(&mut state, "/s", slash_row("/new"));

        assert_eq!(enter(&mut state), None);
        assert_eq!(state.composer, "");
        assert!(
            state
                .status_banner
                .as_ref()
                .is_some_and(|(level, message)| { level == "warn" && message.contains("/s") }),
            "an ambiguous partial name must reach the command dispatcher: {:?}",
            state.status_banner
        );
    }

    #[test]
    fn enter_on_a_stale_menu_runs_an_exact_command_as_typed() {
        let mut state = test_state();
        stale_menu(&mut state, "/undo", slash_row("/new"));

        assert_eq!(enter(&mut state), Some(UiAction::Undo));
        assert_eq!(state.composer, "");
    }

    #[test]
    fn runs_another_command_recognizes_only_a_unique_expansion() {
        assert!(AppState::runs_another_command("/und"));
        assert!(AppState::runs_another_command("/UND"));
        assert!(AppState::runs_another_command("  /und  "));
        assert!(!AppState::runs_another_command("/undo"));
        assert!(!AppState::runs_another_command("/s"));
        assert!(!AppState::runs_another_command("/zzqx"));
        assert!(!AppState::runs_another_command("/"));
        assert!(!AppState::runs_another_command("undo"));
        assert!(!AppState::runs_another_command("/und one"));
    }

    #[test]
    fn terminal_text_drops_every_sequence_and_keeps_safe_whitespace() {
        let hostile = "\u{1b}]0;title\u{7}start \u{1b}[31mred\u{1b}[0m \
                       \u{1b}]52;c;UFdORUQ=\u{7}\u{1b}P1;2qPWNED\u{1b}\\line\nnext\rend\ttab\u{7}\u{85}";
        let safe = terminal_text(hostile);
        assert!(!safe.contains('\u{1b}'), "{safe:?}");
        assert!(!safe.contains("PWNED"), "{safe:?}");
        assert!(!safe.contains("UFdORUQ"), "{safe:?}");
        assert!(safe.contains("start red"), "{safe:?}");
        assert!(safe.contains("line\nnext\rend\ttab"), "{safe:?}");
    }

    #[test]
    fn a_sequence_split_between_chunks_is_held_until_whole() {
        let mut filter = TerminalText::new();
        assert_eq!(filter.feed("before \u{1b}]0;", false), "before ");
        assert_eq!(filter.held(), "\u{1b}]0;");
        assert_eq!(filter.feed("the title\u{7} after", false), " after");
        assert_eq!(filter.held(), "");
    }

    #[test]
    fn an_unfinished_sequence_at_turn_end_keeps_the_words_after_it() {
        let mut filter = TerminalText::new();
        assert_eq!(filter.feed("before \u{1b}]0;", false), "before ");
        let rest = filter.feed("the rest of the reply", true);
        assert!(rest.contains("the rest of the reply"), "{rest:?}");
        assert!(!rest.contains('\u{1b}'), "{rest:?}");
        assert_eq!(filter.held(), "");
    }

    #[test]
    fn a_split_crlf_is_held_until_its_second_half_arrives() {
        let mut filter = TerminalText::new();
        assert_eq!(filter.feed("line\r", false), "line");
        assert_eq!(filter.feed("\nnext", false), "\r\nnext");
    }

    #[test]
    fn typed_model_words_read_unicode_dashes_as_options() {
        let words = typed_model_words("kimi-k3 \u{2014}provider custom");
        assert_eq!(
            words,
            ["kimi-k3", "--provider", "custom"]
                .map(str::to_owned)
                .to_vec()
        );
        assert!(is_model_option_word("--provider"));
        assert!(is_model_option_word("\u{2212}x"));
        assert!(is_model_option_word("-p"));
        assert!(!is_model_option_word("Lab"));
        assert!(!is_model_option_word(""));
    }

    #[test]
    fn typed_model_ids_keep_spaces_and_options_are_read_back() {
        let payload = parse_typed_model_payload("kimi-k3/Trae CN --provider custom").unwrap();
        assert_eq!(payload.model, "kimi-k3/Trae CN");
        assert_eq!(payload.provider.as_deref(), Some("custom"));
        assert_eq!(payload.reasoning, None);

        let payload = parse_typed_model_payload("kimi-k3 \u{2014}provider other").unwrap();
        assert_eq!(payload.model, "kimi-k3");
        assert_eq!(payload.provider.as_deref(), Some("other"));

        let payload = parse_typed_model_payload("picked --reasoning HIGH --tui-session").unwrap();
        assert_eq!(payload.model, "picked");
        assert_eq!(payload.reasoning.as_deref(), Some("high"));
    }

    #[test]
    fn unsupported_model_scopes_never_become_a_model_id() {
        for arg in [
            "picked --global",
            "picked -p lab",
            "picked \u{2014}x",
            "\u{2014}provider lab",
        ] {
            assert!(parse_typed_model_payload(arg).is_err(), "{arg}");
        }
    }

    #[test]
    fn a_pickers_choice_keeps_its_dashed_model_id() {
        let payload = parse_picked_model_payload(
            "Lab \u{2014}x Model --provider custom --reasoning HIGH --tui-session",
        )
        .unwrap();
        assert_eq!(payload.model, "Lab \u{2014}x Model");
        assert_eq!(payload.provider.as_deref(), Some("custom"));
        assert_eq!(payload.reasoning.as_deref(), Some("high"));

        let payload = parse_canonical_model_arg("kimi-k3 --tui-session").unwrap();
        assert_eq!(payload.model, "kimi-k3");
        let payload = parse_canonical_model_arg("kimi-k3 --provider custom").unwrap();
        assert_eq!(payload.provider.as_deref(), Some("custom"));
    }

    #[test]
    fn upstream_reasoning_words_parse_as_canonical_levels() {
        for level in ["false", "disabled", "max"] {
            let payload =
                parse_typed_model_payload(&format!("kimi-k3 --reasoning {level}")).unwrap();
            assert_eq!(payload.reasoning.as_deref(), Some(level), "{level}");
            let payload = parse_canonical_model_arg(&format!(
                "kimi-k3 --provider custom --reasoning {level} --tui-session"
            ))
            .unwrap();
            assert_eq!(payload.reasoning.as_deref(), Some(level), "{level}");
            assert_eq!(payload.provider.as_deref(), Some("custom"));
        }
    }

    #[test]
    fn a_reasoning_flag_before_provider_falls_back_to_the_typed_parser() {
        let payload =
            parse_picked_model_payload("kimi-k3 --reasoning max --provider custom --tui-session")
                .unwrap();
        assert_eq!(payload.model, "kimi-k3");
        assert_eq!(payload.provider.as_deref(), Some("custom"));
        assert_eq!(payload.reasoning.as_deref(), Some("max"));

        // The fallback keeps the typed parser's refusals: a reasoning value
        // that is itself an option is a missing value, never a model id.
        let refused =
            parse_picked_model_payload("kimi-k3 --reasoning --provider custom --tui-session");
        assert_eq!(
            refused,
            Err(ModelArgumentError::MissingOptionValue(
                "--reasoning".to_owned()
            ))
        );
    }

    #[test]
    fn slash_model_control_reads_typed_flags_and_refuses_unsupported_scopes() {
        let mut state = test_state();
        assert_eq!(
            state
                .execute_slash_command("/model kimi-k3/Trae CN --provider custom --reasoning HIGH"),
            Some(UiAction::ChangeModel(CanonicalModelPayload {
                model: "kimi-k3/Trae CN".to_owned(),
                provider: Some("custom".to_owned()),
                reasoning: Some("high".to_owned()),
            }))
        );
        assert_eq!(state.model, "kimi-k3/Trae CN");
        assert_eq!(state.provider, "custom");

        assert_eq!(
            state.execute_slash_command(
                "/model Lab \u{2014}x Model --provider custom --tui-session"
            ),
            Some(UiAction::ChangeModel(CanonicalModelPayload {
                model: "Lab \u{2014}x Model".to_owned(),
                provider: Some("custom".to_owned()),
                reasoning: None,
            }))
        );
        assert_eq!(state.model, "Lab \u{2014}x Model");

        assert_eq!(state.execute_slash_command("/model picked --global"), None);
        assert!(matches!(
            state.status_banner.as_ref(),
            Some((level, _message)) if level == "warn"
        ));
    }
}
