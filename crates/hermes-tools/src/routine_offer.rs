//! Offer to repeat a finished task on a schedule.
//!
//! After a person's turn on an interactive surface ends with a reply that took
//! tools to produce, the session's own model is asked ONE text-only question on
//! the turn's warm prompt cache: is this worth doing again later, and if so as
//! which job? A yes goes through the ordinary `cronjob_manage` create and onto
//! the turn-end card ([`crate::cronjob_turn_proposals`]), so nothing is saved
//! unless the person allows it. The system prompt, the tool list and the
//! transcript are untouched: a session that never qualifies pays nothing.
//!
//! A task is offered once. Its answer is kept in the bounded local suggestions
//! store, keyed by the request, and the titles turned down are listed in the
//! question, so a reworded request for the same thing is not offered again
//! either. Nothing leaves the machine: the caller supplies the question asker,
//! the reply renderer and the create handler, and this module writes only that
//! store.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};

use hermes_core::{
    HermesError, HermesHome, HermesResult, ensure_private_dir, open_regular_nofollow,
};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use time::OffsetDateTime;
use uuid::Uuid;

use crate::cronjob_consent::{NO_MCP, READ_ONLY_TOOLSETS, proactive_enabled, sanitize_card_field};
use crate::deferred::TOOL_CALL_NAME;
use crate::registry::{
    CANONICAL_TOOL_ALIASES, REGISTERED_UPSTREAM_TOOLSET_DEFINITIONS, UPSTREAM_TOOLSET_DEFINITIONS,
    canonical_tool_name,
};

/// The offer's name in the session's usage, and the prefix of its dedup keys.
pub const TASK: &str = "routine_offer";

/// Surfaces whose card shows after the reply and gives way to the next message typed.
pub const PLATFORMS: &[&str] = &["cli", "tui", "desktop"];

/// Seconds the question waits for an answer: below the 10s the CLI waits for a
/// stopped turn to settle.
pub const TIMEOUT_SECONDS: f64 = 8.0;

/// Questions asked per session, whatever the answers: a long working session is
/// not asked after every turn.
pub const MAX_ASKS: usize = 3;

/// Existing jobs, and declined offers, listed at the end of the question.
pub const MAX_LISTED: usize = 20;

/// Toolsets that say nothing about what the task looked at, so a job repeating
/// it needs none of them.
pub const BOOKKEEPING: &[&str] = &[
    "clarify",
    "cronjob",
    "delegation",
    "desktop_ui",
    "kanban",
    "memory",
    "onboarding",
    "project",
    "skills",
    "todo",
    "tts",
];

/// Tools a script may call through `hermes_tools`, mirrored from upstream
/// `code_execution_tool.SANDBOX_ALLOWED_TOOLS`.
///
/// A script's transcript holds only its code, so only these names, found as
/// calls in that code, can widen the scope of a job that repeats the task.
pub const SANDBOX_ALLOWED_TOOLS: &[&str] = &[
    "browser_cdp",
    "browser_dialog",
    "browser_exec",
    "browser_vault",
    "clarify",
    "computer_use",
    "cronjob_manage",
    "delegate_task",
    "execute_code",
    "image_generate",
    "manage_connections",
    "memory",
    "patch",
    "process_manage",
    "read_file",
    "search_files",
    "session_search",
    "skill_manage",
    "skill_view",
    "skills_list",
    "terminal",
    "text_to_speech",
    "vision_analyze",
    "web_extract",
    "web_search",
    "write_file",
];

/// Source recorded on an answer to a routine offer.
pub const SOURCE_USAGE: &str = "usage";

/// Status of an offer whose job the person kept.
pub const STATUS_ACCEPTED: &str = "accepted";

/// Status of an offer the person turned down.
pub const STATUS_DISMISSED: &str = "dismissed";

/// The question put to the session's own model on the turn's warm prompt cache.
pub const PROMPT: &str = concat!(
    "(Automatic check after your reply; the user does not see it.) Would the user plausibly want ",
    "the task you just finished done again later, on a schedule, without having to ask?\n",
    "Yes only when the same request gives a new, useful answer each time because what it looks at ",
    "keeps changing: a news brief, a weekly report, an inbox, calendar or ticket digest, a price ",
    "or status check.\n",
    "No when the result is finished: something written, translated, fixed, converted or explained, ",
    "a fact, or a comparison made to decide once. No when the user said they don't want it ",
    "scheduled, or when a job or a declined offer listed below already covers it. If unsure, no.\n",
    "For no, reply NONE. For yes, reply with one JSON object and nothing else:\n",
    "{\"name\": \"2 to 5 words\", \"schedule\": \"every weekday at 8am\", \"prompt\": \"...\"}\n",
    "schedule: the least frequent one that still helps, in waking hours, such as \"every day at ",
    "8am\", \"every friday at 4pm\" or \"every 6h\". prompt: at most 60 words for a fresh session ",
    "that cannot see this chat, with the same sources (absolute paths, full URLs) and the same ",
    "format; it only reads and reports, never sends, buys, edits or deletes. A brief, digest or ",
    "report is always sent; only a check that waits for something says to reply exactly [SILENT] ",
    "until it happens. Write name and prompt in the user's language."
);

const MAX_ANSWER_BYTES: usize = 16 * 1024;
const MAX_NAME_CHARS: usize = 120;
const MAX_SCHEDULE_CHARS: usize = 160;
const MAX_PROMPT_CHARS: usize = 8_000;
const MAX_LISTED_CHARS: usize = 200;
const MAX_CODE_BYTES: usize = 256 * 1024;
const MAX_BRIDGE_CALLS: usize = 32;
const MAX_SUGGESTIONS: usize = 500;
const MAX_SUGGESTIONS_BYTES: u64 = 2 * 1024 * 1024;
const MAX_RECORD_FIELD_CHARS: usize = 200;
const MAX_ID_CHARS: usize = 12;

static WORD_RE: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(r"\w+").ok());
static SCRIPT_CALL_RE: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(r"\b(\w+)\s*\(").ok());

/// One call per process to read and rewrite the store, so two answers cannot
/// overwrite each other; the file itself is replaced atomically.
static SUGGESTIONS_LOCK: Mutex<()> = Mutex::new(());

/// Per-session bookkeeping for routine offers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OfferState {
    /// Questions asked this session, whatever the answers.
    pub asked: usize,
    /// Whether a job was already offered this session: a chat shows at most one.
    pub offered: bool,
}

/// One tool call as a transcript message holds it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnToolCall {
    /// Name of the tool the model called, the `tool_call` bridge included.
    pub name: String,
    /// Parsed arguments of the call.
    #[serde(default)]
    pub arguments: Value,
}

/// One transcript message, for the tool calls it holds.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnMessage {
    /// Calls this message made, in order.
    #[serde(default)]
    pub tool_calls: Vec<TurnToolCall>,
}

/// What a finished turn looked like, as the offer reads it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct FinishedTurn {
    /// Surface that ran the turn; only [`PLATFORMS`] can answer an offer card.
    pub platform: String,
    /// The person's request that started the turn.
    pub user_request: String,
    /// The assistant's final reply.
    pub final_response: String,
    /// Whether the turn ran to its end.
    pub completed: bool,
    /// Whether the turn was interrupted.
    pub interrupted: bool,
    /// Whether the turn failed.
    pub failed: bool,
    /// Index of the turn's first message, or `None` when compaction dropped it.
    pub turn_start: Option<usize>,
    /// The transcript, from which the tools this turn used are read.
    pub messages: Vec<TurnMessage>,
    /// Whether the person pressed Stop.
    pub interrupt_requested: bool,
    /// Text the person typed that this turn never read.
    pub pending_steer: String,
}

impl FinishedTurn {
    /// Whether the turn ended interrupted, so nothing it proposed may still be
    /// shown on a card.
    ///
    /// A Stop counts even when the turn itself ran to its end: it may have been
    /// pressed while the turn's reply was settling.
    #[must_use]
    pub const fn ended_interrupted(&self) -> bool {
        !self.completed || self.interrupted || self.failed || self.interrupt_requested
    }
}

/// Session and profile facts the offer needs and `hermes-tools` cannot read
/// itself.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct OfferPolicy {
    /// Whether this install offers to repeat a finished task at all.
    pub enabled: bool,
    /// Whether the session can show the `cronjob` tool to the model: a session
    /// that cannot create a job is never asked.
    pub cronjob_tool_available: bool,
    /// `cron.proactive` of the active profile; `None` is the default, on.
    pub proactive: Option<bool>,
    /// Why the session would skip the card a new job needs, when nobody could
    /// answer it. Such a session is never asked, since nobody would see the offer.
    pub create_skip_reason: Option<String>,
    /// Whether the turn ran unattended: a scheduled run, a one-shot question, a
    /// messaging app.
    pub unattended: bool,
    /// Whether this is a local turn nobody is watching.
    pub unwatched_local_turn: bool,
    /// Whether the turn belongs to a session the caller will not follow up.
    pub finite_turn: bool,
    /// Whether the turn ran as a side agent's.
    pub side_agent: bool,
    /// Whether the model runs on the local server, whose single slot the
    /// question would hold.
    pub local_server: bool,
}

/// The question put to the session's own model, with how to ask it.
#[derive(Debug, Clone, PartialEq)]
pub struct OfferQuestion {
    /// Text of the question.
    pub prompt: String,
    /// Seconds to wait for the answer ([`TIMEOUT_SECONDS`]).
    pub timeout_seconds: f64,
    /// Name the request goes under in the session's usage.
    pub task: &'static str,
    /// Reasoning effort asked for, which leaves the cached prompt prefix intact.
    pub reasoning_effort: &'static str,
    /// Whether the answer must stay out of the prompt cache.
    pub skip_cache_write: bool,
    /// Whether a Stop on the parent turn ends the question too.
    pub stop_with_parent: bool,
}

impl OfferQuestion {
    /// The routine offer question, asked the way upstream asks it.
    #[must_use]
    pub fn new(prompt: String) -> Self {
        Self {
            prompt,
            timeout_seconds: TIMEOUT_SECONDS,
            task: TASK,
            reasoning_effort: "low",
            skip_cache_write: true,
            stop_with_parent: true,
        }
    }
}

/// What asking the question returned.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AskOutcome {
    /// The model's answer, or `None` when nobody answered in time or the
    /// question was stopped.
    pub answer: Option<String>,
    /// Whether the person pressed Stop while the question was open.
    pub interrupt_requested: bool,
    /// Text the person wrote while the question was open, which the finished
    /// turn never read.
    pub pending_steer: String,
}

/// One job spec parsed from the model's answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OfferSpec {
    /// Short name of the repeating job.
    pub name: String,
    /// Wording of its schedule.
    pub schedule: String,
    /// What a fresh session runs at each schedule hit.
    pub prompt: String,
}

/// The create arguments derived from one offer answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OfferArgs {
    /// Always `create`.
    pub action: &'static str,
    /// Key of the request this offer answers, which its answer is kept under.
    pub key: String,
    /// Short name of the repeating job.
    pub name: String,
    /// Wording of its schedule.
    pub schedule: String,
    /// What a fresh session runs at each schedule hit.
    pub prompt: String,
    /// Toolsets the job needs, or `None` when it only looks things up and gets
    /// the read-only default a job that names none gets.
    pub enabled_toolsets: Option<Vec<String>>,
    /// Whether a `[SILENT]` check needs the previous run's result to compare
    /// with.
    pub continuity: bool,
}

impl OfferArgs {
    /// The create arguments for `spec`, whose job may use `enabled_toolsets`.
    #[must_use]
    pub fn new(key: &str, spec: OfferSpec, enabled_toolsets: Option<Vec<String>>) -> Self {
        let continuity = spec.prompt.contains("[SILENT]");
        Self {
            action: "create",
            key: key.to_owned(),
            name: spec.name,
            schedule: spec.schedule,
            prompt: spec.prompt,
            enabled_toolsets,
            continuity,
        }
    }

    /// The `cronjob_manage` arguments these are passed to the create as. The
    /// offer's own key stays out of them.
    #[must_use]
    pub fn tool_args(&self) -> Value {
        let mut args = json!({
            "action": self.action,
            "name": self.name,
            "schedule": self.schedule,
            "prompt": self.prompt,
        });
        if let Some(toolsets) = &self.enabled_toolsets {
            args["enabled_toolsets"] = json!(toolsets);
        }
        if self.continuity {
            args["continuity"] = Value::Bool(true);
        }
        args
    }
}

/// What the person did with a routine offer, once its card ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OfferAnswer {
    /// The person kept the offered job.
    Accepted,
    /// The person turned the offered job down, or wrote instead of answering.
    Declined,
    /// The card was shown but nobody answered it in time, or the answer came
    /// too late to save. The task may be offered again.
    Unanswered,
    /// No card the person could answer was shown. Nothing is kept.
    NotShown,
}

/// What to keep about the routine offer a turn-end card carried.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OfferedAnswer {
    /// Key of the request the offer answers.
    pub key: String,
    /// Title of the offered job, listed among the declined offers when it was
    /// turned down.
    pub title: String,
    /// What the job does, bounded.
    pub description: String,
    /// The person's answer.
    pub answer: OfferAnswer,
}

/// Caller-supplied side effects of one routine offer.
pub struct OfferEffector<S, Q, C> {
    /// Render the turn's reply. It runs before the question is asked, so the
    /// person reads the answer while it is asked; as with the turn-end card,
    /// nothing reads a steer from the person once it has run.
    pub show_reply: S,
    /// Ask the session's own model the text-only question.
    pub ask: Q,
    /// Run the `cronjob_manage` create, which puts the offered job on the
    /// turn-end card. An `Err` carries the reason nothing reached a card.
    pub create: C,
}

/// Why no offer was attempted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OfferSkip {
    /// A job was already offered this session.
    AlreadyOffered,
    /// The per-session question limit was reached.
    AskLimitReached,
    /// The turn did not satisfy the eligibility rules.
    NotQualified,
    /// Compaction dropped the turn's starting message, so what the turn used is
    /// unknown.
    TurnStartDropped,
    /// The turn already dealt with jobs, or its work goes on in a subagent.
    ManageOrDelegateCalled,
    /// Only bookkeeping toolsets were used, so the model answered alone.
    BookkeepingOnly,
    /// This request's answer is already in the suggestions store.
    AlreadyDecided,
    /// The suggestions store could not be read, so an answer may be missed.
    SuggestionsUnavailable,
}

/// What became of one routine offer attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OfferResult {
    /// No offer was made.
    Skipped(OfferSkip),
    /// A Stop or a waiting message from the person ended the question; nothing
    /// reached a card.
    Stopped,
    /// The model said the task is not worth repeating, or gave no usable job.
    NotWorthRepeating,
    /// The offered job was put on the turn-end card.
    Proposed,
    /// The create path refused the offered job; nothing reached a card. The
    /// string says why, sanitized and bounded.
    Dropped(String),
}

/// Whether the person's Stop ended only the offer, so it must be cleared
/// before the next message is read.
///
/// That Stop ended the question, not the turn's successor: left set it would
/// cancel the next message. A Stop that carries a message of its own is the
/// person's and stays.
#[must_use]
pub const fn consume_stop_on_offer(result: &OfferResult, has_interrupt_message: bool) -> bool {
    matches!(result, OfferResult::Stopped) && !has_interrupt_message
}

/// One keyed answer in the local suggestions store.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SuggestionRecord {
    /// Short random identifier.
    pub id: String,
    /// Job title, shown in the list of declined offers.
    pub title: String,
    /// What the suggested job does, bounded.
    pub description: String,
    /// Where the suggestion came from; [`SOURCE_USAGE`] for a routine offer.
    pub source: String,
    /// Ready-to-run job spec; empty for an offer answered on a card.
    pub job_spec: Value,
    /// Request key this answer spends.
    pub dedup_key: String,
    /// [`STATUS_ACCEPTED`] or [`STATUS_DISMISSED`] once answered.
    pub status: String,
    /// When the record was created.
    pub created_at: String,
    /// When it was answered.
    pub resolved_at: String,
    /// Fields another writer keeps on the record, carried through unchanged.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct SuggestionsFile {
    suggestions: Vec<SuggestionRecord>,
}

#[derive(Serialize)]
struct SuggestionsSnapshot<'a> {
    suggestions: &'a [SuggestionRecord],
}

/// One keyed answer to write to the local suggestions store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordAnswer<'a> {
    /// Job title.
    pub title: &'a str,
    /// What the job does.
    pub description: &'a str,
    /// Where the suggestion came from.
    pub source: &'a str,
    /// Request key this answer spends.
    pub dedup_key: &'a str,
    /// Whether the person kept the job.
    pub accepted: bool,
}

struct TempFileGuard<'a> {
    path: &'a Path,
    armed: bool,
}

impl<'a> TempFileGuard<'a> {
    const fn new(path: &'a Path) -> Self {
        Self { path, armed: true }
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(self.path);
        }
    }
}

fn is_routine_key(key: &str) -> bool {
    key.strip_prefix(TASK)
        .is_some_and(|rest| rest.starts_with(':'))
}

fn truncate_chars(value: &str, limit: usize) -> String {
    value.chars().take(limit).collect()
}

fn turn_messages(turn: &FinishedTurn) -> Option<&[TurnMessage]> {
    let start = turn.turn_start?;
    turn.messages.get(start..)
}

/// A key that is the same for one request however it is spaced, cased or
/// punctuated.
#[must_use]
pub fn task_key(request: &str) -> String {
    let folded = request.to_lowercase();
    let words = WORD_RE.as_ref().map_or_default(|word_re| {
        word_re
            .find_iter(&folded)
            .map(|found| found.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    });
    let digest = Sha256::digest(words.as_bytes());
    format!("{TASK}:{}", hex::encode(&digest[..8]))
}

impl TurnToolCall {
    /// One call whose arguments the transcript holds as JSON text, as
    /// OpenAI-style transcripts do. Text that is not a JSON object gives empty
    /// arguments.
    #[must_use]
    pub fn parse(name: &str, arguments: &str) -> Self {
        let parsed = serde_json::from_str(arguments)
            .ok()
            .filter(Value::is_object)
            .unwrap_or_else(|| json!({}));
        Self {
            name: name.to_owned(),
            arguments: parsed,
        }
    }
}

fn allowed_in_sandbox(tool: &str) -> bool {
    SANDBOX_ALLOWED_TOOLS.contains(&tool)
        || SANDBOX_ALLOWED_TOOLS.contains(&canonical_tool_name(tool))
}

fn script_called_tools(code: &str) -> Vec<String> {
    if code.len() > MAX_CODE_BYTES {
        return Vec::new();
    }
    let Some(call_re) = SCRIPT_CALL_RE.as_ref() else {
        return Vec::new();
    };
    call_re
        .captures_iter(code)
        .filter_map(|captured| captured.get(1))
        .map(|found| found.as_str())
        .filter(|tool| allowed_in_sandbox(tool))
        .map(str::to_owned)
        .collect()
}

fn bridge_entry(value: &Value) -> Option<TurnToolCall> {
    let object = value.as_object()?;
    let name = object.get("name")?.as_str()?;
    let arguments = object
        .get("arguments")
        .cloned()
        .filter(Value::is_object)
        .unwrap_or_else(|| json!({}));
    Some(TurnToolCall {
        name: name.to_owned(),
        arguments,
    })
}

fn bridge_entries(call: &TurnToolCall) -> Vec<TurnToolCall> {
    let Some(object) = call.arguments.as_object() else {
        return Vec::new();
    };
    if let Some(calls) = object.get("calls").and_then(Value::as_array) {
        return calls
            .iter()
            .take(MAX_BRIDGE_CALLS)
            .filter_map(bridge_entry)
            .collect();
    }
    bridge_entry(&call.arguments).into_iter().collect()
}

fn runs_code(name: &str) -> bool {
    canonical_tool_name(name) == "code_execution"
}

/// The tools one turn called: those behind the `tool_call` bridge by their own
/// names, and those a script called through `hermes_tools`, which the
/// transcript holds only as its code.
#[must_use]
pub fn called_tools(messages: &[TurnMessage]) -> Vec<String> {
    let mut names = Vec::new();
    for message in messages {
        for call in &message.tool_calls {
            let called = if canonical_tool_name(&call.name) == TOOL_CALL_NAME {
                bridge_entries(call)
            } else {
                vec![call.clone()]
            };
            for entry in called {
                if entry.name.is_empty() {
                    continue;
                }
                names.push(entry.name.clone());
                if runs_code(&entry.name)
                    && let Some(code) = entry.arguments.get("code").and_then(Value::as_str)
                {
                    names.extend(script_called_tools(code));
                }
            }
        }
    }
    names
}

fn manages_or_delegates(name: &str) -> bool {
    name == "delegate_task" || canonical_tool_name(name) == "cronjob"
}

/// The toolset that owns `name` in the static upstream tables.
fn static_toolset(name: &str) -> Option<&'static str> {
    UPSTREAM_TOOLSET_DEFINITIONS
        .iter()
        .chain(REGISTERED_UPSTREAM_TOOLSET_DEFINITIONS.iter())
        .find(|definition| definition.direct_tools.contains(&name))
        .map(|definition| definition.name)
}

fn connectors_toolset(name: &str) -> Option<String> {
    name.starts_with("connectors__")
        .then(|| "connections".to_owned())
}

/// The toolset a called tool belongs to, as the registry names it. A tool is
/// looked up under its own name and under every other name it answers to; an
/// MCP tool belongs to its server, and a connector tool to `connections`.
fn toolset_of_tool(name: &str) -> Option<String> {
    if let Some(rest) = name.strip_prefix("mcp__") {
        return rest
            .split_once("__")
            .map(|(server, _tool)| server.to_owned());
    }
    let canonical = canonical_tool_name(name);
    let owned = static_toolset(name)
        .or_else(|| static_toolset(canonical))
        .or_else(|| {
            CANONICAL_TOOL_ALIASES
                .iter()
                .filter(|(_, target)| *target == canonical)
                .find_map(|(alias, _)| static_toolset(alias))
        });
    if let Some(toolset) = owned {
        return Some(toolset.to_owned());
    }
    connectors_toolset(name)
}

/// The toolsets a turn's called tools belong to.
#[must_use]
pub fn toolsets_for_tools(names: &[String]) -> BTreeSet<String> {
    names
        .iter()
        .filter_map(|name| toolset_of_tool(name))
        .collect()
}

fn is_bookkeeping(toolset: &str) -> bool {
    BOOKKEEPING.contains(&toolset)
}

fn is_read_only(toolset: &str) -> bool {
    READ_ONLY_TOOLSETS
        .iter()
        .any(|allowed| allowed.eq_ignore_ascii_case(toolset))
}

fn is_builtin_toolset(toolset: &str) -> bool {
    toolset == "connections"
        || UPSTREAM_TOOLSET_DEFINITIONS
            .iter()
            .chain(REGISTERED_UPSTREAM_TOOLSET_DEFINITIONS.iter())
            .any(|definition| definition.name == toolset)
}

/// What a repeating job needs to do the same again: the toolsets its task used.
///
/// `None` when those only look things up, which is what a job that names none
/// gets (`cronjob_consent::pin_notify_only`). A list that names no MCP server
/// would get every one of them, so a list of built-in toolsets only says
/// [`NO_MCP`].
#[must_use]
pub fn job_toolsets(used: &BTreeSet<String>) -> Option<Vec<String>> {
    let needed: BTreeSet<String> = used
        .iter()
        .filter(|toolset| !is_bookkeeping(toolset.as_str()))
        .cloned()
        .collect();
    if needed.iter().all(|toolset| is_read_only(toolset.as_str())) {
        return None;
    }
    let mut list = needed.clone();
    list.insert("web".to_owned());
    if needed
        .iter()
        .all(|toolset| is_builtin_toolset(toolset.as_str()))
    {
        list.insert(NO_MCP.to_owned());
    }
    Some(list.into_iter().collect())
}

fn bounded_field(value: &str, limit: usize) -> Option<String> {
    let sanitized = sanitize_card_field(value);
    if sanitized.is_empty() || sanitized.chars().count() > limit {
        return None;
    }
    Some(sanitized)
}

/// Parse the model's answer into one bounded job spec.
///
/// The answer holds one JSON object whose `name`, `schedule` and `prompt` are
/// all non-empty strings; anything else, `NONE` included, is no offer. Each
/// field is made safe to draw on a card, and an offer with a field too long to
/// show is dropped rather than cut.
#[must_use]
pub fn parse_answer(answer: Option<&str>) -> Option<OfferSpec> {
    let answer = answer?;
    if answer.len() > MAX_ANSWER_BYTES {
        return None;
    }
    let start = answer.find('{')?;
    let end = answer.rfind('}')?;
    if end <= start {
        return None;
    }
    let value = serde_json::from_str::<Value>(&answer[start..=end]).ok()?;
    let object = value.as_object()?;
    Some(OfferSpec {
        name: bounded_field(object.get("name")?.as_str()?, MAX_NAME_CHARS)?,
        schedule: bounded_field(object.get("schedule")?.as_str()?, MAX_SCHEDULE_CHARS)?,
        prompt: bounded_field(object.get("prompt")?.as_str()?, MAX_PROMPT_CHARS)?,
    })
}

fn listed(lines: &[String]) -> String {
    let first = lines.len().saturating_sub(MAX_LISTED);
    let shown: Vec<String> = lines[first..]
        .iter()
        .map(|line| truncate_chars(&sanitize_card_field(line), MAX_LISTED_CHARS))
        .filter(|line| !line.is_empty())
        .collect();
    if shown.is_empty() {
        "none".to_owned()
    } else {
        shown.join("; ")
    }
}

/// The whole question, with the existing jobs and the declined offers it lists.
///
/// Each line of `existing_jobs` names one job and its schedule; each of
/// `declined` is the title of an offer the person turned down.
#[must_use]
pub fn question(declined: &[String], existing_jobs: &[String]) -> String {
    format!(
        "{PROMPT}\nExisting jobs: {}\nDeclined offers: {}",
        listed(existing_jobs),
        listed(declined)
    )
}

/// Whether the person pressed Stop, or wrote something this turn never read.
#[must_use]
pub fn moved_on(turn: &FinishedTurn) -> bool {
    turn.interrupt_requested || !turn.pending_steer.trim().is_empty()
}

fn cron_guidance(policy: &OfferPolicy) -> bool {
    policy.cronjob_tool_available && proactive_enabled(policy.proactive)
}

/// Whether a finished turn is asked about at all.
///
/// It must be a turn a person typed, on a surface that can answer a card, in a
/// session that can create jobs and a profile that wants offers.
#[must_use]
pub fn qualifies(turn: &FinishedTurn, policy: &OfferPolicy) -> bool {
    turn.completed
        && !turn.interrupted
        && !turn.failed
        && PLATFORMS.contains(&turn.platform.as_str())
        && !turn.user_request.trim().is_empty()
        && !turn.final_response.trim().is_empty()
        && !moved_on(turn)
        && policy.enabled
        && cron_guidance(policy)
        && policy
            .create_skip_reason
            .as_deref()
            .is_none_or(|reason| reason.trim().is_empty())
        && !policy.unattended
        && !policy.unwatched_local_turn
        && !policy.finite_turn
        && !policy.side_agent
        && !policy.local_server
}

fn prepare_offer(
    state: OfferState,
    turn: &FinishedTurn,
    policy: &OfferPolicy,
) -> Result<BTreeSet<String>, OfferSkip> {
    if state.offered {
        return Err(OfferSkip::AlreadyOffered);
    }
    if state.asked >= MAX_ASKS {
        return Err(OfferSkip::AskLimitReached);
    }
    if !qualifies(turn, policy) {
        return Err(OfferSkip::NotQualified);
    }
    let Some(messages) = turn_messages(turn) else {
        return Err(OfferSkip::TurnStartDropped);
    };
    let names = called_tools(messages);
    if names.iter().any(|name| manages_or_delegates(name)) {
        return Err(OfferSkip::ManageOrDelegateCalled);
    }
    let used = toolsets_for_tools(&names);
    if used.iter().all(|toolset| is_bookkeeping(toolset)) {
        return Err(OfferSkip::BookkeepingOnly);
    }
    Ok(used)
}

/// Ask one text-only question about repeating this turn's task, and put any
/// yes on the turn-end card through the ordinary create path.
///
/// The turn's reply is rendered before the question is asked. An offer is
/// optional: whatever happens here, the caller must still return the reply.
pub fn offer<S, Q, C>(
    state: &mut OfferState,
    turn: &FinishedTurn,
    policy: &OfferPolicy,
    suggestions_path: &Path,
    existing_jobs: &[String],
    io: OfferEffector<S, Q, C>,
) -> OfferResult
where
    S: FnOnce(),
    Q: FnOnce(&OfferQuestion) -> AskOutcome,
    C: FnOnce(OfferArgs) -> Result<(), String>,
{
    let used = match prepare_offer(*state, turn, policy) {
        Ok(used) => used,
        Err(skip) => return OfferResult::Skipped(skip),
    };
    let key = task_key(&turn.user_request);
    let records = match load_suggestions(suggestions_path) {
        Ok(records) => records,
        Err(error) => {
            tracing::warn!("could not read routine offer history: {error}");
            return OfferResult::Skipped(OfferSkip::SuggestionsUnavailable);
        }
    };
    let (seen, declined) = declined_before(&records, &key);
    if seen {
        return OfferResult::Skipped(OfferSkip::AlreadyDecided);
    }
    (io.show_reply)();
    state.asked = state.asked.saturating_add(1);
    let asked = (io.ask)(&OfferQuestion::new(question(&declined, existing_jobs)));
    if asked.interrupt_requested || !asked.pending_steer.trim().is_empty() {
        return OfferResult::Stopped;
    }
    let Some(spec) = parse_answer(asked.answer.as_deref()) else {
        return OfferResult::NotWorthRepeating;
    };
    let args = OfferArgs::new(&key, spec, job_toolsets(&used));
    match (io.create)(args) {
        Ok(()) => {
            state.offered = true;
            OfferResult::Proposed
        }
        Err(error) => {
            let reason = sanitize_card_field(&truncate_chars(&error, MAX_LISTED_CHARS));
            tracing::info!("routine offer dropped: {reason}");
            OfferResult::Dropped(reason)
        }
    }
}

/// Where the answers to offers are kept under the active Hermes home, next to
/// the rest of this port's cron state.
#[must_use]
pub fn default_suggestions_path() -> PathBuf {
    let home = HermesHome::resolve(None, None)
        .map_or_else(|_| PathBuf::from("."), |home| home.root().to_path_buf());
    home.join("cron").join("suggestions.json")
}

fn validate_record(record: &SuggestionRecord) -> HermesResult<()> {
    let fields = [
        &record.id,
        &record.title,
        &record.description,
        &record.source,
        &record.dedup_key,
        &record.status,
        &record.created_at,
        &record.resolved_at,
    ];
    let oversized = fields
        .iter()
        .any(|field| field.chars().count() > MAX_RECORD_FIELD_CHARS);
    let unprintable = fields
        .iter()
        .any(|field| field.chars().any(char::is_control));
    if oversized || unprintable {
        return Err(HermesError::Validation(
            "suggestion record exceeds its bounds or holds control characters".to_owned(),
        ));
    }
    Ok(())
}

/// Load the local suggestions store. A missing file is an empty store; a file
/// that is a link, a special file, too large, or holds a malformed record is an
/// error, so a caller that cannot read an answer never assumes there is none.
pub fn load_suggestions(path: &Path) -> HermesResult<Vec<SuggestionRecord>> {
    let Some((file, metadata)) = open_regular_nofollow(path, "suggestions file", false)? else {
        return Ok(Vec::new());
    };
    if metadata.len() > MAX_SUGGESTIONS_BYTES {
        return Err(HermesError::Storage(
            "suggestions file exceeds the size limit".to_owned(),
        ));
    }
    let max_bytes = usize::try_from(MAX_SUGGESTIONS_BYTES).unwrap_or(usize::MAX);
    let mut bytes = Vec::new();
    file.take(MAX_SUGGESTIONS_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() > max_bytes {
        return Err(HermesError::Storage(
            "suggestions file exceeds the size limit".to_owned(),
        ));
    }
    let parsed: SuggestionsFile = serde_json::from_slice(&bytes)?;
    if parsed.suggestions.len() > MAX_SUGGESTIONS {
        return Err(HermesError::Storage(
            "suggestions file exceeds the record limit".to_owned(),
        ));
    }
    for record in &parsed.suggestions {
        validate_record(record)?;
    }
    Ok(parsed.suggestions)
}

fn check_no_symlink(path: &Path) -> HermesResult<()> {
    if let Ok(meta) = std::fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(HermesError::Security(format!(
            "refusing symlink suggestions file: {}",
            path.display()
        )));
    }
    Ok(())
}

/// Replace the store with `records` through a new `0600` file in the same
/// directory, written and synced before it is renamed into place.
fn write_suggestions_atomic(path: &Path, records: &[SuggestionRecord]) -> HermesResult<()> {
    use std::io::Write as _;

    check_no_symlink(path)?;
    let Some(file_name) = path.file_name().and_then(std::ffi::OsStr::to_str) else {
        return Err(HermesError::Validation(format!(
            "suggestions path has no file name: {}",
            path.display()
        )));
    };
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    ensure_private_dir(parent)?;
    let bytes = serde_json::to_vec(&SuggestionsSnapshot {
        suggestions: records,
    })?;
    if bytes.len() > usize::try_from(MAX_SUGGESTIONS_BYTES).unwrap_or(usize::MAX) {
        return Err(HermesError::Storage(
            "suggestions snapshot exceeds the size limit".to_owned(),
        ));
    }
    let temp_path = parent.join(format!("{file_name}.tmp-{}", Uuid::new_v4()));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temp_path)?;
    let mut guard = TempFileGuard::new(&temp_path);
    file.write_all(&bytes)?;
    file.sync_all()?;
    drop(file);
    check_no_symlink(path)?;
    std::fs::rename(&temp_path, path)?;
    guard.disarm();
    Ok(())
}

impl SuggestionRecord {
    fn answered(key: &str, answer: &RecordAnswer<'_>) -> Self {
        let now = OffsetDateTime::now_utc()
            .format(&time::format_description::well_known::Rfc3339)
            .unwrap_or_else(|_| "1970-01-01T00:00:00Z".to_owned());
        let status = if answer.accepted {
            STATUS_ACCEPTED
        } else {
            STATUS_DISMISSED
        };
        Self {
            id: truncate_chars(&Uuid::new_v4().simple().to_string(), MAX_ID_CHARS),
            title: truncate_chars(&sanitize_card_field(answer.title), MAX_RECORD_FIELD_CHARS),
            description: truncate_chars(
                &sanitize_card_field(answer.description),
                MAX_RECORD_FIELD_CHARS,
            ),
            source: sanitize_card_field(answer.source),
            job_spec: json!({}),
            dedup_key: key.to_owned(),
            status: status.to_owned(),
            created_at: now.clone(),
            resolved_at: now,
            extra: BTreeMap::new(),
        }
    }
}

/// Keep an offer that was shown and answered elsewhere (a card at the end of a
/// turn): it never waits in the pending list, and its key is spent like that of
/// any accepted or dismissed suggestion. A record with the same key is
/// replaced.
pub fn record_answer(path: &Path, answer: &RecordAnswer<'_>) -> HermesResult<()> {
    let key = answer.dedup_key.trim();
    if key.is_empty() {
        return Err(HermesError::Validation(
            "suggestion dedup_key must not be empty".to_owned(),
        ));
    }
    let _lock = SUGGESTIONS_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut records = load_suggestions(path)?;
    records.retain(|record| record.dedup_key != key);
    if records.len() >= MAX_SUGGESTIONS {
        return Err(HermesError::Storage(
            "suggestions file exceeds the record limit".to_owned(),
        ));
    }
    records.push(SuggestionRecord::answered(key, answer));
    write_suggestions_atomic(path, &records)
}

/// Whether `key` already has an answer, and the titles of the offers that were
/// turned down, the last [`MAX_LISTED`] in store order.
#[must_use]
pub fn declined_before(records: &[SuggestionRecord], key: &str) -> (bool, Vec<String>) {
    let mut seen = false;
    let mut declined = Vec::new();
    for record in records {
        if !is_routine_key(&record.dedup_key) {
            continue;
        }
        if record.dedup_key == key {
            seen = true;
        }
        if record.status == STATUS_DISMISSED {
            declined.push(record.title.clone());
        }
    }
    let first = declined.len().saturating_sub(MAX_LISTED);
    (seen, declined[first..].to_vec())
}

/// Keep the answer to an offer, so its task is not offered again.
///
/// Nothing is kept for a card nobody answered in time or that was never shown,
/// so that task can be offered again.
pub fn remember(path: &Path, offered: &OfferedAnswer) -> HermesResult<()> {
    let accepted = match offered.answer {
        OfferAnswer::Accepted => true,
        OfferAnswer::Declined => false,
        OfferAnswer::Unanswered | OfferAnswer::NotShown => return Ok(()),
    };
    record_answer(
        path,
        &RecordAnswer {
            title: &offered.title,
            description: &offered.description,
            source: SOURCE_USAGE,
            dedup_key: &offered.key,
            accepted,
        },
    )
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;

    const REPEAT: &str = concat!(
        r#"{"name": "Inbox digest", "schedule": "every weekday at 8am","#,
        r#" "prompt": "Read the inbox and list what needs a reply."}"#
    );
    const REQUEST: &str = "Go through ./inbox.txt and tell me what needs a reply.";

    fn temp_store() -> (tempfile::TempDir, PathBuf) {
        let directory = tempfile::tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let path = directory.path().join("suggestions.json");
        (directory, path)
    }

    fn finished_turn() -> FinishedTurn {
        FinishedTurn {
            platform: "cli".to_owned(),
            user_request: REQUEST.to_owned(),
            final_response: "Sam needs your sign-off.".to_owned(),
            completed: true,
            turn_start: Some(0),
            messages: vec![call("read_file", &json!({"path": "/tmp/inbox.txt"}))],
            ..FinishedTurn::default()
        }
    }

    fn turn_with(change: impl FnOnce(&mut FinishedTurn)) -> FinishedTurn {
        let mut turn = finished_turn();
        change(&mut turn);
        turn
    }

    fn offer_policy() -> OfferPolicy {
        OfferPolicy {
            enabled: true,
            cronjob_tool_available: true,
            ..OfferPolicy::default()
        }
    }

    fn policy_with(change: impl FnOnce(&mut OfferPolicy)) -> OfferPolicy {
        let mut policy = offer_policy();
        change(&mut policy);
        policy
    }

    fn call(name: &str, arguments: &Value) -> TurnMessage {
        TurnMessage {
            tool_calls: vec![TurnToolCall {
                name: name.to_owned(),
                arguments: arguments.clone(),
            }],
        }
    }

    fn names_of(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| (*name).to_owned()).collect()
    }

    fn repeat_answer() -> AskOutcome {
        AskOutcome {
            answer: Some(REPEAT.to_owned()),
            ..AskOutcome::default()
        }
    }

    fn offered(key: &str, answer: OfferAnswer) -> OfferedAnswer {
        OfferedAnswer {
            key: key.to_owned(),
            title: "Inbox digest".to_owned(),
            description: "Read the inbox and list what needs a reply.".to_owned(),
            answer,
        }
    }

    fn run_offer(
        state: &mut OfferState,
        turn: &FinishedTurn,
        policy: &OfferPolicy,
        store: &Path,
        asked: AskOutcome,
        created: Result<(), String>,
    ) -> (OfferResult, Vec<String>) {
        let calls: RefCell<Vec<String>> = RefCell::new(Vec::new());
        let result = offer(
            state,
            turn,
            policy,
            store,
            &[],
            OfferEffector {
                show_reply: || calls.borrow_mut().push("show".to_owned()),
                ask: |asked_question: &OfferQuestion| {
                    let starts_with_prompt = asked_question.prompt.starts_with(PROMPT);
                    calls.borrow_mut().push(format!("ask:{starts_with_prompt}"));
                    asked
                },
                create: |args: OfferArgs| {
                    calls.borrow_mut().push(format!("create:{}", args.name));
                    created
                },
            },
        );
        (result, calls.into_inner())
    }

    /// Run an offer that the model answers with a job and the create accepts.
    fn attempted_offer(
        turn: &FinishedTurn,
        policy: &OfferPolicy,
        store: &Path,
    ) -> (OfferResult, usize) {
        let mut state = OfferState::default();
        let (result, calls) = run_offer(&mut state, turn, policy, store, repeat_answer(), Ok(()));
        (result, calls.len())
    }

    fn filler_records(count: usize) -> Vec<SuggestionRecord> {
        (0..count)
            .map(|index| {
                let key = format!("{TASK}:{index:016x}");
                let answer = RecordAnswer {
                    title: "Offer",
                    description: "Does something",
                    source: SOURCE_USAGE,
                    dedup_key: &key,
                    accepted: false,
                };
                SuggestionRecord::answered(&key, &answer)
            })
            .collect()
    }

    #[test]
    fn task_key_ignores_spacing_case_and_punctuation() {
        let key = task_key(REQUEST);
        assert_eq!(
            key,
            task_key("GO THROUGH INBOX TXT AND TELL ME WHAT NEEDS A REPLY")
        );
        assert_ne!(key, task_key("Read the inbox"));
        assert!(key.starts_with("routine_offer:"), "{key}");
        assert_eq!(key.len(), "routine_offer:".len() + 16);
        assert_eq!(task_key("..."), task_key(""));
    }

    #[test]
    fn called_tools_reads_scripts_and_the_bridge_by_their_own_names() {
        let script = "from hermes_tools import read_file\nprint(read_file('inbox.txt'))";
        let messages = vec![
            call("execute_code", &json!({"code": script})),
            TurnMessage::default(),
            call(
                "tool_call",
                &json!({"name": "web_search", "arguments": {"query": "x"}}),
            ),
        ];
        assert_eq!(
            called_tools(&messages),
            names_of(&["execute_code", "read_file", "web_search"])
        );
    }

    #[test]
    fn called_tools_knows_this_port_s_own_names_and_bounds_what_it_reads() {
        let script = "read_file('inbox.txt'); write_file('out.txt'); print(1); rm_rf('x')";
        let bridged = json!({"calls": [
            {"name": "web_search", "arguments": {"query": "x"}},
            {"name": "search_files", "arguments": "not an object"},
            {"name": "cronjob"},
            {"name": 7},
        ]});
        let messages = vec![
            call("code_execution", &json!({"code": script})),
            call("tool_call", &bridged),
            call("tool_call", &json!("not an object")),
        ];
        let expected = [
            "code_execution",
            "read_file",
            "write_file",
            "web_search",
            "search_files",
            "cronjob",
        ];
        assert_eq!(called_tools(&messages), names_of(&expected));

        let calls = MAX_CODE_BYTES / "read_file(".len() + 1;
        let oversized = "read_file(".repeat(calls);
        let huge = vec![call("execute_code", &json!({"code": oversized}))];
        assert_eq!(called_tools(&huge), names_of(&["execute_code"]));
    }

    #[test]
    fn offered_job_keeps_the_toolsets_its_task_used_and_no_mcp_for_connections() {
        let script = "from hermes_tools import read_file\nprint(read_file('inbox.txt'))";
        let messages = [
            call("execute_code", &json!({"code": script})),
            call("tool_call", &json!({"name": "web_search", "arguments": {}})),
        ];
        let used = toolsets_for_tools(&called_tools(&messages));
        assert_eq!(
            used,
            BTreeSet::from_iter(names_of(&["code_execution", "file", "web"]))
        );
        let job = job_toolsets(&used).unwrap_or_else(|| panic!("a job using files needs toolsets"));
        assert_eq!(job, names_of(&["code_execution", "file", "no_mcp", "web"]));

        let connections = BTreeSet::from_iter(names_of(&["connections"]));
        assert_eq!(
            job_toolsets(&connections),
            Some(names_of(&["connections", "no_mcp", "web"]))
        );
    }

    #[test]
    fn a_job_gets_no_toolset_the_task_did_not_use() {
        assert_eq!(
            job_toolsets(&BTreeSet::from_iter(names_of(&["web", "search"]))),
            None
        );
        assert_eq!(
            job_toolsets(&BTreeSet::from_iter(names_of(&["memory", "todo"]))),
            None
        );
        assert_eq!(job_toolsets(&BTreeSet::new()), None);
        assert_eq!(
            job_toolsets(&BTreeSet::from_iter(names_of(&["file", "memory"]))),
            Some(names_of(&["file", "no_mcp", "web"]))
        );
        let server = toolsets_for_tools(&names_of(&["mcp__weather__lookup"]));
        assert_eq!(server, BTreeSet::from_iter(names_of(&["weather"])));
        assert_eq!(job_toolsets(&server), Some(names_of(&["weather", "web"])));
        assert_eq!(
            toolsets_for_tools(&names_of(&["connectors__gmail__SEND"])).len(),
            1
        );
        assert_eq!(toolsets_for_tools(&names_of(&["no_such_tool"])).len(), 0);
    }

    #[test]
    fn parse_answer_takes_one_object_whose_fields_are_strings() {
        let spec = parse_answer(Some(&format!("Sure. {REPEAT} That is all.")))
            .unwrap_or_else(|| panic!("expected a job spec"));
        assert_eq!(spec.name, "Inbox digest");
        assert_eq!(spec.schedule, "every weekday at 8am");
        assert_eq!(spec.prompt, "Read the inbox and list what needs a reply.");

        for answer in [
            "NONE",
            "",
            "{}",
            r#"{"name": "a", "schedule": "b"}"#,
            r#"{"name": " ", "schedule": "b", "prompt": "c"}"#,
            r#"{"name": 3, "schedule": "b", "prompt": "c"}"#,
            r#"{"name": "a", "schedule": "b", "prompt": "c", }"#,
            "}{",
        ] {
            assert_eq!(parse_answer(Some(answer)), None, "{answer:?}");
        }
        assert_eq!(parse_answer(None), None);
    }

    #[test]
    fn parse_answer_bounds_and_cleans_what_it_takes() {
        let named = parse_answer(Some(
            r#"{"name": "In\u001b[31mbox; digest", "schedule": "every\nweekday", "prompt": "p"}"#,
        ))
        .unwrap_or_else(|| panic!("expected a job spec"));
        assert_eq!(named.name, "Inbox, digest");
        assert_eq!(named.schedule, "every weekday");

        let long_name = "n".repeat(MAX_NAME_CHARS + 1);
        let too_long = format!(r#"{{"name": "{long_name}", "schedule": "b", "prompt": "c"}}"#);
        assert_eq!(parse_answer(Some(&too_long)), None);
        let oversized = " ".repeat(MAX_ANSWER_BYTES) + REPEAT;
        assert_eq!(parse_answer(Some(&oversized)), None);
    }

    #[test]
    fn question_ends_with_both_lists_or_says_none() {
        let bare = question(&[], &[]);
        assert!(
            bare.starts_with(PROMPT),
            "the question is the upstream prompt"
        );
        let tail = "Existing jobs: none\nDeclined offers: none";
        assert!(bare.ends_with(tail), "{bare}");
        assert_eq!(bare, format!("{PROMPT}\n{tail}"));
    }

    #[test]
    fn question_keeps_only_the_last_twenty_of_each_list() {
        let lines = (0..MAX_LISTED + 3)
            .map(|index| format!("Job {index} (daily)"))
            .collect::<Vec<_>>();
        let full = question(&lines, &lines);
        assert!(
            full.contains("Existing jobs: Job 3 (daily); Job 4 (daily)"),
            "{full}"
        );
        assert!(full.contains("Declined offers: Job 3 (daily)"), "{full}");
        assert!(!full.contains("Job 2 (daily)"), "{full}");
        assert!(full.contains("Job 22 (daily)"), "{full}");
    }

    #[test]
    fn only_a_finished_turn_a_person_typed_where_a_card_can_be_answered_qualifies() {
        assert!(qualifies(&finished_turn(), &offer_policy()));
        assert!(qualifies(
            &finished_turn(),
            &policy_with(|policy| policy.proactive = Some(true))
        ));

        for turn in [
            turn_with(|turn| turn.platform = "cron".to_owned()),
            turn_with(|turn| turn.completed = false),
            turn_with(|turn| turn.interrupted = true),
            turn_with(|turn| turn.failed = true),
            turn_with(|turn| turn.user_request = "  ".to_owned()),
            turn_with(|turn| turn.final_response = String::new()),
            turn_with(|turn| turn.interrupt_requested = true),
            turn_with(|turn| turn.pending_steer = "\n wait ".to_owned()),
        ] {
            assert!(!qualifies(&turn, &offer_policy()), "{turn:?}");
        }

        for policy in [
            policy_with(|policy| policy.enabled = false),
            policy_with(|policy| policy.cronjob_tool_available = false),
            policy_with(|policy| policy.proactive = Some(false)),
            policy_with(|policy| {
                policy.create_skip_reason = Some("unattended".to_owned());
            }),
            policy_with(|policy| policy.unattended = true),
            policy_with(|policy| policy.unwatched_local_turn = true),
            policy_with(|policy| policy.finite_turn = true),
            policy_with(|policy| policy.side_agent = true),
            policy_with(|policy| policy.local_server = true),
        ] {
            assert!(!qualifies(&finished_turn(), &policy), "{policy:?}");
        }
    }

    #[test]
    fn a_stop_during_the_turn_ends_it_so_nothing_it_proposed_is_shown() {
        assert!(!finished_turn().ended_interrupted());
        for turn in [
            turn_with(|turn| turn.interrupt_requested = true),
            turn_with(|turn| turn.interrupted = true),
            turn_with(|turn| turn.failed = true),
            turn_with(|turn| turn.completed = false),
        ] {
            assert!(turn.ended_interrupted());
        }
    }

    #[test]
    fn a_finished_task_worth_repeating_is_offered_once_with_the_tools_it_used() {
        let (_directory, store) = temp_store();
        let args_seen: RefCell<Option<OfferArgs>> = RefCell::new(None);
        let mut state = OfferState::default();
        let silent = r#"{"name": "Build", "schedule": "every 6h", "prompt": "[SILENT] for now."}"#;
        let result = offer(
            &mut state,
            &finished_turn(),
            &offer_policy(),
            &store,
            &[],
            OfferEffector {
                show_reply: || (),
                ask: |_question: &OfferQuestion| AskOutcome {
                    answer: Some(silent.to_owned()),
                    ..AskOutcome::default()
                },
                create: |args| {
                    *args_seen.borrow_mut() = Some(args);
                    Ok(())
                },
            },
        );
        assert_eq!(result, OfferResult::Proposed);
        assert_eq!(
            state,
            OfferState {
                asked: 1,
                offered: true
            }
        );
        let args = args_seen
            .into_inner()
            .unwrap_or_else(|| panic!("the create did not run"));
        assert_eq!(args.key, task_key(REQUEST));
        assert_eq!(args.name, "Build");
        let expected = Some(names_of(&["file", "no_mcp", "web"]));
        assert_eq!(args.enabled_toolsets, expected);
        assert!(args.continuity);
        let tool_args = args.tool_args();
        assert_eq!(tool_args.get("action"), Some(&json!("create")));
        assert_eq!(tool_args.get("continuity"), Some(&Value::Bool(true)));
        assert_eq!(tool_args.get("key"), None);

        let mut later = OfferState {
            asked: 1,
            offered: true,
        };
        let (result, calls) = run_offer(
            &mut later,
            &finished_turn(),
            &offer_policy(),
            &store,
            repeat_answer(),
            Ok(()),
        );
        assert_eq!(result, OfferResult::Skipped(OfferSkip::AlreadyOffered));
        assert_eq!(calls.len(), 0);
    }

    #[test]
    fn a_refused_create_drops_the_offer_and_it_may_be_asked_about_again() {
        let (_directory, store) = temp_store();
        let mut state = OfferState::default();
        let (result, calls) = run_offer(
            &mut state,
            &finished_turn(),
            &offer_policy(),
            &store,
            repeat_answer(),
            Err("scheduler refused\u{1b}[2J it".to_owned()),
        );
        assert_eq!(calls.len(), 3);
        assert_eq!(
            result,
            OfferResult::Dropped("scheduler refused it".to_owned())
        );
        assert_eq!(
            state,
            OfferState {
                asked: 1,
                offered: false
            }
        );
    }

    #[test]
    fn no_offer_for_one_off_work_or_where_nobody_wants_or_can_answer_one() {
        let (_directory, store) = temp_store();
        let mut state = OfferState::default();
        let (result, calls) = run_offer(
            &mut state,
            &finished_turn(),
            &offer_policy(),
            &store,
            AskOutcome::default(),
            Ok(()),
        );
        assert_eq!(result, OfferResult::NotWorthRepeating);
        assert_eq!(calls, names_of(&["show", "ask:true"]));

        let policies = [
            policy_with(|policy| policy.enabled = false),
            policy_with(|policy| policy.cronjob_tool_available = false),
            policy_with(|policy| policy.proactive = Some(false)),
            policy_with(|policy| {
                policy.create_skip_reason = Some("unattended".to_owned());
            }),
            policy_with(|policy| policy.unattended = true),
            policy_with(|policy| policy.side_agent = true),
            policy_with(|policy| policy.local_server = true),
        ];
        for policy in policies {
            let (result, asked) = attempted_offer(&finished_turn(), &policy, &store);
            assert_eq!(result, OfferResult::Skipped(OfferSkip::NotQualified));
            assert_eq!(asked, 0, "{policy:?}");
        }
        let scheduled = turn_with(|turn| turn.platform = "cron".to_owned());
        let (result, asked) = attempted_offer(&scheduled, &offer_policy(), &store);
        assert_eq!(result, OfferResult::Skipped(OfferSkip::NotQualified));
        assert_eq!(asked, 0);
    }

    #[test]
    fn a_long_session_is_asked_at_most_three_times() {
        let (_directory, store) = temp_store();
        let mut state = OfferState::default();
        for _ in 0..MAX_ASKS {
            let (result, calls) = run_offer(
                &mut state,
                &finished_turn(),
                &offer_policy(),
                &store,
                AskOutcome::default(),
                Ok(()),
            );
            assert_eq!(result, OfferResult::NotWorthRepeating);
            assert_eq!(calls.len(), 2);
        }
        assert_eq!(state.asked, MAX_ASKS);
        let (result, calls) = run_offer(
            &mut state,
            &finished_turn(),
            &offer_policy(),
            &store,
            repeat_answer(),
            Ok(()),
        );
        assert_eq!(result, OfferResult::Skipped(OfferSkip::AskLimitReached));
        assert_eq!(calls.len(), 0);
    }

    #[test]
    fn a_turn_that_already_dealt_with_jobs_or_answered_alone_is_not_offered() {
        let (_directory, store) = temp_store();
        let cases = [
            (
                turn_with(|turn| turn.messages = vec![call("cronjob", &json!({}))]),
                OfferSkip::ManageOrDelegateCalled,
            ),
            (
                turn_with(|turn| turn.messages = vec![call("delegate_task", &json!({}))]),
                OfferSkip::ManageOrDelegateCalled,
            ),
            (
                turn_with(|turn| turn.messages = vec![call("memory", &json!({}))]),
                OfferSkip::BookkeepingOnly,
            ),
            (
                turn_with(|turn| turn.messages = Vec::new()),
                OfferSkip::BookkeepingOnly,
            ),
            (
                turn_with(|turn| turn.turn_start = None),
                OfferSkip::TurnStartDropped,
            ),
            (
                turn_with(|turn| turn.turn_start = Some(50)),
                OfferSkip::TurnStartDropped,
            ),
        ];
        for (turn, expected) in cases {
            let (result, asked) = attempted_offer(&turn, &offer_policy(), &store);
            assert_eq!(result, OfferResult::Skipped(expected));
            assert_eq!(asked, 0);
        }
    }

    #[test]
    fn a_stop_or_waiting_message_ends_the_offer_with_no_card() {
        let (_directory, store) = temp_store();
        let stopped = AskOutcome {
            answer: Some(REPEAT.to_owned()),
            interrupt_requested: true,
            ..AskOutcome::default()
        };
        let mut state = OfferState::default();
        let (result, calls) = run_offer(
            &mut state,
            &finished_turn(),
            &offer_policy(),
            &store,
            stopped,
            Ok(()),
        );
        assert_eq!(result, OfferResult::Stopped);
        assert_eq!(calls, names_of(&["show", "ask:true"]));
        assert_eq!(
            state,
            OfferState {
                asked: 1,
                offered: false
            }
        );
        assert!(consume_stop_on_offer(&result, false));
        assert!(!consume_stop_on_offer(&result, true));
        assert!(!consume_stop_on_offer(&OfferResult::Proposed, false));

        let waiting = AskOutcome {
            answer: Some(REPEAT.to_owned()),
            pending_steer: " actually, wait ".to_owned(),
            ..AskOutcome::default()
        };
        let (result, calls) = run_offer(
            &mut state,
            &finished_turn(),
            &offer_policy(),
            &store,
            waiting,
            Ok(()),
        );
        assert_eq!(result, OfferResult::Stopped);
        assert_eq!(calls, names_of(&["show", "ask:true"]));
    }

    #[test]
    fn an_offer_already_answered_or_an_unreadable_store_asks_nothing() {
        let (directory, store) = temp_store();
        let key = task_key(REQUEST);
        remember(&store, &offered(&key, OfferAnswer::Declined))
            .unwrap_or_else(|error| panic!("remember: {error}"));
        let reworded = turn_with(|turn| turn.user_request = REQUEST.to_uppercase());
        let (result, asked) = attempted_offer(&reworded, &offer_policy(), &store);
        assert_eq!(result, OfferResult::Skipped(OfferSkip::AlreadyDecided));
        assert_eq!(asked, 0);

        let (result, asked) = attempted_offer(&finished_turn(), &offer_policy(), directory.path());
        assert_eq!(
            result,
            OfferResult::Skipped(OfferSkip::SuggestionsUnavailable)
        );
        assert_eq!(asked, 0);
    }

    #[test]
    fn an_answer_replaces_the_record_with_its_key_and_cleans_it() {
        let (_directory, store) = temp_store();
        let loaded = load_suggestions(&store).unwrap_or_else(|error| panic!("load: {error}"));
        assert_eq!(loaded.len(), 0);

        let key = task_key(REQUEST);
        remember(&store, &offered(&key, OfferAnswer::Accepted))
            .unwrap_or_else(|error| panic!("remember: {error}"));
        let unclean = OfferedAnswer {
            title: " In\u{1b}[31mbox; digest\n".to_owned(),
            description: "Read\u{202e} the inbox".to_owned(),
            ..offered(&key, OfferAnswer::Declined)
        };
        remember(&store, &unclean).unwrap_or_else(|error| panic!("remember: {error}"));
        let records = load_suggestions(&store).unwrap_or_else(|error| panic!("load: {error}"));
        assert_eq!(records.len(), 1);
        let record = records
            .first()
            .unwrap_or_else(|| panic!("expected one record"));
        assert_eq!(record.title, "Inbox, digest");
        assert_eq!(record.description, "Read the inbox");
        assert_eq!(record.status, STATUS_DISMISSED);
        assert_eq!(record.source, SOURCE_USAGE);
        assert_eq!(record.id.len(), MAX_ID_CHARS);
        assert_eq!(record.job_spec, json!({}));
        assert_eq!(record.created_at, record.resolved_at);
        let (seen, declined) = declined_before(&records, &key);
        assert!(seen);
        assert_eq!(declined, names_of(&["Inbox, digest"]));
        assert!(!declined_before(&records, "routine_offer:other").0);
    }

    #[test]
    fn nothing_is_kept_for_a_card_nobody_answered_or_never_showed() {
        let (_directory, store) = temp_store();
        let key = task_key(REQUEST);
        for answer in [OfferAnswer::Unanswered, OfferAnswer::NotShown] {
            remember(&store, &offered(&key, answer))
                .unwrap_or_else(|error| panic!("remember: {error}"));
        }
        assert!(!store.exists());
        remember(&store, &offered(&key, OfferAnswer::Accepted))
            .unwrap_or_else(|error| panic!("remember: {error}"));
        let records = load_suggestions(&store).unwrap_or_else(|error| panic!("load: {error}"));
        let status = records.first().map(|record| record.status.as_str());
        assert_eq!(status, Some(STATUS_ACCEPTED));
    }

    #[cfg(unix)]
    #[test]
    fn the_store_is_a_private_file_replaced_in_place_with_nothing_left_behind() {
        use std::os::unix::fs::PermissionsExt;

        let (directory, _unused) = temp_store();
        let path = directory.path().join("cron").join("suggestions.json");
        let key = task_key(REQUEST);
        remember(&path, &offered(&key, OfferAnswer::Declined))
            .unwrap_or_else(|error| panic!("remember: {error}"));
        remember(&path, &offered(&key, OfferAnswer::Accepted))
            .unwrap_or_else(|error| panic!("remember: {error}"));
        let mode = |file: &Path| -> u32 {
            std::fs::metadata(file)
                .unwrap_or_else(|error| panic!("metadata: {error}"))
                .permissions()
                .mode()
                & 0o777
        };
        assert_eq!(mode(&path), 0o600);
        let folder = path.parent().unwrap_or_else(|| panic!("expected a parent"));
        assert_eq!(mode(folder), 0o700);
        let left: Vec<String> = std::fs::read_dir(folder)
            .unwrap_or_else(|error| panic!("read_dir: {error}"))
            .map(|entry| {
                entry
                    .unwrap_or_else(|error| panic!("entry: {error}"))
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        assert_eq!(left, names_of(&["suggestions.json"]));
        let records = load_suggestions(&path).unwrap_or_else(|error| panic!("load: {error}"));
        assert_eq!(records.len(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_store_is_never_read_or_replaced() {
        let (directory, _unused) = temp_store();
        let real = directory.path().join("real.json");
        let untouched = json!({"suggestions": []}).to_string();
        std::fs::write(&real, &untouched).unwrap_or_else(|error| panic!("write: {error}"));
        let link = directory.path().join("suggestions.json");
        std::os::unix::fs::symlink(&real, &link).unwrap_or_else(|error| panic!("symlink: {error}"));
        assert!(load_suggestions(&link).is_err());
        let key = task_key(REQUEST);
        assert!(remember(&link, &offered(&key, OfferAnswer::Accepted)).is_err());
        let still_linked = std::fs::symlink_metadata(&link)
            .unwrap_or_else(|error| panic!("metadata: {error}"))
            .file_type()
            .is_symlink();
        assert!(still_linked);
        let written = std::fs::read_to_string(&real).unwrap_or_default();
        assert_eq!(written, untouched);
        let leftovers =
            std::fs::read_dir(directory.path()).map_or_default(std::iter::Iterator::count);
        assert_eq!(leftovers, 2);
    }

    #[test]
    fn a_store_at_its_limit_or_past_its_size_limit_is_refused() {
        let (directory, store) = temp_store();
        let full = filler_records(MAX_SUGGESTIONS);
        let encoded = serde_json::to_vec(&SuggestionsSnapshot { suggestions: &full })
            .unwrap_or_else(|error| panic!("encode: {error}"));
        std::fs::write(&store, encoded).unwrap_or_else(|error| panic!("write: {error}"));
        let loaded = load_suggestions(&store).unwrap_or_else(|error| panic!("load: {error}"));
        assert_eq!(loaded.len(), MAX_SUGGESTIONS);
        let key = task_key(REQUEST);
        assert!(remember(&store, &offered(&key, OfferAnswer::Accepted)).is_err());
        let kept = load_suggestions(&store).unwrap_or_else(|error| panic!("load: {error}"));
        assert_eq!(kept.len(), MAX_SUGGESTIONS);

        let oversized = directory.path().join("oversized.json");
        let size = 2 * 1024 * 1024 + 1;
        std::fs::write(&oversized, vec![b' '; size])
            .unwrap_or_else(|error| panic!("write: {error}"));
        assert!(load_suggestions(&oversized).is_err());

        let malformed = directory.path().join("malformed.json");
        std::fs::write(&malformed, "{").unwrap_or_else(|error| panic!("write: {error}"));
        assert!(load_suggestions(&malformed).is_err());
    }

    #[test]
    fn fields_another_writer_keeps_survive_a_rewrite() {
        let (_directory, store) = temp_store();
        let foreign = json!({"suggestions": [
            {
                "id": "abc",
                "title": "Catalog starter",
                "source": "catalog",
                "status": "pending",
                "extra_note": "kept"
            },
            {
                "id": "def",
                "title": "Old offer",
                "dedup_key": "routine_offer:old",
                "status": "dismissed"
            }
        ]});
        std::fs::write(&store, foreign.to_string())
            .unwrap_or_else(|error| panic!("write: {error}"));
        let key = task_key(REQUEST);
        remember(&store, &offered(&key, OfferAnswer::Accepted))
            .unwrap_or_else(|error| panic!("remember: {error}"));
        let records = load_suggestions(&store).unwrap_or_else(|error| panic!("load: {error}"));
        assert_eq!(records.len(), 3);
        let starter = records
            .first()
            .unwrap_or_else(|| panic!("expected the catalog record"));
        assert_eq!(starter.extra.get("extra_note"), Some(&json!("kept")));
        assert_eq!(starter.status, "pending");
        assert_eq!(starter.dedup_key, "");
        let reread =
            serde_json::to_value(&records).unwrap_or_else(|error| panic!("encode: {error}"));
        assert_eq!(reread[0]["extra_note"], json!("kept"));
        let (_, declined) = declined_before(&records, "routine_offer:new");
        assert_eq!(declined, names_of(&["Old offer"]));
    }

    #[test]
    fn an_answer_needs_a_key_and_a_writable_store() {
        let (directory, store) = temp_store();
        let blocked = directory.path().join("not-a-directory");
        std::fs::write(&blocked, "file").unwrap_or_else(|error| panic!("write: {error}"));
        let under_file = blocked.join("suggestions.json");
        let key = task_key(REQUEST);
        assert!(remember(&under_file, &offered(&key, OfferAnswer::Accepted)).is_err());

        let blank = RecordAnswer {
            title: "Inbox digest",
            description: "Read the inbox",
            source: SOURCE_USAGE,
            dedup_key: "   ",
            accepted: true,
        };
        assert!(record_answer(&store, &blank).is_err());
        assert!(!store.exists());
    }
}
