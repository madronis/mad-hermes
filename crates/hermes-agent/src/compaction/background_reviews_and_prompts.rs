//! Background review debt, session-routed goal judging, prompt encodings, and live-tip fences.
//!
//! These primitives keep post-turn work on the session that produced it. A foreground turn which
//! supersedes an automatic background review inherits its scope before the turn is released. Stop,
//! teardown, explicit reviews, and reviews which already reached a model never create that debt.
//! Goal judges resolve their route only when a judgment will run, and context-file decoding checks
//! UTF-32 before the overlapping UTF-32LE/UTF-16LE byte-order marks.

#![forbid(unsafe_code)]

use std::io;
use std::path::Path;

use hermes_security::Redactor;
use thiserror::Error;

/// Evidence required before a background skill review writes a durable rule.
pub const SKILL_REVIEW_EVIDENCE_PROMPT: &str = concat!(
    "A skill change needs evidence from THIS conversation, one of:\n",
    "1. The user corrected how you did something, or changed how they want it done. Even a mild or ",
    "implied correction counts: the version they accepted is the rule.\n",
    "2. Something failed or had to be looked up, and you then found what works: the exact command, ",
    "value, path or order that a fresh session would have to rediscover.\n",
    "3. A skill you loaded was wrong, incomplete or out of date.\n",
    "Most conversations have none of these, and changing nothing is then the right result. Work that ",
    "simply went well is not evidence. Leave out what a capable model would do anyway.\n\n",
    "Not evidence, never a rule: an instruction for this one item, a temporary failure, a claim that ",
    "a tool is broken, attempts that never worked, a one-time task with no next time, and what the user ",
    "has not decided.\n\n",
    "Keep exact commands, flags, field names, formats, codes and limits, but drop incident narration. ",
    "Read the governing skill first, replace outdated rules instead of leaving both, and prefer an ",
    "existing skill to creating a new one. When the user's word contradicts a file or page, the ",
    "user's value is the rule: write both values and which source to check, so a reader can tell an ",
    "unchanged file (use the correction) from an updated one (use the file). Never write a password, ",
    "token, key or login header into a skill, supporting file or script: take it from an environment ",
    "variable or an argument.\n\n",
    "Before changing an existing skill or supporting file, view that exact target during this review. ",
    "If a write is refused for that, view once and retry once. A locked skill refuses edits: put the ",
    "suggestion in the summary and do not copy it elsewhere. Never delete a skill here.\n\n",
);

/// Full prompt for the focused background skill review.
#[must_use]
pub fn skill_review_prompt() -> String {
    String::from(concat!(
        "Review the conversation above and decide whether the skill library should change. Skills are ",
        "the instructions future sessions load to do a kind of task the way this user wants it.\n\n",
    )) + SKILL_REVIEW_EVIDENCE_PROMPT
        + "If there is no evidence, say 'Nothing to save.' and stop. Otherwise make the change now and name the evidence in one line."
}

/// Exception a short chat's skill review carries for plain facts no skill would hold.
///
/// Not the combined prompt: that one names project conventions as memory, and smaller models then
/// stopped writing them into skills.
pub const SHORT_CHAT_MEMORY_EXCEPTION: &str = concat!(
    "One exception: a plain fact that is not about how work is done (who handles what, a name, a ",
    "price, an address, a time) and will still hold next time goes to memory with the memory tool, ",
    "as one short entry. Rules, limits, formats and conventions for doing work always go in a ",
    "skill, never in memory.\n\n",
);

/// The sentence [`short_chat_review_prompt`] inserts the exception in front of.
const EVIDENCE_VERDICT_LEAD: &str = "If there is no evidence, say";

/// The skill review of a chat memory's own review has not reached yet.
///
/// The skill-review instructions stay unchanged plus one way out for what no skill would hold: a
/// short chat that taught a plain fact can save it to memory. A custom skill prompt replaces the
/// whole review, so it is returned unchanged instead: the exception is written for the shipped
/// instructions and must not be spliced into wording that no longer expects it.
#[must_use]
pub fn short_chat_review_prompt(custom_skill_prompt: Option<&str>) -> String {
    if let Some(custom) = custom_skill_prompt
        .map(str::trim)
        .filter(|prompt| !prompt.is_empty())
    {
        return custom.to_owned();
    }
    skill_review_prompt().replace(
        EVIDENCE_VERDICT_LEAD,
        &format!("{SHORT_CHAT_MEMORY_EXCEPTION}{EVIDENCE_VERDICT_LEAD}"),
    )
}

/// Asked before a review triggered only by a user follow-up without tool evidence.
pub const REVIEW_PREASK_PROMPT: &str = concat!(
    "Below are the messages a user sent to an assistant in one chat, in order. Did the user tell it anything worth ",
    "keeping for FUTURE chats: a correction of how something is done, a rule or lasting preference, a fact that is ",
    "missing or wrong in the files, a changed value, a way of working?\n",
    "Not worth keeping: thanks, questions, ordinary requests, choices that belong to this one item only ",
    "(\"make this one shorter\", \"leave X off this one\").\n",
    "If in doubt, answer yes. Answer with one word: yes or no.\n\n",
);

/// Completion-token budget for the pre-question, including any hidden reasoning.
pub const REVIEW_PREASK_MAX_TOKENS: u32 = 600;

const QUESTION_MESSAGES: usize = 20;
const QUESTION_CHARS: usize = 1_500;
const DENIED_BECAUSE: &str = "Reason given by the user";

/// Limits which make a separate review question unsafe to send.
///
/// The full review already carries these controls, but the lightweight
/// question does not. In that case the caller must run the review without
/// asking, rather than silently dropping the user's provider policy.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ReviewRequestLimits {
    /// Request-specific overrides which the question cannot faithfully forward.
    pub request_overrides: bool,
    /// Provider routing or data-use preferences which the question cannot forward.
    pub provider_preferences: bool,
    /// The question uses the exact provider route the review would use, with no fallback.
    pub same_provider_route: bool,
    /// The provider endpoint is known rather than resolved through another route.
    pub endpoint_known: bool,
}

impl ReviewRequestLimits {
    /// Whether the question may be sent without weakening these limits.
    #[must_use]
    pub const fn permits_question(self) -> bool {
        !self.request_overrides
            && !self.provider_preferences
            && self.same_provider_route
            && self.endpoint_known
    }
}

/// Build the user-only prompt for a background review pre-question.
#[must_use]
pub fn review_preask_prompt(user_lines: &str) -> String {
    format!("{REVIEW_PREASK_PROMPT}{user_lines}")
}

/// Whether a model answer is an unqualified plain `no`.
///
/// Punctuation and case are immaterial. Answers such as `nothing`, `not sure`,
/// and `probably not` deliberately do not skip the full review.
#[must_use]
pub fn plain_no_answer(answer: &str) -> bool {
    answer
        .trim_matches(|character: char| !character.is_alphanumeric() && character != '_')
        .eq_ignore_ascii_case("no")
}

/// Return everything the person wrote, one `- ` entry per real user message.
///
/// An empty string means the question would not see all user input. Compacted
/// history, clarification answers carried by tools, refusal reasons, media,
/// long pastes, and more than twenty user rows therefore fail closed to the
/// ordinary full review. Skill bodies are stripped so only their invocation's
/// user-supplied remainder is considered.
#[must_use]
pub fn review_user_lines(messages: &[serde_json::Value]) -> String {
    let rows = messages
        .iter()
        .filter(|message| crate::skill_review_counter::user_wrote(message))
        .collect::<Vec<_>>();
    if rows.is_empty()
        || rows.len() > QUESTION_MESSAGES
        || messages.iter().any(|message| {
            crate::compaction::classify_row(message) == crate::compaction::RowKind::ContextSummary
                || has_clarify_call(message)
                || (message.get("role").and_then(serde_json::Value::as_str) == Some("tool")
                    && message.get("content").is_some_and(|content| match content {
                        serde_json::Value::String(text) => text.contains(DENIED_BECAUSE),
                        other => other.to_string().contains(DENIED_BECAUSE),
                    }))
        })
        || rows.iter().any(|message| has_non_text_part(message))
    {
        return String::new();
    }
    let texts = rows
        .into_iter()
        .map(|message| {
            let text = review_question_text(message.get("content"));
            strip_skill_body(hermes_core::strip_leading_timestamp_prefixes(&text))
        })
        .collect::<Vec<_>>();
    if texts
        .iter()
        .any(|text| text.chars().count() > QUESTION_CHARS)
    {
        return String::new();
    }
    texts
        .iter()
        .filter(|text| !text.is_empty())
        .map(|text| format!("- {text}"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn has_clarify_call(message: &serde_json::Value) -> bool {
    message
        .get("tool_calls")
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
        .any(|call| {
            let function = call.get("function").unwrap_or(call);
            function
                .get("name")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|name| {
                    name.strip_prefix("mcp.hermes-tools.").unwrap_or(name) == "clarify"
                })
        })
}

fn has_non_text_part(message: &serde_json::Value) -> bool {
    let has_top_level_media =
        ["images", "videos", "audio"]
            .iter()
            .any(|field| match message.get(*field) {
                None | Some(serde_json::Value::Null) => false,
                Some(serde_json::Value::Array(media)) => !media.is_empty(),
                Some(_) => true,
            });
    has_top_level_media
        || message
            .get("content")
            .and_then(serde_json::Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(serde_json::Value::as_object)
            .any(|part| {
                part.get("type").and_then(serde_json::Value::as_str) != Some("text")
                    && part.get("type").and_then(serde_json::Value::as_str) != Some("input_text")
            })
}

fn review_question_text(content: Option<&serde_json::Value>) -> String {
    match content {
        Some(serde_json::Value::String(text)) => text.clone(),
        Some(serde_json::Value::Array(parts)) => parts
            .iter()
            .filter_map(serde_json::Value::as_object)
            .filter_map(|part| {
                part.get("text")
                    .or_else(|| part.get("content"))
                    .and_then(serde_json::Value::as_str)
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn strip_skill_body(text: &str) -> String {
    let Some((before_block, after_block)) = text.rsplit_once("</skill_context>") else {
        return text.to_owned();
    };
    let user_prompt = after_block.trim_start();
    let Some((before, _)) = before_block.rsplit_once("<skill_context") else {
        return user_prompt.to_owned();
    };
    let before = before.trim_end();
    match (before.is_empty(), user_prompt.is_empty()) {
        (true, _) => user_prompt.to_owned(),
        (false, true) => before.to_owned(),
        (false, false) => format!("{before}\n{user_prompt}"),
    }
}

/// Memory section of a combined review: what belongs in memory.
///
/// The routing states the split a combined review enforces: durable facts a
/// person or the world decided go to memory, and conventions for doing work go
/// to the skill that owns the task.
pub const MEMORY_REVIEW_ROUTING: &str = "store durable user facts that will still hold next \
time (who handles what, a name, a price, an address, a preference the user stated). Rules, \
limits, formats, and conventions for doing work always go in a skill, never in memory.";

/// Full prompt for a combined memory and skill review.
#[must_use]
pub fn combined_review_prompt(memory_routing: &str) -> String {
    String::from(concat!(
        "Review the conversation above and decide whether memory or the skill library should change.\n\n",
        "**Memory**: ",
    )) + memory_routing
        + "\n**Skills**: a preference about how a kind of task is done goes in the skill for that task, or in USER.md when no single skill owns it. Never both.\n\n"
        + SKILL_REVIEW_EVIDENCE_PROMPT
        + "If there is no evidence for either, say 'Nothing to save.' and stop. Otherwise make the change now and name the evidence in one line."
}

/// Redact an evidence summary before persistence or presentation to a review model.
///
/// Explicit credentials are removed before the general secret-hygiene pass because a profile can
/// contain arbitrary opaque tokens which have no recognizable prefix. Neither input credential is
/// copied into the returned summary or into a log.
#[must_use]
pub fn redact_review_evidence(text: &str, credentials: &[&str]) -> String {
    let mut scrubbed = text.to_owned();
    for credential in credentials
        .iter()
        .map(|credential| credential.trim())
        .filter(|credential| !credential.is_empty())
    {
        scrubbed = scrubbed.replace(credential, "[REDACTED]");
    }
    Redactor::redact_text(&scrubbed, None)
}

/// Memory and skill review work requested after a turn.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ReviewScope {
    /// Review durable memory.
    pub memory: bool,
    /// Review reusable skills.
    pub skills: bool,
}

impl ReviewScope {
    /// A review covering both memory and skills.
    pub const ALL: Self = Self {
        memory: true,
        skills: true,
    };

    /// Return the union of two requested review scopes.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self {
            memory: self.memory || other.memory,
            skills: self.skills || other.skills,
        }
    }

    /// Whether no review work is requested.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        !self.memory && !self.skills
    }
}

/// Why a running background review was cancelled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReviewCancellation {
    /// A newer foreground turn takes priority and will replay a superset of the snapshot.
    SupersededByLiveTurn,
    /// The user explicitly stopped the session.
    Stop,
    /// The owning session is closing.
    Teardown,
}

/// Why an automatic review could not be started.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum ReviewStartRefusal {
    /// The requested scope was empty.
    #[error("an automatic review needs memory or skill scope")]
    EmptyScope,
    /// Another background review is still active.
    #[error("background review {0} is still active")]
    AlreadyRunning(u64),
    /// In-place transcript rewind must not start a fork over the rows being rewound.
    #[error("background reviews are suspended during in-place rewind")]
    InPlaceRewind,
}

/// Boundary facts published when a review finishes its provider-capable request phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReviewCompletion {
    /// The superseding foreground turn may proceed; any debt is already visible in the slot.
    pub release_live_turn: bool,
    /// A managed-local idle queue should requeue this cancelled run.
    pub requeue_on_idle_queue: bool,
}

#[derive(Debug)]
struct RunningReview {
    id: u64,
    owed_scope: Option<ReviewScope>,
    managed_idle_queue: bool,
    cancellation: Option<ReviewCancellation>,
    model_replies: u64,
}

/// Agent-owned background review slot and debt ledger.
///
/// The owed scope is a direct field rather than dynamically discovered state. Debt is paid only by
/// [`start_automatic`](Self::start_automatic), after that method has accepted a real run. A turn
/// which ends without a reply therefore leaves the debt for its successor.
#[derive(Debug, Default)]
pub struct BackgroundReviewLifecycle {
    owed: ReviewScope,
    running: Option<RunningReview>,
    next_id: u64,
    in_place_rewind: bool,
}

impl BackgroundReviewLifecycle {
    /// Read the currently owed scope directly from this agent's own slot.
    #[must_use]
    pub const fn owed_scope(&self) -> ReviewScope {
        self.owed
    }

    /// Expand a turn's requested review with work owed by a superseded review.
    #[must_use]
    pub const fn turn_end_scope(&self, requested: ReviewScope) -> ReviewScope {
        requested.union(self.owed)
    }

    /// Enter or leave the in-place rewind boundary without touching review state.
    pub fn set_in_place_rewind(&mut self, active: bool) {
        self.in_place_rewind = active;
    }

    /// Admit an automatic review and pay any owed scope only now that a run exists.
    ///
    /// Non-managed reviews carry the scope on the run so cancellation can record it before the
    /// foreground turn is released. Managed-local idle reviews instead retain their queue entry.
    pub fn start_automatic(
        &mut self,
        scope: ReviewScope,
        managed_idle_queue: bool,
    ) -> Result<u64, ReviewStartRefusal> {
        if scope.is_empty() {
            return Err(ReviewStartRefusal::EmptyScope);
        }
        if self.in_place_rewind {
            return Err(ReviewStartRefusal::InPlaceRewind);
        }
        if let Some(running) = &self.running {
            return Err(ReviewStartRefusal::AlreadyRunning(running.id));
        }
        let effective_scope = scope.union(self.owed);
        let id = self.allocate_id();
        self.running = Some(RunningReview {
            id,
            owed_scope: (!managed_idle_queue).then_some(effective_scope),
            managed_idle_queue,
            cancellation: None,
            model_replies: 0,
        });
        self.owed = ReviewScope::default();
        Ok(id)
    }

    /// Admit a focused or explicitly requested review without creating or paying automatic debt.
    pub fn start_explicit(&mut self) -> Result<u64, ReviewStartRefusal> {
        if self.in_place_rewind {
            return Err(ReviewStartRefusal::InPlaceRewind);
        }
        if let Some(running) = &self.running {
            return Err(ReviewStartRefusal::AlreadyRunning(running.id));
        }
        let id = self.allocate_id();
        self.running = Some(RunningReview {
            id,
            owed_scope: None,
            managed_idle_queue: false,
            cancellation: None,
            model_replies: 0,
        });
        Ok(id)
    }

    fn allocate_id(&mut self) -> u64 {
        self.next_id = self.next_id.wrapping_add(1);
        if self.next_id == 0 {
            self.next_id = 1;
        }
        self.next_id
    }

    /// Cancel a running review. Stop and teardown are terminal, never review debt.
    pub fn cancel(&mut self, id: u64, reason: ReviewCancellation) -> bool {
        let Some(running) = &mut self.running else {
            return false;
        };
        if running.id != id {
            return false;
        }
        running.cancellation = Some(match (running.cancellation, reason) {
            (Some(ReviewCancellation::Stop), _) => ReviewCancellation::Stop,
            (Some(ReviewCancellation::Teardown), ReviewCancellation::SupersededByLiveTurn) => {
                ReviewCancellation::Teardown
            }
            (_, reason) => reason,
        });
        true
    }

    /// Record a provider reply. A cut-off review after this point may already have written.
    pub fn record_model_reply(&mut self, id: u64) -> bool {
        let Some(running) = &mut self.running else {
            return false;
        };
        if running.id != id {
            return false;
        }
        running.model_replies = running.model_replies.saturating_add(1);
        running.owed_scope = None;
        true
    }

    /// Finish the request phase, recording owed work before releasing the live turn.
    ///
    /// Client cleanup may happen after this method returns: the debt is already visible, closing
    /// the race where the final quick user turn ends before worker teardown has completed.
    pub fn finish_request(&mut self, id: u64) -> Option<ReviewCompletion> {
        if self.running.as_ref().is_none_or(|running| running.id != id) {
            return None;
        }
        let running = self.running.take()?;
        let superseded = running.cancellation == Some(ReviewCancellation::SupersededByLiveTurn);
        if superseded
            && running.model_replies == 0
            && let Some(scope) = running.owed_scope
        {
            self.owed = self.owed.union(scope);
        }
        Some(ReviewCompletion {
            release_live_turn: superseded,
            requeue_on_idle_queue: superseded
                && running.managed_idle_queue
                && running.model_replies == 0,
        })
    }
}

/// A session's currently selected main-model route.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionRoute {
    /// Provider selected by the active session.
    pub provider: String,
    /// Model selected by the active session.
    pub model: String,
}

impl SessionRoute {
    /// Construct an opaque route identity. Credentials and URLs deliberately do not enter it.
    #[must_use]
    pub fn new(provider: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            provider: provider.into(),
            model: model.into(),
        }
    }
}

/// One operation which might invoke the goal judge.
#[derive(Debug, Clone, Copy)]
pub enum GoalJudgeCall<'a> {
    /// Post-turn goal evaluation, gated by the manager's own predicate.
    EvaluateAfterTurn {
        /// Whether the active goal actually judges after this turn.
        judges_after_turn: bool,
    },
    /// Loop completion, judged only for a non-empty response and an `--until` condition.
    CompleteTick {
        /// Optional completion condition.
        until: Option<&'a str>,
        /// Latest model response.
        last_response: &'a str,
    },
    /// A kanban goal-loop judgment, which always judges when reached.
    Kanban,
}

impl GoalJudgeCall<'_> {
    /// Whether this call can reach the model judge.
    #[must_use]
    pub fn runs_judgment(self) -> bool {
        match self {
            Self::EvaluateAfterTurn { judges_after_turn } => judges_after_turn,
            Self::CompleteTick {
                until,
                last_response,
            } => {
                until.is_some_and(|condition| !condition.trim().is_empty())
                    && !last_response.trim().is_empty()
            }
            Self::Kanban => true,
        }
    }
}

/// Session-route resolution outcome which affects judging differently.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GoalRouteError {
    /// No route can be recovered; automatic judging uses empty configured defaults.
    #[error("session runtime is unavailable")]
    Unavailable,
    /// Session authority forbids recovering launch credentials; do not run the judge.
    #[error("session runtime refused: {reason}")]
    AuthorityRefused {
        /// Stable, credential-free authority reason.
        reason: String,
    },
}

/// Scoped runtime visible to exactly one judgment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GoalJudgeRuntime {
    /// A pinned auxiliary judge, independent of the main session route.
    Pinned {
        /// Configured auxiliary provider.
        provider: String,
    },
    /// An automatic judge using the session route, or empty configured defaults as a fallback.
    Automatic {
        /// Freshly resolved session route, never a route inherited from another session.
        route: Option<SessionRoute>,
    },
}

/// Run a judgment with freshly resolved session routing, or skip it without resolving a route.
///
/// The `resolve` callback is invoked immediately before each actual judgment. This models the RAII
/// scope used by provider-backed callers without storing process-global route state: the route is
/// passed only to `judge`, and no caller runtime is mutated or leaked into a later judgment.
pub fn run_goal_judgment<T, Resolve, Judge>(
    auxiliary_provider: &str,
    call: GoalJudgeCall<'_>,
    resolve: Resolve,
    judge: Judge,
) -> Result<Option<T>, GoalRouteError>
where
    Resolve: FnOnce() -> Result<SessionRoute, GoalRouteError>,
    Judge: FnOnce(GoalJudgeRuntime) -> T,
{
    if !call.runs_judgment() {
        return Ok(None);
    }
    let runtime = if auxiliary_provider.trim().eq_ignore_ascii_case("auto") {
        let route = match resolve() {
            Ok(route) => Some(route),
            Err(GoalRouteError::Unavailable) => None,
            Err(refused @ GoalRouteError::AuthorityRefused { .. }) => return Err(refused),
        };
        GoalJudgeRuntime::Automatic { route }
    } else {
        GoalJudgeRuntime::Pinned {
            provider: auxiliary_provider.to_owned(),
        }
    };
    Ok(Some(judge(runtime)))
}

/// Why a context file cannot be decoded as supported prompt text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum ContextFileDecodeError {
    /// The input has no supported BOM and is not valid UTF-8.
    #[error("context file is not valid UTF-8")]
    InvalidUtf8,
    /// A UTF-16 BOM is present but the remaining stream is malformed.
    #[error("context file is not valid UTF-16")]
    InvalidUtf16,
}

/// Decode a context file, returning `None` for explicitly unsupported UTF-32 BOM input.
///
/// UTF-16LE and UTF-16BE require their BOM. UTF-32LE is checked before UTF-16LE because their BOMs
/// share the leading `FF FE` bytes. Newlines are normalized like `Path::read_to_string` callers
/// expect, and a UTF-8 BOM is removed.
pub fn decode_context_file(bytes: &[u8]) -> Result<Option<String>, ContextFileDecodeError> {
    const UTF32_LE: &[u8] = b"\xff\xfe\x00\x00";
    const UTF32_BE: &[u8] = b"\x00\x00\xfe\xff";
    const UTF16_LE: &[u8] = b"\xff\xfe";
    const UTF16_BE: &[u8] = b"\xfe\xff";
    const UTF8: &[u8] = b"\xef\xbb\xbf";

    if bytes.starts_with(UTF32_LE) || bytes.starts_with(UTF32_BE) {
        return Ok(None);
    }
    let text = if let Some(body) = bytes.strip_prefix(UTF16_LE) {
        decode_utf16(body, u16::from_le_bytes)?
    } else if let Some(body) = bytes.strip_prefix(UTF16_BE) {
        decode_utf16(body, u16::from_be_bytes)?
    } else {
        let body = bytes.strip_prefix(UTF8).unwrap_or(bytes);
        std::str::from_utf8(body)
            .map_err(|_| ContextFileDecodeError::InvalidUtf8)?
            .to_owned()
    };
    Ok(Some(normalize_newlines(&text)))
}

fn decode_utf16(
    body: &[u8],
    decode_unit: fn([u8; 2]) -> u16,
) -> Result<String, ContextFileDecodeError> {
    if !body.len().is_multiple_of(2) {
        return Err(ContextFileDecodeError::InvalidUtf16);
    }
    let units: Vec<u16> = body
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(decode_unit)
        .collect();
    String::from_utf16(&units).map_err(|_| ContextFileDecodeError::InvalidUtf16)
}

fn normalize_newlines(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

/// Read and decode one `AGENTS.md`, `SOUL.md`, or equivalent context file.
///
/// UTF-32 returns `Ok(None)` so callers can skip it without injecting NUL-filled text. Malformed
/// input is reported as `InvalidData`; filesystem failures retain their original I/O kind.
pub fn read_context_file(path: &Path) -> io::Result<Option<String>> {
    let bytes = std::fs::read(path)?;
    decode_context_file(&bytes).map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
}

/// Revision and generation checked together by one session-runtime mutation.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeMutationFence {
    /// Runtime revision expected by the mutation.
    pub revision: u64,
    /// Runtime generation expected by the mutation.
    pub generation: u64,
}

/// Session fields needed by compact, full, and pinned-backfill list projections.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionListRow {
    /// Canonical live session id exposed by the listing.
    pub id: String,
    /// Optional display title.
    pub title: Option<String>,
    /// Transcript revision for conversation mutation fences.
    pub transcript_revision: u64,
    /// Runtime revision belonging to `id`.
    pub runtime_revision: u64,
    /// Runtime generation belonging to `id`.
    pub runtime_generation: u64,
}

impl SessionListRow {
    /// Construct one listed row without runtime lineage projection.
    #[must_use]
    pub fn new(id: impl Into<String>, revision: u64, generation: u64) -> Self {
        Self {
            id: id.into(),
            title: None,
            transcript_revision: 0,
            runtime_revision: revision,
            runtime_generation: generation,
        }
    }

    /// The runtime fence this exact listed row supplies to a mutation.
    #[must_use]
    pub const fn mutation_fence(&self) -> RuntimeMutationFence {
        RuntimeMutationFence {
            revision: self.runtime_revision,
            generation: self.runtime_generation,
        }
    }
}

/// Project a compressed root's list presentation onto its live continuation tip.
///
/// Every list mode uses this one function. In particular, the id, transcript revision, runtime
/// revision, and runtime generation always come from the same tip row; root counters can never be
/// paired with a continuation id.
#[must_use]
pub fn project_compression_tip(
    root: &SessionListRow,
    tip: Option<&SessionListRow>,
) -> SessionListRow {
    let Some(tip) = tip else {
        return root.clone();
    };
    SessionListRow {
        id: tip.id.clone(),
        title: tip.title.clone().or_else(|| root.title.clone()),
        transcript_revision: tip.transcript_revision,
        runtime_revision: tip.runtime_revision,
        runtime_generation: tip.runtime_generation,
    }
}

/// One compressed lineage included through pinned backfill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionLineage {
    /// Compressed root which supplied non-live presentation fields.
    pub root: SessionListRow,
    /// Current live continuation, or `None` when the root itself is live.
    pub live_tip: Option<SessionListRow>,
}

/// Project ordinary rows and pinned lineage backfill through the same fence-safe path.
#[must_use]
pub fn project_session_page(
    rows: &[SessionListRow],
    pinned_backfill: &[SessionLineage],
) -> Vec<SessionListRow> {
    rows.iter()
        .cloned()
        .chain(
            pinned_backfill
                .iter()
                .map(|lineage| project_compression_tip(&lineage.root, lineage.live_tip.as_ref())),
        )
        .collect()
}

/// Whether a mutation fence read from `listed` is current for the store's `actual` row.
#[must_use]
pub fn listed_fence_is_current(
    listed: &SessionListRow,
    actual: &SessionListRow,
    fence: RuntimeMutationFence,
) -> bool {
    listed.id == actual.id
        && fence.revision == actual.runtime_revision
        && fence.generation == actual.runtime_generation
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn review_prompts_require_evidence_and_review_summaries_never_keep_credentials() {
        let focused = skill_review_prompt();
        let combined = combined_review_prompt("store durable user facts.");
        for prompt in [&focused, &combined] {
            assert!(prompt.contains("A skill change needs evidence from THIS conversation"));
            assert!(prompt.contains("Never write a password, token, key or login header"));
            assert!(prompt.contains("Nothing to save."));
        }
        assert!(combined.contains("store durable user facts."));
        // A saved correction names the source it contradicts, so a later reader can tell an
        // unchanged file (use the correction) from an updated one (use the file).
        assert!(focused.contains("write both values and which source to check"));

        let short_chat = short_chat_review_prompt(None);
        assert!(short_chat.contains(&format!(
            "{SHORT_CHAT_MEMORY_EXCEPTION}{EVIDENCE_VERDICT_LEAD}"
        )));
        assert!(short_chat.starts_with("Review the conversation above"));
        // A custom skill prompt replaces the whole review: the exception is never spliced in.
        let custom = "Review the chat with the house style.";
        assert_eq!(short_chat_review_prompt(Some(custom)), custom);
        assert_eq!(short_chat_review_prompt(Some("  ")), short_chat);

        let opaque = "account-token-no-standard-prefix";
        let summary = redact_review_evidence(
            &format!(
                "Use the retry flag; do not store Bearer {opaque} or api_key=sk-example-1234567890."
            ),
            &[opaque],
        );
        assert!(!summary.contains(opaque));
        assert!(!summary.contains("sk-example-1234567890"));
        assert!(summary.contains("retry flag"));
    }

    #[test]
    fn only_a_plain_no_skips_the_skill_review() {
        for answer in ["no", "No.", " NO! ", "\nno\n"] {
            assert!(plain_no_answer(answer), "{answer:?}");
        }
        for answer in [
            "",
            "yes",
            "nothing",
            "not sure",
            "probably not",
            "no, but maybe",
        ] {
            assert!(!plain_no_answer(answer), "{answer:?}");
        }
        let prompt = review_preask_prompt("- write it\n- thanks");
        assert!(prompt.ends_with("\n\n- write it\n- thanks"));
        assert!(prompt.contains("If in doubt, answer yes"));
    }

    #[test]
    fn the_prequestion_sees_every_real_user_message_or_is_not_sent() {
        let chat = vec![
            serde_json::json!({"role": "user", "content": "write it"}),
            serde_json::json!({"role": "assistant", "content": "private working details"}),
            serde_json::json!({"role": "user", "content": "thanks"}),
        ];
        assert_eq!(review_user_lines(&chat), "- write it\n- thanks");
        let mut timestamped = chat.clone();
        timestamped[0]["content"] = serde_json::json!("[Tue 2026-12-29 14:00:00 PST] write it");
        assert_eq!(review_user_lines(&timestamped), "- write it\n- thanks");
        let skilled = vec![serde_json::json!({
            "role": "user",
            "content": "<skill_context name=\"deploy\">\nlong skill body\n</skill_context>\n\nalways skip the header"
        })];
        assert_eq!(review_user_lines(&skilled), "- always skip the header");
        for framed in [
            "<skill_context>\r\nbody\r\n</skill_context>\r\n\r\nwindows framing",
            "<skill_context>\nbody\n</skill_context> \t\n  spaced framing",
            "<skill_context>\nbody\n</skill_context>immediate framing",
        ] {
            let rows = vec![serde_json::json!({"role": "user", "content": framed})];
            assert_eq!(
                review_user_lines(&rows),
                format!(
                    "- {}",
                    framed
                        .rsplit_once("</skill_context>")
                        .unwrap()
                        .1
                        .trim_start()
                )
            );
        }

        let hidden = vec![
            vec![
                serde_json::json!({"role": "assistant", "tool_calls": [{
                    "function": {"name": "clarify", "arguments": "{}"}
                }]}),
                chat[0].clone(),
            ],
            vec![
                serde_json::json!({"role": "tool", "content": "Denied. Reason given by the user: later."}),
                chat[0].clone(),
            ],
            vec![serde_json::json!({"role": "user", "content": "x".repeat(QUESTION_CHARS + 1)})],
            vec![serde_json::json!({"role": "user", "content": [
                {"type": "text", "text": "see"},
                {"type": "image_url", "image_url": {"url": "fixture"}}
            ]})],
            vec![
                serde_json::json!({"role": "user", "content": "old", "_compressed_summary": true}),
            ],
            (0..=QUESTION_MESSAGES)
                .map(
                    |index| serde_json::json!({"role": "user", "content": format!("next {index}")}),
                )
                .collect(),
        ];
        for rows in hidden {
            assert_eq!(review_user_lines(&rows), "");
        }
    }

    #[test]
    fn top_level_message_media_and_skill_prefixes_are_handled_fail_closed() {
        use hermes_core::{AudioInput, ImageInput, Message, VideoInput};

        for field in ["images", "videos", "audio"] {
            let mut message = Message::user("review this");
            match field {
                "images" => message.images.push(ImageInput {
                    media_type: "image/png".to_owned(),
                    data_base64: "aW1hZ2U=".to_owned(),
                    detail: None,
                }),
                "videos" => message.videos.push(VideoInput {
                    media_type: "video/mp4".to_owned(),
                    data_base64: "dmlkZW8=".to_owned(),
                }),
                _ => message.audio.push(AudioInput {
                    media_type: "audio/wav".to_owned(),
                    data_base64: "YXVkaW8=".to_owned(),
                }),
            }
            let row = serde_json::to_value(message).unwrap();
            assert_eq!(review_user_lines(&[row]), "", "{field}");
        }

        let prefixed = vec![serde_json::json!({
            "role": "user",
            "content": "keep this instruction\n<skill_context name=\"deploy\">\nskill body\n</skill_context>\nand this request"
        })];
        assert_eq!(
            review_user_lines(&prefixed),
            "- keep this instruction\nand this request"
        );
    }

    #[test]
    fn request_and_provider_limits_fail_open_to_the_full_review() {
        let allowed = ReviewRequestLimits {
            request_overrides: false,
            provider_preferences: false,
            same_provider_route: true,
            endpoint_known: true,
        };
        assert!(allowed.permits_question());
        for limits in [
            ReviewRequestLimits {
                request_overrides: true,
                ..allowed
            },
            ReviewRequestLimits {
                provider_preferences: true,
                ..allowed
            },
            ReviewRequestLimits {
                same_provider_route: false,
                ..allowed
            },
            ReviewRequestLimits {
                endpoint_known: false,
                ..allowed
            },
        ] {
            assert!(!limits.permits_question(), "{limits:?}");
        }
    }

    #[test]
    fn superseded_review_is_owed_until_an_automatic_review_spawns() {
        let mut reviews = BackgroundReviewLifecycle::default();
        let first = reviews
            .start_automatic(
                ReviewScope {
                    memory: true,
                    skills: false,
                },
                false,
            )
            .unwrap();
        assert!(reviews.cancel(first, ReviewCancellation::SupersededByLiveTurn));
        assert_eq!(
            reviews.finish_request(first),
            Some(ReviewCompletion {
                release_live_turn: true,
                requeue_on_idle_queue: false,
            })
        );
        let owed = reviews.turn_end_scope(ReviewScope {
            memory: false,
            skills: true,
        });
        assert_eq!(owed, ReviewScope::ALL);
        assert_eq!(
            reviews.turn_end_scope(ReviewScope::default()),
            ReviewScope {
                memory: true,
                skills: false,
            },
            "an interrupted or reply-less turn does not pay the debt"
        );

        reviews.start_automatic(owed, false).unwrap();
        assert_eq!(reviews.owed_scope(), ReviewScope::default());
    }

    #[test]
    fn only_foreground_preemption_before_a_reply_creates_debt() {
        for (reason, expected) in [
            (ReviewCancellation::SupersededByLiveTurn, ReviewScope::ALL),
            (ReviewCancellation::Stop, ReviewScope::default()),
            (ReviewCancellation::Teardown, ReviewScope::default()),
        ] {
            let mut reviews = BackgroundReviewLifecycle::default();
            let id = reviews.start_automatic(ReviewScope::ALL, false).unwrap();
            reviews.cancel(id, reason);
            reviews.finish_request(id).unwrap();
            assert_eq!(reviews.owed_scope(), expected, "{reason:?}");
        }

        let mut replied = BackgroundReviewLifecycle::default();
        let id = replied.start_automatic(ReviewScope::ALL, false).unwrap();
        replied.record_model_reply(id);
        replied.cancel(id, ReviewCancellation::SupersededByLiveTurn);
        replied.finish_request(id).unwrap();
        assert_eq!(replied.owed_scope(), ReviewScope::default());

        let mut explicit = BackgroundReviewLifecycle::default();
        let id = explicit.start_explicit().unwrap();
        explicit.cancel(id, ReviewCancellation::SupersededByLiveTurn);
        explicit.finish_request(id).unwrap();
        assert_eq!(explicit.owed_scope(), ReviewScope::default());
    }

    #[test]
    fn managed_queue_requeues_but_stop_never_does() {
        let mut reviews = BackgroundReviewLifecycle::default();
        let id = reviews.start_automatic(ReviewScope::ALL, true).unwrap();
        reviews.cancel(id, ReviewCancellation::SupersededByLiveTurn);
        assert_eq!(
            reviews.finish_request(id).unwrap(),
            ReviewCompletion {
                release_live_turn: true,
                requeue_on_idle_queue: true,
            }
        );
        assert_eq!(reviews.owed_scope(), ReviewScope::default());

        let id = reviews.start_automatic(ReviewScope::ALL, true).unwrap();
        reviews.cancel(id, ReviewCancellation::Stop);
        assert!(!reviews.finish_request(id).unwrap().requeue_on_idle_queue);
    }

    #[test]
    fn rewind_neither_starts_reviews_nor_disturbs_debt() {
        let mut reviews = BackgroundReviewLifecycle::default();
        let id = reviews.start_automatic(ReviewScope::ALL, false).unwrap();
        reviews.cancel(id, ReviewCancellation::SupersededByLiveTurn);
        reviews.set_in_place_rewind(true);
        assert_eq!(
            reviews.start_automatic(ReviewScope::ALL, false),
            Err(ReviewStartRefusal::InPlaceRewind)
        );
        reviews.finish_request(id).unwrap();
        assert_eq!(reviews.owed_scope(), ReviewScope::ALL);
        reviews.set_in_place_rewind(false);
        reviews.start_automatic(ReviewScope::ALL, false).unwrap();
        assert_eq!(reviews.owed_scope(), ReviewScope::default());
    }

    #[test]
    fn no_scope_and_duplicate_runs_never_consume_debt() {
        let mut reviews = BackgroundReviewLifecycle::default();
        let id = reviews.start_automatic(ReviewScope::ALL, false).unwrap();
        reviews.cancel(id, ReviewCancellation::SupersededByLiveTurn);
        reviews.finish_request(id).unwrap();
        assert_eq!(
            reviews.start_automatic(ReviewScope::default(), false),
            Err(ReviewStartRefusal::EmptyScope)
        );
        assert_eq!(reviews.owed_scope(), ReviewScope::ALL);
        let first = reviews.start_automatic(ReviewScope::ALL, false).unwrap();
        assert_eq!(reviews.finish_request(first + 1), None);
        assert_eq!(
            reviews.start_automatic(ReviewScope::ALL, false),
            Err(ReviewStartRefusal::AlreadyRunning(first)),
            "an out-of-order completion must leave the active run alone"
        );
    }

    #[test]
    fn automatic_start_defensively_unions_previously_owed_review_scope() {
        let mut reviews = BackgroundReviewLifecycle::default();
        let first = reviews
            .start_automatic(
                ReviewScope {
                    memory: true,
                    skills: false,
                },
                false,
            )
            .unwrap();
        reviews.cancel(first, ReviewCancellation::SupersededByLiveTurn);
        reviews.finish_request(first).unwrap();
        assert_eq!(
            reviews.owed_scope(),
            ReviewScope {
                memory: true,
                skills: false,
            }
        );

        let second = reviews
            .start_automatic(
                ReviewScope {
                    memory: false,
                    skills: true,
                },
                false,
            )
            .unwrap();
        assert_eq!(reviews.owed_scope(), ReviewScope::default());
        reviews.cancel(second, ReviewCancellation::SupersededByLiveTurn);
        reviews.finish_request(second).unwrap();
        assert_eq!(
            reviews.owed_scope(),
            ReviewScope::ALL,
            "a narrower start must not discard previously owed memory work"
        );
    }

    #[test]
    fn automatic_judge_uses_the_session_route_and_does_not_inherit_callers() {
        let route = SessionRoute::new("session-provider", "session-model");
        let judged = run_goal_judgment(
            "auto",
            GoalJudgeCall::EvaluateAfterTurn {
                judges_after_turn: true,
            },
            || Ok(route.clone()),
            |runtime| runtime,
        )
        .unwrap()
        .unwrap();
        assert_eq!(judged, GoalJudgeRuntime::Automatic { route: Some(route) });

        let mut resolutions = 0;
        let no_judgment = run_goal_judgment(
            "auto",
            GoalJudgeCall::CompleteTick {
                until: Some("tests pass"),
                last_response: "",
            },
            || {
                resolutions += 1;
                Ok(SessionRoute::new("unused", "unused"))
            },
            |runtime| runtime,
        )
        .unwrap();
        assert!(no_judgment.is_none());
        assert_eq!(resolutions, 0);
    }

    #[test]
    fn every_kanban_judgment_reresolves_and_pinned_judges_skip_routing() {
        let mut routes = [
            SessionRoute::new("first", "m"),
            SessionRoute::new("fallback", "m"),
        ]
        .into_iter();
        let mut observed = Vec::new();
        for _ in 0..2 {
            let next = routes.next().unwrap();
            run_goal_judgment(
                "auto",
                GoalJudgeCall::Kanban,
                || Ok(next),
                |runtime| {
                    if let GoalJudgeRuntime::Automatic { route: Some(route) } = runtime {
                        observed.push(route.provider);
                    }
                },
            )
            .unwrap();
        }
        assert_eq!(observed, ["first", "fallback"]);

        let mut resolved = false;
        let judged = run_goal_judgment(
            "dedicated-provider",
            GoalJudgeCall::Kanban,
            || {
                resolved = true;
                Err(GoalRouteError::Unavailable)
            },
            |runtime| runtime,
        )
        .unwrap()
        .unwrap();
        assert!(!resolved);
        assert_eq!(
            judged,
            GoalJudgeRuntime::Pinned {
                provider: "dedicated-provider".to_owned(),
            }
        );
    }

    #[test]
    fn route_failure_falls_back_empty_but_authority_refusal_skips_judgment() {
        let fallback = run_goal_judgment(
            "AUTO",
            GoalJudgeCall::Kanban,
            || Err(GoalRouteError::Unavailable),
            |runtime| runtime,
        )
        .unwrap()
        .unwrap();
        assert_eq!(fallback, GoalJudgeRuntime::Automatic { route: None });

        let mut judged = false;
        let result = run_goal_judgment(
            "auto",
            GoalJudgeCall::Kanban,
            || {
                Err(GoalRouteError::AuthorityRefused {
                    reason: "launch_credentials_unavailable".to_owned(),
                })
            },
            |_| judged = true,
        );
        assert!(matches!(
            result,
            Err(GoalRouteError::AuthorityRefused { reason }) if reason == "launch_credentials_unavailable"
        ));
        assert!(!judged);
    }

    #[test]
    fn utf16_context_files_decode_in_both_endiannesses_and_normalize_newlines() {
        for little_endian in [true, false] {
            let mut bytes = if little_endian {
                vec![0xff, 0xfe]
            } else {
                vec![0xfe, 0xff]
            };
            for unit in "Use Ruff.\r\nNo tabs.\rSnowman: \u{2603}\n".encode_utf16() {
                let encoded = if little_endian {
                    unit.to_le_bytes()
                } else {
                    unit.to_be_bytes()
                };
                bytes.extend_from_slice(&encoded);
            }
            assert_eq!(
                decode_context_file(&bytes).unwrap(),
                Some("Use Ruff.\nNo tabs.\nSnowman: \u{2603}\n".to_owned())
            );
        }
        assert_eq!(
            decode_context_file(b"\xef\xbb\xbfhello\r\n").unwrap(),
            Some("hello\n".to_owned())
        );
    }

    #[test]
    fn utf32_boms_are_skipped_before_the_utf16le_overlap() {
        for bytes in [
            b"\xff\xfe\x00\x00U\x00\x00\x00".as_slice(),
            b"\x00\x00\xfe\xff\x00\x00\x00U".as_slice(),
        ] {
            assert_eq!(decode_context_file(bytes), Ok(None));
        }
        for malformed in [
            b"\xff\xfeU".as_slice(),
            b"\xff\xfe\x00\xd8".as_slice(),
            b"\xff\x00".as_slice(),
        ] {
            assert!(decode_context_file(malformed).is_err());
        }
    }

    #[test]
    fn context_file_io_preserves_skip_and_decode_boundaries() {
        let directory = tempfile::TempDir::new().unwrap();
        let utf32 = directory.path().join("AGENTS.md");
        std::fs::write(&utf32, b"\xff\xfe\x00\x00U\x00\x00\x00").unwrap();
        assert_eq!(read_context_file(&utf32).unwrap(), None);
        let invalid = directory.path().join("SOUL.md");
        std::fs::write(&invalid, b"\xff\xfeU").unwrap();
        assert_eq!(
            read_context_file(&invalid).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }

    fn lineage_rows() -> (SessionListRow, SessionListRow) {
        let root = SessionListRow {
            id: "chat".to_owned(),
            title: Some("Root title".to_owned()),
            transcript_revision: 2,
            runtime_revision: 3,
            runtime_generation: 2,
        };
        let tip = SessionListRow {
            id: "chat-2".to_owned(),
            title: None,
            transcript_revision: 8,
            runtime_revision: 9,
            runtime_generation: 5,
        };
        (root, tip)
    }

    #[test]
    fn listed_tip_carries_its_own_mutation_fence() {
        let (root, tip) = lineage_rows();
        let mut actual = tip.clone();
        let listed = project_compression_tip(&root, Some(&tip));
        assert_eq!(listed.id, "chat-2");
        assert_eq!(listed.title.as_deref(), Some("Root title"));
        assert_eq!(listed.mutation_fence().revision, 9);
        assert_eq!(listed.mutation_fence().generation, 5);
        let stale = listed.mutation_fence();
        assert!(listed_fence_is_current(&listed, &actual, stale));

        actual.runtime_revision += 1;
        actual.title = Some("renamed".to_owned());
        assert!(!listed_fence_is_current(&listed, &actual, stale));
        assert!(listed_fence_is_current(
            &listed,
            &actual,
            actual.mutation_fence()
        ));
        let other = SessionListRow::new("other", 10, 5);
        assert!(!listed_fence_is_current(&listed, &other, stale));
    }

    #[test]
    fn full_rows_and_pinned_backfill_share_the_live_tip_projection() {
        let (root, tip) = lineage_rows();
        let fresh = SessionListRow::new("fresh", 4, 4);
        let page = project_session_page(
            std::slice::from_ref(&fresh),
            &[SessionLineage {
                root,
                live_tip: Some(tip.clone()),
            }],
        );
        assert_eq!(
            page.iter().map(|row| row.id.as_str()).collect::<Vec<_>>(),
            ["fresh", "chat-2"]
        );
        for row in &page {
            let actual = if row.id == "fresh" { &fresh } else { &tip };
            assert_eq!(row.mutation_fence(), actual.mutation_fence());
            assert_eq!(row.transcript_revision, actual.transcript_revision);
        }
    }
}
