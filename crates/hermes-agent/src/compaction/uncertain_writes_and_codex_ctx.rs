//! Compaction-safe uncertain writes and Codex Persistent context projection.
#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::fmt;
use std::sync::LazyLock;

use hermes_core::{
    Message, Role, ToolCall, is_unfinished_tool_result, message_effect_disposition,
    tool_may_have_side_effect,
};
use regex::Regex;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::compaction::attempt::nearest_tool_calls;
use crate::compaction::skills::{is_skill_view_failed, skill_pruned_marker};

/// Notice retained when a duplicate result is replaced by a newer copy.
///
/// The upstream wording uses a U+2014 em dash; it is escaped so this source
/// file remains free of the raw character.
pub const DUPLICATE_RESULT_STUB: &str =
    "[Duplicate tool output \u{2014} same content as a more recent call]";
/// Placeholder used when salvage drops an older tool result.
pub const SALVAGED_RESULT_STUB: &str = "[Old tool output cleared to save context space]";
/// Minimum Unicode scalar count before a tool result may be deduplicated or pruned.
pub const PRUNE_MIN_CHARS: usize = 200;
/// Opening marker for Codex Persistent mode instructions.
pub const PERSISTENT_OPEN: &str = "<persistent_mode>";
/// Closing marker for Codex Persistent mode instructions.
pub const PERSISTENT_CLOSE: &str = "</persistent_mode>";
/// Notice emitted when a later mode text replaces earlier instructions.
pub const REPLACEMENT_NOTICE: &str = "These persistent-mode instructions replace all previously provided persistent-mode instructions.";
/// Notice emitted when Persistent instructions disappear from a request.
pub const PERSISTENT_REMOVAL_NOTICE: &str =
    "The previously provided persistent-mode instructions no longer apply.";
/// Upstream name for [`PERSISTENT_REMOVAL_NOTICE`].
pub const REMOVAL_NOTICE: &str = PERSISTENT_REMOVAL_NOTICE;
/// Notice emitted when a Persistent deadline disappears from a request.
pub const BUDGET_REMOVAL_NOTICE: &str =
    "The previous reasoning budget and deadline no longer apply.";
/// Bundled mode text used when the account catalog cannot be read.
pub const BUNDLED_PERSISTENT_INSTRUCTIONS: &str = "## Proactivity
Keep working on the requested task until it is complete, blocked, or the user stops it.
Check the result before finishing. Ask for authorization{{ approval_request_channel }} when required.
A longer task budget does not authorize unrelated work or additional actions.";
/// Fixed request framing cost included before comparing a request to the window.
pub const REQUEST_OVERHEAD_TOKENS: usize = 32;

const CODEX_ONLY_TOOLS: [&str; 3] = [
    "update_up_next",
    "send_message_to_user_async",
    "send_user_message_async",
];

/// Resolve every result against its nearest preceding call, including reused IDs.
#[must_use]
pub fn tool_calls_by_result_index(messages: &[Message]) -> Vec<Option<ToolCall>> {
    nearest_tool_calls(messages)
}

/// Whether shortening this result would erase evidence of a possibly applied write.
///
/// This is the single predicate every shortener uses. The original full result
/// supplies the verdict, and an already stamped `unknown` disposition always
/// remains uncertain.
#[must_use]
pub fn is_uncertain_write(row: &Message, fallback_tool_name: &str) -> bool {
    let disposition = message_effect_disposition(row);
    let tool_name = row
        .name
        .as_deref()
        .filter(|name| !name.is_empty())
        .unwrap_or(fallback_tool_name);
    disposition.as_deref() == Some("unknown")
        || (disposition.is_none()
            && tool_may_have_side_effect(tool_name)
            && is_unfinished_tool_result(&row.content, None))
}

/// Clone a tool row with shorter content without losing an uncertain side effect.
///
/// The original full result supplies the verdict. A disposition already carried
/// by the row is retained, and older rows obtain their tool name from the call
/// aligned by result index rather than from a possibly reused call ID.
#[must_use]
pub fn shortened_result(row: &Message, content: &str, fallback_tool_name: &str) -> Message {
    let uncertain = is_uncertain_write(row, fallback_tool_name);
    let mut shortened = row.clone();
    shortened.content = content.to_owned();
    if uncertain {
        shortened
            .display_metadata
            .get_or_insert_with(Map::new)
            .insert(
                "effect_disposition".to_owned(),
                Value::String("unknown".to_owned()),
            );
    }
    shortened
}

/// Apply shorter tool bodies with one call map captured before any rewriting.
#[must_use]
pub fn shorten_tool_results(
    messages: &[Message],
    replacements: &[(usize, String)],
) -> Vec<Message> {
    let calls = tool_calls_by_result_index(messages);
    let mut shortened = messages.to_vec();
    for (index, content) in replacements {
        let Some(original) = messages.get(*index) else {
            continue;
        };
        if original.role != Role::Tool {
            continue;
        }
        let fallback = calls
            .get(*index)
            .and_then(Option::as_ref)
            .map_or("", |call| call.name.as_str());
        let rewritten = shortened_result(original, content, fallback);
        let Some(target) = shortened.get_mut(*index) else {
            continue;
        };
        *target = rewritten;
    }
    shortened
}

/// Keep the newest copy of duplicate tool output and safely shorten older copies.
///
/// Bodies shorter than [`PRUNE_MIN_CHARS`] Unicode scalar values are left alone,
/// matching upstream's `_PRUNE_MIN_CHARS` gate. The count is characters, never
/// bytes, so multibyte output is not pruned early.
#[must_use]
pub fn deduplicate_tool_results(messages: &[Message]) -> (Vec<Message>, usize) {
    let mut seen = HashSet::<[u8; 32]>::new();
    let mut replacements = Vec::new();
    for (index, row) in messages.iter().enumerate().rev() {
        if row.role != Role::Tool || row.content.chars().count() < PRUNE_MIN_CHARS {
            continue;
        }
        let digest = Sha256::digest(row.content.as_bytes()).into();
        if !seen.insert(digest) {
            replacements.push((index, DUPLICATE_RESULT_STUB.to_owned()));
        }
    }
    let count = replacements.len();
    (shorten_tool_results(messages, &replacements), count)
}

/// Shorten old tool bodies retained in a grown compaction candidate.
#[must_use]
pub fn salvage_grown_transcript(
    candidate: &[Message],
    keep_recent_tools: usize,
    min_prune_chars: usize,
) -> (Vec<Message>, usize) {
    let tool_count = candidate
        .iter()
        .filter(|message| message.role == Role::Tool)
        .count();
    let protected = tool_count.saturating_sub(keep_recent_tools);
    let mut seen = 0_usize;
    let mut replacements = Vec::new();
    for (index, row) in candidate.iter().enumerate() {
        if row.role != Role::Tool {
            continue;
        }
        let position = seen;
        seen = seen.saturating_add(1);
        if position < protected && row.content.chars().count() > min_prune_chars {
            replacements.push((index, SALVAGED_RESULT_STUB.to_owned()));
        }
    }
    let count = replacements.len();
    (shorten_tool_results(candidate, &replacements), count)
}

/// Shorten one lean-tail result and reload only the skill from its own call.
#[must_use]
pub fn shorten_lean_tail_result(messages: &[Message], index: usize, stub: &str) -> Vec<Message> {
    let calls = tool_calls_by_result_index(messages);
    let Some(row) = messages.get(index) else {
        return messages.to_vec();
    };
    let mut content = stub.to_owned();
    if let Some(call) = calls.get(index).and_then(Option::as_ref)
        && call.name == "skill_view"
        && !is_skill_view_failed(&row.content)
        && let Some(skill) = call
            .arguments
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
    {
        content.push(' ');
        content.push_str(&skill_pruned_marker(skill));
    }
    shorten_tool_results(messages, &[(index, content)])
}

/// The account catalog's Persistent turn budget.
#[derive(Clone, PartialEq, Eq)]
pub struct CodexPersistentBudget {
    /// Budget instruction text rendered before the deadline message.
    pub instructions: String,
    /// Template containing `{{ deadline }}`.
    pub deadline_template: String,
    /// Deadline offset from the turn start or last renewal.
    pub budget_seconds: u64,
    /// Optional periodic renewal interval. Zero is normalized to `None`.
    pub refresh_interval_seconds: Option<u64>,
}

impl CodexPersistentBudget {
    /// Build a budget, normalizing `refresh_interval_seconds == 0` to no refresh.
    #[must_use]
    pub fn new(
        instructions: impl Into<String>,
        deadline_template: impl Into<String>,
        budget_seconds: u64,
        refresh_interval_seconds: u64,
    ) -> Self {
        Self {
            instructions: instructions.into(),
            deadline_template: deadline_template.into(),
            budget_seconds,
            refresh_interval_seconds: (refresh_interval_seconds > 0)
                .then_some(refresh_interval_seconds),
        }
    }

    fn normalized_refresh_interval(&self) -> Option<u64> {
        self.refresh_interval_seconds.filter(|seconds| *seconds > 0)
    }
}

impl fmt::Debug for CodexPersistentBudget {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CodexPersistentBudget")
            .field("instructions", &"[REDACTED]")
            .field("deadline_template", &"[REDACTED]")
            .field("budget_seconds", &self.budget_seconds)
            .field("refresh_interval_seconds", &self.refresh_interval_seconds)
            .finish()
    }
}

/// Account catalog data needed to render Persistent context.
#[derive(Clone, PartialEq, Eq)]
pub struct CodexPersistentCatalog {
    /// Instructions inserted into a Persistent request.
    pub instructions: String,
    /// Optional turn budget.
    pub budget: Option<CodexPersistentBudget>,
}

impl CodexPersistentCatalog {
    /// Build a catalog from its mode text and optional budget.
    #[must_use]
    pub fn new(instructions: impl Into<String>, budget: Option<CodexPersistentBudget>) -> Self {
        Self {
            instructions: instructions.into(),
            budget,
        }
    }
}

impl fmt::Debug for CodexPersistentCatalog {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CodexPersistentCatalog")
            .field("instructions", &"[REDACTED]")
            .field("budget", &self.budget)
            .finish()
    }
}

/// One group of developer rows inserted at its original ledger position.
#[derive(Clone, PartialEq)]
pub struct CodexPersistentLedgerEntry {
    anchor: usize,
    prefix_hash: String,
    items: Vec<Value>,
    span: usize,
}

impl fmt::Debug for CodexPersistentLedgerEntry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CodexPersistentLedgerEntry")
            .field("anchor", &self.anchor)
            .field("prefix_hash", &"[REDACTED]")
            .field("span", &self.span)
            .field(
                "items",
                &format_args!("[REDACTED: {} rows]", self.items.len()),
            )
            .finish()
    }
}

/// Mutable dispatch state whose contents are never changed by projection.
#[derive(Clone, Default, PartialEq)]
pub struct CodexPersistentTurnState {
    /// Last successfully read account catalog, if any.
    pub catalog: Option<CodexPersistentCatalog>,
    ledger: Vec<CodexPersistentLedgerEntry>,
    turn_id: Option<String>,
    mode_known: bool,
    mode_hash: Option<String>,
    budget_known: bool,
    budget_instr_hash: Option<String>,
    budget_deadline_hash: Option<String>,
    turn_start: Option<u64>,
    renewal: Option<u64>,
    announced_refresh_interval: Option<u64>,
}

impl CodexPersistentTurnState {
    /// The refresh interval recorded when the current budget was announced.
    #[must_use]
    pub const fn announced_refresh_interval(&self) -> Option<u64> {
        self.announced_refresh_interval
    }
}

impl fmt::Debug for CodexPersistentTurnState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CodexPersistentTurnState")
            .field("catalog", &self.catalog)
            .field("ledger_entries", &self.ledger.len())
            .field("turn_id", &"[REDACTED]")
            .field("mode_known", &self.mode_known)
            .field("mode_hash", &self.mode_hash)
            .field("budget_known", &self.budget_known)
            .field("budget_instr_hash", &self.budget_instr_hash)
            .field("budget_deadline_hash", &self.budget_deadline_hash)
            .field("turn_start", &self.turn_start)
            .field("renewal", &self.renewal)
            .field(
                "announced_refresh_interval",
                &self.announced_refresh_interval,
            )
            .finish()
    }
}

/// The subset of a Responses request that carries Persistent turn context.
#[derive(Clone, PartialEq)]
pub struct CodexPersistentRequest {
    /// Base input rows, before Persistent ledger insertion.
    pub input: Vec<Value>,
    /// Identity of the user turn, if supplied by the route.
    pub turn_id: Option<String>,
    /// Whether this request enables Persistent mode.
    pub active: bool,
    /// Whether reasoning is diverted to a side request.
    pub side_request: bool,
    /// Restricted-child depth; restricted children receive no deadline.
    pub delegate_depth: u32,
    /// Effective wire model, when the route knows it.
    pub model: Option<String>,
    /// System instructions sent beside the input rows.
    pub system: Option<String>,
    /// Tool schemas sent with the request.
    pub tools: Vec<Value>,
}

impl fmt::Debug for CodexPersistentRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CodexPersistentRequest")
            .field(
                "input",
                &format_args!("[REDACTED: {} rows]", self.input.len()),
            )
            .field("turn_id", &"[REDACTED]")
            .field("active", &self.active)
            .field("side_request", &self.side_request)
            .field("delegate_depth", &self.delegate_depth)
            .field("model", &self.model)
            .field("system", &"[REDACTED]")
            .field(
                "tools",
                &format_args!("[REDACTED: {} schemas]", self.tools.len()),
            )
            .finish()
    }
}

fn canonical_json(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut sorted = Map::new();
            for key in keys {
                if let Some(item) = map.get(key.as_str()) {
                    sorted.insert(key.as_str().to_owned(), canonical_json(item));
                }
            }
            Value::Object(sorted)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonical_json).collect()),
        other => other.clone(),
    }
}

fn hash_json(value: &Value) -> String {
    let canonical = canonical_json(value);
    let encoded = serde_json::to_vec(&canonical).map_or_else(|_| Vec::new(), |bytes| bytes);
    let digest = Sha256::digest(&encoded);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut rendered = String::with_capacity(24);
    for byte in digest.iter().take(12) {
        rendered.push(char::from(HEX[usize::from(*byte >> 4)]));
        rendered.push(char::from(HEX[usize::from(*byte & 0x0f)]));
    }
    rendered
}

fn hash_text(text: &str) -> String {
    hash_json(&Value::String(text.to_owned()))
}

fn hash_prefix(items: &[Value]) -> String {
    hash_json(&Value::Array(items.to_vec()))
}

fn developer(text: &str) -> Value {
    json!({
        "type": "message",
        "role": "developer",
        "content": [{"type": "input_text", "text": text}],
    })
}

fn last_is_user(input: &[Value]) -> bool {
    input
        .last()
        .and_then(|row| row.get("role"))
        .and_then(Value::as_str)
        == Some("user")
}

fn tool_names(tools: &[Value]) -> HashSet<String> {
    let mut names = HashSet::new();
    for tool in tools {
        let name = tool.get("name").and_then(Value::as_str).or_else(|| {
            tool.get("function")
                .and_then(|function| function.get("name"))
                .and_then(Value::as_str)
        });
        if let Some(name) = name {
            names.insert(name.to_owned());
        }
    }
    names
}

fn render_persistent_instructions(template: &str, tools: &HashSet<String>) -> String {
    let approval = if tools.contains("clarify") {
        " via clarify"
    } else {
        ""
    };
    let async_tool = if tools.contains("send_message") {
        "send_message"
    } else {
        "functions.send_user_message_async"
    };
    template
        .trim()
        .replace("{{ approval_request_channel }}", approval)
        .replace("{{ async_message_tool }}", async_tool)
}

/// Upstream `_CLOCK_HINT`: the hint alone, never the sentence around it, which
/// can carry the deadline.
const CLOCK_HINT: &str = r"\b(?:[Yy]ou can )?(?:[Uu]se|[Cc]heck) clock\.curr_time\b(?: to check current time after long periods of thinking| to see what is left| before you stop)?";

/// A hint that a separator introduces, separator included.
static CLOCK_HINT_AFTER_SEPARATOR: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(&format!(r"(?:[;,] *| and ){CLOCK_HINT}")).ok());
/// A hint and the separator or sentence punctuation that closes it.
static CLOCK_HINT_BEFORE_SEPARATOR: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(&format!(r" ?{CLOCK_HINT}(?:[;,] *|[.!?]?)")).ok());

fn clock_wording(text: &str, tools: &[Value]) -> String {
    if !text.contains("clock.curr_time")
        || tools
            .iter()
            .any(|tool| tool.get("type").and_then(Value::as_str) == Some("clock"))
    {
        return text.to_owned();
    }
    if tool_names(tools).contains("terminal") {
        return text
            .replace("use clock.curr_time", "run `date -u`")
            .replace("clock.curr_time", "`date -u`");
    }
    strip_clock_hints(text)
}

/// Remove every clock hint together with the separator that introduces or
/// closes it, leaving the rest of its sentence intact.
fn strip_clock_hints(text: &str) -> String {
    let Some((leading, trailing)) = CLOCK_HINT_AFTER_SEPARATOR
        .as_ref()
        .zip(CLOCK_HINT_BEFORE_SEPARATOR.as_ref())
    else {
        return text.replace("clock.curr_time", "");
    };
    let stripped = leading.replace_all(text, "").into_owned();
    let stripped = trailing.replace_all(&stripped, "").into_owned();
    stripped.replace("clock.curr_time", "")
}

fn tools_wording(text: &str, tools: &[Value]) -> String {
    let names = tool_names(tools);
    let mut missing = Vec::new();
    for name in CODEX_ONLY_TOOLS {
        if text.contains(name) && !names.contains(name) {
            missing.push(format!("`{name}`"));
        }
    }
    if missing.is_empty() || !text.ends_with(PERSISTENT_CLOSE) {
        return text.to_owned();
    }
    let mut note = format!(
        "This app has no {} tool: skip those steps, do not look for them, and share progress as commentary.",
        missing.join(" or ")
    );
    if names.contains("terminal") {
        note.push_str(
            " To sleep between checks, run `sleep` in a foreground `terminal` call with a timeout that covers it.",
        );
    }
    let body = text
        .strip_suffix(PERSISTENT_CLOSE)
        .map_or(text, |prefix| prefix);
    format!("{body}\n## This app\n\n{note}\n{PERSISTENT_CLOSE}")
}

fn civil_from_days(days: i128) -> (i128, u32, u32) {
    let shifted = days + 719_468;
    let era = if shifted >= 0 {
        shifted
    } else {
        shifted - 146_096
    } / 146_097;
    let day_of_era = shifted - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_position = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_position + 2) / 5 + 1;
    let month = if month_position < 10 {
        month_position + 3
    } else {
        month_position - 9
    };
    let year = if month <= 2 { year + 1 } else { year };
    (
        year,
        u32::try_from(month).map_or(0, |value| value),
        u32::try_from(day).map_or(0, |value| value),
    )
}

fn format_deadline(epoch: u64) -> String {
    let seconds = i64::try_from(epoch).map_or(i64::MAX, |value| value);
    let days = i128::from(seconds.div_euclid(86_400));
    let seconds_of_day = seconds.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let hour = seconds_of_day / 3_600;
    let minute = (seconds_of_day % 3_600) / 60;
    let second = seconds_of_day % 60;
    format!("{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}:{second:02} UTC")
}

fn validate_ledger(state: &mut CodexPersistentTurnState, items: &[Value]) {
    let stale = state.ledger.iter().position(|entry| {
        entry.span > items.len()
            || items
                .get(..entry.span)
                .is_none_or(|prefix| hash_prefix(prefix) != entry.prefix_hash)
    });
    let Some(index) = stale else {
        return;
    };
    state.ledger.truncate(index);
    state.mode_known = false;
    state.mode_hash = None;
    state.budget_known = false;
    state.budget_instr_hash = None;
    state.budget_deadline_hash = None;
    state.announced_refresh_interval = None;
}

fn mode_update(state: &mut CodexPersistentTurnState, instructions: &str) -> Option<String> {
    let current = if instructions.is_empty() {
        None
    } else {
        Some(hash_text(instructions))
    };
    if state.mode_known && state.mode_hash == current {
        return None;
    }
    let previous_had = state.mode_known && state.mode_hash.is_some();
    state.mode_known = true;
    state.mode_hash = current;
    if instructions.is_empty() {
        return previous_had.then(|| PERSISTENT_REMOVAL_NOTICE.to_owned());
    }
    let body = if previous_had {
        format!("{REPLACEMENT_NOTICE}\n\n{instructions}")
    } else {
        instructions.to_owned()
    };
    Some(format!("{PERSISTENT_OPEN}\n{body}\n{PERSISTENT_CLOSE}"))
}

fn budget_update(
    state: &mut CodexPersistentTurnState,
    budget: Option<&CodexPersistentBudget>,
    now: u64,
) -> Option<String> {
    let Some(budget) = budget else {
        if !state.budget_known || state.budget_instr_hash.is_none() {
            return None;
        }
        state.budget_instr_hash = None;
        state.budget_deadline_hash = None;
        state.announced_refresh_interval = None;
        return Some(BUDGET_REMOVAL_NOTICE.to_owned());
    };
    if state.turn_start.is_none() {
        state.turn_start = Some(now);
    }
    let refresh = budget.normalized_refresh_interval();
    // Recorded for the budget being announced even when its text repeats the
    // previous announcement, so a budget that stops refreshing never keeps the
    // interval of the one it replaces.
    state.announced_refresh_interval = refresh;
    let turn_start = state.turn_start.map_or(now, |value| value);
    let mut start = if refresh.is_some() {
        state.renewal.map_or(turn_start, |value| value)
    } else {
        turn_start
    };
    if let Some(interval) = refresh
        && now.saturating_sub(start) >= interval
    {
        state.renewal = Some(now);
        start = now;
    }
    let deadline = format_deadline(start.saturating_add(budget.budget_seconds));
    let message = budget
        .deadline_template
        .replace("{{ deadline }}", &deadline);
    let instruction_hash = hash_json(&json!([state.turn_id.clone(), budget.instructions.clone()]));
    let deadline_hash = hash_text(&message);
    let previous_known = state.budget_known;
    if previous_known
        && state.budget_instr_hash.as_ref() == Some(&instruction_hash)
        && state.budget_deadline_hash.as_ref() == Some(&deadline_hash)
    {
        return None;
    }
    let same_instructions =
        previous_known && state.budget_instr_hash.as_ref() == Some(&instruction_hash);
    state.budget_known = true;
    state.budget_instr_hash = Some(instruction_hash);
    state.budget_deadline_hash = Some(deadline_hash);
    if same_instructions {
        return Some(format!(
            "<developer_instructions>{message} This replaces the previous task deadline.</developer_instructions>"
        ));
    }
    Some(format!(
        "<developer_instructions>{}</developer_instructions>\n\n{message}",
        budget.instructions
    ))
}

fn advance(
    state: &mut CodexPersistentTurnState,
    base: &[Value],
    request: &CodexPersistentRequest,
    now: u64,
) -> bool {
    let turn_changed = state.turn_id != request.turn_id;
    if turn_changed {
        state.turn_id.clone_from(&request.turn_id);
        state.turn_start = Some(now);
        state.renewal = None;
    }
    let instructions = if request.active {
        let template = state
            .catalog
            .as_ref()
            .map_or(BUNDLED_PERSISTENT_INSTRUCTIONS, |catalog| {
                catalog.instructions.as_str()
            });
        render_persistent_instructions(template, &tool_names(&request.tools))
    } else {
        String::new()
    };
    let budget = if request.active && request.delegate_depth == 0 {
        state
            .catalog
            .as_ref()
            .and_then(|catalog| catalog.budget.clone())
    } else {
        None
    };
    let mut updates = Vec::new();
    if let Some(text) = mode_update(state, &instructions) {
        updates.push(text);
    }
    if let Some(text) = budget_update(state, budget.as_ref(), now) {
        updates.push(text);
    }
    if updates.is_empty() {
        return false;
    }
    let mut anchor = if last_is_user(base) {
        base.len().saturating_sub(1)
    } else {
        base.len()
    };
    if state
        .ledger
        .last()
        .is_some_and(|entry| anchor < entry.anchor)
    {
        anchor = base.len();
    }
    let span = anchor.saturating_add(1).min(base.len());
    let prefix_hash = base
        .get(..span)
        .map_or_else(|| hash_prefix(&[]), hash_prefix);
    let items = updates
        .iter()
        .map(|text| {
            let with_tools = tools_wording(&clock_wording(text, &request.tools), &request.tools);
            developer(&with_tools)
        })
        .collect();
    state.ledger.push(CodexPersistentLedgerEntry {
        anchor,
        prefix_hash,
        items,
        span,
    });
    true
}

fn with_ledger(state: &CodexPersistentTurnState, base: &[Value]) -> Vec<Value> {
    let mut rebuilt = Vec::new();
    let mut cursor = 0_usize;
    for entry in &state.ledger {
        let anchor = entry.anchor.clamp(cursor, base.len());
        rebuilt.extend_from_slice(&base[cursor..anchor]);
        rebuilt.extend(entry.items.iter().cloned());
        cursor = anchor;
    }
    rebuilt.extend_from_slice(&base[cursor..]);
    rebuilt
}

/// The request dispatch would send for `request`, built from `state`.
///
/// The ledger is replayed as stored. Only dispatch validates it, so a request
/// priced before dispatch carries every update the ledger holds.
fn projected_from_state(
    request: &CodexPersistentRequest,
    state: &mut CodexPersistentTurnState,
    now: u64,
    require_catalog: bool,
) -> Option<CodexPersistentRequest> {
    if request.side_request {
        return Some(request.clone());
    }
    if require_catalog && request.active && state.catalog.is_none() {
        return None;
    }
    advance(state, &request.input, request, now);
    let mut projected = request.clone();
    projected.input = with_ledger(state, &request.input);
    Some(projected)
}

/// Price the Persistent context of the next request without mutation or I/O.
///
/// An active request with no known catalog returns `None`, forcing conservative
/// compaction rather than pricing only its shorter history. Side requests do
/// not carry the chat turn's Persistent context. Every ledger update is priced
/// as replayed: dispatch normalizes rows before its history check decides which
/// of them survive, so this is never smaller than what dispatch sends.
#[must_use]
pub fn project_codex_persistent_turn(
    request: &CodexPersistentRequest,
    saved_state: Option<&CodexPersistentTurnState>,
    now: u64,
) -> Option<CodexPersistentRequest> {
    if request.side_request {
        return Some(request.clone());
    }
    let Some(saved) = saved_state else {
        return (!request.active).then_some(request.clone());
    };
    let mut state = saved.clone();
    projected_from_state(request, &mut state, now, true)
}

/// Apply that same projection to dispatch state after catalog resolution.
///
/// Dispatch alone validates the ledger: an update whose history was rewritten
/// is pruned, along with everything announced after it, before the request is
/// built.
#[must_use]
pub fn apply_codex_persistent_turn(
    request: &CodexPersistentRequest,
    state: &mut CodexPersistentTurnState,
    now: u64,
) -> Option<CodexPersistentRequest> {
    if !request.side_request {
        validate_ledger(state, &request.input);
    }
    projected_from_state(request, state, now, false)
}

fn serialized_tokens(value: &Value) -> usize {
    serde_json::to_vec(value).map_or(0, |encoded| encoded.len().div_ceil(4))
}

fn text_tokens(text: &str) -> usize {
    text.len().div_ceil(4)
}

/// Estimate a bounded request size from input, tools, model, system text, and framing.
#[must_use]
pub fn projected_request_tokens(request: &CodexPersistentRequest) -> usize {
    let input = request.input.iter().fold(0_usize, |total, row| {
        total.saturating_add(serialized_tokens(row))
    });
    let tools = serialized_tokens(&Value::Array(request.tools.clone()));
    let model = request.model.as_deref().map_or(0, text_tokens);
    let system = request.system.as_deref().map_or(0, text_tokens);
    REQUEST_OVERHEAD_TOKENS
        .saturating_add(input)
        .saturating_add(tools)
        .saturating_add(model)
        .saturating_add(system)
}

/// Whether a request and its output reserve fit before skipping a running summary.
///
/// `projected_tokens` should come from [`projected_request_tokens`], which
/// already includes tools, model, system text, and request framing overhead.
#[must_use]
pub fn projected_request_fits(
    projected_tokens: Option<usize>,
    context_length: usize,
    output_reserve: usize,
) -> bool {
    projected_tokens.is_some_and(|tokens| {
        tokens
            .checked_add(output_reserve)
            .is_some_and(|required| required <= context_length)
    })
}

/// Whether preflight must await the running summary instead of sending as-is.
#[must_use]
pub fn should_wait_for_running_summary(
    projected_tokens: Option<usize>,
    context_length: usize,
    output_reserve: usize,
) -> bool {
    !projected_request_fits(projected_tokens, context_length, output_reserve)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_lines)]
mod tests {
    use super::*;

    fn call(id: &str, name: &str, arguments: Value) -> Message {
        Message::assistant(
            "",
            None,
            vec![ToolCall {
                id: id.to_owned(),
                name: name.to_owned(),
                arguments,
            }],
        )
    }

    fn round(id: &str, name: &str, content: &str, arguments: Value) -> Vec<Message> {
        vec![
            call(id, name, arguments),
            Message::tool_result(id, name, content),
        ]
    }

    fn uncertain_rows(tool: &str, body: &Value, disposition: Option<&str>) -> Vec<Message> {
        let mut result = Message::tool_result("c1", tool, body.to_string());
        result.name = None;
        if let Some(value) = disposition {
            result.display_metadata = Some(Map::from_iter([(
                "effect_disposition".to_owned(),
                Value::String(value.to_owned()),
            )]));
        }
        vec![
            Message::user("go"),
            call(
                "c1",
                tool,
                json!({"command": "make deploy", "name": "deploy"}),
            ),
            result,
        ]
    }

    fn pruned(rows: &[Message]) -> Vec<Message> {
        shorten_tool_results(rows, &[(2, "[terminal] outcome recorded".to_owned())])
    }

    fn excerpted(rows: &[Message]) -> Vec<Message> {
        shorten_tool_results(rows, &[(2, "short excerpt".to_owned())])
    }

    fn running(rows: &[Message]) -> Vec<Message> {
        shorten_tool_results(rows, &[(2, "running excerpt".to_owned())])
    }

    fn deduplicated(rows: &[Message]) -> Vec<Message> {
        let mut repeated = rows.to_vec();
        repeated.extend(round(
            "again",
            "read_file",
            &rows[2].content,
            json!({"path": "copy"}),
        ));
        deduplicate_tool_results(&repeated).0[..3].to_vec()
    }

    fn lean(rows: &[Message]) -> Vec<Message> {
        shorten_lean_tail_result(rows, 2, "[lean tail]")
    }

    fn salvaged(rows: &[Message]) -> Vec<Message> {
        let mut grown = rows.to_vec();
        grown.extend(round("r1", "read_file", "ok", json!({})));
        grown.extend(round("r2", "read_file", "ok", json!({})));
        salvage_grown_transcript(&grown, 2, 32).0[..3].to_vec()
    }

    const SHORTENERS: &[(&str, fn(&[Message]) -> Vec<Message>)] = &[
        ("prune", pruned),
        ("deduplicate", deduplicated),
        ("unread excerpt", excerpted),
        ("running turn", running),
        ("lean tail", lean),
        ("salvage", salvaged),
    ];

    #[test]
    fn shortening_preserves_every_uncertain_write_and_never_invents_one() {
        let steps = "step\n".repeat(400);
        let cases = [
            (
                "terminal timeout",
                "terminal",
                json!({"output": format!("{steps}[Command timed out after 60s]"), "exit_code": 124}),
                None,
                true,
            ),
            (
                "terminal interrupt",
                "terminal",
                json!({"output": format!("{steps}[Command interrupted]"), "exit_code": 130}),
                None,
                true,
            ),
            (
                "lost write reply",
                "mcp_db_insert",
                json!({"error": "connection closed".repeat(90), "outcome_uncertain": true}),
                None,
                true,
            ),
            (
                "typed unknown",
                "write_file",
                json!({"error": "no answer".repeat(90)}),
                Some("unknown"),
                true,
            ),
            (
                "finished",
                "terminal",
                json!({"output": steps, "exit_code": 0}),
                None,
                false,
            ),
            (
                "failed",
                "terminal",
                json!({"output": steps, "exit_code": 2}),
                None,
                false,
            ),
            (
                "finished write",
                "mcp_db_insert",
                json!({"result": steps}),
                None,
                false,
            ),
            (
                "never ran",
                "terminal",
                json!("[Tool execution skipped: terminal was not started]"),
                Some("none"),
                false,
            ),
            (
                "read-only timeout",
                "web_extract",
                json!({"error": "timeout".repeat(90), "status": "timeout"}),
                None,
                false,
            ),
        ];
        for (case, tool, body, disposition, uncertain) in cases {
            let rows = uncertain_rows(tool, &body, disposition);
            let body_chars = rows[2].content.chars().count();
            for (shortener, shorten) in SHORTENERS {
                if shortener.to_string() == "deduplicate" && body_chars < PRUNE_MIN_CHARS {
                    continue;
                }
                let shortened = shorten(&rows);
                let unchanged = message_effect_disposition(&rows[2]);
                assert!(
                    shortened[2].content.len() < rows[2].content.len(),
                    "{case}: {shortener}"
                );
                assert_eq!(unchanged.as_deref(), disposition, "{case}: input mutated");
                assert_eq!(
                    message_effect_disposition(&shortened[2]).as_deref(),
                    if uncertain {
                        Some("unknown")
                    } else {
                        disposition
                    },
                    "{case}: {shortener}"
                );
                let twice = pruned(&shortened);
                assert_eq!(
                    message_effect_disposition(&twice[2]),
                    message_effect_disposition(&shortened[2]),
                    "{case}: later pass changed disposition"
                );
            }
        }
    }

    #[test]
    fn reused_call_ids_never_lend_an_older_result_the_later_tool() {
        let lost =
            json!({"error": "connection closed".repeat(90), "outcome_uncertain": true}).to_string();
        for (first, second, expected) in [
            ("mcp_db_insert", "read_file", Some("unknown")),
            ("terminal", "read_file", Some("unknown")),
            ("web_extract", "terminal", None),
        ] {
            let mut rows = vec![Message::user("go")];
            rows.extend(round("c1", first, &lost, json!({})));
            rows[2].name = None;
            rows.extend(round("c1", second, "ok", json!({})));
            for (shortener, shorten) in SHORTENERS {
                let shortened = shorten(&rows);
                assert_eq!(
                    message_effect_disposition(&shortened[2]).as_deref(),
                    expected,
                    "{first} then {second}: {shortener}"
                );
            }
        }
    }

    #[test]
    fn reused_call_id_never_moves_a_skill_reload_marker() {
        let body = "instruction\n".repeat(100);
        let mut rows = vec![Message::user("go")];
        rows.extend(round("c1", "skill_view", &body, json!({"name": "deploy"})));
        rows.extend(round("c1", "terminal", &body, json!({})));
        rows.extend(round("c2", "terminal", &body, json!({})));
        rows.extend(round("c2", "skill_view", "ok", json!({"name": "release"})));
        let shortened = shorten_lean_tail_result(&rows, 2, "[lean]");
        assert!(
            shortened[2]
                .content
                .contains(&skill_pruned_marker("deploy"))
        );
        assert!(
            !shortened[2]
                .content
                .contains(&skill_pruned_marker("release"))
        );
    }

    #[test]
    fn deduplication_keeps_newest_copy_and_salvage_keeps_recent_tools() {
        let body = "large output".repeat(100);
        let mut rows = round("c1", "terminal", &body, json!({}));
        rows[1].name = None;
        let original = rows.clone();
        rows.extend(round("c2", "read_file", &body, json!({})));
        let (deduplicated, count) = deduplicate_tool_results(&rows);
        assert_eq!(count, 1);
        assert_eq!(deduplicated[1].content, DUPLICATE_RESULT_STUB);
        assert_eq!(deduplicated[3].content, body);
        assert_eq!(rows[1].content, original[1].content);
        let (shortened, salvaged) = salvage_grown_transcript(&rows, 1, 32);
        assert_eq!(salvaged, 1);
        assert_eq!(shortened[1].content, SALVAGED_RESULT_STUB);
        assert_eq!(shortened[3].content, body);
    }

    #[test]
    fn duplicate_pruning_uses_scalar_counts_and_the_minimum_gate() {
        let mut short = round("c1", "read_file", &"x".repeat(199), json!({}));
        short.extend(round("c2", "read_file", &"x".repeat(199), json!({})));
        assert_eq!(deduplicate_tool_results(&short).1, 0);

        let mut unicode = round("u1", "read_file", &"\u{20ac}".repeat(199), json!({}));
        unicode.extend(round("u2", "read_file", &"\u{20ac}".repeat(199), json!({})));
        assert!(unicode[1].content.len() > PRUNE_MIN_CHARS);
        assert_eq!(deduplicate_tool_results(&unicode).1, 0);

        let mut exact = round("e1", "read_file", &"y".repeat(PRUNE_MIN_CHARS), json!({}));
        exact.extend(round(
            "e2",
            "read_file",
            &"y".repeat(PRUNE_MIN_CHARS),
            json!({}),
        ));
        assert_eq!(deduplicate_tool_results(&exact).1, 1);
        assert_eq!(
            DUPLICATE_RESULT_STUB,
            "[Duplicate tool output \u{2014} same content as a more recent call]"
        );
        assert_eq!(
            SALVAGED_RESULT_STUB,
            "[Old tool output cleared to save context space]"
        );
    }

    fn request(contents: &[&str], active: bool) -> CodexPersistentRequest {
        CodexPersistentRequest {
            input: contents
                .iter()
                .map(|text| json!({"role": "user", "content": text}))
                .collect(),
            turn_id: Some("turn-1".to_owned()),
            active,
            side_request: false,
            delegate_depth: 0,
            model: Some("gpt-6.3-astra".to_owned()),
            system: None,
            tools: Vec::new(),
        }
    }

    fn catalog(instructions: &str) -> CodexPersistentCatalog {
        CodexPersistentCatalog::new(
            instructions,
            Some(CodexPersistentBudget::new(
                "Budget: work until done.",
                "Deadline: {{ deadline }}.",
                86_400,
                43_200,
            )),
        )
    }

    fn developer_texts(request: &CodexPersistentRequest) -> Vec<&str> {
        request
            .input
            .iter()
            .filter(|row| row.get("role").and_then(Value::as_str) == Some("developer"))
            .filter_map(|row| {
                row.get("content")?
                    .as_array()?
                    .first()?
                    .get("text")?
                    .as_str()
            })
            .collect()
    }

    #[test]
    fn projection_matches_dispatch_and_changes_neither_state_nor_saved_rows() {
        let base = request(&["hi"], true);
        let mut state = CodexPersistentTurnState {
            catalog: Some(catalog("Persistent text")),
            ..CodexPersistentTurnState::default()
        };
        let before = state.clone();
        let projected = project_codex_persistent_turn(&base, Some(&state), 100).unwrap();
        assert_eq!(state, before);
        let sent = apply_codex_persistent_turn(&base, &mut state, 100).unwrap();
        assert_eq!(projected, sent);
        assert_eq!(developer_texts(&sent).len(), 2);
        assert_eq!(project_codex_persistent_turn(&base, None, 100), None);
        let inactive = request(&["hi"], false);
        assert_eq!(
            project_codex_persistent_turn(&inactive, None, 100),
            Some(inactive)
        );

        let continued = CodexPersistentRequest {
            input: vec![
                base.input[0].clone(),
                json!({"type": "function_call", "call_id": "c", "name": "x"}),
                json!({"type": "function_call_output", "call_id": "c", "output": "ok"}),
            ],
            ..base.clone()
        };
        assert_eq!(
            project_codex_persistent_turn(&continued, Some(&state), 160),
            apply_codex_persistent_turn(&continued, &mut state, 160)
        );
        assert_eq!(developer_texts(&sent).len(), 2);
        let renewed = apply_codex_persistent_turn(&continued, &mut state, 43_300).unwrap();
        assert_eq!(developer_texts(&renewed).len(), 3);

        let new_turn = CodexPersistentRequest {
            turn_id: Some("turn-2".to_owned()),
            active: false,
            ..continued.clone()
        };
        let removed = apply_codex_persistent_turn(&new_turn, &mut state, 43_400).unwrap();
        let texts = developer_texts(&removed);
        assert_eq!(
            &texts[texts.len() - 2..],
            [PERSISTENT_REMOVAL_NOTICE, BUDGET_REMOVAL_NOTICE]
        );
    }

    #[test]
    fn typed_developer_items_mode_framing_deadline_and_notices_match_upstream() {
        let base = request(&["hi"], true);
        let mut state = CodexPersistentTurnState {
            catalog: Some(CodexPersistentCatalog::new(
                "Work until done.",
                Some(CodexPersistentBudget::new(
                    "Budget instructions.",
                    "Deadline: {{ deadline }}.",
                    86_400,
                    0,
                )),
            )),
            ..CodexPersistentTurnState::default()
        };
        let sent = apply_codex_persistent_turn(&base, &mut state, 0).unwrap();
        let texts = developer_texts(&sent);
        assert_eq!(texts.len(), 2);
        assert_eq!(
            texts[0],
            "<persistent_mode>\nWork until done.\n</persistent_mode>"
        );
        assert_eq!(
            texts[1],
            "<developer_instructions>Budget instructions.</developer_instructions>\n\nDeadline: 1970-01-02 00:00:00 UTC."
        );
        for row in sent
            .input
            .iter()
            .filter(|row| row.get("role").and_then(Value::as_str) == Some("developer"))
        {
            assert_eq!(row.get("type").and_then(Value::as_str), Some("message"));
            let content = row
                .get("content")
                .and_then(Value::as_array)
                .and_then(|items| items.first())
                .unwrap();
            assert_eq!(
                content.get("type").and_then(Value::as_str),
                Some("input_text")
            );
        }
        assert!(state.announced_refresh_interval().is_none());

        let budget = state
            .catalog
            .as_ref()
            .and_then(|catalog| catalog.budget.clone());
        state.catalog = Some(CodexPersistentCatalog::new("Replacement text.", budget));
        let replaced = apply_codex_persistent_turn(&base, &mut state, 10).unwrap();
        let replaced_texts = developer_texts(&replaced);
        assert!(replaced_texts.len() >= 3);
        assert!(
            replaced_texts
                .iter()
                .any(|text| text.starts_with(PERSISTENT_OPEN)
                    && text.contains(REPLACEMENT_NOTICE)
                    && text.contains("Replacement text."))
        );
    }

    #[test]
    fn rewritten_history_resends_full_context() {
        let first = request(&["one"], true);
        let mut state = CodexPersistentTurnState {
            catalog: Some(catalog("Persistent text")),
            ..CodexPersistentTurnState::default()
        };
        let sent = apply_codex_persistent_turn(&first, &mut state, 100).unwrap();
        assert_eq!(developer_texts(&sent).len(), 2);
        assert_eq!(state.ledger.len(), 1);

        let rewritten = request(&["summary", "continue"], true);
        let resent = apply_codex_persistent_turn(&rewritten, &mut state, 200).unwrap();
        assert_eq!(developer_texts(&resent).len(), 2);
        assert!(
            developer_texts(&resent)
                .iter()
                .any(|text| text.starts_with(PERSISTENT_OPEN))
        );
        assert_eq!(state.ledger.len(), 1);
    }

    #[test]
    fn zero_refresh_interval_never_renews_the_deadline() {
        let base = request(&["hi"], true);
        let mut state = CodexPersistentTurnState {
            catalog: Some(CodexPersistentCatalog::new(
                "Persistent text",
                Some(CodexPersistentBudget::new(
                    "Budget instructions.",
                    "Deadline: {{ deadline }}.",
                    86_400,
                    0,
                )),
            )),
            ..CodexPersistentTurnState::default()
        };
        let first = apply_codex_persistent_turn(&base, &mut state, 100).unwrap();
        assert_eq!(developer_texts(&first).len(), 2);
        assert_eq!(state.announced_refresh_interval(), None);
        let later = apply_codex_persistent_turn(&base, &mut state, 100_000).unwrap();
        assert_eq!(developer_texts(&later).len(), 2);
    }

    #[test]
    fn unchanged_budget_text_still_records_the_new_refresh_interval() {
        let base = request(&["hi"], true);
        let refreshing = || {
            CodexPersistentCatalog::new(
                "Persistent text",
                Some(CodexPersistentBudget::new(
                    "Budget instructions.",
                    "Deadline: {{ deadline }}.",
                    86_400,
                    43_200,
                )),
            )
        };
        let never_refreshes = || {
            CodexPersistentCatalog::new(
                "Persistent text",
                Some(CodexPersistentBudget::new(
                    "Budget instructions.",
                    "Deadline: {{ deadline }}.",
                    86_400,
                    0,
                )),
            )
        };
        let mut state = CodexPersistentTurnState {
            catalog: Some(refreshing()),
            ..CodexPersistentTurnState::default()
        };
        apply_codex_persistent_turn(&base, &mut state, 100).unwrap();
        assert_eq!(state.announced_refresh_interval(), Some(43_200));

        // The instructions and the deadline text are unchanged, so nothing new
        // is announced; the stale interval must still go.
        state.catalog = Some(never_refreshes());
        let sent = apply_codex_persistent_turn(&base, &mut state, 200).unwrap();
        assert_eq!(developer_texts(&sent).len(), 2);
        assert_eq!(state.ledger.len(), 1);
        assert_eq!(state.announced_refresh_interval(), None);

        // The same text announces a refreshing budget again.
        state.catalog = Some(refreshing());
        let sent = apply_codex_persistent_turn(&base, &mut state, 300).unwrap();
        assert_eq!(developer_texts(&sent).len(), 2);
        assert_eq!(state.ledger.len(), 1);
        assert_eq!(state.announced_refresh_interval(), Some(43_200));
    }

    #[test]
    fn clock_hints_leave_no_dangling_separator_or_empty_clause() {
        let no_tools: Vec<Value> = Vec::new();
        for (text, expected) in [
            ("Check clock.curr_time, then report.", "then report."),
            (
                "Check the build and check clock.curr_time before you stop",
                "Check the build",
            ),
            (
                "Keep going; use clock.curr_time to see what is left; then report.",
                "Keep going; then report.",
            ),
            (
                "Be thorough. Use clock.curr_time to check current time after long periods of thinking.",
                "Be thorough.",
            ),
            ("Check clock.curr_time.", ""),
        ] {
            assert_eq!(clock_wording(text, &no_tools), expected, "{text}");
        }

        let with_terminal = [json!({"type": "function", "name": "terminal"})];
        assert_eq!(
            clock_wording(
                "You can use clock.curr_time to check current time after long periods of thinking.",
                &with_terminal
            ),
            "You can run `date -u` to check current time after long periods of thinking."
        );
        let with_clock = [json!({"type": "clock"})];
        let hosted = "You can use clock.curr_time to check current time.";
        assert_eq!(clock_wording(hosted, &with_clock), hosted);
    }

    #[test]
    fn instructions_render_cleanly_without_a_clock_or_terminal_tool() {
        const CLOCK: &str =
            "You can use clock.curr_time to check current time after long periods of thinking.";
        let budget = CodexPersistentBudget::new(
            format!("# Instructions\n\nBe thorough within that time budget. {CLOCK}"),
            "The task deadline is {{ deadline }}.",
            86_400,
            0,
        );
        for tools in [
            Vec::new(),
            vec![json!({"type": "function", "name": "read_file", "parameters": {}})],
        ] {
            let base = CodexPersistentRequest {
                tools,
                ..request(&["hi"], true)
            };
            let mut state = CodexPersistentTurnState {
                catalog: Some(CodexPersistentCatalog::new(
                    "Catalog persistent text.",
                    Some(budget.clone()),
                )),
                ..CodexPersistentTurnState::default()
            };
            let sent = apply_codex_persistent_turn(&base, &mut state, 0).unwrap();
            let texts = developer_texts(&sent);
            assert_eq!(texts.len(), 2);
            assert_eq!(
                texts[0],
                "<persistent_mode>\nCatalog persistent text.\n</persistent_mode>"
            );
            assert_eq!(
                texts[1],
                "<developer_instructions># Instructions\n\nBe thorough within that time budget.\
                 </developer_instructions>\n\nThe task deadline is 1970-01-02 00:00:00 UTC."
            );
            assert!(!texts[1].contains("clock.curr_time"));
        }
    }

    #[test]
    fn inline_clock_hints_are_cut_without_the_rest_of_their_sentence() {
        let mut state = CodexPersistentTurnState {
            catalog: Some(CodexPersistentCatalog::new(
                "Keep going; check clock.curr_time; then report.",
                Some(CodexPersistentBudget::new(
                    "Budget instructions.",
                    "Deadline: {{ deadline }}; check clock.curr_time.",
                    86_400,
                    0,
                )),
            )),
            ..CodexPersistentTurnState::default()
        };
        let sent = apply_codex_persistent_turn(&request(&["hi"], true), &mut state, 0).unwrap();
        let texts = developer_texts(&sent);
        assert_eq!(texts.len(), 2);
        assert_eq!(
            texts[0],
            "<persistent_mode>\nKeep going; then report.\n</persistent_mode>"
        );
        assert!(
            texts[1].ends_with("\n\nDeadline: 1970-01-02 00:00:00 UTC."),
            "{}",
            texts[1]
        );
        assert!(!texts[1].contains("clock.curr_time"));
    }

    /// Project, then dispatch, one request; returns the developer texts sent.
    fn step(
        state: &mut CodexPersistentTurnState,
        request: &CodexPersistentRequest,
        now: u64,
    ) -> Vec<String> {
        let before = state.clone();
        let projected = project_codex_persistent_turn(request, Some(&*state), now);
        assert_eq!(*state, before, "projection changed dispatch state");
        let sent = apply_codex_persistent_turn(request, state, now).unwrap();
        assert_eq!(projected.as_ref(), Some(&sent));
        developer_texts(&sent)
            .into_iter()
            .map(str::to_owned)
            .collect()
    }

    #[test]
    fn projection_is_what_the_next_request_sends_and_changes_nothing() {
        let mut state = CodexPersistentTurnState {
            catalog: Some(catalog("Persistent text")),
            ..CodexPersistentTurnState::default()
        };
        let first = request(&["one"], true);
        assert_eq!(step(&mut state, &first, 100).len(), 2);

        let continued = CodexPersistentRequest {
            input: vec![
                first.input[0].clone(),
                json!({"type": "function_call", "call_id": "c", "name": "x", "arguments": "{}"}),
                json!({"type": "function_call_output", "call_id": "c", "output": "ok"}),
            ],
            ..first.clone()
        };
        assert_eq!(step(&mut state, &continued, 160).len(), 2);
        assert_eq!(step(&mut state, &continued, 43_300).len(), 3);

        let next_turn = CodexPersistentRequest {
            input: vec![
                continued.input.clone(),
                vec![
                    json!({"role": "assistant", "content": "done"}),
                    json!({"role": "user", "content": "next"}),
                ],
            ]
            .concat(),
            turn_id: Some("turn-2".to_owned()),
            ..continued.clone()
        };
        assert_eq!(step(&mut state, &next_turn, 43_400).len(), 4);

        let back_to_max = CodexPersistentRequest {
            input: vec![
                next_turn.input.clone(),
                vec![
                    json!({"role": "assistant", "content": "done"}),
                    json!({"role": "user", "content": "back to max"}),
                ],
            ]
            .concat(),
            turn_id: Some("turn-3".to_owned()),
            active: false,
            ..next_turn.clone()
        };
        let texts = step(&mut state, &back_to_max, 43_500);
        assert_eq!(texts.len(), 6);
        assert_eq!(texts[4], PERSISTENT_REMOVAL_NOTICE);
        assert_eq!(texts[5], BUDGET_REMOVAL_NOTICE);

        // Which updates survive rewritten history is for dispatch to decide:
        // the projection prices every update the ledger still holds.
        let compacted = CodexPersistentRequest {
            turn_id: Some("turn-3".to_owned()),
            ..request(&["summary", "continue"], true)
        };
        let before = state.clone();
        let priced = project_codex_persistent_turn(&compacted, Some(&state), 43_500).unwrap();
        assert_eq!(state, before);
        let sent = apply_codex_persistent_turn(&compacted, &mut state, 43_500).unwrap();
        let priced_texts = developer_texts(&priced).len();
        let sent_texts = developer_texts(&sent).len();
        assert!(
            priced_texts > sent_texts,
            "projection priced {priced_texts} developer rows, dispatch sent {sent_texts}"
        );
        assert_eq!(sent_texts, 2);
    }

    #[test]
    fn persistent_context_counts_before_skipping_a_running_summary() {
        let base = request(&["history"], true);
        let state = CodexPersistentTurnState {
            catalog: Some(catalog(&"Work until done. ".repeat(400))),
            ..CodexPersistentTurnState::default()
        };
        let projected = project_codex_persistent_turn(&base, Some(&state), 100).unwrap();
        let base_tokens = projected_request_tokens(&base);
        let full_tokens = projected_request_tokens(&projected);
        let added = full_tokens - base_tokens;
        assert!(added > 1_000);
        assert!(projected_request_fits(
            Some(full_tokens),
            full_tokens + added,
            0
        ));
        assert!(!should_wait_for_running_summary(
            Some(full_tokens),
            full_tokens + added,
            0
        ));
        assert!(should_wait_for_running_summary(
            Some(full_tokens),
            base_tokens + added / 2,
            0
        ));
        assert!(should_wait_for_running_summary(None, usize::MAX, 0));
        assert!(projected_request_fits(Some(10), 20, 10));
        assert!(!projected_request_fits(Some(11), 20, 10));
        assert!(!projected_request_fits(Some(usize::MAX), usize::MAX, 1));
    }

    #[test]
    fn tool_schemas_model_and_system_are_part_of_the_projection() {
        let base = request(&["history"], true);
        let base_tokens = projected_request_tokens(&base);
        let with_schemas = CodexPersistentRequest {
            tools: vec![json!({
                "type": "function",
                "name": "massive_tool",
                "description": "x".repeat(40_000),
                "parameters": {"type": "object", "properties": {}},
            })],
            system: Some("system instruction ".repeat(2_000)),
            ..base.clone()
        };
        let full_tokens = projected_request_tokens(&with_schemas);
        assert!(full_tokens > base_tokens + 10_000);
        assert!(should_wait_for_running_summary(
            Some(full_tokens),
            full_tokens.saturating_sub(1),
            0
        ));
        assert!(!should_wait_for_running_summary(
            Some(full_tokens),
            full_tokens + 1,
            0
        ));
    }

    #[test]
    fn side_requests_and_restricted_children_project_only_their_own_context() {
        let state = CodexPersistentTurnState {
            catalog: Some(catalog("Persistent text")),
            ..CodexPersistentTurnState::default()
        };
        let side = CodexPersistentRequest {
            side_request: true,
            ..request(&["side"], true)
        };
        assert_eq!(project_codex_persistent_turn(&side, None, 100), Some(side));
        let child = CodexPersistentRequest {
            delegate_depth: 1,
            ..request(&["child"], true)
        };
        let projected = project_codex_persistent_turn(&child, Some(&state), 100).unwrap();
        let texts = developer_texts(&projected);
        assert_eq!(texts.len(), 1);
        assert!(texts[0].contains("Persistent text"));
        assert!(!texts[0].contains("Budget"));
    }

    #[test]
    fn persistent_debug_output_redacts_request_and_summary_content() {
        let state = CodexPersistentTurnState {
            catalog: Some(catalog("sensitive summary")),
            ..CodexPersistentTurnState::default()
        };
        let request = CodexPersistentRequest {
            turn_id: Some("private-turn".to_owned()),
            ..request(&["private transcript"], true)
        };
        let state_debug = format!("{state:?}");
        let request_debug = format!("{request:?}");
        assert!(!state_debug.contains("sensitive summary"));
        assert!(!request_debug.contains("private transcript"));
        assert!(!request_debug.contains("private-turn"));
        assert!(state_debug.contains("[REDACTED]"));
    }
}
