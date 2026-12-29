//! Provider-overflow prune-first recovery.
//!
//! A provider's context-length rejection is answered by the deterministic tool-result prune the
//! summary pass would perform, before any summary call. The pass preserves the pending incomplete
//! tool round, signed replay rows, and the protected head; archives every shortened original
//! byte-for-byte; commits under a session lease with a fenced revision check; re-prices usage
//! anchors; and resends only when the rebuilt request fits. Otherwise recovery falls back to the
//! summary pass.
//!
//! The module is pure Rust and deterministic: archives live in an in-memory store, time is a
//! caller-supplied tick, and no filesystem, network, or process state is touched.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, MutexGuard, PoisonError};

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Rough characters per token used by every budget conversion.
pub const CHARS_PER_TOKEN: usize = 4;

/// Smallest tool body the deterministic prune may shorten.
pub const MIN_PRUNE_CHARS: usize = 200;

/// Placeholder for a tool result already cleared by context management.
pub const PRUNED_TOOL_PLACEHOLDER: &str = "[Old tool output cleared to save context space]";

/// Separator between a prune stub and the display path of its archived original.
///
/// The separator is written with a Unicode escape so the source stays free of the literal
/// character while the runtime text matches the protocol exactly.
pub const ARCHIVE_POINTER_SEP: &str = " \u{2014} full result: ";

/// Suffix carrying the skill safety rule, appended at most once to a prune result.
pub const SKILL_SAFETY_SUFFIX: &str = "\n\n## Skill Safety Rule\nA skill placeholder containing `[SKILL_PRUNED]` lost its content in context compression and is inaccessible \u{2014} reload it with skill_view(name='...') before acting on anything that depends on it. After reloading, ignore any remaining `[SKILL_PRUNED]` markers for that same skill; they are historical artifacts of earlier compactions.";

/// Largest prompt size a provider error may quote and still be trusted.
pub const MAX_QUOTED_PROMPT_TOKENS: usize = 100_000_000;

/// Hard floor of verbatim recent rows when a tail token budget is exhausted.
pub const MAX_TAIL_MESSAGE_FLOOR: usize = 8;

/// Newest rows the tail pressure pass always keeps verbatim.
pub const PRESSURE_KEEP_RECENT_MESSAGES: usize = 3;

/// Tail share of the context window, as a percentage, used as the pressure ceiling.
pub const TAIL_MAX_CONTEXT_FRACTION_PERCENT: usize = 20;

const TAIL_SOFT_OVERRUN_NUMERATOR: usize = 3;
const TAIL_SOFT_OVERRUN_DENOMINATOR: usize = 2;
const MESSAGE_BUDGET_OVERHEAD: usize = 10;
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
const SKILL_VIEW_TOOL: &str = "skill_view";
const SKILL_PRUNE_RECENT_WINDOW: usize = 10;
const MAX_PROTECTED_SKILL_CANDIDATES: usize = 256;
const MAX_TAIL_USER_SCAN_BYTES: usize = 512 * 1024;
const DUPLICATE_TOOL_RESULT_STUB: &str =
    "[Duplicate tool output \u{2014} same content as a more recent call]";

/// Role of one transcript row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// System prompt row.
    System,
    /// User row.
    User,
    /// Assistant row, possibly carrying tool calls.
    Assistant,
    /// Tool result row.
    Tool,
}

impl Role {
    /// Lower-case wire name of the role.
    #[must_use]
    pub const fn wire_name(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

/// Whether the recovery flow may use the deterministic built-in engine.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EngineKind {
    /// Built-in deterministic prune is available.
    #[default]
    BuiltIn,
    /// A plugin engine owns history; the flow falls back to the summary pass.
    Plugin,
}

/// Whether a checkpoint must precede any durable history rewrite.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CheckpointGate {
    /// No checkpoint gate is armed.
    #[default]
    Off,
    /// The summary pass must checkpoint first; the prune is skipped.
    Required,
}

/// Whether the live transcript is bound to a durable session row.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SessionBinding {
    /// A durable row exists, so originals have somewhere to be archived.
    #[default]
    Bound,
    /// No durable row exists; the prune is skipped because originals would live nowhere else.
    Detached,
}

/// What the overflow recovery flow does after the prune attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverflowPruneAction {
    /// The rebuilt request fits; resend it without a summary call.
    Resend,
    /// Fall back to the summary pass.
    Summarize,
}

/// Why the overflow recovery flow fell back to the summary pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverflowSummarizeReason {
    /// The engine is not the built-in deterministic implementation.
    NotBuiltInEngine,
    /// `compression.checkpoint_required` is armed.
    CheckpointRequired,
    /// Another writer holds the session compression lease.
    LockHeld,
    /// The transcript has no durable session row to archive originals into.
    NoSessionStore,
    /// Nothing in the transcript was eligible for a deterministic stub.
    NothingEligible,
    /// The pruned candidate still projected at or above the threshold.
    PruneWouldNotFit,
    /// Every archive write failed, or the reclaim was zero.
    ArchiveFailed,
    /// Another compaction won the fenced commit.
    CommitConflict,
}

/// Why the low-level prune refused to return rewritten rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PruneRefusal {
    /// The transcript has no durable session row to archive originals into.
    NoSessionStore,
    /// Nothing in the transcript was eligible for a deterministic stub.
    NothingEligible,
    /// Every candidate archive write failed.
    ArchiveFailed,
    /// The re-checked reclaim fell below the one-token overflow floor.
    ReclaimBelowMinimum,
    /// The caller's fit test refused the archived candidate.
    FitRejected,
    /// The fenced revision check found another committed generation.
    CommitConflict,
}

/// One tool call carried by an assistant row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    /// Provider-assigned call identifier.
    pub id: String,
    /// Tool name.
    pub name: String,
    /// Raw JSON argument text.
    pub arguments: String,
}

impl ToolCall {
    /// Construct a tool call from owned or borrowed text.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            arguments: arguments.into(),
        }
    }
}

/// One provider-visible transcript row.
#[allow(clippy::similar_names)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PruneRow {
    /// Row role.
    pub role: Role,
    /// Provider-visible text body.
    pub content: String,
    /// Result pairing identifier on a tool row.
    pub tool_call_id: Option<String>,
    /// Calls carried by an assistant row.
    pub tool_calls: Vec<ToolCall>,
    /// Whether the row carries provider-signed thinking.
    pub signed_thinking: bool,
    /// Whether the row carries encrypted reasoning replay items.
    pub encrypted_reasoning: bool,
}

impl PruneRow {
    /// Construct a row with empty pairing and replay fields.
    #[must_use]
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            tool_call_id: None,
            tool_calls: Vec::new(),
            signed_thinking: false,
            encrypted_reasoning: false,
        }
    }

    /// Construct a system row.
    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self::new(Role::System, content)
    }

    /// Construct a user row.
    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self::new(Role::User, content)
    }

    /// Construct an assistant row.
    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(Role::Assistant, content)
    }

    /// Construct an assistant row carrying tool calls.
    #[must_use]
    pub fn assistant_with_calls(content: impl Into<String>, tool_calls: Vec<ToolCall>) -> Self {
        let mut row = Self::assistant(content);
        row.tool_calls = tool_calls;
        row
    }

    /// Construct an assistant row carrying signed thinking.
    #[must_use]
    pub fn assistant_signed(content: impl Into<String>) -> Self {
        let mut row = Self::assistant(content);
        row.signed_thinking = true;
        row
    }

    /// Construct an assistant row carrying encrypted reasoning replay items.
    #[must_use]
    pub fn assistant_encrypted(content: impl Into<String>) -> Self {
        let mut row = Self::assistant(content);
        row.encrypted_reasoning = true;
        row
    }

    /// Construct a tool result row.
    #[must_use]
    pub fn tool(content: impl Into<String>, tool_call_id: impl Into<String>) -> Self {
        let mut row = Self::new(Role::Tool, content);
        row.tool_call_id = Some(tool_call_id.into());
        row
    }
}

/// Whether a code point is counted at roughly one token by the CJK-dense estimator.
const fn is_cjk_dense(character: char) -> bool {
    matches!(
        character,
        '\u{1100}'..='\u{11ff}'
            | '\u{2e80}'..='\u{9fff}'
            | '\u{a960}'..='\u{a97f}'
            | '\u{ac00}'..='\u{d7af}'
            | '\u{f900}'..='\u{faff}'
            | '\u{ff00}'..='\u{ffef}'
    )
}

/// Rough token estimate for one text.
///
/// Deterministic and tokenizer-free: ASCII text costs one token per four bytes, rounded up. A
/// CJK-dense code point costs one token; every other non-ASCII character is priced by its UTF-8 byte
/// length and the residual bytes are rounded up once per text. The function never reads configuration,
/// clocks, or provider metadata, so equal text always returns the same value. Message lists price the
/// JSON wire shadow from `row_wire_text`, which keeps structural and escaping overhead visible.
#[must_use]
pub fn estimate_tokens_rough(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    if text.is_ascii() {
        return text.len().div_ceil(CHARS_PER_TOKEN);
    }
    let mut dense = 0usize;
    let mut rest_bytes = 0usize;
    for character in text.chars() {
        if is_cjk_dense(character) {
            dense = dense.saturating_add(1);
        } else {
            rest_bytes = rest_bytes.saturating_add(character.len_utf8());
        }
    }
    dense.saturating_add(rest_bytes.div_ceil(CHARS_PER_TOKEN))
}

/// Deterministic JSON shadow of the provider-visible parts of one row.
///
/// The estimator prices this text, not the internal [`PruneRow`] shape. JSON mirrors the serialized
/// wire representation closely, so quoting and structural characters are charged instead of being
/// hidden by an ad-hoc delimiter join. Tool-call arguments are embedded as JSON when they parse and
/// as a string otherwise. Signed and encrypted replay markers stay represented even though their
/// opaque payloads are not carried here. The same row always produces byte-identical text.
fn row_wire_text(row: &PruneRow) -> String {
    let mut shadow = serde_json::Map::new();
    shadow.insert(
        String::from("role"),
        Value::String(row.role.wire_name().to_owned()),
    );
    shadow.insert(String::from("content"), Value::String(row.content.clone()));
    if let Some(id) = &row.tool_call_id {
        shadow.insert(String::from("tool_call_id"), Value::String(id.clone()));
    }
    if !row.tool_calls.is_empty() {
        let calls = row
            .tool_calls
            .iter()
            .map(|call| {
                let mut wire_call = serde_json::Map::new();
                wire_call.insert(String::from("id"), Value::String(call.id.clone()));
                wire_call.insert(String::from("name"), Value::String(call.name.clone()));
                let arguments = serde_json::from_str::<Value>(&call.arguments)
                    .unwrap_or_else(|_| Value::String(call.arguments.clone()));
                wire_call.insert(String::from("arguments"), arguments);
                Value::Object(wire_call)
            })
            .collect();
        shadow.insert(String::from("tool_calls"), Value::Array(calls));
    }
    if row.signed_thinking {
        shadow.insert(String::from("signed_thinking"), Value::Bool(true));
    }
    if row.encrypted_reasoning {
        shadow.insert(String::from("encrypted_reasoning"), Value::Bool(true));
    }
    Value::Object(shadow).to_string()
}

/// Rough token estimate for one transcript list.
#[must_use]
pub fn estimate_messages_tokens_rough(rows: &[PruneRow]) -> usize {
    let mut total = 0usize;
    for row in rows {
        total = total.saturating_add(estimate_tokens_rough(&row_wire_text(row)));
    }
    total
}

/// Per-row token price used by the tail-protection budget walk.
#[must_use]
pub fn estimate_message_budget_tokens(row: &PruneRow) -> usize {
    let mut tokens = estimate_tokens_rough(&row.content).saturating_add(MESSAGE_BUDGET_OVERHEAD);
    for call in &row.tool_calls {
        tokens = tokens
            .saturating_add(estimate_tokens_rough(&call.id))
            .saturating_add(estimate_tokens_rough(&call.name))
            .saturating_add(estimate_tokens_rough(&call.arguments));
    }
    if row.signed_thinking {
        tokens = tokens.saturating_add(estimate_tokens_rough("signed reasoning"));
    }
    if row.encrypted_reasoning {
        tokens = tokens.saturating_add(estimate_tokens_rough("encrypted reasoning"));
    }
    tokens
}

/// Per-list token price used by the tail-protection budget walk.
#[must_use]
pub fn estimate_messages_budget_tokens(rows: &[PruneRow]) -> usize {
    let mut total = 0usize;
    for row in rows {
        total = total.saturating_add(estimate_message_budget_tokens(row));
    }
    total
}

fn parse_number_slice(slice: &str) -> Option<usize> {
    if !slice.as_bytes().first().is_some_and(u8::is_ascii_digit) {
        return None;
    }
    let mut raw = 0u64;
    for byte in slice.bytes() {
        if byte == b',' {
            continue;
        }
        if !byte.is_ascii_digit() {
            return None;
        }
        raw = raw
            .checked_mul(10)?
            .checked_add(u64::from(byte.saturating_sub(b'0')))?;
    }
    let value = usize::try_from(raw).ok()?;
    if !(1..=MAX_QUOTED_PROMPT_TOKENS).contains(&value) {
        return None;
    }
    Some(value)
}

fn parse_number_at(text: &str, start: usize) -> Option<(usize, usize)> {
    if start > text.len() {
        return None;
    }
    let bytes = text.as_bytes();
    let mut index = start;
    while index < bytes.len() && bytes[index].is_ascii_whitespace() {
        index = index.saturating_add(1);
    }
    let mut raw = 0u64;
    let mut saw_digit = false;
    while index < bytes.len() {
        let byte = bytes[index];
        if byte.is_ascii_digit() {
            saw_digit = true;
            raw = raw
                .checked_mul(10)?
                .checked_add(u64::from(byte.saturating_sub(b'0')))?;
            index = index.saturating_add(1);
        } else if byte == b',' && saw_digit {
            index = index.saturating_add(1);
        } else {
            break;
        }
    }
    if !saw_digit {
        return None;
    }
    let value = usize::try_from(raw).ok()?;
    if !(1..=MAX_QUOTED_PROMPT_TOKENS).contains(&value) {
        return None;
    }
    Some((value, index))
}

/// Normalize provider prose so every run of ASCII whitespace is one space and whitespace before a
/// colon disappears. Provider wording varies in spacing without changing the quoted number.
fn normalize_overflow_message(text: &str) -> String {
    let lowered = text.to_ascii_lowercase();
    let mut normalized = String::with_capacity(lowered.len());
    let mut pending_space = false;
    for character in lowered.chars() {
        if character.is_ascii_whitespace() {
            pending_space = true;
            continue;
        }
        if character == ':' {
            while normalized.ends_with(' ') {
                normalized.pop();
            }
            pending_space = false;
            normalized.push(':');
            continue;
        }
        if pending_space && !normalized.is_empty() {
            normalized.push(' ');
        }
        pending_space = false;
        normalized.push(character);
    }
    normalized
}

fn quoted_after(haystack: &str, anchor: &str, suffixes: &[&str]) -> Option<usize> {
    let mut search_start = 0usize;
    while let Some(relative) = haystack.get(search_start..)?.find(anchor) {
        let number_start = search_start
            .saturating_add(relative)
            .saturating_add(anchor.len());
        if let Some((value, end)) = parse_number_at(haystack, number_start) {
            let rest = haystack.get(end..).unwrap_or("");
            let rest = rest.trim_start();
            if suffixes.iter().any(|suffix| rest.starts_with(suffix)) {
                return Some(value);
            }
        }
        search_start = number_start;
        if search_start >= haystack.len() {
            break;
        }
    }
    None
}

fn quoted_before_in_messages(haystack: &str) -> Option<usize> {
    let anchor = " in the messages";
    let anchor_start = haystack.find(anchor)?;
    let bytes = haystack.as_bytes();
    let mut number_end = anchor_start;
    while number_end > 0 && bytes[number_end - 1].is_ascii_whitespace() {
        number_end = number_end.saturating_sub(1);
    }
    let mut number_start = number_end;
    while number_start > 0
        && (bytes[number_start - 1].is_ascii_digit() || bytes[number_start - 1] == b',')
    {
        number_start = number_start.saturating_sub(1);
    }
    if number_start == number_end {
        return None;
    }
    let mut paren = number_start;
    while paren > 0 && bytes[paren - 1].is_ascii_whitespace() {
        paren = paren.saturating_sub(1);
    }
    if paren == 0 || bytes[paren - 1] != b'(' {
        return None;
    }
    parse_number_slice(haystack.get(number_start..number_end)?)
}

/// The prompt size a provider overflow error quotes, never the maximum it names.
///
/// Four provider shapes are recognized: `prompt is too long: N tokens > M maximum`,
/// `input length and max_tokens exceed context limit: N + K > M`,
/// `messages resulted in N tokens`, and `(N in the messages, K in the completion)`.
/// Matching tolerates any run of ASCII whitespace between words and optional whitespace before a
/// colon. A value outside `1..=MAX_QUOTED_PROMPT_TOKENS` is ignored, so a malformed or hostile
/// number cannot inflate the rejected request.
#[must_use]
pub fn quoted_prompt_tokens(error_message: &str) -> usize {
    let lowered = normalize_overflow_message(error_message);
    if let Some(value) = quoted_after(&lowered, "prompt is too long:", &["token >", "tokens >"]) {
        return value;
    }
    if let Some(value) = quoted_after(&lowered, "prompt too long:", &["token >", "tokens >"]) {
        return value;
    }
    if let Some(value) = quoted_after(&lowered, "exceed context limit:", &["+"]) {
        return value;
    }
    if let Some(value) = quoted_after(&lowered, "messages resulted in ", &["token", "tokens"]) {
        return value;
    }
    quoted_before_in_messages(&lowered).unwrap_or(0)
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    text.chars().take(max_chars).collect()
}

fn elide_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    let keep = max_chars.saturating_sub(3);
    let mut out: String = text.chars().take(keep).collect();
    out.push_str("...");
    out
}

/// Format an integer with comma thousand separators.
#[must_use]
pub fn format_count(value: usize) -> String {
    let digits = value.to_string();
    let length = digits.len();
    let mut formatted = String::with_capacity(length.saturating_add(length.div_ceil(3)));
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && length.saturating_sub(index).is_multiple_of(3) {
            formatted.push(',');
        }
        formatted.push(digit);
    }
    formatted
}

/// Remove an attached skill safety rule from a prune result.
#[must_use]
pub fn without_skill_safety_rule(content: &str) -> String {
    content.replace(SKILL_SAFETY_SUFFIX, "")
}

/// Whether a body is a prune stub that names its archived original.
#[must_use]
pub fn has_archive_pointer(content: &str) -> bool {
    let text = content.strip_suffix(SKILL_SAFETY_SUFFIX).unwrap_or(content);
    if text.chars().count() >= 2_000 {
        return false;
    }
    let Some((_, pointer)) = text.rsplit_once(ARCHIVE_POINTER_SEP) else {
        return false;
    };
    if pointer.is_empty() || pointer.contains('\n') || pointer.contains('\r') {
        return false;
    }
    if !pointer.contains("cache/pruned/") {
        return false;
    }
    let name = pointer.rsplit('/').next().unwrap_or(pointer);
    !name.is_empty()
        && name.chars().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '_' | '-' | '.')
        })
}

/// Whether a body already has one of the trusted compact stub shapes.
#[must_use]
pub fn is_stub_content(content: &str) -> bool {
    let text = content.strip_suffix(SKILL_SAFETY_SUFFIX).unwrap_or(content);
    if has_archive_pointer(text) {
        return true;
    }
    if !text.starts_with('[') || text.chars().count() >= 400 {
        return false;
    }
    text.starts_with("[Duplicate tool output")
        || text.starts_with("[screenshot removed")
        || text.contains(" chars)")
        || text.contains(" chars result)")
        || text.contains(" -> exit ")
        || text.contains("did not run")
        || text.contains("FAILED")
}

/// Whether a body is a generated one-line summary stub rather than a raw tool result.
fn is_summary_stub(content: &str) -> bool {
    content.starts_with('[')
        && content.chars().count() < 400
        && (content.contains(" chars)") || content.contains(" chars result)"))
}

/// Whether a tool body may still be shortened by the deterministic prune.
#[must_use]
pub fn is_demotable_text(content: &str, min_chars: usize) -> bool {
    content.chars().count() > min_chars
        && content != PRUNED_TOOL_PLACEHOLDER
        && !content.starts_with("[Duplicate tool output")
        && !content.starts_with("[screenshot removed")
        && !is_stub_content(content)
}

fn json_object(text: &str) -> Option<Value> {
    let value = serde_json::from_str::<Value>(text).ok()?;
    value.is_object().then_some(value)
}

fn json_arg(args: &str, key: &str) -> Option<String> {
    let value = json_object(args)?;
    let field = value.get(key)?;
    if field.is_null() {
        return None;
    }
    Some(
        field
            .as_str()
            .map_or_else(|| field.to_string(), str::to_owned),
    )
}

fn json_arg_text(args: &str, key: &str, default: &str) -> String {
    json_arg(args, key).unwrap_or_else(|| default.to_owned())
}

fn value_preview(value: &Value, max_chars: usize) -> String {
    let text = value
        .as_str()
        .map_or_else(|| value.to_string(), str::to_owned);
    let joined = text.lines().collect::<Vec<_>>().join(" ");
    truncate_chars(&joined, max_chars)
}

fn stub_arguments(args: &str) -> String {
    let Some(Value::Object(fields)) = json_object(args) else {
        return String::new();
    };
    let mut result = String::new();
    for (key, value) in &fields {
        result.push(' ');
        result.push_str(key);
        result.push('=');
        result.push_str(&value_preview(value, 40));
        if result.chars().count() >= 120 {
            return truncate_chars(&result, 120);
        }
    }
    result
}

fn failure_suffix(content: &str) -> String {
    let Some(Value::Object(fields)) = json_object(content) else {
        return String::new();
    };
    if let Some(error) = fields
        .get("error")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
    {
        let preview = error.split_whitespace().collect::<Vec<_>>().join(" ");
        let preview = truncate_chars(&preview, 80);
        if preview.is_empty() {
            return String::from(" FAILED");
        }
        return format!(" FAILED: {preview}");
    }
    if fields.get("success").and_then(Value::as_bool) == Some(false) {
        return String::from(" FAILED");
    }
    String::new()
}

fn tool_output_text(tool_name: &str, content: &str) -> String {
    if tool_name != "terminal" && tool_name != "execute_code" {
        return content.to_owned();
    }
    let Some(Value::Object(fields)) = json_object(content) else {
        return content.to_owned();
    };
    let mut parts: Vec<&str> = Vec::new();
    for key in ["output", "stdout", "result", "text"] {
        if let Some(text) = fields.get(key).and_then(Value::as_str) {
            parts.push(text);
        }
    }
    if parts.is_empty() {
        content.to_owned()
    } else {
        parts.join("\n")
    }
}

fn terminal_stub(args: &str, content: &str) -> String {
    let command = json_arg_text(args, "command", "");
    let command = command.lines().collect::<Vec<_>>().join(" ");
    let command = elide_chars(&command, 80);
    let object = json_object(content);
    if object
        .as_ref()
        .and_then(|value| value.get("executed"))
        .and_then(Value::as_bool)
        == Some(false)
    {
        let reason = object
            .as_ref()
            .and_then(|value| value.get("error"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let reason = reason.split_whitespace().collect::<Vec<_>>().join(" ");
        let stub = format!("[terminal] did not run `{command}`");
        let room = MIN_PRUNE_CHARS
            .saturating_sub(1)
            .saturating_sub(stub.chars().count())
            .saturating_sub(3);
        if !reason.is_empty() && room >= 20 {
            return format!("{stub} | {}", truncate_chars(&reason, room));
        }
        return stub;
    }
    let exit_code = match object
        .as_ref()
        .and_then(|value| value.get("exit_code"))
        .and_then(Value::as_i64)
    {
        Some(code) => code.to_string(),
        None => String::from("?"),
    };
    let output_text = object
        .as_ref()
        .and_then(|value| value.get("output"))
        .and_then(Value::as_str);
    let fallback = tool_output_text("terminal", content);
    let fallback_count = if fallback.trim().is_empty() {
        0
    } else {
        fallback.matches('\n').count().saturating_add(1)
    };
    let line_count = output_text.map_or(fallback_count, |text| text.lines().count());
    let plural = if line_count == 1 { "line" } else { "lines" };
    let mut stub =
        format!("[terminal] ran `{command}` -> exit {exit_code}, {line_count} {plural} output");
    let last = output_text.and_then(|text| {
        text.lines()
            .rev()
            .find(|line| !line.trim().is_empty())
            .map(str::trim)
    });
    if exit_code != "?"
        && exit_code != "0"
        && let Some(last) = last
    {
        let room = 120.min(
            MIN_PRUNE_CHARS
                .saturating_sub(1)
                .saturating_sub(stub.chars().count())
                .saturating_sub(9),
        );
        if room >= 20 {
            stub.push_str(" | last: ");
            stub.push_str(&truncate_chars(last, room));
        }
    }
    stub
}

fn read_file_stub(args: &str, content: &str) -> String {
    let path = json_arg_text(args, "path", "?");
    let offset = json_arg_text(args, "offset", "1");
    let chars = format_count(content.chars().count());
    let suffix = failure_suffix(content);
    format!("[read_file] read {path} from line {offset} ({chars} chars){suffix}")
}

fn write_file_stub(args: &str, content: &str) -> String {
    let path = json_arg_text(args, "path", "?");
    let suffix = failure_suffix(content);
    if !suffix.is_empty() {
        return format!("[write_file] {path}{suffix}");
    }
    let written = json_arg(args, "content")
        .filter(|text| !text.is_empty())
        .map_or_else(
            || String::from("?"),
            |text| text.matches('\n').count().saturating_add(1).to_string(),
        );
    format!("[write_file] wrote to {path} ({written} lines)")
}

fn search_stub(args: &str, content: &str) -> String {
    let target = json_arg_text(args, "target", "content");
    let pattern = json_arg_text(args, "pattern", "?");
    let path = json_arg_text(args, "path", ".");
    let payload = json_object(content);
    let count = match payload
        .as_ref()
        .and_then(|value| value.get("total_count"))
        .and_then(Value::as_u64)
    {
        Some(value) => value.to_string(),
        None => String::from("?"),
    };
    let lower = payload
        .as_ref()
        .and_then(|value| value.get("total_count_is_lower_bound"))
        .and_then(Value::as_bool)
        == Some(true);
    let count = if lower {
        format!("at least {count}")
    } else {
        count
    };
    let suffix = if payload
        .as_ref()
        .and_then(|value| value.get("truncated"))
        .and_then(Value::as_bool)
        == Some(true)
    {
        " (truncated)"
    } else {
        ""
    };
    format!("[search_files] {target} search for '{pattern}' in {path} -> {count} matches{suffix}")
}

fn patch_stub(args: &str, content: &str) -> String {
    let shape = json_arg_text(args, "shape", "replace");
    let path = json_arg_text(args, "path", "?");
    let chars = format_count(content.chars().count());
    let suffix = failure_suffix(content);
    format!("[patch] {shape} in {path} ({chars} chars result){suffix}")
}

fn execute_code_stub(args: &str, content: &str) -> String {
    let code = json_arg_text(args, "code", "");
    let preview = elide_chars(&code.replace('\n', " "), 60);
    let output = tool_output_text("execute_code", content);
    let line_count = if output.trim().is_empty() {
        0
    } else {
        output.matches('\n').count().saturating_add(1)
    };
    format!("[execute_code] `{preview}` ({line_count} lines output)")
}

fn web_search_stub(args: &str, content: &str) -> String {
    let query = json_arg_text(args, "query", "?");
    let chars = format_count(content.chars().count());
    let suffix = failure_suffix(content);
    format!("[web_search] query='{query}' ({chars} chars result){suffix}")
}

fn web_extract_stub(args: &str, content: &str) -> String {
    let urls = json_object(args)
        .and_then(|value| value.get("urls").and_then(Value::as_array).cloned())
        .unwrap_or_default();
    let first = urls.first().map_or_else(
        || String::from("?"),
        |value| {
            value.as_str().map_or_else(
                || {
                    value
                        .get("url")
                        .or_else(|| value.get("href"))
                        .and_then(Value::as_str)
                        .map_or_else(|| String::from("?"), String::from)
                },
                str::to_owned,
            )
        },
    );
    let extra = urls.len().saturating_sub(1);
    let first = if extra > 0 {
        format!("{first} (+{extra} more)")
    } else {
        first
    };
    let chars = format_count(content.chars().count());
    let suffix = failure_suffix(content);
    format!("[web_extract] {first} ({chars} chars){suffix}")
}

fn browser_stub(tool_name: &str, args: &str, content: &str) -> String {
    let url = json_arg_text(args, "url", "");
    let reference = json_arg_text(args, "ref", "");
    let detail = if url.is_empty() {
        if reference.is_empty() {
            String::new()
        } else {
            format!(" ref={reference}")
        }
    } else {
        format!(" {url}")
    };
    let chars = format_count(content.chars().count());
    let suffix = failure_suffix(content);
    format!("[{tool_name}]{detail} ({chars} chars){suffix}")
}

fn skills_list_stub(args: &str, content: &str) -> String {
    let category = json_arg_text(args, "category", "");
    let scope = if category.is_empty() {
        String::new()
    } else {
        format!(" category={category}")
    };
    let count = json_object(content).and_then(|value| value.get("count").and_then(Value::as_u64));
    let listed = match count {
        Some(count) => format!(" {count} skills"),
        None => String::new(),
    };
    let chars = format_count(content.chars().count());
    let suffix = failure_suffix(content);
    format!("[skills_list]{scope}{listed}{suffix} ({chars} chars)")
}

fn skill_manage_stub(args: &str, content: &str) -> String {
    let operations = json_object(args)
        .and_then(|value| value.get("operations").and_then(Value::as_array).cloned())
        .unwrap_or_default();
    let summary = if operations.is_empty() {
        format!(
            "[skill_manage] {} {}",
            json_arg_text(args, "action", "?"),
            json_arg_text(args, "name", "?")
        )
    } else {
        let rendered: Vec<String> = operations
            .iter()
            .take(3)
            .map(|entry| {
                format!(
                    "{} {}",
                    entry.get("action").and_then(Value::as_str).unwrap_or("?"),
                    entry.get("name").and_then(Value::as_str).unwrap_or("?")
                )
            })
            .collect();
        let joined = rendered.join("; ");
        if operations.len() > 3 {
            format!(
                "[skill_manage] {joined} (+{} more)",
                operations.len().saturating_sub(3)
            )
        } else {
            format!("[skill_manage] {joined}")
        }
    };
    let chars = format_count(content.chars().count());
    let suffix = failure_suffix(content);
    format!("{summary}{suffix} ({chars} chars)")
}

fn vision_analyze_stub(args: &str, content: &str) -> String {
    let question = json_arg_text(args, "question", "");
    let question = truncate_chars(&question, 50);
    let chars = format_count(content.chars().count());
    let suffix = failure_suffix(content);
    format!("[vision_analyze] '{question}' ({chars} chars){suffix}")
}

fn text_to_speech_stub(content: &str) -> String {
    let chars = format_count(content.chars().count());
    let suffix = failure_suffix(content);
    format!("[text_to_speech] generated audio ({chars} chars){suffix}")
}

fn delegate_stub(args: &str, content: &str) -> String {
    let tasks = json_object(args)
        .and_then(|value| value.get("tasks").and_then(Value::as_array).cloned())
        .unwrap_or_default();
    let batch = !tasks.is_empty();
    let goal = if batch {
        tasks
            .first()
            .and_then(|value| value.get("goal"))
            .and_then(Value::as_str)
            .map(str::to_owned)
    } else {
        json_object(args)
            .and_then(|value| value.get("goal").and_then(Value::as_str).map(str::to_owned))
    };
    let goal = goal.unwrap_or_default();
    let goal = goal.lines().collect::<Vec<_>>().join(" ");
    let goal = elide_chars(&goal, 60);
    let detail = if batch {
        format!("{} tasks, first: '{goal}'", tasks.len())
    } else {
        format!("'{goal}'")
    };
    let chars = format_count(content.chars().count());
    let suffix = failure_suffix(content);
    format!("[delegate_task] {detail} ({chars} chars result){suffix}")
}

fn skill_pruned_marker(skill_name: &str) -> String {
    format!(
        "[SKILL_PRUNED: content lost in compression; reload with skill_view(name='{skill_name}')]"
    )
}

fn is_failed_skill_view_stub(content: &str) -> bool {
    content.starts_with("[skill_view] ")
        && content
            .split_once(" (")
            .map_or(content, |(head, _)| head)
            .contains(" FAILED")
}

fn skill_view_stub(args: &str, content: &str) -> String {
    let name = json_arg_text(args, "name", "?");
    let suffix = failure_suffix(content);
    let failed = if suffix.is_empty() && is_failed_skill_view_stub(content) {
        String::from(" FAILED")
    } else {
        suffix
    };
    // A successful raw load always carries the ghost marker. An already-generated summary stub is
    // left without one unless it already had it, so re-summarizing a historical stub is idempotent.
    let keep_marker = if is_summary_stub(content) {
        content.contains("[SKILL_PRUNED:")
    } else {
        failed.is_empty()
    };
    let marker = if name != "?" && keep_marker {
        format!(" {}", skill_pruned_marker(&name))
    } else {
        String::new()
    };
    let chars = format_count(content.chars().count());
    format!("[skill_view] name={name}{failed} ({chars} chars){marker}")
}

fn memory_stub(args: &str, content: &str) -> String {
    let action = json_arg_text(args, "action", "?");
    let target = json_arg_text(args, "target", "?");
    let suffix = failure_suffix(content);
    format!("[memory] {action} on {target}{suffix}")
}

fn generic_stub(tool_name: &str, args: &str, content: &str) -> String {
    let arguments = stub_arguments(args);
    let chars = format_count(content.chars().count());
    let suffix = failure_suffix(content);
    format!("[{tool_name}]{arguments} ({chars} chars result){suffix}")
}

/// Build the deterministic one-line stub for one tool result.
///
/// The quoted size is the original's character count, not its UTF-8 byte count and not the
/// size of the generated stub. The returned text is never longer than the original for the
/// callers that gate on shorter output.
#[must_use]
pub fn summarize_tool_result(tool_name: &str, tool_args: &str, content: &str) -> String {
    match tool_name {
        "read_file" => read_file_stub(tool_args, content),
        "terminal" => terminal_stub(tool_args, content),
        "write_file" => write_file_stub(tool_args, content),
        "search_files" => search_stub(tool_args, content),
        "patch" => patch_stub(tool_args, content),
        "execute_code" => execute_code_stub(tool_args, content),
        "web_search" => web_search_stub(tool_args, content),
        "web_extract" => web_extract_stub(tool_args, content),
        "browser_navigate" | "browser_click" | "browser_snapshot" | "browser_type"
        | "browser_scroll" | "browser_vision" => browser_stub(tool_name, tool_args, content),
        "delegate_task" => delegate_stub(tool_args, content),
        "skill_view" => skill_view_stub(tool_args, content),
        "skills_list" => skills_list_stub(tool_args, content),
        "skill_manage" => skill_manage_stub(tool_args, content),
        "vision_analyze" => vision_analyze_stub(tool_args, content),
        "text_to_speech" => text_to_speech_stub(content),
        "memory" => memory_stub(tool_args, content),
        "todo_list" => String::from("[todo] updated task list"),
        _ => generic_stub(tool_name, tool_args, content),
    }
}

/// Append an archive pointer, keeping an attached skill safety rule at the end.
#[must_use]
pub fn with_archive_pointer(content: &str, display_path: &str) -> String {
    let pointer = format!("{ARCHIVE_POINTER_SEP}{display_path}");
    if let Some(index) = content.rfind(SKILL_SAFETY_SUFFIX) {
        let head = content.get(..index).unwrap_or(content);
        let suffix = content.get(index..).unwrap_or("");
        return format!("{head}{pointer}{suffix}");
    }
    format!("{content}{pointer}")
}

fn sanitize_component(value: &str) -> String {
    let mut out: String = value
        .chars()
        .take(48)
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '_' | '-' | '.') {
                character
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() {
        out.push_str("unknown");
    }
    if out == "." || out == ".." {
        out = String::from("unknown");
    }
    out
}

fn archive_path(session_id: &str, tool_name: &str, tool_call_id: &str, content: &str) -> String {
    let session = sanitize_component(session_id);
    let tool = sanitize_component(tool_name);
    let call = sanitize_component(tool_call_id);
    let digest = Sha256::digest(content.as_bytes());
    format!("~/cache/pruned/{session}_{tool}_{call}_{digest:x}.txt")
}

/// Place the collision ordinal before the archive extension, for example `name-1.txt`.
fn archive_collision_path(base: &str, suffix: usize) -> String {
    match base.strip_suffix(".txt") {
        Some(stem) => format!("{stem}-{suffix}.txt"),
        None => format!("{base}-{suffix}"),
    }
}

/// Exclusively reserve an archive path for `content`.
///
/// Identical bytes already present at the base path are reused. Different bytes at the base path
/// take the first free `-1`, `-2`, ... suffix, so a hash collision can never overwrite either side.
/// The returned flag is true only when the exact path already existed with identical bytes. A caller
/// can therefore roll back newly created paths without touching pre-existing archive entries.
fn insert_archive_slot(
    archives: &mut BTreeMap<String, Vec<u8>>,
    base: &str,
    content: &str,
) -> (String, bool) {
    let bytes = content.as_bytes();
    match archives.get(base) {
        Some(existing) if existing.as_slice() == bytes => return (base.to_owned(), true),
        Some(_) => {}
        None => {
            archives.insert(base.to_owned(), bytes.to_vec());
            return (base.to_owned(), false);
        }
    }
    let mut suffix = 1usize;
    loop {
        let candidate = archive_collision_path(base, suffix);
        match archives.get(&candidate) {
            Some(existing) if existing.as_slice() == bytes => {
                return (candidate, true);
            }
            Some(_) => {
                suffix = suffix.saturating_add(1);
            }
            None => {
                archives.insert(candidate.clone(), bytes.to_vec());
                return (candidate, false);
            }
        }
    }
}

/// Trailing tool results the model has not answered yet, when the transcript ends with a round.
pub fn prune_pending_tool_round(rows: &[PruneRow]) -> Option<(usize, usize)> {
    let mut end = rows.len();
    while end > 0 && !matches!(rows[end - 1].role, Role::Assistant | Role::Tool) {
        end = end.saturating_sub(1);
    }
    let mut start = end;
    while start > 0 && rows[start - 1].role == Role::Tool {
        start = start.saturating_sub(1);
    }
    if start == end {
        None
    } else {
        Some((start, end))
    }
}

/// Whether a row carries reasoning a provider replays verbatim.
#[must_use]
pub const fn carries_signed_reasoning(row: &PruneRow) -> bool {
    matches!(row.role, Role::Assistant) && (row.signed_thinking || row.encrypted_reasoning)
}

/// Rows covered by the latest turn's signed reasoning replay, when the turn has one.
pub fn prune_signed_replay_span(rows: &[PruneRow]) -> Option<(usize, usize)> {
    let last_user = rows.iter().rposition(|row| row.role == Role::User);
    let start_scan = last_user.map_or(0, |index| index.saturating_add(1));
    let last_signed = rows
        .iter()
        .enumerate()
        .rev()
        .find(|(index, row)| *index >= start_scan && carries_signed_reasoning(row))
        .map(|(index, _)| index);
    last_signed.map(|signed| (last_user.unwrap_or(0), signed.saturating_add(1)))
}

/// Protected head size: the system row, when present, plus `protect_first_n` extra rows.
#[must_use]
pub fn protect_head_size(rows: &[PruneRow], protect_first_n: usize) -> usize {
    let system = usize::from(rows.first().is_some_and(|row| row.role == Role::System));
    system.saturating_add(protect_first_n).min(rows.len())
}

/// First index of the protected tail.
///
/// A positive token budget walks newest-first and wins over the count floor; at least
/// `protect_tail_count` rows are always protected, capped by [`MAX_TAIL_MESSAGE_FLOOR`].
#[must_use]
pub fn prune_tail_boundary(
    rows: &[PruneRow],
    protect_tail_count: usize,
    tail_token_budget: usize,
) -> usize {
    let length = rows.len();
    if tail_token_budget == 0 {
        return length.saturating_sub(protect_tail_count);
    }
    let min_protect = protect_tail_count.min(length).min(MAX_TAIL_MESSAGE_FLOOR);
    let mut boundary = length;
    let mut total = 0usize;
    for (index, row) in rows.iter().enumerate().rev() {
        total = total.saturating_add(estimate_message_budget_tokens(row));
        boundary = index;
        if length.saturating_sub(index) >= min_protect && total > tail_token_budget {
            break;
        }
    }
    boundary.min(length.saturating_sub(min_protect))
}

/// Pull a prune boundary back so one parallel tool round is not split.
#[must_use]
pub fn align_prune_boundary(rows: &[PruneRow], boundary: usize) -> usize {
    if boundary == 0 || boundary >= rows.len() {
        return boundary;
    }
    let previous_non_tool = rows
        .iter()
        .take(boundary)
        .rposition(|row| row.role != Role::Tool);
    previous_non_tool
        .filter(|index| rows[*index].role == Role::Assistant && !rows[*index].tool_calls.is_empty())
        .unwrap_or(boundary)
}

/// Pair every tool result with the nearest preceding call carrying its identifier.
#[must_use]
pub fn tool_calls_by_result_index(rows: &[PruneRow]) -> BTreeMap<usize, (String, String)> {
    let mut result = BTreeMap::new();
    for (index, row) in rows.iter().enumerate() {
        if row.role != Role::Tool {
            continue;
        }
        let Some(call_id) = row.tool_call_id.as_deref() else {
            continue;
        };
        let found = rows
            .get(..index)
            .unwrap_or_default()
            .iter()
            .rev()
            .filter(|prior| prior.role == Role::Assistant)
            .flat_map(|prior| prior.tool_calls.iter().rev())
            .find(|call| call.id.as_str() == call_id);
        if let Some(call) = found {
            result.insert(index, (call.name.clone(), call.arguments.clone()));
        }
    }
    result
}

fn skill_name_from_arguments(args: &str) -> Option<String> {
    let name = json_object(args)?.get("name")?.as_str()?.to_owned();
    (!name.is_empty()).then_some(name)
}

fn is_protected_skill_row(
    tool_name: &str,
    tool_args: &str,
    protected_skills: Option<&BTreeSet<String>>,
) -> bool {
    let Some(protected) = protected_skills.filter(|names| !names.is_empty()) else {
        return false;
    };
    tool_name == SKILL_VIEW_TOOL
        && skill_name_from_arguments(tool_args)
            .is_some_and(|name| protected.contains(&name.to_lowercase()))
}

fn bounded_lowercase_prefix(text: &str, max_bytes: usize) -> String {
    let mut end = text.len().min(max_bytes);
    while end > 0 && !text.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    let lowered = text.get(..end).unwrap_or_default().to_lowercase();
    if lowered.len() <= max_bytes {
        return lowered;
    }
    let mut cut = max_bytes.min(lowered.len());
    while cut > 0 && !lowered.is_char_boundary(cut) {
        cut = cut.saturating_sub(1);
    }
    lowered.get(..cut).unwrap_or_default().to_owned()
}

/// Skill names (lower-cased) whose `skill_view` bodies survive ordinary demotion.
///
/// Recently loaded skills, skills loaded inside the protected tail, and older loaded skills named by
/// a user row inside the tail are protected. Candidates are capped and tail user text is scanned up
/// to [`MAX_TAIL_USER_SCAN_BYTES`], keeping the scan bounded on hostile transcripts. Pressure-tail
/// demotion deliberately ignores this set, mirroring the upstream pass that must still reclaim an
/// oversized protected tail.
fn collect_protected_skill_names(rows: &[PruneRow], prune_boundary: usize) -> BTreeSet<String> {
    if rows.is_empty() {
        return BTreeSet::new();
    }
    let total = rows.len();
    let recent_start = total.saturating_sub(SKILL_PRUNE_RECENT_WINDOW);
    let tail_start = prune_boundary.min(total);
    let protection_start = recent_start.min(tail_start);

    let mut protected = BTreeSet::new();
    let mut candidates = BTreeSet::new();
    for (index, row) in rows.iter().enumerate() {
        if row.role != Role::Assistant {
            continue;
        }
        for call in &row.tool_calls {
            if call.name != SKILL_VIEW_TOOL {
                continue;
            }
            let Some(name) = skill_name_from_arguments(&call.arguments) else {
                continue;
            };
            let name = name.to_lowercase();
            if index >= protection_start {
                protected.insert(name);
            } else if candidates.len() < MAX_PROTECTED_SKILL_CANDIDATES {
                candidates.insert(name);
            }
        }
    }
    if candidates.is_empty() {
        return protected;
    }

    let mut tail_user_texts = Vec::new();
    let mut remaining = MAX_TAIL_USER_SCAN_BYTES;
    for row in rows.get(tail_start..).unwrap_or_default() {
        if remaining == 0 {
            break;
        }
        if row.role != Role::User || row.content.is_empty() {
            continue;
        }
        let lowered = bounded_lowercase_prefix(&row.content, remaining);
        if lowered.is_empty() {
            continue;
        }
        remaining = remaining.saturating_sub(lowered.len());
        tail_user_texts.push(lowered);
    }
    for name in candidates {
        if tail_user_texts
            .iter()
            .any(|text| text.contains(name.as_str()))
        {
            protected.insert(name);
        }
    }
    protected
}

/// Put every frozen index back to its original row and return how many rows that restored.
#[must_use]
pub fn restore_frozen_rows(
    original: &[PruneRow],
    pruned: &[PruneRow],
    frozen: &BTreeSet<usize>,
) -> (Vec<PruneRow>, usize) {
    let mut out = pruned.to_vec();
    let mut restored = 0usize;
    let limit = original.len().min(out.len());
    for &index in frozen {
        if index < limit && out[index] != original[index] {
            restored = restored.saturating_add(1);
            out[index].clone_from(&original[index]);
        }
    }
    (out, restored)
}

/// One tool row the plan intends to replace with a stub.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedStub {
    /// Row index in the original transcript.
    pub index: usize,
    /// Paired tool name, or `unknown` when no call carries the identifier.
    pub tool_name: String,
    /// Result pairing identifier.
    pub tool_call_id: String,
    /// Stub text before the archive pointer is appended.
    pub stub: String,
}

/// Deterministic plan for one overflow prune.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrunePlan {
    /// Candidate transcript, still free of archive pointers.
    pub rows: Vec<PruneRow>,
    /// Tool rows the candidate shortens.
    pub stubs: Vec<PlannedStub>,
    /// Indices the plan restored to their original rows.
    pub frozen_indices: Vec<usize>,
    /// Protected head size.
    pub protected_head: usize,
    /// First index of the protected tail.
    pub boundary: usize,
    /// First index the deterministic pass was allowed to shorten.
    pub prune_end: usize,
    /// Trailing pending tool round, when one exists.
    pub pending_round: Option<(usize, usize)>,
    /// Number of rows the candidate shortens.
    pub pruned_count: usize,
    /// Number of candidate changes the freeze rules put back.
    pub restored_count: usize,
}

fn planned_stub(
    original: &[PruneRow],
    index: usize,
    calls: &BTreeMap<usize, (String, String)>,
    min_chars: usize,
    protected_skills: Option<&BTreeSet<String>>,
) -> Option<PlannedStub> {
    let row = original.get(index)?;
    if row.role != Role::Tool || !is_demotable_text(&row.content, min_chars) {
        return None;
    }
    let (tool_name, tool_args) = calls.get(&index).map_or(("unknown", ""), |(name, args)| {
        (name.as_str(), args.as_str())
    });
    if is_protected_skill_row(tool_name, tool_args, protected_skills) {
        return None;
    }
    let stub = summarize_tool_result(tool_name, tool_args, &row.content);
    if stub.chars().count() >= row.content.chars().count() {
        return None;
    }
    Some(PlannedStub {
        index,
        tool_name: tool_name.to_owned(),
        tool_call_id: row.tool_call_id.clone().unwrap_or_default(),
        stub,
    })
}

/// Replace older copies of identical tool output before the tail boundary is applied.
///
/// The scan is newest-first, so the most recent copy survives and every earlier copy at or above the
/// minimum size becomes a deterministic duplicate stub. It deliberately spans the protected tail:
/// duplicate output is reclaimable whether it sits before or inside the tail, matching the upstream
/// pre-pass. Exact text equality is used rather than a hash-only comparison, so distinct bodies can
/// never be collapsed by a digest collision.
fn deduplicate_tool_results(
    rows: &[PruneRow],
    candidate: &mut [PruneRow],
    calls: &BTreeMap<usize, (String, String)>,
    min_chars: usize,
    stubs: &mut Vec<PlannedStub>,
) {
    let mut seen = BTreeSet::<&str>::new();
    let mut duplicate_indices = Vec::new();
    for (index, row) in rows.iter().enumerate().rev() {
        if row.role != Role::Tool
            || row.content.chars().count() < min_chars
            || is_stub_content(&row.content)
        {
            continue;
        }
        if !seen.insert(row.content.as_str()) {
            duplicate_indices.push(index);
        }
    }
    duplicate_indices.reverse();
    for index in duplicate_indices {
        let Some(row) = rows.get(index) else {
            continue;
        };
        let Some(target) = candidate.get_mut(index) else {
            continue;
        };
        let tool_name = calls
            .get(&index)
            .map_or("unknown", |(name, _)| name.as_str());
        let planned = PlannedStub {
            index,
            tool_name: tool_name.to_owned(),
            tool_call_id: row.tool_call_id.clone().unwrap_or_default(),
            stub: DUPLICATE_TOOL_RESULT_STUB.to_owned(),
        };
        target.content.clone_from(&planned.stub);
        stubs.push(planned);
    }
}

fn demote_outside_tail(
    rows: &[PruneRow],
    candidate: &mut [PruneRow],
    prune_end: usize,
    calls: &BTreeMap<usize, (String, String)>,
    min_chars: usize,
    protected_skills: &BTreeSet<String>,
    stubs: &mut Vec<PlannedStub>,
) {
    for index in 0..prune_end.min(candidate.len()) {
        if stubs.iter().any(|planned| planned.index == index) {
            continue;
        }
        if let Some(planned) = planned_stub(rows, index, calls, min_chars, Some(protected_skills))
            && let Some(slot) = candidate.get_mut(index)
        {
            slot.content.clone_from(&planned.stub);
            stubs.push(planned);
        }
    }
}

#[allow(clippy::cognitive_complexity)]
#[allow(clippy::needless_range_loop)]
fn pressure_demote_tail(
    rows: &[PruneRow],
    candidate: &mut [PruneRow],
    stubs: &mut Vec<PlannedStub>,
    boundary: usize,
    config: &PruneConfig,
    frozen: &BTreeSet<usize>,
    calls: &BTreeMap<usize, (String, String)>,
) -> usize {
    if config.tail_token_budget == 0 || boundary >= candidate.len() {
        return 0;
    }
    let demote_end = candidate
        .len()
        .saturating_sub(PRESSURE_KEEP_RECENT_MESSAGES);
    if demote_end <= boundary {
        return 0;
    }
    let hard_cap = config
        .context_length
        .saturating_mul(TAIL_MAX_CONTEXT_FRACTION_PERCENT)
        .saturating_div(100);
    let overrun = config
        .tail_token_budget
        .saturating_mul(TAIL_SOFT_OVERRUN_NUMERATOR)
        .saturating_div(TAIL_SOFT_OVERRUN_DENOMINATOR);
    let soft = overrun.min(hard_cap);
    let ceiling = soft.max(config.tail_token_budget);
    let mut region_tokens = estimate_messages_budget_tokens(&candidate[boundary..]);
    if region_tokens <= ceiling {
        return 0;
    }
    let mut demoted_rows = 0usize;
    for index in boundary..demote_end {
        if frozen.contains(&index) || stubs.iter().any(|planned| planned.index == index) {
            continue;
        }
        if let Some(planned) = planned_stub(rows, index, calls, config.min_prune_chars, None) {
            let before = estimate_message_budget_tokens(&candidate[index]);
            candidate[index].content.clone_from(&planned.stub);
            let after = estimate_message_budget_tokens(&candidate[index]);
            region_tokens = region_tokens.saturating_sub(before).saturating_add(after);
            stubs.push(planned);
            demoted_rows = demoted_rows.saturating_add(1);
            if region_tokens <= ceiling {
                return demoted_rows;
            }
        }
    }
    let last_tool = candidate.iter().rposition(|row| row.role == Role::Tool);
    if let Some(last_tool) = last_tool {
        for index in boundary..candidate.len() {
            if index == last_tool
                || frozen.contains(&index)
                || stubs.iter().any(|planned| planned.index == index)
            {
                continue;
            }
            if let Some(planned) = planned_stub(rows, index, calls, config.min_prune_chars, None) {
                let before = estimate_message_budget_tokens(&candidate[index]);
                candidate[index].content.clone_from(&planned.stub);
                let after = estimate_message_budget_tokens(&candidate[index]);
                region_tokens = region_tokens.saturating_sub(before).saturating_add(after);
                stubs.push(planned);
                demoted_rows = demoted_rows.saturating_add(1);
                if region_tokens <= ceiling {
                    return demoted_rows;
                }
            }
        }
        if region_tokens > ceiling
            && last_tool >= boundary
            && !frozen.contains(&last_tool)
            && !stubs.iter().any(|planned| planned.index == last_tool)
            && let Some(planned) =
                planned_stub(rows, last_tool, calls, config.min_prune_chars, None)
        {
            candidate[last_tool].content.clone_from(&planned.stub);
            stubs.push(planned);
            demoted_rows = demoted_rows.saturating_add(1);
        }
    }
    demoted_rows
}

fn apply_skill_safety_rule(candidate: &mut [PruneRow], stubs: &mut [PlannedStub]) {
    if candidate
        .iter()
        .any(|row| row.content.contains(SKILL_SAFETY_SUFFIX))
    {
        return;
    }
    let marker_index = stubs
        .iter()
        .find(|planned| {
            candidate
                .get(planned.index)
                .is_some_and(|row| row.content.contains("[SKILL_PRUNED:"))
        })
        .map(|planned| planned.index);
    let Some(index) = marker_index else {
        return;
    };
    candidate[index].content.push_str(SKILL_SAFETY_SUFFIX);
    if let Some(planned) = stubs.iter_mut().find(|planned| planned.index == index) {
        planned.stub.push_str(SKILL_SAFETY_SUFFIX);
    }
}

/// Plan the deterministic overflow prune without writing anything.
///
/// Identical tool results are deduplicated first, including duplicates inside the protected tail.
/// Eligible tool rows outside the tail are then stubbed, followed by the tail pressure pass when the
/// protected region alone exceeds its soft ceiling. The pending incomplete tool round,
/// signed-reasoning replay span, and protected head are restored before the plan is returned, and
/// the skill safety rule is attached only after that restoration so a reverted annotated row cannot
/// absorb it. The input transcript is never mutated.
#[must_use]
pub fn plan_overflow_prune(rows: &[PruneRow], config: &PruneConfig) -> PrunePlan {
    let pending = prune_pending_tool_round(rows);
    let mut frozen = BTreeSet::new();
    if let Some((start, end)) = prune_signed_replay_span(rows) {
        frozen.extend(start..end);
    }
    if let Some((start, end)) = pending {
        frozen.extend(start..end);
    }
    let protected_head = protect_head_size(rows, config.protect_first_n);
    let head_tokens =
        estimate_messages_budget_tokens(rows.get(..protected_head).unwrap_or_default());
    if config.context_length == 0 || head_tokens <= config.context_length {
        frozen.extend(0..protected_head);
    }
    // Upstream's overflow path uses the walked boundary directly; the tool-round alignment helper is
    // for callers that need a round-aligned cut, not this prune.
    let boundary = prune_tail_boundary(rows, config.protect_last_n, config.tail_token_budget);
    let prune_end = pending.map_or(boundary, |(start, _)| boundary.min(start));
    let calls = tool_calls_by_result_index(rows);
    let protected_skills = collect_protected_skill_names(rows, prune_end);
    let mut candidate = rows.to_vec();
    let mut stubs = Vec::new();
    deduplicate_tool_results(
        rows,
        &mut candidate,
        &calls,
        config.min_prune_chars,
        &mut stubs,
    );
    demote_outside_tail(
        rows,
        &mut candidate,
        prune_end,
        &calls,
        config.min_prune_chars,
        &protected_skills,
        &mut stubs,
    );
    pressure_demote_tail(
        rows,
        &mut candidate,
        &mut stubs,
        boundary,
        config,
        &frozen,
        &calls,
    );
    let (mut candidate, restored_count) = restore_frozen_rows(rows, &candidate, &frozen);
    stubs.retain(|planned| {
        candidate
            .get(planned.index)
            .zip(rows.get(planned.index))
            .is_some_and(|(after, original)| after.content != original.content)
    });
    apply_skill_safety_rule(&mut candidate, &mut stubs);
    let pruned_count = stubs.len();
    PrunePlan {
        rows: candidate,
        stubs,
        frozen_indices: frozen.into_iter().collect(),
        protected_head,
        boundary,
        prune_end,
        pending_round: pending,
        pruned_count,
        restored_count,
    }
}

/// Provider-overflow prune behavior and ordering controls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PruneConfig {
    /// Context window the provider enforces.
    pub context_length: usize,
    /// Post-truncation threshold the rebuilt request must fall below.
    pub threshold_tokens: usize,
    /// Count of trailing rows the protected tail keeps verbatim.
    pub protect_last_n: usize,
    /// Token budget of the protected tail, or zero to use the count floor only.
    pub tail_token_budget: usize,
    /// Extra rows after a leading system row that stay verbatim.
    pub protect_first_n: usize,
    /// Smallest tool body the deterministic prune may shorten.
    pub min_prune_chars: usize,
    /// Session lease lifetime in caller-supplied logical ticks.
    pub lock_ttl: u64,
    /// Durable session identifier; an empty value means no bound row.
    pub session_id: String,
    /// Whether the built-in deterministic engine owns history.
    pub engine_kind: EngineKind,
    /// Whether a checkpoint must precede a history rewrite.
    pub checkpoint_gate: CheckpointGate,
    /// Whether the transcript is bound to a durable row.
    pub session_binding: SessionBinding,
}

impl PruneConfig {
    /// Construct a configuration with conservative defaults.
    ///
    /// The session identifier starts empty, so a caller that forgets to bind a session fails
    /// closed with [`OverflowSummarizeReason::NoSessionStore`] instead of pruning originals that
    /// have nowhere to be archived.
    #[must_use]
    pub const fn new(context_length: usize, threshold_tokens: usize) -> Self {
        Self {
            context_length,
            threshold_tokens,
            protect_last_n: 4,
            tail_token_budget: 16_000,
            protect_first_n: 1,
            min_prune_chars: MIN_PRUNE_CHARS,
            lock_ttl: 300,
            session_id: String::new(),
            engine_kind: EngineKind::BuiltIn,
            checkpoint_gate: CheckpointGate::Off,
            session_binding: SessionBinding::Bound,
        }
    }
}

/// Deterministic fault injection used by tests and by host simulations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PruneFaults {
    /// Number of upcoming archive writes that fail.
    pub archive_failures: usize,
    /// Whether the next fenced commit fails as a stale generation.
    pub commit_fails: bool,
}

/// One low-level prune result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PruneOutcome {
    /// Returned transcript; the input rows when nothing was committed.
    pub messages: Vec<PruneRow>,
    /// Number of rows the committed candidate shortened.
    pub pruned_count: usize,
    /// Whether the rows were committed.
    pub committed: bool,
    /// Rough token estimate before the attempt.
    pub tokens_before: usize,
    /// Rough token estimate of the returned transcript.
    pub tokens_after: usize,
    /// Rough token estimate of the archived candidate, committed or not.
    pub candidate_tokens: usize,
    /// Budget-token estimate before the attempt.
    pub budget_before: usize,
    /// Budget-token estimate of the archived candidate.
    pub budget_after: usize,
    /// Budget tokens the candidate would reclaim.
    pub reclaimed_tokens: usize,
    /// Archive paths written by a committed attempt.
    pub archive_paths: Vec<String>,
    /// Why nothing was committed.
    pub refusal: Option<PruneRefusal>,
}

impl PruneOutcome {
    #[must_use]
    fn refused(state: &PruneState, refusal: PruneRefusal) -> Self {
        let tokens = estimate_messages_tokens_rough(&state.rows);
        let budget = estimate_messages_budget_tokens(&state.rows);
        Self {
            messages: state.rows.clone(),
            pruned_count: 0,
            committed: false,
            tokens_before: tokens,
            tokens_after: tokens,
            candidate_tokens: tokens,
            budget_before: budget,
            budget_after: budget,
            reclaimed_tokens: 0,
            archive_paths: Vec::new(),
            refusal: Some(refusal),
        }
    }
}

/// One caller-supplied overflow event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverflowPruneRequest {
    /// Provider error text.
    pub error_message: String,
    /// Local request estimate.
    pub request_tokens: usize,
    /// Session compression lease holder identity.
    pub lock_holder: String,
    /// Logical tick used for lease acquisition.
    pub now: u64,
    /// Error-classifier reason attached to the overflow, when known.
    pub overflow_reason: Option<String>,
}

impl OverflowPruneRequest {
    /// Construct a request with holder `agent`, tick zero, and no overflow reason.
    #[must_use]
    pub fn new(error_message: impl Into<String>, request_tokens: usize) -> Self {
        Self {
            error_message: error_message.into(),
            request_tokens,
            lock_holder: String::from("agent"),
            now: 0,
            overflow_reason: None,
        }
    }
}

/// One committed tool-result prune display record.
///
/// The fields mirror the stable upstream compaction payload shape. Keys a prune does not measure are
/// present as nullable values instead of being omitted, so consumers can rely on one schema for every
/// event. `Serialize` preserves that shape when the record is sent to a display or telemetry sink.
#[allow(clippy::struct_field_names)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PruneDisplay {
    /// Producer harness name.
    pub harness: &'static str,
    /// Event kind.
    pub kind: &'static str,
    /// Event scope.
    pub scope: &'static str,
    /// Whether the event is official.
    pub official: bool,
    /// Rewrite method.
    pub method: &'static str,
    /// Trigger name.
    pub trigger: &'static str,
    /// Trigger class.
    pub trigger_class: &'static str,
    /// Closed overflow reason.
    pub overflow_reason: Option<&'static str>,
    /// Event outcome.
    pub outcome: &'static str,
    /// Failure class.
    pub failure_class: &'static str,
    /// Deterministic attempt identifier.
    pub attempt_id: Option<String>,
    /// Durable session identifier.
    pub session_id: String,
    /// Rough tokens before the prune.
    pub tokens_before: usize,
    /// Rough tokens after the prune.
    pub tokens_after: usize,
    /// Rough tokens reclaimed.
    pub tokens_reclaimed: usize,
    /// Token counting method.
    pub token_count_method: &'static str,
    /// Message count before the prune.
    pub messages_before: usize,
    /// Message count after the prune.
    pub messages_after: usize,
    /// Items dropped by a non-prune compaction, unmeasured here.
    pub items_dropped: Option<usize>,
    /// Provider context limit, unmeasured here.
    pub context_limit: Option<usize>,
    /// Effective compaction threshold, unmeasured here.
    pub threshold_tokens: Option<usize>,
    /// Protected-head token count, unmeasured here.
    pub protected_head_tokens: Option<usize>,
    /// Middle-window token count, unmeasured here.
    pub middle_window_tokens: Option<usize>,
    /// Protected-tail token count, unmeasured here.
    pub protected_tail_tokens: Option<usize>,
    /// Total attempt duration, unmeasured here.
    pub duration_ms: Option<u64>,
    /// Summary generation duration, unmeasured for a deterministic prune.
    pub summary_generation_ms: Option<u64>,
    /// Auxiliary call duration, unmeasured for a deterministic prune.
    pub aux_call_duration_ms: Option<u64>,
    /// Compression queue wait, unmeasured here.
    pub queue_wait_ms: Option<u64>,
    /// Durable commit duration, unmeasured here.
    pub commit_ms: Option<u64>,
    /// Summarizer provider, absent for a deterministic prune.
    pub summarizer_provider: Option<String>,
    /// Summarizer model, absent for a deterministic prune.
    pub summarizer_model: Option<String>,
    /// Tool results pruned.
    pub tool_results_pruned: usize,
    /// Reasoning items pruned, not measured by this prune.
    pub reasoning_items_pruned: Option<usize>,
    /// Summary input omitted characters, absent for a deterministic prune.
    pub summary_input_omitted_chars: Option<usize>,
    /// Durable compression count, unmeasured here.
    pub compression_count: Option<usize>,
    /// Whether the commit was in place, not applicable to this prune record.
    pub in_place: Option<bool>,
    /// Whether the commit rotated the session, not applicable here.
    pub session_rotated: Option<bool>,
    /// Split status, not applicable to this prune record.
    pub split_status: Option<&'static str>,
    /// Whether the rewrite breaks the prompt cache.
    pub cache_break: bool,
    /// Whether the turn has a focus topic, unmeasured here.
    pub has_focus_topic: Option<bool>,
}

impl PruneDisplay {
    /// Build the display record from the rows before and after a committed prune.
    #[must_use]
    pub fn from_commit(
        session_id: &str,
        before: &[PruneRow],
        after: &[PruneRow],
        tool_results_pruned: usize,
        overflow_reason: Option<&str>,
    ) -> Self {
        let tokens_before = estimate_messages_tokens_rough(before);
        let tokens_after = estimate_messages_tokens_rough(after);
        let overflow = overflow_reason.is_some_and(|value| !value.is_empty());
        let attempt_id = format!("prune-{session_id}-{tokens_before}-{tokens_after}");
        Self {
            harness: "hermes",
            kind: "prune_tool_results",
            scope: "history",
            official: false,
            method: "deterministic_prune",
            trigger: if overflow {
                "overflow"
            } else {
                "proactive_prune"
            },
            trigger_class: if overflow { "overflow" } else { "auto" },
            overflow_reason: closed_overflow_reason(overflow_reason),
            outcome: "committed",
            failure_class: "none",
            attempt_id: Some(attempt_id),
            session_id: session_id.to_owned(),
            tokens_before,
            tokens_after,
            tokens_reclaimed: tokens_before.saturating_sub(tokens_after),
            token_count_method: "estimate_rough",
            messages_before: before.len(),
            messages_after: after.len(),
            items_dropped: None,
            context_limit: None,
            threshold_tokens: None,
            protected_head_tokens: None,
            middle_window_tokens: None,
            protected_tail_tokens: None,
            duration_ms: None,
            summary_generation_ms: None,
            aux_call_duration_ms: None,
            queue_wait_ms: None,
            commit_ms: None,
            summarizer_provider: None,
            summarizer_model: None,
            tool_results_pruned,
            reasoning_items_pruned: None,
            summary_input_omitted_chars: None,
            compression_count: None,
            in_place: None,
            session_rotated: None,
            split_status: None,
            cache_break: true,
            has_focus_topic: None,
        }
    }

    /// Retry status line using the upstream token wording and thousands separators.
    #[must_use]
    pub fn status_line(&self) -> String {
        let before = format_count(self.tokens_before);
        let after = format_count(self.tokens_after);
        format!("\u{1f5dc}\u{fe0f} Compressed ~{before} \u{2192} ~{after} tokens, retrying...")
    }
}

fn closed_overflow_reason(reason: Option<&str>) -> Option<&'static str> {
    match reason {
        None | Some("") => None,
        Some("context_overflow") => Some("context_overflow"),
        Some("long_context_tier") => Some("long_context_tier"),
        Some("payload_too_large") => Some("payload_too_large"),
        Some(_) => Some("other"),
    }
}

/// Accounting that a committed projection re-prices.
#[allow(clippy::struct_field_names)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProjectionAccounting {
    /// Display seed, which may price the pre-projection rough request.
    pub last_prompt_tokens: usize,
    /// Last real provider prompt reading.
    pub last_real_prompt_tokens: usize,
}

impl ProjectionAccounting {
    /// Credit a committed projection against every recorded prompt size.
    ///
    /// A speculative display seed that is not paired with a real reading is discarded. A real
    /// reading loses the provider count the usage anchor was re-priced by, never falling to zero.
    pub fn note_projection_committed(&mut self, credit: usize) {
        let real = self.last_real_prompt_tokens;
        let display = self.last_prompt_tokens;
        if display > 0 && display != real {
            self.last_prompt_tokens = 0;
        }
        if display > 0 && display == real && credit > 0 {
            self.last_prompt_tokens = display.saturating_sub(credit).max(1);
        }
        if credit > 0 && real > 0 {
            self.last_real_prompt_tokens = real.saturating_sub(credit).max(1);
        }
    }
}

fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn row_fingerprint(row: &PruneRow) -> u64 {
    let mut hash = FNV_OFFSET;
    hash = fnv1a_update(hash, row.role.wire_name().as_bytes());
    hash = fnv1a_update(hash, &[0]);
    hash = fnv1a_update(hash, row.content.as_bytes());
    if let Some(id) = &row.tool_call_id {
        hash = fnv1a_update(hash, &[1]);
        hash = fnv1a_update(hash, id.as_bytes());
    }
    for call in &row.tool_calls {
        hash = fnv1a_update(hash, &[2]);
        hash = fnv1a_update(hash, call.id.as_bytes());
        hash = fnv1a_update(hash, &[3]);
        hash = fnv1a_update(hash, call.name.as_bytes());
        hash = fnv1a_update(hash, &[4]);
        hash = fnv1a_update(hash, call.arguments.as_bytes());
    }
    hash = fnv1a_update(
        hash,
        &[
            u8::from(row.signed_thinking),
            u8::from(row.encrypted_reasoning),
        ],
    );
    hash
}

fn prefix_fingerprint_from_priced(priced: &[u64]) -> u64 {
    let mut hash = FNV_OFFSET;
    for fingerprint in priced {
        hash = fnv1a_update(hash, &fingerprint.to_le_bytes());
    }
    hash
}

/// Provider usage anchor bound to the exact rows it priced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PruneUsageAnchor {
    /// Provider prompt tokens at capture.
    pub prompt_tokens: usize,
    /// Provider completion tokens at capture.
    pub completion_tokens: usize,
    /// Number of rows the reading priced.
    pub base_count: usize,
    /// Role of the last priced row.
    pub base_last_role: Option<Role>,
    /// Fingerprint of the last priced row.
    pub base_last_fp: u64,
    /// Fingerprint of the whole priced prefix.
    pub base_prefix_fp: u64,
    /// Whether the reply was discarded, so the next assistant row is not skipped.
    pub prompt_only: bool,
    priced: Vec<u64>,
}

impl PruneUsageAnchor {
    /// Capture an anchor when the provider reported a positive prompt count.
    pub fn capture(
        prompt_tokens: usize,
        completion_tokens: usize,
        rows: &[PruneRow],
    ) -> Option<Self> {
        if prompt_tokens == 0 || rows.is_empty() {
            return None;
        }
        let last = rows.last()?;
        let priced: Vec<u64> = rows.iter().map(row_fingerprint).collect();
        let base_prefix_fp = prefix_fingerprint_from_priced(&priced);
        Some(Self {
            prompt_tokens,
            completion_tokens,
            base_count: rows.len(),
            base_last_role: Some(last.role),
            base_last_fp: row_fingerprint(last),
            base_prefix_fp,
            prompt_only: false,
            priced,
        })
    }
}

fn prune_anchor_prices(rows: &[PruneRow], anchor: &PruneUsageAnchor) -> bool {
    if anchor.base_count == 0 || rows.len() < anchor.base_count {
        return false;
    }
    let prefix = &rows[..anchor.base_count];
    if prefix.len() != anchor.priced.len() {
        return false;
    }
    if !prefix
        .iter()
        .map(row_fingerprint)
        .eq(anchor.priced.iter().copied())
    {
        return false;
    }
    if prefix_fingerprint_from_priced(&anchor.priced) != anchor.base_prefix_fp {
        return false;
    }
    let Some(last) = prefix.last() else {
        return false;
    };
    anchor.base_last_role == Some(last.role) && row_fingerprint(last) == anchor.base_last_fp
}

/// Anchored context size: the provider reading plus a rough estimate of rows appended since.
pub fn prune_anchored_context_tokens(
    rows: &[PruneRow],
    anchor: Option<&PruneUsageAnchor>,
) -> Option<usize> {
    let anchor = anchor?;
    if !prune_anchor_prices(rows, anchor) {
        return None;
    }
    let mut delta_start = anchor.base_count;
    if !anchor.prompt_only
        && rows
            .get(delta_start)
            .is_some_and(|row| row.role == Role::Assistant)
    {
        delta_start = delta_start.saturating_add(1);
    }
    let delta = rows.get(delta_start..).unwrap_or_default();
    Some(
        anchor
            .prompt_tokens
            .saturating_add(anchor.completion_tokens)
            .saturating_add(estimate_messages_tokens_rough(delta)),
    )
}

/// Re-price an anchor for an in-place rewrite of rows it priced.
pub fn repriced_prune_anchor(
    anchor: &PruneUsageAnchor,
    before: &[PruneRow],
    after: &[PruneRow],
) -> Option<PruneUsageAnchor> {
    if before.len() != after.len()
        || anchor.base_count == 0
        || before.len() < anchor.base_count
        || !prune_anchor_prices(before, anchor)
    {
        return None;
    }
    let credit_before = estimate_messages_tokens_rough(&before[..anchor.base_count]);
    let credit_after = estimate_messages_tokens_rough(&after[..anchor.base_count]);
    let credit = credit_before.checked_sub(credit_after)?;
    let prompt_tokens = anchor.prompt_tokens.checked_sub(credit)?;
    if prompt_tokens == 0 {
        return None;
    }
    let last = after.get(anchor.base_count.saturating_sub(1))?;
    let priced: Vec<u64> = after[..anchor.base_count]
        .iter()
        .map(row_fingerprint)
        .collect();
    Some(PruneUsageAnchor {
        prompt_tokens,
        completion_tokens: anchor.completion_tokens,
        base_count: anchor.base_count,
        base_last_role: Some(last.role),
        base_last_fp: row_fingerprint(last),
        base_prefix_fp: prefix_fingerprint_from_priced(&priced),
        prompt_only: anchor.prompt_only,
        priced,
    })
}

/// Recorded sizes re-priced around one committed projection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectionCommit {
    /// Provider prompt tokens the projection removed from the anchor.
    pub credit: usize,
    /// Re-priced usage anchor, when the old anchor still priced the pre-rewrite rows.
    pub usage_anchor: Option<PruneUsageAnchor>,
    /// Re-priced turn-base anchor.
    pub turn_base_anchor: Option<PruneUsageAnchor>,
    /// Updated display and real-reading accounting.
    pub accounting: ProjectionAccounting,
    /// Updated interrupted-turn display snapshot.
    pub display_snapshot: Option<usize>,
}

/// Re-price every recorded size after a committed projection.
#[must_use]
pub fn reprice_after_prune(
    accounting: ProjectionAccounting,
    anchor: Option<&PruneUsageAnchor>,
    turn_base: Option<&PruneUsageAnchor>,
    turn_base_shared: bool,
    before: &[PruneRow],
    after: &[PruneRow],
    display_snapshot: Option<usize>,
) -> ProjectionCommit {
    let usage = anchor.and_then(|value| repriced_prune_anchor(value, before, after));
    let credit = anchor.zip(usage.as_ref()).map_or(0, |(old, new)| {
        old.prompt_tokens.saturating_sub(new.prompt_tokens)
    });
    let turn_base_anchor = if turn_base_shared {
        match (usage.as_ref(), turn_base) {
            (Some(_), _) => usage.clone(),
            (None, Some(base)) => Some(base.clone()),
            (None, None) => None,
        }
    } else {
        turn_base
            .map(|base| repriced_prune_anchor(base, before, after).unwrap_or_else(|| base.clone()))
    };
    let mut updated = accounting;
    updated.note_projection_committed(credit);
    let display_snapshot = display_snapshot.map(|_| updated.last_prompt_tokens);
    ProjectionCommit {
        credit,
        usage_anchor: usage,
        turn_base_anchor,
        accounting: updated,
        display_snapshot,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Lease {
    holder: String,
    expires_at: u64,
}

/// Durable session compression lease.
///
/// The lease is non-re-entrant: the same holder cannot acquire it twice, and a different holder
/// is refused until the current holder releases it or its logical TTL lapses.
#[derive(Debug, Default)]
pub struct SessionCompressionLock {
    leases: BTreeMap<String, Lease>,
}

impl SessionCompressionLock {
    /// Construct an empty lock.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            leases: BTreeMap::new(),
        }
    }

    /// Try to acquire the lease for one session at logical tick `now`.
    pub fn try_acquire(&mut self, session_id: &str, holder: &str, now: u64, ttl: u64) -> bool {
        let occupied = self
            .leases
            .get(session_id)
            .is_some_and(|lease| now < lease.expires_at);
        if occupied {
            return false;
        }
        self.leases.insert(
            session_id.to_owned(),
            Lease {
                holder: holder.to_owned(),
                expires_at: now.saturating_add(ttl),
            },
        );
        true
    }

    /// Release the lease only when `holder` owns it.
    pub fn release(&mut self, session_id: &str, holder: &str) -> bool {
        let owned = self
            .leases
            .get(session_id)
            .is_some_and(|lease| lease.holder.as_str() == holder);
        if owned {
            self.leases.remove(session_id);
            true
        } else {
            false
        }
    }

    /// Current unexpired holder at logical tick `now`.
    pub fn holder(&self, session_id: &str, now: u64) -> Option<&str> {
        self.leases
            .get(session_id)
            .filter(|lease| now < lease.expires_at)
            .map(|lease| lease.holder.as_str())
    }

    /// Drop leases whose TTL has lapsed at logical tick `now`.
    pub fn purge_expired(&mut self, now: u64) {
        self.leases.retain(|_, lease| now < lease.expires_at);
    }
}

/// One recovery outcome with the rebuilt transcript and accounting evidence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverflowPruneOutcome {
    /// Whether to resend or fall back to the summary pass.
    pub action: OverflowPruneAction,
    /// Transcript the caller should use next.
    pub messages: Vec<PruneRow>,
    /// Tool rows the committed prune shortened.
    pub pruned_count: usize,
    /// Rough tokens before the attempt.
    pub tokens_before: usize,
    /// Rough tokens of the returned transcript.
    pub tokens_after: usize,
    /// Rough tokens of the candidate, committed or not.
    pub candidate_tokens: usize,
    /// Rejected request size: the largest of the local estimate, the window, and a quoted prompt.
    pub rejected_tokens: usize,
    /// Post-prune request projection the fit test evaluated.
    pub projected_tokens: usize,
    /// Whether the next request still needs a summary pass.
    pub needs_summarize: bool,
    /// Why recovery fell back to the summary pass.
    pub summarize_reason: Option<OverflowSummarizeReason>,
    /// Display record for a committed prune.
    pub display: Option<PruneDisplay>,
    /// Re-priced recorded sizes for a committed prune.
    pub projection: Option<ProjectionCommit>,
    /// User-facing retry status for a committed prune.
    pub diagnostic_status: Option<String>,
}

#[derive(Debug)]
struct PruneState {
    session_id: String,
    rows: Vec<PruneRow>,
    archives: BTreeMap<String, Vec<u8>>,
    lock: SessionCompressionLock,
    revision: u64,
    prune_commits: u64,
    accounting: ProjectionAccounting,
    usage_anchor: Option<PruneUsageAnchor>,
    turn_base_anchor: Option<PruneUsageAnchor>,
    display_snapshot: Option<usize>,
    faults: PruneFaults,
}

impl PruneState {
    fn new(config: &PruneConfig, rows: Vec<PruneRow>) -> Self {
        Self {
            session_id: config.session_id.clone(),
            rows,
            archives: BTreeMap::new(),
            lock: SessionCompressionLock::new(),
            revision: 0,
            prune_commits: 0,
            accounting: ProjectionAccounting::default(),
            usage_anchor: None,
            turn_base_anchor: None,
            display_snapshot: None,
            faults: PruneFaults::default(),
        }
    }

    fn archive_original(
        &mut self,
        content: &str,
        tool_name: &str,
        call_id: &str,
    ) -> Option<(String, bool)> {
        if self.faults.archive_failures > 0 {
            self.faults.archive_failures = self.faults.archive_failures.saturating_sub(1);
            return None;
        }
        let base = archive_path(&self.session_id, tool_name, call_id, content);
        Some(insert_archive_slot(&mut self.archives, &base, content))
    }
}

/// Deterministic provider-overflow prune engine.
#[derive(Debug)]
pub struct OverflowPruneEngine {
    config: PruneConfig,
    state: Mutex<PruneState>,
}

impl OverflowPruneEngine {
    /// Construct an engine over one transcript.
    #[must_use]
    pub fn new(config: PruneConfig, rows: Vec<PruneRow>) -> Self {
        let state = PruneState::new(&config, rows);
        Self {
            config,
            state: Mutex::new(state),
        }
    }

    /// Install a provider usage anchor captured against the current rows.
    #[must_use]
    pub fn with_usage_anchor(self, anchor: PruneUsageAnchor) -> Self {
        lock_state(&self.state).usage_anchor = Some(anchor);
        self
    }

    /// Install the display and real-reading accounting.
    #[must_use]
    pub fn with_accounting(self, accounting: ProjectionAccounting) -> Self {
        lock_state(&self.state).accounting = accounting;
        self
    }

    /// Current transcript.
    #[must_use]
    pub fn rows(&self) -> Vec<PruneRow> {
        lock_state(&self.state).rows.clone()
    }

    /// Every committed archive, keyed by display path.
    #[must_use]
    pub fn archives(&self) -> BTreeMap<String, Vec<u8>> {
        lock_state(&self.state).archives.clone()
    }

    /// Archived bytes for one display path.
    pub fn archive_bytes(&self, path: &str) -> Option<Vec<u8>> {
        lock_state(&self.state).archives.get(path).cloned()
    }

    /// Number of committed prune generations.
    #[must_use]
    pub fn prune_commits(&self) -> u64 {
        lock_state(&self.state).prune_commits
    }

    /// Current fenced revision.
    #[must_use]
    pub fn revision(&self) -> u64 {
        lock_state(&self.state).revision
    }

    /// Current projection accounting.
    #[must_use]
    pub fn accounting(&self) -> ProjectionAccounting {
        lock_state(&self.state).accounting
    }

    /// Current provider usage anchor.
    pub fn usage_anchor(&self) -> Option<PruneUsageAnchor> {
        lock_state(&self.state).usage_anchor.clone()
    }

    /// Current fault-injection state.
    #[must_use]
    pub fn faults(&self) -> PruneFaults {
        lock_state(&self.state).faults
    }

    /// Configure fault injection.
    pub fn set_faults(&self, faults: PruneFaults) {
        lock_state(&self.state).faults = faults;
    }

    /// Install or clear the provider usage anchor.
    pub fn set_usage_anchor(&self, anchor: Option<PruneUsageAnchor>) {
        lock_state(&self.state).usage_anchor = anchor;
    }

    /// Install or clear the turn-base anchor.
    pub fn set_turn_base_anchor(&self, anchor: Option<PruneUsageAnchor>) {
        lock_state(&self.state).turn_base_anchor = anchor;
    }

    /// Install the projection accounting.
    pub fn set_accounting(&self, accounting: ProjectionAccounting) {
        lock_state(&self.state).accounting = accounting;
    }

    /// Install the interrupted-turn display snapshot.
    pub fn set_display_snapshot(&self, snapshot: Option<usize>) {
        lock_state(&self.state).display_snapshot = snapshot;
    }

    /// Try to acquire the configured session's compression lease.
    pub fn try_acquire_lock(&self, holder: &str, now: u64) -> bool {
        let mut state = lock_state(&self.state);
        state
            .lock
            .try_acquire(&self.config.session_id, holder, now, self.config.lock_ttl)
    }

    /// Release the configured session's compression lease when `holder` owns it.
    pub fn release_lock(&self, holder: &str) -> bool {
        lock_state(&self.state)
            .lock
            .release(&self.config.session_id, holder)
    }

    /// Current unexpired compression lease holder.
    pub fn lock_holder(&self, now: u64) -> Option<String> {
        let state = lock_state(&self.state);
        state
            .lock
            .holder(&self.config.session_id, now)
            .map(str::to_owned)
    }

    /// Run the low-level deterministic overflow prune.
    ///
    /// The caller supplies the fit test that sees the archived candidate before anything durable
    /// is written. This method holds the in-process state mutex but not the session lease; the
    /// recovery flow takes the lease around it.
    pub fn prune_for_overflow<F>(&self, accept: F) -> PruneOutcome
    where
        F: Fn(&[PruneRow]) -> bool,
    {
        let mut state = lock_state(&self.state);
        if self.config.session_binding == SessionBinding::Detached
            || self.config.session_id.is_empty()
        {
            return PruneOutcome::refused(&state, PruneRefusal::NoSessionStore);
        }
        let plan = plan_overflow_prune(&state.rows, &self.config);
        if plan.stubs.is_empty() {
            return PruneOutcome::refused(&state, PruneRefusal::NothingEligible);
        }
        let outcome = commit_planned_prune(&mut state, plan, accept);
        drop(state);
        outcome
    }

    /// Recover one provider context-length rejection.
    ///
    /// Ordering is fixed: engine capability, checkpoint gate, session lease, durable binding,
    /// deterministic plan, archive, fit test, fenced commit, and only then the decision to resend
    /// or summarize. A holder that cannot take the lease never rewrites history.
    pub fn recover(&self, request: &OverflowPruneRequest) -> OverflowPruneOutcome {
        let mut state = lock_state(&self.state);
        if self.config.engine_kind != EngineKind::BuiltIn {
            return summarize_without_prune(
                &state,
                &self.config,
                request,
                OverflowSummarizeReason::NotBuiltInEngine,
            );
        }
        if self.config.checkpoint_gate == CheckpointGate::Required {
            return summarize_without_prune(
                &state,
                &self.config,
                request,
                OverflowSummarizeReason::CheckpointRequired,
            );
        }
        let acquired = state.lock.try_acquire(
            &self.config.session_id,
            &request.lock_holder,
            request.now,
            self.config.lock_ttl,
        );
        if !acquired {
            return summarize_without_prune(
                &state,
                &self.config,
                request,
                OverflowSummarizeReason::LockHeld,
            );
        }
        let outcome = Self::recover_while_locked(&self.config, &mut state, request);
        state
            .lock
            .release(&self.config.session_id, &request.lock_holder);
        drop(state);
        outcome
    }

    #[allow(clippy::too_many_lines)]
    fn recover_while_locked(
        config: &PruneConfig,
        state: &mut PruneState,
        request: &OverflowPruneRequest,
    ) -> OverflowPruneOutcome {
        if config.session_binding == SessionBinding::Detached || config.session_id.is_empty() {
            return summarize_without_prune(
                state,
                config,
                request,
                OverflowSummarizeReason::NoSessionStore,
            );
        }
        let plan = plan_overflow_prune(&state.rows, config);
        if plan.stubs.is_empty() {
            return summarize_without_prune(
                state,
                config,
                request,
                OverflowSummarizeReason::NothingEligible,
            );
        }
        let original = state.rows.clone();
        let before = estimate_messages_tokens_rough(&original);
        let rejected = rejected_tokens(config, request);
        let threshold = config.threshold_tokens;
        let outcome = commit_planned_prune(state, plan, |candidate| {
            let after = estimate_messages_tokens_rough(candidate);
            let freed = before.saturating_sub(after);
            rejected.saturating_sub(freed) < threshold
        });
        if !outcome.committed {
            let reason = outcome.refusal.map_or(
                OverflowSummarizeReason::NothingEligible,
                summarize_reason_for,
            );
            let projected =
                rejected.saturating_sub(before.saturating_sub(outcome.candidate_tokens));
            return summarize_outcome(
                state,
                config,
                request,
                reason,
                outcome.candidate_tokens,
                projected,
            );
        }
        let tokens_after = estimate_messages_tokens_rough(&state.rows);
        let projected = rejected.saturating_sub(before.saturating_sub(tokens_after));
        let needs_summarize = projected >= config.threshold_tokens;
        let display = PruneDisplay::from_commit(
            &config.session_id,
            &original,
            &state.rows,
            outcome.pruned_count,
            request.overflow_reason.as_deref(),
        );
        let diagnostic_status = Some(display.status_line());
        let turn_base_shared = state
            .usage_anchor
            .as_ref()
            .zip(state.turn_base_anchor.as_ref())
            .is_some_and(|(usage, base)| std::ptr::eq(usage, base));
        let anchor = state.usage_anchor.clone();
        let turn_base = state.turn_base_anchor.clone();
        let projection = reprice_after_prune(
            state.accounting,
            anchor.as_ref(),
            turn_base.as_ref(),
            turn_base_shared,
            &original,
            &state.rows,
            state.display_snapshot,
        );
        if let Some(anchor) = projection.usage_anchor.clone() {
            state.usage_anchor = Some(anchor);
        }
        state
            .turn_base_anchor
            .clone_from(&projection.turn_base_anchor);
        state.accounting = projection.accounting;
        state.display_snapshot = projection.display_snapshot;
        let action = if needs_summarize {
            OverflowPruneAction::Summarize
        } else {
            OverflowPruneAction::Resend
        };
        OverflowPruneOutcome {
            action,
            messages: state.rows.clone(),
            pruned_count: outcome.pruned_count,
            tokens_before: before,
            tokens_after,
            candidate_tokens: tokens_after,
            rejected_tokens: rejected,
            projected_tokens: projected,
            needs_summarize,
            summarize_reason: needs_summarize.then_some(OverflowSummarizeReason::PruneWouldNotFit),
            display: Some(display),
            projection: Some(projection),
            diagnostic_status,
        }
    }
}

fn lock_state(state: &Mutex<PruneState>) -> MutexGuard<'_, PruneState> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

fn rejected_tokens(config: &PruneConfig, request: &OverflowPruneRequest) -> usize {
    request
        .request_tokens
        .max(config.context_length)
        .max(quoted_prompt_tokens(&request.error_message))
}

const fn summarize_reason_for(refusal: PruneRefusal) -> OverflowSummarizeReason {
    match refusal {
        PruneRefusal::NoSessionStore => OverflowSummarizeReason::NoSessionStore,
        PruneRefusal::NothingEligible => OverflowSummarizeReason::NothingEligible,
        PruneRefusal::ArchiveFailed | PruneRefusal::ReclaimBelowMinimum => {
            OverflowSummarizeReason::ArchiveFailed
        }
        PruneRefusal::FitRejected => OverflowSummarizeReason::PruneWouldNotFit,
        PruneRefusal::CommitConflict => OverflowSummarizeReason::CommitConflict,
    }
}

fn summarize_without_prune(
    state: &PruneState,
    config: &PruneConfig,
    request: &OverflowPruneRequest,
    reason: OverflowSummarizeReason,
) -> OverflowPruneOutcome {
    let tokens = estimate_messages_tokens_rough(&state.rows);
    let rejected = rejected_tokens(config, request);
    summarize_outcome(state, config, request, reason, tokens, rejected)
}

fn summarize_outcome(
    state: &PruneState,
    config: &PruneConfig,
    request: &OverflowPruneRequest,
    reason: OverflowSummarizeReason,
    candidate_tokens: usize,
    projected_tokens: usize,
) -> OverflowPruneOutcome {
    let messages = state.rows.clone();
    let tokens = estimate_messages_tokens_rough(&messages);
    let rejected = rejected_tokens(config, request);
    OverflowPruneOutcome {
        action: OverflowPruneAction::Summarize,
        messages,
        pruned_count: 0,
        tokens_before: tokens,
        tokens_after: tokens,
        candidate_tokens,
        rejected_tokens: rejected,
        projected_tokens,
        needs_summarize: true,
        summarize_reason: Some(reason),
        display: None,
        projection: None,
        diagnostic_status: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn refused_prune_outcome(
    state: &mut PruneState,
    archives: &[String],
    original: &[PruneRow],
    tokens_before: usize,
    candidate_tokens: usize,
    budget_before: usize,
    budget_after: usize,
    refusal: PruneRefusal,
) -> PruneOutcome {
    for path in archives {
        state.archives.remove(path);
    }
    PruneOutcome {
        messages: original.to_vec(),
        pruned_count: 0,
        committed: false,
        tokens_before,
        tokens_after: tokens_before,
        candidate_tokens,
        budget_before,
        budget_after,
        reclaimed_tokens: budget_before.saturating_sub(budget_after),
        archive_paths: Vec::new(),
        refusal: Some(refusal),
    }
}

#[allow(clippy::too_many_lines)]
fn commit_planned_prune<F>(state: &mut PruneState, plan: PrunePlan, accept: F) -> PruneOutcome
where
    F: Fn(&[PruneRow]) -> bool,
{
    let original = state.rows.clone();
    let tokens_before = estimate_messages_tokens_rough(&original);
    let budget_before = estimate_messages_budget_tokens(&original);
    let expected_revision = state.revision;
    let PrunePlan {
        rows: mut candidate,
        mut stubs,
        ..
    } = plan;
    let mut archives = Vec::new();
    let mut created_archives = Vec::new();
    let mut reverted = 0usize;
    let mut reverted_indices = BTreeSet::new();
    for stub_record in &stubs {
        let Some(source_row) = original.get(stub_record.index) else {
            reverted = reverted.saturating_add(1);
            reverted_indices.insert(stub_record.index);
            continue;
        };
        let Some(target_row) = candidate.get_mut(stub_record.index) else {
            reverted = reverted.saturating_add(1);
            reverted_indices.insert(stub_record.index);
            continue;
        };
        let stub_text = target_row.content.clone();
        if let Some((path, existed)) = state.archive_original(
            &source_row.content,
            &stub_record.tool_name,
            &stub_record.tool_call_id,
        ) {
            target_row.content = with_archive_pointer(&stub_text, &path);
            if !existed {
                created_archives.push(path.clone());
            }
            archives.push(path);
        } else {
            target_row.clone_from(source_row);
            reverted = reverted.saturating_add(1);
            reverted_indices.insert(stub_record.index);
        }
    }
    stubs.retain(|planned| !reverted_indices.contains(&planned.index));
    // Archive rollback runs before the rule is attached: a failed annotated row must not take the
    // only safety suffix with it while another pruned skill marker survives.
    apply_skill_safety_rule(&mut candidate, &mut stubs);
    let pruned_count = stubs.len();
    let archived_tokens = estimate_messages_tokens_rough(&candidate);
    let budget_after = estimate_messages_budget_tokens(&candidate);
    let reclaimed = budget_before.saturating_sub(budget_after);
    if pruned_count == 0 || reclaimed == 0 {
        let refusal = if reverted > 0 {
            PruneRefusal::ArchiveFailed
        } else {
            PruneRefusal::ReclaimBelowMinimum
        };
        return refused_prune_outcome(
            state,
            &created_archives,
            &original,
            tokens_before,
            archived_tokens,
            budget_before,
            budget_after,
            refusal,
        );
    }
    if !accept(&candidate) {
        return refused_prune_outcome(
            state,
            &created_archives,
            &original,
            tokens_before,
            archived_tokens,
            budget_before,
            budget_after,
            PruneRefusal::FitRejected,
        );
    }
    if state.faults.commit_fails || state.revision != expected_revision {
        state.faults.commit_fails = false;
        return refused_prune_outcome(
            state,
            &created_archives,
            &original,
            tokens_before,
            archived_tokens,
            budget_before,
            budget_after,
            PruneRefusal::CommitConflict,
        );
    }
    state.faults.commit_fails = false;
    state.revision = state.revision.saturating_add(1);
    state.prune_commits = state.prune_commits.saturating_add(1);
    state.rows.clone_from(&candidate);
    PruneOutcome {
        messages: candidate,
        pruned_count,
        committed: true,
        tokens_before,
        tokens_after: archived_tokens,
        candidate_tokens: archived_tokens,
        budget_before,
        budget_after,
        reclaimed_tokens: reclaimed,
        archive_paths: archives,
        refusal: None,
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::similar_names, clippy::useless_vec)]

    use std::collections::BTreeSet;
    use std::sync::Arc;

    use super::*;

    fn no_pending_config() -> PruneConfig {
        PruneConfig {
            protect_last_n: 0,
            tail_token_budget: 0,
            protect_first_n: 1,
            session_id: String::from("session-1"),
            ..PruneConfig::new(64_000, 48_000)
        }
    }

    fn read_round(id: &str, chars: usize) -> Vec<PruneRow> {
        vec![
            PruneRow::assistant_with_calls(
                "",
                vec![ToolCall::new(
                    id,
                    "read_file",
                    format!(r#"{{"path":"{id}.txt"}}"#),
                )],
            ),
            PruneRow::tool("x".repeat(chars), id),
        ]
    }

    fn skill_round(id: &str, name: &str, chars: usize) -> Vec<PruneRow> {
        let body = "s".repeat(chars);
        let content = format!("{id}:{name}:{body}");
        vec![
            PruneRow::assistant_with_calls(
                "",
                vec![ToolCall::new(
                    id,
                    "skill_view",
                    format!(r#"{{"name":"{name}"}}"#),
                )],
            ),
            PruneRow::tool(content, id),
        ]
    }

    fn completed_read_transcript(rounds: usize, chars: usize) -> Vec<PruneRow> {
        let mut rows = vec![PruneRow::system("system"), PruneRow::user("hello")];
        for index in 0..rounds {
            let id = format!("call_{index}");
            rows.extend(read_round(&id, chars));
        }
        rows.push(PruneRow::assistant("done"));
        rows
    }

    fn overflow_request(prompt: usize) -> OverflowPruneRequest {
        let error = if prompt == 0 {
            String::from("This model's maximum context length is 64,000 tokens.")
        } else {
            format!(
                "This model's maximum context length is 64,000 tokens. However, your messages resulted in {prompt} tokens."
            )
        };
        OverflowPruneRequest {
            request_tokens: 64_000,
            overflow_reason: Some(String::from("context_overflow")),
            ..OverflowPruneRequest::new(error, 64_000)
        }
    }

    fn tool_indices(rows: &[PruneRow]) -> Vec<usize> {
        rows.iter()
            .enumerate()
            .filter(|(_, row)| row.role == Role::Tool)
            .map(|(index, _)| index)
            .collect()
    }

    fn generated_transcript(seed: usize) -> Vec<PruneRow> {
        let mut rows = vec![
            PruneRow::system("system"),
            PruneRow::user(format!("seed {seed}")),
        ];
        let rounds = 1 + (seed % 5);
        let sizes = [200usize, 2_500, 12_000, 40_000];
        for round in 0..rounds {
            let id = format!("call_{seed}_{round}");
            let size = sizes[(seed + round) % sizes.len()];
            let tool = if (seed + round).is_multiple_of(2) {
                "read_file"
            } else {
                "terminal"
            };
            let args = if tool == "read_file" {
                format!(r#"{{"path":"{id}.txt"}}"#)
            } else {
                format!(r#"{{"command":"cat {id}.txt"}}"#)
            };
            rows.push(PruneRow::assistant_with_calls(
                "",
                vec![ToolCall::new(id.as_str(), tool, args)],
            ));
            let content = if tool == "read_file" {
                "x".repeat(size)
            } else {
                let output = "t".repeat(size);
                format!(r#"{{"output":"{output}","exit_code":0}}"#)
            };
            rows.push(PruneRow::tool(content, id.as_str()));
        }
        if seed.is_multiple_of(3) {
            let width = 2 + (seed % 3);
            let calls: Vec<ToolCall> = (0..width)
                .map(|index| {
                    ToolCall::new(
                        format!("p_{seed}_{index}"),
                        "read_file",
                        format!(r#"{{"path":"p{index}.txt"}}"#),
                    )
                })
                .collect();
            let pending_start = rows.len() + 1;
            rows.push(PruneRow::assistant_with_calls("", calls));
            for index in 0..width {
                rows.push(PruneRow::tool(
                    "p".repeat(30_000),
                    format!("p_{seed}_{index}"),
                ));
            }
            assert_eq!(pending_start, rows.len().saturating_sub(width));
        } else {
            rows.push(PruneRow::assistant("done"));
        }
        rows
    }

    #[test]
    #[allow(clippy::cognitive_complexity)]
    fn quoted_prompt_size_is_the_prompt_never_the_maximum() {
        let prompts = [1_000usize, 9_999, 64_000, 9_999_999];
        let maximums = [1_000usize, 32_000, 9_999_999];
        let outs = [1usize, 999, 99_999];
        for &prompt in &prompts {
            for &maximum in &maximums {
                for &out in &outs {
                    for commas in [false, true] {
                        let number = if commas {
                            format_count(prompt)
                        } else {
                            prompt.to_string()
                        };
                        for wording in 0..4 {
                            let message = match wording {
                                0 => format!(
                                    "prompt is too long: {number} tokens > {maximum} maximum"
                                ),
                                1 => format!(
                                    "input length and `max_tokens` exceed context limit: {number} + {out} > {maximum}, decrease input length"
                                ),
                                2 => format!(
                                    "This model's maximum context length is {maximum} tokens. However, your messages resulted in {number} tokens."
                                ),
                                _ => format!(
                                    "This model's maximum context length is {maximum} tokens. However, you requested {} tokens ({number} in the messages, {out} in the completion).",
                                    prompt.saturating_add(out)
                                ),
                            };
                            assert_eq!(quoted_prompt_tokens(&message), prompt, "{message}");
                            assert_eq!(
                                quoted_prompt_tokens(&format!(
                                    "This model's maximum context length is {maximum} tokens."
                                )),
                                0
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn quoted_prompt_size_rejects_out_of_range_and_missing_values() {
        assert_eq!(
            quoted_prompt_tokens("your messages resulted in 100,000,000 tokens"),
            MAX_QUOTED_PROMPT_TOKENS
        );
        assert_eq!(
            quoted_prompt_tokens("your messages resulted in 100,000,001 tokens"),
            0
        );
        assert_eq!(
            quoted_prompt_tokens("your messages resulted in more tokens"),
            0
        );
        assert_eq!(quoted_prompt_tokens("nothing to quote here"), 0);
    }

    #[test]
    fn quoted_prompt_size_tolerates_flexible_ascii_whitespace() {
        let cases = [
            (
                "prompt  is too long : 120,000 tokens > 64,000 maximum",
                120_000,
            ),
            (
                "input length and `max_tokens`\n\texceed   context limit : 90,000 + 6,000 > 64,000",
                90_000,
            ),
            (
                "This model's maximum context length is 64,000 tokens. However, your messages   resulted in 87,654 tokens.",
                87_654,
            ),
            (
                "This model's maximum context length is 64,000 tokens. However, you requested 54,421 tokens (54,321   in the messages, 100 in the completion).",
                54_321,
            ),
        ];
        for (message, expected) in cases {
            assert_eq!(quoted_prompt_tokens(message), expected, "{message}");
        }
    }

    #[test]
    fn format_count_groups_thousands() {
        assert_eq!(format_count(0), "0");
        assert_eq!(format_count(999), "999");
        assert_eq!(format_count(1_000), "1,000");
        assert_eq!(format_count(9_999_999), "9,999,999");
    }

    #[test]
    fn wire_shadow_is_stable_serialized_json() {
        let row = PruneRow::assistant_with_calls(
            "inspecting",
            vec![ToolCall::new("c1", "read_file", r#"{"path":"a.txt"}"#)],
        );
        let wire = row_wire_text(&row);
        let parsed = serde_json::from_str::<Value>(&wire);
        assert!(parsed.is_ok(), "{wire}");
        if let Ok(value) = parsed {
            assert_eq!(value["role"], "assistant");
            assert_eq!(value["content"], "inspecting");
            assert_eq!(value["tool_calls"][0]["id"], "c1");
            assert_eq!(value["tool_calls"][0]["arguments"]["path"], "a.txt");
        }
        assert_eq!(wire, row_wire_text(&row));
    }

    #[test]
    fn stub_quotes_character_count_not_byte_count() {
        let body = "\u{e9}".repeat(1_000);
        let args = r#"{"path":"notes.txt"}"#;
        let stub = summarize_tool_result("read_file", args, &body);
        assert!(stub.contains("(1,000 chars)"), "{stub}");
        assert!(!stub.contains("(2,000 chars)"), "{stub}");
        assert_eq!(body.chars().count(), 1_000);
        assert_eq!(body.len(), 2_000);
        let dense = "\u{6f22}".repeat(500);
        let dense_stub = summarize_tool_result("read_file", args, &dense);
        assert!(dense_stub.contains("(500 chars)"), "{dense_stub}");
    }

    #[test]
    fn successful_skill_view_loads_always_emit_the_prune_marker() {
        let args = r#"{"name":"alpha"}"#;
        let raw = "loaded skill instructions ".repeat(80);
        let stub = summarize_tool_result("skill_view", args, &raw);
        assert!(stub.contains(&skill_pruned_marker("alpha")), "{stub}");

        let prior_marker = format!("{raw}\n{}", skill_pruned_marker("alpha"));
        let restubbed = summarize_tool_result("skill_view", args, &prior_marker);
        assert_eq!(
            restubbed.matches("[SKILL_PRUNED:").count(),
            1,
            "{restubbed}"
        );

        let mentions_failed = format!(
            "# Diagnostics\nWhen the health check reports FAILED, inspect the logs.\n{}",
            "guide details ".repeat(80)
        );
        let stub_with_failed_prose = summarize_tool_result("skill_view", args, &mentions_failed);
        assert!(
            stub_with_failed_prose.contains(&skill_pruned_marker("alpha")),
            "{stub_with_failed_prose}"
        );
        assert!(
            !stub_with_failed_prose.contains("name=alpha FAILED"),
            "{stub_with_failed_prose}"
        );

        let failed = summarize_tool_result("skill_view", args, r#"{"success":false}"#);
        assert!(!failed.contains("[SKILL_PRUNED:"), "{failed}");

        let prior_failed_stub = summarize_tool_result(
            "skill_view",
            args,
            "[skill_view] name=alpha FAILED (120 chars)",
        );
        assert!(
            prior_failed_stub.contains("name=alpha FAILED"),
            "{prior_failed_stub}"
        );
        assert!(
            !prior_failed_stub.contains("[SKILL_PRUNED:"),
            "{prior_failed_stub}"
        );
    }

    #[test]
    fn archive_pointer_names_a_byte_exact_original() {
        let rows = completed_read_transcript(4, 40_000);
        let engine = OverflowPruneEngine::new(no_pending_config(), rows.clone());
        let outcome = engine.recover(&overflow_request(0));
        assert_eq!(outcome.action, OverflowPruneAction::Resend);
        assert_eq!(outcome.pruned_count, 4);
        assert!(!outcome.needs_summarize);
        let stored = engine.rows();
        assert_eq!(stored.len(), rows.len());
        let archives = engine.archives();
        assert_eq!(archives.len(), 4);
        for index in tool_indices(&rows) {
            assert!(has_archive_pointer(&stored[index].content));
            let pointer = stored[index]
                .content
                .rsplit_once(ARCHIVE_POINTER_SEP)
                .map(|(_, path)| path);
            assert!(pointer.is_some());
            if let Some(pointer) = pointer {
                assert!(pointer.starts_with("~/cache/pruned/"));
                assert_eq!(
                    archives.get(pointer).map(Vec::as_slice),
                    Some(rows[index].content.as_bytes())
                );
            }
        }
        assert_eq!(engine.prune_commits(), 1);
        assert_eq!(engine.lock_holder(0), None);
        let malicious = archive_path("../../etc", "../tool", "a/b", "body");
        assert!(malicious.starts_with("~/cache/pruned/"));
        assert!(!malicious.contains("../"));
    }

    #[test]
    fn archive_slots_never_overwrite_distinct_bytes() {
        let base = archive_path("session-1", "read_file", "call-1", "payload-a");
        assert_eq!(
            base.strip_suffix(".txt")
                .and_then(|stem| stem.rsplit('_').next())
                .map(str::len),
            Some(64),
            "archive names carry the full SHA-256 digest: {base}"
        );
        let mut archives = BTreeMap::new();
        let (first_path, first_existed) = insert_archive_slot(&mut archives, &base, "payload-a");
        let (second_path, second_existed) = insert_archive_slot(&mut archives, &base, "payload-b");
        let (reused_path, reused_existed) = insert_archive_slot(&mut archives, &base, "payload-a");

        assert_eq!(first_path, base);
        assert!(!first_existed);
        assert_ne!(second_path, base);
        assert!(second_path.ends_with("-1.txt"), "{second_path}");
        assert!(!second_existed);
        assert_eq!(reused_path, first_path);
        assert!(reused_existed);
        assert_eq!(
            archives.get(&base).map(Vec::as_slice),
            Some(b"payload-a".as_slice())
        );
        assert_eq!(
            archives.get(&second_path).map(Vec::as_slice),
            Some(b"payload-b".as_slice())
        );
    }

    #[test]
    fn archive_rollback_preserves_a_pre_existing_collision_entry() {
        let rows = completed_read_transcript(2, 40_000);
        let engine = OverflowPruneEngine::new(no_pending_config(), rows.clone());
        let first_index = tool_indices(&rows)[0];
        let first = &rows[first_index];
        let base = archive_path(
            "session-1",
            "read_file",
            first.tool_call_id.as_deref().unwrap_or_default(),
            &first.content,
        );
        let preexisting = b"pre-existing colliding archive".to_vec();
        lock_state(&engine.state)
            .archives
            .insert(base.clone(), preexisting.clone());

        let outcome = engine.prune_for_overflow(|_| false);
        assert_eq!(outcome.refusal, Some(PruneRefusal::FitRejected));
        assert_eq!(engine.rows(), rows);
        let archives = engine.archives();
        assert_eq!(archives.get(&base), Some(&preexisting));
        assert_eq!(
            archives.len(),
            1,
            "rollback removed only its own archive path"
        );
    }

    #[test]
    fn archive_pointer_is_inserted_before_the_skill_safety_rule() {
        let content = format!("[skill_view] name=alpha (1,000 chars){SKILL_SAFETY_SUFFIX}");
        let pointed = with_archive_pointer(&content, "~/cache/pruned/alpha.txt");
        assert!(has_archive_pointer(&pointed));
        let pointer_at = pointed.find(ARCHIVE_POINTER_SEP);
        let rule_at = pointed.find(SKILL_SAFETY_SUFFIX);
        assert!(pointer_at.is_some());
        assert!(rule_at.is_some());
        if let (Some(pointer_at), Some(rule_at)) = (pointer_at, rule_at) {
            assert!(pointer_at < rule_at);
        }
    }

    #[test]
    fn pending_tool_round_stays_whole() {
        let mut rows = vec![PruneRow::system("system"), PruneRow::user("hello")];
        for index in 0..3 {
            let id = format!("old_{index}");
            rows.extend(read_round(&id, 28_000));
        }
        let calls: Vec<ToolCall> = (0..3)
            .map(|index| {
                ToolCall::new(
                    format!("p{index}"),
                    "read_file",
                    format!(r#"{{"path":"p{index}.txt"}}"#),
                )
            })
            .collect();
        rows.push(PruneRow::assistant_with_calls("", calls));
        for index in 0..3 {
            rows.push(PruneRow::tool("p".repeat(30_000), format!("p{index}")));
        }
        let pending_start = rows.len().saturating_sub(3);
        let config = PruneConfig {
            protect_last_n: 0,
            tail_token_budget: 0,
            protect_first_n: 1,
            session_id: String::from("session-1"),
            ..PruneConfig::new(64_000, 48_000)
        };
        let plan = plan_overflow_prune(&rows, &config);
        assert_eq!(plan.pending_round, Some((pending_start, rows.len())));
        assert_eq!(&plan.rows[pending_start..], &rows[pending_start..]);
        let engine = OverflowPruneEngine::new(config, rows.clone());
        let outcome = engine.recover(&overflow_request(0));
        assert_eq!(outcome.action, OverflowPruneAction::Resend);
        assert_eq!(outcome.pruned_count, 3);
        let stored = engine.rows();
        assert_eq!(&stored[pending_start..], &rows[pending_start..]);
        for index in tool_indices(&rows).into_iter().take(3) {
            assert!(has_archive_pointer(&stored[index].content));
        }
        assert_eq!(engine.archives().len(), 3);
    }

    #[test]
    fn signed_replay_rows_stay_whole() {
        let mut rows = vec![PruneRow::system("system"), PruneRow::user("hello")];
        for index in 0..3 {
            let id = format!("old_{index}");
            rows.extend(read_round(&id, 40_000));
        }
        rows.push(PruneRow::user("new turn"));
        rows.push(PruneRow::tool("s".repeat(40_000), "signed_tool"));
        rows.push(PruneRow::assistant_signed("signed thinking"));
        rows.push(PruneRow::assistant("done"));
        let span = prune_signed_replay_span(&rows);
        assert_eq!(span, Some((8, 11)));
        let config = no_pending_config();
        let plan = plan_overflow_prune(&rows, &config);
        assert!(plan.frozen_indices.contains(&9));
        assert_eq!(plan.rows[9], rows[9]);
        assert_ne!(plan.rows[3], rows[3]);
        assert!(plan.restored_count >= 1);
        let engine = OverflowPruneEngine::new(config, rows);
        let outcome = engine.recover(&overflow_request(0));
        assert_eq!(outcome.action, OverflowPruneAction::Resend);
        assert_eq!(outcome.pruned_count, 3);
        let stored = engine.rows();
        assert!(!has_archive_pointer(&stored[9].content));
        assert!(has_archive_pointer(&stored[3].content));
    }

    #[test]
    fn lock_is_non_reentrant_and_holder_scoped() {
        let mut lock = SessionCompressionLock::new();
        assert!(lock.try_acquire("s", "a", 0, 100));
        assert!(!lock.try_acquire("s", "a", 0, 100));
        assert!(!lock.try_acquire("s", "b", 0, 100));
        assert_eq!(lock.holder("s", 0), Some("a"));
        assert!(!lock.release("s", "b"));
        assert_eq!(lock.holder("s", 0), Some("a"));
        assert!(lock.release("s", "a"));
        assert_eq!(lock.holder("s", 0), None);
        assert!(lock.try_acquire("s", "b", 0, 100));
        assert_eq!(lock.holder("s", 10), Some("b"));
        assert_eq!(lock.holder("s", 100), None);
        assert!(lock.try_acquire("s", "c", 100, 10));
        assert_eq!(lock.holder("s", 100), Some("c"));
    }

    #[test]
    fn a_held_lock_falls_back_without_rewriting() {
        let rows = completed_read_transcript(4, 40_000);
        let engine = OverflowPruneEngine::new(no_pending_config(), rows.clone());
        assert!(engine.try_acquire_lock("other-writer", 0));
        let outcome = engine.recover(&overflow_request(0));
        assert_eq!(outcome.action, OverflowPruneAction::Summarize);
        assert_eq!(
            outcome.summarize_reason,
            Some(OverflowSummarizeReason::LockHeld)
        );
        assert_eq!(engine.rows(), rows);
        assert!(engine.archives().is_empty());
        assert_eq!(engine.lock_holder(0).as_deref(), Some("other-writer"));
        assert!(engine.release_lock("other-writer"));
    }

    #[test]
    fn concurrent_recovery_commits_exactly_once() {
        let rows = completed_read_transcript(4, 40_000);
        let engine = Arc::new(OverflowPruneEngine::new(no_pending_config(), rows));
        let mut handles = Vec::new();
        for index in 0..8usize {
            let engine = Arc::clone(&engine);
            handles.push(std::thread::spawn(move || {
                let request = OverflowPruneRequest {
                    lock_holder: format!("worker-{index}"),
                    ..overflow_request(0)
                };
                engine.recover(&request)
            }));
        }
        let outcomes: Vec<OverflowPruneOutcome> = handles
            .into_iter()
            .filter_map(|handle| handle.join().ok())
            .collect();
        assert_eq!(outcomes.len(), 8);
        let resends = outcomes
            .iter()
            .filter(|outcome| outcome.action == OverflowPruneAction::Resend)
            .count();
        assert_eq!(resends, 1);
        assert_eq!(engine.prune_commits(), 1);
        assert_eq!(engine.archives().len(), 4);
        assert_eq!(engine.lock_holder(0), None);
    }

    #[test]
    fn post_prune_reprice_lowers_anchor_and_accounting() {
        let rows = completed_read_transcript(4, 40_000);
        let anchor = PruneUsageAnchor::capture(60_000, 5, &rows);
        let Some(anchor) = anchor else {
            panic!("anchor should capture");
        };
        let engine = OverflowPruneEngine::new(no_pending_config(), rows)
            .with_usage_anchor(anchor.clone())
            .with_accounting(ProjectionAccounting {
                last_prompt_tokens: 50_000,
                last_real_prompt_tokens: 60_000,
            });
        let outcome = engine.recover(&overflow_request(0));
        assert_eq!(outcome.action, OverflowPruneAction::Resend);
        let new_anchor = engine.usage_anchor();
        assert!(new_anchor.is_some());
        if let Some(new_anchor) = new_anchor {
            assert!(new_anchor.prompt_tokens < 60_000);
            assert!(new_anchor.prompt_tokens > 0);
            let stored = engine.rows();
            assert_eq!(
                prune_anchored_context_tokens(&stored, Some(&new_anchor)),
                Some(
                    new_anchor
                        .prompt_tokens
                        .saturating_add(new_anchor.completion_tokens)
                )
            );
            let credit = anchor
                .prompt_tokens
                .saturating_sub(new_anchor.prompt_tokens);
            assert!(credit > 0);
            let accounting = engine.accounting();
            assert_eq!(accounting.last_prompt_tokens, 0);
            assert_eq!(
                accounting.last_real_prompt_tokens,
                60_000usize.saturating_sub(credit).max(1)
            );
        }
        assert!(outcome.projection.is_some());
        assert!(outcome.tokens_after < outcome.tokens_before);
    }

    #[test]
    fn reprice_discards_speculative_seed_and_never_zeroes_real_readings() {
        let mut accounting = ProjectionAccounting {
            last_prompt_tokens: 50_000,
            last_real_prompt_tokens: 40_000,
        };
        accounting.note_projection_committed(10_000);
        assert_eq!(accounting.last_prompt_tokens, 0);
        assert_eq!(accounting.last_real_prompt_tokens, 30_000);
        let mut accounting = ProjectionAccounting {
            last_prompt_tokens: 5_000,
            last_real_prompt_tokens: 5_000,
        };
        accounting.note_projection_committed(10_000);
        assert_eq!(accounting.last_prompt_tokens, 1);
        assert_eq!(accounting.last_real_prompt_tokens, 1);
    }

    #[test]
    fn stale_anchor_is_not_repriced() {
        let rows = completed_read_transcript(2, 2_000);
        let anchor = PruneUsageAnchor::capture(10_000, 0, &rows);
        let Some(anchor) = anchor else {
            panic!("anchor should capture");
        };
        let mut changed = rows;
        changed[1].content.push_str(" changed");
        assert!(prune_anchored_context_tokens(&changed, Some(&anchor)).is_none());
        assert!(repriced_prune_anchor(&anchor, &changed, &changed).is_none());
        let projection = reprice_after_prune(
            ProjectionAccounting::default(),
            Some(&anchor),
            None,
            false,
            &changed,
            &changed,
            None,
        );
        assert_eq!(projection.credit, 0);
        assert!(projection.usage_anchor.is_none());
    }

    #[test]
    fn failed_reprice_preserves_the_existing_usage_anchor() {
        let rows = completed_read_transcript(3, 40_000);
        let mut anchor_rows = rows.clone();
        anchor_rows[1].content.push_str(" changed after capture");
        let Some(anchor) = PruneUsageAnchor::capture(60_000, 5, &anchor_rows) else {
            panic!("anchor should capture");
        };
        let engine =
            OverflowPruneEngine::new(no_pending_config(), rows).with_usage_anchor(anchor.clone());
        let outcome = engine.recover(&overflow_request(0));
        assert_eq!(outcome.action, OverflowPruneAction::Resend);
        assert!(
            outcome
                .projection
                .as_ref()
                .is_some_and(|projection| projection.usage_anchor.is_none())
        );
        assert_eq!(engine.usage_anchor(), Some(anchor));
    }

    #[test]
    fn a_prune_that_cannot_fit_falls_back_to_summary() {
        let rows = completed_read_transcript(3, 28_000);
        let engine = OverflowPruneEngine::new(no_pending_config(), rows.clone());
        let outcome = engine.recover(&overflow_request(128_000));
        assert_eq!(outcome.action, OverflowPruneAction::Summarize);
        assert_eq!(
            outcome.summarize_reason,
            Some(OverflowSummarizeReason::PruneWouldNotFit)
        );
        assert_eq!(engine.rows(), rows);
        assert!(engine.archives().is_empty());
        assert_eq!(engine.prune_commits(), 0);
        assert!(outcome.projected_tokens >= 48_000);
        assert!(outcome.candidate_tokens < outcome.tokens_before);
    }

    #[test]
    fn an_honest_quote_prunes_and_resends_without_a_summary() {
        let rows = completed_read_transcript(3, 28_000);
        let engine = OverflowPruneEngine::new(no_pending_config(), rows);
        let outcome = engine.recover(&overflow_request(60_000));
        assert_eq!(outcome.action, OverflowPruneAction::Resend);
        assert!(!outcome.needs_summarize);
        assert!(outcome.projected_tokens < 48_000);
        assert!(outcome.display.is_some());
        assert!(outcome.diagnostic_status.is_some());
    }

    #[test]
    fn nothing_to_prune_still_summarizes() {
        let rows = vec![
            PruneRow::system("system"),
            PruneRow::user("x".repeat(30_000)),
            PruneRow::assistant("y".repeat(30_000)),
        ];
        let engine = OverflowPruneEngine::new(no_pending_config(), rows.clone());
        let outcome = engine.recover(&overflow_request(0));
        assert_eq!(outcome.action, OverflowPruneAction::Summarize);
        assert_eq!(
            outcome.summarize_reason,
            Some(OverflowSummarizeReason::NothingEligible)
        );
        assert_eq!(engine.rows(), rows);
        assert!(engine.archives().is_empty());
    }

    #[test]
    fn a_second_rejection_after_a_prune_summarizes() {
        let rows = completed_read_transcript(4, 40_000);
        let engine = OverflowPruneEngine::new(no_pending_config(), rows);
        let first = engine.recover(&overflow_request(0));
        assert_eq!(first.action, OverflowPruneAction::Resend);
        let stored = engine.rows();
        let archives = engine.archives();
        let second = engine.recover(&overflow_request(0));
        assert_eq!(second.action, OverflowPruneAction::Summarize);
        assert_eq!(
            second.summarize_reason,
            Some(OverflowSummarizeReason::NothingEligible)
        );
        assert_eq!(engine.rows(), stored);
        assert_eq!(engine.archives(), archives);
        assert_eq!(engine.prune_commits(), 1);
    }

    #[test]
    fn checkpoint_then_lock_then_store_ordering_is_fixed() {
        let rows = completed_read_transcript(3, 28_000);
        let checkpoint_config = PruneConfig {
            checkpoint_gate: CheckpointGate::Required,
            session_binding: SessionBinding::Detached,
            session_id: String::from("session-1"),
            ..no_pending_config()
        };
        let engine = OverflowPruneEngine::new(checkpoint_config, rows.clone());
        assert!(engine.try_acquire_lock("other-writer", 0));
        let outcome = engine.recover(&overflow_request(0));
        assert_eq!(
            outcome.summarize_reason,
            Some(OverflowSummarizeReason::CheckpointRequired)
        );
        assert_eq!(engine.rows(), rows);
        assert!(engine.archives().is_empty());
        assert_eq!(engine.lock_holder(0).as_deref(), Some("other-writer"));

        let lock_config = PruneConfig {
            checkpoint_gate: CheckpointGate::Off,
            session_binding: SessionBinding::Detached,
            session_id: String::from("session-1"),
            ..no_pending_config()
        };
        let engine = OverflowPruneEngine::new(lock_config, rows.clone());
        assert!(engine.try_acquire_lock("other-writer", 0));
        let outcome = engine.recover(&overflow_request(0));
        assert_eq!(
            outcome.summarize_reason,
            Some(OverflowSummarizeReason::LockHeld)
        );
        assert_eq!(engine.rows(), rows);
        assert_eq!(engine.lock_holder(0).as_deref(), Some("other-writer"));
        assert!(engine.release_lock("other-writer"));
        let outcome = engine.recover(&overflow_request(0));
        assert_eq!(
            outcome.summarize_reason,
            Some(OverflowSummarizeReason::NoSessionStore)
        );

        let plugin_config = PruneConfig {
            engine_kind: EngineKind::Plugin,
            ..no_pending_config()
        };
        let engine = OverflowPruneEngine::new(plugin_config, rows.clone());
        let outcome = engine.recover(&overflow_request(0));
        assert_eq!(
            outcome.summarize_reason,
            Some(OverflowSummarizeReason::NotBuiltInEngine)
        );
        assert_eq!(engine.rows(), rows);
        assert!(engine.archives().is_empty());
    }

    #[test]
    fn a_refused_fit_discards_every_archive() {
        let rows = completed_read_transcript(3, 40_000);
        let engine = OverflowPruneEngine::new(no_pending_config(), rows.clone());
        let outcome = engine.prune_for_overflow(|_| false);
        assert!(!outcome.committed);
        assert_eq!(outcome.refusal, Some(PruneRefusal::FitRejected));
        assert_eq!(engine.rows(), rows);
        assert!(engine.archives().is_empty());
        assert_eq!(engine.prune_commits(), 0);
    }

    #[test]
    fn an_archive_failure_keeps_that_original_and_commits_the_rest() {
        let rows = completed_read_transcript(3, 40_000);
        let engine = OverflowPruneEngine::new(no_pending_config(), rows.clone());
        engine.set_faults(PruneFaults {
            archive_failures: 1,
            commit_fails: false,
        });
        let outcome = engine.recover(&overflow_request(0));
        assert_eq!(outcome.action, OverflowPruneAction::Resend);
        assert_eq!(outcome.pruned_count, 2);
        let stored = engine.rows();
        let indices = tool_indices(&rows);
        assert_eq!(indices.len(), 3);
        assert_eq!(stored[indices[0]], rows[indices[0]]);
        assert!(has_archive_pointer(&stored[indices[1]].content));
        assert!(has_archive_pointer(&stored[indices[2]].content));
        assert_eq!(engine.archives().len(), 2);
        assert_eq!(engine.faults().archive_failures, 0);
    }

    #[test]
    fn a_commit_conflict_discards_archives_and_rows() {
        let rows = completed_read_transcript(3, 40_000);
        let engine = OverflowPruneEngine::new(no_pending_config(), rows.clone());
        engine.set_faults(PruneFaults {
            archive_failures: 0,
            commit_fails: true,
        });
        let outcome = engine.recover(&overflow_request(0));
        assert_eq!(outcome.action, OverflowPruneAction::Summarize);
        assert_eq!(
            outcome.summarize_reason,
            Some(OverflowSummarizeReason::CommitConflict)
        );
        assert_eq!(engine.rows(), rows);
        assert!(engine.archives().is_empty());
        assert_eq!(engine.prune_commits(), 0);
        assert!(!engine.faults().commit_fails);
    }

    #[test]
    fn protected_skills_survive_recent_and_tail_references() {
        let mut rows = vec![PruneRow::system("system")];
        rows.extend(skill_round("old", "prunable-skill", 10_000));
        rows.extend(skill_round("mentioned", "tail-skill", 10_000));
        for index in 0..10 {
            rows.push(PruneRow::user(format!("filler {index}")));
        }
        rows.extend(skill_round("recent", "recent-skill", 10_000));
        rows.push(PruneRow::user("Please reuse TAIL-SKILL now."));
        rows.push(PruneRow::assistant("done"));

        let config = PruneConfig {
            protect_last_n: 4,
            tail_token_budget: 0,
            protect_first_n: 1,
            session_id: String::from("session-1"),
            ..PruneConfig::new(64_000, 48_000)
        };
        let plan = plan_overflow_prune(&rows, &config);
        assert_eq!(plan.boundary, 15);
        let protected = collect_protected_skill_names(&rows, plan.boundary);
        assert!(protected.contains("recent-skill"), "{protected:?}");
        assert!(protected.contains("tail-skill"), "{protected:?}");
        assert!(!protected.contains("prunable-skill"), "{protected:?}");
        assert_eq!(plan.stubs.len(), 1);
        assert_eq!(plan.stubs[0].index, 2);
        assert_ne!(plan.rows[2], rows[2]);
        assert_eq!(plan.rows[4], rows[4]);
        assert_eq!(plan.rows[16], rows[16]);
    }

    #[test]
    fn safety_rule_follows_frozen_row_restoration() {
        let mut rows = vec![PruneRow::system("system"), PruneRow::user("start")];
        rows.extend(skill_round("frozen", "frozen-skill", 10_000));
        rows.push(PruneRow::assistant("middle"));
        rows.extend(skill_round("survivor", "survivor-skill", 10_000));
        for index in 0..10 {
            rows.push(PruneRow::user(format!("filler {index}")));
        }
        rows.push(PruneRow::assistant("done"));

        let config = PruneConfig {
            protect_last_n: 0,
            tail_token_budget: 0,
            protect_first_n: 4,
            session_id: String::from("session-1"),
            ..PruneConfig::new(64_000, 48_000)
        };
        let plan = plan_overflow_prune(&rows, &config);
        assert_eq!(plan.protected_head, 5);
        assert_eq!(plan.rows[3], rows[3]);
        assert_eq!(plan.stubs.len(), 1);
        assert_eq!(plan.stubs[0].index, 6);
        assert!(plan.rows[6].content.contains(SKILL_SAFETY_SUFFIX));
        assert!(plan.stubs[0].stub.contains(SKILL_SAFETY_SUFFIX));
    }

    #[test]
    fn safety_rule_follows_archive_failure_rollback() {
        let mut rows = vec![PruneRow::system("system")];
        rows.extend(skill_round("first", "first-skill", 40_000));
        rows.push(PruneRow::assistant("middle"));
        rows.extend(skill_round("second", "second-skill", 40_000));
        for index in 0..10 {
            rows.push(PruneRow::user(format!("filler {index}")));
        }
        rows.push(PruneRow::assistant("done"));

        let config = PruneConfig {
            protect_last_n: 0,
            tail_token_budget: 0,
            protect_first_n: 1,
            session_id: String::from("session-1"),
            ..PruneConfig::new(12_000, 3_000)
        };
        let engine = OverflowPruneEngine::new(config, rows.clone());
        engine.set_faults(PruneFaults {
            archive_failures: 1,
            commit_fails: false,
        });
        let request = OverflowPruneRequest::new("provider rejected the request", 12_000);
        let outcome = engine.recover(&request);
        assert_eq!(outcome.action, OverflowPruneAction::Resend);
        assert_eq!(outcome.pruned_count, 1);
        let stored = engine.rows();
        assert_eq!(stored[2], rows[2]);
        assert!(stored[5].content.contains(SKILL_SAFETY_SUFFIX));
        assert!(has_archive_pointer(&stored[5].content));
        assert_eq!(engine.archives().len(), 1);
    }

    #[test]
    fn duplicate_results_are_pruned_even_inside_the_protected_tail() {
        let body = "same output ".repeat(800);
        let rows = vec![
            PruneRow::system("system"),
            PruneRow::assistant_with_calls(
                "",
                vec![ToolCall::new("c1", "read_file", r#"{"path":"a.txt"}"#)],
            ),
            PruneRow::tool(body.clone(), "c1"),
            PruneRow::assistant_with_calls(
                "",
                vec![ToolCall::new("c2", "read_file", r#"{"path":"b.txt"}"#)],
            ),
            PruneRow::tool(body.clone(), "c2"),
            PruneRow::assistant("done"),
        ];
        let config = PruneConfig {
            protect_last_n: 10,
            tail_token_budget: 0,
            protect_first_n: 1,
            session_id: String::from("session-1"),
            ..PruneConfig::new(5_000, 4_000)
        };
        let plan = plan_overflow_prune(&rows, &config);
        assert_eq!(plan.boundary, 0, "all rows are inside the protected tail");
        assert_eq!(plan.stubs.len(), 1);
        assert_eq!(plan.rows[2].content, DUPLICATE_TOOL_RESULT_STUB);
        assert_eq!(plan.rows[4].content, body);

        let engine = OverflowPruneEngine::new(config, rows);
        let request = OverflowPruneRequest::new("provider rejected the request", 5_000);
        let outcome = engine.recover(&request);
        assert_eq!(outcome.action, OverflowPruneAction::Resend);
        assert_eq!(outcome.pruned_count, 1);
        assert!(outcome.display.is_some());
        assert_eq!(engine.prune_commits(), 1);
        assert_eq!(engine.archives().len(), 1);
    }

    #[test]
    fn overflow_plan_uses_the_walked_boundary_without_round_alignment() {
        let rows = vec![
            PruneRow::assistant_with_calls(
                "",
                vec![ToolCall::new("c1", "read_file", r#"{"path":"a.txt"}"#)],
            ),
            PruneRow::tool("x".repeat(500), "c1"),
            PruneRow::assistant("done"),
        ];
        let config = PruneConfig {
            protect_last_n: 1,
            tail_token_budget: 0,
            protect_first_n: 0,
            session_id: String::from("session-1"),
            ..PruneConfig::new(64_000, 48_000)
        };
        let plan = plan_overflow_prune(&rows, &config);
        assert_eq!(plan.boundary, 2);
        assert_eq!(plan.stubs.len(), 1);
        assert_eq!(plan.stubs[0].index, 1);
    }

    #[test]
    fn pressure_demotion_spares_a_tail_at_or_inside_the_recent_floor() {
        let rows = vec![
            PruneRow::system("system"),
            PruneRow::user("hello"),
            PruneRow::assistant_with_calls(
                "",
                vec![ToolCall::new("c1", "read_file", r#"{"path":"a.txt"}"#)],
            ),
            PruneRow::tool("x".repeat(20_000), "c1"),
            PruneRow::assistant("done"),
        ];
        let config = PruneConfig {
            protect_last_n: 0,
            tail_token_budget: 3_000,
            protect_first_n: 1,
            session_id: String::from("session-1"),
            ..PruneConfig::new(64_000, 48_000)
        };
        let plan = plan_overflow_prune(&rows, &config);
        assert_eq!(plan.boundary, 3);
        assert_eq!(plan.stubs, Vec::new());
        assert_eq!(plan.rows[3], rows[3]);
    }

    #[test]
    fn pressure_demotes_an_oversized_tail() {
        let rows = completed_read_transcript(5, 28_000);
        let config = PruneConfig {
            protect_last_n: 20,
            tail_token_budget: 16_000,
            protect_first_n: 1,
            session_id: String::from("session-1"),
            ..PruneConfig::new(64_000, 48_000)
        };
        let engine = OverflowPruneEngine::new(config, rows);
        let outcome = engine.recover(&overflow_request(0));
        assert_eq!(outcome.action, OverflowPruneAction::Resend);
        assert!(outcome.pruned_count >= 3);
        assert!(outcome.tokens_after < outcome.tokens_before);
        assert_eq!(engine.archives().len(), outcome.pruned_count);
    }

    #[test]
    fn oversized_head_is_allowed_to_shrink() {
        let rows = vec![
            PruneRow::system("s".repeat(300_000)),
            PruneRow::tool("t".repeat(40_000), "c1"),
            PruneRow::assistant("done"),
        ];
        let config = PruneConfig {
            protect_first_n: 0,
            protect_last_n: 0,
            tail_token_budget: 0,
            session_id: String::from("session-1"),
            ..PruneConfig::new(1_000, 500)
        };
        let plan = plan_overflow_prune(&rows, &config);
        assert_eq!(plan.stubs.len(), 1);
        assert!(!plan.frozen_indices.contains(&1));
        assert!(is_stub_content(&plan.rows[1].content));
    }

    #[test]
    fn boundary_alignment_pulls_back_to_the_parent_call() {
        let rows = vec![
            PruneRow::system("system"),
            PruneRow::user("hello"),
            PruneRow::assistant_with_calls("", vec![ToolCall::new("c1", "read_file", "{}")]),
            PruneRow::tool("one".repeat(100), "c1"),
            PruneRow::assistant_with_calls(
                "",
                vec![
                    ToolCall::new("c2", "read_file", "{}"),
                    ToolCall::new("c3", "read_file", "{}"),
                ],
            ),
            PruneRow::tool("two".repeat(100), "c2"),
            PruneRow::tool("three".repeat(100), "c3"),
            PruneRow::assistant("done"),
        ];
        assert_eq!(align_prune_boundary(&rows, 5), 4);
        assert_eq!(align_prune_boundary(&rows, 0), 0);
        assert_eq!(align_prune_boundary(&rows, rows.len()), rows.len());
    }

    #[test]
    fn frozen_rows_restore_and_count() {
        let original = vec![
            PruneRow::system("system"),
            PruneRow::tool("x".repeat(500), "c1"),
        ];
        let mut pruned = original.clone();
        pruned[1].content = String::from("[stub]");
        let mut frozen = BTreeSet::new();
        frozen.insert(1);
        let (restored_rows, count) = restore_frozen_rows(&original, &pruned, &frozen);
        assert_eq!(count, 1);
        assert_eq!(restored_rows, original);
    }

    #[test]
    fn plan_only_touches_tool_rows_and_is_idempotent() {
        for seed in 0..24usize {
            let rows = generated_transcript(seed);
            let config = PruneConfig {
                protect_last_n: (seed % 6) + 1,
                tail_token_budget: seed.saturating_mul(1_000),
                protect_first_n: seed % 3,
                session_id: format!("session-{seed}"),
                ..PruneConfig::new(64_000, 48_000)
            };
            let plan = plan_overflow_prune(&rows, &config);
            assert_eq!(plan.rows.len(), rows.len(), "seed {seed}");
            for (original, candidate) in rows.iter().zip(&plan.rows) {
                assert_eq!(original.role, candidate.role);
                assert_eq!(original.tool_call_id, candidate.tool_call_id);
                assert_eq!(original.tool_calls, candidate.tool_calls);
                if original.content != candidate.content {
                    assert_eq!(original.role, Role::Tool, "seed {seed}");
                    assert!(!is_stub_content(&original.content));
                    assert!(candidate.content.chars().count() < original.content.chars().count());
                }
            }
            if let Some((start, end)) = plan.pending_round {
                assert_eq!(&plan.rows[start..end], &rows[start..end], "seed {seed}");
            }
            for stub_record in &plan.stubs {
                assert!(
                    stub_record.stub.chars().count()
                        < rows[stub_record.index].content.chars().count(),
                    "seed {seed}"
                );
            }
            let second = plan_overflow_prune(&plan.rows, &config);
            assert!(second.stubs.is_empty(), "seed {seed}");
        }
    }

    #[test]
    fn display_payload_and_status_are_measured_consistently() {
        let before = vec![
            PruneRow::system("system"),
            PruneRow::user("hello"),
            PruneRow::tool("x".repeat(4_000), "c1"),
            PruneRow::assistant("done"),
        ];
        let mut after = before.clone();
        after[2].content = String::from("[read_file] read a.txt from line 1 (4,000 chars)");
        let display =
            PruneDisplay::from_commit("session-1", &before, &after, 1, Some("context_overflow"));
        assert_eq!(display.harness, "hermes");
        assert_eq!(display.kind, "prune_tool_results");
        assert_eq!(display.scope, "history");
        assert!(!display.official);
        assert!(
            display
                .attempt_id
                .as_deref()
                .is_some_and(|attempt| attempt.starts_with("prune-session-1-"))
        );
        assert_eq!(display.trigger, "overflow");
        assert_eq!(display.trigger_class, "overflow");
        assert_eq!(display.overflow_reason, Some("context_overflow"));
        assert_eq!(display.outcome, "committed");
        assert_eq!(display.method, "deterministic_prune");
        assert_eq!(display.failure_class, "none");
        assert_eq!(display.session_id, "session-1");
        assert_eq!(display.token_count_method, "estimate_rough");
        assert_eq!(display.messages_before, before.len());
        assert_eq!(display.messages_after, after.len());
        assert_eq!(display.tool_results_pruned, 1);
        assert!(display.cache_break);
        assert!(display.tokens_before > display.tokens_after);
        assert_eq!(
            display.tokens_reclaimed,
            display.tokens_before.saturating_sub(display.tokens_after)
        );
        assert!(display.items_dropped.is_none());
        assert!(display.context_limit.is_none());
        assert!(display.threshold_tokens.is_none());
        assert!(display.protected_head_tokens.is_none());
        assert!(display.middle_window_tokens.is_none());
        assert!(display.protected_tail_tokens.is_none());
        assert!(display.duration_ms.is_none());
        assert!(display.summary_generation_ms.is_none());
        assert!(display.aux_call_duration_ms.is_none());
        assert!(display.queue_wait_ms.is_none());
        assert!(display.commit_ms.is_none());
        assert!(display.summarizer_provider.is_none());
        assert!(display.summarizer_model.is_none());
        assert!(display.reasoning_items_pruned.is_none());
        assert!(display.summary_input_omitted_chars.is_none());
        assert!(display.compression_count.is_none());
        assert!(display.in_place.is_none());
        assert!(display.session_rotated.is_none());
        assert!(display.split_status.is_none());
        assert!(display.has_focus_topic.is_none());

        let payload = serde_json::to_value(&display);
        assert!(payload.is_ok());
        if let Ok(Value::Object(payload)) = payload {
            for key in [
                "harness",
                "kind",
                "scope",
                "official",
                "method",
                "trigger",
                "trigger_class",
                "overflow_reason",
                "outcome",
                "failure_class",
                "attempt_id",
                "session_id",
                "tokens_before",
                "tokens_after",
                "tokens_reclaimed",
                "token_count_method",
                "messages_before",
                "messages_after",
                "items_dropped",
                "context_limit",
                "threshold_tokens",
                "protected_head_tokens",
                "middle_window_tokens",
                "protected_tail_tokens",
                "duration_ms",
                "summary_generation_ms",
                "aux_call_duration_ms",
                "queue_wait_ms",
                "commit_ms",
                "summarizer_provider",
                "summarizer_model",
                "tool_results_pruned",
                "reasoning_items_pruned",
                "summary_input_omitted_chars",
                "compression_count",
                "in_place",
                "session_rotated",
                "split_status",
                "cache_break",
                "has_focus_topic",
            ] {
                assert!(payload.contains_key(key), "missing {key}");
            }
        }

        let before_count = format_count(display.tokens_before);
        let after_count = format_count(display.tokens_after);
        let expected = format!(
            "\u{1f5dc}\u{fe0f} Compressed ~{before_count} \u{2192} ~{after_count} tokens, retrying..."
        );
        assert_eq!(display.status_line(), expected);

        let unknown = PruneDisplay::from_commit("session-1", &before, &after, 1, Some("odd"));
        assert_eq!(unknown.overflow_reason, Some("other"));
        assert_eq!(unknown.trigger, "overflow");
        let proactive = PruneDisplay::from_commit("session-1", &before, &after, 1, None);
        assert_eq!(proactive.trigger, "proactive_prune");
        assert_eq!(proactive.trigger_class, "auto");
        assert_eq!(proactive.overflow_reason, None);
    }
}
