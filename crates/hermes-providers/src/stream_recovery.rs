//! Recovery for a provider stream that was cut or degenerated before it
//! finished, and the request details that keep a Codex route honest.
//!
//! - An Anthropic Messages stream that sends `message_stop` but never
//!   `message_delta` (which carries the stop reason and the final usage) was
//!   accepted as a finished reply: a missing stop reason read as a normal stop
//!   and the truncated text became the turn's answer. [`anthropic_stream_verdict`]
//!   tells that cut from a finished message, and [`clean_eof_stub`] is the
//!   continuation stub the turn continues from instead.
//! - About one percent of OpenAI Responses requests start a normal tool call and
//!   then stream raw whitespace until the output cap. Every delta is
//!   non-empty, so stall watchdogs count it as progress while the turn hangs.
//!   [`ToolArgsWhitespaceWatch`] cuts such a stream as a transport error at
//!   [`TOOL_ARGS_WHITESPACE_LIMIT`] characters, so the stream retry reopens the
//!   request and the partial call never runs. Spaces inside a JSON string are
//!   content and never count.
//! - Some OpenAI-compatible servers put the decoded object in a tool call's
//!   `arguments` instead of JSON text; [`argument_fragment`] serializes it
//!   where it is collected.
//! - A Responses stream retry must forget the text it already showed
//!   ([`StreamedAttemptText`]), or the retry's copy is appended to the first.
//! - A Codex model newer than the built-in effort table keeps the levels the
//!   account's catalog lists for it ([`with_catalog_efforts`]).
//! - The official Codex backend is asked to leave out the stream fields Hermes
//!   never reads ([`CODEX_STREAM_EXCLUSIONS`]).

#![forbid(unsafe_code)]

use hermes_core::TokenUsage;
use serde_json::Value;
use url::Url;

use crate::types::ProviderError;

/// Identifies a continuation stub to the turn loop, which then asks the model
/// to finish instead of accepting truncated text as a complete turn.
pub const PARTIAL_STREAM_STUB_ID: &str = "partial-stream-stub";

/// Stop reason a continuation stub carries, so the wire that reads it treats
/// the reply as cut by the output limit rather than finished.
pub const PARTIAL_STREAM_STUB_STOP_REASON: &str = "max_tokens";

/// What an Anthropic Messages stream delivered by its end.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AnthropicStreamEnd {
    /// Whether any content block arrived.
    pub has_content: bool,
    /// The stop reason a `message_delta` event carried, when one arrived.
    pub stop_reason: Option<&'static str>,
    /// Whether a `tool_use` block was delivered.
    pub has_tool_use: bool,
    /// Whether a `message_delta` event arrived at all.
    pub saw_message_delta: bool,
}

/// How an Anthropic Messages stream ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnthropicStreamVerdict {
    /// The message finished: it is the turn's reply.
    Complete,
    /// No content and no stop reason: an eventless stream.
    Empty,
    /// A `tool_use` block without a stop reason: the call's input is a partial
    /// snapshot and must never execute.
    ToolCallCut,
    /// `message_stop` arrived but `message_delta` never did: the stream was cut,
    /// not finished, and the turn continues from the text it delivered.
    Cut,
}

/// The verdict for a stream that delivered `end`.
///
/// With `tool_drop`, a `tool_use` block left without a stop reason is a cut
/// tool call; a caller that already dealt with incomplete calls passes `false`.
#[must_use]
pub fn anthropic_stream_verdict(
    end: AnthropicStreamEnd,
    tool_drop: bool,
) -> AnthropicStreamVerdict {
    if !end.has_content && end.stop_reason.is_none() {
        return AnthropicStreamVerdict::Empty;
    }
    if tool_drop && end.stop_reason.is_none() && end.has_tool_use {
        return AnthropicStreamVerdict::ToolCallCut;
    }
    if end.saw_message_delta || end.stop_reason.is_some() {
        AnthropicStreamVerdict::Complete
    } else {
        AnthropicStreamVerdict::Cut
    }
}

/// The continuation stub a cut Anthropic stream returns instead of a finished
/// reply: the same clean-EOF stub the chat-completions wire uses, so the loop
/// continues instead of stamping the truncated text as the turn's answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CleanEofStub {
    /// Identifies the stub to the turn loop.
    pub id: &'static str,
    /// The text the cut stream delivered (empty when it delivered none).
    pub text: String,
    /// The model the stream named.
    pub model: Option<String>,
    /// The usage reported before the cut.
    pub usage: Option<TokenUsage>,
    /// True: the server or a proxy closed the stream cleanly, with no
    /// transport exception.
    pub clean_eof: bool,
}

/// Build the continuation stub for a stream cut after `text`.
#[must_use]
pub fn clean_eof_stub(text: &str, model: Option<&str>, usage: Option<TokenUsage>) -> CleanEofStub {
    CleanEofStub {
        id: PARTIAL_STREAM_STUB_ID,
        text: text.to_owned(),
        model: model.map(ToOwned::to_owned),
        usage,
        clean_eof: true,
    }
}

/// Characters in a tool call's trailing raw-whitespace run that make the
/// stream unusable. Tool-call argument JSON escapes newlines inside strings, so
/// a legitimate call never streams a run this long between tokens.
pub const TOOL_ARGS_WHITESPACE_LIMIT: usize = 4096;

/// A tool call's arguments degenerated into an endless whitespace run.
///
/// A transport error, so each wire's stream retry reopens the request; the
/// partial call never runs.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("tool-call arguments degenerated into {run} consecutive whitespace characters")]
pub struct DegenerateToolArguments {
    /// Characters in the whitespace run when the stream was cut.
    pub run: usize,
}

impl From<DegenerateToolArguments> for ProviderError {
    fn from(error: DegenerateToolArguments) -> Self {
        ProviderError::Http(error.to_string())
    }
}

/// Length of the raw-whitespace run ending a tool call's streamed arguments,
/// one per call.
///
/// Spaces inside a JSON string are content (a line of 5,000 spaces is valid), so
/// inside a string a run counts only once it holds a raw newline, which JSON
/// forbids inside strings.
#[derive(Debug, Default)]
pub struct ToolArgsWhitespaceWatch {
    in_string: bool,
    escaped: bool,
    raw_newline: bool,
    run: usize,
}

impl ToolArgsWhitespaceWatch {
    /// An empty watch.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one arguments delta; fail once the run reaches
    /// [`TOOL_ARGS_WHITESPACE_LIMIT`].
    pub fn feed(&mut self, delta: &str) -> Result<(), DegenerateToolArguments> {
        for ch in delta.chars() {
            if matches!(ch, ' ' | '\t' | '\r' | '\n') {
                self.escaped = false;
                self.run += 1;
                self.raw_newline |= matches!(ch, '\r' | '\n');
                let degenerate =
                    self.run >= TOOL_ARGS_WHITESPACE_LIMIT && (self.raw_newline || !self.in_string);
                if degenerate {
                    return Err(DegenerateToolArguments { run: self.run });
                }
                continue;
            }
            self.run = 0;
            self.raw_newline = false;
            if self.in_string {
                if self.escaped {
                    self.escaped = false;
                } else if ch == '\\' {
                    self.escaped = true;
                } else if ch == '"' {
                    self.in_string = false;
                }
            } else if ch == '"' {
                self.in_string = true;
            }
        }
        Ok(())
    }
}

/// A tool call's streamed arguments piece as JSON text.
///
/// Some OpenAI-compatible servers put the decoded object in
/// `delta.tool_calls[].function.arguments` instead of JSON text; joining the
/// pieces would then fail the turn, so a non-string piece is serialized where
/// it is collected. A missing, null or empty piece adds nothing.
#[must_use]
pub fn argument_fragment(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => (!text.is_empty()).then(|| text.clone()),
        Value::Null | Value::Bool(false) => None,
        Value::Object(map) if map.is_empty() => None,
        Value::Array(items) if items.is_empty() => None,
        Value::Number(number) if number.as_u64() == Some(0) || number.as_i64() == Some(0) => None,
        other => serde_json::to_string(other).ok(),
    }
}

/// Append one streamed arguments piece to `parts`.
///
/// With `watch` (the live stream only: a replayed accumulator must not raise),
/// the piece is fed to the whitespace watch first, so a degenerate run cuts the
/// stream before the piece is kept.
pub fn collect_argument_fragment(
    parts: &mut String,
    piece: &Value,
    watch: Option<&mut ToolArgsWhitespaceWatch>,
) -> Result<(), DegenerateToolArguments> {
    let Some(fragment) = argument_fragment(piece) else {
        return Ok(());
    };
    if let Some(watch) = watch {
        watch.feed(&fragment)?;
    }
    parts.push_str(&fragment);
    Ok(())
}

/// Read-only tools whose interrupted execution cannot mutate state, except
/// that loading a skill installs its declared tools and listing the board
/// promotes tasks whose dependencies are done.
const READS_THAT_WRITE: [&str; 2] = ["skill_view", "kanban_list"];

/// Whether repairing `raw_args` means closing an object the model never
/// closed, for a tool that can change something.
///
/// A cut after a complete value (`{"path": "a", "content": "one"`) then
/// parses as a whole call that lacks everything after the cut. A misplaced
/// closer or a trailing comma leaves the object closed: the model finished,
/// so that repair stays allowed.
#[must_use]
pub fn repair_would_run_a_cut_call(raw_args: &str, tool_name: &str) -> bool {
    if !hermes_core::replay_recovery::tool_may_have_side_effect(tool_name)
        && !READS_THAT_WRITE.contains(&tool_name)
    {
        return false;
    }
    split_json_closers(raw_args.trim()).is_some_and(|(_, tail)| !tail.is_empty())
}

/// Close a JSON prefix's open braces and brackets in stack order, ignoring
/// delimiters inside string values (`{"code": "}"}` keeps one open brace, not
/// a balanced document).
///
/// Returns the body and the tail that had to be appended after the last
/// received character, empty when the text closed its own outermost value.
/// A closer that does not match the stack top but does match a deeper opener
/// is kept and the missing closers are inserted before it, so the counts
/// balance and nothing is appended. `None` when the text ends inside an
/// unterminated string: that content is unrecoverable and must not be guessed.
fn split_json_closers(raw: &str) -> Option<(String, String)> {
    let chars: Vec<char> = raw.chars().collect();
    let mut body = String::with_capacity(raw.len());
    let mut stack: Vec<char> = Vec::new();
    let mut in_string = false;
    let mut index = 0_usize;
    while index < chars.len() {
        let character = chars[index];
        if in_string {
            body.push(character);
            if character == '\\' && index + 1 < chars.len() {
                body.push(chars[index + 1]);
                index += 2;
                continue;
            }
            if character == '"' {
                in_string = false;
            }
            index += 1;
            continue;
        }
        if character == '"' {
            in_string = true;
        } else if character == '{' || character == '[' {
            stack.push(character);
        } else if (character == '}' || character == ']')
            && stack.iter().any(|opener| json_closer(*opener) == character)
        {
            while let Some(&top) = stack.last() {
                if json_closer(top) == character {
                    break;
                }
                body.push(json_closer(top));
                stack.pop();
            }
            stack.pop();
        }
        body.push(character);
        index += 1;
    }
    if in_string {
        return None;
    }
    let mut tail = String::new();
    while let Some(opener) = stack.pop() {
        tail.push(json_closer(opener));
    }
    Some((body, tail))
}

const fn json_closer(opener: char) -> char {
    if opener == '{' { '}' } else { ']' }
}

/// Notice fired before a stream retry streams the reply again, when the
/// warning presentation is enabled; the retry then repeats the text it showed.
pub const RECONNECTING_NOTICE: &str = "\u{26A0} Connection dropped; reconnecting\u{2026}\n\n";

/// The text a Responses attempt streamed and showed to the client.
///
/// The retry streams the reply again, so the first copy must be marked and
/// forgotten, or the retry's copy is appended to it and the interim check no
/// longer matches.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct StreamedAttemptText {
    parts: Vec<String>,
}

impl StreamedAttemptText {
    /// An empty record.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a text delta the attempt showed.
    pub fn push(&mut self, delta: &str) {
        self.parts.push(delta.to_owned());
    }

    /// The text shown so far in the current attempt.
    #[must_use]
    pub fn current_text(&self) -> String {
        self.parts.concat()
    }

    /// Mark that the retry streams the reply again and forget the first copy.
    ///
    /// Returns the delta to fire to the client: a separator and, when
    /// `warnings_enabled`, the reconnecting notice. `None` when the cut
    /// attempt showed no text.
    #[must_use]
    pub fn on_retry(&mut self, warnings_enabled: bool) -> Option<String> {
        if self.parts.is_empty() {
            return None;
        }
        self.parts.clear();
        let notice = if warnings_enabled {
            RECONNECTING_NOTICE
        } else {
            ""
        };
        Some(format!("\n\n{notice}"))
    }
}

/// Wire effort levels in the order the OpenAI-compatible ladder names them.
pub const OPENAI_COMPAT_WIRE_EFFORTS: [&str; 7] =
    ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/// The model slug a Codex catalog lists its reasoning levels under: the last
/// path segment, lowercased, without a context variant suffix such as
/// `-900k`.
#[must_use]
pub fn catalog_model_slug(model: &str) -> String {
    let bare = model
        .trim()
        .to_lowercase()
        .rsplit('/')
        .next()
        .unwrap_or_default()
        .to_owned();
    let variant = |tail: &str| {
        tail.strip_suffix('k').is_some_and(|digits| {
            !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit())
        })
    };
    match bare.rsplit_once('-') {
        Some((head, tail)) if variant(tail) => head.to_owned(),
        _ => bare,
    }
}

/// The built-in effort ladder plus the wire levels the signed-in account's
/// Codex catalog lists for the model, in wire order, so a model newer than the
/// table keeps its real ceiling.
///
/// Additive only: the catalog omits levels the backend accepts (`none`), so a
/// missing level is not evidence. A ladder that already names `max`, or a
/// route that is not the official Codex endpoint, is returned unchanged.
#[must_use]
pub fn with_catalog_efforts<'a>(
    efforts: &[&'a str],
    official_codex_base: bool,
    catalog_levels: &[&'a str],
) -> Vec<&'a str> {
    if efforts.contains(&"max") || !official_codex_base {
        return efforts.to_vec();
    }
    OPENAI_COMPAT_WIRE_EFFORTS
        .into_iter()
        .filter(|level| efforts.contains(level) || catalog_levels.contains(level))
        .collect()
}

/// The wire effort a route sends for `requested`: the level itself when the
/// route supports it, otherwise its highest supported level.
#[must_use]
pub fn wire_effort_for<'a>(supported: &[&'a str], requested: &'a str) -> &'a str {
    if supported.contains(&requested) {
        requested
    } else {
        supported.last().copied().unwrap_or(requested)
    }
}

/// Base URL of the official Codex backend.
pub const CODEX_AUX_BASE_URL: &str = "https://chatgpt.com/backend-api/codex";

/// Path prefix of the official Codex backend.
const OFFICIAL_CODEX_PATH: &str = "/backend-api/codex";

/// Response fields Hermes never reads, as headers asking the official backend
/// to leave them out of the SSE stream: the echoed request tool catalog
/// (repeated on every lifecycle frame), per-item usage attribution, delta
/// sequence numbers and the reasoning ciphertext on `output_item.added`
/// (replay takes it from `output_item.done`).
pub const CODEX_STREAM_EXCLUSIONS: [(&str, &str); 2] = [
    ("x-codex-exclude", "tools,usage.attribution"),
    (
        "x-codex-exclude-stream-fields",
        "delta.sequence_number,reasoning.added.encrypted_content",
    ),
];

/// Whether `base_url` is OpenAI's Codex endpoint, without matching custom
/// proxies: HTTPS on `chatgpt.com` (the default or explicit port 443) under
/// `/backend-api/codex`.
#[must_use]
pub fn is_official_codex_base_url(base_url: &str) -> bool {
    let Ok(parsed) = Url::parse(base_url.trim()) else {
        return false;
    };
    if parsed.scheme() != "https" || parsed.host_str() != Some("chatgpt.com") {
        return false;
    }
    if parsed
        .port_or_known_default()
        .is_some_and(|port| port != 443)
    {
        return false;
    }
    let path = parsed.path().trim_end_matches('/');
    path == OFFICIAL_CODEX_PATH || path.starts_with(format!("{OFFICIAL_CODEX_PATH}/").as_str())
}

/// Add the [`CODEX_STREAM_EXCLUSIONS`] headers for a Responses client on the
/// official endpoint.
///
/// A user value for either header name wins over the default (an empty value
/// opts out). Custom and proxy base URLs keep the old header set, and a caller
/// that is not a Responses stream passes `false`.
pub fn apply_codex_stream_exclusions(headers: &mut Vec<(String, String)>, stream_exclusions: bool) {
    if !stream_exclusions {
        return;
    }
    for (name, value) in CODEX_STREAM_EXCLUSIONS {
        let overridden = headers
            .iter()
            .any(|(existing, _)| existing.eq_ignore_ascii_case(name));
        if !overridden {
            headers.push(((*name).to_owned(), (*value).to_owned()));
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::{
        AnthropicStreamEnd, AnthropicStreamVerdict, CODEX_AUX_BASE_URL, CODEX_STREAM_EXCLUSIONS,
        CleanEofStub, DegenerateToolArguments, OPENAI_COMPAT_WIRE_EFFORTS, PARTIAL_STREAM_STUB_ID,
        RECONNECTING_NOTICE, StreamedAttemptText, TOOL_ARGS_WHITESPACE_LIMIT,
        ToolArgsWhitespaceWatch, anthropic_stream_verdict, apply_codex_stream_exclusions,
        argument_fragment, catalog_model_slug, clean_eof_stub, collect_argument_fragment,
        is_official_codex_base_url, repair_would_run_a_cut_call, wire_effort_for,
        with_catalog_efforts,
    };
    use hermes_core::TokenUsage;
    use serde_json::{Value, json};

    const LEGACY_EFFORTS: [&str; 5] = ["none", "low", "medium", "high", "xhigh"];
    const NOVA_LEVELS: [&str; 6] = ["low", "medium", "high", "xhigh", "max", "ultra"];
    const MINI_LEVELS: [&str; 2] = ["low", "medium"];

    #[test]
    fn a_stream_cut_before_stop_reason_continues_instead_of_ending_the_turn() {
        let cut = AnthropicStreamEnd {
            has_content: true,
            stop_reason: None,
            has_tool_use: false,
            saw_message_delta: false,
        };
        assert_eq!(
            anthropic_stream_verdict(cut, true),
            AnthropicStreamVerdict::Cut
        );
        assert_eq!(
            clean_eof_stub("HALF", Some("claude-test"), Some(TokenUsage::default())),
            CleanEofStub {
                id: PARTIAL_STREAM_STUB_ID,
                text: "HALF".to_owned(),
                model: Some("claude-test".to_owned()),
                usage: Some(TokenUsage::default()),
                clean_eof: true,
            }
        );
        assert_eq!(
            anthropic_stream_verdict(
                AnthropicStreamEnd {
                    saw_message_delta: true,
                    ..cut
                },
                true
            ),
            AnthropicStreamVerdict::Complete
        );
        assert_eq!(
            anthropic_stream_verdict(
                AnthropicStreamEnd {
                    stop_reason: Some("end_turn"),
                    ..cut
                },
                true
            ),
            AnthropicStreamVerdict::Complete
        );
        assert_eq!(
            anthropic_stream_verdict(AnthropicStreamEnd::default(), true),
            AnthropicStreamVerdict::Empty
        );
        let tool_call = AnthropicStreamEnd {
            has_content: true,
            has_tool_use: true,
            ..AnthropicStreamEnd::default()
        };
        assert_eq!(
            anthropic_stream_verdict(tool_call, true),
            AnthropicStreamVerdict::ToolCallCut
        );
        assert_eq!(
            anthropic_stream_verdict(tool_call, false),
            AnthropicStreamVerdict::Cut
        );
    }

    #[test]
    fn a_tool_call_streaming_endless_whitespace_is_cut_and_retried() {
        let runaway: Vec<String> = std::iter::once("{\"command\": \"ls\"".to_owned())
            .chain(std::iter::repeat_n(" \n \n".to_owned(), 2000))
            .collect();
        let mut watch = ToolArgsWhitespaceWatch::new();
        let mut parts = String::new();
        let mut cut: Option<DegenerateToolArguments> = None;
        for delta in &runaway {
            if let Err(error) =
                collect_argument_fragment(&mut parts, &json!(delta), Some(&mut watch))
            {
                cut = Some(error);
                break;
            }
        }
        assert_eq!(cut.unwrap().run, TOOL_ARGS_WHITESPACE_LIMIT);
        assert_eq!(parts.trim_end(), "{\"command\": \"ls\"");
        assert!(parts.len() - "{\"command\": \"ls\"".len() < TOOL_ARGS_WHITESPACE_LIMIT);
        // A replayed accumulator replays frames without the watch and never raises.
        let mut replay = String::new();
        for delta in &runaway {
            collect_argument_fragment(&mut replay, &json!(delta), None).unwrap();
        }
        assert!(replay.starts_with("{\"command\": \"ls\""));
    }

    #[test]
    fn large_legitimate_arguments_are_untouched() {
        // 5,000-space runs inside a JSON string are content, not a runaway.
        let padded = format!("{}{}", "x".repeat(60), " ".repeat(5000));
        let text =
            serde_json::to_string(&json!({"command": format!("echo {}", padded.repeat(60))}))
                .unwrap();
        let chunks: Vec<&str> = text
            .as_bytes()
            .chunks(512)
            .map(|bytes| std::str::from_utf8(bytes).expect("the JSON text is ASCII"))
            .collect();
        let mut watch = ToolArgsWhitespaceWatch::new();
        let mut parts = String::new();
        for chunk in &chunks {
            collect_argument_fragment(&mut parts, &json!(chunk), Some(&mut watch)).unwrap();
        }
        assert_eq!(parts, text);
        assert!(text.len() > 300_000);
    }

    #[test]
    fn arguments_streamed_as_an_object_do_not_end_the_turn() {
        let mut parts = String::new();
        let mut watch = ToolArgsWhitespaceWatch::new();
        collect_argument_fragment(&mut parts, &json!({"command": "ls"}), Some(&mut watch)).unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&parts).unwrap(),
            json!({"command": "ls"})
        );
        assert_eq!(argument_fragment(&Value::Null), None);
        assert_eq!(argument_fragment(&json!("")), None);
        assert_eq!(argument_fragment(&json!({})), None);
        assert_eq!(argument_fragment(&json!([])), None);
        assert_eq!(argument_fragment(&json!(0)), None);
        assert_eq!(argument_fragment(&json!(7)), Some("7".to_owned()));
        assert_eq!(
            argument_fragment(&json!("x{\"a\":1}")).as_deref(),
            Some("x{\"a\":1}")
        );
        let mut empty = String::new();
        collect_argument_fragment(&mut empty, &Value::Null, None).unwrap();
        assert!(empty.is_empty());
    }

    #[test]
    fn a_responses_retry_marks_and_forgets_the_text_streamed_before_the_cut() {
        let mut shown: Vec<String> = Vec::new();
        let mut streamed = StreamedAttemptText::new();
        streamed.push("Checking.");
        shown.push(streamed.current_text());
        let notice = streamed.on_retry(true).unwrap();
        shown.push(notice);
        streamed.push("Checking.");
        shown.push(streamed.current_text());
        assert_eq!(shown[0], "Checking.");
        assert!(shown[1].starts_with("\n\n") && shown[1].contains(RECONNECTING_NOTICE));
        assert_eq!(shown[2], "Checking.");
        assert_eq!(streamed.current_text(), "Checking.");
        assert_eq!(streamed.on_retry(false), Some("\n\n".to_owned()));
        assert_eq!(streamed.on_retry(true), None);
    }

    #[test]
    fn a_catalog_raises_the_effort_ceiling_for_models_the_table_does_not_know() {
        assert_eq!(
            catalog_model_slug("openai-codex/gpt-9-nova-900k"),
            "gpt-9-nova"
        );
        assert_eq!(catalog_model_slug("GPT-9-Nova"), "gpt-9-nova");
        let nova = with_catalog_efforts(&LEGACY_EFFORTS, true, &NOVA_LEVELS);
        assert_eq!(nova, ["none", "low", "medium", "high", "xhigh", "max"]);
        assert_eq!(
            with_catalog_efforts(&LEGACY_EFFORTS, true, &MINI_LEVELS),
            LEGACY_EFFORTS
        );
        let proxy = with_catalog_efforts(&LEGACY_EFFORTS, false, &NOVA_LEVELS);
        assert_eq!(proxy, LEGACY_EFFORTS);
        let listed_max = ["none", "low", "max"];
        assert_eq!(
            with_catalog_efforts(&listed_max, true, &MINI_LEVELS),
            listed_max
        );
        for (efforts, requested, wire) in [
            (&nova, "max", "max"),
            (&nova, "ultra", "max"),
            (&nova, "none", "none"),
            (&proxy, "max", "xhigh"),
        ] {
            assert_eq!(wire_effort_for(efforts, requested), wire, "{requested}");
        }
        assert_eq!(
            wire_effort_for(
                &with_catalog_efforts(&LEGACY_EFFORTS, true, &MINI_LEVELS),
                "max"
            ),
            "xhigh"
        );
        assert_eq!(OPENAI_COMPAT_WIRE_EFFORTS.last(), Some(&"max"));
    }

    #[test]
    fn the_official_backend_is_asked_to_omit_unread_stream_fields() {
        let mut headers = vec![
            ("X-Codex-Exclude".to_owned(), String::new()),
            ("originator".to_owned(), "spoof".to_owned()),
        ];
        apply_codex_stream_exclusions(&mut headers, true);
        let header = |name: &str| {
            headers
                .iter()
                .find(|(existing, _)| existing.eq_ignore_ascii_case(name))
                .map(|(_, value)| value.as_str())
        };
        assert_eq!(
            header("x-codex-exclude"),
            Some(""),
            "the user opt-out survives"
        );
        assert_eq!(
            header("x-codex-exclude-stream-fields"),
            Some("delta.sequence_number,reasoning.added.encrypted_content")
        );
        assert_eq!(
            header("originator"),
            Some("spoof"),
            "identity is enforced elsewhere"
        );
        let mut image_request = Vec::new();
        apply_codex_stream_exclusions(&mut image_request, false);
        assert!(image_request.is_empty());
        assert_eq!(CODEX_STREAM_EXCLUSIONS[0].1, "tools,usage.attribution");
        assert!(is_official_codex_base_url(CODEX_AUX_BASE_URL));
        assert!(is_official_codex_base_url(
            "https://chatgpt.com:443/backend-api/codex/responses"
        ));
        assert!(!is_official_codex_base_url("https://proxy.example/codex"));
        assert!(!is_official_codex_base_url(
            "http://chatgpt.com/backend-api/codex"
        ));
        assert!(!is_official_codex_base_url(
            "https://chatgpt.com/backend-api/codexx"
        ));
        assert!(!is_official_codex_base_url(
            "https://chatgpt.com:8443/backend-api/codex"
        ));
        assert!(!is_official_codex_base_url("not a url"));
    }

    #[test]
    fn a_cut_mutating_tool_call_is_never_closed_and_executed() {
        // A cut after a complete value leaves the object open: repairing it
        // would run a call that lacks everything after the cut.
        for tool in ["terminal", "write_file", "skill_view", "kanban_list"] {
            assert!(
                repair_would_run_a_cut_call(r#"{"path": "a", "content": "one""#, tool),
                "{tool}"
            );
        }
        // A read-only tool cannot mutate state, so its repair stays allowed.
        for tool in ["read_file", "web_search", "session_search"] {
            assert!(
                !repair_would_run_a_cut_call(r#"{"path": "a", "content": "one""#, tool),
                "{tool}"
            );
        }
        // A misplaced closer or a trailing comma leaves the object closed.
        for raw in [r#"{"a": [1, 2}"#, r#"{"a": 1,}"#, r#"{"a": 1}"#] {
            assert!(!repair_would_run_a_cut_call(raw, "terminal"), "{raw}");
        }
        // An unterminated string is unrecoverable, so no repair runs.
        assert!(!repair_would_run_a_cut_call(
            r#"{"a": "unterminated"#,
            "terminal"
        ));
        // A complete call needs no repair.
        assert!(!repair_would_run_a_cut_call(r#"{"a": 1}"#, "terminal"));
    }
}
