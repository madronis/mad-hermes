#![forbid(unsafe_code)]

//! In-turn compaction must converge when a turn needs more files at once than
//! fit under the threshold: the guard's progress contract, the screenshot-path
//! masking contract, and the engine wiring that pauses elective compaction for
//! a turn whose tool output is only re-reads. Every user turn starts fresh.

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use async_trait::async_trait;
use hermes_agent::{
    AIAgent, AgentConfig, AllowAllApprovalHandler, PAUSE_STRIKES, TurnCompactionGuard, TurnOutcome,
    TurnWindow, mask_screenshot_paths, request_fits_with_output_reserve,
};
use hermes_core::{
    AgentEvent, ApprovalMode, HermesConfig, HermesError, HermesHome, HermesResult, ImageInput,
    Message, Role, SecretScope, SessionId, TerminalBackendKind, TokenUsage, ToolCall,
};
use hermes_providers::types::{ChatRequest, ChatResponse, ChunkSender, LlmProvider};
use hermes_skills::SkillManager;
use hermes_storage::StateStore;
use hermes_terminal::{BackgroundProcessRegistry, ExecOutput, ExecRequest, TerminalBackend};
use hermes_tools::registry::ToolRegistry;
use hermes_tools::trait_def::{Tool, ToolContext, ToolResult};
use serde_json::{Value, json};
use tempfile::{TempDir, tempdir};
use tokio::sync::broadcast::error::RecvError;
use tokio::sync::watch;

const LOOP_NOTE: &str = "\n\n[Tool loop warning: idempotent_no_progress_warning; count=2; read_file returned the same result 2 times. Use the result already provided or change the query instead of repeating it unchanged.]";

fn lock<T>(shared: &Mutex<T>) -> MutexGuard<'_, T> {
    match shared.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn file_lines(name: &str) -> Vec<String> {
    (0..300)
        .map(|index| {
            let words: Vec<String> = (0..8)
                .map(|word| format!("w{}", (index * 31 + word * 977 + name.len() * 7) % 9973))
                .collect();
            format!("{name} line {index:04}: {}", words.join(" "))
        })
        .collect()
}

/// A read-file-shaped tool row: JSON with an `N|` gutter, optionally a
/// tool-loop note appended.
fn read_row(name: &str, offset: usize, suffix: &str) -> Message {
    let lines = file_lines(name);
    let body: Vec<String> = lines
        .iter()
        .skip(offset - 1)
        .enumerate()
        .map(|(index, line)| format!("{}|{line}", offset + index))
        .collect();
    let payload = json!({
        "content": body.join("\n"),
        "total_lines": 300,
        "path": format!("/w/{name}.txt"),
    });
    Message::tool_result(
        format!("c-{name}"),
        "read_file",
        format!("{payload}{suffix}"),
    )
}

fn image_row(tag: &str, text: &str) -> Message {
    let mut row = Message::tool_result(format!("c-img-{tag}"), "view", text.to_owned());
    row.images.push(ImageInput {
        media_type: "image/png".to_owned(),
        data_base64: format!("image-bytes-{tag}"),
        detail: None,
    });
    row
}

fn cycle(guard: &mut TurnCompactionGuard, warnings: &mut Vec<String>, rows: &[Message]) {
    guard.observe_tool_rows(rows);
    if let Some(warning) = guard.note_compaction(true, true) {
        warnings.push(warning);
    }
}

#[test]
fn rereads_pause_after_strikes_with_one_warning_for_identical_and_varied_arguments() {
    let mut guard = TurnCompactionGuard::new();
    let mut warnings: Vec<String> = Vec::new();

    cycle(
        &mut guard,
        &mut warnings,
        &[
            read_row("a", 1, ""),
            read_row("b", 1, ""),
            read_row("c", 1, ""),
        ],
    );
    assert_eq!((guard.strikes, guard.paused), (0, false));

    cycle(
        &mut guard,
        &mut warnings,
        &[read_row("a", 1, ""), read_row("b", 1, "")],
    );
    assert_eq!((guard.strikes, guard.paused), (1, false));

    // Varied arguments (a later offset) plus the repeat-read note the tool
    // loop appends: still re-reads.
    cycle(
        &mut guard,
        &mut warnings,
        &[read_row("c", 7, LOOP_NOTE), read_row("a", 2, LOOP_NOTE)],
    );
    assert_eq!(guard.strikes, PAUSE_STRIKES);
    assert!(guard.paused);

    cycle(&mut guard, &mut warnings, &[read_row("b", 1, "")]);
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("rest of this turn"));
}

#[test]
fn new_output_every_cycle_never_pauses_a_long_turn() {
    let mut guard = TurnCompactionGuard::new();
    let mut warnings: Vec<String> = Vec::new();
    let names: Vec<String> = (0..25).map(|index| format!("f{index}")).collect();
    for position in 0..names.len() {
        let mut rows: Vec<Message> = names[position.saturating_sub(2)..position]
            .iter()
            .map(|name| read_row(name, 1, ""))
            .collect();
        rows.push(read_row(&names[position], 1, ""));
        cycle(&mut guard, &mut warnings, &rows);
        assert_eq!(guard.strikes, 0);
        assert!(!guard.paused);
    }
    assert_eq!(warnings.len(), 0);
}

#[test]
fn non_elective_recovery_compactions_are_never_scored() {
    let mut guard = TurnCompactionGuard::new();
    let mut warnings: Vec<String> = Vec::new();
    cycle(&mut guard, &mut warnings, &[read_row("a", 1, "")]);
    for _ in 0..5 {
        guard.observe_tool_rows(&[read_row("a", 1, "")]);
        assert!(guard.note_compaction(false, true).is_none());
    }
    assert_eq!((guard.strikes, guard.paused), (0, false));
}

#[test]
fn uncommitted_compactions_never_strike() {
    let mut guard = TurnCompactionGuard::new();
    let mut warnings: Vec<String> = Vec::new();
    cycle(&mut guard, &mut warnings, &[read_row("a", 1, "")]);
    for _ in 0..=PAUSE_STRIKES {
        guard.observe_tool_rows(&[read_row("a", 1, "")]);
        assert!(guard.note_compaction(true, false).is_none());
    }
    assert_eq!((guard.strikes, guard.paused), (0, false));
    assert_eq!(warnings.len(), 0);
}

#[test]
fn fingerprint_memory_is_bounded_and_forgetting_errs_toward_progress() {
    let mut guard = TurnCompactionGuard::with_fingerprint_cap(50);
    let mut warnings: Vec<String> = Vec::new();
    cycle(
        &mut guard,
        &mut warnings,
        &[read_row("a", 1, ""), read_row("b", 1, "")],
    );
    assert!(guard.fingerprint_count() <= 50);
    // "a" was evicted by "b": re-reading it looks new, so the guard does not
    // strike.
    cycle(&mut guard, &mut warnings, &[read_row("a", 1, "")]);
    assert_eq!(guard.strikes, 0);
    assert!(!guard.paused);
}

#[test]
fn envelopes_refusals_and_small_edit_cycles_scored_accurately() {
    let body: String = (0..10)
        .map(|index| format!("stable content line {index:03} with enough chars"))
        .collect::<Vec<_>>()
        .join("\n");

    // Spilled output with a changing archive path still pauses on repeated
    // content.
    let mut spilled_guard = TurnCompactionGuard::new();
    for spill_index in 0..=PAUSE_STRIKES {
        let spilled = format!(
            "<persisted-output>\nOutput too large.\nFull output saved to: /tmp/call_{spill_index}.txt\n\
             {body}\n</persisted-output>"
        );
        spilled_guard.observe_tool_rows(&[Message::tool_result("c-spill", "read_file", spilled)]);
        spilled_guard.note_compaction(true, true);
    }
    assert!(spilled_guard.paused);

    // Guardrail-refusal and dedup stubs do not reset strikes.
    let mut refusal_guard = TurnCompactionGuard::new();
    refusal_guard.observe_tool_rows(&[Message::tool_result(
        "c-refusal",
        "read_file",
        body.clone(),
    )]);
    refusal_guard.note_compaction(true, true);
    refusal_guard.observe_tool_rows(&[Message::tool_result(
        "c-refusal",
        "read_file",
        body.clone(),
    )]);
    let refusal_payload = json!({
        "guardrail_refusal": true,
        "error": format!("blocked #2 {}", "z".repeat(200)),
    });
    refusal_guard.observe_tool_rows(&[Message::tool_result(
        "c-refusal",
        "read_file",
        refusal_payload.to_string(),
    )]);
    refusal_guard.note_compaction(true, true);
    assert_eq!(refusal_guard.strikes, 1);

    // Negligible tool-output cycles (a small write) never add a strike.
    let mut tiny_guard = TurnCompactionGuard::new();
    for _ in 0..(PAUSE_STRIKES + 2) {
        tiny_guard.observe_tool_rows(&[Message::tool_result(
            "c-write",
            "write_file",
            json!({"ok": true, "path": "a.py"}).to_string(),
        )]);
        tiny_guard.note_compaction(true, true);
    }
    assert_eq!((tiny_guard.strikes, tiny_guard.paused), (0, false));
}

#[test]
fn repeated_images_are_re_reads_while_new_images_are_progress() {
    let mut guard = TurnCompactionGuard::new();
    let mut warnings: Vec<String> = Vec::new();
    let body = "content line that stays the same across every cycle here";
    cycle(&mut guard, &mut warnings, &[image_row("one", body)]);
    assert_eq!(guard.strikes, 0);

    cycle(&mut guard, &mut warnings, &[image_row("one", body)]);
    assert_eq!(guard.strikes, 1);

    let fresh = "fresh novel line that this cycle has never produced before";
    cycle(
        &mut guard,
        &mut warnings,
        &[
            image_row("two", body),
            Message::tool_result("c-fresh", "note", fresh.to_owned()),
        ],
    );
    assert_eq!(guard.strikes, 0);
    assert!(!guard.paused);
    assert_eq!(warnings.len(), 0);
}

#[test]
fn repeated_image_pairs_alone_carry_enough_identity_to_score() {
    let mut guard = TurnCompactionGuard::new();
    let mut warnings: Vec<String> = Vec::new();
    // One image identity is 34 characters, below the novelty minimum alone;
    // two repeated identities reach 68 characters and the cycle scores, so
    // image-only re-read cycles still strike and pause.
    let pair = [image_row("one", ""), image_row("two", "")];
    cycle(&mut guard, &mut warnings, &pair);
    assert_eq!(guard.strikes, 0);
    cycle(&mut guard, &mut warnings, &pair);
    assert_eq!(guard.strikes, 1);
    cycle(&mut guard, &mut warnings, &pair);
    assert_eq!(guard.strikes, PAUSE_STRIKES);
    assert!(guard.paused);
    assert_eq!(warnings.len(), 1);
}

#[test]
fn every_user_turn_builds_a_fresh_guard() {
    let mut earlier = TurnCompactionGuard::new();
    earlier.paused = true;
    earlier.strikes = PAUSE_STRIKES;
    let next = TurnCompactionGuard::new();
    assert!(!next.paused);
    assert_eq!(next.strikes, 0);
    assert!(!next.admits_skip(TurnWindow::new(64_000, 0), 1_000));
}

#[test]
fn admits_skip_requires_a_pause_and_a_fitting_window() {
    let mut guard = TurnCompactionGuard::new();
    let window = TurnWindow::new(64_000, 0);
    assert!(!guard.admits_skip(window, 12_000));
    guard.paused = true;
    assert!(guard.admits_skip(window, 12_000));
    assert!(guard.admits_skip(window, 64_000));
    assert!(!guard.admits_skip(window, 64_001));
    assert!(!guard.admits_skip(TurnWindow::new(0, 0), 12_000));
}

#[test]
fn request_fits_with_output_reserve_matrix() {
    assert!(request_fits_with_output_reserve(
        TurnWindow::new(64_000, 0),
        12_000
    ));
    assert!(request_fits_with_output_reserve(
        TurnWindow::new(64_000, 0),
        60_000
    ));
    assert!(!request_fits_with_output_reserve(
        TurnWindow::new(64_000, 0),
        66_188
    ));
    assert!(!request_fits_with_output_reserve(
        TurnWindow::new(64_000, 8_000),
        60_000
    ));
    assert!(request_fits_with_output_reserve(
        TurnWindow::new(64_000, 4_000),
        60_000
    ));
    assert!(!request_fits_with_output_reserve(TurnWindow::new(0, 0), 1));
}

const MASKING_ALPHABET: [&str; 18] = [
    "screenshot",
    "SCREENSHOT",
    ".png",
    ".PNG",
    "/",
    "C:",
    "a",
    " ",
    "\n",
    "'",
    "\"",
    "截",
    "x.png",
    "Screenshot_1",
    "ſcreenshot",
    ".pnG",
    "\u{212a}",
    "\u{130}",
];

const ORACLE_SCREENSHOT: [char; 10] = ['s', 'c', 'r', 'e', 'e', 'n', 's', 'h', 'o', 't'];
const ORACLE_PNG: [char; 4] = ['.', 'p', 'n', 'g'];

fn is_oracle_separator(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}') || c == '"' || c == '\''
}

fn oracle_fold(c: char) -> char {
    match c {
        '\u{17f}' => 's',
        '\u{212a}' => 'k',
        '\u{130}' | '\u{131}' => 'i',
        _ => c.to_ascii_lowercase(),
    }
}

/// Leftmost-greedy match of `(?:[A-Za-z]:)?[^\s"']*screenshot[^\s"']*\.png`
/// at `start`, with explicit backtracking, returning where the match ends.
fn oracle_match_at(chars: &[char], start: usize) -> Option<usize> {
    let non_separator_run = |from: usize| {
        let mut end = from;
        while end < chars.len() && !is_oracle_separator(chars[end]) {
            end += 1;
        }
        end
    };
    let matches_at = |at: usize, needle: &[char]| {
        needle.iter().enumerate().all(|(offset, needle_char)| {
            chars
                .get(at + offset)
                .is_some_and(|c| oracle_fold(*c) == oracle_fold(*needle_char))
        })
    };
    for with_drive in [true, false] {
        let mut position = start;
        if with_drive {
            if !chars.get(position).is_some_and(char::is_ascii_alphabetic)
                || chars.get(position + 1) != Some(&':')
            {
                continue;
            }
            position += 2;
        }
        let word_run_end = non_separator_run(position);
        for word_at in (position..word_run_end).rev() {
            if matches_at(word_at, &ORACLE_SCREENSHOT) {
                let after_word = word_at + ORACLE_SCREENSHOT.len();
                let png_run_end = non_separator_run(after_word);
                for png_at in (after_word..png_run_end).rev() {
                    if matches_at(png_at, &ORACLE_PNG) {
                        return Some(png_at + ORACLE_PNG.len());
                    }
                }
            }
        }
    }
    None
}

/// Substitute `<screenshot>` the way the path pattern does: leftmost match
/// first, continuing after each replacement.
fn oracle_sub(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut substituted = String::new();
    let mut consumed = 0;
    let mut start = 0;
    while start < chars.len() {
        if let Some(end) = oracle_match_at(&chars, start) {
            substituted.extend(&chars[consumed..start]);
            substituted.push_str("<screenshot>");
            consumed = end;
            start = end;
        } else {
            start += 1;
        }
    }
    substituted.extend(&chars[consumed..]);
    substituted
}

fn enumerate_from(prefix: &str, parts_left: usize, out: &mut Vec<String>) {
    out.push(prefix.to_owned());
    if parts_left == 0 {
        return;
    }
    for piece in MASKING_ALPHABET {
        enumerate_from(&format!("{prefix}{piece}"), parts_left - 1, out);
    }
}

struct DeterministicRng(u64);

impl DeterministicRng {
    fn next_index(&mut self, bound: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_034_888_963_407);
        let picked = (self.0 >> 33) % (bound as u64);
        usize::try_from(picked).unwrap_or(0)
    }
}

fn sampled_texts(count: usize, max_pieces: usize) -> Vec<String> {
    let mut rng = DeterministicRng(0x5eed_5eed_1234_5678);
    (0..count)
        .map(|_| {
            let pieces = rng.next_index(max_pieces + 1);
            (0..pieces)
                .map(|_| MASKING_ALPHABET[rng.next_index(MASKING_ALPHABET.len())].to_owned())
                .collect::<String>()
        })
        .collect()
}

#[test]
fn screenshot_path_masking_matches_the_pinned_contract() {
    let cases = [
        (
            "see C:/tmp/Screenshot_01.PNG, then x/screenshot.png",
            "see <screenshot>, then <screenshot>",
        ),
        ("ſcreenshot.png", "<screenshot>"),
        ("ſcreenſhot x.PNG", "ſcreenſhot x.PNG"),
        ("x/ſcreenshot.png?raw=1", "<screenshot>?raw=1"),
        ("SCREENSHOT.PNG", "<screenshot>"),
        ("screenshotſ.png", "<screenshot>"),
        ("\u{212a}screenshot.png", "<screenshot>"),
        ("\u{130}screenshot.png", "<screenshot>"),
        ("a screenshot.png b x.png", "a <screenshot> b x.png"),
        ("screenshot.pngscreenshot.png", "<screenshot>"),
        ("screenshot1.pngscreenshot2.png?z", "<screenshot>?z"),
        ("C:screenshot.png", "<screenshot>"),
        ("png.screenshot", "png.screenshot"),
        ("screenshot", "screenshot"),
        ("screenshot.PnG", "<screenshot>"),
        ("截screenshot截.png截", "<screenshot>截"),
        ("screenshot .png", "screenshot .png"),
        ("screenshot.png\u{1c}", "<screenshot>\u{1c}"),
        ("\u{1c}screenshot.png", "\u{1c}<screenshot>"),
        ("x'screenshot.png'", "x'<screenshot>'"),
        ("\"screenshot.png\"", "\"<screenshot>\""),
        ("ſCREENSHOT.png", "<screenshot>"),
    ];
    for (input, expected) in cases {
        assert_eq!(mask_screenshot_paths(input).as_ref(), expected);
    }
}

#[test]
fn screenshot_path_masking_matches_the_path_pattern() {
    let mut exhaustive = Vec::new();
    enumerate_from("", 4, &mut exhaustive);
    for text in exhaustive {
        assert_eq!(
            mask_screenshot_paths(&text).as_ref(),
            oracle_sub(&text),
            "masking diverged for {text:?}"
        );
    }
    for text in sampled_texts(400, 24) {
        assert_eq!(
            mask_screenshot_paths(&text).as_ref(),
            oracle_sub(&text),
            "masking diverged for {text:?}"
        );
    }
}

#[test]
fn unspaced_summary_scan_is_linear() {
    // A CJK subagent summary with no spaces and no .png used to make the
    // original pattern backtrack cubically; the scan is now one pass per
    // token.
    let summary = format!("{}終わり", "日本語の要約screenshot".repeat(300));
    let started = Instant::now();
    let masked = mask_screenshot_paths(&summary);
    let elapsed = started.elapsed();
    assert_eq!(masked.as_ref(), summary.as_str());
    assert!(
        elapsed.as_secs() < 5,
        "masking a 320K-character unspaced summary took {elapsed:?}"
    );
    assert_eq!(
        mask_screenshot_paths("see C:/tmp/Screenshot_01.PNG, then x/screenshot.png").as_ref(),
        "see <screenshot>, then <screenshot>"
    );
}

const CONTEXT_WINDOW: usize = 64_000;
const FILE_CHARS: usize = 30_000;
const TOOL_FRAMING_TOKENS: usize = 200;
const MODEL_ID: &str = "loopback-test-model";

fn fixture_content(name: &str) -> String {
    let mut lines = Vec::new();
    let mut total_chars = 0_usize;
    let mut index = 0_usize;
    while total_chars < FILE_CHARS {
        let words: Vec<String> = (0..10)
            .map(|word| {
                format!(
                    "w{:05}",
                    (index * 7919 + word * 104_729 + name.len() * 13) % 100_000
                )
            })
            .collect();
        let line = format!("{name} line {index:05}: {}", words.join(" "));
        total_chars += line.chars().count() + 1;
        lines.push(line);
        index += 1;
    }
    lines.push(format!("ENDMARK-{name}-OK"));
    lines.join("\n")
}

fn request_estimate(request: &ChatRequest) -> usize {
    let chars = request.messages.iter().fold(0_usize, |total, message| {
        let arguments = message.tool_calls.iter().fold(0_usize, |args, call| {
            args.saturating_add(call.arguments.to_string().chars().count())
        });
        total + message.content.chars().count() + arguments
    });
    chars.div_ceil(4).saturating_add(TOOL_FRAMING_TOKENS)
}

fn usage(input_tokens: usize) -> TokenUsage {
    TokenUsage {
        input_tokens: u64::try_from(input_tokens).unwrap_or(u64::MAX),
        output_tokens: 16,
        ..TokenUsage::default()
    }
}

fn text_response(text: &str, input_tokens: usize) -> ChatResponse {
    ChatResponse {
        message: Message::assistant(text.to_owned(), None, Vec::new()),
        usage: usage(input_tokens),
        finish_reason: "stop".to_owned(),
        model: MODEL_ID.to_owned(),
    }
}

fn tool_response(sequence: usize, arguments: Value, input_tokens: usize) -> ChatResponse {
    ChatResponse {
        message: Message::assistant(
            String::new(),
            None,
            vec![ToolCall {
                id: format!("call-{sequence}"),
                name: "read_file".to_owned(),
                arguments,
            }],
        ),
        usage: usage(input_tokens),
        finish_reason: "tool_calls".to_owned(),
        model: MODEL_ID.to_owned(),
    }
}

struct Scenario {
    turn_index: usize,
    varied: bool,
    once: bool,
    /// Report zero input tokens, so no usage anchor ever exists and the
    /// engine's readings stay estimate-based for the whole turn.
    usage_less: bool,
    /// Number of assembled requests that carried the wide probe's schema,
    /// the only part of a request that prices the wide description.
    wide_schema_requests: usize,
    /// Model window this scenario enforces on the transcript estimate.
    context_window: usize,
    need: Vec<String>,
    read: HashSet<String>,
    calls: usize,
    sequence: usize,
}

impl Scenario {
    fn respond(&mut self, request: &ChatRequest) -> HermesResult<ChatResponse> {
        let estimate = request_estimate(request);
        let input_tokens = if self.usage_less { 0 } else { estimate };
        self.calls += 1;
        if request.tools.iter().any(|tool| tool.name == "wide_probe") {
            self.wide_schema_requests += 1;
        }
        if estimate > self.context_window {
            return Err(HermesError::Provider(format!(
                "maximum context length is {} tokens (context_length_exceeded)",
                self.context_window
            )));
        }
        if self.calls > 150 {
            return Ok(text_response("GAVE-UP", input_tokens));
        }
        let turn = self.turn_index;
        let next_read = if turn == 2 || self.once {
            let names: Vec<String> = if turn == 2 {
                ["t0", "t1", "t2", "t3"]
                    .iter()
                    .map(|name| (*name).to_owned())
                    .collect()
            } else {
                self.need.clone()
            };
            names
                .iter()
                .find(|name| !self.read.contains(*name))
                .cloned()
        } else {
            let tool_text = request
                .messages
                .iter()
                .filter(|message| message.role == Role::Tool)
                .map(|message| message.content.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            self.need
                .iter()
                .find(|name| !tool_text.contains(&format!("ENDMARK-{name}-OK")))
                .cloned()
        };
        match next_read {
            None => Ok(text_response(&format!("RESULT {turn}"), input_tokens)),
            Some(name) => {
                self.read.insert(name.clone());
                self.sequence += 1;
                let mut arguments = json!({ "path": name });
                if self.varied {
                    arguments["offset"] = json!(1);
                    arguments["limit"] = json!(5_000 + self.sequence);
                }
                Ok(tool_response(self.sequence, arguments, input_tokens))
            }
        }
    }
}

struct LoopbackProvider {
    scenario: Arc<Mutex<Scenario>>,
}

#[async_trait]
impl LlmProvider for LoopbackProvider {
    #[allow(clippy::unnecessary_literal_bound)]
    fn name(&self) -> &str {
        "loopback"
    }

    async fn complete(
        &self,
        request: &ChatRequest,
        _stream_tx: Option<ChunkSender>,
    ) -> HermesResult<ChatResponse> {
        lock(&self.scenario).respond(request)
    }
}

struct FileReaderTool {
    files: HashMap<String, String>,
    read_counts: Mutex<HashMap<String, usize>>,
}

#[async_trait]
impl Tool for FileReaderTool {
    #[allow(clippy::unnecessary_literal_bound)]
    fn name(&self) -> &str {
        "read_file"
    }

    #[allow(clippy::unnecessary_literal_bound)]
    fn description(&self) -> &str {
        "Read one fixture file from the recorded set."
    }

    #[allow(clippy::unnecessary_literal_bound)]
    fn toolset(&self) -> &str {
        "core"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "path": {"type": "string"},
                "offset": {"type": "integer", "minimum": 1},
                "limit": {"type": "integer", "minimum": 1}
            },
            "required": ["path"]
        })
    }

    async fn execute(&self, args: Value, _context: &ToolContext) -> HermesResult<ToolResult> {
        let Some(path) = args.get("path").and_then(Value::as_str) else {
            return Ok(ToolResult::err("read_file requires a path"));
        };
        let Some(content) = self.files.get(path) else {
            return Ok(ToolResult::err("no such fixture file"));
        };
        let offset = args
            .get("offset")
            .and_then(Value::as_u64)
            .unwrap_or(1)
            .max(1);
        let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(100_000);
        let skip_past = usize::try_from(offset).unwrap_or(1).saturating_sub(1);
        let take = usize::try_from(limit).unwrap_or(usize::MAX);
        let gutter_base = usize::try_from(offset).unwrap_or(1);
        let lines: Vec<&str> = content.split('\n').skip(skip_past).take(take).collect();
        let body: Vec<String> = lines
            .iter()
            .enumerate()
            .map(|(index, line)| format!("{}|{line}", gutter_base + index))
            .collect();
        let payload = json!({
            "content": body.join("\n"),
            "total_lines": content.split('\n').count(),
            "path": format!("/{path}.txt"),
        });
        let mut counts = lock(&self.read_counts);
        let times_read = counts.entry(path.to_owned()).or_insert(0);
        *times_read += 1;
        let suffix = if *times_read >= 2 { LOOP_NOTE } else { "" };
        drop(counts);
        Ok(ToolResult::ok(format!("{payload}{suffix}")))
    }
}

/// Character count of the wide tool's description, about 40_000 tokens:
/// alone it fills most of the 64_000-token window.
const WIDE_TOOL_DESCRIPTION_CHARS: usize = 160_000;

/// The wide tool's description: enough schema text that a request whose
/// transcript fits the window still overflows once tool schemas are priced.
fn wide_tool_description() -> String {
    wide_tool_description_with(WIDE_TOOL_DESCRIPTION_CHARS)
}

/// Build a wide-tool description of approximately `chars` characters.
fn wide_tool_description_with(chars: usize) -> String {
    let header = "A wide probe tool whose schema documentation fills most of the model window.";
    let fill = "wide schema documentation column that the request must price ";
    let repeats = chars / fill.chars().count();
    format!("{header}{}", fill.repeat(repeats))
}

/// A registered tool the turn never calls; its schema alone makes the
/// assembled request too large for the window.
struct WideSchemaTool {
    description: String,
}

#[async_trait]
impl Tool for WideSchemaTool {
    #[allow(clippy::unnecessary_literal_bound)]
    fn name(&self) -> &str {
        "wide_probe"
    }

    fn description(&self) -> &str {
        &self.description
    }

    #[allow(clippy::unnecessary_literal_bound)]
    fn toolset(&self) -> &str {
        "core"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "query": {"type": "string"}
            },
            "required": ["query"]
        })
    }

    async fn execute(&self, _args: Value, _context: &ToolContext) -> HermesResult<ToolResult> {
        Ok(ToolResult::err("the wide probe is never executed"))
    }
}

struct NoopTerminal;

#[async_trait]
impl TerminalBackend for NoopTerminal {
    fn kind(&self) -> TerminalBackendKind {
        TerminalBackendKind::Local
    }

    async fn execute(&self, _request: &ExecRequest) -> HermesResult<ExecOutput> {
        Ok(ExecOutput {
            exit_code: 0,
            stdout: String::new(),
            stderr: String::new(),
            truncated: false,
            timed_out: false,
            duration_ms: 0,
        })
    }
}

struct Harness {
    agent: AIAgent,
    store: Arc<StateStore>,
    scenario: Arc<Mutex<Scenario>>,
    _home: TempDir,
}

/// Extra knobs the paused-skip admission tests need beyond the livelock
/// harness: a provider that reports no input tokens, a wide tool whose
/// schema fills most of the window, a requested output cap the engine
/// plans its output reserve from, and compaction settings a case tunes so
/// the pass prepared in the background is a turn's only summary.
#[derive(Clone, Copy, Default)]
struct HarnessTuning {
    usage_less: bool,
    wide_tool: bool,
    max_tokens: Option<u32>,
    prepare_ahead: Option<bool>,
    keep_recent_turns: Option<usize>,
    threshold_pct: Option<u8>,
    context_window: Option<usize>,
    model: Option<&'static str>,
    wide_tool_description_chars: Option<usize>,
}

fn build_harness(
    varied: bool,
    once: bool,
    need: Vec<String>,
    extra_files: &[&str],
) -> Result<Harness, Box<dyn Error>> {
    build_tuned_harness(varied, once, need, extra_files, HarnessTuning::default())
}

fn build_tuned_harness(
    varied: bool,
    once: bool,
    need: Vec<String>,
    extra_files: &[&str],
    tuning: HarnessTuning,
) -> Result<Harness, Box<dyn Error>> {
    let mut file_names = need.clone();
    file_names.extend(extra_files.iter().map(|name| (*name).to_owned()));
    let files: HashMap<String, String> = file_names
        .iter()
        .map(|name| (name.clone(), fixture_content(name)))
        .collect();
    let tool = FileReaderTool {
        files,
        read_counts: Mutex::new(HashMap::new()),
    };
    let context_window = tuning.context_window.unwrap_or(CONTEXT_WINDOW);
    let scenario = Arc::new(Mutex::new(Scenario {
        turn_index: 1,
        varied,
        once,
        usage_less: tuning.usage_less,
        wide_schema_requests: 0,
        context_window,
        need,
        read: HashSet::new(),
        calls: 0,
        sequence: 0,
    }));
    let mut config = HermesConfig {
        model: tuning.model.unwrap_or(MODEL_ID).to_owned(),
        max_iterations: 200,
        ..HermesConfig::default()
    };
    config.compression.enabled = true;
    config.compression.threshold_pct = 50;
    config.compression.prepare_ahead = tuning.prepare_ahead.unwrap_or(true);
    if let Some(threshold_pct) = tuning.threshold_pct {
        config.compression.threshold_pct = threshold_pct;
    }
    if let Some(keep_recent_turns) = tuning.keep_recent_turns {
        config.compression.keep_recent_turns = keep_recent_turns;
    }
    config.approval.mode = ApprovalMode::Yolo;
    config.max_tokens = tuning.max_tokens;
    let dir = tempdir()?;
    let home = HermesHome::new(dir.path().join("home"), "default")?;
    home.ensure_layout()?;
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace)?;
    let skills = Arc::new(SkillManager::new(&home, Vec::new()));
    let background = Arc::new(BackgroundProcessRegistry::new(&workspace));
    let mut registry = ToolRegistry::new();
    registry.register(Arc::new(tool));
    if tuning.wide_tool {
        registry.register(Arc::new(WideSchemaTool {
            description: tuning
                .wide_tool_description_chars
                .map_or_else(wide_tool_description, wide_tool_description_with),
        }));
    }
    let store = Arc::new(StateStore::open_in_memory()?);
    let provider: Arc<dyn LlmProvider> = Arc::new(LoopbackProvider {
        scenario: Arc::clone(&scenario),
    });
    let agent = AIAgent::new(
        AgentConfig {
            config,
            context_window,
            workspace_root: workspace,
            home,
        },
        provider,
        Arc::new(registry),
        Arc::clone(&store),
        skills,
        Arc::new(SecretScope::in_memory()),
        Arc::new(AllowAllApprovalHandler),
        Arc::new(NoopTerminal),
        background,
        Vec::new(),
    )?;
    Ok(Harness {
        agent,
        store,
        scenario,
        _home: dir,
    })
}

#[derive(Default)]
struct TurnEvents {
    compressions: usize,
    pause_warnings: usize,
    lagged: usize,
}

impl TurnEvents {
    fn record(&mut self, event: &AgentEvent) {
        match event {
            AgentEvent::ContextCompressed { .. } => self.compressions += 1,
            AgentEvent::Status { level, message }
                if level == "warn" && message.contains("rest of this turn") =>
            {
                self.pause_warnings += 1;
            }
            _ => {}
        }
    }
}

/// A live collector for one turn's events.
///
/// The engine's event channel is a bounded broadcast buffer, so a receiver
/// drained only after `run_turn` returns lags behind any turn that emits more
/// events than the buffer holds and silently loses the earliest ones. The
/// recorder instead receives concurrently while the turn runs. Stopping is
/// deterministic: the turn finishes, the collector is signalled, the task
/// drains every event the buffer still holds before it exits, and only then
/// are the counts read. The lag counter turns any future overflow into a
/// loud failure instead of silently wrong assertions.
struct EventRecorder {
    shared: Arc<Mutex<TurnEvents>>,
    stop: watch::Sender<bool>,
    handle: Option<tokio::task::JoinHandle<()>>,
}

impl EventRecorder {
    /// Subscribe and start collecting before the turn begins.
    fn start(agent: &AIAgent) -> Self {
        let mut receiver = agent.subscribe();
        let (stop, mut stop_signal) = watch::channel(false);
        let shared = Arc::new(Mutex::new(TurnEvents::default()));
        let counts = Arc::clone(&shared);
        let handle = tokio::spawn(async move {
            loop {
                tokio::select! {
                    incoming = receiver.recv() => match incoming {
                        Ok(event) => lock(&counts).record(&event),
                        Err(RecvError::Lagged(dropped)) => {
                            let dropped = usize::try_from(dropped).unwrap_or(usize::MAX);
                            lock(&counts).lagged += dropped;
                        }
                        Err(RecvError::Closed) => break,
                    },
                    _ = stop_signal.changed() => {
                        while let Ok(event) = receiver.try_recv() {
                            lock(&counts).record(&event);
                        }
                        break;
                    }
                }
            }
        });
        Self {
            shared,
            stop,
            handle: Some(handle),
        }
    }

    /// Stop the collector once its turn has finished, wait for it to drain
    /// every event the buffer still holds, and return the counts gathered.
    async fn take_events(&mut self) -> TurnEvents {
        let _ = self.stop.send(true);
        if let Some(handle) = self.handle.take() {
            let _ = handle.await;
        }
        let events = std::mem::take(&mut *lock(&self.shared));
        assert_eq!(
            events.lagged, 0,
            "the event buffer overflowed and dropped early turn events"
        );
        events
    }
}

impl Drop for EventRecorder {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}

impl Harness {
    /// Run one turn while a live collector counts its events, so a turn that
    /// emits more events than the broadcast buffer holds can never lose the
    /// earliest ones to a post-turn drain.
    async fn run_turn(
        &self,
        session_id: &SessionId,
        user_input: &str,
        cancel: watch::Receiver<bool>,
    ) -> Result<(TurnOutcome, TurnEvents), Box<dyn Error>> {
        let mut recorder = EventRecorder::start(&self.agent);
        let outcome = self.agent.run_turn(session_id, user_input, cancel).await?;
        let events = recorder.take_events().await;
        Ok((outcome, events))
    }
}

async fn six_file_working_set(varied: bool) -> Result<(), Box<dyn Error>> {
    let need: Vec<String> = (0..6).map(|index| format!("f{index}")).collect();
    let harness = build_harness(varied, false, need, &["t0", "t1", "t2", "t3"])?;
    let session = harness.agent.new_session("livelock", "test")?;
    let (_cancel_sender, cancel_receiver) = watch::channel(false);
    let (first_outcome, first) = harness
        .run_turn(
            &session.id,
            "turn 1: read the files",
            cancel_receiver.clone(),
        )
        .await?;
    let first_calls = lock(&harness.scenario).calls;
    lock(&harness.scenario).turn_index = 2;
    lock(&harness.scenario).calls = 0;
    let (second_outcome, second) = harness
        .run_turn(&session.id, "turn 2: read the files", cancel_receiver)
        .await?;

    assert_eq!(first_outcome.final_response, "RESULT 1");
    assert!(first_calls <= 40, "turn 1 needed {first_calls} calls");
    assert!(first.compressions <= PAUSE_STRIKES as usize + 3);
    assert_eq!(first.pause_warnings, 1);
    assert_eq!(second_outcome.final_response, "RESULT 2");
    assert_eq!(second.pause_warnings, 0);
    // Fresh guard: turn 2 still compacts electively when its new reads cross
    // the threshold, so the old working set is gone from the transcript.
    let transcript = harness.store.load_messages(&session.id)?;
    let kept_marks = (0..6)
        .filter(|index| {
            transcript
                .iter()
                .any(|message| message.content.contains(&format!("ENDMARK-f{index}-OK")))
        })
        .count();
    assert!(kept_marks < 6);
    Ok(())
}

#[tokio::test]
async fn six_file_working_set_finishes_and_next_turn_starts_unpaused_identical_reads()
-> Result<(), Box<dyn Error>> {
    six_file_working_set(false).await
}

#[tokio::test]
async fn six_file_working_set_finishes_and_next_turn_starts_unpaused_varied_reads()
-> Result<(), Box<dyn Error>> {
    six_file_working_set(true).await
}

#[tokio::test]
async fn long_turn_reading_new_files_is_never_paused() -> Result<(), Box<dyn Error>> {
    let need: Vec<String> = (0..24).map(|index| format!("p{index}")).collect();
    let harness = build_harness(false, true, need, &[])?;
    let session = harness.agent.new_session("productive", "test")?;
    let (_cancel_sender, cancel_receiver) = watch::channel(false);
    let (outcome, events) = harness
        .run_turn(&session.id, "read every file once", cancel_receiver)
        .await?;
    assert_eq!(outcome.final_response, "RESULT 1");
    assert!(events.compressions > PAUSE_STRIKES as usize);
    assert_eq!(events.pause_warnings, 0);
    Ok(())
}

#[tokio::test]
async fn proactive_pruning_preserves_tail_until_elective_compaction_commits()
-> Result<(), Box<dyn Error>> {
    let need: Vec<String> = (0..12).map(|index| format!("f{index}")).collect();
    let harness = build_tuned_harness(
        false,
        true,
        need,
        &[],
        HarnessTuning {
            prepare_ahead: Some(false),
            ..HarnessTuning::default()
        },
    )?;
    let session = harness.agent.new_session("foreground-pruning", "test")?;
    let (_cancel_sender, cancel_receiver) = watch::channel(false);
    let (outcome, events) = harness
        .run_turn(&session.id, "read every file once", cancel_receiver)
        .await?;

    assert_eq!(outcome.final_response, "RESULT 1");
    assert!(events.compressions > 0);
    assert_eq!(events.pause_warnings, 0);
    let transcript = harness.store.load_messages(&session.id)?;
    let tool_rows: Vec<&Message> = transcript
        .iter()
        .filter(|message| message.role == Role::Tool)
        .collect();
    assert_ne!(tool_rows.len(), 0);
    assert!(
        tool_rows
            .iter()
            .all(|message| !message.content.starts_with("[read_file] (")),
        "proactive pruning pressure-demoted a protected tool result"
    );
    Ok(())
}

#[tokio::test]
async fn paused_turn_skips_prepare_ahead_while_an_unpaused_turn_prepares()
-> Result<(), Box<dyn Error>> {
    let need: Vec<String> = (0..6).map(|index| format!("f{index}")).collect();
    let paused_case = build_harness(false, false, need, &[])?;
    let session_paused = paused_case.agent.new_session("paused", "test")?;
    let (_cancel_sender, cancel_receiver) = watch::channel(false);
    let (outcome, events) = paused_case
        .run_turn(
            &session_paused.id,
            "turn 1: read the files",
            cancel_receiver,
        )
        .await?;
    assert_eq!(outcome.final_response, "RESULT 1");
    assert_eq!(events.pause_warnings, 1);
    assert!(
        paused_case
            .agent
            .is_prepared_compaction_idle(&session_paused.id)
    );

    // Four reads leave the transcript near 32,000 estimated tokens: above
    // the prepare-ahead floor of a 55% threshold (30,976) yet below the
    // threshold itself (35,200), so the turn never prunes or compacts in the
    // foreground and the pass prepared in the background is its only
    // summary. Keeping two recent turns leaves the z0 and z1 reads for that
    // pass to summarize.
    let control_need: Vec<String> = (0..4).map(|index| format!("z{index}")).collect();
    let control_case = build_tuned_harness(
        false,
        true,
        control_need,
        &[],
        HarnessTuning {
            keep_recent_turns: Some(2),
            threshold_pct: Some(55),
            ..HarnessTuning::default()
        },
    )?;
    let session_control = control_case.agent.new_session("productive", "test")?;
    let (_control_sender, control_receiver) = watch::channel(false);
    let (_, control_events) = control_case
        .run_turn(
            &session_control.id,
            "read every file once",
            control_receiver,
        )
        .await?;
    assert_eq!(control_events.pause_warnings, 0);
    assert!(
        !control_case
            .agent
            .is_prepared_compaction_idle(&session_control.id)
    );
    Ok(())
}

/// A usage-less provider leaves the engine only transcript estimates, which
/// price none of the request's tool schemas. Once the guard pauses, a turn
/// whose transcript fits the window must still compact when the assembled
/// request (transcript plus schemas plus framing) does not, instead of
/// skipping an over-window request.
#[tokio::test]
async fn paused_turn_compacts_when_anchorless_request_plus_tool_schemas_exceed_window()
-> Result<(), Box<dyn Error>> {
    let need: Vec<String> = (0..6).map(|index| format!("f{index}")).collect();
    let harness = build_tuned_harness(
        false,
        false,
        need,
        &[],
        HarnessTuning {
            usage_less: true,
            wide_tool: true,
            max_tokens: None,
            keep_recent_turns: None,
            threshold_pct: None,
            ..HarnessTuning::default()
        },
    )?;
    let session = harness.agent.new_session("anchorless", "test")?;
    let (_cancel_sender, cancel_receiver) = watch::channel(false);
    let (outcome, events) = harness
        .run_turn(&session.id, "turn 1: read the files", cancel_receiver)
        .await?;

    // The schema reaches the engine only through the request's tool list;
    // without it the wide description is priced nowhere and the test would
    // pass for the wrong reason.
    assert!(
        lock(&harness.scenario).wide_schema_requests > 0,
        "no request carried the wide probe's schema"
    );
    // The transcript alone never outgrows the window, so the message-only
    // estimate would keep admitting a skip; the wide tool's schema makes
    // every assembled request too large, so elective compaction must keep
    // running past the pause for as long as the turn re-reads.
    assert_eq!(events.pause_warnings, 1);
    assert!(
        events.compressions > PAUSE_STRIKES as usize + 3,
        "paused turn skipped elective compaction with {} compressions",
        events.compressions
    );
    // The re-read working set can never fit beside the schemas, so the turn
    // runs to the scenario's bound instead of converging.
    assert_eq!(outcome.final_response, "GAVE-UP");
    Ok(())
}

/// The paused skip must count the requested output cap: with 30_000 of the
/// 64_000-token window reserved for output, a transcript above 34_000 tokens
/// never fits, and the turn must keep compacting instead of skipping the
/// request over the window.
#[tokio::test]
async fn paused_turn_compacts_when_request_plus_output_reserve_exceeds_window()
-> Result<(), Box<dyn Error>> {
    let need: Vec<String> = (0..6).map(|index| format!("f{index}")).collect();
    let harness = build_tuned_harness(
        false,
        false,
        need,
        &[],
        HarnessTuning {
            max_tokens: Some(30_000),
            ..HarnessTuning::default()
        },
    )?;
    let session = harness.agent.new_session("reserved", "test")?;
    let (_cancel_sender, cancel_receiver) = watch::channel(false);
    let (outcome, events) = harness
        .run_turn(&session.id, "turn 1: read the files", cancel_receiver)
        .await?;

    assert_eq!(events.pause_warnings, 1);
    assert!(
        events.compressions > PAUSE_STRIKES as usize + 3,
        "paused turn skipped elective compaction with {} compressions",
        events.compressions
    );
    // The working set cannot fit beside its output reserve, so the turn runs
    // to the scenario's bound instead of converging.
    assert_eq!(outcome.final_response, "GAVE-UP");
    Ok(())
}

/// A model whose catalog advertises a large output cap must not lend that cap
/// to the elective-skip window when the operator configured none. Here the
/// paused turn's assembled request plus the 54K-token tool schema still fits
/// the 128K window, so only `max_tokens = None` (a zero reserve) admits the
/// skip; borrowing a reasoning model's 65,536-token catalog default would
/// reject every skip and livelock the turn.
///
/// Tuning arithmetic against `build_tuned_harness`'s exact fixture: one read
/// appends about 7,940 estimated tokens, so the 18% threshold (23,040 tokens)
/// first trips after three reads while files remain unread.
/// `keep_recent_turns = 4` keeps the pruned candidate (four retained pairs,
/// about 31,900 tokens) above that threshold, so the summary pass still
/// commits real compactions the guard can score; two re-read-only cycles
/// then pause the turn well before the ninth file is read. A tighter keep
/// (for example 2) leaves the pruned candidate near 16,000 tokens, so every
/// attempt degrades into prune-only stubbing the guard never scores and the
/// turn never pauses. After the pause the transcript holds all nine ENDMARK
/// rows (about 71,800 tokens), so the assembled request stays under 128,000
/// tokens with a zero reserve while exceeding the 62,464 tokens a 65,536
/// catalog cap would leave.
#[tokio::test]
async fn deepseek_reasoner_paused_turn_skips_compaction_without_catalog_output_reserve()
-> Result<(), Box<dyn Error>> {
    let need: Vec<String> = (0..9).map(|index| format!("d{index}")).collect();
    let harness = build_tuned_harness(
        false,
        false,
        need,
        &[],
        HarnessTuning {
            usage_less: true,
            wide_tool: true,
            max_tokens: None,
            keep_recent_turns: Some(4),
            threshold_pct: Some(18),
            context_window: Some(128_000),
            model: Some("deepseek-reasoner"),
            wide_tool_description_chars: Some(216_000),
            ..HarnessTuning::default()
        },
    )?;
    let session = harness.agent.new_session("deepseek-reasoner", "test")?;
    let (_cancel_sender, cancel_receiver) = watch::channel(false);
    let (outcome, events) = harness
        .run_turn(&session.id, "turn 1: read the working set", cancel_receiver)
        .await?;

    assert!(
        lock(&harness.scenario).wide_schema_requests > 0,
        "no request carried the wide probe's schema"
    );
    assert_eq!(events.pause_warnings, 1);
    assert!(
        events.compressions > PAUSE_STRIKES as usize,
        "the turn never accumulated the two no-progress compactions"
    );
    assert!(
        events.compressions <= PAUSE_STRIKES as usize + 2,
        "paused turn kept compacting with {} compressions",
        events.compressions
    );
    assert_eq!(outcome.final_response, "RESULT 1");
    Ok(())
}
