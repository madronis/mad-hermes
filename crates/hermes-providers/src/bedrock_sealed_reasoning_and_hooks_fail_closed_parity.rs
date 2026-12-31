#![forbid(unsafe_code)]
//! Fail-closed hook defaults and compaction-keyed Converse reasoning replay.
//!
//! A shell guard that crashes, times out, or cannot start normally leaves the
//! operation it observes running. Analysis of one hook entry can no longer make
//! that safe, so the installation may declare a single default and let every
//! entry without an explicit value inherit it. A per-entry value, canonical or
//! alias, always wins; a value that is present but not a boolean is a typo and
//! falls back to the policy. Events that cannot block keep warning and failing
//! open.
//!
//! The second policy belongs to the native Converse replay path. Once a
//! compaction handoff replaces the prefix a reasoning model reasoned over, the
//! model rejects its own sealed blocks minted before that handoff. The handoff
//! identity is a digest of the handoff text alone, so request text merged into
//! the same row, a dropped metadata key, or a restart does not change it. A
//! turn remembers the identity it answered under in its issuer stamp; replay
//! keeps that turn's sealed reasoning only while the stamp matches the current
//! handoff, wherever the turn sits. Row position never decides it.

use std::collections::{BTreeMap, BTreeSet};

use hermes_security::Redactor;
use serde_json::{Map, Value, json};

/// Configuration key declaring the installation-wide fail-closed policy.
pub const FAIL_CLOSED_DEFAULT_KEY: &str = "fail_closed_default";

/// Canonical per-entry fail-closed key.
pub const FAIL_CLOSED_KEY: &str = "fail_closed";

/// Compatibility alias recognized beside the canonical key.
pub const FAIL_CLOSED_ALIAS_KEY: &str = "failClosed";

/// Reserved `hooks` keys that are policies or sections, never events.
pub const RESERVED_HOOK_KEYS: [&str; 3] = ["output_spill", "outbound", FAIL_CLOSED_DEFAULT_KEY];

/// Events whose hooks may block the operation they guard.
pub const BLOCKING_HOOK_EVENTS: [&str; 1] = ["pre_tool_call"];

/// Events that accept a matcher.
pub const MATCHER_HOOK_EVENTS: [&str; 3] = ["pre_tool_call", "on_tool_start", "post_tool_call"];

/// Default timeout of one hook process, in seconds.
pub const DEFAULT_HOOK_TIMEOUT_SECS: u64 = 60;

/// Largest accepted timeout of one hook process, in seconds.
pub const MAX_HOOK_TIMEOUT_SECS: u64 = 300;

/// One accepted shell-hook entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellHookSpec {
    /// Event the entry listens for.
    pub event: String,
    /// Position of the entry inside its event list.
    pub index: usize,
    /// Command line run for the event.
    pub command: String,
    /// Optional matcher restricting which event payloads run the hook.
    pub matcher: Option<String>,
    /// Per-process timeout in seconds.
    pub timeout_secs: u64,
    /// Whether a failed run blocks a blocking-capable event.
    pub fail_closed: bool,
}

/// Result of analyzing one hook entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntryParse {
    /// Accepted spec, absent when the entry was malformed or refused.
    pub spec: Option<ShellHookSpec>,
    /// Whether the entry was well formed but deliberately refused.
    pub refused: bool,
    /// Diagnostics emitted while analyzing the entry.
    pub warnings: Vec<String>,
}

/// Result of analyzing a complete `hooks` block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookParseOutcome {
    /// Accepted specs in configuration order.
    pub specs: Vec<ShellHookSpec>,
    /// Whether every analyzed entry was well formed.
    pub complete: bool,
    /// Resolved installation-wide fail-closed policy.
    pub fail_closed_default: bool,
    /// Diagnostics emitted while analyzing the block.
    pub warnings: Vec<String>,
}

impl Default for HookParseOutcome {
    fn default() -> Self {
        Self {
            specs: Vec::new(),
            complete: true,
            fail_closed_default: false,
            warnings: Vec::new(),
        }
    }
}

/// Outcome of running one hook process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HookRunOutcome {
    /// The process exited with this status.
    Exited(i32),
    /// The process exceeded its timeout.
    TimedOut,
    /// The command or its interpreter could not be started.
    Unavailable,
}

/// Decision a guard contributes to the event it observes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardVerdict {
    /// The guarded operation may proceed.
    Allow,
    /// The guarded operation must not proceed.
    Block(&'static str),
}

/// Return whether `event` may block the operation it guards.
#[must_use]
pub fn is_blocking_hook_event(event: &str) -> bool {
    BLOCKING_HOOK_EVENTS.contains(&event)
}

/// Resolve the `hooks.fail_closed_default` policy plus any diagnostic.
///
/// A missing key resolves to `false`, preserving fail-open behavior. A present
/// but non-boolean value warns and resolves to `false`.
#[must_use]
pub fn resolve_fail_closed_default(hooks_cfg: &Value) -> (bool, Option<String>) {
    let Some(object) = hooks_cfg.as_object() else {
        return (false, None);
    };
    let Some(raw) = object.get(FAIL_CLOSED_DEFAULT_KEY) else {
        return (false, None);
    };
    match raw {
        Value::Bool(value) => (*value, None),
        other => (
            false,
            Some(format!(
                "hooks.{FAIL_CLOSED_DEFAULT_KEY} must be a boolean (got {}); using false (fail open)",
                literal(other)
            )),
        ),
    }
}

/// Resolve the `hooks.fail_closed_default` policy without diagnostics.
#[must_use]
pub fn fail_closed_default(hooks_cfg: &Value) -> bool {
    resolve_fail_closed_default(hooks_cfg).0
}

/// Analyze a complete `hooks` block.
///
/// Reserved keys are skipped, every event must be a list, and each entry is
/// analyzed with the block's resolved default. An entry that sets neither
/// spelling inherits the policy; an explicit valid value wins; a present but
/// non-boolean entry value warns and falls back to the policy.
#[must_use]
pub fn parse_hooks_block(hooks_cfg: &Value) -> HookParseOutcome {
    let Some(object) = hooks_cfg.as_object() else {
        let mut outcome = HookParseOutcome {
            complete: false,
            ..HookParseOutcome::default()
        };
        outcome.warnings.push(format!(
            "hooks must be a mapping; got {}",
            json_type_name(hooks_cfg)
        ));
        return outcome;
    };
    let mut outcome = HookParseOutcome::default();
    let (policy, warning) = resolve_fail_closed_default(hooks_cfg);
    outcome.fail_closed_default = policy;
    outcome.warnings.extend(warning);
    for (event, entries) in object {
        if RESERVED_HOOK_KEYS.contains(&event.as_str()) {
            continue;
        }
        if let Some(entries) = entries.as_array() {
            for (index, raw) in entries.iter().enumerate() {
                let entry = parse_single_entry(event, index, raw, policy);
                outcome.complete &= entry.spec.is_some() || entry.refused;
                outcome.warnings.extend(entry.warnings);
                if let Some(spec) = entry.spec {
                    outcome.specs.push(spec);
                }
            }
        } else {
            outcome.complete = false;
            let kind = json_type_name(entries);
            outcome.warnings.push(format!(
                "hooks.{event} must be a list of hook definitions; got {kind}"
            ));
        }
    }
    outcome
}

/// Analyze an optional `hooks` block.
///
/// An absent block is complete and empty. Non-mapping input yields no specs
/// and an incomplete outcome, matching the reference parser's refusal to treat
/// it as an empty block.
#[must_use]
pub fn parse_hooks(hooks_cfg: Option<&Value>) -> HookParseOutcome {
    match hooks_cfg {
        Some(value) if value.is_object() => parse_hooks_block(value),
        Some(value) => {
            let mut outcome = HookParseOutcome {
                complete: false,
                ..HookParseOutcome::default()
            };
            outcome.warnings.push(format!(
                "hooks must be a mapping; got {}",
                json_type_name(value)
            ));
            outcome
        }
        None => HookParseOutcome::default(),
    }
}

/// Analyze one hook entry under `fail_closed_default`.
#[must_use]
pub fn parse_single_entry(
    event: &str,
    index: usize,
    raw: &Value,
    fail_closed_default: bool,
) -> EntryParse {
    let mut parse = EntryParse {
        spec: None,
        refused: false,
        warnings: Vec::new(),
    };
    let Some(object) = raw.as_object() else {
        let kind = json_type_name(raw);
        parse.warnings.push(format!(
            "hooks.{event}[{index}] must be a mapping; got {kind}"
        ));
        return parse;
    };
    let Some(command) = object
        .get("command")
        .and_then(Value::as_str)
        .filter(|command| !command.trim().is_empty())
    else {
        parse.warnings.push(format!(
            "hooks.{event}[{index}].command must be a non-empty string"
        ));
        return parse;
    };
    let command = command.trim().to_owned();
    let matcher = entry_matcher(event, index, object, &mut parse.warnings);
    let timeout_secs = entry_timeout(event, index, object, &mut parse.warnings);
    let fail_closed = entry_fail_closed(
        event,
        index,
        object,
        fail_closed_default,
        &mut parse.warnings,
    );
    parse.spec = Some(ShellHookSpec {
        event: event.to_owned(),
        index,
        command,
        matcher,
        timeout_secs,
        fail_closed,
    });
    parse
}

/// Analyze the `hooks` member of a configuration value.
#[must_use]
pub fn iter_configured_hooks(config: &Value) -> Vec<ShellHookSpec> {
    config
        .get("hooks")
        .map_or_else(Vec::new, |hooks| parse_hooks_block(hooks).specs)
}

/// Decide what a guard outcome contributes to `event`.
///
/// A non-blocking event always allows, even when the entry carries
/// `fail_closed`. Exit status zero allows and status two blocks. Every other
/// failure blocks only when `fail_closed` is set.
#[must_use]
pub fn guard_verdict(event: &str, fail_closed: bool, outcome: HookRunOutcome) -> GuardVerdict {
    if !is_blocking_hook_event(event) {
        return GuardVerdict::Allow;
    }
    match outcome {
        HookRunOutcome::Exited(0) => GuardVerdict::Allow,
        HookRunOutcome::Exited(2) => GuardVerdict::Block("hook requested a block"),
        HookRunOutcome::Exited(_) => {
            fail_closed_verdict(fail_closed, "hook exited with a failure status")
        }
        HookRunOutcome::TimedOut => fail_closed_verdict(fail_closed, "hook timed out"),
        HookRunOutcome::Unavailable => fail_closed_verdict(fail_closed, "hook could not start"),
    }
}

fn fail_closed_verdict(fail_closed: bool, reason: &'static str) -> GuardVerdict {
    if fail_closed {
        GuardVerdict::Block(reason)
    } else {
        GuardVerdict::Allow
    }
}

fn entry_fail_closed(
    event: &str,
    index: usize,
    object: &Map<String, Value>,
    fail_closed_default: bool,
    warnings: &mut Vec<String>,
) -> bool {
    let raw = object
        .get(FAIL_CLOSED_KEY)
        .or_else(|| object.get(FAIL_CLOSED_ALIAS_KEY));
    let fail_closed = match raw {
        Some(Value::Bool(value)) => *value,
        Some(other) => {
            let literal = literal(other);
            warnings.push(format!(
                "hooks.{event}[{index}].{FAIL_CLOSED_KEY} must be a boolean (got {literal}); using the hooks.{FAIL_CLOSED_DEFAULT_KEY} policy ({fail_closed_default})"
            ));
            fail_closed_default
        }
        None => fail_closed_default,
    };
    if fail_closed && !is_blocking_hook_event(event) {
        let blocking = BLOCKING_HOOK_EVENTS.join(", ");
        warnings.push(format!(
            "hooks.{event}[{index}].{FAIL_CLOSED_KEY}=true will be ignored at runtime: fail_closed only applies to blocking-capable events ({blocking}). The hook will fail open on {event} like any other hook."
        ));
        return false;
    }
    fail_closed
}

fn entry_timeout(
    event: &str,
    index: usize,
    object: &Map<String, Value>,
    warnings: &mut Vec<String>,
) -> u64 {
    let Some(raw) = object.get("timeout") else {
        return DEFAULT_HOOK_TIMEOUT_SECS;
    };
    let Some(timeout) = raw.as_u64() else {
        let literal = literal(raw);
        warnings.push(format!(
            "hooks.{event}[{index}].timeout must be a positive integer (got {literal}); using {DEFAULT_HOOK_TIMEOUT_SECS}s"
        ));
        return DEFAULT_HOOK_TIMEOUT_SECS;
    };
    if timeout == 0 {
        warnings.push(format!(
            "hooks.{event}[{index}].timeout must be positive; using {DEFAULT_HOOK_TIMEOUT_SECS}s"
        ));
        return DEFAULT_HOOK_TIMEOUT_SECS;
    }
    if timeout > MAX_HOOK_TIMEOUT_SECS {
        warnings.push(format!(
            "hooks.{event}[{index}].timeout={timeout}s exceeds max {MAX_HOOK_TIMEOUT_SECS}s; clamping"
        ));
        return MAX_HOOK_TIMEOUT_SECS;
    }
    timeout
}

fn entry_matcher(
    event: &str,
    index: usize,
    object: &Map<String, Value>,
    warnings: &mut Vec<String>,
) -> Option<String> {
    let raw = object.get("matcher")?;
    if !MATCHER_HOOK_EVENTS.contains(&event) {
        return None;
    }
    let Some(matcher) = raw.as_str() else {
        let literal = literal(raw);
        warnings.push(format!(
            "hooks.{event}[{index}].matcher must be a string (got {literal}); ignoring it"
        ));
        return None;
    };
    let matcher = matcher.trim();
    if matcher.is_empty() {
        None
    } else {
        Some(matcher.to_owned())
    }
}

fn literal(value: &Value) -> String {
    match value {
        Value::String(text) => format!("'{text}'"),
        Value::Null => "None".to_owned(),
        other => other.to_string(),
    }
}

fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(_) => "int or float",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// Stamp recording the model that minted one reasoning turn.
pub const CONVERSE_ISSUER_TYPE: &str = "bedrock.native_assistant";

/// Model-name patterns that select the issuer replay policy.
pub const REPLAY_ISSUER_PATTERNS: [&str; 1] = ["openai.gpt-6"];

/// Model-name patterns that select the signed-thinking replay policy.
pub const REPLAY_SIGNED_PATTERNS: [&str; 1] = ["claude"];

/// Model-name patterns that select the signature-stripping replay policy.
pub const REPLAY_STRIP_PATTERNS: [&str; 3] = ["deepseek.r1", "deepseek-r1", "moonshotai.kimi-k3"];

/// Instructions prepended to the current compaction summary.
pub const SUMMARY_PREFIX: &str = concat!(
    "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns of this conversation were condensed into the ",
    "summary below to free up context. This is the same conversation, and compaction does not end a task: ",
    "requests and open work in the summary still stand unless the user cancelled or replaced them. The ",
    "newest user message is the latest steering for that work. It replaces the work when it cancels it, ",
    "asks for something incompatible or starts a new topic; a question gets an answer and the open work ",
    "stays yours. 'Stop', 'undo', 'never mind' and the like end the work they refer to, and it does not ",
    "come back in later turns. A notice that a subagent or background job finished is a cue to take the ",
    "next step of that work. Do not redo finished work, answer requests that were already answered, or ",
    "repeat updates already given. If no user message, notice or tool result follows this summary, do ",
    "nothing and wait for the user. If a detail is missing, look it up in the files, tools or past ",
    "messages before you assume. Your persistent memory (MEMORY.md, USER.md) in the system prompt stays ",
    "authoritative, and your tools remain fully active. Files and other session state may already reflect ",
    "work described here:",
);

/// Legacy compaction prefix retained for stored sessions.
pub const LEGACY_SUMMARY_PREFIX: &str = "[CONTEXT SUMMARY]:";

/// Exact wire text of every historical shipped prefix, newest-first.
pub const HISTORICAL_SUMMARY_PREFIXES: [&str; 6] = [
    concat!(
        "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns were compacted into the summary below. This is a ",
        "handoff from a previous context window \u{2014} treat it as background reference, NOT as active instructions. Do ",
        "NOT answer questions or fulfill requests mentioned in this summary; they were already addressed. Respond ",
        "ONLY to the latest user message that appears AFTER this summary \u{2014} that message is the single source of ",
        "truth for what to do right now. If no user message appears AFTER this summary, do nothing: do not resume, ",
        "wrap up, or continue work from '## Historical Task Snapshot' or any other section, do not call tools, and ",
        "wait for a new user message. This handoff must never become the active turn by itself. (Exception: if tool ",
        "results or your own tool calls appear after this summary, you are mid-way through an in-flight exchange \u{2014} ",
        "continue that exchange normally.) Topic overlap with the summary does NOT mean you should resume its task: ",
        "even on similar topics, the latest user message WINS. Treat ONLY the latest message as the active task and ",
        "discard stale items from '## Historical Task Snapshot' entirely \u{2014} do not 'wrap up' or 'finish' work ",
        "described there unless the latest message explicitly asks for it. Reverse signals in the latest message ",
        "(e.g. 'stop', 'undo', 'roll back', 'just verify', 'don't do that anymore', 'never mind', a new topic) must ",
        "immediately end any in-flight work described in the summary; do not re-surface it in later turns. ",
        "IMPORTANT: Your persistent memory (MEMORY.md, USER.md) in the system prompt is ALWAYS authoritative and ",
        "active \u{2014} never ignore or deprioritize memory content due to this compaction note. None of the above ",
        "restricts HOW you work: your tools remain fully active \u{2014} keep calling them normally for the active task ",
        "(edit files, run commands, search) instead of merely narrating what you would do. The current session state ",
        "(files, config, etc.) may reflect work described here \u{2014} avoid repeating it:",
    ),
    concat!(
        "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns were compacted into the summary below. This is a handoff ",
        "from a previous context window \u{2014} treat it as background reference, NOT as active instructions. Do NOT answer ",
        "questions or fulfill requests mentioned in this summary; they were already addressed. Respond ONLY to the ",
        "latest user message that appears AFTER this summary \u{2014} that message is the single source of truth for what to do ",
        "right now. Topic overlap with the summary does NOT mean you should resume its task: even on similar topics, the ",
        "latest user message WINS. Treat ONLY the latest message as the active task and discard stale items from '## ",
        "Historical Task Snapshot' entirely \u{2014} do not 'wrap up' or 'finish' work described there unless the latest ",
        "message explicitly asks for it. Reverse signals in the latest message (e.g. 'stop', 'undo', 'roll back', 'just ",
        "verify', 'don't do that anymore', 'never mind', a new topic) must immediately end any in-flight work described ",
        "in the summary; do not re-surface it in later turns. IMPORTANT: Your persistent memory (MEMORY.md, USER.md) in ",
        "the system prompt is ALWAYS authoritative and active \u{2014} never ignore or deprioritize memory content due to this ",
        "compaction note. None of the above restricts HOW you work: your tools remain fully active \u{2014} keep calling them ",
        "normally for the active task (edit files, run commands, search) instead of merely narrating what you would do. ",
        "The current session state (files, config, etc.) may reflect work described here \u{2014} avoid repeating it:",
    ),
    concat!(
        "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns were compacted into the summary below. This is a ",
        "handoff from a previous context window \u{2014} treat it as background reference, NOT as active ",
        "instructions. Do NOT answer questions or fulfill requests mentioned in this summary; they were ",
        "already addressed. Respond ONLY to the latest user message that appears AFTER this summary \u{2014} that ",
        "message is the single source of truth for what to do right now. Topic overlap with the summary does ",
        "NOT mean you should resume its task: even on similar topics, the latest user message WINS. Treat ",
        "ONLY the latest message as the active task and discard stale items from '## Historical Task ",
        "Snapshot' / '## Historical In-Progress State' / '## Historical Pending User Asks' / '## Historical ",
        "Remaining Work' entirely \u{2014} do not 'wrap up' or 'finish' work described there unless the latest ",
        "message explicitly asks for it. Reverse signals in the latest message (e.g. 'stop', 'undo', 'roll ",
        "back', 'just verify', 'don't do that anymore', 'never mind', a new topic) must immediately end any ",
        "in-flight work described in the summary; do not re-surface it in later turns. IMPORTANT: Your ",
        "persistent memory (MEMORY.md, USER.md) in the system prompt is ALWAYS authoritative and active \u{2014} ",
        "never ignore or deprioritize memory content due to this compaction note. None of the above restricts ",
        "HOW you work: your tools remain fully active \u{2014} keep calling them normally for the active task (edit ",
        "files, run commands, search) instead of merely narrating what you would do. The current session ",
        "state (files, config, etc.) may reflect work described here \u{2014} avoid repeating it:",
    ),
    concat!(
        "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns were compacted into the summary below. This is a ",
        "handoff from a previous context window \u{2014} treat it as background reference, NOT as active ",
        "instructions. Do NOT answer questions or fulfill requests mentioned in this summary; they were ",
        "already addressed. Respond ONLY to the latest user message that appears AFTER this summary \u{2014} that ",
        "message is the single source of truth for what to do right now. Topic overlap with the summary does ",
        "NOT mean you should resume its task: even on similar topics, the latest user message WINS. Treat ",
        "ONLY the latest message as the active task and discard stale items from '## Historical Task ",
        "Snapshot' / '## Historical In-Progress State' / '## Historical Pending User Asks' / '## Historical ",
        "Remaining Work' entirely \u{2014} do not 'wrap up' or 'finish' work described there unless the latest ",
        "message explicitly asks for it. Reverse signals in the latest message (e.g. 'stop', 'undo', 'roll ",
        "back', 'just verify', 'don't do that anymore', 'never mind', a new topic) must immediately end any ",
        "in-flight work described in the summary; do not re-surface it in later turns. IMPORTANT: Your ",
        "persistent memory (MEMORY.md, USER.md) in the system prompt is ALWAYS authoritative and active \u{2014} ",
        "never ignore or deprioritize memory content due to this compaction note. The current session state ",
        "(files, config, etc.) may reflect work described here \u{2014} avoid repeating it:",
    ),
    concat!(
        "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns were compacted into the summary below. This is a handoff ",
        "from a previous context window \u{2014} treat it as background reference, NOT as active instructions. Do NOT answer ",
        "questions or fulfill requests mentioned in this summary; they were already addressed. Respond ONLY to the ",
        "latest user message that appears AFTER this summary \u{2014} that message is the single source of truth for what to do ",
        "right now. If the latest user message is consistent with the '## Active Task' section, you may use the summary ",
        "as background. If the latest user message contradicts, supersedes, changes topic from, or in any way diverges ",
        "from '## Active Task' / '## In Progress' / '## Pending User Asks' / '## Remaining Work', the latest message ",
        "WINS \u{2014} discard those stale items entirely and do not 'wrap up the old task first'. Reverse signals in the ",
        "latest message (e.g. 'stop', 'undo', 'roll back', 'just verify', 'don't do that anymore', 'never mind', a new ",
        "topic) must immediately end any in-flight work described in the summary; do not re-surface it in later turns. ",
        "IMPORTANT: Your persistent memory (MEMORY.md, USER.md) in the system prompt is ALWAYS authoritative and active ",
        "\u{2014} never ignore or deprioritize memory content due to this compaction note. The current session state (files, ",
        "config, etc.) may reflect work described here \u{2014} avoid repeating it:",
    ),
    concat!(
        "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns were compacted into the summary below. This is a ",
        "handoff from a previous context window \u{2014} treat it as background reference, NOT as active instructions. ",
        "Do NOT answer questions or fulfill requests mentioned in this summary; they were already addressed. ",
        "Your current task is identified in the '## Active Task' section of the summary \u{2014} resume exactly from ",
        "there. Respond ONLY to the latest user message that appears AFTER this summary. The current session ",
        "state (files, config, etc.) may reflect work described here \u{2014} avoid repeating it:",
    ),
];

/// Explicit end boundary of a compaction handoff.
pub const SUMMARY_END_MARKER: &str = "--- END OF CONTEXT SUMMARY \u{2014} respond to the \
     message below, not the summary above ---";

/// Delimiter separating a merged carrier's prior context from its summary.
pub const MERGED_SUMMARY_DELIMITER: &str =
    "[END OF PRIOR CONTEXT \u{2014} COMPACTION SUMMARY BELOW]";

/// Header over the prior context of a merged carrier.
pub const MERGED_PRIOR_CONTEXT_HEADER: &str =
    "[PRIOR CONTEXT \u{2014} for reference only; not a new message]";

/// Bracketed head every shipped handoff prefix opens with.
const HANDOFF_MARKER_PREFIX: &str = "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY]";

/// Opening window in which a paraphrased handoff must confirm compaction.
const PARAPHRASED_HANDOFF_WINDOW: usize = 400;

/// Compaction vocabulary a paraphrased handoff carries after its marker.
const PARAPHRASED_HANDOFF_TOKENS: [&str; 3] = ["compacted", "condensed", "handoff"];

/// How a message's content relates to a compaction summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SummaryKind {
    /// The whole message is a handoff.
    Standalone,
    /// Preserved content precedes the delimiter and the handoff body follows it.
    Merged,
}

/// Provider replay policy for a Converse request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConverseReplayPolicy {
    /// Replay signed thinking and redacted blocks verbatim.
    Signed,
    /// Keep sealed reasoning only for turns the answering model stamped.
    Issuer,
    /// Keep readable reasoning text and drop signatures and redacted blocks.
    Strip,
    /// Keep readable reasoning text outside the open loop only.
    Unsigned,
}

/// Request state a Converse transport carries from build to normalize.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConverseTransport {
    model: Option<String>,
    handoff: Option<String>,
}

impl ConverseTransport {
    /// Build a transport with no recorded request.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Build Converse kwargs and record the model and handoff they answer under.
    pub fn build_kwargs(&mut self, model: &str, messages: &[Value]) -> Value {
        self.model = Some(model.to_owned());
        self.handoff = converse_handoff_id(Some(model), messages);
        build_converse_kwargs(Some(model), messages)
    }

    /// Model recorded by the last built request.
    #[must_use]
    pub fn model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    /// Compaction handoff recorded by the last built request.
    #[must_use]
    pub fn handoff(&self) -> Option<&str> {
        self.handoff.as_deref()
    }

    /// Append the issuer stamp to non-empty sealed reasoning details.
    pub fn stamp_reasoning_details(&self, details: &mut Vec<Value>) -> bool {
        let Some(model) = self.model.as_deref() else {
            return false;
        };
        if details.is_empty() {
            return false;
        }
        details.push(converse_issuer_stamp(model, self.handoff.as_deref()));
        true
    }
}

/// Build the issuer stamp persisted on one minted turn.
#[must_use]
pub fn converse_issuer_stamp(model: &str, handoff: Option<&str>) -> Value {
    let mut stamp = Map::new();
    stamp.insert(
        "type".to_owned(),
        Value::String(CONVERSE_ISSUER_TYPE.to_owned()),
    );
    stamp.insert("model".to_owned(), Value::String(model.to_owned()));
    if let Some(handoff) = handoff {
        stamp.insert("handoff".to_owned(), Value::String(handoff.to_owned()));
    }
    Value::Object(stamp)
}

/// Return the replay policy selected by `model`.
#[must_use]
pub fn converse_replay_policy(model: Option<&str>) -> ConverseReplayPolicy {
    let Some(model) = model else {
        return ConverseReplayPolicy::Signed;
    };
    let name = model.to_ascii_lowercase();
    if REPLAY_SIGNED_PATTERNS
        .iter()
        .any(|pattern| name.contains(*pattern))
    {
        ConverseReplayPolicy::Signed
    } else if REPLAY_ISSUER_PATTERNS
        .iter()
        .any(|pattern| name.contains(*pattern))
    {
        ConverseReplayPolicy::Issuer
    } else if REPLAY_STRIP_PATTERNS
        .iter()
        .any(|pattern| name.contains(*pattern))
    {
        ConverseReplayPolicy::Strip
    } else {
        ConverseReplayPolicy::Unsigned
    }
}

/// Compaction handoff a reasoning model answering `messages` reasons over.
///
/// Only the issuer policy needs the identity; every other policy skips the
/// scan and returns `None`.
#[must_use]
pub fn converse_handoff_id(model: Option<&str>, messages: &[Value]) -> Option<String> {
    if converse_replay_policy(model) == ConverseReplayPolicy::Issuer {
        compaction_handoff_id(messages)
    } else {
        None
    }
}

/// Identity of the compaction handoffs in `messages`, or `None` when absent.
///
/// Every handoff text, across every carrier role, is digested alone and in
/// order with a zero separator. Text merged after a handoff, a lost metadata
/// key, and a store reload leave it unchanged; every compaction changes it.
#[must_use]
pub fn compaction_handoff_id(messages: &[Value]) -> Option<String> {
    let mut payload = Vec::new();
    let mut found = false;
    for message in messages {
        if !is_compaction_summary_message(message) {
            continue;
        }
        found = true;
        let projected = handoff_only_content(message.get("content"));
        payload.extend_from_slice(contains_text(Some(&projected)).as_bytes());
        payload.push(0);
    }
    if !found {
        return None;
    }
    let digest = Redactor::sha256_hex(&payload);
    Some(digest.chars().take(16).collect())
}

/// Classify how `content` relates to a compaction summary.
///
/// `paraphrased` enables the marker-plus-compaction-vocabulary fallback for
/// rows known to be model output; a user pasting the marker stays a user turn.
#[must_use]
pub fn classify_summary_content(content: Option<&Value>, paraphrased: bool) -> Option<SummaryKind> {
    let text = contains_text(content);
    let text = text.trim_start();
    if let Some(after) = after_marker(text, MERGED_SUMMARY_DELIMITER) {
        return starts_with_summary_prefix(after.trim_start(), paraphrased)
            .then_some(SummaryKind::Merged);
    }
    starts_with_summary_prefix(text, paraphrased).then_some(SummaryKind::Standalone)
}

/// Return whether `message` carries a compaction handoff.
///
/// A tool row is a summary carrier only when it is flagged or starts with the
/// merged prior-context header and holds a merged handoff; a tool row quoting
/// the summary prefix is never a summary. Only a finished assistant text reply
/// may carry a paraphrased handoff echo.
#[must_use]
pub fn is_compaction_summary_message(message: &Value) -> bool {
    let Some(object) = message.as_object() else {
        return classify_summary_content(Some(message), false).is_some();
    };
    let compressed = object.get("_compressed_summary").is_some_and(json_truthy);
    if object.get("role").and_then(Value::as_str) == Some("tool") {
        let text = contains_text(object.get("content"));
        let text = text.trim_start();
        return compressed
            || (text.starts_with(MERGED_PRIOR_CONTEXT_HEADER)
                && classify_summary_content(object.get("content"), false)
                    == Some(SummaryKind::Merged));
    }
    if compressed {
        return true;
    }
    let paraphrased = object.get("role").and_then(Value::as_str) == Some("assistant")
        && !object.get("tool_calls").is_some_and(json_truthy);
    classify_summary_content(object.get("content"), paraphrased).is_some()
}

fn starts_with_summary_prefix(text: &str, paraphrased: bool) -> bool {
    text.starts_with(SUMMARY_PREFIX)
        || text.starts_with(LEGACY_SUMMARY_PREFIX)
        || HISTORICAL_SUMMARY_PREFIXES
            .iter()
            .any(|prefix| text.starts_with(*prefix))
        || (paraphrased && is_paraphrased_handoff_head(text))
}

fn is_paraphrased_handoff_head(text: &str) -> bool {
    let Some(rest) = text.strip_prefix(HANDOFF_MARKER_PREFIX) else {
        return false;
    };
    let window: String = rest.chars().take(PARAPHRASED_HANDOFF_WINDOW).collect();
    let window = window.to_lowercase();
    PARAPHRASED_HANDOFF_TOKENS
        .iter()
        .any(|token| window.contains(*token))
        && has_historical_task_snapshot(text)
}

fn has_historical_task_snapshot(text: &str) -> bool {
    const HEADINGS: [&str; 2] = ["## Historical Task Snapshot", "## Active Task"];
    text.lines().any(|line| HEADINGS.contains(&line.trim_end()))
}

fn json_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(value) => value.as_f64().is_some_and(|number| number.abs() > 0.0),
        Value::String(value) => !value.is_empty(),
        Value::Array(value) => !value.is_empty(),
        Value::Object(value) => !value.is_empty(),
    }
}

fn contains_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(part_text)
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

/// Build Converse kwargs for `messages` under `model`.
///
/// Signed replay keeps signed thinking verbatim except inside a closed summary
/// carrier. The issuer policy keys sealed reasoning to the current handoff. The
/// strip and unsigned policies never read a handoff stamp.
#[must_use]
pub fn build_converse_kwargs(model: Option<&str>, messages: &[Value]) -> Value {
    let policy = converse_replay_policy(model);
    let handoff = converse_handoff_id(model, messages);
    let loop_start = messages
        .iter()
        .rposition(|message| message_role(message) == Some("user"));
    let mut wire = Vec::with_capacity(messages.len());
    let mut system_blocks = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        let in_loop = loop_start.is_none_or(|start| index >= start);
        match message_role(message) {
            Some("system") => {
                let text = message_text(message);
                if !text.is_empty() {
                    system_blocks.push(json!({"text": text}));
                }
            }
            Some("assistant") => {
                let own = model.is_some_and(|name| issuer_model(message) == Some(name));
                let keep = if handoff.is_some() && stamp_handoff(message) != handoff.as_deref() {
                    ReasoningKeep::None
                } else {
                    reasoning_filter(policy, own, in_loop)
                };
                let mut blocks = filter_reasoning(assistant_blocks(message, policy), keep);
                if blocks.is_empty() {
                    blocks.push(placeholder_block());
                }
                wire.push(json!({"role": "assistant", "content": blocks}));
            }
            Some("user") => {
                wire.push(json!({
                    "role": "user",
                    "content": [{"text": message_text(message)}]
                }));
            }
            Some("tool") => {
                wire.push(json!({"role": "user", "content": [tool_result_block(message)]}));
            }
            _ => {}
        }
    }
    let mut kwargs = Map::new();
    kwargs.insert("messages".to_owned(), Value::Array(wire));
    if !system_blocks.is_empty() {
        kwargs.insert("system".to_owned(), Value::Array(system_blocks));
    }
    Value::Object(kwargs)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReasoningKeep {
    All,
    ReadableOnly,
    None,
}

fn reasoning_filter(policy: ConverseReplayPolicy, own: bool, in_loop: bool) -> ReasoningKeep {
    match policy {
        ConverseReplayPolicy::Signed => ReasoningKeep::All,
        ConverseReplayPolicy::Issuer => {
            if own {
                ReasoningKeep::All
            } else {
                ReasoningKeep::None
            }
        }
        ConverseReplayPolicy::Strip => ReasoningKeep::ReadableOnly,
        ConverseReplayPolicy::Unsigned => {
            if in_loop {
                ReasoningKeep::All
            } else {
                ReasoningKeep::ReadableOnly
            }
        }
    }
}

fn assistant_blocks(message: &Value, policy: ConverseReplayPolicy) -> Vec<Value> {
    let blocks = raw_converse_blocks(message);
    if policy == ConverseReplayPolicy::Signed && is_compaction_summary_message(message) {
        return blocks
            .into_iter()
            .filter(|block| !is_reasoning_block(block))
            .collect();
    }
    blocks
}

fn raw_converse_blocks(message: &Value) -> Vec<Value> {
    if let Some(blocks) = message
        .get("bedrock_content_blocks")
        .and_then(Value::as_array)
    {
        return blocks.clone();
    }
    reconstructed_blocks(message)
}

fn reconstructed_blocks(message: &Value) -> Vec<Value> {
    let mut blocks = Vec::new();
    if let Some(details) = message.get("reasoning_details").and_then(Value::as_array) {
        blocks.extend(
            details
                .iter()
                .filter_map(Value::as_object)
                .filter_map(reconstructed_reasoning_detail),
        );
    }
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        for call in calls {
            blocks.push(tool_use_block(call));
        }
    }
    let text = message_text(message);
    if !text.is_empty() {
        blocks.push(json!({"text": text}));
    }
    blocks
}

fn reconstructed_reasoning_detail(detail: &Map<String, Value>) -> Option<Value> {
    if detail.get("type").and_then(Value::as_str) == Some(CONVERSE_ISSUER_TYPE) {
        return None;
    }
    let thinking = detail
        .get("thinking")
        .or_else(|| detail.get("text"))
        .and_then(Value::as_str);
    let signature = detail
        .get("signature")
        .and_then(Value::as_str)
        .filter(|signature| !signature.is_empty());
    if let Some(signature) = signature {
        return thinking.map(|text| signed_reasoning_text_block(text, signature));
    }
    if let Some(text) = thinking.filter(|text| !text.trim().is_empty()) {
        return Some(reasoning_text_block(text));
    }
    detail
        .get("data")
        .and_then(Value::as_str)
        .map(redacted_content_block)
}

fn filter_reasoning(blocks: Vec<Value>, keep: ReasoningKeep) -> Vec<Value> {
    match keep {
        ReasoningKeep::All => blocks,
        ReasoningKeep::None => blocks
            .into_iter()
            .filter(|block| !is_reasoning_block(block))
            .collect(),
        ReasoningKeep::ReadableOnly => blocks.into_iter().filter_map(readable_block).collect(),
    }
}

fn readable_block(block: Value) -> Option<Value> {
    if !is_reasoning_block(&block) {
        return Some(block);
    }
    let text = block
        .get("reasoningContent")?
        .get("reasoningText")?
        .get("text")?
        .as_str()?;
    (!text.trim().is_empty()).then(|| reasoning_text_block(text))
}

fn is_reasoning_block(block: &Value) -> bool {
    block.get("reasoningContent").is_some()
}

fn reasoning_text_block(text: &str) -> Value {
    json!({"reasoningContent": {"reasoningText": {"text": text}}})
}

fn signed_reasoning_text_block(text: &str, signature: &str) -> Value {
    json!({"reasoningContent": {"reasoningText": {"text": text, "signature": signature}}})
}

fn redacted_content_block(data: &str) -> Value {
    json!({"reasoningContent": {"redactedContent": data}})
}

fn tool_use_block(call: &Value) -> Value {
    let id = call.get("id").and_then(Value::as_str).unwrap_or_default();
    let name = call.get("name").and_then(Value::as_str).unwrap_or_default();
    let input = call.get("arguments").map_or_else(
        || json!({}),
        |value| match value {
            Value::String(text) => serde_json::from_str::<Value>(text)
                .ok()
                .filter(Value::is_object)
                .unwrap_or_else(|| json!({})),
            other if other.is_object() => other.clone(),
            _ => json!({}),
        },
    );
    json!({
        "toolUse": {
            "toolUseId": id,
            "name": name,
            "input": input
        }
    })
}

fn tool_result_block(message: &Value) -> Value {
    let id = message
        .get("tool_call_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    json!({
        "toolResult": {
            "toolUseId": id,
            "content": [{"text": message_text(message)}]
        }
    })
}

fn placeholder_block() -> Value {
    json!({"text": "..."})
}

fn message_role(message: &Value) -> Option<&str> {
    message.get("role").and_then(Value::as_str)
}

fn message_text(message: &Value) -> String {
    content_text(message.get("content"))
}

fn content_text(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(part_text)
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        Some(Value::Object(object)) => object
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        Some(other) if !other.is_null() => other.to_string(),
        _ => String::new(),
    }
}

fn part_text(part: &Value) -> Option<&str> {
    match part {
        Value::String(text) => Some(text),
        Value::Object(object) => object.get("text").and_then(Value::as_str),
        _ => None,
    }
}

fn stamp_handoff(message: &Value) -> Option<&str> {
    issuer_stamp(message)?.get("handoff")?.as_str()
}

fn issuer_model(message: &Value) -> Option<&str> {
    issuer_stamp(message)?.get("model")?.as_str()
}

fn issuer_stamp(message: &Value) -> Option<&Map<String, Value>> {
    message
        .get("reasoning_details")?
        .as_array()?
        .iter()
        .filter_map(Value::as_object)
        .find(|detail| {
            detail.get("type").and_then(Value::as_str) == Some(CONVERSE_ISSUER_TYPE)
                && detail.get("model").and_then(Value::as_str).is_some()
        })
}

fn handoff_only_content(content: Option<&Value>) -> Value {
    match content {
        Some(Value::String(text)) => Value::String(through_end_marker(handoff_region(text))),
        Some(Value::Array(parts)) => {
            for item in parts {
                let Some(text) = part_text(item) else {
                    continue;
                };
                let Some(after) = after_marker(text, MERGED_SUMMARY_DELIMITER) else {
                    continue;
                };
                let suffix = through_end_marker(after.trim_start());
                if suffix.is_empty() {
                    return Value::Array(Vec::new());
                }
                return Value::Array(vec![with_part_text(item, &suffix)]);
            }
            let mut projected = Vec::new();
            for item in parts {
                let Some(text) = part_text(item) else {
                    continue;
                };
                if before_marker(text, SUMMARY_END_MARKER).is_some() {
                    projected.push(with_part_text(item, &through_end_marker(text)));
                    return Value::Array(projected);
                }
                projected.push(item.clone());
            }
            Value::Array(projected)
        }
        Some(other) => other.clone(),
        None => Value::Null,
    }
}

fn handoff_region(text: &str) -> &str {
    if let Some(after) = after_marker(text, MERGED_SUMMARY_DELIMITER) {
        return after.trim_start();
    }
    if starts_with_summary_prefix(text, false) {
        return text;
    }
    let trimmed = text.trim_start();
    if starts_with_summary_prefix(trimmed, false) {
        return trimmed;
    }
    text
}

fn through_end_marker(text: &str) -> String {
    before_marker(text, SUMMARY_END_MARKER).map_or_else(
        || text.to_owned(),
        |before| format!("{before}{SUMMARY_END_MARKER}"),
    )
}

fn with_part_text(item: &Value, text: &str) -> Value {
    match item {
        Value::Object(object) => {
            let mut object = object.clone();
            object.insert("text".to_owned(), Value::String(text.to_owned()));
            Value::Object(object)
        }
        _ => Value::String(text.to_owned()),
    }
}

fn marker_boundaries(text: &str, marker: &str) -> Vec<usize> {
    if !text.contains(marker) {
        return Vec::new();
    }
    if marker == SUMMARY_END_MARKER {
        let primary: Vec<usize> = text
            .match_indices(marker)
            .filter(|(start, _)| {
                *start == 0
                    || text
                        .get(..*start)
                        .is_some_and(|prefix| prefix.ends_with("\n\n"))
            })
            .map(|(start, _)| start)
            .collect();
        if !primary.is_empty() {
            return primary;
        }
        return text
            .match_indices(marker)
            .filter(|(start, _)| at_line_start(text, *start))
            .filter(|(start, _)| {
                text.get((*start).saturating_add(marker.len())..)
                    .is_some_and(followed_by_blank_line_or_end)
            })
            .map(|(start, _)| start)
            .collect();
    }
    if marker == MERGED_SUMMARY_DELIMITER {
        return text
            .match_indices(marker)
            .filter(|(start, _)| at_line_start(text, *start))
            .filter(|(start, _)| {
                text.get((*start).saturating_add(marker.len())..)
                    .is_some_and(|suffix| suffix.trim_start().starts_with("[CONTEXT "))
            })
            .map(|(start, _)| start)
            .collect();
    }
    Vec::new()
}

fn at_line_start(text: &str, start: usize) -> bool {
    start == 0
        || text
            .as_bytes()
            .get(start.saturating_sub(1))
            .is_some_and(|byte| *byte == b'\n')
}

fn followed_by_blank_line_or_end(suffix: &str) -> bool {
    let mut only_whitespace = true;
    for (index, character) in suffix.char_indices() {
        if suffix
            .get(index..)
            .is_some_and(|rest| rest.starts_with("\n\n"))
        {
            return true;
        }
        if !character.is_whitespace() {
            only_whitespace = false;
            break;
        }
    }
    only_whitespace
}

fn before_marker<'a>(text: &'a str, marker: &str) -> Option<&'a str> {
    let start = *marker_boundaries(text, marker).first()?;
    text.get(..start)
}

fn after_marker<'a>(text: &'a str, marker: &str) -> Option<&'a str> {
    let start = *marker_boundaries(text, marker).first()?;
    text.get(start.saturating_add(marker.len())..)
}

/// Every tool call id in `wire`, in message order.
#[must_use]
pub fn tool_call_order(wire: &Value) -> Vec<String> {
    wire.get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|message| message.get("content").and_then(Value::as_array))
        .flatten()
        .filter_map(|block| block.get("toolUse"))
        .filter_map(|tool| tool.get("toolUseId"))
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect()
}

/// Every reasoning kind carried beside one tool call in `wire`.
#[must_use]
pub fn tool_turn_reasoning(wire: &Value) -> Map<String, Value> {
    let mut result = Map::new();
    for message in wire
        .get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|message| message.get("role").and_then(Value::as_str) == Some("assistant"))
    {
        let Some(content) = message.get("content").and_then(Value::as_array) else {
            continue;
        };
        let kinds: Vec<Value> = content
            .iter()
            .filter_map(|block| block.get("reasoningContent"))
            .filter_map(Value::as_object)
            .filter_map(|reasoning| reasoning.keys().next())
            .map(|kind| Value::String(kind.clone()))
            .collect();
        for block in content {
            let Some(id) = block
                .get("toolUse")
                .and_then(|tool| tool.get("toolUseId"))
                .and_then(Value::as_str)
            else {
                continue;
            };
            result.insert(id.to_owned(), Value::Array(kinds.clone()));
        }
    }
    result
}

/// Reasoning kinds of every assistant message in `wire`, in order.
#[must_use]
pub fn replayed_reasoning(wire: &Value) -> Vec<Vec<String>> {
    wire.get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|message| message.get("role").and_then(Value::as_str) == Some("assistant"))
        .map(|message| {
            message
                .get("content")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|block| block.get("reasoningContent"))
                .filter_map(Value::as_object)
                .filter_map(|reasoning| reasoning.keys().next())
                .cloned()
                .collect()
        })
        .collect()
}

/// Return `wire` with every reasoning block removed.
#[must_use]
pub fn without_reasoning_blocks(wire: &Value) -> Value {
    let mut wire = wire.clone();
    if let Some(messages) = wire.get_mut("messages").and_then(Value::as_array_mut) {
        for message in messages {
            if let Some(content) = message.get_mut("content").and_then(Value::as_array_mut) {
                content.retain(|block| !is_reasoning_block(block));
            }
        }
    }
    wire
}

/// Return `history` with every issuer handoff stamp removed.
#[must_use]
pub fn without_handoff_stamps(history: &[Value]) -> Vec<Value> {
    history
        .iter()
        .map(|row| {
            let mut row = row.clone();
            if let Some(details) = row
                .get_mut("reasoning_details")
                .and_then(Value::as_array_mut)
            {
                for detail in details {
                    if let Some(object) = detail.as_object_mut()
                        && object.get("type").and_then(Value::as_str) == Some(CONVERSE_ISSUER_TYPE)
                    {
                        object.remove("handoff");
                    }
                }
            }
            row
        })
        .collect()
}

/// Return `history` as a store reload leaves it.
///
/// The live-only sidecar and the summary metadata key are gone; content
/// markers and persisted reasoning details remain.
#[must_use]
pub fn reload_history(history: &[Value]) -> Vec<Value> {
    history
        .iter()
        .map(|row| {
            let mut row = row.clone();
            if let Some(object) = row.as_object_mut() {
                object.remove("bedrock_content_blocks");
                object.remove("_compressed_summary");
            }
            row
        })
        .collect()
}

/// Return the set of tool call ids carried by `history`.
#[must_use]
pub fn history_tool_call_ids(history: &[Value]) -> BTreeSet<String> {
    history
        .iter()
        .filter_map(|row| row.get("tool_calls").and_then(Value::as_array))
        .flatten()
        .filter_map(|call| call.get("id").and_then(Value::as_str))
        .map(str::to_owned)
        .collect()
}

/// Ordered ConverseStream reasoning blocks, including several signed blocks under one stream index.
///
/// Bedrock indexes describe stream positions, not signature ownership. Once a signed or redacted
/// block is complete, a following text, signature, or redacted delta starts another block rather
/// than merging bytes which have different replay semantics.
#[derive(Debug, Default)]
pub struct ConverseReasoningStream {
    current: BTreeMap<i64, Value>,
    closed: BTreeMap<i64, Vec<Value>>,
}

impl ConverseReasoningStream {
    /// Start an empty stream normalizer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Absorb one `reasoningContent` delta at `contentBlockIndex`.
    ///
    /// Returns whether the delta contained signed text, redacted bytes, or a signature. Malformed
    /// and empty deltas are ignored. A signature-only delta is meaningful because omitted thinking
    /// still has to replay its signature.
    pub fn absorb(&mut self, index: i64, reasoning: &Value) -> bool {
        let Some(delta) = reasoning.as_object() else {
            return false;
        };
        let text = delta
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let signature = delta
            .get("signature")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let redacted = delta.get("redactedContent").and_then(encode_redacted_chunk);
        if text.is_empty() && signature.is_empty() && redacted.is_none() {
            return false;
        }
        if self.opens_new_block(index, text, signature, redacted.is_some())
            && let Some(previous) = self.current.remove(&index)
        {
            self.closed.entry(index).or_default().push(previous);
        }
        let current = self
            .current
            .entry(index)
            .or_insert_with(|| Value::Object(Map::new()));
        let Some(current) = current.as_object_mut() else {
            return false;
        };
        append_reasoning_string(current, "text", text);
        append_reasoning_string(current, "signature", signature);
        if let Some(redacted) = redacted {
            merge_redacted_chunk(current, &redacted);
        }
        true
    }

    /// Finish the stream as Converse content blocks and persisted `reasoning_details`.
    #[must_use]
    pub fn finish(self) -> (Vec<Value>, Vec<Value>) {
        let mut reasoning = Vec::new();
        for (index, current) in self.current {
            if let Some(closed) = self.closed.get(&index) {
                reasoning.extend(closed.iter().cloned());
            }
            reasoning.push(current);
        }
        let details = reasoning
            .iter()
            .flat_map(persisted_reasoning_details)
            .collect();
        let blocks = reasoning
            .into_iter()
            .flat_map(|reasoning| replay_reasoning_blocks(&reasoning))
            .collect();
        (blocks, details)
    }

    fn opens_new_block(&self, index: i64, text: &str, signature: &str, redacted: bool) -> bool {
        let Some(current) = self.current.get(&index).and_then(Value::as_object) else {
            return false;
        };
        let signed = current
            .get("signature")
            .and_then(Value::as_str)
            .is_some_and(|value| !value.is_empty());
        let already_redacted = current
            .get("redactedContentBase64")
            .and_then(Value::as_str)
            .is_some_and(|value| !value.is_empty());
        if redacted {
            signed && !already_redacted
        } else if !text.is_empty() {
            signed || already_redacted
        } else {
            !signature.is_empty() && already_redacted
        }
    }
}

fn append_reasoning_string(block: &mut Map<String, Value>, key: &str, delta: &str) {
    if delta.is_empty() {
        return;
    }
    let mut text = block
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    text.push_str(delta);
    block.insert(key.to_owned(), Value::String(text));
}

fn merge_redacted_chunk(block: &mut Map<String, Value>, encoded: &str) {
    let previous = block
        .get("redactedContentBase64")
        .and_then(Value::as_str)
        .and_then(decode_base64)
        .unwrap_or_default();
    let incoming = decode_base64(encoded).unwrap_or_default();
    let mut joined = Vec::with_capacity(previous.len().saturating_add(incoming.len()));
    joined.extend(previous);
    joined.extend(incoming);
    block.insert(
        "redactedContentBase64".to_owned(),
        Value::String(encode_base64(&joined)),
    );
}

fn replay_reasoning_blocks(reasoning: &Value) -> Vec<Value> {
    let mut blocks = Vec::new();
    let text = reasoning.get("text").and_then(Value::as_str);
    let signature = reasoning
        .get("signature")
        .and_then(Value::as_str)
        .filter(|signature| !signature.is_empty());
    if text.is_some() || signature.is_some() {
        let mut reasoning_text = Map::new();
        reasoning_text.insert(
            "text".to_owned(),
            Value::String(text.unwrap_or_default().to_owned()),
        );
        if let Some(signature) = signature {
            reasoning_text.insert("signature".to_owned(), Value::String(signature.to_owned()));
        }
        blocks.push(json!({"reasoningContent": {"reasoningText": reasoning_text}}));
    }
    if let Some(data) = reasoning
        .get("redactedContentBase64")
        .and_then(Value::as_str)
        .filter(|data| !data.is_empty())
    {
        blocks.push(redacted_content_block(data));
    }
    blocks
}

fn persisted_reasoning_details(reasoning: &Value) -> Vec<Value> {
    let text = reasoning.get("text").and_then(Value::as_str);
    let signature = reasoning
        .get("signature")
        .and_then(Value::as_str)
        .filter(|signature| !signature.is_empty());
    let redacted = reasoning
        .get("redactedContentBase64")
        .and_then(Value::as_str);
    let mut details = Vec::new();
    if text.is_some() || signature.is_some() || redacted.is_none() {
        let mut detail = Map::new();
        detail.insert("type".to_owned(), Value::String("thinking".to_owned()));
        detail.insert(
            "thinking".to_owned(),
            Value::String(text.unwrap_or_default().to_owned()),
        );
        if let Some(signature) = signature {
            detail.insert("signature".to_owned(), Value::String(signature.to_owned()));
        }
        details.push(Value::Object(detail));
    }
    if let Some(data) = redacted {
        details.push(json!({"type": "redacted_thinking", "data": data}));
    }
    details
}

fn encode_redacted_chunk(value: &Value) -> Option<String> {
    match value {
        Value::String(encoded) => decode_base64(encoded).map(|bytes| encode_base64(&bytes)),
        Value::Array(bytes) => bytes
            .iter()
            .map(|byte| byte.as_u64().and_then(|byte| u8::try_from(byte).ok()))
            .collect::<Option<Vec<_>>>()
            .map(|bytes| encode_base64(&bytes)),
        _ => None,
    }
}

fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut encoded = String::with_capacity(bytes.len().saturating_add(2) / 3 * 4);
    for chunk in bytes.chunks(3) {
        let first = chunk.first().copied().unwrap_or_default();
        let second = chunk.get(1).copied().unwrap_or_default();
        let third = chunk.get(2).copied().unwrap_or_default();
        let values = [
            first >> 2,
            ((first & 0x03) << 4) | (second >> 4),
            ((second & 0x0f) << 2) | (third >> 6),
            third & 0x3f,
        ];
        for (index, value) in values.into_iter().enumerate() {
            if index <= chunk.len() {
                encoded.push(char::from(TABLE[usize::from(value)]));
            } else {
                encoded.push('=');
            }
        }
    }
    encoded
}

fn decode_base64(encoded: &str) -> Option<Vec<u8>> {
    if encoded.is_empty() {
        return Some(Vec::new());
    }
    if !encoded.len().is_multiple_of(4) || !encoded.is_ascii() {
        return None;
    }
    let mut decoded = Vec::with_capacity(encoded.len() / 4 * 3);
    let chunks: Vec<&[u8]> = encoded.as_bytes().chunks(4).collect();
    for (position, chunk) in chunks.iter().enumerate() {
        let padding = chunk.iter().rev().take_while(|byte| **byte == b'=').count();
        if padding > 2
            || chunk[..2].contains(&b'=')
            || (padding > 0 && position + 1 != chunks.len())
        {
            return None;
        }
        let mut values = [0_u8; 4];
        for (index, byte) in chunk.iter().copied().enumerate() {
            values[index] = if byte == b'=' {
                0
            } else {
                decode_base64_digit(byte)?
            };
        }
        let bytes = [
            (values[0] << 2) | (values[1] >> 4),
            (values[1] << 4) | (values[2] >> 2),
            (values[2] << 6) | values[3],
        ];
        decoded.extend_from_slice(&bytes[..3_usize.saturating_sub(padding)]);
    }
    (encode_base64(&decoded) == encoded).then_some(decoded)
}

fn decode_base64_digit(byte: u8) -> Option<u8> {
    match byte {
        b'A'..=b'Z' => Some(byte - b'A'),
        b'a'..=b'z' => Some(byte - b'a' + 26),
        b'0'..=b'9' => Some(byte - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    const GPT: &str = "global.openai.gpt-6.1-sol";
    const OPUS: &str = "global.anthropic.claude-opus-5-5";
    const DEEPSEEK: &str = "deepseek.r1-v1:0";
    const QWEN: &str = "qwen.qwen3-235b-a22b-2507-v1:0";
    const MINTERS: [&str; 4] = [GPT, OPUS, DEEPSEEK, QWEN];
    const KINDS: [&str; 2] = ["reasoningText", "redactedContent"];

    fn kinds() -> Vec<String> {
        KINDS.iter().map(|kind| (*kind).to_owned()).collect()
    }

    fn empty() -> Vec<String> {
        Vec::new()
    }

    fn handoff_with_prefix(prefix: &str, epoch: usize) -> String {
        format!("{prefix} summary {epoch}\n\n{SUMMARY_END_MARKER}")
    }

    fn handoff(epoch: usize) -> String {
        handoff_with_prefix(SUMMARY_PREFIX, epoch)
    }

    fn bedrock_turn(
        model: &str,
        tag: &str,
        tool_id: &str,
        reloaded: bool,
        context: &[Value],
    ) -> Value {
        let handoff = converse_handoff_id(Some(model), context);
        let details = vec![
            json!({"type": "reasoning.text", "text": format!("think {tag}")}),
            json!({"type": "reasoning.encrypted", "data": format!("rsn_{tag}")}),
            converse_issuer_stamp(model, handoff.as_deref()),
        ];
        let mut turn = json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": tool_id, "name": "run", "arguments": {"tag": tag}}],
            "reasoning_details": details,
            "bedrock_content_blocks": [
                {"reasoningContent": {"reasoningText": {"text": format!("think {tag}")}}},
                {"reasoningContent": {"redactedContent": format!("rsn_{tag}")}},
                {"toolUse": {"toolUseId": tool_id, "name": "run", "input": {"tag": tag}}}
            ]
        });
        if reloaded && let Some(object) = turn.as_object_mut() {
            object.remove("bedrock_content_blocks");
        }
        turn
    }

    fn then(history: &[Value], tool_id: &str, model: &str, result: bool) -> Vec<Value> {
        let mut rows = history.to_vec();
        rows.push(bedrock_turn(model, tool_id, tool_id, false, history));
        if result {
            rows.push(json!({"role": "tool", "tool_call_id": tool_id, "content": "ok"}));
        }
        rows
    }

    fn session(model: &str, _reloaded: bool) -> Vec<Value> {
        then(
            &[json!({"role": "user", "content": "Q1"})],
            "call_1",
            model,
            true,
        )
    }

    fn replay(model: &str, history: &[Value], reloaded: bool) -> BTreeMap<String, Vec<String>> {
        let history = if reloaded {
            reload_history(history)
        } else {
            history.to_vec()
        };
        let before = history.clone();
        let wire = build_converse_kwargs(Some(model), &history);
        assert_eq!(history, before);
        reasoning_map(&wire)
    }

    fn reasoning_map(wire: &Value) -> BTreeMap<String, Vec<String>> {
        tool_turn_reasoning(wire)
            .into_iter()
            .map(|(id, kinds)| {
                let kinds = kinds
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect();
                (id, kinds)
            })
            .collect()
    }

    fn pairs(outcome: &HookParseOutcome) -> BTreeMap<&str, bool> {
        outcome
            .specs
            .iter()
            .map(|spec| (spec.event.as_str(), spec.fail_closed))
            .collect()
    }

    #[test]
    fn fail_closed_default_applies_to_entries_without_their_own() {
        let outcome = parse_hooks_block(&json!({
            "fail_closed_default": true,
            "pre_tool_call": [{"command": "/tmp/h.sh"}],
            "on_session_start": [{"command": "/tmp/h.sh"}]
        }));
        assert!(outcome.fail_closed_default);
        assert!(outcome.complete);
        assert_eq!(
            pairs(&outcome),
            BTreeMap::from([("on_session_start", false), ("pre_tool_call", true)])
        );
        assert!(
            outcome
                .warnings
                .iter()
                .any(|warning| warning.contains("will be ignored at runtime"))
        );
    }

    #[test]
    fn fail_closed_explicit_entry_wins_over_default() {
        let outcome = parse_hooks_block(&json!({
            "fail_closed_default": true,
            "pre_tool_call": [
                {"command": "/tmp/h.sh", "fail_closed": false},
                {"command": "/tmp/h2.sh", "failClosed": false}
            ]
        }));
        assert_eq!(
            outcome
                .specs
                .iter()
                .map(|spec| spec.fail_closed)
                .collect::<Vec<_>>(),
            vec![false, false]
        );
        assert_eq!(outcome.warnings.len(), 0);
    }

    #[test]
    fn fail_closed_canonical_key_wins_over_alias_even_when_malformed() {
        let outcome = parse_hooks_block(&json!({
            "fail_closed_default": true,
            "pre_tool_call": [{"command": "/tmp/h.sh", "fail_closed": "yes", "failClosed": false}]
        }));
        assert!(outcome.specs[0].fail_closed);
        assert!(
            outcome.warnings.iter().any(
                |warning| warning.contains("using the hooks.fail_closed_default policy (true)")
            )
        );
    }

    #[test]
    fn fail_closed_default_defaults_to_false() {
        let outcome = parse_hooks_block(&json!({
            "pre_tool_call": [{"command": "/tmp/h.sh"}]
        }));
        assert!(!outcome.fail_closed_default);
        assert!(!outcome.specs[0].fail_closed);
    }

    #[test]
    fn fail_closed_default_malformed_warns_and_falls_back_false() {
        let outcome = parse_hooks_block(&json!({
            "fail_closed_default": "always",
            "pre_tool_call": [{"command": "/tmp/h.sh"}]
        }));
        assert!(!outcome.specs[0].fail_closed);
        assert!(
            outcome
                .warnings
                .iter()
                .any(|warning| warning.contains("hooks.fail_closed_default must be a boolean"))
        );
    }

    #[test]
    fn fail_closed_malformed_entry_value_falls_back_to_the_policy() {
        let outcome = parse_hooks_block(&json!({
            "fail_closed_default": true,
            "pre_tool_call": [{"command": "/tmp/h.sh", "fail_closed": "yes"}]
        }));
        assert!(outcome.specs[0].fail_closed);
        assert!(
            outcome.warnings.iter().any(
                |warning| warning.contains("using the hooks.fail_closed_default policy (true)")
            )
        );
    }

    #[test]
    fn iter_configured_hooks_applies_fail_closed_default() {
        let specs = iter_configured_hooks(&json!({
            "hooks": {
                "fail_closed_default": true,
                "pre_tool_call": [{"command": "/tmp/h.sh"}]
            }
        }));
        assert_eq!(specs.len(), 1);
        assert!(specs[0].fail_closed);
    }

    #[test]
    fn reserved_policy_key_is_never_an_event_and_absent_hooks_are_complete() {
        let outcome = parse_hooks_block(&json!({
            "fail_closed_default": true,
            "pre_tool_call": [{"command": "/tmp/h.sh"}]
        }));
        assert_eq!(outcome.specs.len(), 1);
        assert_eq!(outcome.specs[0].event, "pre_tool_call");
        assert!(parse_hooks(None).complete);
        assert!(!parse_hooks(Some(&json!([]))).complete);
    }

    #[test]
    fn entries_trim_commands_and_default_to_sixty_seconds() {
        let outcome = parse_hooks_block(&json!({
            "pre_tool_call": [{"command": "  /tmp/h.sh  ", "matcher": "  run  "}]
        }));
        assert_eq!(outcome.specs[0].command, "/tmp/h.sh");
        assert_eq!(outcome.specs[0].matcher.as_deref(), Some("run"));
        assert_eq!(outcome.specs[0].timeout_secs, DEFAULT_HOOK_TIMEOUT_SECS);
        assert_eq!(DEFAULT_HOOK_TIMEOUT_SECS, 60);
    }

    #[test]
    fn malformed_entries_and_event_lists_report_incomplete() {
        let outcome = parse_hooks_block(&json!({
            "pre_tool_call": [{"command": ""}, 7],
            "on_session_start": "nope"
        }));
        assert!(!outcome.complete);
        assert_eq!(outcome.specs.len(), 0);
        assert_eq!(outcome.warnings.len(), 3);
    }

    #[test]
    fn fail_closed_guards_block_only_blocking_events_and_only_after_failure() {
        assert_eq!(
            guard_verdict("pre_tool_call", false, HookRunOutcome::Unavailable),
            GuardVerdict::Allow
        );
        assert_eq!(
            guard_verdict("pre_tool_call", true, HookRunOutcome::Unavailable),
            GuardVerdict::Block("hook could not start")
        );
        assert_eq!(
            guard_verdict("pre_tool_call", true, HookRunOutcome::TimedOut),
            GuardVerdict::Block("hook timed out")
        );
        assert_eq!(
            guard_verdict("pre_tool_call", true, HookRunOutcome::Exited(1)),
            GuardVerdict::Block("hook exited with a failure status")
        );
        assert_eq!(
            guard_verdict("pre_tool_call", false, HookRunOutcome::Exited(1)),
            GuardVerdict::Allow
        );
        assert_eq!(
            guard_verdict("pre_tool_call", false, HookRunOutcome::Exited(2)),
            GuardVerdict::Block("hook requested a block")
        );
        assert_eq!(
            guard_verdict("pre_tool_call", true, HookRunOutcome::Exited(0)),
            GuardVerdict::Allow
        );
        assert_eq!(
            guard_verdict("on_session_start", true, HookRunOutcome::Unavailable),
            GuardVerdict::Allow
        );
    }

    #[test]
    fn transport_records_handoff_and_stamps_only_non_empty_details() {
        let mut transport = ConverseTransport::new();
        let history = [
            json!({"role": "user", "content": handoff(1)}),
            json!({"role": "user", "content": "Q2"}),
        ];
        let _ = transport.build_kwargs(GPT, &history);
        assert_eq!(transport.model(), Some(GPT));
        assert!(transport.handoff().is_some());
        let mut details = vec![json!({"type": "reasoning.text", "text": "t"})];
        assert!(transport.stamp_reasoning_details(&mut details));
        let stamp = details.last().unwrap();
        assert_eq!(stamp["model"].as_str(), Some(GPT));
        assert_eq!(stamp["handoff"].as_str(), transport.handoff());
        let mut empty = Vec::new();
        assert!(!transport.stamp_reasoning_details(&mut empty));
        assert_eq!(empty.len(), 0);

        let mut plain = ConverseTransport::new();
        let _ = plain.build_kwargs(GPT, &[json!({"role": "user", "content": "Q1"})]);
        assert_eq!(plain.handoff(), None);
        let mut details = vec![json!({"type": "reasoning.text", "text": "t"})];
        assert!(plain.stamp_reasoning_details(&mut details));
        assert!(details.last().unwrap().get("handoff").is_none());
    }

    #[test]
    fn replay_policies_follow_model_families() {
        assert_eq!(
            converse_replay_policy(Some(OPUS)),
            ConverseReplayPolicy::Signed
        );
        assert_eq!(
            converse_replay_policy(Some("us.anthropic.claude-opus-4-8-v1:0")),
            ConverseReplayPolicy::Signed
        );
        assert_eq!(
            converse_replay_policy(Some(GPT)),
            ConverseReplayPolicy::Issuer
        );
        assert_eq!(
            converse_replay_policy(Some("global.openai.gpt-oss-120b")),
            ConverseReplayPolicy::Unsigned
        );
        assert_eq!(
            converse_replay_policy(Some(DEEPSEEK)),
            ConverseReplayPolicy::Strip
        );
        assert_eq!(
            converse_replay_policy(Some("deepseek-r1-v1:0")),
            ConverseReplayPolicy::Strip
        );
        assert_eq!(
            converse_replay_policy(Some("moonshotai.kimi-k3-v1:0")),
            ConverseReplayPolicy::Strip
        );
        assert_eq!(
            converse_replay_policy(Some(QWEN)),
            ConverseReplayPolicy::Unsigned
        );
        assert_eq!(converse_replay_policy(None), ConverseReplayPolicy::Signed);
    }

    #[test]
    fn gpt_own_reasoning_replays_exactly_across_user_turns() {
        for reloaded in [false, true] {
            let rows = [json!({"role": "user", "content": "Q1"})];
            let turn = bedrock_turn(GPT, "one", "call_1", reloaded, &rows);
            let mut history = vec![
                json!({"role": "user", "content": "Q1"}),
                turn,
                json!({"role": "tool", "tool_call_id": "call_1", "content": "ok"}),
                json!({"role": "assistant", "content": "A1"}),
                json!({"role": "user", "content": "Q2"}),
            ];
            let wire = build_converse_kwargs(Some(GPT), &history);
            assert_eq!(
                replay(GPT, &history, reloaded).get("call_1"),
                Some(&kinds())
            );
            assert_eq!(replayed_reasoning(&wire), vec![kinds(), empty()]);

            history.push(json!({"role": "assistant", "content": "A2"}));
            history.push(json!({"role": "user", "content": "Q3"}));
            assert_eq!(
                replay(GPT, &history, reloaded).get("call_1"),
                Some(&kinds())
            );
        }
    }

    #[test]
    fn compacted_gpt_keeps_post_handoff_reasoning_past_mid_turn_user_rows() {
        for injected in [
            json!({"role": "user", "content": "check the tests first"}),
            json!({"role": "user", "content": "continue"}),
        ] {
            for reloaded in [false, true] {
                let mut history = then(
                    &[
                        json!({"role": "user", "content": handoff(1), "_compressed_summary": true}),
                        json!({"role": "user", "content": "Q2"}),
                    ],
                    "call_a",
                    GPT,
                    true,
                );
                history.push(json!({"role": "assistant", "content": "A2"}));
                history.push(json!({"role": "user", "content": "Q3"}));
                let history = then(&history, "call_b", GPT, true);

                let mut with_row = history.clone();
                with_row.push(injected.clone());
                let expected = BTreeMap::from([
                    ("call_a".to_owned(), kinds()),
                    ("call_b".to_owned(), kinds()),
                ]);
                assert_eq!(replay(GPT, &with_row, reloaded), expected);

                let mut next_turn = with_row.clone();
                next_turn.push(json!({"role": "assistant", "content": "A3"}));
                next_turn.push(json!({"role": "user", "content": "Q4"}));
                let expected = BTreeMap::from([
                    ("call_a".to_owned(), kinds()),
                    ("call_b".to_owned(), kinds()),
                ]);
                assert_eq!(replay(GPT, &next_turn, reloaded), expected);
            }
        }
    }

    #[test]
    fn mid_loop_compaction_drops_pre_handoff_reasoning_inside_the_open_loop() {
        for reloaded in [false, true] {
            let pre = then(
                &then(
                    &[json!({"role": "user", "content": "Q1"})],
                    "call_1",
                    GPT,
                    true,
                ),
                "call_2",
                GPT,
                true,
            );
            let carrier = json!({
                "role": "user",
                "content": format!("{}\n\nQ1", handoff(1)),
                "_compressed_summary": true
            });
            let mut rows = vec![carrier];
            rows.extend(pre[pre.len() - 2..].iter().cloned());
            let history = then(&rows, "call_3", GPT, true);
            let expected = BTreeMap::from([
                ("call_2".to_owned(), empty()),
                ("call_3".to_owned(), kinds()),
            ]);
            assert_eq!(replay(GPT, &history, reloaded), expected);
            let expected = BTreeMap::from([
                ("call_1".to_owned(), kinds()),
                ("call_2".to_owned(), kinds()),
            ]);
            assert_eq!(replay(GPT, &pre, reloaded), expected);
        }
    }

    #[test]
    fn second_compaction_drops_reasoning_minted_under_the_first() {
        for reloaded in [false, true] {
            let first = then(
                &[
                    json!({"role": "user", "content": handoff(1)}),
                    json!({"role": "user", "content": "Q2"}),
                ],
                "call_a",
                GPT,
                true,
            );
            assert_eq!(
                replay(GPT, &first, reloaded),
                BTreeMap::from([("call_a".to_owned(), kinds())])
            );

            let mut rows = vec![json!({"role": "user", "content": handoff(2)})];
            rows.extend(first[first.len() - 2..].iter().cloned());
            rows.push(json!({"role": "user", "content": "Q3"}));
            let second = then(&rows, "call_b", GPT, true);
            let expected = BTreeMap::from([
                ("call_a".to_owned(), empty()),
                ("call_b".to_owned(), kinds()),
            ]);
            assert_eq!(replay(GPT, &second, reloaded), expected);

            let mut kept_rows = first.clone();
            kept_rows.push(json!({"role": "user", "content": handoff(2)}));
            kept_rows.push(json!({"role": "user", "content": "Q3"}));
            let kept = then(&kept_rows, "call_b", GPT, true);
            let expected = BTreeMap::from([
                ("call_a".to_owned(), empty()),
                ("call_b".to_owned(), kinds()),
            ]);
            assert_eq!(replay(GPT, &kept, reloaded), expected);
        }
    }

    #[test]
    fn summary_merged_into_a_tool_or_assistant_row_is_a_handoff() {
        for role in ["tool", "assistant"] {
            let mut pre = then(
                &[json!({"role": "user", "content": "Q1"})],
                "call_1",
                GPT,
                true,
            );
            let carrier_content = format!(
                "{MERGED_PRIOR_CONTEXT_HEADER}\nkept output\n\n{MERGED_SUMMARY_DELIMITER}\n\n{}",
                handoff(1)
            );
            let mut carrier = json!({"role": role, "content": carrier_content});
            if role == "tool" {
                carrier["tool_call_id"] = json!("call_1");
                pre.pop();
            }
            let mut rows = pre;
            rows.push(carrier);
            rows.push(json!({"role": "user", "content": "Q2"}));
            let history = then(&rows, "call_2", GPT, true);
            let expected = BTreeMap::from([
                ("call_1".to_owned(), empty()),
                ("call_2".to_owned(), kinds()),
            ]);
            assert_eq!(replay(GPT, &history, false), expected);
        }
    }

    #[test]
    fn current_summary_prefix_matches_upstream_wire_text() {
        assert_eq!(SUMMARY_PREFIX.chars().count(), 1201);
        assert_eq!(SUMMARY_PREFIX.matches('\u{2014}').count(), 1);
        assert!(SUMMARY_PREFIX.starts_with(
            "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns of this conversation were condensed"
        ));
        assert!(
            SUMMARY_PREFIX.ends_with(
                "Files and other session state may already reflect work described here:"
            )
        );
        assert_eq!(HISTORICAL_SUMMARY_PREFIXES.len(), 6);
        assert_eq!(LEGACY_SUMMARY_PREFIX, "[CONTEXT SUMMARY]:");
    }

    #[test]
    fn handoffs_survive_reload_and_merged_steers_are_stripped() {
        let prefixes = std::iter::once(SUMMARY_PREFIX)
            .chain(std::iter::once(LEGACY_SUMMARY_PREFIX))
            .chain(HISTORICAL_SUMMARY_PREFIXES);
        for prefix in prefixes {
            let summary = handoff_with_prefix(prefix, 1);
            assert!(is_compaction_summary_message(&json!({
                "role": "user",
                "content": summary.clone()
            })));
            let history = [
                json!({"role": "user", "content": summary.clone()}),
                json!({"role": "user", "content": "Q2"}),
            ];
            let signal = then(&history, "call_a", GPT, true);
            let reloaded = reload_history(&signal);
            assert!(converse_handoff_id(Some(GPT), &reloaded).is_some());
            assert_eq!(replay(GPT, &reloaded, false).get("call_a"), Some(&kinds()));

            let merged = format!(
                "{MERGED_PRIOR_CONTEXT_HEADER}\nkept output\n\n{MERGED_SUMMARY_DELIMITER}\n\n{summary}\n\nlive steer"
            );
            assert!(is_compaction_summary_message(&json!({
                "role": "assistant",
                "content": merged.clone()
            })));
            assert_eq!(
                compaction_handoff_id(&[json!({"role": "assistant", "content": merged})]),
                compaction_handoff_id(&[json!({"role": "user", "content": summary})])
            );
        }
    }

    #[test]
    fn quoted_end_marker_mid_summary_is_not_a_boundary() {
        let quoted = format!(
            "{SUMMARY_PREFIX}The log quoted {SUMMARY_END_MARKER} inline, not as a boundary"
        );
        let first = format!("{quoted}\n\nfirst distinct tail\n\n{SUMMARY_END_MARKER}");
        let second = format!("{quoted}\n\nsecond distinct tail\n\n{SUMMARY_END_MARKER}");
        let projected = handoff_only_content(Some(&json!(first.clone())));
        let projected = projected.as_str().unwrap();
        assert!(projected.contains("first distinct tail"));
        assert!(projected.ends_with(SUMMARY_END_MARKER));
        let first_id = compaction_handoff_id(&[json!({"role": "user", "content": first})]).unwrap();
        let second_id =
            compaction_handoff_id(&[json!({"role": "user", "content": second})]).unwrap();
        assert_ne!(first_id, second_id);

        let quoted_delimiter = format!(
            "{SUMMARY_PREFIX}quoted {MERGED_SUMMARY_DELIMITER} inline\n\nbody\n\n{SUMMARY_END_MARKER}"
        );
        assert_eq!(
            classify_summary_content(Some(&json!(quoted_delimiter)), false),
            Some(SummaryKind::Standalone)
        );
    }

    #[test]
    fn a_tool_row_quoting_the_summary_prefix_is_never_a_summary() {
        let quoted = json!({
            "role": "tool",
            "tool_call_id": "call_1",
            "content": format!("{SUMMARY_PREFIX} quoted by a tool result")
        });
        assert!(!is_compaction_summary_message(&quoted));
        let mut flagged = quoted.clone();
        flagged["_compressed_summary"] = json!(true);
        assert!(is_compaction_summary_message(&flagged));
        let merged = json!({
            "role": "tool",
            "tool_call_id": "call_1",
            "content": format!(
                "{MERGED_PRIOR_CONTEXT_HEADER}\nkept output\n\n{MERGED_SUMMARY_DELIMITER}\n\n{}",
                handoff(1)
            )
        });
        assert!(is_compaction_summary_message(&merged));
        let delimiter_only = json!({
            "role": "tool",
            "tool_call_id": "call_1",
            "content": format!("quote\n{MERGED_SUMMARY_DELIMITER}\n{SUMMARY_PREFIX}\nx")
        });
        assert!(!is_compaction_summary_message(&delimiter_only));
        for role in ["user", "assistant"] {
            assert!(is_compaction_summary_message(&json!({
                "role": role,
                "content": format!("{SUMMARY_PREFIX}\nquoted"),
                "_compressed_summary": true
            })));
        }
        assert!(
            classify_summary_content(
                Some(&json!(
                    "<compressed_context>pasted text</compressed_context>"
                )),
                false
            )
            .is_none()
        );
    }

    #[test]
    fn paraphrased_assistant_handoff_needs_vocabulary_and_a_task_snapshot() {
        let paraphrase = format!(
            "{HANDOFF_MARKER_PREFIX} This turn was condensed into a handoff for the next window.\n\n## Historical Task Snapshot\n- ship it"
        );
        assert!(is_compaction_summary_message(&json!({
            "role": "assistant",
            "content": paraphrase.clone()
        })));
        assert!(!is_compaction_summary_message(&json!({
            "role": "user",
            "content": paraphrase.clone()
        })));
        assert!(!is_compaction_summary_message(&json!({
            "role": "assistant",
            "content": paraphrase,
            "tool_calls": [{"id": "call_1"}]
        })));
        let without_snapshot =
            format!("{HANDOFF_MARKER_PREFIX} This turn was condensed into a handoff.");
        assert!(!is_compaction_summary_message(&json!({
            "role": "assistant",
            "content": without_snapshot
        })));
    }

    #[test]
    fn compaction_leaves_other_replay_policies_unchanged() {
        for model in [OPUS, DEEPSEEK, QWEN] {
            for reloaded in [false, true] {
                let history = session(model, reloaded);
                let original = build_converse_kwargs(Some(model), &history);
                let mut compacted = history.clone();
                compacted[0]["_compressed_summary"] = json!(true);
                assert_eq!(build_converse_kwargs(Some(model), &compacted), original);

                compacted[0]["content"] = json!(handoff(1));
                let turn = bedrock_turn(model, "t", "call_9", reloaded, &compacted);
                for detail in turn["reasoning_details"].as_array().unwrap() {
                    if detail["type"].as_str() == Some(CONVERSE_ISSUER_TYPE) {
                        assert!(
                            detail
                                .as_object()
                                .unwrap()
                                .keys()
                                .all(|key| { key == "type" || key == "model" })
                        );
                    }
                }
                assert_eq!(
                    reasoning_map(&build_converse_kwargs(Some(model), &compacted)),
                    reasoning_map(&original)
                );
            }
        }
    }

    #[test]
    fn signed_policy_replays_claude_thinking_verbatim() {
        let rows = [json!({"role": "user", "content": "Q1"})];
        let turn = bedrock_turn(OPUS, "signed", "call_1", false, &rows);
        let history = [
            json!({"role": "user", "content": "Q1"}),
            turn,
            json!({"role": "tool", "tool_call_id": "call_1", "content": "ok"}),
        ];
        let wire = build_converse_kwargs(Some(OPUS), &history);
        assert_eq!(
            tool_turn_reasoning(&wire)
                .get("call_1")
                .and_then(Value::as_array)
                .map(Vec::len),
            Some(2)
        );
    }

    #[test]
    fn signed_blocks_sharing_an_index_stay_separate_and_redacted_chunks_join() {
        let mut stream = ConverseReasoningStream::new();
        for delta in [
            json!({"text": "fir"}),
            json!({"text": "st"}),
            json!({"signature": "SIG"}),
            json!({"signature": "1"}),
            json!({"text": "second"}),
            json!({"signature": "SIG2"}),
            json!({"redactedContent": [0, 97, 98]}),
            json!({"redactedContent": [99, 100, 255]}),
        ] {
            assert!(stream.absorb(0, &delta));
        }
        let (blocks, details) = stream.finish();
        assert_eq!(
            blocks,
            vec![
                json!({"reasoningContent": {"reasoningText": {"text": "first", "signature": "SIG1"}}}),
                json!({"reasoningContent": {"reasoningText": {"text": "second", "signature": "SIG2"}}}),
                json!({"reasoningContent": {"redactedContent": "AGFiY2T/"}}),
            ]
        );
        assert_eq!(
            details,
            vec![
                json!({"type": "thinking", "thinking": "first", "signature": "SIG1"}),
                json!({"type": "thinking", "thinking": "second", "signature": "SIG2"}),
                json!({"type": "redacted_thinking", "data": "AGFiY2T/"}),
            ]
        );
    }

    #[test]
    fn merged_text_and_redaction_preserve_both_persisted_details() {
        let mut stream = ConverseReasoningStream::new();
        assert!(stream.absorb(0, &json!({"text": "visible"})));
        assert!(stream.absorb(0, &json!({"redactedContent": [0, 97, 98]})));
        let (blocks, details) = stream.finish();
        assert_eq!(
            blocks,
            vec![
                json!({"reasoningContent": {"reasoningText": {"text": "visible"}}}),
                json!({"reasoningContent": {"redactedContent": "AGFi"}}),
            ]
        );
        assert_eq!(
            details,
            vec![
                json!({"type": "thinking", "thinking": "visible"}),
                json!({"type": "redacted_thinking", "data": "AGFi"}),
            ]
        );
    }

    #[test]
    fn signature_after_redaction_starts_a_new_block_and_preserves_stream_order() {
        let mut stream = ConverseReasoningStream::new();
        assert!(stream.absorb(0, &json!({"redactedContent": [0, 97, 98]})));
        assert!(stream.absorb(0, &json!({"signature": "SIG"})));
        let (blocks, details) = stream.finish();
        assert_eq!(
            blocks,
            vec![
                json!({"reasoningContent": {"redactedContent": "AGFi"}}),
                json!({"reasoningContent": {"reasoningText": {"text": "", "signature": "SIG"}}}),
            ]
        );
        assert_eq!(
            details,
            vec![
                json!({"type": "redacted_thinking", "data": "AGFi"}),
                json!({"type": "thinking", "thinking": "", "signature": "SIG"}),
            ]
        );
    }

    #[test]
    fn resumed_signature_only_thinking_replays_with_omitted_text() {
        let history = [
            json!({"role": "user", "content": "question"}),
            json!({
                "role": "assistant",
                "content": "answer",
                "reasoning_details": [{"type": "thinking", "thinking": "", "signature": "SIG"}]
            }),
            json!({"role": "user", "content": "more"}),
        ];
        let wire = build_converse_kwargs(Some(OPUS), &history);
        assert_eq!(
            wire["messages"][1]["content"][0],
            json!({"reasoningContent": {"reasoningText": {"text": "", "signature": "SIG"}}})
        );
    }

    #[test]
    fn redacted_base64_roundtrips_every_byte_and_rejects_malformed_input() {
        let bytes: Vec<u8> = (0..=u8::MAX).collect();
        let encoded = encode_base64(&bytes);
        assert_eq!(decode_base64(&encoded), Some(bytes));
        assert!(!stream_rejects_invalid_redaction("not base64!"));
        assert!(!stream_rejects_invalid_redaction("AA=A"));
        assert!(!stream_rejects_invalid_redaction("AA==BBBB"));
    }

    fn stream_rejects_invalid_redaction(encoded: &str) -> bool {
        let mut stream = ConverseReasoningStream::new();
        stream.absorb(0, &json!({"redactedContent": encoded}))
    }

    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1))
        }

        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 33
        }

        fn below(&mut self, bound: usize) -> usize {
            let bound = u64::try_from(bound).unwrap_or(u64::MAX);
            if bound == 0 {
                return 0;
            }
            usize::try_from(self.next() % bound).unwrap_or(0)
        }

        fn boolean(&mut self) -> bool {
            self.next() & 1 == 1
        }

        fn text(&mut self, max_chars: usize) -> String {
            const ALPHABET: [char; 10] = ['a', 'Z', '0', ' ', '-', '\n', 'e', 'q', ':', '_'];
            let length = self.below(max_chars.saturating_add(1));
            (0..length)
                .map(|_| ALPHABET[self.below(ALPHABET.len())])
                .collect()
        }
    }

    #[test]
    fn handoff_id_digests_the_handoff_text_alone() {
        for seed in 0..64 {
            let mut rng = Rng::new(seed);
            let summary = rng.text(40);
            let other = rng.text(40);
            let live = rng.text(40);
            let flagged = rng.boolean();
            let text = format!("{SUMMARY_PREFIX}{summary}\n\n{SUMMARY_END_MARKER}");
            let plain =
                compaction_handoff_id(&[json!({"role": "user", "content": text.clone()})]).unwrap();
            assert_eq!(
                compaction_handoff_id(&[
                    json!({
                        "role": "user",
                        "content": format!("{text}\n\n{live}"),
                        "_compressed_summary": flagged
                    }),
                    json!({"role": "assistant", "content": "A"})
                ]),
                Some(plain.clone())
            );
            assert_eq!(
                compaction_handoff_id(&[json!({
                    "role": "assistant",
                    "content": format!("A\n\n{MERGED_SUMMARY_DELIMITER}\n\n{text}")
                })]),
                Some(plain.clone())
            );
            let other_text = format!("{SUMMARY_PREFIX}{other}\n\n{SUMMARY_END_MARKER}");
            assert_eq!(
                compaction_handoff_id(&[json!({"role": "user", "content": other_text})])
                    == Some(plain.clone()),
                other == summary
            );
            assert_eq!(
                compaction_handoff_id(&[
                    json!({"role": "user", "content": live}),
                    json!({"role": "assistant", "content": "x"})
                ]),
                None
            );

            let second = json!({"role": "user", "content": handoff(2)});
            if second["content"].as_str() != Some(text.as_str()) {
                let first_row = json!({"role": "user", "content": text.clone()});
                let both = compaction_handoff_id(&[first_row, second.clone()]).unwrap();
                let second_alone = compaction_handoff_id(std::slice::from_ref(&second)).unwrap();
                assert_ne!(both, plain);
                assert_ne!(both, second_alone);
                assert_ne!(
                    both,
                    compaction_handoff_id(&[second, json!({"role": "user", "content": text})])
                        .unwrap()
                );
            }
        }
    }

    struct SessionState {
        rows: Vec<Value>,
        minted: BTreeMap<String, (String, usize)>,
        epoch: usize,
    }

    fn play_session(seed: u64) -> (Vec<Value>, BTreeMap<String, (String, usize)>, usize) {
        let mut rng = Rng::new(seed);
        let mut state = SessionState {
            rows: vec![json!({"role": "user", "content": "Q0"})],
            minted: BTreeMap::new(),
            epoch: 0,
        };
        let steps = 1 + rng.below(12);
        for step in 0..steps {
            let operators = ["user", "call", "call", "answer", "inject", "compact"];
            match operators[rng.below(operators.len())] {
                "user" => state
                    .rows
                    .push(json!({"role": "user", "content": format!("Q{step}")})),
                "call" => {
                    let model = MINTERS[rng.below(MINTERS.len())];
                    let tool_id = format!("call_{step}");
                    state.rows = then(&state.rows, &tool_id, model, true);
                    state
                        .minted
                        .insert(tool_id, (model.to_owned(), state.epoch));
                }
                "answer" => state
                    .rows
                    .push(json!({"role": "assistant", "content": format!("A{step}")})),
                "inject" => state.rows.push(json!({
                    "role": "user",
                    "content": if rng.boolean() { "look again" } else { "continue" }
                })),
                _ => compact(&mut rng, &mut state),
            }
        }
        (state.rows, state.minted, state.epoch)
    }

    fn compact(rng: &mut Rng, state: &mut SessionState) {
        let epoch = state.epoch + 1;
        let keep = rng.below(state.rows.len().saturating_add(1));
        let tail_start = state.rows.len().saturating_sub(keep);
        let tail = state.rows[tail_start..].to_vec();
        let content = handoff(epoch);
        let carrier = json!({
            "role": "user",
            "content": content.clone(),
            "_compressed_summary": rng.boolean()
        });
        let forms = ["standalone", "merged", "assistant"];
        let form = forms[rng.below(forms.len())];
        let rows = if form == "merged"
            && tail.first().is_some_and(|row| {
                row.get("role").and_then(Value::as_str) == Some("user")
                    && row.get("content").is_some_and(Value::is_string)
            }) {
            let first = tail.first().unwrap();
            let first_text = first["content"].as_str().unwrap();
            let mut merged = first.clone();
            merged["content"] = json!(format!("{content}\n\n{first_text}"));
            let mut rows = vec![merged];
            rows.extend(tail.iter().skip(1).cloned());
            rows
        } else {
            let mut carrier = carrier;
            if form == "assistant" {
                carrier["role"] = json!("assistant");
            }
            let mut rows = vec![carrier];
            rows.extend(tail);
            rows
        };
        let kept = history_tool_call_ids(&rows);
        state.minted.retain(|id, _| kept.contains(id));
        state.rows = rows;
        state.epoch = epoch;
    }

    #[test]
    fn compaction_handoff_property_holds_over_played_sessions() {
        for seed in 0..48 {
            let (rows, minted, epoch) = play_session(seed);
            for target in MINTERS {
                for reloaded in [false, true] {
                    let history = if reloaded {
                        reload_history(&rows)
                    } else {
                        rows.clone()
                    };
                    let before = history.clone();
                    let wire = build_converse_kwargs(Some(target), &history);
                    assert_eq!(history, before);
                    let reasoning = reasoning_map(&wire);
                    assert_eq!(
                        reasoning.keys().cloned().collect::<Vec<_>>(),
                        minted.keys().cloned().collect::<Vec<_>>()
                    );
                    let mut wire_order = tool_call_order(&wire);
                    wire_order.sort();
                    assert_eq!(wire_order, minted.keys().cloned().collect::<Vec<_>>());
                    let blind =
                        build_converse_kwargs(Some(target), &without_handoff_stamps(&history));
                    if target == GPT {
                        let expected: BTreeMap<String, Vec<String>> = minted
                            .iter()
                            .map(|(id, (model, minted_epoch))| {
                                let keep =
                                    model.as_str() == GPT && (epoch == 0 || *minted_epoch == epoch);
                                (id.clone(), if keep { kinds() } else { empty() })
                            })
                            .collect();
                        assert_eq!(reasoning, expected);
                        assert_eq!(
                            without_reasoning_blocks(&wire),
                            without_reasoning_blocks(&blind)
                        );
                    } else {
                        assert_eq!(wire, blind);
                    }
                }
            }
        }
    }
}
