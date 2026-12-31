//! Guarded foreground and background terminal execution tool.
//!
//! `terminal` exposes one model-facing action selector over the workspace's
//! [`hermes_terminal::TerminalBackend`] and
//! [`hermes_terminal::BackgroundProcessRegistry`]. Working directories are
//! confined through the session path policy before any command is launched.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hermes_core::{HermesError, HermesResult, SecretScope, TerminalBackendKind};
use hermes_security::{Redactor, is_dangerous_env_key, validate_env_entry};
use hermes_terminal::background::{
    MAX_STDIN_WRITE_BYTES, MAX_WAIT_TIMEOUT_MS, MIN_WAIT_TIMEOUT_MS, ProcessClose, ProcessLog,
    ProcessPoll, ProcessWait, ProcessWrite,
};
use hermes_terminal::{
    BackgroundProcessInfo, ExecOutput, ExecRequest, MAX_TIMEOUT_SECS, PinnedCwd, ProcessState,
};
use serde_json::{Value, json};

use crate::trait_def::{Tool, ToolContext, ToolError, ToolResult};

const HARD_MAX_OUTPUT_BYTES: usize = 1_048_576;

/// Default and maximum bytes returned by one `process_manage` log slice.
const DEFAULT_LOG_LIMIT: usize = 64 * 1024;

/// Maximum number of background jobs serialized by one list response.
const MAX_LISTED_JOBS: usize = 64;

/// Maximum serialized bytes of one background job list response.
const MAX_LIST_OUTPUT_BYTES: usize = DEFAULT_LOG_LIMIT;

/// Maximum echoed bytes of one listed job command.
const MAX_JOB_COMMAND_BYTES: usize = 256;

/// Maximum echoed bytes of one listed job output preview.
const MAX_JOB_PREVIEW_BYTES: usize = 512;

/// Maximum echoed bytes of one listed job working directory.
const MAX_JOB_CWD_BYTES: usize = 1024;

/// Foreground timeout applied when the caller omits `timeout_secs`, clamped
/// to the backend's configured maximum.
const DEFAULT_FOREGROUND_TIMEOUT_SECS: u64 = hermes_terminal::DEFAULT_TIMEOUT_SECS;

/// Maximum accepted length of one foreground or background command.
const MAX_COMMAND_BYTES: usize = 128 * 1024;

/// Maximum number of caller-supplied environment entries in one request.
const MAX_ENV_ENTRIES: usize = 64;

/// Maximum accepted length of one environment variable key.
const MAX_ENV_KEY_BYTES: usize = 256;

/// Maximum accepted length of one environment variable value.
const MAX_ENV_VALUE_BYTES: usize = 16 * 1024;

/// Maximum combined key and value bytes across one environment map.
const MAX_ENV_TOTAL_BYTES: usize = 64 * 1024;

/// Shortest request-`env` value worth registering as a redaction secret.
///
/// The secret redactor only removes values at or above this length, because
/// shorter values would match ordinary fragments of echoed command output.
const MIN_REDACTABLE_SECRET_BYTES: usize = 6;

/// Shortest sensitive request-`env` value handled by the separate short-value
/// scrubber.
///
/// [`SecretScope`] and [`Redactor`] ignore values below
/// [`MIN_REDACTABLE_SECRET_BYTES`], yet a four- or five-byte token is still
/// secret material when its name marks it sensitive. Those values are removed
/// from errors and rendered output directly instead of being registered in a
/// scope that would silently skip them.
const MIN_SHORT_SENSITIVE_SECRET_BYTES: usize = 4;

/// Maximum accepted length of a caller-supplied job or session identifier.
const MAX_JOB_ID_BYTES: usize = 128;

/// Maximum redacted bytes of an identifier or message echoed to the caller.
const MAX_ERROR_REFLECT_BYTES: usize = 512;

/// Bytes reserved for the list envelope when tracking the serialized budget,
/// comfortably above its largest possible rendering.
const LIST_ENVELOPE_RESERVE: usize = 256;

/// Every argument accepted by the `terminal` tool across its actions.
const TERMINAL_ARGUMENTS: [&str; 10] = [
    "action",
    "command",
    "cwd",
    "workdir",
    "timeout_secs",
    "env",
    "max_output_bytes",
    "id",
    "process_id",
    "stdin",
];

/// Every argument accepted by the `process_manage` tool across its actions.
const PROCESS_MANAGE_ARGUMENTS: [&str; 10] = [
    "action",
    "session_id",
    "job_id",
    "id",
    "process_id",
    "offset",
    "limit",
    "timeout_ms",
    "data",
    "close_stdin",
];

/// Execute commands in the foreground or manage background processes.
#[derive(Debug, Clone, Copy, Default)]
pub struct TerminalTool;

impl TerminalTool {
    /// Create a `terminal` tool.
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait::async_trait]
impl Tool for TerminalTool {
    fn name(&self) -> &str {
        "terminal"
    }

    fn description(&self) -> &str {
        "Run a shell command in the workspace, or start, list, and kill managed background processes."
    }

    fn toolset(&self) -> &str {
        "terminal"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["run", "bg_start", "bg_list", "bg_kill"],
                    "default": "run",
                    "description": "Foreground run or background process operation."
                },
                "command": {
                    "type": "string",
                    "description": "Shell command for 'run' and 'bg_start'."
                },
                "cwd": {
                    "type": "string",
                    "description": "Optional workspace-confined working directory; must be trimmed and contain no NUL or control characters."
                },
                "workdir": {
                    "type": "string",
                    "description": "Alias for 'cwd': optional workspace-confined working directory; must be trimmed and contain no NUL or control characters."
                },
                "timeout_secs": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional per-command timeout in seconds; defaults to 120 seconds, clamped to the backend maximum."
                },
                "env": {
                    "type": "object",
                    "additionalProperties": { "type": "string" },
                    "description": "Additional environment variables for the child process; keys that differ only by letter case are rejected."
                },
                "max_output_bytes": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional per-command combined stdout+stderr capture bound, clamped to the configured limit and at most 1 MiB."
                },
                "id": {
                    "type": "string",
                    "description": "Background process identifier for 'bg_kill'."
                },
                "process_id": {
                    "type": "string",
                    "description": "Optional alias for 'id' on 'bg_kill'."
                },
                "stdin": {
                    "type": "boolean",
                    "default": false,
                    "description": "Pipe stdin for 'bg_start' so 'process_manage' write/submit can send input (defaults to false)."
                }
            },
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        reject_unknown_arguments(&args, &TERMINAL_ARGUMENTS, "terminal", &ctx.secrets)?;
        let action = optional_string(&args, "action", "run")?;
        if matches!(action.as_str(), "bg_start" | "bg_list" | "bg_kill")
            && ctx.terminal.kind() != TerminalBackendKind::Local
        {
            return Err(HermesError::Security(
                "background processes are only supported on the local terminal backend; remote isolation backends cannot manage local host processes".to_owned(),
            ));
        }
        match action.as_str() {
            "run" => run_foreground(&args, ctx).await,
            "bg_start" => start_background(&args, ctx),
            "bg_list" => {
                reject_unused_execution_arguments(&args, "bg_list")?;
                list_background(ctx)
            }
            "bg_kill" => {
                reject_unused_execution_arguments(&args, "bg_kill")?;
                kill_background(&args, ctx)
            }
            other => Err(ToolError::InvalidArguments(reflected_message(
                &format!(
                    "unknown terminal action '{other}'; expected run, bg_start, bg_list, or bg_kill"
                ),
                &ctx.secrets,
            ))
            .into()),
        }
    }
}

/// Poll, inspect, feed, await, list, kill, or close session-owned background processes.
///
/// Approval policy is enforced by the agent engine before [`Tool::execute`] is
/// called: `process_manage` is a per-call-approval tool, and the approval
/// engine evaluates `write`/`submit` stdin injection at high risk. This tool
/// therefore only validates and bounds its own inputs; it never treats
/// caller-supplied arguments as evidence of approval.
#[derive(Debug, Clone, Copy, Default)]
pub struct ProcessManageTool;

impl ProcessManageTool {
    /// Create a `process_manage` tool.
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait::async_trait]
impl Tool for ProcessManageTool {
    fn name(&self) -> &str {
        "process_manage"
    }

    fn description(&self) -> &str {
        "Poll, log, wait for, write to, list, kill, or close background processes owned by the current session."
    }

    fn toolset(&self) -> &str {
        "terminal"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["poll", "log", "wait", "write", "submit", "close", "list", "kill"],
                    "default": "list",
                    "description": "Process-management operation."
                },
                "session_id": {
                    "type": "string",
                    "description": "Optional session id; it must match the current session or the call is rejected."
                },
                "job_id": {
                    "type": "string",
                    "description": "Background process identifier."
                },
                "id": {
                    "type": "string",
                    "description": "Optional alias for 'job_id'."
                },
                "process_id": {
                    "type": "string",
                    "description": "Optional alias for 'job_id'."
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 0,
                    "description": "Byte offset for 'log'."
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "default": DEFAULT_LOG_LIMIT,
                    "description": "Maximum bytes returned by 'log'; values above 64 KiB are clamped and 0 is rejected."
                },
                "timeout_ms": {
                    "type": "integer",
                    "minimum": MIN_WAIT_TIMEOUT_MS,
                    "maximum": MAX_WAIT_TIMEOUT_MS,
                    "default": MAX_WAIT_TIMEOUT_MS,
                    "description": "Maximum wait in milliseconds; clamped to 100-30000."
                },
                "data": {
                    "type": "string",
                    "description": "UTF-8 data for 'write' or 'submit'; submit appends one newline. Capped at 64 KiB. NUL, control characters other than tab, newline, and carriage return, and invisible or bidirectional Unicode characters are rejected; plain 'write' additionally rejects newline and carriage return because interactive programs treat both as Enter."
                },
                "close_stdin": {
                    "type": "boolean",
                    "default": false,
                    "description": "Close stdin after 'write' to deliver EOF."
                }
            },
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        reject_unknown_arguments(
            &args,
            &PROCESS_MANAGE_ARGUMENTS,
            "process_manage",
            &ctx.secrets,
        )?;
        validate_session_argument(&args, ctx)?;
        let action = optional_string(&args, "action", "list")?;
        if ctx.terminal.kind() != TerminalBackendKind::Local {
            return Err(HermesError::Security(
                "background processes are only supported on the local terminal backend; remote isolation backends cannot manage local host processes".to_owned(),
            ));
        }
        match action.as_str() {
            "poll" => poll_background(&args, ctx),
            "log" => log_background(&args, ctx),
            "wait" => wait_background(&args, ctx).await,
            "write" => write_background(&args, ctx, false).await,
            "submit" => write_background(&args, ctx, true).await,
            "close" => close_background(&args, ctx),
            "list" => list_managed_background(ctx),
            "kill" => kill_managed_background(&args, ctx),
            other => Err(ToolError::InvalidArguments(reflected_message(
                &format!(
                    "unknown process_manage action '{other}'; expected poll, log, wait, write, submit, close, list, or kill"
                ),
                &ctx.secrets,
            ))
            .into()),
        }
    }
}

/// Reject a caller-supplied session id unless it is the current session.
///
/// Explicit `null` is treated as an omitted argument so it cannot shadow a
/// valid value or fail an otherwise session-scoped call. The identifier is
/// shape-checked first so an oversized or non-printable value is refused
/// before it can be compared or echoed anywhere.
fn validate_session_argument(args: &Value, ctx: &ToolContext) -> HermesResult<()> {
    let Some(value) = args.get("session_id").filter(|value| !value.is_null()) else {
        return Ok(());
    };
    let requested = value
        .as_str()
        .ok_or_else(|| ToolError::InvalidArguments("'session_id' must be a string".to_owned()))?;
    validate_identifier("session_id", requested)?;
    if requested != ctx.session_id.as_str() {
        return Err(HermesError::Security(
            "process_manage is strictly session-scoped; a session cannot manage another session's background processes".to_owned(),
        ));
    }
    Ok(())
}

/// Validate the shape of a caller-supplied job or session identifier.
///
/// Identifiers are bounded, non-empty, printable ASCII so they can never
/// carry control characters, oversized payloads, or hidden content into
/// registry lookups or reflected error messages.
fn validate_identifier(key: &str, id: &str) -> Result<(), ToolError> {
    if id.trim().is_empty() {
        return Err(ToolError::InvalidArguments(format!(
            "'{key}' must not be empty"
        )));
    }
    if id.len() > MAX_JOB_ID_BYTES {
        return Err(ToolError::InvalidArguments(format!(
            "'{key}' exceeds the {MAX_JOB_ID_BYTES}-byte limit"
        )));
    }
    if !id
        .bytes()
        .all(|byte| byte.is_ascii_graphic() || byte == b' ')
    {
        return Err(ToolError::InvalidArguments(format!(
            "'{key}' must contain only printable ASCII characters"
        )));
    }
    Ok(())
}

/// Select the single non-null value among a primary argument and its aliases.
///
/// Explicit `null` counts as omitted (matching `cwd`/`workdir` handling) rather
/// than shadowing a valid alias. Supplying more than one non-null spelling is
/// ambiguous and rejected fail-closed.
fn select_alias<'a>(
    args: &'a Value,
    keys: &[&str],
) -> Result<Option<(String, &'a Value)>, ToolError> {
    let mut selected: Option<(String, &'a Value)> = None;
    for key in keys {
        let Some(value) = args.get(*key).filter(|value| !value.is_null()) else {
            continue;
        };
        if let Some((previous, _)) = &selected {
            return Err(ToolError::InvalidArguments(format!(
                "specify only one of '{previous}' or '{key}'"
            )));
        }
        selected = Some(((*key).to_owned(), value));
    }
    Ok(selected)
}

/// Reject arguments outside the tool's documented set.
///
/// The published schemas already declare `additionalProperties: false`; this
/// enforces the same contract at execution time so an unexpected key cannot
/// ride along into an action it was never documented for. Non-object
/// argument payloads are left to the per-field extraction, which rejects
/// them with a message naming the missing required field. The reflected
/// message is redacted and length-bounded because the key is
/// caller-controlled text.
fn reject_unknown_arguments(
    args: &Value,
    allowed: &[&str],
    tool: &str,
    secrets: &SecretScope,
) -> HermesResult<()> {
    let Some(object) = args.as_object() else {
        return Ok(());
    };
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(ToolError::InvalidArguments(reflected_message(
                &format!("unknown argument '{key}' for tool '{tool}'"),
                secrets,
            ))
            .into());
        }
    }
    Ok(())
}

/// Resolve a job identifier from its documented aliases.
fn process_job_id(args: &Value) -> Result<String, ToolError> {
    let Some((key, value)) = select_alias(args, &["job_id", "id", "process_id"])? else {
        return Err(ToolError::InvalidArguments(
            "'job_id' must be a string".to_owned(),
        ));
    };
    let id = value
        .as_str()
        .ok_or_else(|| ToolError::InvalidArguments(format!("'{key}' must be a string")))?;
    validate_identifier(&key, id)?;
    Ok(id.to_owned())
}

fn poll_background(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
    let id = process_job_id(args)?;
    let snapshot = ctx
        .bg_processes
        .poll(ctx.session_id.as_str(), &id)
        .map_err(|error| redact_error(error, &ctx.secrets))?;
    Ok(render_poll(&snapshot, &ctx.secrets))
}

/// Clamp a requested log slice to the documented 64 KiB ceiling.
///
/// Zero is rejected (rather than silently defaulted) so a malformed request
/// never looks like a successful empty read, and excessive values are clamped
/// before the registry allocates a slice.
fn effective_log_limit(requested: Option<usize>) -> Result<usize, ToolError> {
    match requested {
        None => Ok(DEFAULT_LOG_LIMIT),
        Some(0) => Err(ToolError::InvalidArguments(
            "'limit' must be greater than zero".to_owned(),
        )),
        Some(limit) => Ok(limit.min(DEFAULT_LOG_LIMIT)),
    }
}

fn log_background(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
    let id = process_job_id(args)?;
    let offset = optional_usize(args, "offset")?.unwrap_or(0);
    let limit = effective_log_limit(optional_usize(args, "limit")?)?;
    let snapshot = ctx
        .bg_processes
        .log(ctx.session_id.as_str(), &id, offset, limit)
        .map_err(|error| redact_error(error, &ctx.secrets))?;
    Ok(render_log(&snapshot, &ctx.secrets))
}

async fn wait_background(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
    let id = process_job_id(args)?;
    let requested = optional_u64(args, "timeout_ms")?.unwrap_or(MAX_WAIT_TIMEOUT_MS);
    let timeout_ms = requested.clamp(MIN_WAIT_TIMEOUT_MS, MAX_WAIT_TIMEOUT_MS);
    let snapshot = ctx
        .bg_processes
        .wait(ctx.session_id.as_str(), &id, timeout_ms)
        .await
        .map_err(|error| redact_error(error, &ctx.secrets))?;
    Ok(render_wait(&snapshot, timeout_ms, &ctx.secrets))
}

async fn write_background(
    args: &Value,
    ctx: &ToolContext,
    submit: bool,
) -> HermesResult<ToolResult> {
    let id = process_job_id(args)?;
    let data = required_string(args, "data")?;
    let close_stdin = optional_bool(args, "close_stdin", false)?;
    let payload_len = data.len().saturating_add(usize::from(submit));
    if payload_len > MAX_STDIN_WRITE_BYTES {
        return Err(ToolError::InvalidArguments(format!(
            "process stdin data exceeds the {MAX_STDIN_WRITE_BYTES}-byte limit"
        ))
        .into());
    }
    validate_stdin_data(&data, submit)?;
    let payload = if submit { format!("{data}\n") } else { data };
    let snapshot = ctx
        .bg_processes
        .write(ctx.session_id.as_str(), &id, &payload, close_stdin)
        .await
        .map_err(|error| redact_error(error, &ctx.secrets))?;
    Ok(render_write(&snapshot, submit))
}

/// Reject stdin payloads that could smuggle binary, terminal-control, or
/// hidden Unicode bytes into a running child process.
///
/// Tab, newline, and carriage return remain accepted for `submit` because
/// they are the documented line-editing and TUI submission characters. Plain
/// `write` refuses newline and carriage return as well: interactive shells
/// and TTY line disciplines treat both as Enter, so a plain write must not
/// be able to submit a line on the caller's behalf. Invisible and
/// bidirectional format codepoints are refused in every mode.
fn validate_stdin_data(data: &str, submit: bool) -> Result<(), ToolError> {
    if data.contains('\0') {
        return Err(ToolError::InvalidArguments(
            "'data' must not contain NUL bytes".to_owned(),
        ));
    }
    if data
        .chars()
        .any(|character| character.is_control() && !matches!(character, '\t' | '\n' | '\r'))
    {
        return Err(ToolError::InvalidArguments(
            "'data' must not contain control characters other than tab, newline, and carriage return"
                .to_owned(),
        ));
    }
    if !submit && data.contains(['\n', '\r']) {
        return Err(ToolError::InvalidArguments(
            "'data' must not contain newline or carriage return in plain write mode; use submit to send a line"
                .to_owned(),
        ));
    }
    if data.chars().any(is_smuggled_unicode) {
        return Err(ToolError::InvalidArguments(
            "'data' must not contain invisible or bidirectional Unicode characters".to_owned(),
        ));
    }
    Ok(())
}

/// Whether a codepoint can hide content or smuggle line breaks past
/// character-level validation.
///
/// Covers the Unicode format (Cf), line-separator (Zl), and
/// paragraph-separator (Zp) classes used for invisible-character and
/// bidirectional-text smuggling: soft hyphen, combining grapheme joiner,
/// Arabic letter mark and Quranic/Hijri/Samaritan/Arabic-extension marks,
/// Mongolian vowel separator, zero-width and direction-marking ranges,
/// line and paragraph separators, bidi embedding and isolate controls,
/// word joiners, byte-order marks, interlinear annotations, Kharoshthi and
/// Kaithi editorial marks, Egyptian hieroglyph format controls, shorthand
/// format controls, Byzantine musical notation controls, and language-tag
/// characters.
fn is_smuggled_unicode(character: char) -> bool {
    matches!(
        character,
        '\u{00AD}'
            | '\u{034F}'
            | '\u{0600}'..='\u{0605}'
            | '\u{061C}'
            | '\u{06DD}'
            | '\u{070F}'
            | '\u{0890}'..='\u{0891}'
            | '\u{08E2}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200F}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{206F}'
            | '\u{110BD}'
            | '\u{110CD}'
            | '\u{13430}'..='\u{1343F}'
            | '\u{1BCA0}'..='\u{1BCA3}'
            | '\u{1D173}'..='\u{1D17A}'
            | '\u{E0001}'
            | '\u{E0020}'..='\u{E007F}'
            | '\u{FEFF}'
            | '\u{FFF9}'..='\u{FFFB}'
    )
}

fn close_background(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
    let id = process_job_id(args)?;
    let outcome = ctx
        .bg_processes
        .close(ctx.session_id.as_str(), &id)
        .map_err(|error| redact_error(error, &ctx.secrets))?;
    if let Some(outcome) = outcome {
        Ok(render_close(&outcome))
    } else {
        // The identifier is echoed in redacted, bounded form so an
        // unknown (attacker-chosen) id cannot reflect secret material.
        let reflected = reflected_id(&id, &ctx.secrets);
        Ok(ToolResult {
            output: format!("background process '{reflected}' was not found"),
            is_error: true,
            metadata: json!({
                "action": "close",
                "id": reflected,
                "removed": false
            }),
        })
    }
}

fn list_managed_background(ctx: &ToolContext) -> HermesResult<ToolResult> {
    let processes = ctx.bg_processes.list_for_session(ctx.session_id.as_str());
    render_background_list(&processes, &ctx.secrets, "list")
}

fn kill_managed_background(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
    let id = process_job_id(args)?;
    let killed = ctx
        .bg_processes
        .kill_for_session(&id, ctx.session_id.as_str())
        .map_err(|error| redact_error(error, &ctx.secrets))?;
    let reflected = reflected_id(&id, &ctx.secrets);
    let output = if killed {
        format!("killed background process {reflected}")
    } else {
        format!("background process '{reflected}' was not running or was not found")
    };
    Ok(ToolResult {
        output,
        is_error: !killed,
        metadata: json!({
            "action": "kill",
            "id": reflected,
            "killed": killed
        }),
    })
}

fn render_poll(snapshot: &ProcessPoll, secrets: &SecretScope) -> ToolResult {
    // Defense in depth: the registry bounds and redacts its own slices, but
    // the session scope is reapplied and the hard cap enforced locally so a
    // backend change can never leak a secret or an oversized body here. The
    // identifier is echoed unredacted because the registry mints it as a
    // fresh UUID rather than accepting caller text.
    let (output, clamped) = hard_capped_redacted_text(&snapshot.output, secrets);
    ToolResult {
        output,
        is_error: false,
        metadata: json!({
            "action": "poll",
            "id": snapshot.id,
            "state": process_state_name(snapshot.state),
            "exit_code": snapshot.exit_code,
            "output_bytes": snapshot.output_bytes,
            "captured_bytes": snapshot.captured_bytes,
            "captured_lines": snapshot.captured_lines,
            "total_bytes": snapshot.total_bytes,
            "capture_truncated": snapshot.capture_truncated,
            "truncated": snapshot.capture_truncated || clamped
        }),
    }
}

fn render_log(snapshot: &ProcessLog, secrets: &SecretScope) -> ToolResult {
    // The registry already bounds slices; re-bound locally so a backend change
    // can never expand this response past the documented 64 KiB ceiling.
    let mut output = Redactor::redact_text(&snapshot.output, Some(secrets));
    let redacted_len = output.len();
    let clamped = truncate_string_to_boundary(&mut output, snapshot.limit.min(DEFAULT_LOG_LIMIT));
    // When the local clamp shortened the slice, the registry cursor still
    // counts the dropped bytes, so the continuation offset is recomputed from
    // the bytes actually returned and pagination never silently skips data.
    // The slice is never empty after a clamp, so the cursor also always moves
    // forward instead of pinning the caller to the same offset.
    let next_offset = if clamped {
        Some(snapshot.offset.saturating_add(output.len()))
    } else {
        snapshot.next_offset
    };
    if clamped {
        // The cursor advanced by the returned data only; the counted notice
        // rides after it and never moves the continuation offset.
        let omitted = redacted_len.saturating_sub(output.len());
        output.push_str(&hermes_core::truncation_notice(
            omitted,
            redacted_len,
            "OUTPUT",
            "bytes",
        ));
    }
    ToolResult {
        output,
        is_error: false,
        metadata: json!({
            "action": "log",
            "id": snapshot.id,
            "state": process_state_name(snapshot.state),
            "exit_code": snapshot.exit_code,
            "offset": snapshot.offset,
            "limit": snapshot.limit,
            "next_offset": next_offset,
            "captured_bytes": snapshot.captured_bytes,
            "captured_lines": snapshot.captured_lines,
            "total_bytes": snapshot.total_bytes,
            "truncated": snapshot.truncated || clamped
        }),
    }
}

fn render_wait(snapshot: &ProcessWait, timeout_ms: u64, secrets: &SecretScope) -> ToolResult {
    let (output, clamped) = hard_capped_redacted_text(&snapshot.output, secrets);
    ToolResult {
        output,
        is_error: false,
        metadata: json!({
            "action": "wait",
            "id": snapshot.id,
            "state": process_state_name(snapshot.state),
            "exit_code": snapshot.exit_code,
            "timed_out": snapshot.timed_out,
            "timeout_ms": timeout_ms,
            "output_bytes": snapshot.output_bytes,
            "captured_bytes": snapshot.captured_bytes,
            "captured_lines": snapshot.captured_lines,
            "total_bytes": snapshot.total_bytes,
            "capture_truncated": snapshot.capture_truncated,
            "truncated": snapshot.capture_truncated || clamped
        }),
    }
}

fn render_write(snapshot: &ProcessWrite, submitted: bool) -> ToolResult {
    ToolResult {
        output: format!(
            "wrote {} bytes to background process {} stdin{}",
            snapshot.bytes_written,
            snapshot.id,
            if snapshot.stdin_closed {
                " and closed it"
            } else {
                ""
            }
        ),
        is_error: false,
        metadata: json!({
            "action": if submitted { "submit" } else { "write" },
            "id": snapshot.id,
            "bytes_written": snapshot.bytes_written,
            "stdin_closed": snapshot.stdin_closed,
            "submitted": submitted
        }),
    }
}

fn render_close(outcome: &ProcessClose) -> ToolResult {
    ToolResult {
        output: format!("closed background process {}", outcome.id),
        is_error: false,
        metadata: json!({
            "action": "close",
            "id": outcome.id,
            "state": process_state_name(outcome.state),
            "was_running": outcome.was_running,
            "killed": outcome.killed,
            "removed": true
        }),
    }
}

const fn process_state_name(state: ProcessState) -> &'static str {
    match state {
        ProcessState::Running => "running",
        ProcessState::Exited { .. } => "exited",
        ProcessState::TimedOut => "timed_out",
        ProcessState::Killed => "killed",
    }
}

/// Reject command/environment/working-directory arguments that have no meaning
/// for job management.
fn reject_unused_execution_arguments(args: &Value, action: &str) -> HermesResult<()> {
    for key in ["command", "env", "cwd", "workdir"] {
        if args.get(key).is_some_and(|value| !value.is_null()) {
            return Err(ToolError::InvalidArguments(format!(
                "'{key}' is not valid for terminal action '{action}'"
            ))
            .into());
        }
    }
    Ok(())
}

/// Effective per-request timeout and combined output bounds for one invocation.
#[derive(Debug, Clone, Copy)]
struct RequestLimits {
    default_timeout_secs: u64,
    max_timeout_secs: u64,
    max_output_bytes: usize,
}

/// Resolve a backend's configured timeout ceiling, failing closed on zero.
///
/// A zero ceiling means the deadline was disabled or misconfigured, and
/// clamping it to one second would silently mask that by inventing a
/// budget the operator never set, so it is rejected before any clamping.
/// Ceilings above the workspace-wide maximum are capped.
fn effective_max_timeout_secs(raw_max: u64) -> HermesResult<u64> {
    if raw_max == 0 {
        return Err(ToolError::InvalidArguments(
            "configured execution limits must be greater than zero".to_owned(),
        )
        .into());
    }
    Ok(raw_max.clamp(1, MAX_TIMEOUT_SECS))
}

/// Execute one command through the configured foreground terminal backend.
///
/// An omitted `timeout_secs` resolves to [`DEFAULT_FOREGROUND_TIMEOUT_SECS`]
/// clamped to the backend maximum rather than the maximum itself, so one
/// runaway command cannot occupy the session for the whole configured
/// ceiling. Explicit timeouts are still honored up to that maximum.
///
/// Backend errors and the rendered output are redacted with the request's own
/// scope, so values the request supplied through `env` cannot come back
/// unredacted.
async fn run_foreground(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
    let fg_max = effective_max_timeout_secs(ctx.terminal.max_timeout_secs())?;
    let limits = RequestLimits {
        default_timeout_secs: DEFAULT_FOREGROUND_TIMEOUT_SECS.min(fg_max),
        max_timeout_secs: fg_max,
        max_output_bytes: ctx
            .terminal
            .max_output_bytes()
            .map_or(HARD_MAX_OUTPUT_BYTES, |limit| {
                limit.min(HARD_MAX_OUTPUT_BYTES)
            }),
    };
    let request = build_request(args, ctx, limits)?;
    if ctx.terminal.kind() != TerminalBackendKind::Local && !request.env.is_empty() {
        return Err(HermesError::Security(
            "custom environment variables are only supported on the local terminal backend; refusing to pass them to a host CLI wrapper".to_owned(),
        ));
    }
    // The backend is handed the request scope so it can redact request-`env`
    // values internally; the same scope and the short sensitive values it
    // cannot hold redact whatever it returns or fails with.
    let redaction = RequestRedaction::from_request(ctx, &request);
    let output = ctx
        .terminal
        .execute(&request)
        .await
        .map_err(|error| redaction.redact_error(error))?;
    let (rendered, render_truncated) = render_exec_output(
        &output,
        &redaction.secrets,
        &redaction.short_sensitive_values,
    );
    Ok(ToolResult {
        output: rendered,
        is_error: output.exit_code != 0 || output.timed_out,
        metadata: json!({
            "action": "run",
            "exit_code": output.exit_code,
            "duration_ms": output.duration_ms,
            "truncated": output.truncated || render_truncated,
            "timed_out": output.timed_out
        }),
    })
}

/// Spawn a managed background process and return its identifier.
///
/// The request's own scope (session secrets plus the sensitive values this
/// request supplied through `env`) travels with it into the registry, which
/// redacts the recorded command, working directory, and captured output, and
/// also redacts anything the spawn fails with here.
fn start_background(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
    let terminal_output_cap = ctx
        .terminal
        .max_output_bytes()
        .map_or(HARD_MAX_OUTPUT_BYTES, |limit| {
            limit.min(HARD_MAX_OUTPUT_BYTES)
        });
    // Background jobs are spawned by the registry, so its configured ceiling
    // (not the foreground terminal backend's) is the effective per-job limit.
    let bg_max = effective_max_timeout_secs(ctx.bg_processes.max_timeout_secs())?;
    let bg_default = ctx.bg_processes.default_timeout_secs().clamp(1, bg_max);
    let limits = RequestLimits {
        default_timeout_secs: bg_default,
        max_timeout_secs: bg_max,
        max_output_bytes: ctx
            .bg_processes
            .default_max_output_bytes()
            .min(terminal_output_cap),
    };
    let pipe_stdin = optional_bool(args, "stdin", false)?;
    let request = build_request(args, ctx, limits)?;
    let timeout_secs = request.timeout_secs.unwrap_or(bg_default).min(bg_max);
    let redaction = RequestRedaction::from_request(ctx, &request);
    let id = ctx
        .bg_processes
        .spawn_for_session_with_stdin(request, ctx.session_id.as_str(), pipe_stdin)
        .map_err(|error| redaction.redact_error(error))?;
    Ok(ToolResult {
        // The registry mints job identifiers itself as fresh UUIDs, never
        // from caller text, so echoing this one back needs no redaction;
        // caller-supplied identifiers are always routed through
        // `reflected_id` instead.
        output: format!("started background process {id}"),
        is_error: false,
        metadata: json!({
            "action": "bg_start",
            "id": id,
            "stdin": pipe_stdin,
            "timeout_secs": timeout_secs,
            "max_timeout_secs": bg_max
        }),
    })
}

/// List the caller's managed background process snapshots as bounded JSON.
///
/// The registry redacts a job's command, working directory, and captured
/// output with the scope of the request that spawned it, so values supplied
/// through that request's `env` are already redacted here. The session scope
/// applied below is a second, independent pass for the secrets every turn of
/// this session shares.
fn list_background(ctx: &ToolContext) -> HermesResult<ToolResult> {
    let processes = ctx.bg_processes.list_for_session(ctx.session_id.as_str());
    render_background_list(&processes, &ctx.secrets, "bg_list")
}

/// Serialize a bounded, redacted background job list.
///
/// At most [`MAX_LISTED_JOBS`] jobs are echoed and each command/preview is
/// truncated on a UTF-8 boundary. Every entry is encoded exactly once in its
/// final pretty-printed form while the serialized byte budget is tracked
/// linearly, so listing a large registry costs work proportional to the
/// response rather than re-serializing the list per dropped entry. Whole
/// trailing entries stop cleanly once [`MAX_LIST_OUTPUT_BYTES`] is exhausted
/// and the summary fields report every omission.
fn render_background_list(
    processes: &[BackgroundProcessInfo],
    secrets: &SecretScope,
    action: &str,
) -> HermesResult<ToolResult> {
    let count = processes.len();
    // Surface active jobs first and then the most recently started jobs. Both
    // the job cap and the byte budget drop entries from the tail, so this
    // ordering keeps running jobs and the newest snapshots from being hidden
    // behind stale completed jobs when either cap triggers.
    let mut ordered: Vec<&BackgroundProcessInfo> = processes.iter().collect();
    ordered.sort_by(|left, right| {
        let left_running = matches!(left.state, ProcessState::Running);
        let right_running = matches!(right.state, ProcessState::Running);
        right_running
            .cmp(&left_running)
            .then_with(|| right.started_at.cmp(&left.started_at))
            .then_with(|| right.id.cmp(&left.id))
    });
    let mut listed: Vec<String> = Vec::with_capacity(count.min(MAX_LISTED_JOBS));
    let mut text_truncated = false;
    let mut budget = MAX_LIST_OUTPUT_BYTES.saturating_sub(LIST_ENVELOPE_RESERVE);
    for info in ordered.into_iter().take(MAX_LISTED_JOBS) {
        let (job, job_truncated) = bounded_background_job(info, secrets);
        text_truncated |= job_truncated;
        // Encode one entry pretty-printed at its position in the serialized
        // `processes` array; its length plus the separating comma and
        // newline is the exact budget it will consume.
        let encoded = indented_list_entry(&serde_json::to_string_pretty(&job)?);
        let separator = if listed.is_empty() { 0 } else { ",\n".len() };
        let cost = encoded.len() + separator;
        if cost > budget {
            break;
        }
        budget -= cost;
        listed.push(encoded);
    }
    // `listed` is always a prefix of the priority-ordered jobs and holds at
    // most MAX_LISTED_JOBS entries, so this is the exact number of jobs the
    // response omits.
    let omitted_count = count.saturating_sub(listed.len());
    let truncated = text_truncated || omitted_count > 0;
    let listed_count = listed.len();
    let entries = if listed.is_empty() {
        "[]".to_owned()
    } else {
        format!("[\n    {}\n  ]", listed.join(",\n"))
    };
    let output = format!(
        "{{\n  \"count\": {count},\n  \"listed\": {listed_count},\n  \"omitted_count\": {omitted_count},\n  \"processes\": {entries},\n  \"truncated\": {truncated}\n}}"
    );
    Ok(ToolResult {
        output,
        is_error: false,
        metadata: json!({
            "action": action,
            "count": count,
            "listed": listed_count,
            "truncated": truncated,
            "omitted_count": omitted_count,
        }),
    })
}

/// Render one pretty-printed entry at its position inside the serialized
/// `processes` array of a list response.
fn indented_list_entry(pretty: &str) -> String {
    let mut indented = String::with_capacity(pretty.len() + 8);
    for (index, line) in pretty.lines().enumerate() {
        if index > 0 {
            indented.push('\n');
        }
        indented.push_str("    ");
        indented.push_str(line);
    }
    indented
}

/// Clone one job snapshot with redacted, UTF-8-bounded echoed strings.
///
/// The registry redacted `command`, `output_preview`, and `cwd` with the
/// spawning request's scope - including the sensitive values that request
/// supplied through `env` - before it stored them, so this pass only adds the
/// caller's session scope and the UTF-8-bounded truncation.
fn bounded_background_job(
    info: &BackgroundProcessInfo,
    secrets: &SecretScope,
) -> (BackgroundProcessInfo, bool) {
    let mut job = info.clone();
    let (command, command_truncated) =
        bounded_redacted_text(&info.command, MAX_JOB_COMMAND_BYTES, secrets);
    let (preview, preview_truncated) =
        bounded_redacted_text(&info.output_preview, MAX_JOB_PREVIEW_BYTES, secrets);
    let cwd_display = info.cwd.to_string_lossy();
    let (cwd, cwd_truncated) = bounded_redacted_text(&cwd_display, MAX_JOB_CWD_BYTES, secrets);
    job.command = command;
    job.output_preview = preview;
    job.cwd = PathBuf::from(cwd);
    (job, command_truncated || preview_truncated || cwd_truncated)
}

/// Redact a string before truncating it so a secret is never bisected into a
/// partially redacted echo.
fn bounded_redacted_text(text: &str, max_bytes: usize, secrets: &SecretScope) -> (String, bool) {
    bounded_request_redacted_text(text, max_bytes, secrets, &[])
}

/// Redact a captured stream, then enforce the 1 MiB hard cap keeping both
/// ends of the text around a visible, counted notice.
///
/// The registry is expected to bound its own slices; this local clamp only
/// fires on a backend change, and when it does the subprocess output is
/// announced as cut instead of silently losing its middle.
fn hard_capped_redacted_text(text: &str, secrets: &SecretScope) -> (String, bool) {
    let redacted = redact_request_text(text, secrets, &[]);
    if redacted.len() <= HARD_MAX_OUTPUT_BYTES {
        return (redacted, false);
    }
    (
        hermes_core::elide_long_bytes(&redacted, HARD_MAX_OUTPUT_BYTES, "OUTPUT"),
        true,
    )
}

/// Redact a string with both the request scope and its short sensitive values
/// before truncating it.
fn bounded_request_redacted_text(
    text: &str,
    max_bytes: usize,
    secrets: &SecretScope,
    short_sensitive_values: &[String],
) -> (String, bool) {
    let redacted = redact_request_text(text, secrets, short_sensitive_values);
    let (bounded, truncated) = truncate_utf8(&redacted, max_bytes);
    (bounded.to_owned(), truncated)
}

/// Redact text with a request scope, then scrub the 4- and 5-byte sensitive
/// request-`env` values [`SecretScope`] cannot hold.
fn redact_request_text(
    text: &str,
    secrets: &SecretScope,
    short_sensitive_values: &[String],
) -> String {
    let redacted = Redactor::redact_text(text, Some(secrets));
    redact_short_sensitive_values(&redacted, short_sensitive_values)
}

/// Replace every short sensitive value occurrence with one placeholder,
/// preserving already-redacted spans.
///
/// Four- and five-byte values are too short for [`SecretScope`] but are still
/// secret material under a sensitive name, so they are matched on the original
/// text and coalesced into maximal intervals. A value occurring inside an
/// existing `[REDACTED]` placeholder is ignored; a value overlapping one
/// expands to cover the whole placeholder, so the pass can never corrupt a
/// redaction into a partially readable token.
fn redact_short_sensitive_values(text: &str, values: &[String]) -> String {
    const PLACEHOLDER: &str = "[REDACTED]";
    if values.is_empty() {
        return text.to_owned();
    }
    let placeholders = text
        .match_indices(PLACEHOLDER)
        .map(|(start, placeholder)| (start, start.saturating_add(placeholder.len())))
        .collect::<Vec<_>>();
    let mut spans = Vec::new();
    for value in values {
        if value.is_empty() {
            continue;
        }
        for (match_start, matched) in text.match_indices(value.as_str()) {
            let match_end = match_start.saturating_add(matched.len());
            if placeholders
                .iter()
                .any(|&(start, end)| match_start >= start && match_end <= end)
            {
                continue;
            }
            let mut start = match_start;
            let mut end = match_end;
            for &(placeholder_start, placeholder_end) in &placeholders {
                if start < placeholder_end && placeholder_start < end {
                    start = start.min(placeholder_start);
                    end = end.max(placeholder_end);
                }
            }
            spans.push((start, end));
        }
    }
    if spans.is_empty() {
        return text.to_owned();
    }
    spans.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (start, end) in spans {
        if let Some((_, previous_end)) = merged.last_mut()
            && start <= *previous_end
        {
            *previous_end = (*previous_end).max(end);
        } else {
            merged.push((start, end));
        }
    }
    let mut redacted = String::with_capacity(text.len());
    let mut cursor = 0_usize;
    for (start, end) in merged {
        let Some(prefix) = text.get(cursor..start) else {
            continue;
        };
        redacted.push_str(prefix);
        redacted.push_str(PLACEHOLDER);
        cursor = end;
    }
    if let Some(tail) = text.get(cursor..) {
        redacted.push_str(tail);
    }
    redacted
}

/// Redact one caller-supplied identifier before echoing it back.
///
/// The result is also bounded to the identifier length limit: redaction can
/// replace a short secret with a longer placeholder, so an unbounded echo
/// would let a crafted identifier expand past the documented size.
fn reflected_id(id: &str, secrets: &SecretScope) -> String {
    bounded_redacted_text(id, MAX_JOB_ID_BYTES, secrets).0
}

/// Redact a message fragment and bound its length before it is echoed to
/// the caller.
fn reflected_message(message: &str, secrets: &SecretScope) -> String {
    bounded_redacted_text(message, MAX_ERROR_REFLECT_BYTES, secrets).0
}

/// Redact a message fragment with the request scope and its short sensitive
/// environment values, then bound it before echoing.
fn reflected_request_message(
    message: &str,
    secrets: &SecretScope,
    short_sensitive_values: &[String],
) -> String {
    bounded_request_redacted_text(
        message,
        MAX_ERROR_REFLECT_BYTES,
        secrets,
        short_sensitive_values,
    )
    .0
}

/// Redact every string-carrying error payload while preserving its category.
///
/// Lower layers reflect caller-supplied identifiers and paths inside their
/// not-found, validation, and I/O messages; routing those errors through the
/// session scope keeps secret material from leaking back through an error
/// path. I/O errors are rebuilt with a redacted message because their
/// payload is otherwise passed through verbatim by every layer above them.
fn redact_error(error: HermesError, secrets: &SecretScope) -> HermesError {
    map_error_messages(error, |message| reflected_message(message, secrets))
}

/// Redact every string-carrying error payload with a request's scope and its
/// short sensitive environment values.
///
/// The value scrubber runs on a per-error basis because a four- or five-byte
/// token cannot be registered in [`SecretScope`] for text redaction.
fn redact_request_error(
    error: HermesError,
    secrets: &SecretScope,
    short_sensitive_values: &[String],
) -> HermesError {
    map_error_messages(error, |message| {
        reflected_request_message(message, secrets, short_sensitive_values)
    })
}

fn map_error_messages(error: HermesError, redact: impl Fn(&str) -> String) -> HermesError {
    match error {
        HermesError::Config(message) => HermesError::Config(redact(&message)),
        HermesError::Serialization(message) => HermesError::Serialization(redact(&message)),
        HermesError::NotFound(message) => HermesError::NotFound(redact(&message)),
        HermesError::Security(message) => HermesError::Security(redact(&message)),
        HermesError::Provider(message) => HermesError::Provider(redact(&message)),
        HermesError::Tool(message) => HermesError::Tool(redact(&message)),
        HermesError::Storage(message) => HermesError::Storage(redact(&message)),
        HermesError::Conflict(message) => HermesError::Conflict(redact(&message)),
        HermesError::Protocol(message) => HermesError::Protocol(redact(&message)),
        HermesError::Validation(message) => HermesError::Validation(redact(&message)),
        HermesError::Cancelled(message) => HermesError::Cancelled(redact(&message)),
        HermesError::Timeout(message) => HermesError::Timeout(redact(&message)),
        HermesError::Io(error) => HermesError::Io(std::io::Error::new(
            error.kind(),
            redact(&error.to_string()),
        )),
    }
}

/// Truncate `text` to at most `max_bytes` without splitting a UTF-8 character.
fn truncate_utf8(text: &str, max_bytes: usize) -> (&str, bool) {
    if text.len() <= max_bytes {
        return (text, false);
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    (&text[..end], true)
}

/// In-place variant of [`truncate_utf8`] returning whether it removed bytes.
///
/// A non-empty input always keeps at least one complete character: a limit
/// below the first character's width would otherwise zero out the slice and,
/// in paginated reads, pin the continuation cursor to the same offset
/// forever. The preserved character may exceed `max_bytes` by a few bytes,
/// which keeps every slice bounded by one character past the limit.
fn truncate_string_to_boundary(text: &mut String, max_bytes: usize) -> bool {
    if text.len() <= max_bytes {
        return false;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    if end == 0 {
        // The limit falls inside the first character; keep that whole
        // character so the result is non-empty and offsets still advance.
        end = text.chars().next().map_or(0, char::len_utf8);
    }
    text.truncate(end);
    true
}

/// Request termination of a managed background process.
fn kill_background(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
    let id = required_string_or_alias(args, "id", "process_id")?;
    let killed = ctx
        .bg_processes
        .kill_for_session(&id, ctx.session_id.as_str())
        .map_err(|error| redact_error(error, &ctx.secrets))?;
    // The caller-chosen identifier is echoed only in redacted form so an
    // unknown id cannot reflect secret material back to the caller.
    let reflected = reflected_id(&id, &ctx.secrets);
    let output = if killed {
        format!("killed background process {reflected}")
    } else {
        format!("background process '{reflected}' was not running or was not found")
    };
    Ok(ToolResult {
        output,
        is_error: !killed,
        metadata: json!({
            "action": "bg_kill",
            "id": reflected,
            "killed": killed
        }),
    })
}

/// Build a normalized terminal request from model arguments.
///
/// Argument order matters for redaction: `command` is validated first, then
/// `env` is parsed so the sensitive values it carries can be registered in the
/// request's redaction scope *before* the working directory is resolved, and
/// only then is `cwd` resolved. Values too short for [`SecretScope`]
/// redaction are collected separately so they scrub the same `cwd` errors. A
/// `cwd` error therefore never echoes a value that arrived through `env`, and
/// the scope attached to the request keeps redacting those values in every
/// later error, preview, and job snapshot.
fn build_request(
    args: &Value,
    ctx: &ToolContext,
    limits: RequestLimits,
) -> HermesResult<ExecRequest> {
    // Fail closed on a misconfigured context: a zero ceiling must never
    // silently disable output bounding or the execution deadline.
    if limits.max_timeout_secs == 0 || limits.max_output_bytes == 0 {
        return Err(ToolError::InvalidArguments(
            "configured execution limits must be greater than zero".to_owned(),
        )
        .into());
    }
    let command = required_string(args, "command")?;
    if command.trim().is_empty() {
        return Err(ToolError::InvalidArguments("'command' must not be empty".to_owned()).into());
    }
    if command.len() > MAX_COMMAND_BYTES {
        return Err(ToolError::InvalidArguments(format!(
            "'command' exceeds the {MAX_COMMAND_BYTES}-byte limit"
        ))
        .into());
    }
    let env = parse_env(args, &ctx.secrets)?;
    let secrets = request_secret_scope(ctx, &env);
    let short_sensitive_values = short_sensitive_env_values(&env);
    let (cwd, cwd_fd) = resolve_cwd(args, ctx, &secrets, &short_sensitive_values)?;
    let raw_timeout_secs = optional_u64(args, "timeout_secs")?;
    if raw_timeout_secs == Some(0) {
        return Err(ToolError::InvalidArguments(
            "'timeout_secs' must be greater than zero".to_owned(),
        )
        .into());
    }
    let timeout_cap = limits.max_timeout_secs.clamp(1, MAX_TIMEOUT_SECS);
    let default_timeout = limits.default_timeout_secs.clamp(1, timeout_cap);
    let timeout_secs =
        Some(raw_timeout_secs.map_or(default_timeout, |value| value.clamp(1, timeout_cap)));
    let raw_max_output_bytes = optional_usize(args, "max_output_bytes")?;
    if raw_max_output_bytes == Some(0) {
        return Err(ToolError::InvalidArguments(
            "'max_output_bytes' must be greater than zero".to_owned(),
        )
        .into());
    }
    let output_cap = limits.max_output_bytes.min(HARD_MAX_OUTPUT_BYTES);
    let max_output_bytes =
        Some(raw_max_output_bytes.map_or(output_cap, |value| value.min(output_cap)));
    Ok(ExecRequest {
        command,
        cwd,
        timeout_secs,
        env,
        max_output_bytes,
        cwd_fd,
        secrets: Some(secrets),
    })
}

/// Pick the redaction scope one request runs under.
///
/// Returns the session scope unchanged when the request carries no `env`, and
/// otherwise a clone of it extended with every sensitive request-`env` value.
/// The clone matters: the session scope is shared by every turn in the
/// process, so registering request values in place would both leak them across
/// requests and let a later request shadow a session secret. Synthetic keys are
/// used for the same reason - an environment name supplied by the caller must
/// never replace a session secret stored under that name, which would
/// un-redact the session value while the request runs. A synthetic key is only
/// chosen when the clone does not already hold it, so a session secret named
/// `HERMES_REQUEST_ENV_0` survives and the request value moves to the next
/// free index.
///
/// Only values the redactor can safely remove from free text are registered
/// (at least [`MIN_REDACTABLE_SECRET_BYTES`] and free of NUL bytes), and only
/// when the name or the value marks them as sensitive. Registering every
/// `env` value would redact ordinary echoed output such as `MODE=production`.
fn request_secret_scope(ctx: &ToolContext, env: &BTreeMap<String, String>) -> Arc<SecretScope> {
    if env.is_empty() {
        return Arc::clone(&ctx.secrets);
    }
    let mut scope = (*ctx.secrets).clone();
    let mut registered = 0_usize;
    for (key, value) in env {
        if !is_sensitive_env_key(key) && !has_sensitive_env_value(value) {
            continue;
        }
        if value.len() < MIN_REDACTABLE_SECRET_BYTES || value.contains('\0') {
            continue;
        }
        let Some((synthetic, next_index)) = free_synthetic_secret_key(&scope, registered) else {
            // Every representable index is already occupied by a session
            // secret; skipping this value is safer than overwriting one.
            continue;
        };
        if scope.set(&synthetic, value.as_str()).is_ok() {
            registered = next_index;
        }
    }
    Arc::new(scope)
}

/// Find an unused synthetic secret key at or after `start`.
///
/// Returns the key text and the next index a later call should start from.
/// The loop checks the scope's exact read method so an explicitly stored empty
/// value also counts as occupied; overwriting it would remove a session entry
/// from [`SecretScope::redaction_values`].
fn free_synthetic_secret_key(scope: &SecretScope, start: usize) -> Option<(String, usize)> {
    let mut index = start;
    loop {
        let candidate = format!("HERMES_REQUEST_ENV_{index}");
        if scope.get_respecting_empty(&candidate).is_none() {
            return Some((candidate, index.saturating_add(1)));
        }
        index = index.checked_add(1)?;
    }
}

/// Collect 4- and 5-byte request-`env` values whose name or shape marks them
/// as sensitive.
///
/// [`SecretScope`] deliberately ignores values below
/// [`MIN_REDACTABLE_SECRET_BYTES`], so these values are scrubbed directly from
/// request-scoped errors and rendered output. Longer values stay in the scope;
/// shorter values are too ambiguous to redact safely.
fn short_sensitive_env_values(env: &BTreeMap<String, String>) -> Vec<String> {
    let mut values = Vec::new();
    for (key, value) in env {
        if !is_sensitive_env_key(key) && !has_sensitive_env_value(value) {
            continue;
        }
        if !(MIN_SHORT_SENSITIVE_SECRET_BYTES..MIN_REDACTABLE_SECRET_BYTES).contains(&value.len())
            || value.contains('\0')
        {
            continue;
        }
        values.push(value.clone());
    }
    values.sort_by(|left, right| right.len().cmp(&left.len()).then_with(|| left.cmp(right)));
    values.dedup();
    values
}

/// Whether `key` names an environment entry whose value is secret material,
/// matching the rule the terminal backend applies to `ExecRequest.env` before
/// it redacts captured output.
fn is_sensitive_env_key(key: &str) -> bool {
    const MARKERS: &[&str] = &[
        "SECRET",
        "TOKEN",
        "KEY",
        "PASS",
        "PWD",
        "AUTH",
        "CRED",
        "COOKIE",
        "BEARER",
        "PRIVATE",
        "SIGNING",
        "ENCRYPT",
        "JWT",
        "DSN",
        "CERT",
        "WEBHOOK",
        "OAUTH",
        "SESSION",
        "DATABASE_URL",
        "DB_URL",
        "REDIS_URL",
        "MONGO",
        "POSTGRES",
        "MYSQL",
        "AMQP",
        "CONN_STR",
        "CONNECTION_STRING",
        "PIN",
        "OTP",
        "SEED",
        "MNEMONIC",
        "RECOVERY",
        "LICENSE",
        "SIGNATURE",
        "HMAC",
        "SALT",
        "PEPPER",
    ];

    let normalized = key.to_ascii_uppercase();
    // `PWD` and `OLDPWD` are shell working directories, not passwords.
    if matches!(normalized.as_str(), "PWD" | "OLDPWD") {
        return false;
    }
    hermes_core::is_known_env_secret_key(key)
        || MARKERS.iter().any(|marker| normalized.contains(marker))
}

/// Whether `value` carries a credential shape regardless of the name it
/// arrived under, mirroring the terminal backend's value heuristic.
fn has_sensitive_env_value(value: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "sk-",
        "ghp_",
        "github_pat_",
        "gho_",
        "ghu_",
        "ghs_",
        "ghr_",
        "glpat-",
        "xox",
        "akia",
        "asia",
        "aiza",
        "eyj",
        "bearer ",
        "-----begin ",
    ];

    let normalized = value.trim_start().to_ascii_lowercase();
    PREFIXES.iter().any(|prefix| normalized.starts_with(prefix))
        || (normalized.contains("://") && normalized.contains('@'))
}

/// The redaction scope attached to `request`, falling back to the session
/// scope when a backend handed the caller an unscoped request.
fn request_redaction_scope(ctx: &ToolContext, request: &ExecRequest) -> Arc<SecretScope> {
    request
        .secrets
        .clone()
        .unwrap_or_else(|| Arc::clone(&ctx.secrets))
}

/// Everything needed to redact text produced for one request.
///
/// The scope covers the session secrets and every request-`env` value long
/// enough for [`SecretScope`]; the separate list carries sensitive four- and
/// five-byte values that scope cannot store.
struct RequestRedaction {
    secrets: Arc<SecretScope>,
    short_sensitive_values: Vec<String>,
}

impl RequestRedaction {
    /// Build the redaction inputs for one already-resolved request.
    fn from_request(ctx: &ToolContext, request: &ExecRequest) -> Self {
        Self {
            secrets: request_redaction_scope(ctx, request),
            short_sensitive_values: short_sensitive_env_values(&request.env),
        }
    }

    fn redact_error(&self, error: HermesError) -> HermesError {
        redact_request_error(error, &self.secrets, &self.short_sensitive_values)
    }
}

/// Extract the optional working directory from `cwd` or its `workdir` alias.
///
/// Supplying both keys is rejected. Explicit `null` counts as omitted, and a
/// non-string value is rejected under whichever key supplied it. Accepted
/// paths must already be trimmed, must not contain NUL or control bytes,
/// and must not use a drive-letter, share, or device path prefix, so the
/// lexical shape is confined before any filesystem call.
fn resolve_optional_cwd(args: &Value) -> Result<Option<String>, ToolError> {
    let cwd = args.get("cwd").filter(|value| !value.is_null());
    let workdir = args.get("workdir").filter(|value| !value.is_null());
    if cwd.is_some() && workdir.is_some() {
        return Err(ToolError::InvalidArguments(
            "specify only one of 'cwd' or 'workdir'".to_owned(),
        ));
    }
    let (key, value) = match (cwd, workdir) {
        (Some(value), None) => ("cwd", value),
        (None, Some(value)) => ("workdir", value),
        // Supplying both is rejected above; both absent means no directory.
        _ => return Ok(None),
    };
    let path = value
        .as_str()
        .ok_or_else(|| ToolError::InvalidArguments(format!("'{key}' must be a string")))?;
    validate_working_directory_argument(key, path)?;
    Ok(Some(path.to_owned()))
}

/// Validate one caller-supplied working directory argument.
///
/// The path is validated lexically, before any filesystem call, so a
/// drive-prefixed, UNC, or device-namespace spelling is refused here rather
/// than being resolved first and checked afterwards.
fn validate_working_directory_argument(key: &str, path: &str) -> Result<(), ToolError> {
    if path.trim().is_empty() {
        return Err(ToolError::InvalidArguments(format!(
            "'{key}' must not be empty"
        )));
    }
    if path.contains('\0') {
        return Err(ToolError::InvalidArguments(format!(
            "'{key}' must not contain NUL bytes"
        )));
    }
    if path.chars().any(char::is_control) {
        return Err(ToolError::InvalidArguments(format!(
            "'{key}' must not contain control characters"
        )));
    }
    if path.chars().any(is_smuggled_unicode) {
        return Err(ToolError::InvalidArguments(format!(
            "'{key}' must not contain invisible or bidirectional Unicode characters"
        )));
    }
    if path.trim() != path {
        return Err(ToolError::InvalidArguments(format!(
            "'{key}' must not have leading or trailing whitespace"
        )));
    }
    if is_unconfined_path_spelling(path) {
        return Err(ToolError::InvalidArguments(format!(
            "'{key}' must not use a drive-letter, share, or device path prefix"
        )));
    }
    Ok(())
}

/// Whether a path's leading bytes detach it from workspace-relative
/// traversal.
///
/// A single ASCII letter followed by a colon names a drive, including
/// drive-relative spellings such as `C:target`; a leading backslash names a
/// UNC share (`\\server\share`), a device namespace (`\\?\`, `\\.\`), or the
/// root of the current drive; a doubled forward slash is the
/// forward-separator spelling of the same UNC and device prefixes. None of
/// these can be judged relative to a workspace root, so they are rejected
/// on every platform, before any filesystem call, rather than being
/// resolved and inspected first.
fn is_unconfined_path_spelling(path: &str) -> bool {
    let bytes = path.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    // A leading backslash covers UNC shares, device namespaces, and the
    // current drive's root directory.
    if bytes[0] == b'\\' {
        return true;
    }
    // A one-letter drive prefix marks both absolute (`C:\target`) and
    // drive-relative (`C:target`) spellings.
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return true;
    }
    bytes.starts_with(b"//")
}

/// Whether `target` resolves lexically to `root` or a descendant of it,
/// without touching the filesystem.
///
/// An absolute target must be a lexical descendant of the root; a relative
/// target is walked component by component with `..` applied against the
/// tracked depth, so a path that climbs above the root is refused. Rooted
/// or drive-prefixed relative spellings (`\dir`, `C:dir`) name the root of
/// the current drive rather than the workspace and are refused as well.
#[cfg(any(not(unix), test))]
fn lexically_within(root: &Path, target: &Path) -> bool {
    use std::path::Component;

    let target = if target.is_absolute() {
        match target.strip_prefix(root) {
            Ok(relative) => relative,
            Err(_) => return false,
        }
    } else {
        target
    };
    let mut depth = 0_usize;
    for component in target.components() {
        match component {
            Component::CurDir => {}
            Component::Normal(_) => {
                depth += 1;
            }
            Component::ParentDir => {
                if depth == 0 {
                    return false;
                }
                depth -= 1;
            }
            Component::RootDir | Component::Prefix(_) => return false,
        }
    }
    true
}

/// Resolve and validate the command working directory.
///
/// Remote isolation backends never receive a host working directory (explicit
/// `cwd`/`workdir` arguments are rejected, and an omitted directory is dropped
/// to `None`). On Unix local backends, the directory is opened
/// descriptor-relative via [`hermes_security::PathPolicy::open_dir`] with
/// `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`, which resolves every component
/// without following symlinks; the default workspace root flows through the
/// same validated path. On Linux the opened descriptor additionally pins
/// `spawn()` through `/proc/self/fd`, so a path swapped between validation
/// and execution cannot redirect the child. On other Unix platforms the
/// child working directory can only be set from a path rather than the
/// opened directory handle, so the validated path is handed over unpinned:
/// traversal symlinks are still refused at validation time, but a
/// concurrent rename or replacement of the validated directory between
/// validation and `spawn()` remains possible. On other platforms the
/// workspace root and the requested directory are both validated lexically
/// and through [`hermes_security::PathPolicy::check_read`] plus a no-follow
/// metadata inspection that refuses symlinks and reparse points before any
/// directory use, with a final canonical-containment check;
/// `Command::current_dir` there also takes a path rather than a directory
/// handle, so the same residual spawn-time swap window applies.
///
/// `secrets` is the request's own redaction scope, so a validation error that
/// reflects the requested path is redacted against the session secrets *and*
/// the sensitive values this request supplied through `env`.
/// `short_sensitive_values` carries the four- and five-byte sensitive
/// request-`env` values that [`SecretScope`] cannot register, so they are
/// scrubbed from the same path-bearing messages.
fn resolve_cwd(
    args: &Value,
    ctx: &ToolContext,
    secrets: &SecretScope,
    short_sensitive_values: &[String],
) -> HermesResult<(Option<PathBuf>, Option<PinnedCwd>)> {
    let requested = resolve_optional_cwd(args)?;
    if ctx.terminal.kind() != TerminalBackendKind::Local {
        if requested.is_some() {
            return Err(HermesError::Security(
                "custom working directories are only supported on the local terminal backend; refusing to apply a host path to a remote isolation backend".to_owned(),
            ));
        }
        return Ok((None, None));
    }
    #[cfg(unix)]
    {
        let target = match requested.as_deref() {
            Some(path) => Path::new(path),
            None => Path::new("."),
        };
        let (dir_fd, resolved) = ctx
            .path_policy
            .open_dir(target)
            .map_err(|error| unix_cwd_error(error, target, secrets, short_sensitive_values))?;
        #[cfg(target_os = "linux")]
        {
            // The pinned descriptor stays open with the request and anchors
            // `spawn()` through `/proc/self/fd`, closing the check-to-use
            // window against a concurrent symlink swap of the resolved path.
            Ok((Some(resolved), Some(PinnedCwd::from_fd(dir_fd))))
        }
        #[cfg(all(unix, not(target_os = "linux")))]
        {
            // Descriptor-pinned execution requires `/proc/self/fd` magic
            // links, which this platform lacks, and the execution backend
            // fails closed whenever it is handed a pinned descriptor. The
            // no-follow traversal above refused every symlink component of
            // the validated path, so the resolved path is returned without
            // a pin and the descriptor is released only after validation
            // completed. Because `spawn()` on this platform takes a path
            // rather than the opened directory handle, a concurrent rename
            // or replacement of the validated directory between validation
            // and execution is no longer prevented; that residual
            // check-to-use window is an operating-system limitation on
            // platforms without pinned-handle execution.
            drop(dir_fd);
            Ok((Some(resolved), None))
        }
    }
    #[cfg(not(unix))]
    {
        // The workspace root itself is validated exactly like an explicit
        // target, so an omitted directory can never inherit a root that was
        // retargeted to a symlink, junction, or reparse point after policy
        // construction.
        let cwd = match requested.as_deref() {
            Some(path) => {
                confined_local_directory(ctx, Path::new(path), secrets, short_sensitive_values)?
            }
            None => confined_local_directory(
                ctx,
                ctx.path_policy.root(),
                secrets,
                short_sensitive_values,
            )?,
        };
        Ok((Some(cwd), None))
    }
}

/// Classify a failed working-directory validation on Unix.
///
/// A path that names a non-directory becomes an argument error; every other
/// failure, including lower-layer I/O errors, is routed through the request
/// secret scope and the request's short sensitive values so a secret-bearing
/// path in the underlying message can never leak back to the caller.
#[cfg(unix)]
fn unix_cwd_error(
    error: HermesError,
    target: &Path,
    secrets: &SecretScope,
    short_sensitive_values: &[String],
) -> HermesError {
    if matches!(
        &error,
        HermesError::Io(io_err) if io_err.kind() == std::io::ErrorKind::NotADirectory
    ) {
        ToolError::InvalidArguments(reflected_request_message(
            &format!(
                "terminal working directory is not a directory: {}",
                target.display()
            ),
            secrets,
            short_sensitive_values,
        ))
        .into()
    } else {
        redact_request_error(error, secrets, short_sensitive_values)
    }
}

/// Validate one local working directory on platforms without descriptor
/// pinning.
///
/// The path is first validated lexically (see [`lexically_within`]) so a
/// drive, UNC, device-namespace, rooted, or `..`-escaped spelling is refused
/// before any filesystem call, then the pre-resolution path is inspected
/// without following links so a symlink or reparse point is refused before
/// any directory lookup, the canonical form must stay inside the canonical
/// workspace root, and the entry must be a real directory. The workspace
/// root itself flows through these same checks when no directory was
/// requested. `Command::current_dir` on these platforms takes a path rather
/// than a directory handle, so a concurrent swap of the validated directory
/// between validation and `spawn()` is narrowed (no symlink component
/// survives validation) but not eliminated; closing that window fully
/// requires descriptor-pinned execution.
#[cfg(not(unix))]
fn confined_local_directory(
    ctx: &ToolContext,
    target: &Path,
    secrets: &SecretScope,
    short_sensitive_values: &[String],
) -> HermesResult<PathBuf> {
    // Lexical confinement runs before any filesystem call: a drive,
    // UNC, device-namespace, rooted, or `..`-escaped spelling is refused
    // here rather than resolved, so the `symlink_metadata`, `check_read`,
    // and `canonicalize` calls below can never touch a path outside the
    // workspace root.
    if !lexically_within(ctx.path_policy.root(), target) {
        return Err(HermesError::Security(
            "terminal working directory escapes the workspace root".to_owned(),
        ));
    }
    let joined = ctx.path_policy.root().join(target);
    let not_a_directory = || -> HermesError {
        ToolError::InvalidArguments(reflected_request_message(
            &format!(
                "terminal working directory is not a directory: {}",
                target.display()
            ),
            secrets,
            short_sensitive_values,
        ))
        .into()
    };
    let metadata = std::fs::symlink_metadata(&joined).map_err(|error| {
        HermesError::Validation(reflected_request_message(
            &format!(
                "terminal working directory '{}' cannot be inspected: {error}",
                target.display()
            ),
            secrets,
            short_sensitive_values,
        ))
    })?;
    if metadata.file_type().is_symlink() {
        return Err(HermesError::Security(
            "terminal working directory names a symlink or reparse point".to_owned(),
        ));
    }
    if !metadata.is_dir() {
        return Err(not_a_directory());
    }
    let resolved = ctx
        .path_policy
        .check_read(target)
        .map_err(|error| redact_request_error(error, secrets, short_sensitive_values))?;
    // Final containment against the currently canonical workspace root: a
    // root path retargeted between policy construction and this call resolves
    // somewhere else and is refused here even though the pinned root looked
    // intact when the request was validated.
    let canonical = std::fs::canonicalize(&resolved).map_err(|error| {
        HermesError::Validation(reflected_request_message(
            &format!(
                "terminal working directory '{}' cannot be canonicalized: {error}",
                target.display()
            ),
            secrets,
            short_sensitive_values,
        ))
    })?;
    let canonical_root = std::fs::canonicalize(ctx.path_policy.root()).map_err(|error| {
        HermesError::Validation(reflected_request_message(
            &format!(
                "workspace root '{}' cannot be canonicalized: {error}",
                ctx.path_policy.root().display()
            ),
            secrets,
            short_sensitive_values,
        ))
    })?;
    if !canonical.starts_with(&canonical_root) {
        return Err(HermesError::Security(
            "terminal working directory escapes the workspace root".to_owned(),
        ));
    }
    Ok(resolved)
}

/// Parse an optional string-to-string environment map.
///
/// An omitted `env` defaults to an empty map, while an explicit `null` is
/// rejected like every other non-object value: the schema declares an
/// object, so a present null is malformed rather than an absence. Keys that
/// differ only by ASCII letter case are rejected: POSIX
/// environments are case-sensitive while Windows treats them
/// case-insensitively, so echoing both spellings would make child-process
/// environment resolution ambiguous. Entry count, key and value lengths,
/// and the combined byte total are bounded so one call cannot smuggle an
/// oversized environment into the child process. Every message that echoes
/// a caller-supplied key is redacted and length-bounded, because the key is
/// attacker-chosen text.
fn parse_env(args: &Value, secrets: &SecretScope) -> HermesResult<BTreeMap<String, String>> {
    let Some(value) = args.get("env") else {
        return Ok(BTreeMap::new());
    };
    let object = value.as_object().ok_or_else(|| {
        ToolError::InvalidArguments("'env' must be an object of string values".to_owned())
    })?;
    if object.len() > MAX_ENV_ENTRIES {
        return Err(ToolError::InvalidArguments(format!(
            "'env' accepts at most {MAX_ENV_ENTRIES} entries"
        ))
        .into());
    }
    let mut env = BTreeMap::new();
    let mut case_folded_keys: BTreeMap<String, String> = BTreeMap::new();
    let mut total_env_bytes = 0_usize;
    for (key, value) in object {
        let value = value.as_str().ok_or_else(|| {
            ToolError::InvalidArguments(reflected_message(
                &format!("environment variable '{key}' must be a string"),
                secrets,
            ))
        })?;
        validate_env_entry(key, value)
            .map_err(|message| HermesError::Security(reflected_message(&message, secrets)))?;
        if key.len() > MAX_ENV_KEY_BYTES {
            return Err(ToolError::InvalidArguments(format!(
                "environment variable keys must not exceed {MAX_ENV_KEY_BYTES} bytes"
            ))
            .into());
        }
        if value.len() > MAX_ENV_VALUE_BYTES {
            return Err(ToolError::InvalidArguments(format!(
                "environment variable values must not exceed {MAX_ENV_VALUE_BYTES} bytes"
            ))
            .into());
        }
        if is_dangerous_env_key(key) {
            return Err(HermesError::Security(reflected_message(
                &format!(
                    "environment variable '{key}' is forbidden because it can alter process loading or command execution"
                ),
                secrets,
            )));
        }
        let case_folded = key.to_ascii_uppercase();
        if let Some(previous) = case_folded_keys.get(&case_folded) {
            return Err(HermesError::Security(reflected_message(
                &format!(
                    "environment variable keys '{previous}' and '{key}' differ only in letter case; refusing an ambiguous environment"
                ),
                secrets,
            )));
        }
        case_folded_keys.insert(case_folded, key.clone());
        env.insert(key.clone(), value.to_owned());
        total_env_bytes = total_env_bytes.saturating_add(key.len() + value.len());
        if total_env_bytes > MAX_ENV_TOTAL_BYTES {
            return Err(ToolError::InvalidArguments(format!(
                "'env' exceeds the {MAX_ENV_TOTAL_BYTES}-byte combined limit"
            ))
            .into());
        }
    }
    Ok(env)
}

/// Render stdout, stderr, and terminal-state markers without losing either
/// captured stream.
///
/// Both streams are redacted with the request's secret scope and its short
/// sensitive `env` values before any sizing, so a secret is never bisected by
/// a later cut. The returned text is guaranteed to be at most
/// [`HARD_MAX_OUTPUT_BYTES`]; the boolean reports whether this renderer
/// (rather than the backend) truncated the body to enforce that hard cap.
/// When both streams are present and together overflow the body budget, a
/// fair share of at least one third of the budget is reserved for `stderr`,
/// with any unused share returned to `stdout`, so a noisy `stdout` can never
/// drop `stderr` entirely (and vice versa). A clamped stream keeps its start
/// and its end around a counted notice, so subprocess output that was cut is
/// always announced instead of silently losing its middle.
fn render_exec_output(
    output: &ExecOutput,
    secrets: &SecretScope,
    short_sensitive_values: &[String],
) -> (String, bool) {
    const TRUNCATION_MARKER: &str = "[output truncated]";
    const STDERR_HEADER: &str = "[stderr]\n";
    // A timeout kills the command partway: re-running a job that writes or
    // sends repeats the part that already ran, so the hint names that.
    const TIMEOUT_MARKER: &str = "[command timed out] The command hit its timeout and was \
stopped partway. Raise timeout_secs (foreground maximum 600s) or run it with background=true \
and notify_on_complete=true. If the command writes, sends, creates or charges anything, the \
part it already did has happened and was not undone: check what finished and continue from \
there instead of re-running all of it.";
    let mut markers = String::new();
    if output.timed_out {
        append_marker(&mut markers, TIMEOUT_MARKER);
    }
    if output.exit_code != 0 {
        append_marker(&mut markers, &format!("[exit code {}]", output.exit_code));
    }
    if output.truncated {
        append_marker(&mut markers, "[output truncated]");
    }

    let stdout = redact_request_text(&output.stdout, secrets, short_sensitive_values);
    let stderr = redact_request_text(&output.stderr, secrets, short_sensitive_values);
    // When the backend did not already flag truncation, reserve budget for a
    // renderer-local `[output truncated]` marker (plus its separator) so it can
    // be appended if the hard cap clamps the body.
    let local_marker = !output.truncated;
    let reserved_marker_len = if local_marker {
        TRUNCATION_MARKER.len() + 1
    } else {
        0
    };
    // Reserve room for every marker plus the separating newline `append_marker`
    // may insert, then apply a final fail-safe clamp to the finished string.
    let separator = usize::from((!stdout.is_empty() || !stderr.is_empty()) && !markers.is_empty());
    let body_budget = HARD_MAX_OUTPUT_BYTES
        .saturating_sub(markers.len())
        .saturating_sub(reserved_marker_len)
        .saturating_sub(separator);

    let mut rendered = String::new();
    let mut clamped = false;
    if !stdout.is_empty() && !stderr.is_empty() {
        // The newline that may separate stdout from the stderr header is
        // reserved unconditionally: judging it from the untruncated stream
        // under-reserves whenever truncation strips a trailing newline, and
        // the final hard cap would then have to clip the truncation marker
        // off the end of the response.
        let header_len = STDERR_HEADER.len() + 1;
        let needed = stdout.len() + stderr.len() + header_len;
        let (stdout_part, stderr_part) = if needed > body_budget {
            // Fair sharing under the hard cap: reserve at least a third of
            // the body budget for `stderr` and hand any unused share back to
            // `stdout` so neither stream can starve the other. Each clamped
            // stream keeps its start and its end around a counted notice.
            let stderr_share = stderr.len().min(body_budget / 3);
            let stdout_share = body_budget.saturating_sub(stderr_share + header_len);
            clamped = true;
            (
                hermes_core::elide_long_bytes(&stdout, stdout_share, "STDOUT"),
                hermes_core::elide_long_bytes(&stderr, stderr_share, "STDERR"),
            )
        } else {
            (stdout, stderr)
        };
        rendered.push_str(&stdout_part);
        if !rendered.is_empty() && !rendered.ends_with('\n') {
            rendered.push('\n');
        }
        rendered.push_str(STDERR_HEADER);
        rendered.push_str(&stderr_part);
    } else if !stderr.is_empty() {
        // Stderr alone keeps its section header so the stream stays labeled
        // exactly as it is when both streams are present; the header is
        // reserved from the body budget rather than risked to the clamp.
        let stderr_budget = body_budget.saturating_sub(STDERR_HEADER.len());
        clamped = stderr.len() > stderr_budget;
        rendered.push_str(STDERR_HEADER);
        rendered.push_str(&hermes_core::elide_long_bytes(
            &stderr,
            stderr_budget,
            "STDERR",
        ));
    } else {
        // At most stdout is present, so a single clamp preserves it.
        clamped = stdout.len() > body_budget;
        rendered.push_str(&hermes_core::elide_long_bytes(
            &stdout,
            body_budget,
            "STDOUT",
        ));
    }
    if clamped && local_marker {
        append_marker(&mut markers, TRUNCATION_MARKER);
    }
    if !markers.is_empty() {
        append_marker(&mut rendered, &markers);
    }
    clamped |= truncate_string_to_boundary(&mut rendered, HARD_MAX_OUTPUT_BYTES);
    (rendered, clamped)
}

/// Append a marker line, preserving line separation.
fn append_marker(output: &mut String, marker: &str) {
    if !output.is_empty() && !output.ends_with('\n') {
        output.push('\n');
    }
    output.push_str(marker);
}

/// Extract a required string field.
fn required_string(args: &Value, key: &str) -> Result<String, ToolError> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| ToolError::InvalidArguments(format!("'{key}' must be a string")))
}

/// Extract a required string field or its alias.
///
/// Explicit `null` counts as omitted, and two non-null spellings are rejected
/// as ambiguous instead of silently preferring the primary key. The extracted
/// identifier is shape-checked so it stays bounded and printable.
fn required_string_or_alias(args: &Value, key: &str, alias: &str) -> Result<String, ToolError> {
    let Some((selected, value)) = select_alias(args, &[key, alias])? else {
        return Err(ToolError::InvalidArguments(format!(
            "'{key}' must be a string"
        )));
    };
    let id = value
        .as_str()
        .ok_or_else(|| ToolError::InvalidArguments(format!("'{selected}' must be a string")))?;
    validate_identifier(&selected, id)?;
    Ok(id.to_owned())
}

/// Extract an optional string field, falling back to `default`.
///
/// Explicit `null` counts as omitted, matching the alias and environment
/// handling, while any other non-string value is rejected.
fn optional_string(args: &Value, key: &str, default: &str) -> Result<String, ToolError> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default.to_owned()),
        Some(value) => value
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| ToolError::InvalidArguments(format!("'{key}' must be a string"))),
    }
}

/// Extract an optional unsigned 64-bit integer field.
fn optional_u64(args: &Value, key: &str) -> Result<Option<u64>, ToolError> {
    if args.get(key).is_none_or(Value::is_null) {
        return Ok(None);
    }
    args.get(key)
        .and_then(Value::as_u64)
        .map(Some)
        .ok_or_else(|| {
            ToolError::InvalidArguments(format!("'{key}' must be a non-negative integer"))
        })
}

/// Extract an optional non-negative integer field that must fit `usize`.
fn optional_usize(args: &Value, key: &str) -> Result<Option<usize>, ToolError> {
    let Some(raw) = optional_u64(args, key)? else {
        return Ok(None);
    };
    usize::try_from(raw)
        .map(Some)
        .map_err(|_| ToolError::InvalidArguments(format!("'{key}' is too large for this platform")))
}

/// Extract an optional boolean field, falling back to `default`.
fn optional_bool(args: &Value, key: &str, default: bool) -> Result<bool, ToolError> {
    if args.get(key).is_none_or(Value::is_null) {
        return Ok(default);
    }
    args.get(key)
        .and_then(Value::as_bool)
        .ok_or_else(|| ToolError::InvalidArguments(format!("'{key}' must be a boolean")))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use hermes_core::{
        ApprovalConfig, ApprovalMode, HermesError, HermesHome, HermesResult, SecretScope,
        SessionId, TerminalBackendKind,
    };
    use hermes_security::{ApprovalEngine, PathPolicy};
    use hermes_skills::SkillManager;
    use hermes_storage::StateStore;
    use hermes_terminal::background::{ProcessLog, ProcessPoll, ProcessWait};
    use hermes_terminal::{
        BackgroundProcessInfo, BackgroundProcessRegistry, ExecOutput, ExecRequest, LocalTerminal,
        ProcessState, TerminalBackend,
    };
    use serde_json::{Value, json};
    use tempfile::TempDir;
    use time::OffsetDateTime;

    use super::{
        DEFAULT_FOREGROUND_TIMEOUT_SECS, DEFAULT_LOG_LIMIT, HARD_MAX_OUTPUT_BYTES,
        MAX_COMMAND_BYTES, MAX_ENV_ENTRIES, MAX_ENV_KEY_BYTES, MAX_ENV_TOTAL_BYTES,
        MAX_ENV_VALUE_BYTES, MAX_JOB_COMMAND_BYTES, MAX_JOB_ID_BYTES, MAX_JOB_PREVIEW_BYTES,
        MAX_LIST_OUTPUT_BYTES, MAX_LISTED_JOBS, ProcessManageTool, TerminalTool,
    };
    use crate::trait_def::{Tool, ToolContext};

    struct StubTerminal {
        kind: TerminalBackendKind,
        max_timeout: u64,
        max_output: Option<usize>,
        recorded: Mutex<Option<ExecRequest>>,
    }

    impl StubTerminal {
        fn new(kind: TerminalBackendKind, max_timeout: u64, max_output: Option<usize>) -> Self {
            Self {
                kind,
                max_timeout,
                max_output,
                recorded: Mutex::new(None),
            }
        }
    }

    #[async_trait::async_trait]
    impl TerminalBackend for StubTerminal {
        fn kind(&self) -> TerminalBackendKind {
            self.kind
        }

        fn max_timeout_secs(&self) -> u64 {
            self.max_timeout
        }

        fn max_output_bytes(&self) -> Option<usize> {
            self.max_output
        }

        async fn execute(&self, req: &ExecRequest) -> HermesResult<ExecOutput> {
            *self.recorded.lock().unwrap() = Some(req.clone());
            Ok(ExecOutput {
                exit_code: 0,
                stdout: "ok".to_owned(),
                stderr: String::new(),
                truncated: false,
                timed_out: false,
                duration_ms: 0,
            })
        }
    }

    fn make_context(root: &Path, terminal: Arc<dyn TerminalBackend>) -> ToolContext {
        let home = HermesHome::new(root, "default").unwrap();
        ToolContext {
            call_id: None,
            cancel_rx: None,
            workspace_root: root.to_path_buf(),
            path_policy: PathPolicy::new(root).unwrap(),
            approval: ApprovalEngine::new(ApprovalConfig {
                mode: ApprovalMode::Yolo,
                ..ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(StateStore::open_in_memory().unwrap()),
            skills: Arc::new(SkillManager::new(&home, Vec::new())),
            hermes_home: home,
            terminal,
            bg_processes: Arc::new(BackgroundProcessRegistry::new(root.to_path_buf())),
            session_id: SessionId::generate(),
            secrets: Arc::new(SecretScope::default()),
            delegation_depth: 0,
            max_delegation_depth: 2,
            subagent_runner: None,
            secret_prompt_run: hermes_skills::SecretPromptRun::default(),
            secret_capture: None,
        }
    }

    #[tokio::test]
    async fn clamps_timeout_and_output_to_configured_backend_limits() {
        let dir = TempDir::new().unwrap();
        let stub = Arc::new(StubTerminal::new(TerminalBackendKind::Local, 15, Some(256)));
        let ctx = make_context(dir.path(), stub.clone());

        TerminalTool::new()
            .execute(
                json!({
                    "command": "echo hi",
                    "timeout_secs": u64::MAX,
                    "max_output_bytes": 4_194_304
                }),
                &ctx,
            )
            .await
            .unwrap();
        let req = stub.recorded.lock().unwrap().clone().unwrap();
        assert_eq!(req.timeout_secs, Some(15));
        assert_eq!(req.max_output_bytes, Some(256));
        assert!(req.secrets.is_some());
        // Only Linux can hand a pinned directory descriptor to the child process.
        #[cfg(target_os = "linux")]
        assert!(req.cwd_fd.is_some());

        TerminalTool::new()
            .execute(
                json!({
                    "command": "echo hi",
                    "timeout_secs": 5,
                    "max_output_bytes": 64
                }),
                &ctx,
            )
            .await
            .unwrap();
        let req = stub.recorded.lock().unwrap().clone().unwrap();
        assert_eq!(req.timeout_secs, Some(5));
        assert_eq!(req.max_output_bytes, Some(64));

        // Zero values remain invalid even when clamped.
        assert!(
            TerminalTool::new()
                .execute(json!({"command": "echo hi", "timeout_secs": 0}), &ctx)
                .await
                .is_err()
        );
        assert!(
            TerminalTool::new()
                .execute(json!({"command": "echo hi", "max_output_bytes": 0}), &ctx)
                .await
                .is_err()
        );
        // Custom backend reporting an excessive ceiling is still capped at MAX_TIMEOUT_SECS.
        let unbounded = Arc::new(StubTerminal::new(
            TerminalBackendKind::Local,
            u64::MAX,
            None,
        ));
        let unbounded_ctx = make_context(dir.path(), unbounded.clone());
        TerminalTool::new()
            .execute(
                json!({"command": "echo hi", "timeout_secs": u64::MAX}),
                &unbounded_ctx,
            )
            .await
            .unwrap();
        assert_eq!(
            unbounded
                .recorded
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .timeout_secs,
            Some(hermes_terminal::MAX_TIMEOUT_SECS)
        );
    }

    #[tokio::test]
    async fn omitted_bounds_default_to_configured_limits_and_respect_hard_caps() {
        let dir = TempDir::new().unwrap();
        let stub = Arc::new(StubTerminal::new(TerminalBackendKind::Local, 15, Some(256)));
        let ctx = make_context(dir.path(), stub.clone());

        // Omitting both bounds resolves to the configured limits instead of
        // deferring to a possibly larger backend default.
        TerminalTool::new()
            .execute(json!({"command": "echo hi"}), &ctx)
            .await
            .unwrap();
        let req = stub.recorded.lock().unwrap().clone().unwrap();
        assert_eq!(req.timeout_secs, Some(15));
        assert_eq!(req.max_output_bytes, Some(256));

        // With limits.max_output_bytes == HARD_MAX_OUTPUT_BYTES, both omission
        // and an oversized request stay at the hard cap: never None, never above.
        let hard_capped = Arc::new(StubTerminal::new(TerminalBackendKind::Local, 20, None));
        let hard_capped_ctx = make_context(dir.path(), hard_capped.clone());
        TerminalTool::new()
            .execute(json!({"command": "echo hi"}), &hard_capped_ctx)
            .await
            .unwrap();
        let req = hard_capped.recorded.lock().unwrap().clone().unwrap();
        assert_eq!(req.timeout_secs, Some(20));
        assert_eq!(req.max_output_bytes, Some(HARD_MAX_OUTPUT_BYTES));

        TerminalTool::new()
            .execute(
                json!({
                    "command": "echo hi",
                    "max_output_bytes": HARD_MAX_OUTPUT_BYTES * 8
                }),
                &hard_capped_ctx,
            )
            .await
            .unwrap();
        let req = hard_capped.recorded.lock().unwrap().clone().unwrap();
        assert!(
            matches!(req.max_output_bytes, Some(bytes) if bytes <= HARD_MAX_OUTPUT_BYTES),
            "max_output_bytes must never be None or exceed the hard cap"
        );
        assert_eq!(req.max_output_bytes, Some(HARD_MAX_OUTPUT_BYTES));

        // Zero values remain invalid even when omitted fields default to caps.
        assert!(
            TerminalTool::new()
                .execute(
                    json!({"command": "echo hi", "timeout_secs": 0}),
                    &hard_capped_ctx
                )
                .await
                .is_err()
        );
        assert!(
            TerminalTool::new()
                .execute(
                    json!({"command": "echo hi", "max_output_bytes": 0}),
                    &hard_capped_ctx
                )
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn remote_backend_drops_default_cwd_and_rejects_explicit_cwd() {
        let dir = TempDir::new().unwrap();
        std::fs::create_dir(dir.path().join("sub")).unwrap();
        let stub = Arc::new(StubTerminal::new(
            TerminalBackendKind::Docker,
            30,
            Some(1024),
        ));
        let ctx = make_context(dir.path(), stub.clone());

        TerminalTool::new()
            .execute(json!({"command": "echo hi"}), &ctx)
            .await
            .unwrap();
        let req = stub.recorded.lock().unwrap().clone().unwrap();
        assert!(req.cwd.is_none());
        assert!(req.cwd_fd.is_none());
        *stub.recorded.lock().unwrap() = None;

        for bad_cwd in ["sub", "/tmp", "."] {
            let err = TerminalTool::new()
                .execute(json!({"command": "echo hi", "cwd": bad_cwd}), &ctx)
                .await
                .unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "cwd={bad_cwd}");
            assert!(stub.recorded.lock().unwrap().is_none());
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn rejects_symlink_escaping_or_file_cwd_and_runs_in_subdir() {
        use std::os::unix::fs::symlink;

        let workspace = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let sub = workspace.path().join("sub");
        std::fs::create_dir(&sub).unwrap();
        std::fs::write(workspace.path().join("file.txt"), "not a dir").unwrap();
        symlink(outside.path(), workspace.path().join("link_out")).unwrap();
        symlink(&sub, workspace.path().join("link_in")).unwrap();

        let terminal: Arc<dyn TerminalBackend> =
            Arc::new(LocalTerminal::new(workspace.path().to_path_buf()));
        let ctx = make_context(workspace.path(), terminal);

        let ok = TerminalTool::new()
            .execute(json!({"command": "pwd", "cwd": "sub"}), &ctx)
            .await
            .unwrap();
        assert!(!ok.is_error);
        assert_eq!(
            std::fs::canonicalize(ok.output.trim()).unwrap(),
            std::fs::canonicalize(&sub).unwrap()
        );

        for bad_cwd in [
            "link_out",
            "link_in",
            "../",
            &outside.path().display().to_string(),
            "file.txt",
            "missing",
        ] {
            assert!(
                TerminalTool::new()
                    .execute(json!({"command": "pwd", "cwd": bad_cwd}), &ctx)
                    .await
                    .is_err(),
                "accepted bad cwd {bad_cwd}"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn workdir_aliases_cwd_and_null_counts_as_omitted() {
        let workspace = TempDir::new().unwrap();
        let sub = workspace.path().join("sub");
        std::fs::create_dir(&sub).unwrap();
        let terminal: Arc<dyn TerminalBackend> =
            Arc::new(LocalTerminal::new(workspace.path().to_path_buf()));
        let ctx = make_context(workspace.path(), terminal);

        let ok = TerminalTool::new()
            .execute(json!({"command": "pwd", "workdir": "sub"}), &ctx)
            .await
            .unwrap();
        assert!(!ok.is_error);
        assert_eq!(
            std::fs::canonicalize(ok.output.trim()).unwrap(),
            std::fs::canonicalize(&sub).unwrap()
        );

        // Explicit null is treated the same as an omitted directory.
        let ok = TerminalTool::new()
            .execute(
                json!({"command": "pwd", "workdir": null, "cwd": null}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(!ok.is_error);
        assert_eq!(
            std::fs::canonicalize(ok.output.trim()).unwrap(),
            std::fs::canonicalize(workspace.path()).unwrap()
        );
    }

    #[tokio::test]
    async fn supplying_both_cwd_and_workdir_is_rejected() {
        let workspace = TempDir::new().unwrap();
        std::fs::create_dir(workspace.path().join("sub")).unwrap();
        let terminal: Arc<dyn TerminalBackend> =
            Arc::new(LocalTerminal::new(workspace.path().to_path_buf()));
        let ctx = make_context(workspace.path(), terminal);

        let error = TerminalTool::new()
            .execute(
                json!({"command": "pwd", "cwd": "sub", "workdir": "sub"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("specify only one of 'cwd' or 'workdir'"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn non_string_workdir_is_rejected() {
        let workspace = TempDir::new().unwrap();
        let terminal: Arc<dyn TerminalBackend> =
            Arc::new(LocalTerminal::new(workspace.path().to_path_buf()));
        let ctx = make_context(workspace.path(), terminal);

        for bad_workdir in [json!(42), json!(true), json!(["sub"])] {
            let error = TerminalTool::new()
                .execute(json!({"command": "pwd", "workdir": bad_workdir}), &ctx)
                .await
                .unwrap_err();
            assert!(
                error.to_string().contains("'workdir' must be a string"),
                "{error}"
            );
        }
    }

    #[tokio::test]
    async fn bg_list_and_bg_kill_reject_cwd_and_workdir_arguments() {
        let workspace = TempDir::new().unwrap();
        let terminal: Arc<dyn TerminalBackend> =
            Arc::new(LocalTerminal::new(workspace.path().to_path_buf()));
        let ctx = make_context(workspace.path(), terminal);

        // Plain job management still works.
        TerminalTool::new()
            .execute(json!({"action": "bg_list"}), &ctx)
            .await
            .unwrap();

        for (action, args) in [
            ("bg_list", json!({"action": "bg_list", "cwd": "sub"})),
            ("bg_list", json!({"action": "bg_list", "workdir": "sub"})),
            ("bg_kill", json!({"action": "bg_kill", "cwd": "sub"})),
            ("bg_kill", json!({"action": "bg_kill", "workdir": "sub"})),
        ] {
            let error = TerminalTool::new().execute(args, &ctx).await.unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains(&format!("is not valid for terminal action '{action}'")),
                "action={action}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn bg_start_passes_secrets_for_redaction_and_enforces_deadline() {
        let dir = TempDir::new().unwrap();
        let terminal: Arc<dyn TerminalBackend> =
            Arc::new(LocalTerminal::with_limits(dir.path().to_path_buf(), 5, 128));
        let mut ctx = make_context(dir.path(), terminal);
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("TOOL_TEST_SECRET", "top-secret-value-54321")
            .unwrap();
        ctx.secrets = Arc::new(secrets);
        // The first command must finish before this deadline, even where a shell starts slowly.
        ctx.bg_processes =
            Arc::new(BackgroundProcessRegistry::with_limits(dir.path(), 128).with_timeout(3));
        let mut receiver = ctx.bg_processes.subscribe();

        let started = TerminalTool::new()
            .execute(
                json!({
                    "action": "bg_start",
                    "command": "printf 'leaked:top-secret-value-54321'",
                    "timeout_secs": u64::MAX
                }),
                &ctx,
            )
            .await
            .unwrap();
        let id = started.metadata["id"].as_str().unwrap().to_owned();

        let event = tokio::time::timeout(Duration::from_secs(5), receiver.recv())
            .await
            .expect("completion event timed out")
            .expect("broadcast closed");
        assert_eq!(event.id, id);
        assert!(!event.command.contains("top-secret-value-54321"));
        assert!(!event.output_tail.contains("top-secret-value-54321"));
        assert!(event.output_tail.contains("[REDACTED]"));

        let listed = TerminalTool::new()
            .execute(json!({"action": "bg_list"}), &ctx)
            .await
            .unwrap();
        assert!(!listed.output.contains("top-secret-value-54321"));
        assert!(listed.output.contains("[REDACTED]"));

        // Omitted timeout still finishes via the configured finite bg deadline.
        let sleeper = TerminalTool::new()
            .execute(json!({"action": "bg_start", "command": "sleep 20"}), &ctx)
            .await
            .unwrap();
        let sleeper_id = sleeper.metadata["id"].as_str().unwrap().to_owned();
        let sleep_event = tokio::time::timeout(Duration::from_secs(10), receiver.recv())
            .await
            .expect("background default deadline did not fire")
            .expect("broadcast closed");
        assert_eq!(sleep_event.id, sleeper_id);
        assert_eq!(sleep_event.state, hermes_terminal::ProcessState::TimedOut);
    }

    /// A secret supplied through `env` joins the request scope without touching
    /// the session scope that every turn of the process shares, and benign
    /// values are not treated as secrets just because the request set them.
    #[tokio::test]
    async fn request_env_secret_extends_the_request_scope_only() {
        let dir = TempDir::new().unwrap();
        let stub = Arc::new(StubTerminal::new(
            TerminalBackendKind::Local,
            15,
            Some(4096),
        ));
        let ctx = make_context(dir.path(), stub.clone());
        let env_secret = "req-env-token-87654";
        let benign = "production-mode";

        TerminalTool::new()
            .execute(
                json!({
                    "command": "echo hi",
                    "env": {"API_TOKEN": env_secret, "APP_MODE": benign}
                }),
                &ctx,
            )
            .await
            .unwrap();
        let request = stub.recorded.lock().unwrap().clone().unwrap();
        let scope = request.secrets.as_deref().unwrap();
        assert_eq!(scope.redact(env_secret), "[REDACTED]");
        assert_eq!(
            scope.redact(benign),
            benign,
            "a benign env value must not be redacted"
        );
        assert_eq!(
            ctx.secrets.redact(env_secret),
            env_secret,
            "the shared session scope must not be mutated"
        );
        assert!(
            ctx.secrets.keys().is_empty(),
            "request values must not be registered in the session scope"
        );
    }

    /// A synthetic request-redaction key must never replace a session secret
    /// that happens to use the same deterministic name.
    #[tokio::test]
    async fn request_env_never_overwrites_a_session_synthetic_redaction_key() {
        let dir = TempDir::new().unwrap();
        let stub = Arc::new(StubTerminal::new(
            TerminalBackendKind::Local,
            15,
            Some(4096),
        ));
        let mut ctx = make_context(dir.path(), stub.clone());
        let mut session_secrets = SecretScope::in_memory();
        session_secrets
            .set("HERMES_REQUEST_ENV_0", "session_opaque_secret_999")
            .unwrap();
        ctx.secrets = Arc::new(session_secrets);

        TerminalTool::new()
            .execute(
                json!({
                    "command": "echo hi",
                    "env": {"API_TOKEN": "request_opaque_secret_888"}
                }),
                &ctx,
            )
            .await
            .unwrap();
        let request = stub.recorded.lock().unwrap().clone().unwrap();
        let scope = request.secrets.as_deref().unwrap();
        assert_eq!(
            scope.redact("session_opaque_secret_999"),
            "[REDACTED]",
            "the session secret under HERMES_REQUEST_ENV_0 was overwritten"
        );
        assert_eq!(
            scope.redact("request_opaque_secret_888"),
            "[REDACTED]",
            "the request secret must still be registered under a free key"
        );
    }

    /// A working-directory error echoes the requested path, so a secret the
    /// same request supplied through `env` must be redacted before the error
    /// reaches the caller.
    #[tokio::test]
    async fn cwd_error_redacts_request_env_secret() {
        let dir = TempDir::new().unwrap();
        let env_secret = "cwd-error-token-24680";
        std::fs::write(
            dir.path().join(format!("job-{env_secret}")),
            "not a directory",
        )
        .unwrap();
        let terminal: Arc<dyn TerminalBackend> =
            Arc::new(LocalTerminal::new(dir.path().to_path_buf()));
        let ctx = make_context(dir.path(), terminal);

        let error = TerminalTool::new()
            .execute(
                json!({
                    "command": "pwd",
                    "cwd": format!("job-{env_secret}"),
                    "env": {"API_TOKEN": env_secret}
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        let message = error.to_string();
        assert!(
            !message.contains(env_secret),
            "request env secret leaked through the cwd error: {message}"
        );
        assert!(message.contains("[REDACTED]"), "{message}");
    }

    /// Four- and five-byte sensitive `env` values are too short for the
    /// secret scope, but they still must not survive in a cwd error.
    #[tokio::test]
    async fn cwd_error_redacts_short_request_env_secret() {
        let dir = TempDir::new().unwrap();
        let env_secret = "abcde";
        std::fs::write(
            dir.path().join(format!("job-{env_secret}")),
            "not a directory",
        )
        .unwrap();
        let terminal: Arc<dyn TerminalBackend> =
            Arc::new(LocalTerminal::new(dir.path().to_path_buf()));
        let ctx = make_context(dir.path(), terminal);

        let error = TerminalTool::new()
            .execute(
                json!({
                    "command": "pwd",
                    "cwd": format!("job-{env_secret}"),
                    "env": {"API_TOKEN": env_secret}
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        let message = error.to_string();
        assert!(
            !message.contains(env_secret),
            "short request env secret leaked through the cwd error: {message}"
        );
        assert!(message.contains("[REDACTED]"), "{message}");
    }

    /// Job listings echo a snapshot long after its request scope is gone, so a
    /// secret carried by `env` must already be redacted out of the recorded
    /// working directory by the time `bg_list` formats it.
    #[tokio::test]
    async fn background_list_redacts_cwd_carrying_request_env_secret() {
        let dir = TempDir::new().unwrap();
        let env_secret = "bg-list-token-13579";
        std::fs::create_dir(dir.path().join(format!("job-{env_secret}"))).unwrap();
        let terminal: Arc<dyn TerminalBackend> =
            Arc::new(LocalTerminal::new(dir.path().to_path_buf()));
        let ctx = make_context(dir.path(), terminal);

        let started = TerminalTool::new()
            .execute(
                json!({
                    "action": "bg_start",
                    "command": "printf started",
                    "cwd": format!("job-{env_secret}"),
                    "env": {"API_TOKEN": env_secret}
                }),
                &ctx,
            )
            .await
            .unwrap();
        let id = started.metadata["id"].as_str().unwrap().to_owned();

        let listed = TerminalTool::new()
            .execute(json!({"action": "bg_list"}), &ctx)
            .await
            .unwrap();
        assert!(
            !listed.output.contains(env_secret),
            "request env secret leaked into the job list: {}",
            listed.output
        );
        assert!(listed.output.contains("[REDACTED]"), "{}", listed.output);

        let closed = ProcessManageTool::new()
            .execute(json!({"action": "close", "job_id": id}), &ctx)
            .await
            .unwrap();
        assert_eq!(closed.metadata["removed"], json!(true));
    }

    #[tokio::test]
    async fn foreground_nonzero_exit_surfaces_exit_code_alongside_stdout() {
        let dir = TempDir::new().unwrap();
        let terminal: Arc<dyn TerminalBackend> = Arc::new(LocalTerminal::with_limits(
            dir.path().to_path_buf(),
            5,
            4096,
        ));
        let ctx = make_context(dir.path(), terminal);

        let result = TerminalTool::new()
            .execute(
                json!({"command": "printf 'partial output\\n'; exit 42"}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(result.is_error);
        assert_eq!(result.metadata["exit_code"], 42);
        assert!(result.output.contains("partial output"));
        assert!(
            result.output.contains("[exit code 42]"),
            "exit code was hidden behind stdout: {:?}",
            result.output
        );
    }

    #[tokio::test]
    async fn process_manage_write_submit_poll_log_close_roundtrip_is_session_scoped() {
        let dir = TempDir::new().unwrap();
        let stub = Arc::new(StubTerminal::new(
            TerminalBackendKind::Local,
            15,
            Some(8192),
        ));
        let ctx = make_context(dir.path(), stub);
        let started = TerminalTool::new()
            .execute(
                json!({"action": "bg_start", "command": "cat", "stdin": true}),
                &ctx,
            )
            .await
            .unwrap();
        let id = started.metadata["id"].as_str().unwrap().to_owned();
        let manager = ProcessManageTool::new();

        let written = manager
            .execute(
                json!({"action": "write", "job_id": id, "data": "hello"}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(written.metadata["bytes_written"], 5);
        let submitted = manager
            .execute(
                json!({"action": "submit", "job_id": id, "data": "world"}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(submitted.metadata["bytes_written"], 6);
        assert_eq!(submitted.metadata["submitted"], true);

        let mut polled_output = String::new();
        let mut polled_state = None;
        for _ in 0..200 {
            let polled = manager
                .execute(json!({"action": "poll", "job_id": id}), &ctx)
                .await
                .unwrap();
            polled_output.push_str(&polled.output);
            polled_state = Some(
                polled.metadata["state"]
                    .as_str()
                    .unwrap_or("unknown")
                    .to_owned(),
            );
            if polled_output.contains("helloworld") {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!(polled_state.as_deref(), Some("running"));
        assert!(
            polled_output.contains("helloworld"),
            "poll output was {polled_output:?}"
        );
        let logged = manager
            .execute(
                json!({"action": "log", "job_id": id, "offset": 0, "limit": 1024}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(logged.output.contains("helloworld"));

        let mut other = make_context(
            dir.path(),
            Arc::new(StubTerminal::new(
                TerminalBackendKind::Local,
                15,
                Some(8192),
            )),
        );
        other.session_id = SessionId("other-session".to_owned());
        other.bg_processes = Arc::clone(&ctx.bg_processes);
        for args in [
            json!({"action": "poll", "job_id": id}),
            json!({"action": "log", "job_id": id}),
            json!({"action": "write", "job_id": id, "data": "stolen"}),
            json!({"action": "submit", "job_id": id, "data": "stolen"}),
            json!({"action": "wait", "job_id": id, "timeout_ms": 100}),
            json!({"action": "close", "job_id": id}),
            json!({"action": "kill", "job_id": id}),
        ] {
            match manager.execute(args, &other).await {
                Ok(result) => assert!(result.is_error, "cross-session access succeeded"),
                Err(error) => assert!(
                    matches!(
                        &error,
                        HermesError::Security(_)
                            | HermesError::Validation(_)
                            | HermesError::Tool(_)
                    ),
                    "unexpected cross-session error: {error}"
                ),
            }
        }
        let spoofed = manager
            .execute(
                json!({"action": "poll", "job_id": id, "session_id": "other-session"}),
                &ctx,
            )
            .await;
        assert!(matches!(spoofed, Err(HermesError::Security(_))));
        assert!(
            ctx.bg_processes
                .get_for_session(&id, ctx.session_id.as_str())
                .is_some()
        );

        let killed = manager
            .execute(json!({"action": "kill", "job_id": id}), &ctx)
            .await
            .unwrap();
        assert_eq!(killed.metadata["killed"], true);
        let closed = manager
            .execute(json!({"action": "close", "job_id": id}), &ctx)
            .await
            .unwrap();
        assert_eq!(closed.metadata["removed"], true);
        assert!(
            manager
                .execute(json!({"action": "poll", "job_id": id}), &ctx)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn process_manage_wait_returns_exit_code_and_bounded_output() {
        let dir = TempDir::new().unwrap();
        let stub = Arc::new(StubTerminal::new(
            TerminalBackendKind::Local,
            15,
            Some(8192),
        ));
        let ctx = make_context(dir.path(), stub);
        let started = TerminalTool::new()
            .execute(
                json!({"action": "bg_start", "command": "printf waited"}),
                &ctx,
            )
            .await
            .unwrap();
        let id = started.metadata["id"].as_str().unwrap().to_owned();
        let manager = ProcessManageTool::new();

        let waited = manager
            .execute(
                json!({"action": "wait", "job_id": id, "timeout_ms": 5_000}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(waited.metadata["state"], "exited");
        assert_eq!(waited.metadata["exit_code"], 0);
        assert_eq!(waited.metadata["timed_out"], false);
        assert!(waited.output.contains("waited"));
        assert!(waited.output.len() <= 64 * 1024);

        let closed = manager
            .execute(json!({"action": "close", "job_id": id}), &ctx)
            .await
            .unwrap();
        assert_eq!(closed.metadata["was_running"], false);
        assert_eq!(closed.metadata["removed"], true);
    }

    #[tokio::test]
    async fn bg_start_honors_explicit_timeout_up_to_background_max_ceiling() {
        let dir = TempDir::new().unwrap();
        let stub = Arc::new(StubTerminal::new(TerminalBackendKind::Local, 1, Some(8192)));
        let mut ctx = make_context(dir.path(), stub);
        ctx.bg_processes = Arc::new(
            hermes_terminal::BackgroundProcessRegistry::new(dir.path().to_path_buf())
                .with_timeout(1)
                .with_max_timeout(super::MAX_TIMEOUT_SECS),
        );
        let tool = TerminalTool::new();
        let started = tool
            .execute(
                json!({
                    "action": "bg_start",
                    "command": "sleep 1.2; printf ceiling-ok",
                    "timeout_secs": 30
                }),
                &ctx,
            )
            .await
            .unwrap();
        let id = started.metadata["id"].as_str().unwrap().to_owned();
        let manager = ProcessManageTool::new();
        let waited = manager
            .execute(
                json!({"action": "wait", "job_id": id, "timeout_ms": 5_000}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(waited.metadata["state"], "exited");
        assert_eq!(waited.metadata["exit_code"], 0);
        assert_eq!(waited.metadata["timed_out"], false);
        assert!(waited.output.contains("ceiling-ok"));

        // Omitting `timeout_secs` must keep the configured 1s default rather
        // than silently inheriting the 24h ceiling.
        let omitted = tool
            .execute(
                json!({
                    "action": "bg_start",
                    "command": "sleep 5; printf too-late"
                }),
                &ctx,
            )
            .await
            .unwrap();
        let omitted_id = omitted.metadata["id"].as_str().unwrap().to_owned();
        let timed_out = manager
            .execute(
                json!({"action": "wait", "job_id": omitted_id, "timeout_ms": 5_000}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(timed_out.metadata["state"], "timed_out");
        assert!(!timed_out.output.contains("too-late"));
    }

    fn synthetic_process(index: usize, command: String, preview: String) -> BackgroundProcessInfo {
        BackgroundProcessInfo {
            id: format!("job-{index:03}"),
            session_id: "session-a".to_owned(),
            owner_home: String::new(),
            command,
            cwd: PathBuf::from("/workspace"),
            state: ProcessState::Running,
            started_at: OffsetDateTime::now_utc(),
            finished_at: None,
            output_preview: preview,
        }
    }

    #[test]
    fn effective_log_limit_clamps_and_rejects_zero() {
        assert_eq!(
            super::effective_log_limit(None).unwrap(),
            DEFAULT_LOG_LIMIT,
            "omitted limit must default to the documented ceiling"
        );
        assert_eq!(super::effective_log_limit(Some(1024)).unwrap(), 1024);
        assert_eq!(
            super::effective_log_limit(Some(DEFAULT_LOG_LIMIT * 4)).unwrap(),
            DEFAULT_LOG_LIMIT
        );
        assert_eq!(
            super::effective_log_limit(Some(usize::MAX)).unwrap(),
            DEFAULT_LOG_LIMIT,
            "excessive limits must clamp before allocating"
        );
        let error = super::effective_log_limit(Some(0)).unwrap_err();
        assert!(error.to_string().contains("greater than zero"), "{error}");
    }

    #[tokio::test]
    async fn log_background_clamps_excessive_limit_to_default() {
        let dir = TempDir::new().unwrap();
        let terminal: Arc<dyn TerminalBackend> =
            Arc::new(LocalTerminal::new(dir.path().to_path_buf()));
        let ctx = make_context(dir.path(), terminal);
        let started = TerminalTool::new()
            .execute(
                json!({"action": "bg_start", "command": "printf logged-output"}),
                &ctx,
            )
            .await
            .unwrap();
        let id = started.metadata["id"].as_str().unwrap().to_owned();
        let manager = ProcessManageTool::new();
        manager
            .execute(
                json!({"action": "wait", "job_id": &id, "timeout_ms": 5_000}),
                &ctx,
            )
            .await
            .unwrap();

        let logged = manager
            .execute(
                json!({"action": "log", "job_id": &id, "limit": usize::MAX}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(
            logged.metadata["limit"].as_u64(),
            Some(u64::try_from(DEFAULT_LOG_LIMIT).unwrap())
        );
        assert!(logged.output.len() <= DEFAULT_LOG_LIMIT);
        assert!(logged.output.contains("logged-output"));

        let error = manager
            .execute(json!({"action": "log", "job_id": &id, "limit": 0}), &ctx)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("greater than zero"), "{error}");

        manager
            .execute(json!({"action": "close", "job_id": &id}), &ctx)
            .await
            .unwrap();
    }

    #[test]
    fn background_list_bounds_job_count_and_reports_omissions() {
        let secrets = SecretScope::default();
        let processes: Vec<BackgroundProcessInfo> = (0..MAX_LISTED_JOBS + 6)
            .map(|index| synthetic_process(index, "echo tiny".to_owned(), String::new()))
            .collect();
        let total = processes.len();
        let result = super::render_background_list(&processes, &secrets, "bg_list").unwrap();

        assert!(
            result.output.len() <= MAX_LIST_OUTPUT_BYTES,
            "list output was {} bytes",
            result.output.len()
        );
        let payload: Value = serde_json::from_str(&result.output).unwrap();
        let jobs = payload["processes"].as_array().unwrap();
        assert_eq!(jobs.len(), MAX_LISTED_JOBS);
        assert_eq!(payload["count"], json!(total));
        assert_eq!(payload["listed"], json!(MAX_LISTED_JOBS));
        assert_eq!(payload["truncated"], json!(true));
        assert_eq!(payload["omitted_count"], json!(total - MAX_LISTED_JOBS));
        assert_eq!(
            result.metadata["omitted_count"],
            json!(total - MAX_LISTED_JOBS)
        );
    }

    #[test]
    fn background_list_prioritizes_running_and_newest_jobs() {
        let secrets = SecretScope::default();
        let base = OffsetDateTime::now_utc();
        let mut processes: Vec<BackgroundProcessInfo> = (0..MAX_LISTED_JOBS)
            .map(|index| {
                let mut info =
                    synthetic_process(index, format!("echo completed-{index:03}"), String::new());
                info.state = ProcessState::Exited { exit_code: 0 };
                info.started_at = base + time::Duration::seconds(i64::try_from(index).unwrap());
                info.finished_at = Some(info.started_at);
                info
            })
            .collect();
        let mut running_ids = Vec::new();
        for offset in 0..2 {
            let index = MAX_LISTED_JOBS + offset;
            let mut info = synthetic_process(index, format!("sleep {index}"), String::new());
            info.started_at = base + time::Duration::seconds(i64::try_from(index).unwrap());
            running_ids.push(info.id.clone());
            processes.push(info);
        }
        let total = processes.len();
        assert_eq!(total, MAX_LISTED_JOBS + 2);

        for action in ["list", "bg_list"] {
            let result = super::render_background_list(&processes, &secrets, action).unwrap();
            assert!(
                result.output.len() <= MAX_LIST_OUTPUT_BYTES,
                "list output was {} bytes",
                result.output.len()
            );
            let payload: Value = serde_json::from_str(&result.output).unwrap();
            let jobs = payload["processes"].as_array().unwrap();
            let expected_omitted = total - MAX_LISTED_JOBS;
            assert_eq!(payload["count"], json!(total));
            assert_eq!(payload["listed"], json!(MAX_LISTED_JOBS));
            assert_eq!(payload["omitted_count"], json!(expected_omitted));
            assert_eq!(payload["truncated"], json!(true));
            assert_eq!(result.metadata["count"], json!(total));
            assert_eq!(result.metadata["listed"], json!(MAX_LISTED_JOBS));
            assert_eq!(result.metadata["omitted_count"], json!(expected_omitted));
            assert_eq!(result.metadata["truncated"], json!(true));

            let listed_ids: Vec<&str> =
                jobs.iter().map(|job| job["id"].as_str().unwrap()).collect();
            for id in &running_ids {
                assert!(
                    listed_ids.contains(&id.as_str()),
                    "{action} omitted newly running job {id}"
                );
            }
            for job in jobs.iter().take(running_ids.len()) {
                assert_eq!(job["state"], json!("running"));
            }
            for index in 0..expected_omitted {
                let stale = format!("job-{index:03}");
                assert!(
                    !listed_ids.contains(&stale.as_str()),
                    "{action} listed stale completed job {stale}"
                );
            }
        }
    }

    #[test]
    fn background_list_redacts_and_utf8_bounds_echoed_text() {
        let mut secrets = SecretScope::in_memory();
        let sentinel = concat!("list-demo-", "value-98765");
        secrets.set("LIST_TOKEN_FIXTURE", sentinel).unwrap();
        let long_command = format!("echo {}{}", "a".repeat(MAX_JOB_COMMAND_BYTES), sentinel);
        let long_preview = format!("{}{}", "🙂".repeat(MAX_JOB_PREVIEW_BYTES / 2), sentinel);
        let processes = vec![synthetic_process(0, long_command, long_preview)];

        for action in ["list", "bg_list"] {
            let result = super::render_background_list(&processes, &secrets, action).unwrap();
            assert!(
                result.output.len() <= MAX_LIST_OUTPUT_BYTES,
                "list output was {} bytes",
                result.output.len()
            );
            assert!(
                !result.output.contains(sentinel),
                "secret leaked into {action}"
            );
            assert!(
                !result.output.contains("98765"),
                "secret fragment leaked into {action}"
            );

            let payload: Value = serde_json::from_str(&result.output).unwrap();
            let job = &payload["processes"][0];
            let command = job["command"].as_str().unwrap();
            let preview = job["output_preview"].as_str().unwrap();
            assert!(command.len() <= MAX_JOB_COMMAND_BYTES);
            assert!(preview.len() <= MAX_JOB_PREVIEW_BYTES);
            assert_eq!(payload["truncated"], json!(true));
            assert_eq!(payload["omitted_count"], json!(0));
            assert_eq!(result.metadata["truncated"], json!(true));
        }
    }

    #[test]
    fn background_list_empty_reports_no_omissions() {
        let result = super::render_background_list(&[], &SecretScope::default(), "list").unwrap();
        let payload: Value = serde_json::from_str(&result.output).unwrap();
        assert_eq!(payload["processes"], json!([]));
        assert_eq!(payload["count"], json!(0));
        assert_eq!(payload["listed"], json!(0));
        assert_eq!(payload["truncated"], json!(false));
        assert_eq!(payload["omitted_count"], json!(0));
    }

    #[test]
    fn null_aliases_are_omitted_and_conflicting_aliases_are_rejected() {
        assert_eq!(
            super::process_job_id(&json!({"job_id": null, "id": "job-1"})).unwrap(),
            "job-1",
            "a null primary must not shadow a valid alias"
        );
        assert_eq!(
            super::process_job_id(&json!({"job_id": null, "id": null, "process_id": "job-2"}))
                .unwrap(),
            "job-2"
        );
        assert_eq!(
            super::process_job_id(&json!({"id": "job-3", "process_id": null})).unwrap(),
            "job-3"
        );
        assert_eq!(
            super::required_string_or_alias(
                &json!({"id": null, "process_id": "job-4"}),
                "id",
                "process_id"
            )
            .unwrap(),
            "job-4"
        );

        for args in [
            json!({"job_id": "a", "id": "b"}),
            json!({"job_id": "a", "process_id": "b"}),
            json!({"id": "a", "process_id": "b"}),
        ] {
            let error = super::process_job_id(&args).unwrap_err();
            assert!(
                error.to_string().contains("specify only one of"),
                "{args}: {error}"
            );
        }
        let error = super::required_string_or_alias(
            &json!({"id": "a", "process_id": "b"}),
            "id",
            "process_id",
        )
        .unwrap_err();
        assert!(error.to_string().contains("specify only one of"), "{error}");

        let error = super::process_job_id(&json!({"job_id": 42, "id": null})).unwrap_err();
        assert!(
            error.to_string().contains("'job_id' must be a string"),
            "{error}"
        );
        assert!(super::process_job_id(&json!({"job_id": null, "id": null})).is_err());
    }

    #[tokio::test]
    async fn process_manage_treats_null_aliases_and_session_as_omitted() {
        let dir = TempDir::new().unwrap();
        let stub = Arc::new(StubTerminal::new(
            TerminalBackendKind::Local,
            15,
            Some(8192),
        ));
        let ctx = make_context(dir.path(), stub);
        let started = TerminalTool::new()
            .execute(
                json!({"action": "bg_start", "command": "printf alias-ok"}),
                &ctx,
            )
            .await
            .unwrap();
        let id = started.metadata["id"].as_str().unwrap().to_owned();
        let manager = ProcessManageTool::new();

        let polled = manager
            .execute(json!({"action": "poll", "job_id": null, "id": &id}), &ctx)
            .await
            .unwrap();
        assert_eq!(polled.metadata["id"], json!(id.as_str()));

        let conflict = manager
            .execute(
                json!({"action": "poll", "job_id": &id, "process_id": &id}),
                &ctx,
            )
            .await;
        assert!(
            conflict.is_err(),
            "two non-null job aliases must be rejected as ambiguous"
        );

        let listed = manager
            .execute(json!({"action": "list", "session_id": null}), &ctx)
            .await
            .unwrap();
        assert_eq!(listed.metadata["count"], json!(1));

        let closed = manager
            .execute(json!({"action": "close", "job_id": &id}), &ctx)
            .await
            .unwrap();
        assert_eq!(closed.metadata["removed"], json!(true));
    }

    #[tokio::test]
    async fn process_manage_enforces_local_backend_check_after_null_session() {
        let dir = TempDir::new().unwrap();
        let stub = Arc::new(StubTerminal::new(
            TerminalBackendKind::Docker,
            30,
            Some(1024),
        ));
        let ctx = make_context(dir.path(), stub);

        for args in [
            json!({"action": "list", "session_id": null}),
            json!({"action": "poll", "job_id": "job", "session_id": null}),
        ] {
            let error = ProcessManageTool::new()
                .execute(args, &ctx)
                .await
                .unwrap_err();
            assert!(matches!(&error, HermesError::Security(_)), "{error}");
            assert!(
                error
                    .to_string()
                    .contains("only supported on the local terminal backend"),
                "{error}"
            );
        }

        let error = ProcessManageTool::new()
            .execute(json!({"action": "list", "session_id": 42}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(&error, HermesError::Tool(_)), "{error}");
        assert!(
            error.to_string().contains("'session_id' must be a string"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn rejects_case_insensitive_duplicate_env_keys() {
        let dir = TempDir::new().unwrap();
        let stub = Arc::new(StubTerminal::new(TerminalBackendKind::Local, 15, Some(256)));
        let ctx = make_context(dir.path(), stub.clone());

        for env in [
            json!({"FOO": "a", "foo": "b"}),
            json!({"FOO": "a", "Foo": "b"}),
            json!({"Mixed_Case": "a", "mixed_case": "b"}),
        ] {
            let error = TerminalTool::new()
                .execute(json!({"command": "echo hi", "env": env}), &ctx)
                .await
                .unwrap_err();
            assert!(
                matches!(&error, HermesError::Security(_)),
                "env={env}: {error}"
            );
            assert!(
                error.to_string().contains("differ only in letter case"),
                "env={env}: {error}"
            );
        }
        assert!(stub.recorded.lock().unwrap().is_none());

        TerminalTool::new()
            .execute(
                json!({"command": "echo hi", "env": {"FOO": "a", "bar": "b"}}),
                &ctx,
            )
            .await
            .unwrap();
        let request = stub.recorded.lock().unwrap().clone().unwrap();
        assert_eq!(request.env.get("FOO").map(String::as_str), Some("a"));
        assert_eq!(request.env.get("bar").map(String::as_str), Some("b"));
    }

    #[tokio::test]
    async fn rejects_untrimmed_whitespace_only_and_control_character_cwd() {
        let dir = TempDir::new().unwrap();
        std::fs::create_dir(dir.path().join("sub")).unwrap();
        let stub = Arc::new(StubTerminal::new(TerminalBackendKind::Local, 15, Some(256)));
        let ctx = make_context(dir.path(), stub.clone());

        for (cwd, expected) in [
            ("", "must not be empty"),
            ("   ", "must not be empty"),
            ("\t", "must not be empty"),
            (" sub", "leading or trailing whitespace"),
            ("sub ", "leading or trailing whitespace"),
            ("sub\u{0}", "NUL bytes"),
            ("sub\u{1b}", "control characters"),
        ] {
            let error = TerminalTool::new()
                .execute(json!({"command": "pwd", "cwd": cwd}), &ctx)
                .await
                .unwrap_err();
            assert!(
                matches!(&error, HermesError::Tool(_)),
                "cwd={cwd:?}: {error}"
            );
            assert!(error.to_string().contains(expected), "cwd={cwd:?}: {error}");
        }
        let error = TerminalTool::new()
            .execute(json!({"command": "pwd", "workdir": " sub "}), &ctx)
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("'workdir' must not have leading or trailing whitespace"),
            "{error}"
        );
        assert!(stub.recorded.lock().unwrap().is_none());

        TerminalTool::new()
            .execute(json!({"command": "pwd", "cwd": "sub"}), &ctx)
            .await
            .unwrap();
        let request = stub.recorded.lock().unwrap().clone().unwrap();
        assert_eq!(request.cwd, Some(ctx.path_policy.root().join("sub")));
    }

    #[tokio::test]
    async fn process_manage_rejects_control_character_and_oversized_stdin() {
        let dir = TempDir::new().unwrap();
        let stub = Arc::new(StubTerminal::new(
            TerminalBackendKind::Local,
            15,
            Some(8192),
        ));
        let ctx = make_context(dir.path(), stub);
        let started = TerminalTool::new()
            .execute(
                json!({"action": "bg_start", "command": "cat", "stdin": true}),
                &ctx,
            )
            .await
            .unwrap();
        let id = started.metadata["id"].as_str().unwrap().to_owned();
        let manager = ProcessManageTool::new();

        for data in ["bad\u{0}data", "bad\u{1b}data"] {
            for action in ["write", "submit"] {
                let error = manager
                    .execute(json!({"action": action, "job_id": &id, "data": data}), &ctx)
                    .await
                    .unwrap_err();
                assert!(matches!(&error, HermesError::Tool(_)), "{action}: {error}");
                assert!(
                    error.to_string().contains("must not contain"),
                    "{action}: {error}"
                );
            }
        }

        // Plain writes refuse the interactive submission characters: shells
        // and TTY line disciplines treat newline and carriage return as Enter.
        for data in ["plain\nline", "plain\rline", "plain\r\nline"] {
            let error = manager
                .execute(
                    json!({"action": "write", "job_id": &id, "data": data}),
                    &ctx,
                )
                .await
                .unwrap_err();
            assert!(
                error.to_string().contains("must not contain"),
                "{data:?}: {error}"
            );
        }

        // Hidden and bidirectional Unicode is refused in every mode.
        for data in [
            "line\u{2028}sep",
            "para\u{2029}sep",
            "zero\u{200B}width",
            "bidi\u{202E}spoof",
            "mark\u{2066}iso",
            "bom\u{FEFF}mark",
        ] {
            for action in ["write", "submit"] {
                let error = manager
                    .execute(json!({"action": action, "job_id": &id, "data": data}), &ctx)
                    .await
                    .unwrap_err();
                assert!(matches!(&error, HermesError::Tool(_)), "{action}: {error}");
                assert!(
                    error.to_string().contains("invisible or bidirectional"),
                    "{action}: {data:?}: {error}"
                );
            }
        }

        let oversized = "a".repeat(super::MAX_STDIN_WRITE_BYTES + 1);
        let error = manager
            .execute(
                json!({"action": "write", "job_id": &id, "data": oversized}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("exceeds"), "{error}");

        // Plain writes still accept the documented line-editing character,
        // and submit still delivers the documented submission characters.
        let accepted = "ok\ttab";
        let written = manager
            .execute(
                json!({"action": "write", "job_id": &id, "data": accepted}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(
            written.metadata["bytes_written"].as_u64(),
            Some(u64::try_from(accepted.len()).unwrap())
        );
        let submitted = manager
            .execute(
                json!({"action": "submit", "job_id": &id, "data": "line\r"}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(submitted.metadata["bytes_written"].as_u64(), Some(6));

        let closed = manager
            .execute(json!({"action": "close", "job_id": &id}), &ctx)
            .await
            .unwrap();
        assert_eq!(closed.metadata["removed"], json!(true));
    }

    #[tokio::test]
    async fn bg_start_clamps_requested_timeout_to_background_max() {
        let dir = TempDir::new().unwrap();
        let stub = Arc::new(StubTerminal::new(
            TerminalBackendKind::Local,
            30,
            Some(4096),
        ));
        let mut ctx = make_context(dir.path(), stub);
        ctx.bg_processes =
            Arc::new(BackgroundProcessRegistry::new(dir.path().to_path_buf()).with_timeout(2));

        let started = TerminalTool::new()
            .execute(
                json!({
                    "action": "bg_start",
                    "command": "printf timeout-clamped",
                    "timeout_secs": u64::MAX
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(started.metadata["timeout_secs"], json!(2));
        assert_eq!(started.metadata["max_timeout_secs"], json!(2));
        assert!(
            started.metadata["timeout_secs"].as_u64().unwrap() <= hermes_terminal::MAX_TIMEOUT_SECS
        );

        let id = started.metadata["id"].as_str().unwrap().to_owned();
        let closed = ProcessManageTool::new()
            .execute(json!({"action": "close", "job_id": &id}), &ctx)
            .await
            .unwrap();
        assert_eq!(closed.metadata["removed"], json!(true));

        // A registry configured with an excessive ceiling is still capped by
        // the workspace-wide MAX_TIMEOUT_SECS limit.
        ctx.bg_processes = Arc::new(
            BackgroundProcessRegistry::new(dir.path().to_path_buf())
                .with_timeout(1)
                .with_max_timeout(u64::MAX),
        );
        let capped = TerminalTool::new()
            .execute(
                json!({
                    "action": "bg_start",
                    "command": "printf global-cap",
                    "timeout_secs": u64::MAX
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(
            capped.metadata["timeout_secs"],
            json!(hermes_terminal::MAX_TIMEOUT_SECS)
        );
        assert_eq!(
            capped.metadata["max_timeout_secs"],
            json!(hermes_terminal::MAX_TIMEOUT_SECS)
        );
        let capped_id = capped.metadata["id"].as_str().unwrap().to_owned();
        ProcessManageTool::new()
            .execute(json!({"action": "close", "job_id": &capped_id}), &ctx)
            .await
            .unwrap();
    }

    #[test]
    fn render_exec_output_never_exceeds_hard_cap_and_keeps_markers() {
        let output = ExecOutput {
            exit_code: 7,
            stdout: "🙂".repeat(HARD_MAX_OUTPUT_BYTES / 4 + 16),
            stderr: "e".repeat(4096),
            truncated: true,
            timed_out: true,
            duration_ms: 0,
        };
        let (rendered, clamped) = super::render_exec_output(&output, &SecretScope::default(), &[]);
        assert!(clamped, "oversized output must report local clamping");
        assert!(
            rendered.len() <= HARD_MAX_OUTPUT_BYTES,
            "rendered output was {} bytes",
            rendered.len()
        );
        assert!(rendered.contains("[command timed out]"));
        assert!(rendered.contains("was not undone"), "{rendered}");
        assert!(
            rendered.contains("instead of re-running all of it"),
            "{rendered}"
        );
        assert!(rendered.contains("[exit code 7]"));
        assert!(rendered.ends_with("[output truncated]"));

        let small = ExecOutput {
            exit_code: 0,
            stdout: "ok".to_owned(),
            stderr: String::new(),
            truncated: false,
            timed_out: false,
            duration_ms: 0,
        };
        assert_eq!(
            super::render_exec_output(&small, &SecretScope::default(), &[]),
            ("ok".to_owned(), false)
        );
    }

    #[test]
    fn render_exec_output_marks_renderer_local_truncation() {
        let output = ExecOutput {
            exit_code: 0,
            stdout: "a".repeat(HARD_MAX_OUTPUT_BYTES - 8),
            stderr: "b".repeat(64),
            truncated: false,
            timed_out: false,
            duration_ms: 0,
        };
        let (rendered, clamped) = super::render_exec_output(&output, &SecretScope::default(), &[]);
        assert!(clamped, "renderer must report local truncation");
        assert!(
            rendered.len() <= HARD_MAX_OUTPUT_BYTES,
            "rendered output was {} bytes",
            rendered.len()
        );
        assert!(
            rendered.ends_with("[output truncated]"),
            "renderer-local truncation needs a textual marker"
        );
    }

    #[test]
    fn render_exec_output_announces_each_cut_stream_with_counted_notices() {
        // Both streams overflow the shared body budget, so each clamped
        // stream keeps its start and its end around a counted notice naming
        // what was dropped; the response stays within the hard cap and the
        // marker block still terminates it.
        let output = ExecOutput {
            exit_code: 0,
            stdout: "S".repeat(HARD_MAX_OUTPUT_BYTES - 8),
            stderr: "E".repeat(400_000),
            truncated: false,
            timed_out: false,
            duration_ms: 0,
        };
        let (rendered, clamped) = super::render_exec_output(&output, &SecretScope::default(), &[]);
        assert!(clamped, "oversized streams must report local clamping");
        assert!(
            rendered.len() <= HARD_MAX_OUTPUT_BYTES,
            "{}",
            rendered.len()
        );
        assert!(rendered.starts_with("SSSS"), "{rendered}");
        assert!(
            rendered.contains("[STDOUT TRUNCATED - ") && rendered.contains(" bytes omitted"),
            "{rendered}"
        );
        // The stderr share is below its own length, so it is elided too, with
        // its own counted notice and both of its ends kept.
        assert!(rendered.contains("[STDERR TRUNCATED - "), "{rendered}");
        let stderr_section = rendered.find("[stderr]\n");
        assert!(stderr_section.is_some(), "{rendered}");
        let before_header = &rendered[..stderr_section.unwrap_or_default()];
        assert!(
            before_header.trim_end().ends_with('S'),
            "the stdout tail must survive the clamp: {before_header}"
        );
        assert!(rendered.contains("EEEE"), "{rendered}");
        assert!(rendered.ends_with("[output truncated]"));

        // A single oversized stream keeps its own ends around its notice.
        let stdout_only = ExecOutput {
            exit_code: 0,
            stdout: "A".repeat(HARD_MAX_OUTPUT_BYTES + 128),
            stderr: String::new(),
            truncated: false,
            timed_out: false,
            duration_ms: 0,
        };
        let (rendered, clamped) =
            super::render_exec_output(&stdout_only, &SecretScope::default(), &[]);
        assert!(clamped);
        assert!(
            rendered.len() <= HARD_MAX_OUTPUT_BYTES,
            "{}",
            rendered.len()
        );
        assert!(rendered.starts_with("AAAA"), "{rendered}");
        assert!(
            rendered.contains("AAAA\n\n... [STDOUT TRUNCATED - "),
            "{rendered}"
        );
        assert!(rendered.ends_with("AAAA\n[output truncated]"), "{rendered}");
    }

    #[test]
    fn schemas_forbid_additional_properties() {
        let terminal = TerminalTool::new().parameters_schema();
        assert_eq!(terminal["additionalProperties"], json!(false));
        assert_eq!(
            terminal["properties"]["cwd"]["type"],
            json!("string"),
            "documented aliases must stay in the schema"
        );
        let manage = ProcessManageTool::new().parameters_schema();
        assert_eq!(manage["additionalProperties"], json!(false));
        for alias in ["session_id", "job_id", "id", "process_id"] {
            assert!(
                manage["properties"][alias]["type"].is_string(),
                "alias {alias} missing from the schema"
            );
        }
    }

    #[tokio::test]
    async fn rejects_unknown_top_level_arguments_for_both_tools() {
        let dir = TempDir::new().unwrap();
        let terminal: Arc<dyn TerminalBackend> =
            Arc::new(LocalTerminal::new(dir.path().to_path_buf()));
        let ctx = make_context(dir.path(), terminal);

        for args in [
            json!({"command": "echo hi", "verbose": true}),
            json!({"action": "bg_list", "extra": 1}),
            json!({"action": "bg_kill", "id": "job", "force": true}),
        ] {
            let error = TerminalTool::new()
                .execute(args.clone(), &ctx)
                .await
                .unwrap_err();
            assert!(
                error.to_string().contains("unknown argument"),
                "{args}: {error}"
            );
        }
        for args in [
            json!({"action": "list", "verbose": true}),
            json!({"action": "poll", "job_id": "job", "extra": 1}),
        ] {
            let error = ProcessManageTool::new()
                .execute(args.clone(), &ctx)
                .await
                .unwrap_err();
            assert!(
                error.to_string().contains("unknown argument"),
                "{args}: {error}"
            );
        }

        // Documented aliases and explicit nulls keep working.
        TerminalTool::new()
            .execute(
                json!({"command": "echo hi", "cwd": null, "workdir": null}),
                &ctx,
            )
            .await
            .unwrap();
        ProcessManageTool::new()
            .execute(json!({"action": "list", "session_id": null}), &ctx)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn foreground_omitted_timeout_uses_documented_default_not_ceiling() {
        let dir = TempDir::new().unwrap();
        assert_eq!(
            DEFAULT_FOREGROUND_TIMEOUT_SECS,
            hermes_terminal::DEFAULT_TIMEOUT_SECS
        );
        let stub = Arc::new(StubTerminal::new(
            TerminalBackendKind::Local,
            u64::MAX,
            None,
        ));
        let ctx = make_context(dir.path(), stub.clone());

        // An omitted timeout resolves to the documented default, not the
        // configured 24-hour ceiling.
        TerminalTool::new()
            .execute(json!({"command": "echo hi"}), &ctx)
            .await
            .unwrap();
        let req = stub.recorded.lock().unwrap().clone().unwrap();
        assert_eq!(req.timeout_secs, Some(DEFAULT_FOREGROUND_TIMEOUT_SECS));

        // Explicit timeouts still pass through, clamped to the ceiling.
        TerminalTool::new()
            .execute(json!({"command": "echo hi", "timeout_secs": 5_000}), &ctx)
            .await
            .unwrap();
        let req = stub.recorded.lock().unwrap().clone().unwrap();
        assert_eq!(req.timeout_secs, Some(5_000));
        TerminalTool::new()
            .execute(
                json!({"command": "echo hi", "timeout_secs": u64::MAX}),
                &ctx,
            )
            .await
            .unwrap();
        let req = stub.recorded.lock().unwrap().clone().unwrap();
        assert_eq!(req.timeout_secs, Some(hermes_terminal::MAX_TIMEOUT_SECS));

        // A configured ceiling below the documented default still wins.
        let small = Arc::new(StubTerminal::new(TerminalBackendKind::Local, 15, Some(256)));
        let small_ctx = make_context(dir.path(), small.clone());
        TerminalTool::new()
            .execute(json!({"command": "echo hi"}), &small_ctx)
            .await
            .unwrap();
        let req = small.recorded.lock().unwrap().clone().unwrap();
        assert_eq!(req.timeout_secs, Some(15));
    }

    #[tokio::test]
    async fn zero_configured_limits_fail_closed() {
        let dir = TempDir::new().unwrap();
        let stub = Arc::new(StubTerminal::new(TerminalBackendKind::Local, 15, Some(0)));
        let ctx = make_context(dir.path(), stub);

        let error = TerminalTool::new()
            .execute(json!({"command": "echo hi"}), &ctx)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("greater than zero"), "{error}");

        // A registry whose default output bound is zero is refused for
        // background starts instead of spawning with bounding disabled.
        let mut bg_ctx = make_context(
            dir.path(),
            Arc::new(StubTerminal::new(
                TerminalBackendKind::Local,
                15,
                Some(4096),
            )),
        );
        bg_ctx.bg_processes = Arc::new(BackgroundProcessRegistry::with_limits(
            dir.path().to_path_buf(),
            0,
        ));
        let error = TerminalTool::new()
            .execute(
                json!({"action": "bg_start", "command": "printf nope"}),
                &bg_ctx,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("greater than zero"), "{error}");
    }

    #[tokio::test]
    async fn zero_configured_max_timeout_fails_closed() {
        let dir = TempDir::new().unwrap();
        // A backend whose configured deadline ceiling is zero is refused
        // outright rather than clamped into a one-second budget.
        let stub = Arc::new(StubTerminal::new(TerminalBackendKind::Local, 0, Some(256)));
        let ctx = make_context(dir.path(), stub.clone());
        let error = TerminalTool::new()
            .execute(json!({"command": "echo hi"}), &ctx)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("greater than zero"), "{error}");
        assert!(stub.recorded.lock().unwrap().is_none());

        // The shared ceiling resolver rejects zero and caps excessive values.
        assert!(super::effective_max_timeout_secs(0).is_err());
        assert_eq!(super::effective_max_timeout_secs(7).unwrap(), 7);
        assert_eq!(
            super::effective_max_timeout_secs(u64::MAX).unwrap(),
            hermes_terminal::MAX_TIMEOUT_SECS
        );
    }

    #[tokio::test]
    async fn oversized_command_and_env_maps_are_rejected() {
        let dir = TempDir::new().unwrap();
        let stub = Arc::new(StubTerminal::new(TerminalBackendKind::Local, 15, Some(256)));
        let ctx = make_context(dir.path(), stub.clone());

        let oversized = format!("echo {}", "a".repeat(MAX_COMMAND_BYTES));
        let error = TerminalTool::new()
            .execute(json!({"command": oversized}), &ctx)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("exceeds the"), "{error}");
        assert!(stub.recorded.lock().unwrap().is_none());

        let mut too_many = serde_json::Map::new();
        for index in 0..=MAX_ENV_ENTRIES {
            too_many.insert(format!("VAR_{index}"), json!("1"));
        }
        let error = TerminalTool::new()
            .execute(json!({"command": "echo hi", "env": too_many}), &ctx)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("at most"), "{error}");

        let long_key = format!("K{}", "k".repeat(MAX_ENV_KEY_BYTES));
        let error = TerminalTool::new()
            .execute(
                json!({"command": "echo hi", "env": {(long_key): "1"}}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("must not exceed"), "{error}");

        let long_value = "v".repeat(MAX_ENV_VALUE_BYTES + 1);
        let error = TerminalTool::new()
            .execute(
                json!({"command": "echo hi", "env": {"VAR": long_value}}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("must not exceed"), "{error}");

        let mut oversized_total = serde_json::Map::new();
        for index in 0..(MAX_ENV_TOTAL_BYTES / 2_048) {
            oversized_total.insert(format!("VAR_{index}"), json!("v".repeat(2_048)));
        }
        let error = TerminalTool::new()
            .execute(json!({"command": "echo hi", "env": oversized_total}), &ctx)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("combined limit"), "{error}");
        assert!(stub.recorded.lock().unwrap().is_none());

        // A small valid environment still passes.
        TerminalTool::new()
            .execute(json!({"command": "echo hi", "env": {"FOO": "bar"}}), &ctx)
            .await
            .unwrap();
        let request = stub.recorded.lock().unwrap().clone().unwrap();
        assert_eq!(request.env.get("FOO").map(String::as_str), Some("bar"));
    }

    #[tokio::test]
    async fn job_and_session_identifiers_are_bounded_and_printable() {
        for args in [
            json!({"job_id": "a".repeat(MAX_JOB_ID_BYTES + 1)}),
            json!({"job_id": "bad\u{1b}id"}),
            json!({"job_id": "tab\tid"}),
            json!({"job_id": "unicode\u{00e9}id"}),
            json!({"job_id": " "}),
            json!({"job_id": ""}),
        ] {
            assert!(super::process_job_id(&args).is_err(), "{args:?}");
        }
        assert!(
            super::required_string_or_alias(
                &json!({"id": "a".repeat(MAX_JOB_ID_BYTES + 1)}),
                "id",
                "process_id"
            )
            .is_err()
        );
        assert_eq!(
            super::process_job_id(&json!({"job_id": "a".repeat(MAX_JOB_ID_BYTES)})).unwrap(),
            "a".repeat(MAX_JOB_ID_BYTES)
        );
        assert_eq!(
            super::process_job_id(&json!({"job_id": "job-123"})).unwrap(),
            "job-123"
        );

        // An oversized session id is refused before any session comparison.
        let dir = TempDir::new().unwrap();
        let stub = Arc::new(StubTerminal::new(
            TerminalBackendKind::Local,
            15,
            Some(8192),
        ));
        let ctx = make_context(dir.path(), stub);
        let error = ProcessManageTool::new()
            .execute(
                json!({"action": "list", "session_id": "s".repeat(MAX_JOB_ID_BYTES + 1)}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("exceeds the"), "{error}");
    }

    #[tokio::test]
    async fn unknown_job_ids_never_reflect_secrets() {
        let dir = TempDir::new().unwrap();
        let terminal: Arc<dyn TerminalBackend> =
            Arc::new(LocalTerminal::new(dir.path().to_path_buf()));
        let mut ctx = make_context(dir.path(), terminal);
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("REFLECT_TOKEN", "reflect-secret-value-99")
            .unwrap();
        ctx.secrets = Arc::new(secrets);
        let sentinel = "reflect-secret-value-99";

        let manager = ProcessManageTool::new();
        let missing = manager
            .execute(json!({"action": "kill", "job_id": sentinel}), &ctx)
            .await
            .unwrap();
        assert!(missing.is_error);
        assert!(!missing.output.contains(sentinel), "{}", missing.output);
        assert!(missing.output.contains("[REDACTED]"), "{}", missing.output);
        assert_eq!(missing.metadata["id"], json!("[REDACTED]"));

        let missing_bg = TerminalTool::new()
            .execute(json!({"action": "bg_kill", "id": sentinel}), &ctx)
            .await
            .unwrap();
        assert!(missing_bg.is_error);
        assert!(
            !missing_bg.output.contains(sentinel),
            "{}",
            missing_bg.output
        );
        assert!(
            missing_bg.output.contains("[REDACTED]"),
            "{}",
            missing_bg.output
        );

        let closed = manager
            .execute(json!({"action": "close", "job_id": sentinel}), &ctx)
            .await
            .unwrap();
        assert!(!closed.output.contains(sentinel), "{}", closed.output);

        // Registry not-found errors are redacted at the tool boundary too.
        let error = manager
            .execute(json!({"action": "poll", "job_id": sentinel}), &ctx)
            .await
            .unwrap_err();
        assert!(!error.to_string().contains(sentinel), "{error}");
        assert!(error.to_string().contains("[REDACTED]"), "{error}");
    }

    #[tokio::test]
    async fn caller_controlled_error_text_is_redacted_and_bounded() {
        let dir = TempDir::new().unwrap();
        let terminal: Arc<dyn TerminalBackend> =
            Arc::new(LocalTerminal::new(dir.path().to_path_buf()));
        let mut ctx = make_context(dir.path(), terminal);
        let mut secrets = SecretScope::in_memory();
        let sentinel = "reflect-token-value-4711";
        secrets.set("REFLECT_ARG_TOKEN", sentinel).unwrap();
        ctx.secrets = Arc::new(secrets);

        // Unknown actions reflect only redacted text.
        let error = TerminalTool::new()
            .execute(json!({"action": sentinel, "command": "echo hi"}), &ctx)
            .await
            .unwrap_err();
        assert!(!error.to_string().contains(sentinel), "{error}");
        let error = ProcessManageTool::new()
            .execute(json!({"action": sentinel}), &ctx)
            .await
            .unwrap_err();
        assert!(!error.to_string().contains(sentinel), "{error}");

        // Unknown argument keys reflect only redacted text.
        let error = TerminalTool::new()
            .execute(json!({"command": "echo hi", "extra": sentinel}), &ctx)
            .await
            .unwrap_err();
        assert!(!error.to_string().contains(sentinel), "{error}");

        // Environment key validation messages reflect only redacted text:
        // non-string values, forbidden keys, and case-clashing pairs.
        let error = TerminalTool::new()
            .execute(json!({"command": "echo hi", "env": {sentinel: 42}}), &ctx)
            .await
            .unwrap_err();
        assert!(!error.to_string().contains(sentinel), "{error}");

        let mut forbidden = serde_json::Map::new();
        forbidden.insert(format!("AWS_{sentinel}"), json!("1"));
        let error = TerminalTool::new()
            .execute(json!({"command": "echo hi", "env": forbidden}), &ctx)
            .await
            .unwrap_err();
        assert!(!error.to_string().contains(sentinel), "{error}");

        let mut clashing = serde_json::Map::new();
        clashing.insert(format!("X-{sentinel}"), json!("1"));
        clashing.insert(format!("x-{}", sentinel.to_uppercase()), json!("2"));
        let error = TerminalTool::new()
            .execute(json!({"command": "echo hi", "env": clashing}), &ctx)
            .await
            .unwrap_err();
        assert!(!error.to_string().contains(sentinel), "{error}");
    }

    #[tokio::test]
    async fn foreground_output_redacts_session_secrets_from_both_streams() {
        let dir = TempDir::new().unwrap();
        let terminal: Arc<dyn TerminalBackend> = Arc::new(LocalTerminal::with_limits(
            dir.path().to_path_buf(),
            5,
            8192,
        ));
        let mut ctx = make_context(dir.path(), terminal);
        let mut secrets = SecretScope::in_memory();
        secrets.set("FG_TOKEN", "fg-secret-value-777").unwrap();
        ctx.secrets = Arc::new(secrets);
        let sentinel = "fg-secret-value-777";

        let result = TerminalTool::new()
            .execute(
                json!({"command": "printf 'out:fg-secret-value-777'; printf 'err:fg-secret-value-777' >&2; exit 3"}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(result.is_error);
        assert!(!result.output.contains(sentinel), "{}", result.output);
        assert!(result.output.contains("[REDACTED]"), "{}", result.output);
        assert!(result.output.contains("[stderr]"), "{}", result.output);
        assert!(result.output.contains("[exit code 3]"), "{}", result.output);
    }

    #[test]
    fn poll_log_and_wait_redact_and_hard_cap_output() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("SNAP_TOKEN", "snap-secret-value-314").unwrap();
        let sentinel = "snap-secret-value-314";

        let poll = ProcessPoll {
            id: "job-1".to_owned(),
            state: ProcessState::Running,
            exit_code: None,
            output: format!("out:{sentinel}"),
            output_bytes: 4 + sentinel.len(),
            captured_bytes: 4 + sentinel.len(),
            captured_lines: 1,
            total_bytes: u64::try_from(4 + sentinel.len()).unwrap(),
            capture_truncated: false,
        };
        let rendered = super::render_poll(&poll, &secrets);
        assert!(!rendered.output.contains(sentinel), "{}", rendered.output);
        assert!(
            rendered.output.contains("[REDACTED]"),
            "{}",
            rendered.output
        );

        let log = ProcessLog {
            id: "job-1".to_owned(),
            state: ProcessState::Running,
            exit_code: None,
            output: format!("log:{sentinel}"),
            offset: 0,
            limit: 1024,
            next_offset: None,
            captured_bytes: 4 + sentinel.len(),
            captured_lines: 1,
            total_bytes: u64::try_from(4 + sentinel.len()).unwrap(),
            truncated: false,
        };
        let rendered = super::render_log(&log, &secrets);
        assert!(!rendered.output.contains(sentinel), "{}", rendered.output);
        assert!(
            rendered.output.contains("[REDACTED]"),
            "{}",
            rendered.output
        );

        let wait = ProcessWait {
            id: "job-1".to_owned(),
            state: ProcessState::Exited { exit_code: 0 },
            exit_code: Some(0),
            timed_out: false,
            output: format!("wait:{sentinel}"),
            output_bytes: 5 + sentinel.len(),
            captured_bytes: 5 + sentinel.len(),
            captured_lines: 1,
            total_bytes: u64::try_from(5 + sentinel.len()).unwrap(),
            capture_truncated: false,
        };
        let rendered = super::render_wait(&wait, 100, &secrets);
        assert!(!rendered.output.contains(sentinel), "{}", rendered.output);
        assert!(
            rendered.output.contains("[REDACTED]"),
            "{}",
            rendered.output
        );

        // Oversized snapshots are hard-capped locally after redaction.
        let oversized = "x".repeat(HARD_MAX_OUTPUT_BYTES + 4096);
        let oversized_len = u64::try_from(oversized.len()).unwrap();
        let poll = ProcessPoll {
            id: "job-2".to_owned(),
            state: ProcessState::Running,
            exit_code: None,
            output: oversized.clone(),
            output_bytes: oversized.len(),
            captured_bytes: oversized.len(),
            captured_lines: 1,
            total_bytes: oversized_len,
            capture_truncated: false,
        };
        let rendered = super::render_poll(&poll, &SecretScope::default());
        assert!(rendered.output.len() <= HARD_MAX_OUTPUT_BYTES);
        assert_eq!(rendered.metadata["truncated"], json!(true));
        // The hard cap keeps the subprocess output's start and its end
        // around a counted notice instead of silently losing the middle.
        assert!(rendered.output.starts_with("xxxx"), "{}", rendered.output);
        assert!(rendered.output.ends_with("xxxx"), "{}", rendered.output);
        assert!(
            rendered.output.contains("[OUTPUT TRUNCATED - ")
                && rendered.output.contains(" bytes omitted out of "),
            "{}",
            rendered.output
        );

        let wait = ProcessWait {
            id: "job-2".to_owned(),
            state: ProcessState::Running,
            exit_code: None,
            timed_out: false,
            output: oversized.clone(),
            output_bytes: oversized.len(),
            captured_bytes: oversized.len(),
            captured_lines: 1,
            total_bytes: oversized_len,
            capture_truncated: false,
        };
        let rendered = super::render_wait(&wait, 100, &SecretScope::default());
        assert!(rendered.output.len() <= HARD_MAX_OUTPUT_BYTES);
        assert_eq!(rendered.metadata["truncated"], json!(true));
        assert!(rendered.output.starts_with("xxxx") && rendered.output.ends_with("xxxx"));
        assert!(
            rendered.output.contains("[OUTPUT TRUNCATED - ")
                && rendered.output.contains(" bytes omitted out of "),
            "{}",
            rendered.output
        );
    }

    #[test]
    fn log_next_offset_follows_the_locally_clamped_slice() {
        // A backend slice larger than its own documented limit is clamped
        // locally; the continuation cursor must advance by the bytes actually
        // returned so pagination never silently skips captured data.
        let oversized = "y".repeat(DEFAULT_LOG_LIMIT + 512);
        let log = ProcessLog {
            id: "job-1".to_owned(),
            state: ProcessState::Running,
            exit_code: None,
            output: oversized,
            offset: 0,
            limit: DEFAULT_LOG_LIMIT,
            next_offset: Some(DEFAULT_LOG_LIMIT + 512),
            captured_bytes: DEFAULT_LOG_LIMIT + 512,
            captured_lines: 1,
            total_bytes: u64::try_from(DEFAULT_LOG_LIMIT + 512).unwrap(),
            truncated: false,
        };
        let rendered = super::render_log(&log, &SecretScope::default());
        // The clamp keeps the data bytes only; the counted notice rides after
        // them and never moves the continuation cursor.
        assert!(rendered.output.starts_with(&"y".repeat(DEFAULT_LOG_LIMIT)));
        let expected_notice =
            hermes_core::truncation_notice(512, DEFAULT_LOG_LIMIT + 512, "OUTPUT", "bytes");
        assert!(
            rendered.output.contains(expected_notice.trim()),
            "{}",
            rendered.output
        );
        assert_eq!(
            rendered.output.len(),
            DEFAULT_LOG_LIMIT + expected_notice.len()
        );
        assert_eq!(rendered.metadata["truncated"], json!(true));
        assert_eq!(
            rendered.metadata["next_offset"].as_u64(),
            Some(u64::try_from(DEFAULT_LOG_LIMIT).unwrap()),
            "next_offset must match the data bytes returned, not the notice"
        );

        // Without local clamping the registry cursor is passed through.
        let small = ProcessLog {
            id: "job-1".to_owned(),
            state: ProcessState::Running,
            exit_code: None,
            output: "abc".to_owned(),
            offset: 10,
            limit: 1024,
            next_offset: Some(13),
            captured_bytes: 3,
            captured_lines: 1,
            total_bytes: 3,
            truncated: false,
        };
        let rendered = super::render_log(&small, &SecretScope::default());
        assert_eq!(rendered.metadata["next_offset"], json!(13));
        assert_eq!(rendered.metadata["truncated"], json!(false));
        assert_eq!(rendered.output, "abc");
    }

    #[test]
    fn log_limit_below_the_first_character_still_advances_the_cursor() {
        // A limit smaller than the first character must still return that
        // whole character: an empty slice reporting truncation at the same
        // offset would pin pagination to that position forever. The counted
        // notice rides after the data and never moves the cursor.
        let log = ProcessLog {
            id: "job-1".to_owned(),
            state: ProcessState::Running,
            exit_code: None,
            output: "🦀abc".to_owned(),
            offset: 0,
            limit: 1,
            next_offset: None,
            captured_bytes: 7,
            captured_lines: 1,
            total_bytes: 7,
            truncated: false,
        };
        let rendered = super::render_log(&log, &SecretScope::default());
        assert!(rendered.output.starts_with("🦀"), "{}", rendered.output);
        assert!(
            rendered
                .output
                .contains("[OUTPUT TRUNCATED - 3 bytes omitted out of 7 total]"),
            "{}",
            rendered.output
        );
        assert_eq!(rendered.metadata["truncated"], json!(true));
        assert_eq!(rendered.metadata["next_offset"], json!(4));
        assert!(
            rendered.metadata["next_offset"].as_u64().unwrap() > 0,
            "the continuation cursor must strictly advance"
        );
    }

    #[test]
    fn render_exec_output_redacts_session_secrets() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("EXEC_TOKEN", "exec-secret-value-555").unwrap();
        let sentinel = "exec-secret-value-555";
        let output = ExecOutput {
            exit_code: 0,
            stdout: format!("out:{sentinel}"),
            stderr: format!("err:{sentinel}"),
            truncated: false,
            timed_out: false,
            duration_ms: 0,
        };
        let (rendered, clamped) = super::render_exec_output(&output, &secrets, &[]);
        assert!(!clamped);
        assert!(!rendered.contains(sentinel), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(rendered.contains("[stderr]"), "{rendered}");
    }

    #[test]
    fn render_exec_output_redacts_short_sensitive_env_values() {
        let sentinel = "abcde";
        let output = ExecOutput {
            exit_code: 0,
            stdout: format!("out:{sentinel}"),
            stderr: format!("err:{sentinel}"),
            truncated: false,
            timed_out: false,
            duration_ms: 0,
        };
        let short_values = [sentinel.to_owned()];
        let (rendered, clamped) =
            super::render_exec_output(&output, &SecretScope::default(), &short_values);
        assert!(!clamped);
        assert!(!rendered.contains(sentinel), "{rendered}");
        assert_eq!(rendered.matches("[REDACTED]").count(), 2, "{rendered}");
    }

    #[test]
    fn render_exec_output_reserves_a_fair_share_for_stderr() {
        // A noisy stdout alone overflows the hard cap; stderr must survive.
        let output = ExecOutput {
            exit_code: 0,
            stdout: "o".repeat(HARD_MAX_OUTPUT_BYTES),
            stderr: "ERR-MARKER-42".to_owned(),
            truncated: false,
            timed_out: false,
            duration_ms: 0,
        };
        let (rendered, clamped) = super::render_exec_output(&output, &SecretScope::default(), &[]);
        assert!(clamped);
        assert!(
            rendered.len() <= HARD_MAX_OUTPUT_BYTES,
            "rendered output was {} bytes",
            rendered.len()
        );
        assert!(rendered.contains("[stderr]"), "{rendered}");
        assert!(
            rendered.contains("ERR-MARKER-42"),
            "stderr was starved by stdout"
        );

        // A noisy stderr cannot fully displace stdout either, and stderr
        // keeps at least a third of the body budget.
        let flipped = ExecOutput {
            exit_code: 0,
            stdout: "OUT-MARKER-42".to_owned(),
            stderr: "e".repeat(HARD_MAX_OUTPUT_BYTES),
            truncated: false,
            timed_out: false,
            duration_ms: 0,
        };
        let (rendered, clamped) = super::render_exec_output(&flipped, &SecretScope::default(), &[]);
        assert!(clamped);
        assert!(
            rendered.len() <= HARD_MAX_OUTPUT_BYTES,
            "rendered output was {} bytes",
            rendered.len()
        );
        assert!(rendered.contains("OUT-MARKER-42"), "stdout was starved");
        let stderr_section = rendered.split("[stderr]\n").nth(1).unwrap_or_default();
        assert!(
            stderr_section.len() >= HARD_MAX_OUTPUT_BYTES / 4,
            "stderr share was only {} bytes",
            stderr_section.len()
        );
    }

    #[test]
    fn render_exec_output_keeps_stderr_header_when_stdout_is_empty() {
        // Stderr alone keeps its section header, exactly as when both
        // streams are present, so an error-only result stays labeled.
        let output = ExecOutput {
            exit_code: 1,
            stdout: String::new(),
            stderr: "boom".to_owned(),
            truncated: false,
            timed_out: false,
            duration_ms: 0,
        };
        let (rendered, clamped) = super::render_exec_output(&output, &SecretScope::default(), &[]);
        assert!(!clamped);
        assert!(rendered.starts_with("[stderr]\n"), "{rendered}");
        assert!(rendered.contains("boom"), "{rendered}");
        assert!(rendered.contains("[exit code 1]"), "{rendered}");
    }

    #[test]
    fn render_exec_output_never_clips_the_truncation_marker() {
        // Streams that together exhaust the body budget after a backend
        // truncation: the newline inserted before the stderr header must be
        // reserved from the budget rather than taken from the marker's
        // tail, or the final hard cap slices the marker's last byte.
        let output = ExecOutput {
            exit_code: 0,
            stdout: format!("{}\n", "a".repeat(HARD_MAX_OUTPUT_BYTES - 40)),
            stderr: "e".repeat(32),
            truncated: true,
            timed_out: false,
            duration_ms: 0,
        };
        let (rendered, clamped) = super::render_exec_output(&output, &SecretScope::default(), &[]);
        assert!(clamped);
        assert!(
            rendered.len() <= HARD_MAX_OUTPUT_BYTES,
            "rendered output was {} bytes",
            rendered.len()
        );
        assert!(rendered.ends_with("[output truncated]"), "{rendered}");
    }

    #[test]
    fn background_list_stops_linearly_at_the_byte_budget() {
        let secrets = SecretScope::default();
        let processes: Vec<BackgroundProcessInfo> = (0..40)
            .map(|index| BackgroundProcessInfo {
                id: format!("job-{index:03}"),
                session_id: "session-a".to_owned(),
                owner_home: String::new(),
                command: "c".repeat(MAX_JOB_COMMAND_BYTES),
                cwd: PathBuf::from("w".repeat(super::MAX_JOB_CWD_BYTES)),
                state: ProcessState::Running,
                started_at: OffsetDateTime::now_utc(),
                finished_at: None,
                output_preview: "p".repeat(MAX_JOB_PREVIEW_BYTES),
            })
            .collect();
        let result = super::render_background_list(&processes, &secrets, "list").unwrap();

        assert!(
            result.output.len() <= MAX_LIST_OUTPUT_BYTES,
            "list output was {} bytes",
            result.output.len()
        );
        let payload: Value = serde_json::from_str(&result.output).unwrap();
        let jobs = payload["processes"].as_array().unwrap();
        let listed = jobs.len();
        assert!(listed > 0);
        assert!(
            listed < processes.len(),
            "the byte budget never limited the listing ({listed} jobs)"
        );
        assert_eq!(payload["count"], json!(40));
        assert_eq!(payload["listed"], json!(listed));
        assert_eq!(payload["omitted_count"], json!(40 - listed));
        assert_eq!(payload["truncated"], json!(true));
        assert_eq!(result.metadata["listed"], json!(listed));
        assert_eq!(result.metadata["omitted_count"], json!(40 - listed));
        for job in jobs {
            assert!(job["id"].as_str().is_some());
            assert!(job["command"].as_str().is_some());
        }
    }

    #[tokio::test]
    async fn rejects_invisible_and_bidi_unicode_in_cwd() {
        let dir = TempDir::new().unwrap();
        let stub = Arc::new(StubTerminal::new(TerminalBackendKind::Local, 15, Some(256)));
        let ctx = make_context(dir.path(), stub.clone());

        for cwd in [
            "sub\u{2028}",
            "sub\u{2029}",
            "su\u{202E}b",
            "sub\u{200B}",
            "sub\u{FEFF}",
            "sub\u{2066}",
        ] {
            let error = TerminalTool::new()
                .execute(json!({"command": "pwd", "cwd": cwd}), &ctx)
                .await
                .unwrap_err();
            assert!(
                error.to_string().contains("invisible or bidirectional"),
                "cwd={cwd:?}: {error}"
            );
        }
        assert!(stub.recorded.lock().unwrap().is_none());
    }

    #[test]
    fn smuggled_unicode_covers_format_and_separator_codepoints() {
        for character in [
            '\u{00AD}',
            '\u{034F}',
            '\u{0600}',
            '\u{0605}',
            '\u{061C}',
            '\u{06DD}',
            '\u{070F}',
            '\u{0890}',
            '\u{0891}',
            '\u{08E2}',
            '\u{180E}',
            '\u{200B}',
            '\u{200F}',
            '\u{2028}',
            '\u{2029}',
            '\u{202A}',
            '\u{202E}',
            '\u{2060}',
            '\u{2064}',
            '\u{2066}',
            '\u{206F}',
            '\u{110BD}',
            '\u{110CD}',
            '\u{13430}',
            '\u{1343F}',
            '\u{1BCA0}',
            '\u{1BCA3}',
            '\u{1D173}',
            '\u{1D17A}',
            '\u{E0001}',
            '\u{E0020}',
            '\u{E007F}',
            '\u{FEFF}',
            '\u{FFF9}',
            '\u{FFFB}',
        ] {
            assert!(super::is_smuggled_unicode(character), "{character:?}");
        }
        // Neighbors of the covered ranges stay visible and unflagged.
        for plain in [
            'a',
            'Z',
            '0',
            ' ',
            'é',
            '中',
            '🙂',
            '\t',
            '\n',
            '\u{200A}',
            '\u{0606}',
            '\u{E0000}',
        ] {
            assert!(!super::is_smuggled_unicode(plain), "{plain:?}");
        }
    }

    #[test]
    fn working_directory_arguments_reject_unconfined_path_spellings() {
        // Drive, UNC, and device spellings are refused by the lexical
        // validator on every platform, before any filesystem call.
        for bad in [
            "\\\\attacker\\share",
            "\\\\?\\C:\\Windows",
            "\\\\?\\GLOBALROOT\\Device\\HarddiskVolumeShadowCopy1",
            "\\\\.\\PhysicalDrive0",
            "//attacker/share",
            "//?/C:/Windows",
            "//./PhysicalDrive0",
            "C:relative",
            "c:\\Windows",
            "Z:",
            "\\Windows",
            "\\",
        ] {
            assert!(super::is_unconfined_path_spelling(bad), "{bad:?}");
            let error = super::validate_working_directory_argument("cwd", bad).unwrap_err();
            assert!(
                error.to_string().contains("path prefix"),
                "{bad:?}: {error}"
            );
        }
        for good in ["sub", "C", "c7", "a/b/c", ".", "sub dir"] {
            assert!(!super::is_unconfined_path_spelling(good), "{good:?}");
        }
    }

    #[test]
    fn lexical_confinement_rejects_escapes_above_the_root() {
        let root = TempDir::new().unwrap();
        let root = root.path();
        assert!(super::lexically_within(root, root));
        assert!(super::lexically_within(root, Path::new(".")));
        assert!(super::lexically_within(root, Path::new("sub")));
        assert!(super::lexically_within(root, Path::new("sub/../other")));
        let inside = root.join("sub");
        assert!(super::lexically_within(root, &inside));
        for escape in [
            Path::new("../etc"),
            Path::new("sub/../../etc"),
            Path::new("/etc"),
        ] {
            assert!(!super::lexically_within(root, escape), "{escape:?}");
        }
        let outside = root.join("..").join("elsewhere");
        assert!(!super::lexically_within(root, &outside));
    }

    #[tokio::test]
    async fn null_env_is_rejected_while_null_action_defaults() {
        let dir = TempDir::new().unwrap();
        let stub = Arc::new(StubTerminal::new(TerminalBackendKind::Local, 15, Some(256)));
        let ctx = make_context(dir.path(), stub.clone());

        // An explicit null env is rejected rather than treated as omitted,
        // so it never reaches the backend.
        TerminalTool::new()
            .execute(json!({"command": "echo hi", "env": null}), &ctx)
            .await
            .unwrap_err();
        assert!(stub.recorded.lock().unwrap().is_none());

        // An omitted env still defaults to an empty map.
        TerminalTool::new()
            .execute(json!({"command": "echo hi"}), &ctx)
            .await
            .unwrap();
        let req = stub.recorded.lock().unwrap().clone().unwrap();
        assert!(req.env.is_empty());

        // A null action falls back to the documented default action.
        TerminalTool::new()
            .execute(json!({"command": "echo hi", "action": null}), &ctx)
            .await
            .unwrap();
        ProcessManageTool::new()
            .execute(json!({"action": null}), &ctx)
            .await
            .unwrap();

        // Non-null wrong types are still rejected.
        for bad in [
            json!({"command": "echo hi", "env": 42}),
            json!({"command": "echo hi", "env": "PATH=/x"}),
            json!({"command": "echo hi", "action": 7}),
        ] {
            assert!(
                TerminalTool::new()
                    .execute(bad.clone(), &ctx)
                    .await
                    .is_err(),
                "{bad}"
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn omitted_cwd_survives_workspace_root_retargeting() {
        use std::os::unix::fs::symlink;

        let parent = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let workspace = parent.path().join("workspace");
        std::fs::create_dir(&workspace).unwrap();
        std::fs::write(workspace.join("inside-marker.txt"), "safe").unwrap();
        std::fs::write(outside.path().join("outside-marker.txt"), "escape").unwrap();

        let terminal: Arc<dyn TerminalBackend> = Arc::new(LocalTerminal::new(workspace.clone()));
        let ctx = make_context(&workspace, terminal);

        // After the context pins the root, the root path is renamed away and
        // replaced by a symlink to an outside directory. An omitted working
        // directory must still resolve to the validated (pinned) root rather
        // than the retargeted path.
        let moved = parent.path().join("workspace-moved");
        std::fs::rename(&workspace, &moved).unwrap();
        symlink(outside.path(), &workspace).unwrap();

        let result = TerminalTool::new()
            .execute(json!({"command": "ls"}), &ctx)
            .await
            .unwrap();
        assert!(!result.is_error, "{}", result.output);
        assert!(
            result.output.contains("inside-marker.txt"),
            "{}",
            result.output
        );
        assert!(
            !result.output.contains("outside-marker.txt"),
            "{}",
            result.output
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cwd_error_messages_redact_secret_bearing_paths() {
        let dir = TempDir::new().unwrap();
        let sentinel = "cwd-secret-value-4242";
        std::fs::write(dir.path().join(sentinel), "not a dir").unwrap();
        let terminal: Arc<dyn TerminalBackend> =
            Arc::new(LocalTerminal::new(dir.path().to_path_buf()));
        let mut ctx = make_context(dir.path(), terminal);
        let mut secrets = SecretScope::in_memory();
        secrets.set("CWD_TOKEN", sentinel).unwrap();
        ctx.secrets = Arc::new(secrets);

        let error = TerminalTool::new()
            .execute(json!({"command": "pwd", "cwd": sentinel}), &ctx)
            .await
            .unwrap_err();
        assert!(!error.to_string().contains(sentinel), "{error}");
        assert!(error.to_string().contains("[REDACTED]"), "{error}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cwd_confinement_errors_never_leak_secret_paths() {
        use std::os::unix::fs::symlink;

        let workspace = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let sentinel = "cwd-path-secret-88";
        let terminal: Arc<dyn TerminalBackend> =
            Arc::new(LocalTerminal::new(workspace.path().to_path_buf()));
        let mut ctx = make_context(workspace.path(), terminal);
        let mut secrets = SecretScope::in_memory();
        secrets.set("CWD_PATH_TOKEN", sentinel).unwrap();
        ctx.secrets = Arc::new(secrets);

        // A traversal symlink, a `..` escape, an absolute escape, and a
        // path beyond the component-depth budget: every underlying message
        // echoes the requested path, so each must come back redacted.
        symlink(
            outside.path(),
            workspace.path().join(format!("link-{sentinel}")),
        )
        .unwrap();
        let deep = format!("{sentinel}/{}", "d/".repeat(300));
        for cwd in [
            format!("link-{sentinel}"),
            format!("{sentinel}/../.."),
            format!("/{sentinel}"),
            deep,
        ] {
            let error = TerminalTool::new()
                .execute(json!({"command": "pwd", "cwd": cwd}), &ctx)
                .await
                .unwrap_err();
            assert!(!error.to_string().contains(sentinel), "{cwd}: {error}");
            assert!(error.to_string().contains("[REDACTED]"), "{cwd}: {error}");
        }
    }

    #[cfg(not(unix))]
    #[test]
    fn windows_cwd_validation_rejects_files_missing_paths_and_escapes() {
        let dir = TempDir::new().unwrap();
        std::fs::create_dir(dir.path().join("sub")).unwrap();
        std::fs::write(dir.path().join("file.txt"), "not a dir").unwrap();
        let terminal: Arc<dyn TerminalBackend> =
            Arc::new(StubTerminal::new(TerminalBackendKind::Local, 15, Some(256)));
        let ctx = make_context(dir.path(), terminal);

        // An omitted directory resolves through the same validated path as
        // an explicit one: the workspace root itself is checked.
        let (cwd, pinned) = super::resolve_cwd(&json!({}), &ctx, &ctx.secrets, &[]).unwrap();
        assert!(pinned.is_none());
        assert_eq!(cwd.as_deref(), Some(ctx.path_policy.root()));

        // A real subdirectory resolves inside the root.
        let (cwd, _) = super::resolve_cwd(&json!({"cwd": "sub"}), &ctx, &ctx.secrets, &[]).unwrap();
        let resolved = cwd.unwrap();
        assert!(resolved.starts_with(ctx.path_policy.root()));
        assert!(resolved.ends_with("sub"));

        // A file, a missing path, and escaping paths are all refused.
        for bad in ["file.txt", "missing", "..\\..", "C:\\Windows"] {
            assert!(
                super::resolve_cwd(&json!({"cwd": bad}), &ctx, &ctx.secrets, &[]).is_err(),
                "accepted {bad}"
            );
        }
    }
}
