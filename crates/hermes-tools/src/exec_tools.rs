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
                    "description": "Optional per-command timeout in seconds."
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
            other => Err(ToolError::InvalidArguments(format!(
                "unknown terminal action '{other}'; expected run, bg_start, bg_list, or bg_kill"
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
                    "description": "UTF-8 data for 'write' or 'submit'; submit appends one newline. Capped at 64 KiB, and NUL or control characters other than tab, newline, and carriage return are rejected."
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
            other => Err(ToolError::InvalidArguments(format!(
                "unknown process_manage action '{other}'; expected poll, log, wait, write, submit, close, list, or kill"
            ))
            .into()),
        }
    }
}

/// Reject a caller-supplied session id unless it is the current session.
///
/// Explicit `null` is treated as an omitted argument so it cannot shadow a
/// valid value or fail an otherwise session-scoped call.
fn validate_session_argument(args: &Value, ctx: &ToolContext) -> HermesResult<()> {
    let Some(value) = args.get("session_id").filter(|value| !value.is_null()) else {
        return Ok(());
    };
    let requested = value
        .as_str()
        .ok_or_else(|| ToolError::InvalidArguments("'session_id' must be a string".to_owned()))?;
    if requested != ctx.session_id.as_str() {
        return Err(HermesError::Security(
            "process_manage is strictly session-scoped; a session cannot manage another session's background processes".to_owned(),
        ));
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
    if id.trim().is_empty() {
        return Err(ToolError::InvalidArguments(format!(
            "'{key}' must not be empty"
        )));
    }
    Ok(id.to_owned())
}

fn poll_background(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
    let id = process_job_id(args)?;
    let snapshot = ctx.bg_processes.poll(ctx.session_id.as_str(), &id)?;
    Ok(render_poll(&snapshot))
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
        .log(ctx.session_id.as_str(), &id, offset, limit)?;
    Ok(render_log(&snapshot))
}

async fn wait_background(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
    let id = process_job_id(args)?;
    let requested = optional_u64(args, "timeout_ms")?.unwrap_or(MAX_WAIT_TIMEOUT_MS);
    let timeout_ms = requested.clamp(MIN_WAIT_TIMEOUT_MS, MAX_WAIT_TIMEOUT_MS);
    let snapshot = ctx
        .bg_processes
        .wait(ctx.session_id.as_str(), &id, timeout_ms)
        .await?;
    Ok(render_wait(&snapshot, timeout_ms))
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
    validate_stdin_data(&data)?;
    let payload = if submit { format!("{data}\n") } else { data };
    let snapshot = ctx
        .bg_processes
        .write(ctx.session_id.as_str(), &id, &payload, close_stdin)
        .await?;
    Ok(render_write(&snapshot, submit))
}

/// Reject stdin payloads that could smuggle binary or terminal-control bytes
/// into a running child process.
///
/// Tab, newline, and carriage return remain accepted because they are the
/// documented line-editing and TUI submission characters.
fn validate_stdin_data(data: &str) -> Result<(), ToolError> {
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
    Ok(())
}

fn close_background(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
    let id = process_job_id(args)?;
    match ctx.bg_processes.close(ctx.session_id.as_str(), &id)? {
        Some(outcome) => Ok(render_close(&outcome)),
        None => Ok(ToolResult {
            output: format!("background process '{id}' was not found"),
            is_error: true,
            metadata: json!({
                "action": "close",
                "id": id,
                "removed": false
            }),
        }),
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
        .kill_for_session(&id, ctx.session_id.as_str())?;
    let output = if killed {
        format!("killed background process {id}")
    } else {
        format!("background process '{id}' was not running or was not found")
    };
    Ok(ToolResult {
        output,
        is_error: !killed,
        metadata: json!({
            "action": "kill",
            "id": id,
            "killed": killed
        }),
    })
}

fn render_poll(snapshot: &ProcessPoll) -> ToolResult {
    ToolResult {
        output: snapshot.output.clone(),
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
            "truncated": snapshot.capture_truncated
        }),
    }
}

fn render_log(snapshot: &ProcessLog) -> ToolResult {
    // The registry already bounds slices; re-bound locally so a backend change
    // can never expand this response past the documented 64 KiB ceiling.
    let mut output = snapshot.output.clone();
    let clamped = truncate_string_to_boundary(&mut output, snapshot.limit.min(DEFAULT_LOG_LIMIT));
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
            "next_offset": snapshot.next_offset,
            "captured_bytes": snapshot.captured_bytes,
            "captured_lines": snapshot.captured_lines,
            "total_bytes": snapshot.total_bytes,
            "truncated": snapshot.truncated || clamped
        }),
    }
}

fn render_wait(snapshot: &ProcessWait, timeout_ms: u64) -> ToolResult {
    ToolResult {
        output: snapshot.output.clone(),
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
            "truncated": snapshot.capture_truncated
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

/// Execute one command through the configured foreground terminal backend.
async fn run_foreground(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
    let fg_timeout = ctx.terminal.max_timeout_secs().clamp(1, MAX_TIMEOUT_SECS);
    let limits = RequestLimits {
        default_timeout_secs: fg_timeout,
        max_timeout_secs: fg_timeout,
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
    let output = ctx.terminal.execute(&request).await?;
    let (rendered, render_truncated) = render_exec_output(&output);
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
fn start_background(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
    let terminal_output_cap = ctx
        .terminal
        .max_output_bytes()
        .map_or(HARD_MAX_OUTPUT_BYTES, |limit| {
            limit.min(HARD_MAX_OUTPUT_BYTES)
        });
    // Background jobs are spawned by the registry, so its configured ceiling
    // (not the foreground terminal backend's) is the effective per-job limit.
    let bg_max = ctx
        .bg_processes
        .max_timeout_secs()
        .clamp(1, MAX_TIMEOUT_SECS);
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
    let id = ctx.bg_processes.spawn_for_session_with_stdin(
        request,
        ctx.session_id.as_str(),
        pipe_stdin,
    )?;
    Ok(ToolResult {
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
fn list_background(ctx: &ToolContext) -> HermesResult<ToolResult> {
    let processes = ctx.bg_processes.list_for_session(ctx.session_id.as_str());
    render_background_list(&processes, &ctx.secrets, "bg_list")
}

/// Serialize a bounded, redacted background job list.
///
/// At most [`MAX_LISTED_JOBS`] jobs are echoed, each command/preview is
/// truncated on a UTF-8 boundary, and whole trailing jobs are dropped until the
/// pretty-printed JSON fits [`MAX_LIST_OUTPUT_BYTES`]. Dropping whole jobs keeps
/// the response valid JSON while the summary fields report every omission.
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
    let mut listed = Vec::with_capacity(count.min(MAX_LISTED_JOBS));
    let mut text_truncated = false;
    for info in ordered.into_iter().take(MAX_LISTED_JOBS) {
        let (job, job_truncated) = bounded_background_job(info, secrets);
        text_truncated |= job_truncated;
        listed.push(job);
    }
    loop {
        // `listed` is always a prefix of the priority-ordered jobs and holds at
        // most MAX_LISTED_JOBS entries, so this is the exact number of jobs the
        // response omits.
        let omitted_count = count.saturating_sub(listed.len());
        let truncated = text_truncated || omitted_count > 0;
        let mut payload = serde_json::Map::new();
        payload.insert("processes".to_owned(), serde_json::to_value(&listed)?);
        payload.insert("count".to_owned(), json!(count));
        payload.insert("listed".to_owned(), json!(listed.len()));
        payload.insert("truncated".to_owned(), json!(truncated));
        payload.insert("omitted_count".to_owned(), json!(omitted_count));
        let output = serde_json::to_string_pretty(&Value::Object(payload))?;
        if output.len() <= MAX_LIST_OUTPUT_BYTES || listed.is_empty() {
            return Ok(ToolResult {
                output,
                is_error: false,
                metadata: json!({
                    "action": action,
                    "count": count,
                    "listed": listed.len(),
                    "truncated": truncated,
                    "omitted_count": omitted_count,
                }),
            });
        }
        listed.pop();
    }
}

/// Clone one job snapshot with redacted, UTF-8-bounded echoed strings.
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
    let redacted = Redactor::redact_text(text, Some(secrets));
    let (bounded, truncated) = truncate_utf8(&redacted, max_bytes);
    (bounded.to_owned(), truncated)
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
fn truncate_string_to_boundary(text: &mut String, max_bytes: usize) -> bool {
    if text.len() <= max_bytes {
        return false;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    text.truncate(end);
    true
}

/// Request termination of a managed background process.
fn kill_background(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
    let id = required_string_or_alias(args, "id", "process_id")?;
    let killed = ctx
        .bg_processes
        .kill_for_session(&id, ctx.session_id.as_str())?;
    let output = if killed {
        format!("killed background process {id}")
    } else {
        format!("background process '{id}' was not running or was not found")
    };
    Ok(ToolResult {
        output,
        is_error: !killed,
        metadata: json!({
            "action": "bg_kill",
            "id": id,
            "killed": killed
        }),
    })
}

/// Build a normalized terminal request from model arguments.
fn build_request(
    args: &Value,
    ctx: &ToolContext,
    limits: RequestLimits,
) -> HermesResult<ExecRequest> {
    let command = required_string(args, "command")?;
    if command.trim().is_empty() {
        return Err(ToolError::InvalidArguments("'command' must not be empty".to_owned()).into());
    }
    let (cwd, cwd_fd) = resolve_cwd(args, ctx)?;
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
    let max_output_bytes = Some(
        raw_max_output_bytes.map_or(limits.max_output_bytes, |value| {
            value.min(limits.max_output_bytes)
        }),
    );
    Ok(ExecRequest {
        command,
        cwd,
        timeout_secs,
        env: parse_env(args)?,
        max_output_bytes,
        cwd_fd,
        secrets: Some(Arc::clone(&ctx.secrets)),
    })
}

/// Extract the optional working directory from `cwd` or its `workdir` alias.
///
/// Supplying both keys is rejected. Explicit `null` counts as omitted, and a
/// non-string value is rejected under whichever key supplied it. Accepted
/// paths must already be trimmed and must not contain NUL or control bytes.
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
fn validate_working_directory_argument(key: &str, path: &str) -> Result<(), ToolError> {
    if path.trim().is_empty() {
        return Err(ToolError::InvalidArguments(format!(
            "'{key}' must not be empty"
        )));
    }
    if path.trim() != path {
        return Err(ToolError::InvalidArguments(format!(
            "'{key}' must not have leading or trailing whitespace"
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
    Ok(())
}

/// Resolve and validate the command working directory.
///
/// Remote isolation backends never receive a host working directory (explicit
/// `cwd`/`workdir` arguments are rejected, and an omitted directory is dropped
/// to `None`). On Unix local backends, the directory is opened
/// descriptor-relative via [`hermes_security::PathPolicy::open_dir`] with
/// `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC` so a concurrent symlink swap before
/// `spawn()` cannot escape the workspace.
fn resolve_cwd(
    args: &Value,
    ctx: &ToolContext,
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
        let (dir_fd, resolved) = ctx.path_policy.open_dir(target).map_err(|error| {
            if matches!(
                &error,
                HermesError::Io(io_err) if io_err.kind() == std::io::ErrorKind::NotADirectory
            ) {
                ToolError::InvalidArguments(format!(
                    "terminal working directory is not a directory: {}",
                    target.display()
                ))
                .into()
            } else {
                error
            }
        })?;
        #[cfg(target_os = "linux")]
        {
            Ok((Some(resolved), Some(PinnedCwd::from_fd(dir_fd))))
        }
        #[cfg(all(unix, not(target_os = "linux")))]
        {
            // Non-Linux Unix platforms (including macOS) lack `/proc/self/fd`
            // magic links and workspace-wide `#![forbid(unsafe_code)]` forbids
            // `pre_exec`/`fchdir`. Keep `PathPolicy::open_dir` (`O_DIRECTORY |
            // O_NOFOLLOW | O_CLOEXEC`) validation while returning `None` for
            // `PinnedCwd` so `hermes-terminal` never weakens its fail-closed
            // descriptor-pinning guarantee.
            let _ = dir_fd;
            Ok((Some(resolved), None))
        }
    }
    #[cfg(not(unix))]
    {
        let cwd = match requested.as_deref() {
            Some(path) => ctx.path_policy.check_read(Path::new(path))?,
            None => ctx.path_policy.root().to_path_buf(),
        };
        if !cwd.is_dir() {
            return Err(ToolError::InvalidArguments(format!(
                "terminal working directory is not a directory: {}",
                cwd.display()
            ))
            .into());
        }
        Ok((Some(cwd), None))
    }
}

/// Parse an optional string-to-string environment map.
///
/// Keys that differ only by ASCII letter case are rejected: POSIX environments
/// are case-sensitive while Windows treats them case-insensitively, so echoing
/// both spellings would make child-process environment resolution ambiguous.
fn parse_env(args: &Value) -> HermesResult<BTreeMap<String, String>> {
    let Some(value) = args.get("env") else {
        return Ok(BTreeMap::new());
    };
    let object = value.as_object().ok_or_else(|| {
        ToolError::InvalidArguments("'env' must be an object of string values".to_owned())
    })?;
    let mut env = BTreeMap::new();
    let mut case_folded_keys: BTreeMap<String, String> = BTreeMap::new();
    for (key, value) in object {
        let value = value.as_str().ok_or_else(|| {
            ToolError::InvalidArguments(format!("environment variable '{key}' must be a string"))
        })?;
        validate_env_entry(key, value).map_err(HermesError::Security)?;
        if is_dangerous_env_key(key) {
            return Err(HermesError::Security(format!(
                "environment variable '{key}' is forbidden because it can alter process loading or command execution"
            )));
        }
        let case_folded = key.to_ascii_uppercase();
        if let Some(previous) = case_folded_keys.get(&case_folded) {
            return Err(HermesError::Security(format!(
                "environment variable keys '{previous}' and '{key}' differ only in letter case; refusing an ambiguous environment"
            )));
        }
        case_folded_keys.insert(case_folded, key.clone());
        env.insert(key.clone(), value.to_owned());
    }
    Ok(env)
}

/// Render stdout, stderr, and terminal-state markers without losing either
/// captured stream.
///
/// The returned text is guaranteed to be at most [`HARD_MAX_OUTPUT_BYTES`]; the
/// boolean reports whether this renderer (rather than the backend) truncated
/// the body to enforce that hard cap.
fn render_exec_output(output: &ExecOutput) -> (String, bool) {
    const TRUNCATION_MARKER: &str = "[output truncated]";
    let mut markers = String::new();
    if output.timed_out {
        append_marker(&mut markers, "[command timed out]");
    }
    if output.exit_code != 0 {
        append_marker(&mut markers, &format!("[exit code {}]", output.exit_code));
    }
    if output.truncated {
        append_marker(&mut markers, "[output truncated]");
    }

    let mut rendered = output.stdout.clone();
    if !output.stderr.is_empty() {
        if !rendered.is_empty() && !rendered.ends_with('\n') {
            rendered.push('\n');
        }
        rendered.push_str("[stderr]\n");
        rendered.push_str(&output.stderr);
    }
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
    let separator = usize::from(!rendered.is_empty() && !markers.is_empty());
    let body_budget = HARD_MAX_OUTPUT_BYTES
        .saturating_sub(markers.len())
        .saturating_sub(reserved_marker_len)
        .saturating_sub(separator);
    let mut clamped = truncate_string_to_boundary(&mut rendered, body_budget);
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
/// as ambiguous instead of silently preferring the primary key.
fn required_string_or_alias(args: &Value, key: &str, alias: &str) -> Result<String, ToolError> {
    let Some((selected, value)) = select_alias(args, &[key, alias])? else {
        return Err(ToolError::InvalidArguments(format!(
            "'{key}' must be a string"
        )));
    };
    value
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| ToolError::InvalidArguments(format!("'{selected}' must be a string")))
}

/// Extract an optional string field, falling back to `default`.
fn optional_string(args: &Value, key: &str, default: &str) -> Result<String, ToolError> {
    match args.get(key) {
        None => Ok(default.to_owned()),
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
    use hermes_terminal::{
        BackgroundProcessInfo, BackgroundProcessRegistry, ExecOutput, ExecRequest, LocalTerminal,
        ProcessState, TerminalBackend,
    };
    use serde_json::{Value, json};
    use tempfile::TempDir;
    use time::OffsetDateTime;

    use super::{
        DEFAULT_LOG_LIMIT, HARD_MAX_OUTPUT_BYTES, MAX_JOB_COMMAND_BYTES, MAX_JOB_PREVIEW_BYTES,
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
        #[cfg(unix)]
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
        ctx.bg_processes =
            Arc::new(BackgroundProcessRegistry::with_limits(dir.path(), 128).with_timeout(1));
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
        let sleep_event = tokio::time::timeout(Duration::from_secs(5), receiver.recv())
            .await
            .expect("background default deadline did not fire")
            .expect("broadcast closed");
        assert_eq!(sleep_event.id, sleeper_id);
        assert_eq!(sleep_event.state, hermes_terminal::ProcessState::TimedOut);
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
        for _ in 0..20 {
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
        assert_eq!(
            request.cwd,
            Some(std::fs::canonicalize(dir.path().join("sub")).unwrap())
        );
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

        let oversized = "a".repeat(super::MAX_STDIN_WRITE_BYTES + 1);
        let error = manager
            .execute(
                json!({"action": "write", "job_id": &id, "data": oversized}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("exceeds"), "{error}");

        let accepted = "ok\tline\r\n";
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
        let (rendered, clamped) = super::render_exec_output(&output);
        assert!(clamped, "oversized output must report local clamping");
        assert!(
            rendered.len() <= HARD_MAX_OUTPUT_BYTES,
            "rendered output was {} bytes",
            rendered.len()
        );
        assert!(rendered.contains("[command timed out]"));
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
        assert_eq!(super::render_exec_output(&small), ("ok".to_owned(), false));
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
        let (rendered, clamped) = super::render_exec_output(&output);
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
}
