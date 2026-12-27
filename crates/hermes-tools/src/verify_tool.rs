//! Project verification tool: argv-only phases, Compose state parsing, and
//! loopback readiness URL validation.
//!
//! `project_verify` exposes [`hermes_terminal::verify`] to the model as one
//! built-in tool. A phase is always an argv vector: the executable is spawned
//! directly, never through a shell, with a filtered child environment, a hard
//! deadline, and bounded output capture. Before anything is spawned the
//! working directory is confined through the session path policy and pinned
//! through its open directory descriptor on Linux; on every other platform
//! the directory is checked again right before the spawn, and the session
//! approval policy evaluates a shell-safe preview of the argv; the phase runs
//! only when that decision is [`ApprovalDecision::Allow`]. Captured output is
//! redacted against the session secrets before it is truncated and again
//! before it is returned.
//!
//! The other actions never spawn a process: they parse
//! `docker compose ps --format json` output, validate a loopback readiness
//! URL, and build the validated Compose probe recipe.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::time::Duration;

use hermes_core::{HermesError, HermesResult, SecretScope, TerminalBackendKind};
use hermes_security::{ApprovalDecision, Redactor};
use hermes_terminal::PinnedCwd;
use hermes_terminal::verify::{
    ComposeServiceStatus, MAX_VERIFY_ARG_BYTES, MAX_VERIFY_ARGS, MAX_VERIFY_OUTPUT_BYTES,
    MAX_VERIFY_TIMEOUT, VerifyError, VerifyPhase, VerifyPhaseResult, VerifyRecipe,
    compose_ps_recipe, parse_compose_ps_output, run_verify_phase_with_secrets,
    validate_readiness_url,
};
use serde_json::{Value, json};

use crate::trait_def::{Tool, ToolContext, ToolError, ToolResult};

/// Phase timeout applied when the caller omits `timeout_secs`.
const DEFAULT_PHASE_TIMEOUT_SECS: u64 = hermes_terminal::DEFAULT_TIMEOUT_SECS;

/// Maximum redacted bytes of caller-controlled text echoed back in an error.
const MAX_REFLECTED_BYTES: usize = 512;

/// Maximum serialized bytes of one `project_verify` report.
///
/// Every captured stream is bounded to [`MAX_VERIFY_OUTPUT_BYTES`] after
/// redaction and JSON escaping widens a byte by at most six, so two streams
/// plus the scalar fields always fit inside this bound.
const MAX_REPORT_BYTES: usize = 1_048_576;

/// Every argument accepted by `project_verify` across its actions.
const PROJECT_VERIFY_ARGUMENTS: [&str; 10] = [
    "action",
    "phase",
    "name",
    "program",
    "args",
    "timeout_secs",
    "cwd",
    "raw",
    "url",
    "project_name",
];

/// Arguments meaningful for action `phase`.
const PHASE_ARGUMENTS: [&str; 7] = [
    "action",
    "phase",
    "name",
    "program",
    "args",
    "timeout_secs",
    "cwd",
];

/// Arguments meaningful for action `compose_ps_parse`.
const COMPOSE_PS_PARSE_ARGUMENTS: [&str; 2] = ["action", "raw"];

/// Arguments meaningful for action `readiness_validate`.
const READINESS_VALIDATE_ARGUMENTS: [&str; 2] = ["action", "url"];

/// Arguments meaningful for action `compose_ps_recipe`.
const COMPOSE_PS_RECIPE_ARGUMENTS: [&str; 2] = ["action", "project_name"];

/// Run argv-only project verification phases and parse their supporting inputs.
#[derive(Debug, Clone, Copy, Default)]
pub struct ProjectVerifyTool;

impl ProjectVerifyTool {
    /// Create a `project_verify` tool.
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait::async_trait]
impl Tool for ProjectVerifyTool {
    fn name(&self) -> &str {
        "project_verify"
    }

    fn description(&self) -> &str {
        "Run one argv-only project verification phase (lint, test, build, verify-app, compose-probe), parse docker compose ps output, validate a loopback readiness URL, or build the compose probe recipe."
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
                    "enum": ["phase", "compose_ps_parse", "readiness_validate", "compose_ps_recipe"],
                    "description": "Verification operation. 'phase' runs one argv-only command; the other actions never spawn a process."
                },
                "phase": {
                    "type": "string",
                    "enum": ["lint", "test", "build", "verify-app", "compose-probe"],
                    "description": "Verification phase for action 'phase'."
                },
                "name": {
                    "type": "string",
                    "description": "Optional recipe name for action 'phase' (1 to 64 ASCII letters, digits, '.', '_', or '-'); defaults to the phase name."
                },
                "program": {
                    "type": "string",
                    "description": "Executable for action 'phase', spawned directly without a shell; shell programs and command wrappers are rejected."
                },
                "args": {
                    "type": "array",
                    "items": { "type": "string" },
                    "maxItems": MAX_VERIFY_ARGS,
                    "description": "Optional argv entries for action 'phase', passed without shell interpretation."
                },
                "timeout_secs": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_VERIFY_TIMEOUT.as_secs(),
                    "description": "Optional phase timeout in seconds; defaults to 120 and is clamped to 600."
                },
                "cwd": {
                    "type": "string",
                    "description": "Optional workspace-confined working directory for action 'phase'."
                },
                "raw": {
                    "type": "string",
                    "description": "docker compose ps --format json output for action 'compose_ps_parse'."
                },
                "url": {
                    "type": "string",
                    "description": "Readiness URL for action 'readiness_validate'; only loopback HTTP(S) targets with an explicit port are accepted."
                },
                "project_name": {
                    "type": "string",
                    "description": "Optional Compose project name for action 'compose_ps_recipe'."
                }
            },
            "required": ["action"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        reject_unknown_arguments(&args, &ctx.secrets)?;
        let action = optional_string(&args, "action")?.unwrap_or_default();
        match action.as_str() {
            "phase" => run_phase(&args, ctx).await,
            "compose_ps_parse" => parse_compose_ps(&args, ctx),
            "readiness_validate" => validate_readiness(&args, ctx),
            "compose_ps_recipe" => build_compose_recipe(&args, ctx),
            other => Err(ToolError::InvalidArguments(reflected(
                &format!(
                    "unknown project_verify action '{other}'; expected phase, compose_ps_parse, readiness_validate, or compose_ps_recipe"
                ),
                &ctx.secrets,
            ))
            .into()),
        }
    }
}

/// Run one argv-only verification phase.
///
/// Every argument is validated, the recipe is built, and the working
/// directory is confined and pinned before the approval policy is consulted;
/// the process is spawned only after the policy allows the argv preview. The
/// session secret scope redacts every captured stream before the phase output
/// is truncated. The validated directory descriptor stays open across the
/// spawn: Linux anchors the child to it through `/proc/self/fd`, while the
/// other platforms re-check the directory right before the spawn (see
/// `recheck_confined_phase_cwd`) because their spawn resolves a path.
async fn run_phase(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
    reject_arguments_outside(args, &PHASE_ARGUMENTS, "phase", &ctx.secrets)?;
    if ctx.terminal.kind() != TerminalBackendKind::Local {
        return Err(HermesError::Security(
            "project_verify phases spawn on the host and are only supported on the local terminal backend; remote isolation backends cannot run host commands".to_owned(),
        ));
    }
    let phase = parse_phase(&required_string(args, "phase")?, &ctx.secrets)?;
    let name = match optional_string(args, "name")? {
        Some(name) => name,
        None => phase.as_str().to_owned(),
    };
    let program = required_string(args, "program")?;
    if program.len() > MAX_VERIFY_ARG_BYTES {
        return Err(ToolError::InvalidArguments(format!(
            "'program' must not exceed {MAX_VERIFY_ARG_BYTES} bytes"
        ))
        .into());
    }
    let arg_entries = string_array(args, "args")?;
    let timeout = phase_timeout(args)?;
    let recipe = VerifyRecipe::new(phase, name, program, arg_entries, timeout)
        .map_err(|error| verify_error(&error, &ctx.secrets))?;
    let (cwd, pinned_cwd) = resolve_phase_cwd(args, ctx)?;
    authorize_phase(&recipe, ctx)?;
    // Right before the spawn, re-check the directory on the platforms whose
    // spawn resolves a path instead of the open descriptor.
    #[cfg(all(unix, not(target_os = "linux")))]
    if let Some(pinned) = pinned_cwd.as_ref() {
        recheck_pinned_phase_cwd(ctx, &cwd, pinned)?;
    }
    #[cfg(not(unix))]
    recheck_confined_phase_cwd(ctx, &cwd)?;
    let result = run_verify_phase_with_secrets(
        &recipe,
        &cwd,
        &[],
        Some(ctx.secrets.as_ref()),
        pinned_cwd.as_ref(),
    )
    .await
    .map_err(|error| verify_error(&error, &ctx.secrets))?;
    render_phase_result(&result, &ctx.secrets)
}

/// Parse the verification phase name accepted by action `phase`.
fn parse_phase(raw: &str, secrets: &SecretScope) -> Result<VerifyPhase, ToolError> {
    match raw {
        "lint" => Ok(VerifyPhase::Lint),
        "test" => Ok(VerifyPhase::Test),
        "build" => Ok(VerifyPhase::Build),
        "verify-app" => Ok(VerifyPhase::VerifyApp),
        "compose-probe" => Ok(VerifyPhase::ComposeProbe),
        other => Err(ToolError::InvalidArguments(reflected(
            &format!(
                "'phase' must be one of lint, test, build, verify-app, or compose-probe, not '{other}'"
            ),
            secrets,
        ))),
    }
}

/// Resolve the phase timeout: a default when omitted, a rejection for zero,
/// and a clamp to the verify ceiling above it.
fn phase_timeout(args: &Value) -> Result<Duration, ToolError> {
    let Some(secs) = optional_u64(args, "timeout_secs")? else {
        return Ok(Duration::from_secs(DEFAULT_PHASE_TIMEOUT_SECS));
    };
    if secs == 0 {
        return Err(ToolError::InvalidArguments(
            "'timeout_secs' must be greater than zero".to_owned(),
        ));
    }
    Ok(Duration::from_secs(secs).min(MAX_VERIFY_TIMEOUT))
}

/// Whether `text` renders as a shell word without quoting.
///
/// Everything else (whitespace, quotes, and every shell operator, expansion,
/// or glob character) forces single quoting, so a preview always parses as
/// exactly one simple command whose words equal the argv.
fn is_plain_preview_word(text: &str) -> bool {
    const PLAIN: &[u8] = b"-_./:+,@";
    !text.is_empty()
        && text
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || PLAIN.contains(&byte))
}

/// Render one argv entry as a single shell word for approval evaluation.
fn preview_word(text: &str) -> String {
    if is_plain_preview_word(text) {
        text.to_owned()
    } else {
        format!("'{}'", text.replace('\'', "'\\''"))
    }
}

/// Build the shell-safe preview of one argv for approval evaluation.
///
/// The preview is evaluated by the approval policy and never executed: it
/// renders the program and every argument as single shell words, so the
/// policy classifies exactly the words the phase would spawn.
fn argv_preview(program: &str, args: &[String]) -> String {
    let mut preview = String::with_capacity(program.len() + args.len() * 8 + 8);
    preview.push_str(&preview_word(program));
    for arg in args {
        preview.push(' ');
        preview.push_str(&preview_word(arg));
    }
    preview
}

/// Fail closed unless the session approval policy allows the phase.
///
/// The tool has no prompt channel, so a decision that requires interactive
/// approval refuses the phase exactly like a denial.
fn authorize_phase(recipe: &VerifyRecipe, ctx: &ToolContext) -> HermesResult<()> {
    let preview = argv_preview(&recipe.program, &recipe.args);
    match ctx.approval.evaluate_command(&preview) {
        ApprovalDecision::Allow => Ok(()),
        ApprovalDecision::RequireApproval { reason, risk } => Err(ToolError::Denied(format!(
            "project_verify {} phase requires interactive approval at {risk:?} risk and cannot run unattended: {}",
            recipe.phase.as_str(),
            reflected(&reason, &ctx.secrets),
        ))
        .into()),
        ApprovalDecision::Deny { reason, risk } => Err(ToolError::Denied(format!(
            "project_verify {} phase denied at {risk:?} risk: {}",
            recipe.phase.as_str(),
            reflected(&reason, &ctx.secrets),
        ))
        .into()),
    }
}

/// Resolve and validate the phase working directory.
///
/// The directory is validated through the session path policy, so a path
/// cannot leave the workspace and no symlink component is followed; the
/// returned path is the confined directory the phase runs in. On Unix the
/// opened directory descriptor is returned alongside it and stays open
/// across the spawn: Linux anchors the spawn to it through `/proc/self/fd`,
/// while the other Unix platforms hand the path to the spawn and tie the
/// descriptor to it again right before the process starts (see
/// `recheck_pinned_phase_cwd`).
///
/// The returned path is always anchored at the canonical root reported by
/// the path policy, never at the raw workspace spelling. On macOS the
/// workspace may be addressed through `/var`, a link to `/private/var`, and
/// only the canonical spelling lies under the boundary that
/// `recheck_confined_phase_cwd` checks against.
fn resolve_phase_cwd(
    args: &Value,
    ctx: &ToolContext,
) -> HermesResult<(PathBuf, Option<PinnedCwd>)> {
    let requested = optional_string(args, "cwd")?;
    if let Some(path) = requested.as_deref() {
        validate_cwd_argument(path)?;
    }
    let target = match requested.as_deref() {
        Some(path) => Path::new(path),
        None => Path::new("."),
    };
    #[cfg(unix)]
    {
        let (dir_fd, resolved) = ctx
            .path_policy
            .open_dir(target)
            .map_err(|error| unix_cwd_error(error, target, &ctx.secrets))?;
        Ok((resolved, Some(PinnedCwd::from_fd(dir_fd))))
    }
    #[cfg(not(unix))]
    {
        confined_local_directory(ctx, target).map(|resolved| (resolved, None))
    }
}

/// Validate one caller-supplied working directory argument.
///
/// The path is validated lexically, before any filesystem call, so a
/// drive-prefixed, UNC, or device-namespace spelling is refused here rather
/// than being resolved first and checked afterwards, and its byte length is
/// capped at [`MAX_VERIFY_ARG_BYTES`] so an oversized path never reaches
/// path resolution or the filesystem.
fn validate_cwd_argument(path: &str) -> Result<(), ToolError> {
    if path.trim().is_empty() {
        return Err(ToolError::InvalidArguments(
            "'cwd' must not be empty".to_owned(),
        ));
    }
    if path.len() > MAX_VERIFY_ARG_BYTES {
        return Err(ToolError::InvalidArguments(format!(
            "'cwd' must not exceed {MAX_VERIFY_ARG_BYTES} bytes"
        )));
    }
    if path.contains('\0') {
        return Err(ToolError::InvalidArguments(
            "'cwd' must not contain NUL bytes".to_owned(),
        ));
    }
    if path.chars().any(char::is_control) {
        return Err(ToolError::InvalidArguments(
            "'cwd' must not contain control characters".to_owned(),
        ));
    }
    if path.trim() != path {
        return Err(ToolError::InvalidArguments(
            "'cwd' must not have leading or trailing whitespace".to_owned(),
        ));
    }
    if is_unconfined_path_spelling(path) {
        return Err(ToolError::InvalidArguments(
            "'cwd' must not use a drive-letter, share, or device path prefix".to_owned(),
        ));
    }
    Ok(())
}

/// Whether a path's leading bytes detach it from workspace-relative
/// traversal.
///
/// A single ASCII letter followed by a colon names a drive, including
/// drive-relative spellings such as `C:target`; a leading backslash names a
/// UNC share, a device namespace, or the root of the current drive; a
/// doubled forward slash is the same UNC and device prefix spelled with
/// forward separators. None of these can be judged relative to a workspace
/// root, so they are rejected before any filesystem call.
fn is_unconfined_path_spelling(path: &str) -> bool {
    let bytes = path.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    if bytes[0] == b'\\' || bytes.starts_with(b"//") {
        return true;
    }
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

/// Classify a failed working-directory validation on Unix.
///
/// A path that names a non-directory becomes an argument error; every other
/// failure is routed through the session secret scope so a secret-bearing
/// path in the underlying message can never leak back to the caller.
#[cfg(unix)]
fn unix_cwd_error(error: HermesError, target: &Path, secrets: &SecretScope) -> HermesError {
    if matches!(
        &error,
        HermesError::Io(io_error) if io_error.kind() == std::io::ErrorKind::NotADirectory
    ) {
        return ToolError::InvalidArguments(reflected(
            &format!(
                "project_verify working directory is not a directory: {}",
                target.display()
            ),
            secrets,
        ))
        .into();
    }
    redact_hermes_error(error, secrets)
}

/// Whether `target` resolves lexically to `root` or a descendant of it,
/// without touching the filesystem.
///
/// An absolute target must be a lexical descendant of the root; a relative
/// target is walked component by component with `..` applied against the
/// tracked depth, so a path that climbs above the root is refused. Rooted
/// or drive-prefixed relative spellings (`\dir`, `C:dir`) name the root of
/// the current drive rather than the workspace and are refused as well.
#[cfg(not(unix))]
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
            Component::Normal(_) => depth += 1,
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

/// Validate one local working directory on platforms without descriptor
/// pinning.
///
/// The path is first validated lexically so a drive, UNC, device-namespace,
/// rooted, or `..`-escaped spelling is refused before any filesystem call;
/// the pre-resolution path is then inspected without following links, the
/// canonical form must stay inside the canonical workspace root, and the
/// entry must be a real directory. The workspace root itself flows through
/// these same checks when no directory was requested.
#[cfg(not(unix))]
fn confined_local_directory(ctx: &ToolContext, target: &Path) -> HermesResult<PathBuf> {
    let policy = &ctx.path_policy;
    if !lexically_within(policy.root(), target) {
        return Err(HermesError::Security(
            "project_verify working directory escapes the workspace root".to_owned(),
        ));
    }
    let metadata = std::fs::symlink_metadata(policy.root().join(target)).map_err(|error| {
        HermesError::Validation(reflected(
            &format!("project_verify working directory cannot be inspected: {error}"),
            &ctx.secrets,
        ))
    })?;
    if metadata.file_type().is_symlink() {
        return Err(HermesError::Security(
            "project_verify working directory names a symlink or reparse point".to_owned(),
        ));
    }
    if !metadata.is_dir() {
        return Err(ToolError::InvalidArguments(
            "project_verify working directory is not a directory".to_owned(),
        )
        .into());
    }
    let resolved = policy
        .check_read(target)
        .map_err(|error| redact_hermes_error(error, &ctx.secrets))?;
    let canonical = std::fs::canonicalize(&resolved).map_err(|error| {
        HermesError::Validation(reflected(
            &format!("project_verify working directory cannot be canonicalized: {error}"),
            &ctx.secrets,
        ))
    })?;
    let canonical_root = std::fs::canonicalize(policy.root()).map_err(|error| {
        HermesError::Validation(reflected(
            &format!("workspace root cannot be canonicalized: {error}"),
            &ctx.secrets,
        ))
    })?;
    if !canonical.starts_with(&canonical_root) {
        return Err(HermesError::Security(
            "project_verify working directory escapes the workspace root".to_owned(),
        ));
    }
    Ok(resolved)
}

/// Canonicalize a validated working directory again and confirm that it
/// still lies inside the canonical workspace root with no symbolic link or
/// reparse point on the way down from that root.
///
/// Platforms whose `spawn()` resolves a path rather than an open descriptor
/// run this right before the runner starts the process, so a directory that
/// was swapped, linked, or replaced between validation and the spawn is
/// refused instead of followed. Only the components from the workspace root
/// down are inspected: the root itself is the trusted boundary. Because the
/// kernel resolves the path once more inside `spawn()`, a swap landing after
/// this check and before that resolution remains an operating-system
/// limitation on these platforms; only descriptor-anchored execution, which
/// requires `/proc/self/fd`, closes that window.
///
/// # Errors
///
/// Returns [`HermesError::Security`] when the directory can no longer be
/// resolved or inspected, lies outside the canonical workspace root, or has
/// a symbolic link or reparse point for any component from the root down.
#[cfg(any(not(target_os = "linux"), test))]
fn recheck_confined_phase_cwd(ctx: &ToolContext, cwd: &Path) -> HermesResult<PathBuf> {
    let refusal = |message: &str| HermesError::Security(message.to_owned());
    let boundary = ctx.path_policy.root();
    if !cwd.starts_with(boundary) {
        return Err(refusal(
            "project_verify working directory escapes the workspace root",
        ));
    }
    let canonical_root = std::fs::canonicalize(boundary).map_err(|_| {
        refusal("project_verify workspace root could not be resolved before the phase started")
    })?;
    let canonical = std::fs::canonicalize(cwd).map_err(|_| {
        refusal("project_verify working directory could not be resolved before the phase started")
    })?;
    if !canonical.starts_with(&canonical_root) {
        return Err(refusal(
            "project_verify working directory escapes the workspace root",
        ));
    }
    for prefix in cwd.ancestors() {
        let metadata = std::fs::symlink_metadata(prefix).map_err(|_| {
            refusal(
                "project_verify working directory could not be inspected before the phase started",
            )
        })?;
        if hermes_security::PathPolicy::metadata_is_link_or_reparse(&metadata) {
            return Err(refusal(
                "project_verify working directory names a symlink or reparse point",
            ));
        }
        if prefix == boundary {
            return Ok(canonical);
        }
    }
    Err(refusal(
        "project_verify working directory escapes the workspace root",
    ))
}

/// Tie the pinned descriptor of a validated working directory to that
/// directory right before the spawn.
///
/// This is the Unix check for the platforms without `/proc/self/fd`: the
/// canonical directory must still be confined (see
/// `recheck_confined_phase_cwd`) and the descriptor opened through the
/// path policy must still name it, compared by `dev`/`ino`. The descriptor
/// itself stays open across the spawn.
///
/// # Errors
///
/// Returns an error when the directory is no longer confined or the
/// descriptor no longer names it.
#[cfg(all(unix, any(not(target_os = "linux"), test)))]
fn recheck_pinned_phase_cwd(ctx: &ToolContext, cwd: &Path, pinned: &PinnedCwd) -> HermesResult<()> {
    let canonical = recheck_confined_phase_cwd(ctx, cwd)?;
    hermes_terminal::verify::verify_pinned_cwd_matches(pinned, &canonical)
        .map_err(|error| verify_error(&error, &ctx.secrets))
}

/// Parse `docker compose ps --format json` output into structured services.
fn parse_compose_ps(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
    reject_arguments_outside(
        args,
        &COMPOSE_PS_PARSE_ARGUMENTS,
        "compose_ps_parse",
        &ctx.secrets,
    )?;
    let raw = required_string(args, "raw")?;
    let services =
        parse_compose_ps_output(&raw).map_err(|error| verify_error(&error, &ctx.secrets))?;
    let count = services.len();
    let services: Vec<Value> = services
        .iter()
        .map(|status| compose_service_json(status, &ctx.secrets))
        .collect();
    json_tool_result(
        json!({ "action": "compose_ps_parse", "count": count, "services": services }),
        "project_verify compose ps report",
    )
}

/// Redact one parsed Compose service row before it is echoed to the caller.
fn compose_service_json(status: &ComposeServiceStatus, secrets: &SecretScope) -> Value {
    json!({
        "name": Redactor::redact_text(&status.name, Some(secrets)),
        "service": Redactor::redact_text(&status.service, Some(secrets)),
        "state": Redactor::redact_text(&status.state, Some(secrets)),
        "health": status
            .health
            .as_deref()
            .map(|health| Redactor::redact_text(health, Some(secrets))),
        "running": status.running,
    })
}

/// Validate one loopback readiness URL.
fn validate_readiness(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
    reject_arguments_outside(
        args,
        &READINESS_VALIDATE_ARGUMENTS,
        "readiness_validate",
        &ctx.secrets,
    )?;
    let url = required_string(args, "url")?;
    let validated =
        validate_readiness_url(&url).map_err(|error| verify_error(&error, &ctx.secrets))?;
    json_tool_result(
        json!({
            "action": "readiness_validate",
            "url": Redactor::redact_text(&validated, Some(&ctx.secrets)),
            "valid": true,
            "loopback_only": true,
        }),
        "project_verify readiness URL report",
    )
}

/// Build the validated argv-only Compose probe recipe.
fn build_compose_recipe(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
    reject_arguments_outside(
        args,
        &COMPOSE_PS_RECIPE_ARGUMENTS,
        "compose_ps_recipe",
        &ctx.secrets,
    )?;
    let project_name = optional_string(args, "project_name")?;
    let recipe = compose_ps_recipe(project_name.as_deref())
        .map_err(|error| verify_error(&error, &ctx.secrets))?;
    json_tool_result(
        json!({
            "action": "compose_ps_recipe",
            "program": recipe.program,
            "args": recipe.args,
            "phase": recipe.phase.as_str(),
            "name": recipe.name,
            "timeout_secs": recipe.timeout.as_secs(),
        }),
        "project_verify compose recipe report",
    )
}

/// Render one finished phase as bounded, redacted JSON.
fn render_phase_result(
    result: &VerifyPhaseResult,
    secrets: &SecretScope,
) -> HermesResult<ToolResult> {
    let is_error = !result.success;
    let (stdout, stdout_clamped) = bounded_redacted_stream(&result.stdout, "STDOUT", secrets);
    let (stderr, stderr_clamped) = bounded_redacted_stream(&result.stderr, "STDERR", secrets);
    let report = json!({
        "action": "phase",
        "phase": result.phase.as_str(),
        "name": result.name,
        "exit_code": result.exit_code,
        "success": result.success,
        "timed_out": result.timed_out,
        "truncated": result.truncated || stdout_clamped || stderr_clamped,
        "stdout": stdout,
        "stderr": stderr,
        "duration_ms": result.duration_ms,
    });
    let output =
        crate::bounded_compact_json(&report, MAX_REPORT_BYTES, "project_verify phase report")?;
    Ok(ToolResult {
        output,
        is_error,
        metadata: report,
    })
}

/// Redact one captured stream and bound it so the report stays finite.
///
/// Redaction runs before the cut so a secret is never split into fragments
/// around the omitted middle.
fn bounded_redacted_stream(stream: &str, label: &str, secrets: &SecretScope) -> (String, bool) {
    let redacted = Redactor::redact_text(stream, Some(secrets));
    if redacted.len() <= MAX_VERIFY_OUTPUT_BYTES {
        (redacted, false)
    } else {
        (
            hermes_core::elide_long_bytes(&redacted, MAX_VERIFY_OUTPUT_BYTES, label),
            true,
        )
    }
}

/// Serialize one report as compact JSON carrying the same value as metadata.
fn json_tool_result(report: Value, context: &str) -> HermesResult<ToolResult> {
    let output = crate::bounded_compact_json(&report, MAX_REPORT_BYTES, context)?;
    Ok(ToolResult {
        output,
        is_error: false,
        metadata: report,
    })
}

/// Map a verification failure to a bounded, redacted tool error.
///
/// Recipe, readiness, and Compose input failures are argument errors; every
/// other failure happened while running an otherwise valid phase. The
/// environment failure never echoes its detail.
fn verify_error(error: &VerifyError, secrets: &SecretScope) -> HermesError {
    match error {
        VerifyError::InvalidRecipe(_)
        | VerifyError::InvalidReadiness(_)
        | VerifyError::InvalidComposeOutput(_) => {
            ToolError::InvalidArguments(reflected(&error.to_string(), secrets)).into()
        }
        VerifyError::Environment(_) => ToolError::Execution(
            "project command environment was rejected; no value is echoed".to_owned(),
        )
        .into(),
        _ => ToolError::Execution(reflected(&error.to_string(), secrets)).into(),
    }
}

/// Redact caller-controlled text and bound it before it is echoed back.
fn reflected(message: &str, secrets: &SecretScope) -> String {
    let redacted = Redactor::redact_text(message, Some(secrets));
    if redacted.len() > MAX_REFLECTED_BYTES {
        return hermes_core::elide_long_bytes(&redacted, MAX_REFLECTED_BYTES, "MESSAGE");
    }
    redacted
}

/// Redact every string-carrying error payload while preserving its category.
///
/// Lower layers reflect caller-supplied paths inside their confinement and
/// I/O messages; routing those errors through the session secret scope keeps
/// secret material from leaking back through an error path.
fn redact_hermes_error(error: HermesError, secrets: &SecretScope) -> HermesError {
    match error {
        HermesError::Config(message) => HermesError::Config(reflected(&message, secrets)),
        HermesError::Io(error) => HermesError::Io(std::io::Error::new(
            error.kind(),
            reflected(&error.to_string(), secrets),
        )),
        HermesError::Serialization(message) => {
            HermesError::Serialization(reflected(&message, secrets))
        }
        HermesError::NotFound(message) => HermesError::NotFound(reflected(&message, secrets)),
        HermesError::Security(message) => HermesError::Security(reflected(&message, secrets)),
        HermesError::Provider(message) => HermesError::Provider(reflected(&message, secrets)),
        HermesError::Tool(message) => HermesError::Tool(reflected(&message, secrets)),
        HermesError::Storage(message) => HermesError::Storage(reflected(&message, secrets)),
        HermesError::Conflict(message) => HermesError::Conflict(reflected(&message, secrets)),
        HermesError::Protocol(message) => HermesError::Protocol(reflected(&message, secrets)),
        HermesError::Validation(message) => HermesError::Validation(reflected(&message, secrets)),
        HermesError::Cancelled(message) => HermesError::Cancelled(reflected(&message, secrets)),
        HermesError::Timeout(message) => HermesError::Timeout(reflected(&message, secrets)),
    }
}

/// Reject arguments outside the tool's documented set.
///
/// The published schema already declares `additionalProperties: false`; this
/// enforces the same contract at execution time so an unexpected key cannot
/// ride along into an action it was never documented for.
fn reject_unknown_arguments(args: &Value, secrets: &SecretScope) -> HermesResult<()> {
    let Some(object) = args.as_object() else {
        return Ok(());
    };
    for key in object.keys() {
        if !PROJECT_VERIFY_ARGUMENTS.contains(&key.as_str()) {
            return Err(ToolError::InvalidArguments(reflected(
                &format!("unknown argument '{key}' for tool 'project_verify'"),
                secrets,
            ))
            .into());
        }
    }
    Ok(())
}

/// Reject arguments that have no meaning for `action`.
///
/// An explicit `null` counts as omitted, so it cannot fail an otherwise
/// valid call.
fn reject_arguments_outside(
    args: &Value,
    allowed: &[&str],
    action: &str,
    secrets: &SecretScope,
) -> HermesResult<()> {
    let Some(object) = args.as_object() else {
        return Ok(());
    };
    for key in object.keys() {
        let meaningful = args.get(key).is_some_and(|value| !value.is_null());
        if meaningful && !allowed.contains(&key.as_str()) {
            return Err(ToolError::InvalidArguments(reflected(
                &format!("argument '{key}' is not valid for project_verify action '{action}'"),
                secrets,
            ))
            .into());
        }
    }
    Ok(())
}

/// Extract a required string field.
fn required_string(args: &Value, key: &str) -> Result<String, ToolError> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| ToolError::InvalidArguments(format!("'{key}' must be a string")))
}

/// Extract an optional string field, treating an explicit `null` as omitted.
fn optional_string(args: &Value, key: &str) -> Result<Option<String>, ToolError> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_str()
            .map(str::to_owned)
            .map(Some)
            .ok_or_else(|| ToolError::InvalidArguments(format!("'{key}' must be a string"))),
    }
}

/// Extract an optional array of strings, treating an explicit `null` as empty.
fn string_array(args: &Value, key: &str) -> Result<Vec<String>, ToolError> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => {
            if items.len() > MAX_VERIFY_ARGS {
                return Err(ToolError::InvalidArguments(format!(
                    "'{key}' accepts at most {MAX_VERIFY_ARGS} entries"
                )));
            }
            items
                .iter()
                .map(|item| {
                    item.as_str().map(str::to_owned).ok_or_else(|| {
                        ToolError::InvalidArguments(format!("'{key}' entries must be strings"))
                    })
                })
                .collect()
        }
        Some(_) => Err(ToolError::InvalidArguments(format!(
            "'{key}' must be an array of strings"
        ))),
    }
}

/// Extract an optional unsigned integer, treating an explicit `null` as omitted.
fn optional_u64(args: &Value, key: &str) -> Result<Option<u64>, ToolError> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value.as_u64().map(Some).ok_or_else(|| {
            ToolError::InvalidArguments(format!("'{key}' must be a non-negative integer"))
        }),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use hermes_core::{
        ApprovalConfig, ApprovalMode, HermesError, HermesHome, SecretScope, SessionId,
        TerminalBackendKind,
    };
    use hermes_security::{ApprovalEngine, PathPolicy};
    use hermes_skills::SkillManager;
    use hermes_storage::StateStore;
    use hermes_terminal::{BackgroundProcessRegistry, DockerTerminal, LocalTerminal};
    use tempfile::TempDir;

    use super::*;

    fn context(root: &Path, approval: ApprovalEngine) -> ToolContext {
        let home = HermesHome::new(root, "default").unwrap();
        ToolContext {
            call_id: None,
            cancel_rx: None,
            workspace_root: root.to_path_buf(),
            path_policy: PathPolicy::new(root).unwrap(),
            approval,
            store: Arc::new(StateStore::open_in_memory().unwrap()),
            skills: Arc::new(SkillManager::new(&home, Vec::new())),
            hermes_home: home,
            terminal: Arc::new(LocalTerminal::new(root.to_path_buf())),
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

    fn approval(mode: ApprovalMode, deny_patterns: Vec<String>) -> ApprovalEngine {
        ApprovalEngine::new(ApprovalConfig {
            mode,
            deny_patterns,
            ..ApprovalConfig::default()
        })
        .unwrap()
    }

    fn decoded(result: &ToolResult) -> Value {
        serde_json::from_str(&result.output).unwrap()
    }

    #[test]
    fn registry_exposes_project_verify_in_the_terminal_toolset() {
        let registry = crate::build_default_registry();
        let tool = registry.get("project_verify").unwrap();
        assert_eq!(tool.name(), "project_verify");
        assert_eq!(tool.toolset(), "terminal");
        let schema = tool.parameters_schema();
        assert_eq!(schema["type"], "object");
        assert_eq!(schema["additionalProperties"], json!(false));
        assert_eq!(schema["required"], json!(["action"]));
        assert_eq!(
            schema["properties"]["action"]["enum"],
            json!([
                "phase",
                "compose_ps_parse",
                "readiness_validate",
                "compose_ps_recipe"
            ])
        );
        assert_eq!(
            schema["properties"]["phase"]["enum"],
            json!(["lint", "test", "build", "verify-app", "compose-probe"])
        );
    }

    #[test]
    fn preview_quotes_only_what_the_shell_would_interpret() {
        let args = [
            "a b".to_owned(),
            "it's".to_owned(),
            String::new(),
            "plain-arg_1.0".to_owned(),
        ];
        assert_eq!(
            argv_preview("printf", &args),
            "printf 'a b' 'it'\\''s' '' plain-arg_1.0"
        );
        assert_eq!(argv_preview("/usr/bin/env", &[]), "/usr/bin/env");
        assert_eq!(preview_word("a;b|c&d$e"), "'a;b|c&d$e'");
        assert_eq!(preview_word("C:\\tools\\run.exe"), "'C:\\tools\\run.exe'");
    }

    #[tokio::test]
    async fn phase_rejects_invalid_arguments_before_anything_runs() {
        let workspace = TempDir::new().unwrap();
        let ctx = context(workspace.path(), approval(ApprovalMode::Yolo, Vec::new()));
        for (args, expected) in [
            (json!({"action": "phase"}), "'phase' must be a string"),
            (
                json!({"action": "phase", "phase": "deploy", "program": "true"}),
                "must be one of lint, test, build, verify-app, or compose-probe",
            ),
            (
                json!({"action": "phase", "phase": "lint", "program": "sh"}),
                "shell programs are not allowed",
            ),
            (
                json!({"action": "phase", "phase": "lint", "program": "env", "args": ["true"]}),
                "env with arguments is not allowed",
            ),
            (
                json!({"action": "phase", "phase": "lint", "program": "true", "args": ["ok", 7]}),
                "'args' entries must be strings",
            ),
            (
                json!({"action": "phase", "phase": "lint", "program": "true", "args": "ok"}),
                "'args' must be an array of strings",
            ),
            (
                json!({"action": "phase", "phase": "lint", "program": format!("p{}", "a".repeat(MAX_VERIFY_ARG_BYTES))}),
                "'program' must not exceed 4096 bytes",
            ),
            (
                json!({"action": "phase", "phase": "lint", "program": "true", "cwd": "a".repeat(MAX_VERIFY_ARG_BYTES + 1)}),
                "'cwd' must not exceed 4096 bytes",
            ),
            (
                json!({"action": "phase", "phase": "lint", "program": "true", "timeout_secs": 0}),
                "'timeout_secs' must be greater than zero",
            ),
            (
                json!({"action": "phase", "phase": "lint", "program": "true", "timeout_secs": -1}),
                "'timeout_secs' must be a non-negative integer",
            ),
            (
                json!({"action": "phase", "phase": "lint", "program": "true", "url": "http://localhost:1/"}),
                "argument 'url' is not valid for project_verify action 'phase'",
            ),
            (
                json!({"action": "phase", "phase": "lint", "program": "true", "env": {}}),
                "unknown argument 'env' for tool 'project_verify'",
            ),
        ] {
            let error = ProjectVerifyTool::new()
                .execute(args, &ctx)
                .await
                .unwrap_err();
            let HermesError::Tool(message) = &error else {
                panic!("unexpected error kind: {error}")
            };
            assert!(
                message.contains(expected),
                "{expected:?} missing from: {message}"
            );
        }
    }

    #[tokio::test]
    async fn unknown_actions_and_arguments_are_rejected() {
        let workspace = TempDir::new().unwrap();
        let ctx = context(workspace.path(), approval(ApprovalMode::Yolo, Vec::new()));
        for (args, expected) in [
            (json!({}), "unknown project_verify action ''"),
            (
                json!({"action": "run"}),
                "unknown project_verify action 'run'",
            ),
            (json!({"action": 7}), "'action' must be a string"),
            (
                json!({"action": "compose_ps_parse", "raw": "[]", "url": "x"}),
                "argument 'url' is not valid for project_verify action 'compose_ps_parse'",
            ),
            (
                json!({"action": "compose_ps_parse", "raw": "[]", "shell": true}),
                "unknown argument 'shell' for tool 'project_verify'",
            ),
        ] {
            let error = ProjectVerifyTool::new()
                .execute(args, &ctx)
                .await
                .unwrap_err();
            let HermesError::Tool(message) = &error else {
                panic!("unexpected error kind: {error}")
            };
            assert!(
                message.contains(expected),
                "{expected:?} missing from: {message}"
            );
        }
    }

    #[tokio::test]
    async fn phase_refuses_remote_terminal_backends_but_keeps_pure_actions() {
        let workspace = TempDir::new().unwrap();
        let mut ctx = context(workspace.path(), approval(ApprovalMode::Yolo, Vec::new()));
        ctx.terminal = Arc::new(DockerTerminal::new("alpine:3.22"));
        assert_eq!(ctx.terminal.kind(), TerminalBackendKind::Docker);

        let error = ProjectVerifyTool::new()
            .execute(
                json!({"action": "phase", "phase": "lint", "program": "true"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(&error, HermesError::Security(_)), "{error}");

        let parsed = ProjectVerifyTool::new()
            .execute(json!({"action": "compose_ps_parse", "raw": ""}), &ctx)
            .await
            .unwrap();
        assert!(!parsed.is_error);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn phase_runs_argv_only_and_reports_structured_json() {
        let workspace = TempDir::new().unwrap();
        let ctx = context(workspace.path(), approval(ApprovalMode::Yolo, Vec::new()));
        // Shell syntax inside an argument stays literal data: nothing is
        // interpreted, so no second command runs and no file is written.
        let literal = "$(touch pwned) ; touch pwned2 | cat";
        let result = ProjectVerifyTool::new()
            .execute(
                json!({
                    "action": "phase",
                    "phase": "lint",
                    "name": "lint-project",
                    "program": "printf",
                    "args": ["%s", literal],
                }),
                &ctx,
            )
            .await
            .unwrap();

        assert!(!result.is_error);
        let report = decoded(&result);
        assert_eq!(report["action"], "phase");
        assert_eq!(report["phase"], "lint");
        assert_eq!(report["name"], "lint-project");
        assert_eq!(report["exit_code"], 0);
        assert_eq!(report["success"], true);
        assert_eq!(report["timed_out"], false);
        assert_eq!(report["truncated"], false);
        assert_eq!(report["stdout"], literal);
        assert_eq!(report["stderr"], "");
        assert!(report["duration_ms"].as_u64().is_some());
        assert_eq!(result.metadata, report);
        assert!(!workspace.path().join("pwned").exists());
        assert!(!workspace.path().join("pwned2").exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn phase_reports_exit_status_and_spawn_failures() {
        let workspace = TempDir::new().unwrap();
        let ctx = context(workspace.path(), approval(ApprovalMode::Yolo, Vec::new()));
        let tool = ProjectVerifyTool::new();

        let failed = tool
            .execute(
                json!({"action": "phase", "phase": "test", "program": "false"}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(failed.is_error);
        let report = decoded(&failed);
        assert_eq!(report["phase"], "test");
        assert_eq!(report["name"], "test");
        assert_eq!(report["exit_code"], 1);
        assert_eq!(report["success"], false);
        assert_eq!(report["timed_out"], false);

        let missing = tool
            .execute(
                json!({"action": "phase", "phase": "build", "program": "hermes-verify-missing-program"}),
                &ctx,
            )
            .await
            .unwrap_err();
        let HermesError::Tool(message) = &missing else {
            panic!("unexpected error kind: {missing}")
        };
        assert!(
            message.contains("failed to start project command"),
            "{message}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn phase_runs_only_when_the_approval_policy_allows_it() {
        let workspace = TempDir::new().unwrap();
        let tool = ProjectVerifyTool::new();
        let phase = |marker: &str| json!({"action": "phase", "phase": "test", "program": "touch", "args": [marker]});

        // An explicit deny pattern wins even in the permissive mode.
        let denied = context(
            workspace.path(),
            approval(ApprovalMode::Yolo, vec!["^touch".to_owned()]),
        );
        let error = tool
            .execute(phase("denied-marker"), &denied)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("denied"), "{error}");
        assert!(!workspace.path().join("denied-marker").exists());

        // A gated command cannot be approved from inside the tool.
        let gated = context(workspace.path(), approval(ApprovalMode::Safe, Vec::new()));
        let error = tool
            .execute(phase("gated-marker"), &gated)
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("requires interactive approval"),
            "{error}"
        );
        assert!(!workspace.path().join("gated-marker").exists());

        // Allowed: the command runs exactly as asked.
        let allowed = context(workspace.path(), approval(ApprovalMode::Yolo, Vec::new()));
        let result = tool
            .execute(phase("allowed-marker"), &allowed)
            .await
            .unwrap();
        assert!(!result.is_error);
        assert!(workspace.path().join("allowed-marker").exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn phase_cwd_stays_confined_to_the_workspace() {
        let workspace = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let sub = workspace.path().join("sub");
        std::fs::create_dir(&sub).unwrap();
        std::fs::write(workspace.path().join("file.txt"), "not a directory").unwrap();
        std::os::unix::fs::symlink(&sub, workspace.path().join("link-in")).unwrap();
        let ctx = context(workspace.path(), approval(ApprovalMode::Yolo, Vec::new()));
        let tool = ProjectVerifyTool::new();
        let phase = |cwd: Option<&str>| {
            let mut args = json!({"action": "phase", "phase": "lint", "program": "pwd"});
            if let Some(cwd) = cwd {
                args["cwd"] = json!(cwd);
            }
            args
        };
        let printed_dir = |result: &ToolResult| {
            decoded(result)["stdout"]
                .as_str()
                .unwrap()
                .trim()
                .to_owned()
        };

        let canonical_root = std::fs::canonicalize(workspace.path()).unwrap();
        let canonical_sub = std::fs::canonicalize(&sub).unwrap();
        assert_eq!(
            printed_dir(&tool.execute(phase(None), &ctx).await.unwrap()),
            canonical_root.to_str().unwrap()
        );
        assert_eq!(
            printed_dir(&tool.execute(phase(Some("sub")), &ctx).await.unwrap()),
            canonical_sub.to_str().unwrap()
        );

        for cwd in [
            "../",
            "link-in",
            "file.txt",
            "missing",
            " sub",
            "C:\\outside",
        ] {
            assert!(
                tool.execute(phase(Some(cwd)), &ctx).await.is_err(),
                "accepted cwd {cwd:?}"
            );
        }
        let outside_cwd = outside.path().display().to_string();
        assert!(
            tool.execute(phase(Some(outside_cwd.as_str())), &ctx)
                .await
                .is_err(),
            "accepted a directory outside the workspace"
        );
    }

    /// The re-check that runs right before the spawn refuses a directory that
    /// was swapped, linked, or replaced after validation, and keeps the open
    /// descriptor tied to the directory it validated.
    #[cfg(unix)]
    #[test]
    fn phase_cwd_recheck_rejects_symlink_escapes_and_replaced_directories() {
        use hermes_terminal::PinnedCwd;

        let workspace = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let sub = workspace.path().join("sub");
        std::fs::create_dir(&sub).unwrap();
        let ctx = context(workspace.path(), approval(ApprovalMode::Yolo, Vec::new()));
        // macOS places its temporary directory under `/var`, a link to
        // `/private/var`, so the raw path is not the canonical root the
        // re-check anchors to: every path handed to it is built from the
        // canonical root instead.
        let root = ctx.path_policy.root();
        let (dir_fd, resolved) = ctx.path_policy.open_dir(Path::new("sub")).unwrap();
        let pinned = PinnedCwd::from_fd(dir_fd);

        // An untouched confined directory and the workspace root pass.
        assert_eq!(
            recheck_confined_phase_cwd(&ctx, &resolved).unwrap(),
            std::fs::canonicalize(&sub).unwrap()
        );
        recheck_confined_phase_cwd(&ctx, root).unwrap();
        recheck_pinned_phase_cwd(&ctx, &resolved, &pinned).unwrap();

        // A directory outside the workspace is refused.
        assert!(matches!(
            recheck_confined_phase_cwd(&ctx, outside.path()),
            Err(HermesError::Security(_))
        ));

        // A symbolic link swapped in for the validated directory is refused
        // without being followed, even when it leads back into the
        // workspace, and the descriptor no longer matches the location.
        let moved = workspace.path().join("moved");
        std::fs::rename(&sub, &moved).unwrap();
        std::os::unix::fs::symlink(&moved, &sub).unwrap();
        let error = recheck_confined_phase_cwd(&ctx, &resolved).unwrap_err();
        assert!(
            error.to_string().contains("symlink"),
            "unexpected refusal: {error}"
        );
        assert!(recheck_pinned_phase_cwd(&ctx, &resolved, &pinned).is_err());
        std::fs::remove_file(&sub).unwrap();
        std::os::unix::fs::symlink(outside.path(), &sub).unwrap();
        assert!(matches!(
            recheck_confined_phase_cwd(&ctx, &resolved),
            Err(HermesError::Security(_))
        ));

        // A real directory replacing the validated one stays confined, but
        // it is no longer the directory the descriptor opened.
        std::fs::remove_file(&sub).unwrap();
        std::fs::create_dir(&sub).unwrap();
        recheck_confined_phase_cwd(&ctx, &resolved).unwrap();
        let error = recheck_pinned_phase_cwd(&ctx, &resolved, &pinned).unwrap_err();
        assert!(
            error.to_string().contains("no longer matches"),
            "unexpected refusal: {error}"
        );

        // A link on the way down is refused even below a real directory.
        std::fs::create_dir(moved.join("deep")).unwrap();
        let nest = workspace.path().join("nest");
        std::os::unix::fs::symlink(&moved, &nest).unwrap();
        let error = recheck_confined_phase_cwd(&ctx, &root.join("nest").join("deep")).unwrap_err();
        assert!(
            error.to_string().contains("symlink"),
            "unexpected refusal: {error}"
        );

        // A directory that vanished fails closed.
        assert!(recheck_confined_phase_cwd(&ctx, &root.join("gone")).is_err());
    }

    /// A workspace addressed through a symbolic link above its root, as macOS
    /// addresses its temporary directories through `/var` (a link to
    /// `/private/var`), still resolves every working directory under the
    /// canonical root, so the re-check right before the spawn accepts it.
    #[cfg(unix)]
    #[test]
    fn phase_cwd_resolves_under_the_canonical_root_below_a_symlinked_ancestor() {
        let tmp = TempDir::new().unwrap();
        let physical = tmp.path().join("real_var");
        let ws = physical.join("ws");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::create_dir(ws.join("sub")).unwrap();
        let alias = tmp.path().join("sym_var");
        std::os::unix::fs::symlink(&physical, &alias).unwrap();
        let linked_ws = alias.join("ws");

        let ctx = context(&linked_ws, approval(ApprovalMode::Yolo, Vec::new()));
        let root = ctx.path_policy.root();
        // The policy anchors at the real location, not at the linked spelling.
        assert_eq!(root, ws.canonicalize().unwrap().as_path());
        assert_ne!(root, linked_ws.as_path());

        // Both the default directory and a requested subdirectory resolve under
        // the canonical root and pass the two re-checks that run before a spawn.
        for (args, expected) in [
            (json!({}), root.to_path_buf()),
            (json!({"cwd": "sub"}), root.join("sub")),
        ] {
            let (cwd, pinned) = resolve_phase_cwd(&args, &ctx).unwrap();
            let pinned = pinned.unwrap();
            assert_eq!(cwd, expected);
            recheck_confined_phase_cwd(&ctx, &cwd).unwrap();
            recheck_pinned_phase_cwd(&ctx, &cwd, &pinned).unwrap();
        }

        // The re-check anchors to the canonical root, so the linked spelling
        // that `resolve_phase_cwd` must never return is refused.
        assert!(matches!(
            recheck_confined_phase_cwd(&ctx, &linked_ws.join("sub")),
            Err(HermesError::Security(_))
        ));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn phase_redacts_session_secrets_from_captured_output() {
        let workspace = TempDir::new().unwrap();
        let mut ctx = context(workspace.path(), approval(ApprovalMode::Yolo, Vec::new()));
        let secret = "verify-tool-secret-value-42";
        let mut secrets = SecretScope::default();
        secrets.set("VERIFY_TOOL_TOKEN", secret).unwrap();
        ctx.secrets = Arc::new(secrets);

        let result = ProjectVerifyTool::new()
            .execute(
                json!({
                    "action": "phase",
                    "phase": "test",
                    "name": "secret-probe",
                    "program": "printf",
                    "args": ["%s %s", secret, "plain"],
                }),
                &ctx,
            )
            .await
            .unwrap();

        assert!(!result.is_error);
        assert!(!result.output.contains(secret));
        assert!(!result.metadata.to_string().contains(secret));
        let stdout = decoded(&result)["stdout"].as_str().unwrap().to_owned();
        assert!(stdout.contains("[REDACTED]"), "{stdout}");
        assert!(stdout.contains("plain"), "{stdout}");
    }

    #[tokio::test]
    async fn compose_ps_parse_returns_structured_services_and_rejects_bad_input() {
        let workspace = TempDir::new().unwrap();
        let ctx = context(workspace.path(), approval(ApprovalMode::Yolo, Vec::new()));
        let tool = ProjectVerifyTool::new();
        let ndjson = concat!(
            "{\"Name\":\"demo-api-1\",\"Service\":\"api\",\"State\":\"running\",",
            "\"Health\":\"healthy\",\"Running\":true}\n",
            "{\"name\":\"demo-worker-1\",\"service\":\"worker\",\"state\":\"exited\"}\n"
        );

        let result = tool
            .execute(json!({"action": "compose_ps_parse", "raw": ndjson}), &ctx)
            .await
            .unwrap();
        assert!(!result.is_error);
        let report = decoded(&result);
        assert_eq!(report["action"], "compose_ps_parse");
        assert_eq!(report["count"], 2);
        assert_eq!(report["services"][0]["name"], "demo-api-1");
        assert_eq!(report["services"][0]["service"], "api");
        assert_eq!(report["services"][0]["state"], "running");
        assert_eq!(report["services"][0]["health"], "healthy");
        assert_eq!(report["services"][0]["running"], true);
        assert_eq!(report["services"][1]["name"], "demo-worker-1");
        assert_eq!(report["services"][1]["health"], Value::Null);
        assert_eq!(report["services"][1]["running"], false);
        assert_eq!(result.metadata, report);

        let empty = tool
            .execute(json!({"action": "compose_ps_parse", "raw": "  "}), &ctx)
            .await
            .unwrap();
        assert_eq!(decoded(&empty)["services"], json!([]));

        let oversized = "x".repeat(hermes_terminal::MAX_COMPOSE_PS_INPUT_BYTES + 1);
        for raw in [
            "{not-json}",
            "[{\"name\":1}]",
            "{\"name\":\"api\"}",
            oversized.as_str(),
        ] {
            let error = tool
                .execute(json!({"action": "compose_ps_parse", "raw": raw}), &ctx)
                .await
                .unwrap_err();
            assert!(matches!(&error, HermesError::Tool(_)), "{error}");
        }
        let missing = tool
            .execute(json!({"action": "compose_ps_parse"}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(&missing, HermesError::Tool(_)), "{missing}");
    }

    #[tokio::test]
    async fn readiness_validate_accepts_only_explicit_loopback_targets() {
        let workspace = TempDir::new().unwrap();
        let ctx = context(workspace.path(), approval(ApprovalMode::Yolo, Vec::new()));
        let tool = ProjectVerifyTool::new();

        let result = tool
            .execute(
                json!({"action": "readiness_validate", "url": "HTTP://LOCALHOST:8080/health"}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(!result.is_error);
        let report = decoded(&result);
        assert_eq!(report["action"], "readiness_validate");
        assert_eq!(report["url"], "http://localhost:8080/health");
        assert_eq!(report["valid"], true);
        assert_eq!(report["loopback_only"], true);
        assert_eq!(result.metadata, report);

        for url in [
            "https://api.example.invalid/health",
            "http://169.254.169.254/latest/meta-data/",
            "http://127.0.0.2:8080/",
            "http://[::2]:8080/",
            "http://user:pass@localhost:8080/",
            "http://localhost/health",
            "file:///etc/hosts",
            "http://localhost:0/",
            "",
        ] {
            let error = tool
                .execute(json!({"action": "readiness_validate", "url": url}), &ctx)
                .await
                .unwrap_err();
            assert!(matches!(&error, HermesError::Tool(_)), "accepted {url:?}");
        }
    }

    #[tokio::test]
    async fn compose_ps_recipe_returns_the_validated_argv_recipe() {
        let workspace = TempDir::new().unwrap();
        let ctx = context(workspace.path(), approval(ApprovalMode::Yolo, Vec::new()));
        let tool = ProjectVerifyTool::new();

        let result = tool
            .execute(
                json!({"action": "compose_ps_recipe", "project_name": "demo-project"}),
                &ctx,
            )
            .await
            .unwrap();
        let report = decoded(&result);
        assert_eq!(report["action"], "compose_ps_recipe");
        assert_eq!(report["program"], "docker");
        assert_eq!(
            report["args"],
            json!(["compose", "-p", "demo-project", "ps", "--format", "json"])
        );
        assert_eq!(report["phase"], "compose-probe");
        assert_eq!(report["name"], "compose-probe");
        assert_eq!(report["timeout_secs"], 120);
        assert_eq!(result.metadata, report);

        for args in [
            json!({"action": "compose_ps_recipe"}),
            json!({"action": "compose_ps_recipe", "project_name": null}),
        ] {
            let report = decoded(&tool.execute(args, &ctx).await.unwrap());
            assert_eq!(report["args"], json!(["compose", "ps", "--format", "json"]));
        }

        for project_name in ["bad name", "UPPER", ""] {
            let error = tool
                .execute(
                    json!({"action": "compose_ps_recipe", "project_name": project_name}),
                    &ctx,
                )
                .await
                .unwrap_err();
            assert!(
                matches!(&error, HermesError::Tool(_)),
                "accepted {project_name:?}"
            );
        }
        let typed = tool
            .execute(
                json!({"action": "compose_ps_recipe", "project_name": 7}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(&typed, HermesError::Tool(_)), "{typed}");
    }
}
