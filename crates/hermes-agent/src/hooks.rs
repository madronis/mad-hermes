//! Explicitly consented, redacted argv-based shell hooks for tool interception.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{ExitStatus, Stdio};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use hermes_core::paths::split_trusted_os_prefix;
use hermes_core::{HermesError, HermesResult, SecretScope, SessionId, ToolCall};
use hermes_security::{PathPolicy, Redactor, Sha256Writer, strip_windows_verbatim_drive};
use hermes_terminal::{build_clean_env, kill_optional_process_group, sanitize_inherited_path};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

use crate::interceptor::ToolInterceptor;
use hermes_tools::trait_def::ToolResult;

/// Maximum number of hooks retained by one interceptor.
pub const MAX_SHELL_HOOKS: usize = 16;
const MAX_HOOK_STDIN_BYTES: usize = 256 * 1024;
/// Largest hook script that may be content-verified (`8 MiB`).
const MAX_HOOK_SCRIPT_BYTES: usize = 8 * 1024 * 1024;
const SCRIPT_CHANGED_REASON: &str =
    "shell hook script content changed since approval; fresh approval is required";
const SCRIPT_UNVERIFIABLE_REASON: &str =
    "shell hook script changed since approval or cannot be verified; fresh approval is required";
const DEFAULT_HOOK_PATH: &str = "/usr/local/bin:/usr/bin:/bin";
/// Whole-text ceiling for a hook's block reason or context message.
///
/// The agent reads the hook's own instruction, so it follows the tool-result
/// limit [`hermes_core::DEFAULT_RESULT_SIZE_CHARS`] rather than a preview
/// cap: whole up to the limit, past it a visible, counted cut.
const MAX_DECISION_TEXT_CHARS: usize = hermes_core::DEFAULT_RESULT_SIZE_CHARS;
const REAP_GRACE: Duration = Duration::from_secs(2);

/// Tool lifecycle event delivered to a shell hook.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookEvent {
    /// Runs before approval and tool execution.
    BeforeTool,
    /// Runs after tool execution finishes, inspecting call metadata only (not the tool result).
    AfterTool,
}

impl HookEvent {
    fn as_str(self) -> &'static str {
        match self {
            Self::BeforeTool => "before_tool",
            Self::AfterTool => "after_tool",
        }
    }
}

/// Configuration for one external shell hook.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ShellHookConfig {
    /// Executable followed by its arguments; no shell wrapper is inserted.
    pub command: Vec<String>,
    /// Tool lifecycle events on which this hook runs.
    pub events: BTreeSet<HookEvent>,
    /// Process deadline in seconds, clamped to `1..=30`.
    pub timeout_secs: u64,
    /// Maximum stdout bytes, clamped to `1024..=262144`.
    pub max_output_bytes: usize,
    /// Explicit operator consent required before any process can be spawned.
    pub consented: bool,
    /// Whether `BeforeTool` operational or protocol failures block execution.
    /// `AfterTool` failures always leave the completed result unchanged and are logged without content.
    pub fail_closed: bool,
    /// Optional pinned SHA-256 of the file that this hook actually runs.
    ///
    /// The digest covers the resolved script for interpreter commands such as
    /// `sh /path/to/hook.sh`, or the executable itself for a direct command.
    /// The value is 64 hexadecimal characters, optionally prefixed with
    /// `sha256:`. When present, the file is verified immediately before the
    /// process is spawned and re-verified once more before any payload is
    /// written; a missing, symlinked, non-regular, or changed file fails
    /// closed with [`HermesError::Security`] so a hook approved before an edit
    /// can never run its replacement bytes without fresh consent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_script_sha256: Option<String>,
}

impl Default for ShellHookConfig {
    fn default() -> Self {
        Self {
            command: Vec::new(),
            events: BTreeSet::from([HookEvent::BeforeTool]),
            timeout_secs: 5,
            max_output_bytes: 64 * 1024,
            consented: false,
            fail_closed: true,
            expected_script_sha256: None,
        }
    }
}

/// Decision returned by a shell hook.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HookDecision {
    /// Continue tool interception or observation.
    Allow,
    /// Deny the tool call with a bounded, redacted explanation.
    Block {
        /// Safe explanation suitable for a tool error.
        reason: String,
    },
    /// Supply bounded, redacted contextual guidance to callers of [`ShellHookInterceptor::evaluate`].
    /// The [`ToolInterceptor`] adapter logs only that context was returned.
    Context {
        /// Safe contextual message; it is never logged by the interceptor.
        message: String,
    },
}

/// Runs configured hooks with clean environments and bounded, redacted I/O.
pub struct ShellHookInterceptor {
    hooks: Vec<ShellHookConfig>,
    workspace_root: PathBuf,
    launch_root: PathBuf,
    secrets: Arc<SecretScope>,
}

impl ShellHookInterceptor {
    /// Validate and construct an interceptor containing at most [`MAX_SHELL_HOOKS`] hooks.
    pub fn new(
        hooks: Vec<ShellHookConfig>,
        workspace_root: impl Into<PathBuf>,
        secrets: Arc<SecretScope>,
    ) -> HermesResult<Self> {
        if hooks.len() > MAX_SHELL_HOOKS {
            return Err(HermesError::Validation(format!(
                "shell hook limit of {MAX_SHELL_HOOKS} exceeded"
            )));
        }
        for config in &hooks {
            validate_command(config)?;
            validate_script_digest(config)?;
        }
        let workspace_root = workspace_root.into();
        validate_workspace_root(&workspace_root)?;
        let launch_root = std::env::current_dir().map_err(|error| {
            HermesError::Validation(format!(
                "shell hook launch folder is unavailable: {}",
                error.kind()
            ))
        })?;
        validate_workspace_root(&launch_root)?;
        Ok(Self {
            hooks,
            workspace_root,
            launch_root,
            secrets,
        })
    }

    #[cfg(test)]
    fn with_launch_root(mut self, launch_root: PathBuf) -> Self {
        self.launch_root = launch_root;
        self
    }

    /// Evaluate every hook subscribed to `event` in configuration order.
    ///
    /// The first block wins. Otherwise one context decision is retained, or allow is returned.
    /// Exit status `2` always blocks. Other failures block `BeforeTool` when `fail_closed` is true;
    /// `AfterTool` failures only emit metadata-only warnings and allow the unchanged result.
    pub async fn evaluate(
        &self,
        event: HookEvent,
        call: &ToolCall,
        session_id: &SessionId,
    ) -> HermesResult<HookDecision> {
        for config in self.hooks_for(event) {
            if !config.consented {
                return Err(HermesError::Security(
                    "shell hook requires explicit consent".to_owned(),
                ));
            }
        }

        let mut context = None;
        for config in self.hooks_for(event) {
            match self.execute(config, event, call, session_id).await? {
                HookDecision::Allow => {}
                decision @ HookDecision::Block { .. } => return Ok(decision),
                HookDecision::Context { message } => {
                    if context.is_none() {
                        context = Some(HookDecision::Context { message });
                    }
                }
            }
        }
        Ok(context.unwrap_or(HookDecision::Allow))
    }

    fn hooks_for(&self, event: HookEvent) -> impl Iterator<Item = &ShellHookConfig> {
        self.hooks
            .iter()
            .filter(move |config| config.events.contains(&event))
    }

    async fn execute(
        &self,
        config: &ShellHookConfig,
        event: HookEvent,
        call: &ToolCall,
        session_id: &SessionId,
    ) -> HermesResult<HookDecision> {
        let Some(payload) = self.redacted_payload(event, call, session_id)? else {
            return Ok(Self::failure(config, event, "stdin_limit"));
        };
        // The approved command runs in the folder the operator launched from.
        // The session workspace travels separately in the payload and clean env.
        let pinned_root = pin_workspace_root(&self.launch_root)?;
        // The approval covers the script bytes the operator consented to. A
        // content-pinned hook re-hashes the file that actually runs here, so
        // an edit, update, or pull after consent never reaches the spawn.
        let verified_script = Self::verify_script(config, pinned_root.root())?;
        let (program, args) = config.command.split_first().ok_or_else(|| {
            HermesError::Validation("shell hook command argv must not be empty".to_owned())
        })?;
        let mut environment = clean_environment();
        let _ = environment.insert(
            "HERMES_TERMINAL_CWD".to_owned(),
            self.workspace_root.to_string_lossy().into_owned(),
        );
        let mut command = Command::new(program);
        command
            .args(args)
            .current_dir(pinned_root.root())
            .env_clear()
            .envs(environment)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(unix)]
        command.process_group(0);

        let spawn_result = command.spawn();
        // Close the spawn window: if the file changed after the pre-spawn
        // hash but before the child was created, kill it before feeding any
        // payload and fail closed.
        let unchanged_after_spawn = match (&spawn_result, verified_script.as_ref()) {
            (Ok(_), Some(script)) => script.verify_unchanged(),
            _ => Ok(()),
        };
        drop(pinned_root);
        let Ok(mut child) = spawn_result else {
            return Ok(Self::failure(config, event, "spawn"));
        };
        if let Err(error) = unchanged_after_spawn {
            let mut guard = HookProcessGuard::new(child.id());
            terminate_child(&mut child, &mut guard).await;
            return Err(error);
        }
        let mut guard = HookProcessGuard::new(child.id());
        let pipes = child
            .stdin
            .take()
            .zip(child.stdout.take())
            .zip(child.stderr.take());
        let Some(((stdin, stdout), stderr)) = pipes else {
            terminate_child(&mut child, &mut guard).await;
            return Ok(Self::failure(config, event, "pipes"));
        };
        let max_output_bytes = config.max_output_bytes.clamp(1024, 256 * 1024);
        let execution = tokio::time::timeout(
            Duration::from_secs(config.timeout_secs.clamp(1, 30)),
            drive_child(
                &mut child,
                &mut guard,
                stdin,
                stdout,
                stderr,
                &payload,
                max_output_bytes,
            ),
        )
        .await;

        let (status, output, stdout_cut) = match execution {
            Ok(Ok(DriveOutcome::Completed(status, output, stdout_cut))) => {
                (status, output, stdout_cut)
            }
            Ok(Err(_)) => {
                terminate_child(&mut child, &mut guard).await;
                return Ok(Self::failure(config, event, "io"));
            }
            Err(_) => {
                terminate_child(&mut child, &mut guard).await;
                return Ok(Self::failure(config, event, "timeout"));
            }
        };
        let output = String::from_utf8_lossy(&output);
        if status.code() == Some(2) {
            return Ok(HookDecision::Block {
                reason: self.block_reason(&output),
            });
        }
        if !status.success() {
            return Ok(Self::failure(config, event, "exit_status"));
        }
        if stdout_cut
            && event == HookEvent::BeforeTool
            && output.trim_start().starts_with('{')
            && serde_json::from_str::<Value>(output.trim()).is_err()
        {
            return Ok(HookDecision::Block {
                reason: "shell hook answer exceeded its bounded output".to_owned(),
            });
        }
        Ok(self.parse_success(config, event, &output))
    }

    /// Resolve and verify the optional pinned script digest for one invocation.
    ///
    /// A configuration without [`ShellHookConfig::expected_script_sha256`]
    /// keeps its previous behavior. A configured digest resolves the file that
    /// actually runs, rejects symlinks and non-regular files, hashes the bytes
    /// through [`Sha256Writer`], and fails closed with
    /// [`HermesError::Security`] on any mismatch.
    fn verify_script(
        config: &ShellHookConfig,
        workspace_root: &Path,
    ) -> HermesResult<Option<VerifiedScript>> {
        let Some(expected) = config.expected_script_sha256.as_deref() else {
            return Ok(None);
        };
        let expected = normalized_script_digest(expected);
        let Some(path) = executed_script_path(&config.command, workspace_root) else {
            return Err(script_unverifiable_error());
        };
        let snapshot = open_script_snapshot(&path)?;
        if !snapshot.digest.eq_ignore_ascii_case(expected) {
            return Err(script_changed_error());
        }
        Ok(Some(VerifiedScript {
            path: snapshot.path,
            digest: snapshot.digest,
            fingerprint: snapshot.fingerprint,
        }))
    }

    fn redacted_payload(
        &self,
        event: HookEvent,
        call: &ToolCall,
        session_id: &SessionId,
    ) -> HermesResult<Option<Vec<u8>>> {
        let mut payload = json!({
            "event": event.as_str(),
            "session_id": session_id.as_str(),
            "cwd": self.launch_root,
            "extra": {"terminal_cwd": self.workspace_root},
            "tool": call.name,
            "arguments": call.arguments,
        });
        crate::engine::redact_json_value(&mut payload, Some(self.secrets.as_ref()));
        let mut writer = BoundedJsonWriter::new(MAX_HOOK_STDIN_BYTES);
        if let Err(error) = serde_json::to_writer(&mut writer, &payload) {
            if writer.exceeded {
                return Ok(None);
            }
            return Err(error.into());
        }
        Ok(Some(writer.buffer))
    }

    fn parse_success(
        &self,
        config: &ShellHookConfig,
        event: HookEvent,
        output: &str,
    ) -> HookDecision {
        let trimmed = output.trim();
        if trimmed.is_empty() {
            return HookDecision::Allow;
        }
        let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
            return Self::failure(config, event, "invalid_json");
        };
        match value.get("decision").and_then(Value::as_str) {
            Some("allow") => HookDecision::Allow,
            Some("block") => {
                let reason = value
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or("shell hook blocked tool call");
                HookDecision::Block {
                    reason: self.bounded_redacted(reason),
                }
            }
            Some("context") => {
                let message = value
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("shell hook returned context");
                HookDecision::Context {
                    message: self.bounded_redacted(message),
                }
            }
            _ => Self::failure(config, event, "invalid_decision"),
        }
    }

    fn failure(config: &ShellHookConfig, event: HookEvent, kind: &'static str) -> HookDecision {
        tracing::warn!(
            event = event.as_str(),
            failure = kind,
            "shell hook failed; applying lifecycle policy"
        );
        if event == HookEvent::BeforeTool && config.fail_closed {
            HookDecision::Block {
                reason: "shell hook failed closed".to_owned(),
            }
        } else {
            HookDecision::Allow
        }
    }

    fn block_reason(&self, output: &str) -> String {
        let trimmed = output.trim();
        if trimmed.is_empty() {
            "shell hook blocked tool call (exit 2)".to_owned()
        } else {
            self.bounded_redacted(trimmed)
        }
    }

    fn bounded_redacted(&self, input: &str) -> String {
        let first_pass = Redactor::redact_text(input, Some(self.secrets.as_ref()));
        let sanitized: String = first_pass
            .chars()
            .filter(|character| !character.is_control() && !is_bidi_or_format(*character))
            .collect();
        // Second redaction pass after stripping invisible format/control
        // characters prevents split credentials (e.g. `secret\u{200B}-value`)
        // from being reassembled and leaked verbatim.
        let second_pass = Redactor::redact_text(&sanitized, Some(self.secrets.as_ref()));
        // The agent reads this text as the hook's instruction, so it arrives
        // whole up to the tool-result limit; past that a counted, visible
        // notice replaces the dropped middle. Redaction always happens
        // before the cut, so a secret is never bisected by it.
        hermes_core::elide_long_text(&second_pass, MAX_DECISION_TEXT_CHARS, "HOOK OUTPUT")
    }
}

/// Whether a character is an invisible Unicode format (`Cf`) or bidi character.
///
/// Covers the complete Unicode 16.0 General Category `Cf` set plus invisible
/// joiners/fillers so zero-width or tag characters cannot disguise hook output
/// or split a credential across the first redaction pass.
pub(crate) const fn is_bidi_or_format(character: char) -> bool {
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
            | '\u{115F}'..='\u{1160}'
            | '\u{17B4}'..='\u{17B5}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{206F}'
            | '\u{3164}'
            | '\u{FEFF}'
            | '\u{FFA0}'
            | '\u{FFF9}'..='\u{FFFB}'
            | '\u{110BD}'
            | '\u{110CD}'
            | '\u{13430}'..='\u{1343F}'
            | '\u{1BCA0}'..='\u{1BCA3}'
            | '\u{1D173}'..='\u{1D17A}'
            | '\u{E0001}'
            | '\u{E0020}'..='\u{E007F}'
    )
}

#[async_trait::async_trait]
impl ToolInterceptor for ShellHookInterceptor {
    async fn before_tool_call(&self, call: &ToolCall, session_id: &SessionId) -> HermesResult<()> {
        match self
            .evaluate(HookEvent::BeforeTool, call, session_id)
            .await?
        {
            HookDecision::Allow => Ok(()),
            HookDecision::Block { reason } => Err(HermesError::Security(reason)),
            HookDecision::Context { .. } => {
                tracing::info!("before-tool shell hook returned context");
                Ok(())
            }
        }
    }

    async fn before_tool(&self, _call: &ToolCall) -> HermesResult<()> {
        Err(HermesError::Security(
            "before_tool_call with session_id is required".to_owned(),
        ))
    }

    async fn before_call(&self, _call: &ToolCall) -> HermesResult<()> {
        Err(HermesError::Security(
            "before_tool_call with session_id is required".to_owned(),
        ))
    }

    async fn after_tool_call(&self, call: &ToolCall, _result: &ToolResult, session_id: &SessionId) {
        match self.evaluate(HookEvent::AfterTool, call, session_id).await {
            Ok(HookDecision::Allow) => {}
            Ok(HookDecision::Block { .. }) => {
                tracing::warn!("after-tool shell hook requested a block; result left unchanged");
            }
            Ok(HookDecision::Context { .. }) => {
                tracing::info!("after-tool shell hook returned context");
            }
            Err(_) => {
                tracing::warn!("after-tool shell hook failed; result left unchanged");
            }
        }
    }
}

fn validate_command(config: &ShellHookConfig) -> HermesResult<()> {
    let program = config.command.first().ok_or_else(|| {
        HermesError::Validation("shell hook command argv must not be empty".to_owned())
    })?;
    if program.trim().is_empty() {
        return Err(HermesError::Validation(
            "shell hook program must not be empty".to_owned(),
        ));
    }
    // Only absolute programs are accepted: a bare or relative name would be
    // resolved through `PATH` or the process working directory, letting a
    // hostile environment shadow the operator-configured binary.
    if !Path::new(program).is_absolute() {
        return Err(HermesError::Validation(
            "shell hook program must be an absolute path".to_owned(),
        ));
    }
    if config
        .command
        .iter()
        .any(|argument| argument.contains('\0'))
    {
        return Err(HermesError::Validation(
            "shell hook command must not contain NUL bytes".to_owned(),
        ));
    }
    Ok(())
}

fn normalized_script_digest(value: &str) -> &str {
    let trimmed = value.trim();
    trimmed.strip_prefix("sha256:").unwrap_or(trimmed).trim()
}

fn validate_script_digest(config: &ShellHookConfig) -> HermesResult<()> {
    let Some(value) = config.expected_script_sha256.as_deref() else {
        return Ok(());
    };
    let digest = normalized_script_digest(value);
    if digest.len() != 64 || !digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(HermesError::Validation(
            "shell hook expected_script_sha256 must be 64 hexadecimal characters".to_owned(),
        ));
    }
    Ok(())
}

/// Digest and metadata of a verified hook script.
struct ScriptSnapshot {
    path: PathBuf,
    digest: String,
    fingerprint: ScriptFingerprint,
}

/// Metadata used to prove a script did not change while it was hashed or
/// between the pre-spawn and post-spawn checks.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ScriptFingerprint {
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    device: u64,
    #[cfg(unix)]
    inode: u64,
}

/// A script that matched the pinned digest before spawn.
struct VerifiedScript {
    path: PathBuf,
    digest: String,
    fingerprint: ScriptFingerprint,
}

impl VerifiedScript {
    /// Re-hash the script and require the same bytes and file identity.
    fn verify_unchanged(&self) -> HermesResult<()> {
        let snapshot = open_script_snapshot(&self.path)?;
        if snapshot.digest != self.digest || snapshot.fingerprint != self.fingerprint {
            return Err(script_changed_error());
        }
        Ok(())
    }
}

fn script_changed_error() -> HermesError {
    HermesError::Security(SCRIPT_CHANGED_REASON.to_owned())
}

fn script_unverifiable_error() -> HermesError {
    HermesError::Security(SCRIPT_UNVERIFIABLE_REASON.to_owned())
}

fn script_fingerprint(metadata: &std::fs::Metadata) -> ScriptFingerprint {
    ScriptFingerprint {
        len: metadata.len(),
        modified: metadata.modified().ok(),
        #[cfg(unix)]
        device: std::os::unix::fs::MetadataExt::dev(metadata),
        #[cfg(unix)]
        inode: std::os::unix::fs::MetadataExt::ino(metadata),
    }
}

/// Open, validate, and hash a hook script without following a final symlink.
///
/// The pre-open metadata is compared with the opened descriptor's metadata,
/// and the descriptor is compared again after hashing. This closes the leaf
/// symlink swap and the concurrent rewrite windows before the process spawns.
fn open_script_snapshot(path: &Path) -> HermesResult<ScriptSnapshot> {
    let before = std::fs::symlink_metadata(path).map_err(|_| script_unverifiable_error())?;
    if before.file_type().is_symlink() || !before.is_file() {
        return Err(script_unverifiable_error());
    }
    let expected = script_fingerprint(&before);
    let mut file = std::fs::File::open(path).map_err(|_| script_unverifiable_error())?;
    let opened = file.metadata().map_err(|_| script_unverifiable_error())?;
    if !opened.is_file() || script_fingerprint(&opened) != expected {
        return Err(script_changed_error());
    }
    let max_bytes = u64::try_from(MAX_HOOK_SCRIPT_BYTES).unwrap_or(u64::MAX);
    let mut writer = Sha256Writer::new(MAX_HOOK_SCRIPT_BYTES);
    let copied = {
        let mut reader = (&mut file).take(max_bytes.saturating_add(1));
        std::io::copy(&mut reader, &mut writer).map_err(|_| script_unverifiable_error())?
    };
    if copied > max_bytes {
        return Err(script_unverifiable_error());
    }
    let digest = writer.finish();
    let after = file.metadata().map_err(|_| script_unverifiable_error())?;
    if script_fingerprint(&after) != expected {
        return Err(script_changed_error());
    }
    Ok(ScriptSnapshot {
        path: path.to_path_buf(),
        digest,
        fingerprint: expected,
    })
}

/// Resolve the file whose bytes the configured argv actually runs.
///
/// Direct commands name their program; interpreter commands such as
/// `sh /path/to/hook.sh` or `python3 -W ignore /path/to/hook.py` name the
/// script operand instead. Launchers (`env`, `nohup`, `nice`, `timeout`,
/// `time`, `sudo`, and `uv run`) are skipped so a wrapped command still pins
/// the bytes that execute.
fn executed_script_path(command: &[String], workspace_root: &Path) -> Option<PathBuf> {
    let mut program_index = 0;
    let mut argument_start = 1;
    loop {
        let program = command.get(program_index)?;
        let args = command.get(argument_start..)?;
        let Some(offset) = launcher_body_index(&program_name(program), args) else {
            break;
        };
        program_index = argument_start.saturating_add(offset);
        argument_start = program_index.saturating_add(1);
    }
    let program = command.get(program_index)?;
    let args = command.get(argument_start..)?;
    let name = program_name(program);
    if runs_script_operand(&name)
        && let Some(operand) = script_operand(args, &name)
    {
        return Some(resolve_script_operand(&operand, workspace_root));
    }
    Some(resolve_program(program, workspace_root))
}

fn program_name(program: &str) -> String {
    let base = program
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(program)
        .to_ascii_lowercase();
    let base = base.strip_suffix(".exe").unwrap_or(&base);
    base.trim_end_matches(|character: char| character.is_ascii_digit() || character == '.')
        .to_owned()
}

fn runs_script_operand(name: &str) -> bool {
    matches!(
        name,
        "sh" | "bash"
            | "zsh"
            | "dash"
            | "ksh"
            | "fish"
            | "python"
            | "pythonw"
            | "py"
            | "pypy"
            | "node"
            | "deno"
            | "bun"
            | "tsx"
            | "ts-node"
            | "ruby"
            | "perl"
            | "lua"
            | "php"
            | "rscript"
            | "osascript"
            | "pwsh"
            | "powershell"
    )
}

fn is_shell(name: &str) -> bool {
    matches!(name, "sh" | "bash" | "zsh" | "dash" | "ksh" | "fish")
}

fn launcher_body_index(name: &str, args: &[String]) -> Option<usize> {
    let index = match name {
        "env" => skip_env_prefix(args),
        "nohup" | "time" => skip_options(args, &[]),
        "nice" => skip_options(args, &["-n"]),
        "timeout" => skip_timeout(args),
        "sudo" => skip_options(
            args,
            &["-u", "-g", "-h", "-p", "-C", "-T", "-r", "-t", "-U"],
        ),
        "uv" => skip_uv_prefix(args)?,
        _ => return None,
    };
    (index < args.len()).then_some(index)
}

fn skip_options(args: &[String], value_flags: &[&str]) -> usize {
    let mut index = 0;
    while let Some(argument) = args.get(index) {
        if argument == "--" {
            return index.saturating_add(1);
        }
        if !argument.starts_with('-') || argument == "-" {
            break;
        }
        index = index.saturating_add(1);
        if value_flags.contains(&argument.as_str()) {
            index = index.saturating_add(1);
        }
    }
    index
}

fn skip_env_prefix(args: &[String]) -> usize {
    let mut index = 0;
    while let Some(argument) = args.get(index) {
        if argument == "--" {
            return index.saturating_add(1);
        }
        if argument.starts_with('-') && argument != "-" {
            index = index.saturating_add(1);
            if matches!(
                argument.as_str(),
                "-u" | "--unset" | "-C" | "--chdir" | "-S" | "--split-string"
            ) {
                index = index.saturating_add(1);
            }
            continue;
        }
        if is_environment_assignment(argument) {
            index = index.saturating_add(1);
            continue;
        }
        break;
    }
    index
}

fn skip_timeout(args: &[String]) -> usize {
    let mut index = skip_options(args, &["-k", "--kill-after", "-s", "--signal"]);
    if args.get(index).is_some() {
        index = index.saturating_add(1);
    }
    if args.get(index).is_some_and(|argument| argument == "--") {
        index = index.saturating_add(1);
    }
    index
}

fn skip_uv_prefix(args: &[String]) -> Option<usize> {
    let start = skip_options(args, &["--python", "-p", "--with", "--project"]);
    if args.get(start).is_none_or(|argument| argument != "run") {
        return None;
    }
    let after_run = start.saturating_add(1);
    let remaining = args.get(after_run..)?;
    let body = skip_options(
        remaining,
        &[
            "--python",
            "-p",
            "--with",
            "--project",
            "--directory",
            "--index",
            "--extra",
        ],
    );
    let index = after_run.saturating_add(body);
    (index < args.len()).then_some(index)
}

fn is_environment_assignment(argument: &str) -> bool {
    let Some((key, _)) = argument.split_once('=') else {
        return false;
    };
    !key.is_empty()
        && key
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || character == '_')
}

fn script_operand(args: &[String], program: &str) -> Option<PathBuf> {
    let mut index = 0;
    let mut options_ended = false;
    while let Some(argument) = args.get(index) {
        if !options_ended {
            if argument == "--" {
                options_ended = true;
                index = index.saturating_add(1);
                continue;
            }
            if argument.starts_with('-') && argument != "-" {
                if is_inline_code_flag(argument, program) {
                    return None;
                }
                index = index.saturating_add(if option_takes_value(argument, program) {
                    2
                } else {
                    1
                });
                continue;
            }
        }
        return Some(PathBuf::from(argument));
    }
    None
}

fn is_python(program: &str) -> bool {
    matches!(program, "python" | "pythonw" | "py" | "pypy")
}

fn is_inline_code_flag(flag: &str, program: &str) -> bool {
    if let Some(long) = flag.strip_prefix("--") {
        let name = long.split_once('=').map_or(long, |(name, _)| name);
        return !is_shell(program) && matches!(name, "eval" | "print" | "command");
    }
    let Some(short) = flag.strip_prefix('-') else {
        return false;
    };
    let Some(first) = short.chars().next() else {
        return false;
    };
    if is_shell(program) {
        // Shells accept clustered boolean flags such as `bash -lc`.
        short.contains('c')
    } else if is_python(program) {
        // Python executes inline code with `-c` and modules with `-m`; every
        // other short flag is boolean or handled by `option_takes_value`.
        matches!(first, 'c' | 'm')
    } else {
        // Classify only the option letter itself so attached values such as
        // `-Werror` or `-Xutf8` are never mistaken for inline code.
        matches!(first, 'c' | 'm' | 'e' | 'r')
    }
}

fn option_takes_value(flag: &str, program: &str) -> bool {
    if is_shell(program) {
        matches!(flag, "-o" | "+o" | "-O")
    } else if is_python(program) {
        // Python options accepting a separate argument are only value-taking
        // in their standalone form; `-Werror` and `-Xutf8` carry the value.
        // `-u`, `-B`, `-E`, `-I`, `-O`, `-P`, `-s`, `-S`, `-v`, and `-q` are
        // boolean and never consume the following script operand.
        matches!(flag, "-W" | "-X" | "--check-hash-based-pycs")
    } else {
        matches!(
            flag,
            "-Q" | "--require"
                | "--loader"
                | "--import"
                | "--input-type"
                | "--conditions"
                | "--title"
        )
    }
}

fn resolve_script_operand(operand: &Path, workspace_root: &Path) -> PathBuf {
    let expanded = expand_home(operand);
    if expanded.is_absolute() {
        expanded
    } else {
        workspace_root.join(expanded)
    }
}

fn resolve_program(program: &str, workspace_root: &Path) -> PathBuf {
    let expanded = expand_home(Path::new(program));
    if expanded.is_absolute() {
        return expanded;
    }
    if !program.contains('/') && !program.contains('\\') {
        let search_path = std::env::var_os("PATH").unwrap_or_default();
        if let Some(found) = find_on_path(program, search_path.as_os_str()) {
            return found;
        }
    }
    workspace_root.join(expanded)
}

fn find_on_path(program: &str, search_path: &std::ffi::OsStr) -> Option<PathBuf> {
    let sanitized = sanitize_inherited_path(search_path)
        .unwrap_or_else(|| std::ffi::OsString::from(DEFAULT_HOOK_PATH));
    std::env::split_paths(&sanitized)
        .map(|directory| directory.join(program))
        .find(|candidate| candidate.is_file())
}

fn expand_home(path: &Path) -> PathBuf {
    let mut components = path.components();
    if matches!(components.next(), Some(Component::Normal(part)) if part.to_str() == Some("~"))
        && let Some(home) = std::env::var_os("HOME")
    {
        let mut expanded = PathBuf::from(home);
        for component in components {
            expanded.push(component.as_os_str());
        }
        return expanded;
    }
    path.to_path_buf()
}

fn clean_environment() -> BTreeMap<String, String> {
    let mut environment: BTreeMap<String, String> = build_clean_env(&BTreeMap::new())
        .into_iter()
        .filter(|(key, _)| matches!(key.as_str(), "PATH" | "HOME" | "TMPDIR"))
        .collect();
    environment
        .entry("PATH".to_owned())
        .or_insert_with(|| DEFAULT_HOOK_PATH.to_owned());
    environment
}

fn validate_workspace_root(path: &Path) -> HermesResult<()> {
    if path.as_os_str().is_empty() {
        return Err(HermesError::Validation(
            "shell hook workspace root must not be empty".to_owned(),
        ));
    }
    if !path.is_absolute() {
        return Err(HermesError::Validation(
            "shell hook workspace root must be an absolute path".to_owned(),
        ));
    }
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir | Component::CurDir))
    {
        return Err(HermesError::Security(
            "shell hook workspace root must not contain '.' or '..' components".to_owned(),
        ));
    }
    // Only a trusted OS-level prefix, such as macOS `/var` -> `/private/var`,
    // is resolved. Every component prefix below it is inspected with
    // `symlink_metadata` so neither the leaf nor any ancestor may traverse a
    // symlink: once each prefix is verified symlink-free, kernel resolution of
    // the full path cannot escape the operator-approved tree.
    let (mut prefix, tail) = split_trusted_os_prefix(path);
    for component in tail.components() {
        prefix.push(component.as_os_str());
        let meta = std::fs::symlink_metadata(&prefix).map_err(|error| {
            HermesError::Validation(format!(
                "shell hook workspace root could not be inspected: {}",
                error.kind()
            ))
        })?;
        if meta.file_type().is_symlink() {
            return Err(HermesError::Security(
                "shell hook workspace root must not contain symlinked components".to_owned(),
            ));
        }
        if !meta.is_dir() {
            return Err(HermesError::Validation(
                "shell hook workspace root must be a directory".to_owned(),
            ));
        }
    }
    Ok(())
}

/// Validate and pin the workspace root for one hook invocation.
///
/// [`PathPolicy::new`] canonicalizes the root and, on Unix, opens it with
/// `O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`, so the descriptor keeps
/// naming the verified directory even if its path is relinked during the call.
/// The canonical path is captured before pinning and compared afterwards so a
/// replacement between validation and open fails closed.
fn pin_workspace_root(path: &Path) -> HermesResult<PathPolicy> {
    validate_workspace_root(path)?;
    let expected = path
        .canonicalize()
        .map(|canonical| strip_windows_verbatim_drive(&canonical))
        .map_err(|error| {
            HermesError::Validation(format!(
                "shell hook workspace root could not be resolved: {}",
                error.kind()
            ))
        })?;
    let policy = PathPolicy::new(path)?;
    if policy.root() != expected {
        return Err(HermesError::Security(
            "shell hook workspace root changed during validation".to_owned(),
        ));
    }
    Ok(policy)
}

struct BoundedJsonWriter {
    buffer: Vec<u8>,
    limit: usize,
    exceeded: bool,
}

impl BoundedJsonWriter {
    const fn new(limit: usize) -> Self {
        Self {
            buffer: Vec::new(),
            limit,
            exceeded: false,
        }
    }
}

impl std::io::Write for BoundedJsonWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if self.buffer.len().saturating_add(data.len()) > self.limit {
            self.exceeded = true;
            return Err(std::io::Error::new(
                std::io::ErrorKind::FileTooLarge,
                "shell hook stdin payload exceeded size limit",
            ));
        }
        self.buffer.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct HookProcessGuard {
    pgid: Option<u32>,
}

impl HookProcessGuard {
    const fn new(pgid: Option<u32>) -> Self {
        Self { pgid }
    }

    fn kill_now(&mut self) {
        kill_optional_process_group(self.pgid.take());
    }

    const fn disarm(&mut self) {
        self.pgid = None;
    }
}

impl Drop for HookProcessGuard {
    fn drop(&mut self) {
        self.kill_now();
    }
}

enum DriveOutcome {
    Completed(ExitStatus, Vec<u8>, bool),
}

async fn drain_bounded<R>(
    mut reader: R,
    output: Arc<std::sync::Mutex<Vec<u8>>>,
    limit: usize,
) -> std::io::Result<()>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let mut chunk = [0_u8; 16 * 1024];
    loop {
        let count = reader.read(&mut chunk).await?;
        if count == 0 {
            return Ok(());
        }
        let mut output = match output.lock() {
            Ok(output) => output,
            Err(poisoned) => poisoned.into_inner(),
        };
        let room = limit.saturating_sub(output.len());
        output.extend_from_slice(&chunk[..room.min(count)]);
    }
}

async fn drive_child(
    child: &mut Child,
    guard: &mut HookProcessGuard,
    stdin: ChildStdin,
    stdout: ChildStdout,
    stderr: tokio::process::ChildStderr,
    payload: &[u8],
    max_output_bytes: usize,
) -> std::io::Result<DriveOutcome> {
    let output = Arc::new(std::sync::Mutex::new(Vec::new()));
    let stderr_output = Arc::new(std::sync::Mutex::new(Vec::new()));
    let body = payload.to_vec();
    let write_stdin = tokio::spawn(async move {
        let mut stdin = stdin;
        let write_result = stdin.write_all(&body).await;
        let shutdown_result = stdin.shutdown().await;
        drop(stdin);
        match write_result.and(shutdown_result) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
            Err(error) => Err(error),
        }
    });
    let mut read_stdout = Box::pin(drain_bounded(stdout, Arc::clone(&output), max_output_bytes));
    let mut read_stderr = Box::pin(drain_bounded(stderr, stderr_output, max_output_bytes));
    let mut readers = Box::pin(async {
        tokio::try_join!(&mut read_stdout, &mut read_stderr)?;
        std::io::Result::Ok(())
    });
    let status = tokio::select! {
        status = child.wait() => {
            let status = status?;
            if let Ok(result) = tokio::time::timeout(REAP_GRACE, &mut readers).await {
                result?;
            }
            status
        }
        result = &mut readers => {
            result?;
            child.wait().await?
        }
    };
    if !write_stdin.is_finished() {
        write_stdin.abort();
    }
    match write_stdin.await {
        Ok(result) => result?,
        Err(error) if error.is_cancelled() => {}
        Err(error) => return Err(std::io::Error::other(error)),
    }
    guard.disarm();
    let output = match output.lock() {
        Ok(output) => output.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    };
    let stdout_cut = output.len() >= max_output_bytes;
    Ok(DriveOutcome::Completed(status, output, stdout_cut))
}

async fn terminate_child(child: &mut Child, guard: &mut HookProcessGuard) {
    guard.kill_now();
    if let Err(error) = child.start_kill() {
        tracing::debug!(error_kind = ?error.kind(), "failed to signal shell hook child");
    }
    guard.disarm();
    let _ = tokio::time::timeout(REAP_GRACE, child.wait()).await;
}

/// Version of a file a routed home's guards are read from.
///
/// The content digest is part of the version, so an edit that keeps the
/// file's modification time is still noticed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardFileVersion {
    /// Byte length of the file.
    pub len: u64,
    /// SHA-256 of the file's bytes.
    pub digest: [u8; 32],
}

impl GuardFileVersion {
    /// The version of `bytes`.
    #[must_use]
    pub fn of(bytes: &[u8]) -> Self {
        use sha2::{Digest, Sha256};

        Self {
            len: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
            digest: Sha256::digest(bytes).into(),
        }
    }
}

/// The files and secret scope a routed home's guards are synced under.
///
/// A change in any of them, or a scope that appeared or vanished, means the
/// guards are synced again on the next delivery.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HomeGuardState {
    /// The home's hook allowlist; `None` when it cannot be read.
    pub allowlist: Option<GuardFileVersion>,
    /// The home's `config.yaml`; `None` when it cannot be read.
    pub config: Option<GuardFileVersion>,
    /// The managed `config.yaml`; `None` when there is none or it cannot be read.
    pub managed_config: Option<GuardFileVersion>,
    /// Whether the profile's own secret scope is bound (a hook command's values resolve only then).
    pub secret_scope: bool,
}

/// Why the hooks configured for a routed home could not be read on a delivery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardReadError {
    /// The file could not be read at all: the next delivery tries again.
    Unreadable,
    /// The file was read and is broken: it stays broken until the file changes.
    Broken,
}

/// What arming a routed home did with its guards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardVerdict {
    /// Nothing changed since the last sync: the guards in place stand.
    Kept,
    /// The guards were synced under the files as they are now.
    Armed,
    /// A file of the home could not be read: the guards in place stand, and the next delivery syncs again.
    Retry,
}

/// One routed home's guards: the hooks that stay registered and the state they were synced under.
#[derive(Debug, Clone, Default)]
struct ArmedHome {
    hooks: Vec<ShellHookConfig>,
    state: Option<HomeGuardState>,
}

/// Shell-hook guards of the routed homes a process serves but did not start for.
///
/// Startup registers only the launch home, and only the gateway re-syncs the
/// homes it serves; any other in-process turn under a routed home (a desktop
/// cron ticker, a pooled backend) would otherwise dispatch past that
/// profile's guards with no sign of it. Arming only adds: a process that is
/// not the gateway keeps a removed or revoked hook until it restarts, so no
/// half-saved file can take a guard away here.
#[derive(Debug, Default)]
pub struct RoutedHomeGuards {
    homes: BTreeMap<String, ArmedHome>,
}

impl RoutedHomeGuards {
    /// Arm the guards of `home` before a delivery through it.
    ///
    /// A process's own home (`is_process_home`) is registered at startup and
    /// never armed here. Otherwise the home is synced when the files or the
    /// scope it was last armed under changed, and on every delivery while a
    /// file of the home cannot be read (`GuardReadError::Unreadable`); a broken
    /// config (`GuardReadError::Broken`) is synced again only once the file
    /// changes. `configured` is what the config names now: an empty list keeps
    /// every guard in place, and a read error keeps them all.
    pub fn arm(
        &mut self,
        home: &str,
        is_process_home: bool,
        state: &HomeGuardState,
        configured: Result<&[ShellHookConfig], GuardReadError>,
    ) -> GuardVerdict {
        if is_process_home {
            return GuardVerdict::Kept;
        }
        let armed = self.homes.entry(home.to_owned()).or_default();
        if armed.state.as_ref() == Some(state) {
            return GuardVerdict::Kept;
        }
        match configured {
            Ok(hooks) => {
                merge_hooks(&mut armed.hooks, hooks);
                armed.state = Some(state.clone());
                GuardVerdict::Armed
            }
            Err(GuardReadError::Broken) => {
                armed.state = Some(state.clone());
                GuardVerdict::Retry
            }
            Err(GuardReadError::Unreadable) => GuardVerdict::Retry,
        }
    }

    /// The hooks armed for `home`, in the order the config names them.
    #[must_use]
    pub fn hooks(&self, home: &str) -> &[ShellHookConfig] {
        self.homes
            .get(home)
            .map_or(&[], |armed| armed.hooks.as_slice())
    }

    /// Forget `home`: its plugin state goes with it, so a profile created
    /// again under that name wires its hooks anew.
    pub fn forget(&mut self, home: &str) -> bool {
        self.homes.remove(home).is_some()
    }

    /// Whether `home` was armed under exactly the files and scope of `state`.
    #[must_use]
    pub fn is_armed_under(&self, home: &str, state: &HomeGuardState) -> bool {
        self.homes
            .get(home)
            .is_some_and(|armed| armed.state.as_ref() == Some(state))
    }
}

/// Add every hook `hooks` names that is not registered yet; nothing is removed.
fn merge_hooks(registered: &mut Vec<ShellHookConfig>, hooks: &[ShellHookConfig]) {
    for hook in hooks {
        let known = registered
            .iter()
            .any(|known| known.command == hook.command && known.events == hook.events);
        if !known {
            registered.push(hook.clone());
        }
    }
}

/// Where a process's own hook opt-in counts.
///
/// `--accept-hooks` or `HERMES_ACCEPT_HOOKS` of a process started for another
/// profile is not a routed profile's consent: its own `hooks_auto_accept` is.
/// The opt-in speaks for the process's own home and for the homes the process
/// registered hooks for itself (the profiles a gateway serves), never for a
/// home that is only armed on delivery.
#[derive(Debug, Default)]
pub struct HookConsentScope {
    process_homes: BTreeSet<String>,
    process_accept: bool,
}

impl HookConsentScope {
    /// Record that this process registers hooks for `home` itself, when it
    /// serves that home; a routed build (`serves_home` false) does not extend
    /// the process's opt-in to a home that is not its own.
    pub fn register(&mut self, home: &str, serves_home: bool) {
        if serves_home {
            self.process_homes.insert(home.to_owned());
        }
    }

    /// Set the process's own opt-in.
    pub fn set_process_accept(&mut self, accept: bool) {
        self.process_accept = accept;
    }

    /// Forget a retired home's process-scoped consent so a profile recreated
    /// under the same name cannot inherit the previous profile's opt-in.
    /// Returns whether the home was registered with this scope.
    pub fn forget_retired_home(&mut self, home: &str) -> bool {
        self.process_homes.remove(home)
    }

    /// Whether hooks are accepted for `home`: its own config value, plus the
    /// process's opt-in only when the opt-in reaches that home.
    pub fn accept_in_force(&self, home: &str, is_process_home: bool, config_accept: bool) -> bool {
        if is_process_home || self.process_homes.contains(home) {
            return self.process_accept || config_accept;
        }
        config_accept
    }

    /// The homes the process's opt-in reaches.
    pub fn process_homes(&self) -> impl Iterator<Item = &str> {
        self.process_homes.iter().map(String::as_str)
    }
}

/// Whether the guard hooks of `home` must be armed before a delivery.
///
/// The process's own home is registered at startup; every other home is armed
/// on delivery, and armed again whenever the files or the scope changed or a
/// file cannot be read.
#[must_use]
pub fn guards_need_arming(
    guards: &RoutedHomeGuards,
    home: &str,
    is_process_home: bool,
    state: &HomeGuardState,
) -> bool {
    !is_process_home && !guards.is_armed_under(home, state)
}

#[cfg(all(test, unix))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::fs;
    use std::path::Path;

    use tempfile::TempDir;

    use super::*;

    fn config(script: &str) -> ShellHookConfig {
        ShellHookConfig {
            command: vec!["/bin/sh".to_owned(), "-c".to_owned(), script.to_owned()],
            consented: true,
            ..ShellHookConfig::default()
        }
    }

    fn interceptor(
        directory: &TempDir,
        config: ShellHookConfig,
        secrets: Arc<SecretScope>,
    ) -> ShellHookInterceptor {
        ShellHookInterceptor::new(vec![config], directory.path(), secrets)
            .unwrap()
            .with_launch_root(directory.path().to_owned())
    }

    fn call(arguments: Value) -> ToolCall {
        ToolCall {
            id: "hook-call".to_owned(),
            name: "read_file".to_owned(),
            arguments,
        }
    }

    #[tokio::test]
    async fn unconsented_hook_fails_closed_without_spawning() {
        let directory = tempfile::tempdir().unwrap();
        let hook = interceptor(
            &directory,
            ShellHookConfig {
                consented: false,
                ..config("printf ran > hook-ran")
            },
            Arc::new(SecretScope::in_memory()),
        );
        let error = hook
            .before_tool_call(&call(json!({})), &SessionId::generate())
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            HermesError::Security(message) if message == "shell hook requires explicit consent"
        ));
        assert!(!directory.path().join("hook-ran").exists());
    }

    #[tokio::test]
    async fn compatibility_hooks_fail_closed_without_a_session_id() {
        let directory = tempfile::tempdir().unwrap();
        let hook = interceptor(
            &directory,
            config("printf ran > compatibility-ran; printf '{\"decision\":\"allow\"}'"),
            Arc::new(SecretScope::in_memory()),
        );
        for result in [
            hook.before_tool(&call(json!({}))).await,
            hook.before_call(&call(json!({}))).await,
        ] {
            let error = result.unwrap_err();
            assert!(matches!(
                error,
                HermesError::Security(message)
                    if message == "before_tool_call with session_id is required"
            ));
        }
        assert!(!directory.path().join("compatibility-ran").exists());
    }

    #[test]
    fn empty_or_invalid_argv_is_rejected() {
        let directory = tempfile::tempdir().unwrap();
        for command in [
            Vec::new(),
            vec!["   ".to_owned()],
            vec!["/bin/sh".to_owned(), "bad\0argument".to_owned()],
            // Bare, `./`-relative, and `..`-relative programs resolve through
            // `PATH` or the working directory and must be rejected.
            vec!["sh".to_owned()],
            vec!["./hook.sh".to_owned()],
            vec!["../escape/hook".to_owned()],
        ] {
            let config = ShellHookConfig {
                command,
                consented: true,
                ..ShellHookConfig::default()
            };
            let result = ShellHookInterceptor::new(
                vec![config],
                directory.path(),
                Arc::new(SecretScope::in_memory()),
            );
            assert!(matches!(result, Err(HermesError::Validation(_))));
        }
    }

    #[test]
    fn bare_program_resolution_follows_the_search_path() {
        let directory = tempfile::tempdir().unwrap();
        let program = directory.path().join("guard-hook");
        fs::write(&program, "#!/bin/sh\n").unwrap();
        let found = find_on_path("guard-hook", directory.path().as_os_str());
        assert_eq!(found.as_deref(), Some(program.as_path()));
    }

    #[test]
    fn find_on_path_ignores_relative_and_current_directory_entries() {
        let cwd = std::env::current_dir().unwrap();
        let directory = tempfile::tempdir_in(&cwd).unwrap();
        let relative_directory = directory.path().file_name().unwrap();
        let program_name = format!("guard-hook-relative-{}", std::process::id());
        let program = directory.path().join(&program_name);
        fs::write(&program, "#!/bin/sh\n").unwrap();

        // A relative directory entry that resolves to the real file from the
        // current directory is discarded by the same sanitizer used for the
        // child environment.
        let relative_search = std::ffi::OsString::from(relative_directory);
        assert_eq!(find_on_path(&program_name, &relative_search), None);

        let mixed_search = std::env::join_paths([
            PathBuf::from("."),
            PathBuf::from(relative_directory),
            directory.path().to_path_buf(),
        ])
        .unwrap();
        assert_eq!(
            find_on_path(&program_name, mixed_search.as_os_str()).as_deref(),
            Some(program.as_path())
        );
    }

    #[test]
    fn interpreter_argument_names_the_hashed_script_and_symlinks_are_rejected() {
        let directory = tempfile::tempdir().unwrap();
        let script = directory.path().join("guard.sh");
        fs::write(&script, "#!/bin/sh\n").unwrap();
        let command = vec!["/bin/sh".to_owned(), script.display().to_string()];
        assert_eq!(
            executed_script_path(&command, directory.path()).as_deref(),
            Some(script.as_path())
        );

        let target = directory.path().join("target.sh");
        fs::write(&target, "#!/bin/sh\n").unwrap();
        let link = directory.path().join("link.sh");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(matches!(
            open_script_snapshot(&link),
            Err(HermesError::Security(_))
        ));
    }

    #[tokio::test]
    async fn workspace_root_rejects_symlinked_ancestor_components_and_empty_paths() {
        let directory = tempfile::tempdir().unwrap();
        let real = directory.path().join("real");
        fs::create_dir_all(real.join("ws")).unwrap();
        let link = directory.path().join("link");
        std::os::unix::fs::symlink(&real, &link).unwrap();

        // The leaf is a real directory, but an ancestor component is a
        // symlink that resolves outside the approved tree.
        let ancestor_result = ShellHookInterceptor::new(
            vec![config("true")],
            link.join("ws"),
            Arc::new(SecretScope::in_memory()),
        );
        assert!(matches!(
            ancestor_result,
            Err(HermesError::Security(message))
                if message.contains("symlinked components")
        ));

        // A deep descendant of a symlinked ancestor is rejected the same way.
        let deep_result = ShellHookInterceptor::new(
            vec![config("true")],
            link.join("ws").join("nested"),
            Arc::new(SecretScope::in_memory()),
        );
        assert!(matches!(deep_result, Err(HermesError::Security(_))));

        let empty_result = ShellHookInterceptor::new(
            vec![config("true")],
            Path::new(""),
            Arc::new(SecretScope::in_memory()),
        );
        assert!(matches!(empty_result, Err(HermesError::Validation(_))));
    }

    #[test]
    fn workspace_root_rejects_relative_and_dot_components() {
        let directory = tempfile::tempdir().unwrap();
        for path in [
            PathBuf::from("relative/workspace"),
            PathBuf::from("./workspace"),
            Path::new("/tmp/../tmp/workspace").to_path_buf(),
        ] {
            let result = ShellHookInterceptor::new(
                vec![config("true")],
                path,
                Arc::new(SecretScope::in_memory()),
            );
            assert!(matches!(
                result,
                Err(HermesError::Validation(_) | HermesError::Security(_))
            ));
        }
        // A normal absolute directory still validates.
        validate_workspace_root(directory.path()).unwrap();
    }

    #[test]
    fn validated_workspace_root_is_pinned_and_relinking_is_rejected() {
        let directory = tempfile::tempdir().unwrap();
        let workspace = directory.path().join("workspace");
        fs::create_dir(&workspace).unwrap();
        let pinned = pin_workspace_root(&workspace).unwrap();
        assert_eq!(pinned.root(), workspace.canonicalize().unwrap());

        // Replace the validated directory with a symlink before the next pin.
        let outside = directory.path().join("outside");
        fs::create_dir(&outside).unwrap();
        let displaced = directory.path().join("workspace-displaced");
        fs::rename(&workspace, &displaced).unwrap();
        std::os::unix::fs::symlink(&outside, &workspace).unwrap();
        assert!(matches!(
            pin_workspace_root(&workspace),
            Err(HermesError::Security(_))
        ));
    }

    #[tokio::test]
    async fn before_tool_allows_successful_hook() {
        let directory = tempfile::tempdir().unwrap();
        let hook = interceptor(
            &directory,
            config("printf '{\"decision\":\"allow\"}'"),
            Arc::new(SecretScope::in_memory()),
        );
        let decision = hook
            .evaluate(
                HookEvent::BeforeTool,
                &call(json!({})),
                &SessionId::generate(),
            )
            .await
            .unwrap();
        assert_eq!(decision, HookDecision::Allow);
    }

    #[tokio::test]
    async fn before_tool_blocks_on_exit_two() {
        let directory = tempfile::tempdir().unwrap();
        let hook = interceptor(
            &directory,
            config("printf denied; exit 2"),
            Arc::new(SecretScope::in_memory()),
        );
        let error = hook
            .before_tool_call(&call(json!({})), &SessionId::generate())
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            HermesError::Security(message) if message.contains("denied")
        ));
    }

    #[tokio::test]
    async fn before_tool_blocks_on_stdout_json() {
        let directory = tempfile::tempdir().unwrap();
        let hook = interceptor(
            &directory,
            config("printf '{\"decision\":\"block\",\"reason\":\"nope\"}'"),
            Arc::new(SecretScope::in_memory()),
        );
        let decision = hook
            .evaluate(
                HookEvent::BeforeTool,
                &call(json!({})),
                &SessionId::generate(),
            )
            .await
            .unwrap();
        assert_eq!(
            decision,
            HookDecision::Block {
                reason: "nope".to_owned()
            }
        );
    }

    #[tokio::test]
    async fn timeout_kills_child_and_fails_closed() {
        let directory = tempfile::tempdir().unwrap();
        let hook = interceptor(
            &directory,
            ShellHookConfig {
                command: config("echo $$ > hook.pid; sleep 30").command,
                timeout_secs: 1,
                consented: true,
                ..ShellHookConfig::default()
            },
            Arc::new(SecretScope::in_memory()),
        );
        let decision = hook
            .evaluate(
                HookEvent::BeforeTool,
                &call(json!({})),
                &SessionId::generate(),
            )
            .await
            .unwrap();
        assert!(matches!(decision, HookDecision::Block { .. }));
        assert_process_terminated(directory.path()).await;
    }

    #[tokio::test]
    async fn secrets_are_redacted_before_stdin_reaches_hook() {
        const SECRET: &str = "synthetic-hook-secret-123456";
        let directory = tempfile::tempdir().unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("HOOK_TEST_SECRET", SECRET).unwrap();
        let hook = interceptor(
            &directory,
            config("cat > payload.json; printf '{\"decision\":\"allow\"}'"),
            Arc::new(secrets),
        );
        hook.before_tool_call(
            &call(json!({"note": format!("prefix {SECRET} suffix")})),
            &SessionId::generate(),
        )
        .await
        .unwrap();

        let payload = fs::read_to_string(directory.path().join("payload.json")).unwrap();
        assert!(!payload.contains(SECRET));
        assert!(payload.contains("[REDACTED]"));
        let decoded: Value = serde_json::from_str(&payload).unwrap();
        assert_eq!(decoded["event"], "before_tool");
        assert_eq!(decoded["arguments"]["note"], "prefix [REDACTED] suffix");
    }

    async fn assert_pid_terminated(pid_file: &Path) {
        let pid = fs::read_to_string(pid_file).unwrap();
        for _ in 0..100 {
            let finished = std::process::Command::new("ps")
                .args(["-o", "stat=", "-p"])
                .arg(pid.trim())
                .output()
                .is_ok_and(|output| !output.status.success());
            if finished {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("shell hook process {} remained running", pid.trim());
    }

    async fn assert_process_terminated(directory: &Path) {
        assert_pid_terminated(&directory.join("hook.pid")).await;
    }

    #[tokio::test]
    async fn pre_serialization_redaction_preserves_valid_json_for_special_chars_and_keys() {
        const QUOTED_SECRET: &str = "quoted\"secret\nline2\\slash";
        let directory = tempfile::tempdir().unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("QUOTED_SECRET", QUOTED_SECRET).unwrap();
        let hook = interceptor(
            &directory,
            config("cat > payload.json; printf '{\"decision\":\"allow\"}'"),
            Arc::new(secrets),
        );
        hook.before_tool_call(
            &call(json!({
                "note": format!("before {QUOTED_SECRET} after"),
                "password": "hunter2_secret",
                "token": "sk-1234567890123456",
            })),
            &SessionId::generate(),
        )
        .await
        .unwrap();

        let payload = fs::read_to_string(directory.path().join("payload.json")).unwrap();
        assert!(!payload.contains("quoted"));
        assert!(!payload.contains("line2"));
        assert!(!payload.contains("hunter2_secret"));
        assert!(!payload.contains("sk-1234567890123456"));
        let decoded: Value = serde_json::from_str(&payload).unwrap();
        assert_eq!(decoded["arguments"]["note"], "before [REDACTED] after");
        assert_eq!(decoded["arguments"]["password"], "[REDACTED]");
        assert_eq!(decoded["arguments"]["token"], "[REDACTED]");
    }

    #[tokio::test]
    async fn stdin_and_output_limits_and_control_stripping_and_workspace_checks() {
        let directory = tempfile::tempdir().unwrap();

        // Reject symlink and non-directory workspace roots.
        let link = directory.path().join("ws-link");
        std::os::unix::fs::symlink(directory.path(), &link).unwrap();
        assert!(matches!(
            ShellHookInterceptor::new(
                vec![config("true")],
                &link,
                Arc::new(SecretScope::in_memory())
            ),
            Err(HermesError::Security(_))
        ));
        let file = directory.path().join("not-a-dir");
        fs::write(&file, b"x").unwrap();
        assert!(matches!(
            ShellHookInterceptor::new(
                vec![config("true")],
                &file,
                Arc::new(SecretScope::in_memory())
            ),
            Err(HermesError::Validation(_))
        ));

        // Oversized stdin fails closed without spawning the hook.
        let stdin_hook = interceptor(
            &directory,
            config("printf ran > spawned; printf '{\"decision\":\"allow\"}'"),
            Arc::new(SecretScope::in_memory()),
        );
        let huge = "a".repeat(MAX_HOOK_STDIN_BYTES + 1);
        let decision = stdin_hook
            .evaluate(
                HookEvent::BeforeTool,
                &call(json!({ "blob": huge })),
                &SessionId::generate(),
            )
            .await
            .unwrap();
        assert!(matches!(decision, HookDecision::Block { .. }));
        assert!(!directory.path().join("spawned").exists());

        // Oversized stdout triggers output_limit promptly without stalling.
        let out_hook = interceptor(
            &directory,
            ShellHookConfig {
                command: config("echo $$ > out.pid; yes aaaa").command,
                max_output_bytes: 1024,
                timeout_secs: 5,
                consented: true,
                ..ShellHookConfig::default()
            },
            Arc::new(SecretScope::in_memory()),
        );
        let decision = out_hook
            .evaluate(
                HookEvent::BeforeTool,
                &call(json!({})),
                &SessionId::generate(),
            )
            .await
            .unwrap();
        assert!(matches!(decision, HookDecision::Block { .. }));
        if directory.path().join("out.pid").exists() {
            assert_pid_terminated(&directory.path().join("out.pid")).await;
        }

        // ASCII control characters (including ANSI escapes and newlines) are stripped.
        let ctrl_hook = interceptor(
            &directory,
            config(r#"printf '%s' '{"decision":"block","reason":"bad\u001b[31m\nline\tok"}'"#),
            Arc::new(SecretScope::in_memory()),
        );
        let decision = ctrl_hook
            .evaluate(
                HookEvent::BeforeTool,
                &call(json!({})),
                &SessionId::generate(),
            )
            .await
            .unwrap();
        assert_eq!(
            decision,
            HookDecision::Block {
                reason: "bad[31mlineok".to_owned(),
            }
        );
    }

    #[tokio::test]
    async fn hook_output_strips_unicode_bidi_and_format_characters() {
        let directory = tempfile::tempdir().unwrap();
        // The literal `\uXXXX` escapes are decoded by the hook's JSON parser,
        // so the reason carries real bidi/format characters (RLO, LRI, ZWSP,
        // Arabic letter mark) into `bounded_redacted`.
        let bidi_hook = interceptor(
            &directory,
            config(
                r#"printf '%s' '{"decision":"block","reason":"b\u202Ea\u2066d\u200Bok\u061C"}'"#,
            ),
            Arc::new(SecretScope::in_memory()),
        );
        let decision = bidi_hook
            .evaluate(
                HookEvent::BeforeTool,
                &call(json!({})),
                &SessionId::generate(),
            )
            .await
            .unwrap();
        assert_eq!(
            decision,
            HookDecision::Block {
                reason: "badok".to_owned(),
            }
        );
    }

    #[tokio::test]
    async fn normal_exit_preserves_helpers_but_outer_cancel_cleans_up_grandchildren() {
        let directory = tempfile::tempdir().unwrap();
        let hook = interceptor(
            &directory,
            config(
                "sleep 30 >/dev/null 2>&1 </dev/null & echo $! > grandchild.pid; printf '{\"decision\":\"allow\"}'",
            ),
            Arc::new(SecretScope::in_memory()),
        );
        let decision = hook
            .evaluate(
                HookEvent::BeforeTool,
                &call(json!({})),
                &SessionId::generate(),
            )
            .await
            .unwrap();
        assert_eq!(decision, HookDecision::Allow);
        let pid = fs::read_to_string(directory.path().join("grandchild.pid")).unwrap();
        let alive = std::process::Command::new("kill")
            .args(["-0", pid.trim()])
            .status()
            .is_ok_and(|status| status.success());
        assert!(alive, "a successful hook's detached helper must survive");
        let _ = std::process::Command::new("kill")
            .args(["-9", pid.trim()])
            .status();

        let cancel_hook = Arc::new(interceptor(
            &directory,
            ShellHookConfig {
                command: config(
                    "sleep 30 >/dev/null 2>&1 </dev/null & echo $! > cancel_gc.pid; wait",
                )
                .command,
                timeout_secs: 30,
                consented: true,
                ..ShellHookConfig::default()
            },
            Arc::new(SecretScope::in_memory()),
        ));
        let task = tokio::spawn({
            let cancel_hook = Arc::clone(&cancel_hook);
            async move {
                let _ = cancel_hook
                    .evaluate(
                        HookEvent::BeforeTool,
                        &call(json!({})),
                        &SessionId::generate(),
                    )
                    .await;
            }
        });
        let pid_file = directory.path().join("cancel_gc.pid");
        for _ in 0..100 {
            if fs::read_to_string(&pid_file).is_ok_and(|content| !content.trim().is_empty()) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        task.abort();
        let _ = task.await;
        assert_pid_terminated(&pid_file).await;
    }

    #[tokio::test]
    async fn own_exit_does_not_wait_for_a_helpers_inherited_pipes() {
        let directory = tempfile::tempdir().unwrap();
        let hook = interceptor(
            &directory,
            config("sleep 30 & echo $! > helper.pid; printf '{\"decision\":\"allow\"}'"),
            Arc::new(SecretScope::in_memory()),
        );
        let started = std::time::Instant::now();
        let decision = tokio::time::timeout(
            Duration::from_secs(6),
            hook.evaluate(
                HookEvent::BeforeTool,
                &call(json!({})),
                &SessionId::generate(),
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(decision, HookDecision::Allow);
        assert!(started.elapsed() < Duration::from_secs(6));
        let pid = fs::read_to_string(directory.path().join("helper.pid")).unwrap();
        let _ = std::process::Command::new("kill")
            .args(["-9", pid.trim()])
            .status();
    }

    #[test]
    fn bounded_redacted_strips_all_cf_characters_and_redacts_reassembled_secrets() {
        let directory = tempfile::tempdir().unwrap();
        let mut secrets = SecretScope::in_memory();
        let secret = "fixture-split-hook-secret-42";
        secrets.set("HOOK_TEST_SECRET", secret).unwrap();
        let hook = interceptor(&directory, config("true"), Arc::new(secrets));

        let ranges: &[std::ops::RangeInclusive<char>] = &[
            '\u{00AD}'..='\u{00AD}',
            '\u{034F}'..='\u{034F}',
            '\u{0600}'..='\u{0605}',
            '\u{061C}'..='\u{061C}',
            '\u{06DD}'..='\u{06DD}',
            '\u{070F}'..='\u{070F}',
            '\u{0890}'..='\u{0891}',
            '\u{08E2}'..='\u{08E2}',
            '\u{115F}'..='\u{1160}',
            '\u{17B4}'..='\u{17B5}',
            '\u{180E}'..='\u{180E}',
            '\u{200B}'..='\u{200F}',
            '\u{202A}'..='\u{202E}',
            '\u{2060}'..='\u{2064}',
            '\u{2066}'..='\u{206F}',
            '\u{3164}'..='\u{3164}',
            '\u{FEFF}'..='\u{FEFF}',
            '\u{FFA0}'..='\u{FFA0}',
            '\u{FFF9}'..='\u{FFFB}',
            '\u{110BD}'..='\u{110BD}',
            '\u{110CD}'..='\u{110CD}',
            '\u{13430}'..='\u{1343F}',
            '\u{1BCA0}'..='\u{1BCA3}',
            '\u{1D173}'..='\u{1D17A}',
            '\u{E0001}'..='\u{E0001}',
            '\u{E0020}'..='\u{E007F}',
        ];
        for range in ranges {
            for splitter in range.clone() {
                assert!(
                    is_bidi_or_format(splitter),
                    "expected format char U+{:04X}",
                    splitter as u32
                );
                let split = format!("blocked: fixture-split{splitter}-hook-secret-42");
                let rendered = hook.bounded_redacted(&split);
                assert!(
                    !rendered.contains(secret),
                    "split secret leaked for U+{:04X}: {rendered}",
                    splitter as u32
                );
                assert!(rendered.contains("[REDACTED]"), "{rendered}");
                assert!(!rendered.contains(splitter), "{rendered}");
            }
        }
    }

    #[test]
    fn bounded_redacted_follows_the_tool_result_limit_with_a_visible_cut() {
        let directory = tempfile::tempdir().unwrap();
        let hook = interceptor(
            &directory,
            config("true"),
            Arc::new(SecretScope::in_memory()),
        );

        // A reason the old 4 KiB decision cap cut to a head-only preview now
        // arrives whole: the agent reads the hook's whole instruction.
        let mid = format!("BEGIN{}END", "e".repeat(19_995));
        assert_eq!(hook.bounded_redacted(&mid), mid);

        // Past the tool-result limit the reason keeps both ends around a
        // counted, visible notice instead of silently losing its middle.
        let total = hermes_core::DEFAULT_RESULT_SIZE_CHARS + 5_000;
        let long = format!("START{}FINISH", "y".repeat(total - 11));
        let rendered = hook.bounded_redacted(&long);
        assert!(
            rendered.chars().count() <= hermes_core::DEFAULT_RESULT_SIZE_CHARS,
            "{}",
            rendered.chars().count()
        );
        assert!(rendered.starts_with("START"), "{rendered}");
        assert!(rendered.ends_with("FINISH"), "{rendered}");
        assert!(
            rendered.contains("[HOOK OUTPUT TRUNCATED - ")
                && rendered.contains(" chars omitted out of "),
            "{rendered}"
        );
        // The notice's own counts must describe exactly what is missing.
        let notice = rendered
            .lines()
            .find(|line| line.contains("TRUNCATED"))
            .unwrap_or_default();
        let omitted: usize = notice
            .split("TRUNCATED - ")
            .nth(1)
            .unwrap_or_default()
            .split(" chars omitted")
            .next()
            .unwrap_or_default()
            .chars()
            .filter(char::is_ascii_digit)
            .collect::<String>()
            .parse()
            .unwrap_or_default();
        let kept_y = rendered.matches('y').count();
        assert_eq!(
            kept_y.saturating_add(omitted),
            total - 11,
            "kept plus omitted must equal the whole reason"
        );
    }

    #[cfg(test)]
    mod guard_tests {
        use super::{
            GuardFileVersion, GuardReadError, GuardVerdict, HomeGuardState, HookConsentScope,
            HookEvent, RoutedHomeGuards, ShellHookConfig, guards_need_arming,
        };
        use std::collections::BTreeSet;

        fn guard_hook(event: HookEvent, script: &str) -> ShellHookConfig {
            ShellHookConfig {
                command: vec![
                    "/usr/bin/env".to_owned(),
                    "sh".to_owned(),
                    script.to_owned(),
                ],
                events: BTreeSet::from([event]),
                ..ShellHookConfig::default()
            }
        }

        fn guard_state(config: &str, managed: Option<&str>) -> HomeGuardState {
            HomeGuardState {
                allowlist: None,
                config: Some(GuardFileVersion::of(config.as_bytes())),
                managed_config: managed.map(|managed| GuardFileVersion::of(managed.as_bytes())),
                secret_scope: true,
            }
        }

        #[test]
        fn a_routed_home_is_armed_with_its_configured_guards_before_its_first_delivery() {
            let mut guards = RoutedHomeGuards::default();
            let state = guard_state("hooks: [a]", None);
            let hooks = [guard_hook(HookEvent::BeforeTool, "/home/before.sh")];
            assert!(guards_need_arming(&guards, "profile-b", false, &state));
            assert_eq!(
                guards.arm("profile-b", false, &state, Ok(&hooks)),
                GuardVerdict::Armed
            );
            assert_eq!(guards.hooks("profile-b")[0].command, hooks[0].command);
            assert!(!guards_need_arming(&guards, "profile-b", false, &state));
            // Nothing changed: the guards in place stand, and a repeat config adds nothing twice.
            assert_eq!(
                guards.arm("profile-b", false, &state, Ok(&hooks)),
                GuardVerdict::Kept
            );
            assert_eq!(guards.hooks("profile-b").len(), 1);
            // The process's own home is registered at startup and never armed here.
            assert_eq!(
                guards.arm("profile-a", true, &state, Ok(&hooks)),
                GuardVerdict::Kept
            );
            assert!(guards.hooks("profile-a").is_empty());
        }

        #[test]
        fn an_empty_or_unreadable_config_never_disarms_a_guard() {
            let mut guards = RoutedHomeGuards::default();
            let hooks = [guard_hook(HookEvent::BeforeTool, "/home/before.sh")];
            guards.arm(
                "profile-b",
                false,
                &guard_state("hooks: [a]", None),
                Ok(&hooks),
            );
            // An emptied config keeps every guard.
            let emptied = guard_state("hooks: []", None);
            assert_eq!(
                guards.arm("profile-b", false, &emptied, Ok(&[])),
                GuardVerdict::Armed
            );
            assert_eq!(guards.hooks("profile-b").len(), 1);
            // A file that could not be read keeps them too, and the next delivery syncs again.
            let unreadable = HomeGuardState {
                config: None,
                ..guard_state("", None)
            };
            assert_eq!(
                guards.arm(
                    "profile-b",
                    false,
                    &unreadable,
                    Err(GuardReadError::Unreadable)
                ),
                GuardVerdict::Retry
            );
            assert_eq!(guards.hooks("profile-b").len(), 1);
            assert!(guards_need_arming(&guards, "profile-b", false, &unreadable));
            // Once readable, a config that adds a hook adds it and removes nothing.
            let extra = [
                guard_hook(HookEvent::BeforeTool, "/home/before.sh"),
                guard_hook(HookEvent::AfterTool, "/home/after.sh"),
            ];
            let grown = guard_state("hooks: [a, b]", None);
            assert_eq!(
                guards.arm("profile-b", false, &grown, Ok(&extra)),
                GuardVerdict::Armed
            );
            let commands = guards
                .hooks("profile-b")
                .iter()
                .map(|hook| hook.command.last().cloned())
                .collect::<Vec<_>>();
            assert_eq!(
                commands,
                vec![
                    Some("/home/before.sh".to_owned()),
                    Some("/home/after.sh".to_owned()),
                ]
            );
        }

        #[test]
        fn a_broken_config_is_synced_again_only_once_the_file_changes() {
            let mut guards = RoutedHomeGuards::default();
            let hooks = [guard_hook(HookEvent::BeforeTool, "/home/before.sh")];
            guards.arm(
                "profile-b",
                false,
                &guard_state("hooks: [a]", None),
                Ok(&hooks),
            );
            // The file now parses as broken YAML: the guards stand, and the home is
            // not synced again until the file changes.
            let broken = guard_state("hooks: [", None);
            assert_eq!(
                guards.arm("profile-b", false, &broken, Err(GuardReadError::Broken)),
                GuardVerdict::Retry
            );
            assert!(!guards_need_arming(&guards, "profile-b", false, &broken));
            assert_eq!(
                guards.arm("profile-b", false, &broken, Err(GuardReadError::Broken)),
                GuardVerdict::Kept
            );
            assert_eq!(guards.hooks("profile-b").len(), 1);
            // An edit that keeps the file's timestamp is still a change.
            let repaired = guard_state("hooks: [a]", None);
            assert!(guards_need_arming(&guards, "profile-b", false, &repaired));
            assert_eq!(
                guards.arm("profile-b", false, &repaired, Ok(&hooks)),
                GuardVerdict::Armed
            );
            assert!(!guards_need_arming(&guards, "profile-b", false, &repaired));
        }

        #[test]
        fn a_managed_config_change_or_a_scope_change_arms_again() {
            let mut guards = RoutedHomeGuards::default();
            let hooks = [guard_hook(HookEvent::BeforeTool, "/home/before.sh")];
            let first = guard_state("hooks: [a]", Some("managed: 1"));
            guards.arm("profile-b", false, &first, Ok(&hooks));
            let managed_edit = guard_state("hooks: [a]", Some("managed: 2"));
            assert!(guards_need_arming(
                &guards,
                "profile-b",
                false,
                &managed_edit
            ));
            let unscoped = HomeGuardState {
                secret_scope: false,
                ..first.clone()
            };
            assert!(guards_need_arming(&guards, "profile-b", false, &unscoped));
            guards.arm("profile-b", false, &unscoped, Ok(&hooks));
            assert!(!guards_need_arming(&guards, "profile-b", false, &unscoped));
            // A profile created again under the same name wires its hooks anew.
            assert!(guards.forget("profile-b"));
            assert!(!guards.forget("profile-b"));
            assert!(guards.hooks("profile-b").is_empty());
            assert!(guards_need_arming(&guards, "profile-b", false, &unscoped));
            assert_eq!(
                guards.arm("profile-b", false, &unscoped, Ok(&hooks)),
                GuardVerdict::Armed
            );
            assert_eq!(guards.hooks("profile-b").len(), 1);
        }

        #[test]
        fn the_launch_profiles_opt_in_never_reaches_a_routed_profile() {
            let mut scope = HookConsentScope::default();
            scope.set_process_accept(true);
            assert!(scope.accept_in_force("profile-a", true, false));
            assert!(!scope.accept_in_force("profile-b", false, false));
            assert!(scope.accept_in_force("profile-b", false, true));
            // A gateway that registers a home's hooks itself extends its opt-in there.
            scope.register("profile-b", true);
            assert!(scope.accept_in_force("profile-b", false, false));
            // A routed build does not.
            scope.register("profile-c", false);
            assert!(!scope.accept_in_force("profile-c", false, false));
            assert_eq!(scope.process_homes().collect::<Vec<_>>(), vec!["profile-b"]);
            // Without the process opt-in, only the home's own config value counts.
            scope.set_process_accept(false);
            assert!(!scope.accept_in_force("profile-a", true, false));
            assert!(scope.accept_in_force("profile-a", true, true));
        }

        #[test]
        fn a_recreated_home_does_not_inherit_retired_process_consent() {
            let mut scope = HookConsentScope::default();
            scope.set_process_accept(true);
            scope.register("profile-b", true);
            assert!(scope.accept_in_force("profile-b", false, false));

            assert!(scope.forget_retired_home("profile-b"));
            assert!(!scope.forget_retired_home("profile-b"));
            assert!(!scope.accept_in_force("profile-b", false, false));
            assert!(scope.accept_in_force("profile-b", false, true));
            assert!(scope.process_homes().next().is_none());
        }

        #[test]
        fn guard_file_versions_follow_the_content_not_the_clock() {
            let first = GuardFileVersion::of(b"hooks: [a]");
            let same = GuardFileVersion::of(b"hooks: [a]");
            let edited = GuardFileVersion::of(b"hooks: [b]");
            assert_eq!(first, same);
            assert_ne!(first, edited);
            assert_eq!(first.len, 10);
            assert_ne!(first.digest, edited.digest);
            assert_ne!(
                GuardFileVersion::of(b"aa"),
                GuardFileVersion::of(b"ab"),
                "same length, other bytes"
            );
        }
    }
}
