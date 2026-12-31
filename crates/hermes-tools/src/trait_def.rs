//! Shared tool contracts, execution context, and result types.
//!
//! Every concrete tool implements [`Tool`] and receives a [`ToolContext`] that
//! carries the confined workspace, approval policy, persistent state, skills,
//! terminal backend, secret scope, and delegation limits for one agent turn.

#![forbid(unsafe_code)]

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;

use hermes_core::{HermesError, HermesHome, HermesResult, ImageInput, SecretScope, SessionId};
use hermes_security::{ApprovalEngine, PathPolicy};
use hermes_skills::{RequiredEnvEntry, SecretPromptRun, SkillManager};
use hermes_storage::StateStore;
use hermes_terminal::{BackgroundProcessRegistry, TerminalBackend};

/// Errors raised while validating or executing a tool.
///
/// Every variant converts into [`HermesError::Tool`] through the
/// [`From<ToolError>`] implementation so callers observe one stable error
/// category regardless of which tool rejected the invocation.
#[derive(Debug, thiserror::Error)]
pub enum ToolError {
    /// The tool name is not present in the registry.
    #[error("unknown tool: {0}")]
    UnknownTool(String),

    /// The JSON arguments are missing a required field or use an invalid type
    /// or value.
    #[error("invalid tool arguments: {0}")]
    InvalidArguments(String),

    /// The approval engine or another security boundary refused the call.
    #[error("tool invocation denied: {0}")]
    Denied(String),

    /// The tool failed while performing an otherwise valid operation.
    #[error("tool execution failed: {0}")]
    Execution(String),
}

impl From<ToolError> for HermesError {
    fn from(value: ToolError) -> Self {
        Self::Tool(value.to_string())
    }
}

/// Metadata field carrying the opaque ticket for an unconfirmed screenshot.
///
/// A tool result that delivers screenshot pixels sets this field (with
/// [`SCREENSHOT_DELIVERY_PENDING_FIELD`]) so the runner can confirm the
/// delivery once the image is part of the provider request it actually sends.
pub const SCREENSHOT_DELIVERY_TICKET_FIELD: &str = "screenshot_delivery_ticket";

/// Metadata flag marking a screenshot whose delivery is not confirmed yet.
pub const SCREENSHOT_DELIVERY_PENDING_FIELD: &str = "screenshot_delivery_pending";

/// Interactive callback that asks a person for one required environment value.
pub type SecretCaptureCallback = Arc<dyn Fn(&RequiredEnvEntry) -> Option<String> + Send + Sync>;

/// Asynchronous callback used by delegation tools to start and await a
/// subagent, receiving the delegated prompt, a short task label, and a shared
/// optional JSON Schema enforced against the child turn's final response.
pub type SubagentCallback = Arc<
    dyn Fn(
            String,
            String,
            Option<Arc<serde_json::Value>>,
        ) -> Pin<Box<dyn Future<Output = HermesResult<String>> + Send>>
        + Send
        + Sync,
>;

/// Everything a tool may need while executing inside one session.
///
/// The context intentionally owns shared handles ([`Arc`]) so it can be borrowed
/// across concurrent tool calls without cloning the underlying state stores.
pub struct ToolContext {
    /// Canonical workspace root used as the default directory for tools.
    pub workspace_root: PathBuf,
    /// Authoritative profile-scoped Hermes home for this session.
    ///
    /// Filesystem tools use this root, plus its base home and sibling profiles,
    /// for file-safety checks so credential stores cannot be reached through a
    /// workspace or environment-derived path.
    pub hermes_home: HermesHome,
    /// Fail-closed confinement policy for every filesystem read and write.
    pub path_policy: PathPolicy,
    /// Command and tool approval policy for this session.
    pub approval: ApprovalEngine,
    /// Persistent session, memory, and scheduler state.
    pub store: Arc<StateStore>,
    /// Catalog and lifecycle manager for reusable skills.
    pub skills: Arc<SkillManager>,
    /// Foreground command execution backend.
    pub terminal: Arc<dyn TerminalBackend>,
    /// Registry managing long-running background commands.
    pub bg_processes: Arc<BackgroundProcessRegistry>,
    /// Identifier of the session that owns the current turn.
    pub session_id: SessionId,
    /// Authoritative upstream call identifier, never read from model arguments.
    pub call_id: Option<String>,
    /// Cooperative cancellation signal for the active turn, when one is available.
    pub cancel_rx: Option<tokio::sync::watch::Receiver<bool>>,
    /// Secret scope used for redaction and explicit secret lookup.
    pub secrets: Arc<SecretScope>,
    /// Current delegation nesting depth (zero for the root agent).
    pub delegation_depth: usize,
    /// Maximum delegation nesting depth permitted for this run.
    pub max_delegation_depth: usize,
    /// Optional callback for spawning delegated subagents.
    pub subagent_runner: Option<SubagentCallback>,
    /// How the run carrying this tool call was started, deciding whether a
    /// missing skill secret may prompt anyone.
    pub secret_prompt_run: SecretPromptRun,
    /// Interactive secret-capture callback bound for this turn, if any.
    pub secret_capture: Option<SecretCaptureCallback>,
}

/// Operator-facing summary and deferred grant for one prepared invocation.
pub struct PreparedApproval {
    /// Structured fields resolved before the operator reviews the invocation.
    pub summary_fields: serde_json::Map<String, serde_json::Value>,
    /// Grant issuer whose implementation revokes unconsumed grants on drop.
    pub grant: Box<dyn ApprovalGrantHandle>,
    /// Whether this invocation is a routine offer governed by the shared
    /// per-chat budget. A spent budget suppresses the card entirely instead
    /// of re-emitting it as a required one.
    pub routine_offer: bool,
}

impl std::fmt::Debug for PreparedApproval {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedApproval")
            .field("summary_fields", &self.summary_fields)
            .field("routine_offer", &self.routine_offer)
            .field("grant", &"<ApprovalGrantHandle>")
            .finish()
    }
}

/// Deferred one-shot approval issuance for a prepared tool invocation.
///
/// Implementations must revoke any issued but unconsumed grant when dropped.
pub trait ApprovalGrantHandle: Send + Sync {
    /// Deliver the bound grant immediately before approved execution.
    fn issue(&self) -> HermesResult<()>;
}

/// Normalized result returned by every tool implementation.
///
/// A tool may report a domain-level failure with [`ToolResult::err`] while still
/// returning `Ok` from [`Tool::execute`]; transport and validation failures use
/// the surrounding [`HermesResult`] instead.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolResult {
    /// Human- or model-readable output, already bounded by the tool.
    pub output: String,
    /// Whether the output represents a failed operation.
    pub is_error: bool,
    /// Structured details for UIs, telemetry, and follow-up tools.
    pub metadata: serde_json::Value,
}

/// Reserved metadata key carrying one native tool image and its replay hint.
///
/// The runner removes this field from the result before metadata is redacted,
/// exposed to interceptors, or persisted; only the validated [`ImageInput`]
/// travels on the tool message.
pub const NATIVE_TOOL_IMAGE_FIELD: &str = "_native_tool_image";

/// One validated image a tool hands the main model natively.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeToolImage {
    image: ImageInput,
    hint: String,
}

impl NativeToolImage {
    /// Build one native image attachment with its saved replay hint.
    #[must_use]
    pub fn new(image: ImageInput, hint: impl Into<String>) -> Self {
        Self {
            image,
            hint: hint.into(),
        }
    }

    /// Return the validated image.
    #[must_use]
    pub fn image(&self) -> &ImageInput {
        &self.image
    }

    /// Return the saved hint naming the retained copy.
    #[must_use]
    pub fn hint(&self) -> &str {
        &self.hint
    }

    /// Consume the attachment into its image and hint.
    #[must_use]
    pub fn into_parts(self) -> (ImageInput, String) {
        (self.image, self.hint)
    }

    /// Decode one reserved metadata value, validating the image and hint.
    fn from_value(value: &serde_json::Value) -> Option<Self> {
        let media_type = value.get("media_type")?.as_str()?;
        let data_base64 = value.get("data_base64")?.as_str()?;
        let detail = value
            .get("detail")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned);
        let image = ImageInput::new(media_type, data_base64, detail).ok()?;
        let hint = value
            .get("hint")?
            .as_str()
            .filter(|hint| !hint.is_empty())
            .map(str::to_owned)?;
        Some(Self { image, hint })
    }

    /// Encode the attachment as its reserved metadata value.
    fn to_value(&self) -> serde_json::Value {
        serde_json::json!({
            "media_type": &self.image.media_type,
            "data_base64": &self.image.data_base64,
            "detail": &self.image.detail,
            "hint": &self.hint,
        })
    }
}

impl ToolResult {
    /// Build a successful result with null metadata.
    pub fn ok(output: impl Into<String>) -> Self {
        Self {
            output: output.into(),
            is_error: false,
            metadata: serde_json::Value::Null,
        }
    }

    /// Build a failed result with null metadata.
    pub fn err(output: impl Into<String>) -> Self {
        Self {
            output: output.into(),
            is_error: true,
            metadata: serde_json::Value::Null,
        }
    }

    /// Attach one validated native tool image and its saved replay hint.
    ///
    /// The reserved metadata field is internal transport: the runner consumes
    /// it immediately after execution and moves the image onto the tool
    /// message, so it never reaches redaction, interceptors, or storage.
    #[must_use]
    pub fn with_native_image(mut self, image: ImageInput, hint: impl Into<String>) -> Self {
        let native = NativeToolImage::new(image, hint);
        if native.hint().is_empty() {
            return self;
        }
        let encoded = native.to_value();
        match &mut self.metadata {
            serde_json::Value::Object(metadata) => {
                metadata.insert(NATIVE_TOOL_IMAGE_FIELD.to_owned(), encoded);
            }
            other => {
                let mut metadata = serde_json::Map::new();
                metadata.insert(NATIVE_TOOL_IMAGE_FIELD.to_owned(), encoded);
                *other = serde_json::Value::Object(metadata);
            }
        }
        self
    }

    /// Remove and validate the reserved native tool image attachment.
    pub fn take_native_image(&mut self) -> Option<NativeToolImage> {
        let serde_json::Value::Object(metadata) = &mut self.metadata else {
            return None;
        };
        let encoded = metadata.remove(NATIVE_TOOL_IMAGE_FIELD)?;
        if metadata.is_empty() {
            self.metadata = serde_json::Value::Null;
        }
        NativeToolImage::from_value(&encoded)
    }

    /// Validate and return the reserved native tool image attachment.
    #[must_use]
    pub fn native_image(&self) -> Option<NativeToolImage> {
        let serde_json::Value::Object(metadata) = &self.metadata else {
            return None;
        };
        NativeToolImage::from_value(metadata.get(NATIVE_TOOL_IMAGE_FIELD)?)
    }
}

/// The workspace paths one LANDED `write_file` / `patch_file` call changed, or
/// `None` when the call is not a landed file mutation.
///
/// A landed call is one whose result is not an error: a denied, mismatched, or
/// otherwise failed edit records nothing. The path is the resolved target the
/// tool reports in its result metadata, falling back to the path the model
/// requested. Pure parsing - the filesystem is never touched here, so a hosted
/// caller can inspect the outcome before deciding whether host bookkeeping may
/// resolve anything.
#[must_use]
pub fn landed_file_mutation_paths(
    tool_name: &str,
    args: &serde_json::Value,
    result: &ToolResult,
) -> Option<Vec<std::path::PathBuf>> {
    if result.is_error
        || !matches!(
            crate::registry::canonical_tool_name(tool_name),
            "write_file" | "patch_file"
        )
    {
        return None;
    }
    let resolved = result
        .metadata
        .get("path")
        .and_then(serde_json::Value::as_str);
    let requested = args.get("path").and_then(serde_json::Value::as_str);
    let path = resolved.or(requested)?;
    Some(vec![std::path::PathBuf::from(path)])
}

/// Classification of a tool's output for redaction purposes.
///
/// General output may be scrubbed with the full assignment grammar, while file
/// content must be scrubbed only for exact configured values and structured
/// credentials so source code is returned byte-for-byte.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ToolOutputClass {
    /// Arbitrary model-visible output such as logs, errors, or command results.
    #[default]
    GeneralOutput,
    /// Verbatim file content whose source syntax must never be rewritten.
    FileContent,
}

/// Object-safe asynchronous contract implemented by every Hermes tool.
#[async_trait::async_trait]
pub trait Tool: Send + Sync {
    /// Stable name used by the model and the registry.
    fn name(&self) -> &str;

    /// Concise description shown in tool definitions.
    fn description(&self) -> &str;

    /// Logical toolset used by [`crate::registry::ToolRegistry::filtered`].
    fn toolset(&self) -> &str;

    /// Names of deferred tools reachable through this tool (non-empty for the `tool_call` bridge).
    fn deferred_tool_names(&self) -> Vec<String> {
        Vec::new()
    }

    /// Provider identity when this registry entry belongs to a memory provider.
    ///
    /// Ordinary tools return `None`. A self-registered provider tool returns
    /// the same identity as its active provider so collision reconciliation
    /// does not mistake it for an unrelated registry owner.
    fn memory_provider_id(&self) -> Option<&str> {
        None
    }

    /// Classification used to choose the redaction strategy for returned output.
    fn output_class(&self) -> ToolOutputClass {
        ToolOutputClass::GeneralOutput
    }

    /// Remove input secrets from a cloned argument preview before it is shown.
    ///
    /// This hook never changes the arguments used for execution. Implementations
    /// should redact only tool-specific typed input or source text that generic
    /// credential matching cannot recognize; the default leaves previews intact.
    fn redact_preview_arguments(&self, _arguments: &mut serde_json::Value) {}

    /// JSON Schema describing the accepted argument object.
    fn parameters_schema(&self) -> serde_json::Value;

    /// Resolve operator-facing details and defer a one-shot grant when required.
    fn prepare_approval(
        &self,
        _args: &serde_json::Value,
        _ctx: &ToolContext,
    ) -> HermesResult<Option<PreparedApproval>> {
        Ok(None)
    }

    /// Validate and execute the tool with `args`.
    async fn execute(&self, args: serde_json::Value, ctx: &ToolContext)
    -> HermesResult<ToolResult>;

    /// Confirm that a screenshot this tool delivered reached the model.
    ///
    /// The runner calls this once a tool result carrying a pending screenshot
    /// delivery ticket (the [`SCREENSHOT_DELIVERY_TICKET_FIELD`] and
    /// [`SCREENSHOT_DELIVERY_PENDING_FIELD`] metadata fields) is part of the
    /// provider request it actually sends. `session` is the owning session
    /// and `ticket` the opaque value from the result. Returns whether the
    /// pending ticket was confirmed; tools without a screenshot delivery
    /// ledger report `false`.
    fn confirm_delivered_screenshot(&self, _session: &str, _ticket: &str) -> bool {
        false
    }

    /// Forget a screenshot after a request-level image cap dropped its pixels.
    ///
    /// The runner calls this with the same session and opaque ticket used by
    /// [`Self::confirm_delivered_screenshot`]. The next identical capture must
    /// deliver its pixels again instead of claiming the screen is unchanged.
    /// Tools without a screenshot delivery ledger report `false`.
    fn forget_delivered_screenshot(&self, _session: &str, _ticket: &str) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn landed_file_mutation_paths_keeps_only_landed_write_tools() {
        let landed = ToolResult {
            output: "wrote 5 bytes".to_owned(),
            is_error: false,
            metadata: serde_json::json!({"path": "/workspace/notes.txt", "bytes_written": 5}),
        };
        assert_eq!(
            landed_file_mutation_paths(
                "write_file",
                &serde_json::json!({"path": "notes.txt", "content": "hello"}),
                &landed,
            ),
            Some(vec![std::path::PathBuf::from("/workspace/notes.txt")])
        );
        // Upstream aliases normalize to their canonical tool first.
        assert_eq!(
            landed_file_mutation_paths("patch", &serde_json::json!({"path": "notes.txt"}), &landed,),
            Some(vec![std::path::PathBuf::from("/workspace/notes.txt")])
        );

        // A failed edit records nothing, whatever the tool named.
        let failed = ToolResult {
            output: "Could not find match for old_text".to_owned(),
            is_error: true,
            metadata: serde_json::json!({"path": "/workspace/notes.txt"}),
        };
        assert_eq!(
            landed_file_mutation_paths(
                "write_file",
                &serde_json::json!({"path": "notes.txt"}),
                &failed,
            ),
            None
        );

        // A non-mutating tool records nothing even on success.
        let read = ToolResult::ok("file contents");
        assert_eq!(
            landed_file_mutation_paths(
                "read_file",
                &serde_json::json!({"path": "notes.txt"}),
                &read,
            ),
            None
        );

        // Without a resolved target the requested path stands in.
        let bare = ToolResult {
            output: "wrote 5 bytes".to_owned(),
            is_error: false,
            metadata: serde_json::Value::Null,
        };
        assert_eq!(
            landed_file_mutation_paths(
                "write_file",
                &serde_json::json!({"path": "requested.txt"}),
                &bare,
            ),
            Some(vec![std::path::PathBuf::from("requested.txt")])
        );

        // No path anywhere records nothing.
        assert_eq!(
            landed_file_mutation_paths(
                "write_file",
                &serde_json::json!({"content": "hello"}),
                &bare,
            ),
            None
        );
    }
}
