//! Provider-neutral request, response, streaming, and mock types.
#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use hermes_core::{HermesError, Message, TokenUsage};
use serde_json::Value;

use crate::failure::TurnFastRetryState;

/// Errors produced by language-model provider implementations.
#[derive(Debug, thiserror::Error)]
pub enum ProviderError {
    /// The provider transport failed or returned an unsuccessful HTTP status.
    #[error("provider HTTP error: {0}")]
    Http(String),
    /// Credentials are missing, malformed, or rejected by the provider.
    #[error("provider authentication error: {0}")]
    Auth(String),
    /// The provider rejected the request because a rate limit was exceeded.
    #[error("provider rate limit exceeded: {message}")]
    RateLimited {
        /// Sanitized provider status and response text.
        message: String,
        /// Delay advertised by the provider's `Retry-After` response header.
        retry_after: Option<Duration>,
    },
    /// The provider returned malformed, incomplete, or unusable data.
    #[error("invalid provider response: {0}")]
    InvalidResponse(String),
    /// The provider stream violated framing or resource bounds.
    #[error("provider protocol error: {0}")]
    Protocol(String),
    /// The caller cancelled before another request could be attempted.
    #[error("provider request cancelled: {0}")]
    Cancelled(String),
    /// The request target was refused by SSRF validation.
    #[error("provider SSRF refusal: {0}")]
    Ssrf(String),
}

impl ProviderError {
    pub(crate) fn retry_after(&self) -> Option<Duration> {
        match self {
            Self::RateLimited { retry_after, .. } => *retry_after,
            _ => None,
        }
    }
}

impl From<ProviderError> for HermesError {
    fn from(error: ProviderError) -> Self {
        match error {
            ProviderError::Http(message)
            | ProviderError::Auth(message)
            | ProviderError::InvalidResponse(message)
            | ProviderError::RateLimited { message, .. } => Self::Provider(message),
            ProviderError::Protocol(message) => Self::Protocol(message),
            ProviderError::Cancelled(message) => Self::Cancelled(message),
            ProviderError::Ssrf(message) => Self::Security(message),
        }
    }
}

/// A provider tool declaration in JSON Schema form.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ToolDefinition {
    /// Stable function name exposed to the model.
    pub name: String,
    /// Human-readable explanation of what the tool does.
    pub description: String,
    /// JSON Schema object describing the tool arguments.
    pub parameters: Value,
}

/// Provider-neutral control over whether and how the model invokes tools.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    /// Let the model decide whether to invoke a tool.
    Auto,
    /// Prevent the model from invoking tools.
    None,
    /// Require the model to invoke at least one available tool.
    Required,
    /// Require the model to invoke one named tool.
    Tool {
        /// Stable function name from the corresponding tool declaration.
        name: String,
    },
}

/// A normalized completion request accepted by every provider adapter.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ChatRequest {
    /// Provider-specific model identifier.
    pub model: String,
    /// Ordered conversation transcript.
    pub messages: Vec<Message>,
    /// Tools the model may invoke during this request.
    pub tools: Vec<ToolDefinition>,
    /// Optional completion-token ceiling.
    pub max_tokens: Option<u32>,
    /// Optional sampling temperature.
    pub temperature: Option<f32>,
    /// Whether the caller wants incremental stream chunks.
    pub stream: bool,
    /// Optional reasoning effort (`none`, `minimal`, `low`, `medium`, `high`, or `xhigh`).
    /// Adapters trim, lowercase, and ignore unknown or non-ASCII values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Optional Anthropic extended-thinking budget (at least 1024 when enabled).
    /// Explicit `max_tokens` must exceed the budget; an unset ceiling is raised if needed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_budget: Option<u32>,
    /// Optional provider-neutral policy controlling tool invocation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    /// Optional OpenAI service tier requested for this completion.
    ///
    /// Providers emit it only when the resolved route is eligible; a
    /// third-party proxy or a non-fast model drops it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    /// Per-turn state for the single CDN error-page fast retry.
    ///
    /// Shared by every provider request inside one top-level agent turn and
    /// never serialized or compared as request content.
    #[serde(skip)]
    pub watched_turn_fast_retry: Option<Arc<TurnFastRetryState>>,
}

pub(crate) fn normalized_reasoning_effort(value: Option<&str>) -> Option<String> {
    let effort = value?.trim();
    if !effort.is_ascii() {
        return None;
    }
    let normalized = effort.to_ascii_lowercase();
    matches!(
        normalized.as_str(),
        "none" | "minimal" | "low" | "medium" | "high" | "xhigh"
    )
    .then_some(normalized)
}

/// A normalized non-streaming completion response.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatResponse {
    /// Assistant message containing text, reasoning, and any tool calls.
    pub message: Message,
    /// Provider-reported token accounting.
    pub usage: TokenUsage,
    /// Provider-specific stop reason.
    pub finish_reason: String,
    /// Concrete model identifier that served the request.
    pub model: String,
}

/// Internal intake facts that must survive after raw content blocks are decoded.
///
/// The normalized [`Message`] has no place for a signature, so a signed thinking
/// block would otherwise become indistinguishable from ordinary readable
/// reasoning. These flags retain that distinction until the agent's answer
/// policy runs. They are never sent to a provider.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompletionMetadata {
    /// Bitmask of [`CompletionMetadata`] intake facts.
    flags: u8,
}

impl CompletionMetadata {
    /// Raw content carried a typed thinking/reasoning block.
    const TYPED_REASONING: u8 = 1 << 0;
    /// A separate reasoning field survived alongside content.
    const SEPARATE_REASONING: u8 = 1 << 1;
    /// A signed or redacted thinking block was present.
    const SIGNED_THINKING: u8 = 1 << 2;
    /// The reply contained at least one Google-marked thought block.
    const GOOGLE_THOUGHT: u8 = 1 << 3;
    /// A structured refusal replaced the raw content.
    const REFUSAL_REPLACES_CONTENT: u8 = 1 << 4;

    /// Return whether raw content carried a typed thinking/reasoning block.
    #[must_use]
    pub fn typed_reasoning(self) -> bool {
        self.flags & Self::TYPED_REASONING != 0
    }

    /// Return whether a separate reasoning field survived alongside content.
    #[must_use]
    pub fn separate_reasoning(self) -> bool {
        self.flags & Self::SEPARATE_REASONING != 0
    }

    /// Return whether a signed or redacted thinking block was present.
    #[must_use]
    pub fn signed_thinking(self) -> bool {
        self.flags & Self::SIGNED_THINKING != 0
    }

    /// Return whether the reply contained at least one Google thought block.
    ///
    /// This is intake metadata, not a statement that every part of the reply
    /// was a thought. A mixed thought-plus-answer response keeps its visible
    /// answer because the transport routes only thought-marked content into
    /// reasoning.
    #[must_use]
    pub fn google_thought(self) -> bool {
        self.flags & Self::GOOGLE_THOUGHT != 0
    }

    /// Return whether a structured refusal replaced the raw content.
    #[must_use]
    pub fn refusal_replaces_content(self) -> bool {
        self.flags & Self::REFUSAL_REPLACES_CONTENT != 0
    }

    /// Return whether this reply must never be promoted from reasoning to answer.
    ///
    /// Signed thinking is model-authored summary material whose signature is
    /// intentionally not replayable as plain text. A Google thought is similarly
    /// a thought, even on a route that normally accepts reasoning-only answers.
    #[must_use]
    pub fn reasoning_promotion_veto(self) -> bool {
        self.flags & (Self::SIGNED_THINKING | Self::GOOGLE_THOUGHT) != 0
    }

    /// Return whether reasoning may become the visible answer on this route.
    #[must_use]
    pub fn reasoning_promotion_allowed(self, answer_in_reasoning: bool) -> bool {
        answer_in_reasoning && !self.reasoning_promotion_veto()
    }

    /// Record that raw content carried a typed reasoning block.
    pub(crate) fn record_typed_reasoning(&mut self, present: bool) {
        if present {
            self.flags |= Self::TYPED_REASONING;
        }
    }

    /// Record that a separate reasoning field was present.
    pub(crate) fn record_separate_reasoning(&mut self, present: bool) {
        if present {
            self.flags |= Self::SEPARATE_REASONING;
        }
    }

    /// Record that raw content carried a signed thinking block.
    pub(crate) fn record_signed_thinking(&mut self, present: bool) {
        if present {
            self.flags |= Self::SIGNED_THINKING;
        }
    }

    /// Record that the reply contained a Google-marked thought block.
    pub(crate) fn record_google_thought(&mut self) {
        self.flags |= Self::GOOGLE_THOUGHT;
    }

    /// Record that a structured refusal replaced the raw content.
    pub(crate) fn record_refusal_replaces_content(&mut self) {
        self.flags |= Self::REFUSAL_REPLACES_CONTENT;
    }

    /// Record every typed-reasoning flag present in a raw content payload.
    pub(crate) fn record_content_blocks(&mut self, content: &Value) {
        let flags = crate::reasoning::content_block_flags(content);
        self.record_typed_reasoning(flags.typed_reasoning);
        self.record_signed_thinking(flags.signed_thinking);
    }

    /// Mark this completion as carrying typed reasoning.
    #[must_use]
    pub fn with_typed_reasoning(mut self, present: bool) -> Self {
        self.record_typed_reasoning(present);
        self
    }

    /// Mark this completion as carrying a separate reasoning field.
    #[must_use]
    pub fn with_separate_reasoning(mut self, present: bool) -> Self {
        self.record_separate_reasoning(present);
        self
    }

    /// Mark this completion as carrying signed thinking.
    #[must_use]
    pub fn with_signed_thinking(mut self, present: bool) -> Self {
        self.record_signed_thinking(present);
        self
    }

    /// Mark this completion as containing a Google thought block.
    #[must_use]
    pub fn with_google_thought(mut self) -> Self {
        self.record_google_thought();
        self
    }

    /// Mark this completion as one whose content a refusal replaced.
    #[must_use]
    pub fn with_refusal_replaces_content(mut self) -> Self {
        self.record_refusal_replaces_content();
        self
    }
}

/// A provider completion plus the non-serialized intake facts for its reply.
#[derive(Debug, Clone, PartialEq)]
pub struct ProviderCompletion {
    /// Normalized response returned to existing callers.
    pub response: ChatResponse,
    /// Internal reasoning/refusal facts retained through replay.
    pub metadata: CompletionMetadata,
}

impl ProviderCompletion {
    /// Pair a response with empty metadata.
    #[must_use]
    pub fn new(response: ChatResponse) -> Self {
        Self {
            response,
            metadata: CompletionMetadata::default(),
        }
    }

    /// Pair a response with its intake metadata.
    #[must_use]
    pub fn with_metadata(response: ChatResponse, metadata: CompletionMetadata) -> Self {
        Self { response, metadata }
    }

    /// Consume the wrapper and return the normalized response.
    #[must_use]
    pub fn into_response(self) -> ChatResponse {
        self.response
    }
}

/// Return whether a provider finish reason is a normal clean stop.
///
/// OpenAI-compatible providers report `stop`; Anthropic reports `end_turn`.
/// Both mean the model finished normally, so policy code must accept either
/// spelling after trimming case and surrounding whitespace.
#[must_use]
pub fn is_normal_stop_finish(reason: &str) -> bool {
    matches!(
        reason.trim().to_ascii_lowercase().as_str(),
        "stop" | "end_turn"
    )
}

/// Return the reasoning-only answer a trusted route may promote, if any.
///
/// This is the final answer gate: a clean stop with no visible content, no tool
/// calls, and no promotion veto may use readable reasoning when the route
/// explicitly declares `answer_in_reasoning`. Signed thinking and Google-marked
/// thoughts never pass, even on a trusted route.
#[must_use]
pub fn promoted_reasoning_answer<'a>(
    message: &'a Message,
    metadata: &CompletionMetadata,
    finish_reason: &str,
    answer_in_reasoning: bool,
) -> Option<&'a str> {
    if message.role != hermes_core::Role::Assistant
        || !is_normal_stop_finish(finish_reason)
        || !message.images.is_empty()
        || !message.videos.is_empty()
        || !message.tool_calls.is_empty()
        || !message.content.trim().is_empty()
        || !metadata.reasoning_promotion_allowed(answer_in_reasoning)
    {
        return None;
    }
    message
        .reasoning
        .as_deref()
        .filter(|reasoning| !reasoning.trim().is_empty())
}

/// An incremental event emitted while a completion is streaming.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamChunk {
    /// An incremental assistant text fragment.
    TextDelta(String),
    /// An incremental model reasoning fragment.
    ReasoningDelta(String),
    /// A partial tool call assembled by index across successive chunks.
    ToolCallDelta {
        /// Zero-based tool-call position within the assistant turn.
        index: usize,
        /// Provider-assigned call identifier, usually present on the first delta.
        id: Option<String>,
        /// Tool name, usually present on the first delta.
        name: Option<String>,
        /// Incremental JSON argument fragment.
        arguments_delta: String,
    },
    /// Token accounting reported by the provider.
    Usage(TokenUsage),
    /// Terminal stream event carrying the provider stop reason.
    Done {
        /// Provider-specific stop reason.
        finish_reason: String,
    },
}

/// Channel used by providers to emit incremental completion events.
pub type ChunkSender = tokio::sync::mpsc::Sender<StreamChunk>;

/// Common asynchronous interface implemented by all LLM backends.
#[async_trait::async_trait]
pub trait LlmProvider: Send + Sync {
    /// Returns the stable provider identifier.
    fn name(&self) -> &str;

    /// Executes a completion and optionally emits incremental stream chunks.
    async fn complete(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
    ) -> hermes_core::HermesResult<ChatResponse>;

    /// Execute a completion while checking `cancel` before any credential retry.
    ///
    /// Providers without internal retry hooks retain their normal behavior;
    /// the agent also wraps this future in its outer cancellation boundary.
    async fn complete_with_cancellation(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
        _cancel: tokio::sync::watch::Receiver<bool>,
    ) -> hermes_core::HermesResult<ChatResponse> {
        self.complete(req, stream_tx).await
    }

    /// Execute an uncancelled completion with intake metadata.
    ///
    /// Providers that decode typed reasoning override this hook. Providers
    /// without such blocks keep the default, which wraps [`Self::complete`].
    async fn complete_metadata(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
    ) -> hermes_core::HermesResult<ProviderCompletion> {
        self.complete(req, stream_tx)
            .await
            .map(ProviderCompletion::new)
    }

    /// Execute a completion while retaining non-serialized intake metadata.
    ///
    /// Providers that decode typed reasoning override this hook. Providers
    /// without such blocks keep the default, which wraps
    /// [`Self::complete_with_cancellation`].
    async fn complete_with_cancellation_metadata(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
        cancel: tokio::sync::watch::Receiver<bool>,
    ) -> hermes_core::HermesResult<ProviderCompletion> {
        self.complete_with_cancellation(req, stream_tx, cancel)
            .await
            .map(ProviderCompletion::new)
    }
}

/// Deterministic in-memory provider useful for tests and local smoke checks.
#[derive(Debug)]
pub struct MockProvider {
    /// Queued responses and requests observed by this mock.
    state: Mutex<MockState>,
}

/// Mutable state protected by the mock provider's lock.
#[derive(Debug, Default)]
struct MockState {
    /// Responses returned in FIFO order.
    responses: VecDeque<ChatResponse>,
    /// Requests captured in completion order.
    recorded_requests: Vec<ChatRequest>,
}

impl MockProvider {
    /// Creates a mock that returns `responses` in FIFO order.
    pub fn new(responses: Vec<ChatResponse>) -> Self {
        Self {
            state: Mutex::new(MockState {
                responses: VecDeque::from(responses),
                recorded_requests: Vec::new(),
            }),
        }
    }

    /// Returns clones of every request observed so far, in completion order.
    pub fn recorded_requests(&self) -> Vec<ChatRequest> {
        self.state().recorded_requests.clone()
    }

    /// Locks the mock state, recovering the data if a test thread panicked while holding it.
    fn state(&self) -> MutexGuard<'_, MockState> {
        match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

#[async_trait::async_trait]
impl LlmProvider for MockProvider {
    #[allow(clippy::unnecessary_literal_bound)]
    fn name(&self) -> &str {
        "mock"
    }

    async fn complete(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
    ) -> hermes_core::HermesResult<ChatResponse> {
        let timing = crate::diagnostics::ApiAttemptTiming::new("mock", &req.model, req.stream);
        let response = {
            let mut state = self.state();
            state.recorded_requests.push(req.clone());
            state.responses.pop_front().ok_or_else(|| {
                ProviderError::InvalidResponse(
                    "mock provider has no queued response remaining".to_owned(),
                )
            })?
        };
        timing.headers();
        timing.first_chunk();
        timing.response_output(&response);
        timing.record_refusal_if_present();
        drop(timing);

        if let Some(tx) = stream_tx {
            tx.send(StreamChunk::TextDelta(response.message.content.clone()))
                .await
                .map_err(|_| ProviderError::Http("stream receiver disconnected".to_owned()))?;
            tx.send(StreamChunk::Done {
                finish_reason: response.finish_reason.clone(),
            })
            .await
            .map_err(|_| ProviderError::Http("stream receiver disconnected".to_owned()))?;
        }

        Ok(response)
    }
}

#[cfg(test)]
mod tests {
    use super::normalized_reasoning_effort;

    #[test]
    fn normalized_reasoning_effort_enforces_allowlist() {
        for (raw, expected) in [
            ("none", "none"),
            (" Minimal ", "minimal"),
            ("LOW", "low"),
            ("\tmedium\n", "medium"),
            ("HiGh", "high"),
            (" xhigh ", "xhigh"),
        ] {
            assert_eq!(
                normalized_reasoning_effort(Some(raw)),
                Some(expected.to_owned())
            );
        }
        for invalid in ["", "   ", "héllo", "max", "turbo", "auto"] {
            assert_eq!(normalized_reasoning_effort(Some(invalid)), None);
        }
        assert_eq!(normalized_reasoning_effort(None), None);
    }
}
