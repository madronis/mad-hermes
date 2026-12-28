//! Provider-neutral request, response, streaming, and mock types.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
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
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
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
    /// Optional reasoning effort (`none`, `minimal`, `low`, `medium`, `high`,
    /// `xhigh`, `ultra`, or `persistent`).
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
    /// Optional structured-output response format (for example an OpenAI
    /// `json_schema` object) forwarded by compatible request builders.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<Value>,
    /// Provider-specific request overrides. An `extra_body.response_format`
    /// takes precedence over the top-level structured-output format.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_body: BTreeMap<String, Value>,
    /// In-process auxiliary request metadata such as the owning session and
    /// lineage-root attribution tags. Never serialized onto provider bodies.
    #[serde(skip)]
    pub auxiliary_metadata: Option<Value>,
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
        "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "ultra" | "persistent"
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

/// Whether a provider usage report carries metered token counts.
///
/// An empty usage object (`{}`) or an all-zero snapshot carries no counts and
/// must never replace a previously observed report. Explicit zeros inside a
/// report that names other buckets still count as metered.
#[must_use]
pub fn has_stream_usage_counts(usage: &TokenUsage) -> bool {
    usage.input_tokens != 0
        || usage.output_tokens != 0
        || usage.cache_read_tokens != 0
        || usage.cache_write_tokens != 0
        || usage.reasoning_tokens != 0
}

/// The latest cumulative usage report observed on one streaming attempt.
///
/// Stream usage trailers are cumulative snapshots, not deltas: a repeated or
/// later report REPLACES the held value and is never added to it. Holding the
/// report as soon as it is parsed is what keeps an interrupted, stalled, or
/// partially-read stream billable instead of dropping tokens the provider
/// already reported.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamUsageReceipt {
    held: Option<TokenUsage>,
}

impl StreamUsageReceipt {
    /// Construct an empty receipt.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a cumulative usage report.
    ///
    /// Returns `true` when a metered report is now held. An unmetered report
    /// is ignored so it can never erase a real one.
    pub fn observe(&mut self, usage: TokenUsage) -> bool {
        if !has_stream_usage_counts(&usage) {
            return self.held.is_some();
        }
        self.held = Some(usage);
        true
    }

    /// Return the held report without consuming it.
    #[must_use]
    pub fn held(&self) -> Option<TokenUsage> {
        self.held
    }

    /// Take the held report, leaving the receipt empty.
    pub fn take(&mut self) -> Option<TokenUsage> {
        self.held.take()
    }

    /// Return whether a metered report is held.
    #[must_use]
    pub fn is_held(&self) -> bool {
        self.held.is_some()
    }

    /// Forget the held report without booking it.
    pub fn clear(&mut self) {
        self.held = None;
    }
}

/// Maximum number of attempts whose receipts one request keeps at a time.
pub const MAX_STREAM_USAGE_ATTEMPTS: usize = 128;

/// Maximum number of booked attempt identifiers remembered for de-duplication.
///
/// Booking an attempt removes its receipt from the bounded held set, so this
/// history is the only long-lived growth. Capping it at eight times the held
/// capacity keeps memory bounded without ever saturating the held set.
const MAX_BOOKED_STREAM_USAGE_HISTORY: usize = MAX_STREAM_USAGE_ATTEMPTS * 8;

/// Bounded, thread-safe ledger of stream usage receipts booked exactly once.
///
/// A worker holds the latest cumulative report of an attempt as soon as it is
/// parsed; the owner thread books every held attempt once at request end. A
/// receipt recorded after the ledger closed is dropped rather than mutating a
/// later request's totals.
#[derive(Debug)]
pub struct StreamUsageLedger {
    inner: Mutex<StreamUsageLedgerInner>,
}

#[derive(Debug, Default)]
struct StreamUsageLedgerInner {
    held: BTreeMap<u64, TokenUsage>,
    booked: BTreeSet<u64>,
    booked_order: VecDeque<u64>,
    booked_total: TokenUsage,
    closed: bool,
}

impl Default for StreamUsageLedger {
    fn default() -> Self {
        Self {
            inner: Mutex::new(StreamUsageLedgerInner::default()),
        }
    }
}

impl StreamUsageLedger {
    /// Construct an open, empty ledger.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Hold (or replace) the latest cumulative report for `attempt`.
    ///
    /// Returns `false` when the report is unmetered, the attempt was already
    /// booked, the ledger is closed, or the bounded attempt set is full. An
    /// already-booked attempt is rejected, so its usage can never be booked
    /// twice.
    pub fn hold(&self, attempt: u64, usage: TokenUsage) -> bool {
        if !has_stream_usage_counts(&usage) {
            return false;
        }
        let mut inner = self.lock();
        if inner.closed {
            return false;
        }
        if inner.booked.contains(&attempt) {
            return false;
        }
        if !inner.held.contains_key(&attempt) && inner.held.len() >= MAX_STREAM_USAGE_ATTEMPTS {
            return false;
        }
        inner.held.insert(attempt, usage);
        true
    }

    /// Book every held, not-yet-booked receipt exactly once.
    ///
    /// Returns the amount booked by this call. Repeated calls are idempotent:
    /// an attempt is never booked twice. Booking drains the held set, so the
    /// bounded attempt capacity is free again for the next attempts.
    pub fn book(&self) -> TokenUsage {
        let mut inner = self.lock();
        let held = std::mem::take(&mut inner.held);
        let mut delta = TokenUsage::default();
        for (attempt, usage) in held {
            if inner.booked.insert(attempt) {
                inner.booked_order.push_back(attempt);
                delta.add_assign(usage);
            }
            while inner.booked_order.len() > MAX_BOOKED_STREAM_USAGE_HISTORY {
                let Some(oldest) = inner.booked_order.pop_front() else {
                    break;
                };
                inner.booked.remove(&oldest);
            }
        }
        inner.booked_total.add_assign(delta);
        delta
    }

    /// Forget one held receipt because its response books the usage itself.
    pub fn release(&self, attempt: u64) -> Option<TokenUsage> {
        self.lock().held.remove(&attempt)
    }

    /// Stop accepting receipts; a late abandoned worker can no longer add one.
    pub fn close(&self) {
        self.lock().closed = true;
    }

    /// Return whether any held attempt has not been booked yet.
    #[must_use]
    pub fn has_held(&self) -> bool {
        !self.lock().held.is_empty()
    }

    /// Return the cumulative usage booked by this ledger.
    #[must_use]
    pub fn booked_total(&self) -> TokenUsage {
        self.lock().booked_total
    }

    fn lock(&self) -> MutexGuard<'_, StreamUsageLedgerInner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }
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

    /// Whether this provider reports the model of every request it issues that
    /// the route rejects as not served.
    ///
    /// A fallback chain issues requests on models the caller never named, so it
    /// reports each refused model itself. Any other provider asks for
    /// `req.model` alone, and the caller attributes a missing-model failure to
    /// that model.
    fn reports_rejected_models(&self) -> bool {
        false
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
            if let Some(response) = state.responses.pop_front() {
                response
            } else {
                let error = ProviderError::InvalidResponse(
                    "mock provider has no queued response remaining".to_owned(),
                );
                timing.failure(&error);
                return Err(error.into());
            }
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
    use super::{
        MAX_BOOKED_STREAM_USAGE_HISTORY, MAX_STREAM_USAGE_ATTEMPTS, StreamUsageLedger,
        StreamUsageReceipt, has_stream_usage_counts, normalized_reasoning_effort,
    };
    use hermes_core::TokenUsage;

    #[test]
    fn normalized_reasoning_effort_enforces_allowlist() {
        for (raw, expected) in [
            ("none", "none"),
            (" Minimal ", "minimal"),
            ("LOW", "low"),
            ("\tmedium\n", "medium"),
            ("HiGh", "high"),
            (" xhigh ", "xhigh"),
            (" Ultra ", "ultra"),
            ("PERSISTENT", "persistent"),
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

    fn usage(input_tokens: u64, output_tokens: u64) -> TokenUsage {
        TokenUsage {
            input_tokens,
            output_tokens,
            ..TokenUsage::default()
        }
    }

    #[test]
    fn usage_counts_require_a_metered_bucket() {
        assert!(!has_stream_usage_counts(&TokenUsage::default()));
        assert!(has_stream_usage_counts(&usage(1, 0)));
        assert!(has_stream_usage_counts(&usage(0, 1)));
        assert!(has_stream_usage_counts(&TokenUsage {
            cache_read_tokens: 4,
            ..TokenUsage::default()
        }));
    }

    #[test]
    fn stream_usage_receipt_replaces_cumulative_reports() {
        let mut receipt = StreamUsageReceipt::new();
        assert!(!receipt.is_held());
        assert!(receipt.observe(usage(11, 0)));
        assert_eq!(receipt.held(), Some(usage(11, 0)));
        // A later cumulative report replaces, never adds.
        assert!(receipt.observe(usage(11, 7)));
        assert_eq!(receipt.held(), Some(usage(11, 7)));
        // An unmetered report never erases a real one.
        assert!(receipt.observe(TokenUsage::default()));
        assert_eq!(receipt.held(), Some(usage(11, 7)));
        assert_eq!(receipt.take(), Some(usage(11, 7)));
        assert!(!receipt.is_held());
        assert!(!receipt.observe(TokenUsage::default()));
        assert!(!receipt.is_held());
        assert!(receipt.observe(usage(1, 1)));
        receipt.clear();
        assert!(!receipt.is_held());
    }

    #[test]
    fn stream_usage_ledger_books_each_attempt_once() {
        let ledger = StreamUsageLedger::new();
        assert!(!ledger.hold(1, TokenUsage::default()));
        assert!(!ledger.has_held());
        assert!(ledger.hold(1, usage(3, 4)));
        assert!(ledger.hold(2, usage(5, 6)));
        assert!(ledger.has_held());

        let first = ledger.book();
        assert_eq!(first, usage(8, 10));
        assert_eq!(ledger.booked_total(), usage(8, 10));
        // An already-booked attempt cannot be re-held, and booking again is a
        // no-op.
        assert!(!ledger.hold(1, usage(99, 99)));
        assert_eq!(ledger.book(), TokenUsage::default());
        // An unbooked attempt can replace its own receipt before booking.
        assert!(ledger.hold(3, usage(10, 10)));
        assert!(ledger.hold(3, usage(30, 40)));
        assert_eq!(ledger.book(), usage(30, 40));
        assert_eq!(ledger.booked_total(), usage(38, 50));
        assert!(!ledger.has_held());
    }

    #[test]
    fn stream_usage_ledger_releases_and_closes() {
        let ledger = StreamUsageLedger::new();
        assert!(ledger.hold(7, usage(1, 2)));
        // A returned response books its usage itself, so the receipt is released.
        assert_eq!(ledger.release(7), Some(usage(1, 2)));
        assert!(ledger.hold(8, usage(3, 4)));
        ledger.close();
        // A late abandoned worker can no longer add a receipt.
        assert!(!ledger.hold(9, usage(5, 6)));
        assert_eq!(ledger.book(), usage(3, 4));
        assert_eq!(ledger.booked_total(), usage(3, 4));
    }

    #[test]
    fn stream_usage_ledger_is_bounded() {
        let ledger = StreamUsageLedger::new();
        for attempt in 0..MAX_STREAM_USAGE_ATTEMPTS as u64 {
            assert!(ledger.hold(attempt, usage(1, 0)), "{attempt}");
        }
        assert!(!ledger.hold(u64::MAX, usage(1, 0)));
        const {
            assert!(MAX_STREAM_USAGE_ATTEMPTS <= 1024);
        }
    }

    #[test]
    fn stream_usage_ledger_does_not_saturate_past_cap_after_booking() {
        let ledger = StreamUsageLedger::new();
        let attempts = MAX_STREAM_USAGE_ATTEMPTS + 72;
        assert_eq!(attempts, 200);
        for attempt in 0..attempts as u64 {
            // Booking each attempt frees its slot, so every later hold succeeds.
            assert!(ledger.hold(attempt, usage(1, 2)), "hold {attempt}");
            assert_eq!(ledger.book(), usage(1, 2), "book {attempt}");
            assert!(!ledger.has_held(), "attempt {attempt} stayed held");
        }
        assert_eq!(ledger.booked_total(), usage(200, 400));
    }

    #[test]
    fn stream_usage_ledger_bounds_booked_history() {
        let ledger = StreamUsageLedger::new();
        let attempts = MAX_BOOKED_STREAM_USAGE_HISTORY + 10;
        for attempt in 0..attempts as u64 {
            assert!(ledger.hold(attempt, usage(1, 0)), "hold {attempt}");
            assert_eq!(ledger.book(), usage(1, 0), "book {attempt}");
        }
        assert_eq!(ledger.booked_total(), usage(attempts as u64, 0));
        let inner = ledger.lock();
        assert_eq!(inner.booked_order.len(), MAX_BOOKED_STREAM_USAGE_HISTORY);
        assert!(!inner.booked.contains(&0));
        assert!(inner.booked.contains(&((attempts - 1) as u64)));
    }
}
