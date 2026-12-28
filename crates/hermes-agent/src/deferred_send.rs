//! Final send gating for turns admitted beside a live fenced compression.

use std::fmt;
use std::future::Future;
use std::sync::Arc;

use hermes_core::{HermesError, Message, SessionId};
use hermes_providers::types::{ChatRequest, ToolDefinition};

use crate::compressor::{IMAGE_CONTEXT_TOKEN_ESTIMATE, estimate_json_chars, transcript_tokens};

/// Provider route whose output reservation was known at admission.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct DeferredRoute {
    /// Provider identifier.
    pub provider: String,
    /// Optional endpoint override.
    pub base_url: Option<String>,
    /// Provider-specific model identifier.
    pub model: String,
}

impl fmt::Debug for DeferredRoute {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DeferredRoute")
            .field("provider", &self.provider)
            .field("base_url", &self.base_url.as_ref().map(|_| "<redacted>"))
            .field("model", &self.model)
            .finish()
    }
}

impl DeferredRoute {
    /// Build a route identity without endpoint credentials.
    #[must_use]
    pub fn new(
        provider: impl Into<String>,
        base_url: Option<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            provider: provider.into(),
            base_url,
            model: model.into(),
        }
    }
}

/// One turn's binding to the exact background compression that admitted it.
#[derive(Clone)]
pub struct DeferredCompression {
    session_id: SessionId,
    holder: String,
    route: DeferredRoute,
    active: Arc<dyn Fn() -> bool + Send + Sync>,
}

impl DeferredCompression {
    /// Bind a session and route to a caller-owned liveness probe.
    #[must_use]
    pub fn new(
        session_id: SessionId,
        holder: impl Into<String>,
        route: DeferredRoute,
        active: impl Fn() -> bool + Send + Sync + 'static,
    ) -> Self {
        Self {
            session_id,
            holder: holder.into(),
            route,
            active: Arc::new(active),
        }
    }

    /// The compression holder this marker names.
    #[must_use]
    pub fn holder(&self) -> &str {
        &self.holder
    }

    /// The route this marker may admit.
    #[must_use]
    pub fn route(&self) -> &DeferredRoute {
        &self.route
    }

    /// Whether the exact worker, fence, and holder attestation remain live.
    #[must_use]
    pub fn is_active(&self) -> bool {
        (self.active)()
    }

    fn matches_session(&self, session_id: &SessionId) -> bool {
        self.session_id == *session_id
    }
}

impl fmt::Debug for DeferredCompression {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DeferredCompression")
            .field("session_id", &self.session_id)
            .field("holder", &self.holder)
            .field("route", &self.route)
            .field("active", &self.is_active())
            .finish()
    }
}

tokio::task_local! {
    static CURRENT_DEFERRED_COMPRESSION: DeferredCompression;
}

/// Run one turn with its optional deferral marker scoped to this task.
pub async fn scope_deferred_compression<F>(
    marker: Option<DeferredCompression>,
    future: F,
) -> F::Output
where
    F: Future,
{
    match marker {
        Some(marker) => CURRENT_DEFERRED_COMPRESSION.scope(marker, future).await,
        None => future.await,
    }
}

/// Whether the final request must be withheld.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeferredSendDecision {
    /// Send the built request.
    Send,
    /// End without sending; fresh admission must reload and recheck.
    Defer,
}

impl DeferredSendDecision {
    /// Whether this decision withholds the request.
    #[must_use]
    pub fn is_deferred(self) -> bool {
        matches!(self, Self::Defer)
    }
}

const REQUEST_DEFERRED_MESSAGE: &str =
    "turn deferred while its live fenced compression is still running";
// Normalized content estimates omit provider-specific message and tool framing.
const REQUEST_CONTEXT_OVERHEAD_TOKENS: usize = 128;

/// The typed-in-spirit internal error used to carry an unsent deferral.
#[must_use]
pub fn request_deferred_error() -> HermesError {
    HermesError::Conflict(REQUEST_DEFERRED_MESSAGE.to_owned())
}

/// Whether an error is the internal unsent-deferral signal.
#[must_use]
pub fn is_request_deferred_error(error: &HermesError) -> bool {
    matches!(error, HermesError::Conflict(message) if message == REQUEST_DEFERRED_MESSAGE)
}

/// Decide using the task-local marker and the exact request about to be sent.
#[must_use]
pub fn deferred_send_decision(
    session_id: &SessionId,
    request: &ChatRequest,
    route: &DeferredRoute,
    context_window: usize,
    pressure_tokens: usize,
    output_reserve: Option<usize>,
) -> DeferredSendDecision {
    let marker = CURRENT_DEFERRED_COMPRESSION.try_with(Clone::clone).ok();
    deferred_send_decision_with(
        marker.as_ref(),
        session_id,
        request,
        route,
        context_window,
        pressure_tokens,
        output_reserve,
    )
}

/// Decide using an explicit marker and the exact request about to be sent.
#[must_use]
pub fn deferred_send_decision_with(
    marker: Option<&DeferredCompression>,
    session_id: &SessionId,
    request: &ChatRequest,
    route: &DeferredRoute,
    context_window: usize,
    pressure_tokens: usize,
    output_reserve: Option<usize>,
) -> DeferredSendDecision {
    let Some(marker) = marker.filter(|marker| marker.matches_session(session_id)) else {
        return DeferredSendDecision::Send;
    };
    if !marker.is_active() {
        return DeferredSendDecision::Send;
    }
    if marker.route() != route
        || !deferred_request_fits(request, context_window, pressure_tokens, output_reserve)
    {
        return DeferredSendDecision::Defer;
    }
    DeferredSendDecision::Send
}

/// Estimate the input-bearing request body and compare it with the route window.
///
/// `output_reserve` is the effective output cap of the final payload, including
/// a provider or route default the request leaves implicit. `None` falls back
/// to the request's own cap, and an uncapped request reserves nothing.
/// `pressure_tokens` supplies a floor under the wire estimate, which includes a
/// fixed provider-framing allowance.
#[must_use]
pub fn deferred_request_fits(
    request: &ChatRequest,
    context_window: usize,
    pressure_tokens: usize,
    output_reserve: Option<usize>,
) -> bool {
    if context_window == 0 {
        return false;
    }
    let wire = estimate_request_context_tokens(request);
    if wire <= REQUEST_CONTEXT_OVERHEAD_TOKENS {
        return false;
    }
    let request_cap = request
        .max_tokens
        .map(|cap| usize::try_from(cap).unwrap_or(usize::MAX));
    let reserve = output_reserve.or(request_cap).unwrap_or(0);
    pressure_tokens.max(wire).saturating_add(reserve) < context_window
}

/// Estimate the tokens a fully assembled request carries: the message
/// transcript, inline image payloads, tool schemas, and the fixed
/// provider-framing allowance.
///
/// A caller comparing the result with a context window never needs to add
/// framing separately; the estimate is deliberately conservative so an
/// admission decision never underprices the exact request about to be sent.
#[must_use]
pub(crate) fn estimate_assembled_request_tokens(
    messages: &[Message],
    tools: &[ToolDefinition],
) -> usize {
    let mut total = transcript_tokens(messages);
    for message in messages {
        for image in &message.images {
            total = total.saturating_add(
                image
                    .data_base64
                    .len()
                    .div_ceil(4)
                    .saturating_sub(IMAGE_CONTEXT_TOKEN_ESTIMATE),
            );
        }
    }
    for tool in tools {
        total = total
            .saturating_add(tool.name.chars().count().div_ceil(4))
            .saturating_add(tool.description.chars().count().div_ceil(4))
            .saturating_add(estimate_json_chars(&tool.parameters).div_ceil(4));
    }
    total.saturating_add(REQUEST_CONTEXT_OVERHEAD_TOKENS)
}

fn estimate_request_context_tokens(request: &ChatRequest) -> usize {
    estimate_assembled_request_tokens(&request.messages, &request.tools)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use hermes_core::{Message, ToolCall};
    use hermes_providers::types::ToolDefinition;
    use serde_json::json;

    use super::*;

    fn request(text: &str) -> ChatRequest {
        ChatRequest {
            model: "model-a".to_owned(),
            messages: vec![Message::user(text)],
            tools: Vec::new(),
            max_tokens: None,
            temperature: None,
            stream: false,
            reasoning_effort: None,
            thinking_budget: None,
            tool_choice: None,
            service_tier: None,
            response_format: None,
            extra_body: std::collections::BTreeMap::new(),
            auxiliary_metadata: None,
            watched_turn_fast_retry: None,
        }
    }

    fn route() -> DeferredRoute {
        DeferredRoute::new(
            "provider-a",
            Some("https://route.invalid".to_owned()),
            "model-a",
        )
    }

    fn marker(session_id: &SessionId, active: Arc<AtomicBool>) -> DeferredCompression {
        DeferredCompression::new(session_id.clone(), "holder-a", route(), move || {
            active.load(Ordering::Acquire)
        })
    }

    #[test]
    fn final_fit_uses_tools_attachments_pressure_and_the_effective_output_cap() {
        let mut built = request("small request");
        built.tools.push(ToolDefinition {
            name: "declare".to_owned(),
            description: "a bounded declaration".to_owned(),
            parameters: json!({"type": "object", "properties": {"x": {"type": "string"}}}),
        });
        assert!(deferred_request_fits(&built, 1_024, 0, None));
        assert!(deferred_request_fits(&built, 1_024, 32, None));
        assert!(!deferred_request_fits(&built, 1_024, 1_024, None));
        assert!(!deferred_request_fits(&built, 0, 0, None));

        built.max_tokens = Some(900);
        assert!(!deferred_request_fits(&built, 1_024, 0, None));
        built.max_tokens = None;
        assert!(deferred_request_fits(&built, 1_024, 0, None));

        // The route's effective cap wins over the request's implicit one, so a
        // provider default cannot be missed before the send.
        assert!(deferred_request_fits(&built, 2_048, 0, Some(900)));
        assert!(!deferred_request_fits(&built, 1_024, 0, Some(900)));
        assert!(deferred_request_fits(&built, 1_024, 0, Some(0)));

        built.messages[0].tool_calls.push(ToolCall {
            id: "call-a".to_owned(),
            name: "declare".to_owned(),
            arguments: json!({"nested": [{"path": "src/main.rs"}]}),
        });
        let before_attachment = estimate_request_context_tokens(&built);
        built.messages[0].images.push(hermes_core::ImageInput {
            media_type: "image/png".to_owned(),
            data_base64: "A".repeat(400),
            detail: None,
        });
        let after_attachment = estimate_request_context_tokens(&built);
        assert_eq!(
            after_attachment.saturating_sub(before_attachment),
            IMAGE_CONTEXT_TOKEN_ESTIMATE
        );
    }

    #[tokio::test]
    async fn only_a_matching_live_compression_can_defer_the_final_send() {
        let session = SessionId("session-a".to_owned());
        let other = SessionId("session-b".to_owned());
        let active = Arc::new(AtomicBool::new(true));
        let marker = marker(&session, Arc::clone(&active));
        let built = request("small");

        assert_eq!(
            scope_deferred_compression(Some(marker.clone()), async {
                deferred_send_decision(&session, &built, &route(), 1_024, 0, None)
            })
            .await,
            DeferredSendDecision::Send
        );
        assert_eq!(
            deferred_send_decision(&other, &built, &route(), 1_024, 0, None),
            DeferredSendDecision::Send
        );

        let oversized = request(&"x".repeat(2_000));
        assert_eq!(
            scope_deferred_compression(Some(marker.clone()), async {
                deferred_send_decision(&session, &oversized, &route(), 128, 0, None)
            })
            .await,
            DeferredSendDecision::Defer
        );
        assert_eq!(
            scope_deferred_compression(Some(marker.clone()), async {
                let wrong = DeferredRoute::new("provider-b", None, "model-b");
                deferred_send_decision(&session, &built, &wrong, 1_024, 0, None)
            })
            .await,
            DeferredSendDecision::Defer
        );

        active.store(false, Ordering::Release);
        assert_eq!(
            scope_deferred_compression(Some(marker), async {
                deferred_send_decision(&session, &oversized, &route(), 128, 0, None)
            })
            .await,
            DeferredSendDecision::Send
        );
        assert_eq!(
            deferred_send_decision(&session, &oversized, &route(), 128, 0, None),
            DeferredSendDecision::Send
        );
    }

    #[test]
    fn deferral_error_has_a_stable_private_identity() {
        let error = request_deferred_error();
        assert!(is_request_deferred_error(&error));
        assert!(!is_request_deferred_error(&HermesError::Conflict(
            "another conflict".to_owned()
        )));
        assert!(!error.to_string().contains('/'));
    }
}
