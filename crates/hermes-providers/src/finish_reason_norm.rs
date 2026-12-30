//! Provider finish-reason normalization and terminal-stream recovery.
//!
//! Z.AI's safety, context-window, and network endings must not be mistaken for
//! successfully completed answers. Explicit provider failures and safety stops
//! also take precedence over truncated tool-call arguments.

#![forbid(unsafe_code)]

/// Canonical outcome of a provider finish reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReasonClass {
    /// A normal text completion.
    Stop,
    /// A completed request to execute tools.
    ToolCalls,
    /// The provider's safety system refused the answer.
    Refusal,
    /// Generation stopped at an output or context limit.
    Length,
    /// The provider reported that generation failed.
    ProviderError,
    /// An unrecognized provider-specific ending.
    Other,
}

/// Recovery required for one terminal stream state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamRecovery {
    /// Accept the completed answer or tool call.
    Accept,
    /// Surface refusal handling immediately.
    Refuse,
    /// Retry with a larger output budget.
    RetryWithLargerOutput,
    /// Retry or fail over to the configured fallback provider.
    FallbackProvider,
}

/// Fold a wire finish reason into its lowercase OpenAI-compatible spelling.
#[must_use]
pub fn normalize_finish_reason(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "end" => "stop".to_owned(),
        "max_tokens" | "model_context_window_exceeded" => "length".to_owned(),
        "function_call" => "tool_calls".to_owned(),
        "sensitive" => "content_filter".to_owned(),
        normalized => normalized.to_owned(),
    }
}

/// Finish reasons that say the provider aborted or failed the reply mid-generation.
///
/// DeepSeek's `insufficient_system_resource` and `aborted`, the hyphenated
/// `network-error` spelling, and Z.AI's `network_error` all mean the reply is
/// partial: it is retried like a transport error, never kept as the answer, and
/// no tool call from it runs even when its arguments are whole.
pub const PROVIDER_ERROR_FINISH_REASONS: [&str; 6] = [
    "error",
    "error_finish",
    "network_error",
    "network-error",
    "insufficient_system_resource",
    "aborted",
];

/// Whether a wire finish reason says the provider aborted or failed the reply.
#[must_use]
pub fn is_provider_error_finish_reason(raw: &str) -> bool {
    PROVIDER_ERROR_FINISH_REASONS.contains(&normalize_finish_reason(raw).as_str())
}

/// The summary text a provider reply may contribute: empty when the provider
/// aborted the reply, so an aborted summary never replaces conversation history.
#[must_use]
pub fn summary_text<'a>(finish_reason: &str, content: &'a str) -> &'a str {
    if is_provider_error_finish_reason(finish_reason) {
        ""
    } else {
        content
    }
}

/// Classify a wire finish reason without accepting an unknown reason as stop.
#[must_use]
pub fn classify_finish_reason(raw: &str) -> FinishReasonClass {
    let normalized = normalize_finish_reason(raw);
    if PROVIDER_ERROR_FINISH_REASONS.contains(&normalized.as_str()) {
        return FinishReasonClass::ProviderError;
    }
    match normalized.as_str() {
        "stop" => FinishReasonClass::Stop,
        "tool_calls" => FinishReasonClass::ToolCalls,
        "content_filter" => FinishReasonClass::Refusal,
        "length" => FinishReasonClass::Length,
        _ => FinishReasonClass::Other,
    }
}

/// Whether a non-streaming response may be accepted as a completed answer.
/// Provider-declared failures fail response validation and reach retry/fallback.
#[must_use]
pub fn response_is_valid(raw: &str, has_choices: bool) -> bool {
    has_choices && classify_finish_reason(raw) != FinishReasonClass::ProviderError
}

/// Choose the effective terminal reason, retaining safety and provider failures
/// even when their final chunk leaves tool arguments syntactically incomplete.
#[must_use]
pub fn effective_stream_finish(raw: Option<&str>, truncated_tool_args: bool) -> String {
    let reason = raw.map_or_else(|| "stop".to_owned(), normalize_finish_reason);
    let explicit = classify_finish_reason(&reason);
    if truncated_tool_args
        && !matches!(
            explicit,
            FinishReasonClass::Refusal | FinishReasonClass::ProviderError
        )
    {
        "length".to_owned()
    } else {
        reason
    }
}

/// Decide terminal recovery for a stream and its possibly truncated tool call.
#[must_use]
pub fn stream_recovery(raw: Option<&str>, truncated_tool_args: bool) -> StreamRecovery {
    match classify_finish_reason(&effective_stream_finish(raw, truncated_tool_args)) {
        FinishReasonClass::Refusal => StreamRecovery::Refuse,
        FinishReasonClass::Length => StreamRecovery::RetryWithLargerOutput,
        FinishReasonClass::ProviderError => StreamRecovery::FallbackProvider,
        FinishReasonClass::Stop | FinishReasonClass::ToolCalls | FinishReasonClass::Other => {
            StreamRecovery::Accept
        }
    }
}

/// Produce a retryable provider-stream error even when the stream supplied no
/// error frame or body. Ordinary terminal reasons produce no error.
#[must_use]
pub fn provider_stream_error(text: &str, raw: &str) -> Option<String> {
    if classify_finish_reason(raw) != FinishReasonClass::ProviderError {
        return None;
    }
    let reason = normalize_finish_reason(raw);
    Some(if text.trim().is_empty() {
        format!("stream ended with finish_reason={reason}")
    } else {
        text.to_owned()
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn z_ai_aliases_are_not_finished_answers() {
        assert_eq!(normalize_finish_reason("Sensitive"), "content_filter");
        assert_eq!(
            normalize_finish_reason("MODEL_CONTEXT_WINDOW_EXCEEDED"),
            "length"
        );
        assert_eq!(normalize_finish_reason("function_call"), "tool_calls");
        assert!(!response_is_valid("network_error", true));
        assert!(!response_is_valid("error_finish", true));
        assert!(response_is_valid("sensitive", true));
        assert!(!response_is_valid("stop", false));
    }

    #[test]
    fn safety_beats_truncated_tool_arguments() {
        assert_eq!(
            effective_stream_finish(Some("sensitive"), true),
            "content_filter"
        );
        assert_eq!(
            stream_recovery(Some("sensitive"), true),
            StreamRecovery::Refuse
        );
        assert_eq!(
            stream_recovery(Some("stop"), true),
            StreamRecovery::RetryWithLargerOutput
        );
        assert_eq!(effective_stream_finish(Some("max_tokens"), false), "length");
    }

    #[test]
    fn broken_tool_call_reaches_fallback_instead_of_output_cap_retry() {
        for reason in ["network_error", "error", "error_finish"] {
            assert_eq!(
                effective_stream_finish(Some(reason), true),
                reason,
                "provider failure was relabelled"
            );
            assert_eq!(
                stream_recovery(Some(reason), true),
                StreamRecovery::FallbackProvider
            );
        }
    }

    #[test]
    fn an_error_reason_alone_still_raises_and_real_error_text_survives() {
        assert_eq!(
            provider_stream_error("", "network_error").as_deref(),
            Some("stream ended with finish_reason=network_error")
        );
        assert_eq!(
            provider_stream_error("upstream overloaded", "error").as_deref(),
            Some("upstream overloaded")
        );
        assert_eq!(provider_stream_error("partial answer", "stop"), None);
    }

    #[test]
    fn aborted_and_resource_finish_reasons_are_provider_errors() {
        for reason in [
            "aborted",
            "insufficient_system_resource",
            "network-error",
            "network_error",
            "error",
            "error_finish",
        ] {
            assert!(
                is_provider_error_finish_reason(reason),
                "{reason} was not recognized"
            );
            assert_eq!(
                classify_finish_reason(reason),
                FinishReasonClass::ProviderError,
                "{reason}"
            );
            assert!(!response_is_valid(reason, true), "{reason}");
            assert_eq!(
                stream_recovery(Some(reason), true),
                StreamRecovery::FallbackProvider,
                "{reason}"
            );
            assert_eq!(summary_text(reason, "partial answer"), "", "{reason}");
        }
        assert_eq!(summary_text("stop", "done"), "done");
        assert!(!is_provider_error_finish_reason("length"));
        assert!(!is_provider_error_finish_reason("content_filter"));
        assert!(!is_provider_error_finish_reason("tool_calls"));
    }
}
