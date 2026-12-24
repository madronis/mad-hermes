//! Origin-aware classification for errors escaping one outer turn-loop iteration.
#![forbid(unsafe_code)]

use hermes_core::HermesError;
use hermes_providers::diagnostics::{ProviderFailureClass, ProviderTurnTracker, names_http_status};

/// Local processing phases whose failures are deterministic bugs, never API retry candidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LocalProcessingModule {
    AgentRuntimeHelpers,
    SessionRulesTurns,
}

/// Whether an error came from the provider call or from local response processing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OuterErrorOrigin {
    Api,
    Local(LocalProcessingModule),
    Terminal,
    /// A provider failure the provider boundary already handled by exhausting
    /// its own retry machinery.
    ProviderHandled,
    /// The provider refused a native video part and the request already fell
    /// back to its portable representation.
    VideoFallback,
}

/// An escaped completion error retaining its origin across the shared `HermesError` taxonomy.
#[derive(Debug)]
pub(crate) struct OuterLoopError {
    error: HermesError,
    origin: OuterErrorOrigin,
}

impl OuterLoopError {
    pub(crate) fn api(error: HermesError) -> Self {
        Self {
            error,
            origin: OuterErrorOrigin::Api,
        }
    }

    /// Mark an escaped provider failure the provider boundary already handled.
    ///
    /// Production providers run their own retry loops, record every internal
    /// attempt on the turn tracker, and escape with a classified HTTP failure
    /// once that budget is spent. Re-running such a call would multiply the
    /// provider's own retries, so this origin always stops the turn and
    /// surfaces the classified error unchanged.
    pub(crate) fn provider_handled(error: HermesError) -> Self {
        Self {
            error,
            origin: OuterErrorOrigin::ProviderHandled,
        }
    }

    /// Mark a refusal that already retired the native video part.
    ///
    /// This is the one retry that may re-issue a classified provider error:
    /// the request body changes from a native file to its portable
    /// representation, so the retry is not the same paid request.
    pub(crate) fn video_fallback(error: HermesError) -> Self {
        Self {
            error,
            origin: OuterErrorOrigin::VideoFallback,
        }
    }

    pub(crate) fn session_turn(error: HermesError) -> Self {
        Self::local(error, LocalProcessingModule::SessionRulesTurns)
    }

    pub(crate) fn into_terminal(mut self) -> Self {
        self.origin = OuterErrorOrigin::Terminal;
        self
    }

    fn local(error: HermesError, module: LocalProcessingModule) -> Self {
        Self {
            error,
            origin: OuterErrorOrigin::Local(module),
        }
    }

    pub(crate) fn error(&self) -> &HermesError {
        &self.error
    }

    pub(crate) fn into_error(self) -> HermesError {
        self.error
    }
}

impl From<HermesError> for OuterLoopError {
    fn from(error: HermesError) -> Self {
        Self::local(error, LocalProcessingModule::AgentRuntimeHelpers)
    }
}

/// Broad origin of an escaped error, used for diagnostics and terminal retry policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OuterErrorClass {
    Api,
    LocalProcessing,
    Terminal,
    ProviderHandled,
    VideoFallback,
}

/// Classification and retry verdict for one escaped outer-loop error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OuterErrorVerdict {
    class: OuterErrorClass,
    reason: &'static str,
    retryable: bool,
}

impl OuterErrorVerdict {
    fn stop(class: OuterErrorClass, reason: &'static str) -> Self {
        Self {
            class,
            reason,
            retryable: false,
        }
    }

    /// Mark an escaped provider failure as transient: the outer turn loop may
    /// re-enter the iteration, bounded by its own per-turn error budget.
    fn retry(class: OuterErrorClass, reason: &'static str) -> Self {
        Self {
            class,
            reason,
            retryable: true,
        }
    }

    pub(crate) const fn reason(self) -> &'static str {
        self.reason
    }

    pub(crate) const fn retryable(self) -> bool {
        self.retryable
    }
}

/// Classify an error after the provider's own retry and recovery machinery has
/// returned.
///
/// A local session-rule or runtime-helper failure is deterministic: retrying
/// it would only burn another paid API call, so the verdict stops the turn.
/// Cancellation, deferred requests, and permanent provider failures
/// (authentication, billing, content policy, malformed requests, missing
/// models) are equally terminal and must surface unchanged, and so is any
/// error the closed provider taxonomy cannot classify (security, validation,
/// configuration, I/O): such an error is deterministic from this process's
/// own state, so re-issuing the request would only burn more paid calls on
/// the same outcome. A provider
/// failure the provider boundary already handled (see
/// [`OuterLoopError::provider_handled`]) stops for the same reason: the
/// provider's own retry budget is spent, so re-running the call would only
/// amplify it. Every other escaped provider failure is a raw transient: the
/// verdict marks it retryable so the outer turn loop can re-enter the
/// iteration, and the loop itself bounds how often that happens.
pub(crate) fn handle_outer_loop_error(error: &OuterLoopError) -> OuterErrorVerdict {
    let class = outer_error_class(error);
    match class {
        OuterErrorClass::LocalProcessing => {
            OuterErrorVerdict::stop(class, "local_processing_error")
        }
        OuterErrorClass::Terminal => OuterErrorVerdict::stop(class, "terminal_provider_error"),
        OuterErrorClass::ProviderHandled => {
            OuterErrorVerdict::stop(class, "provider_failure_already_handled")
        }
        OuterErrorClass::VideoFallback => {
            OuterErrorVerdict::retry(class, "video_refused_retry_without_file")
        }
        OuterErrorClass::Api => {
            OuterErrorVerdict::retry(class, "provider_error_after_inner_retries")
        }
    }
}

fn outer_error_class(error: &OuterLoopError) -> OuterErrorClass {
    match error.origin {
        OuterErrorOrigin::Local(_) => OuterErrorClass::LocalProcessing,
        OuterErrorOrigin::Terminal => OuterErrorClass::Terminal,
        OuterErrorOrigin::ProviderHandled => OuterErrorClass::ProviderHandled,
        OuterErrorOrigin::VideoFallback => OuterErrorClass::VideoFallback,
        OuterErrorOrigin::Api => {
            // Only a classified transient provider failure may re-enter the
            // iteration. An error the closed taxonomy cannot classify -
            // Security, Validation, Config, Io, cancellation, deferral - is
            // deterministic from this process's own state, and a classified
            // permanent failure never repairs itself on re-issue.
            if ProviderFailureClass::from_agent_error(&error.error)
                .is_some_and(ProviderFailureClass::is_retryable)
            {
                OuterErrorClass::Api
            } else {
                OuterErrorClass::Terminal
            }
        }
    }
}

/// Whether a provider failure that escaped one provider call was already
/// handled at the provider boundary and must never be re-issued.
///
/// Two independent signals prove it. The turn tracker's failure revision
/// moved past `entry_revision` during the call, so the provider's own retry
/// machinery, which records every internal attempt on the tracker, already
/// ran and exhausted itself. Or the error names a classified provider HTTP
/// status, the form every transport wraps an unsuccessful HTTP response in
/// only after its retry and classification handling has run. Re-issuing
/// either failure would multiply the provider's own retry budget instead of
/// repairing a raw, unrecorded transport drop, which is the only failure
/// this predicate lets through.
pub(crate) fn provider_handled_failure(
    error: &HermesError,
    tracker: Option<&ProviderTurnTracker>,
    entry_revision: u64,
) -> bool {
    tracker.is_some_and(|tracker| tracker.failure_revision() != entry_revision)
        || names_http_status(error)
}

#[cfg(test)]
mod tests {
    use hermes_core::HermesError;
    use hermes_providers::diagnostics::{ProviderFailureClass, ProviderTurnTracker};
    use hermes_providers::router::ProviderRoute;

    use super::{
        LocalProcessingModule, OuterErrorClass, OuterLoopError, handle_outer_loop_error,
        provider_handled_failure,
    };

    #[test]
    fn session_turn_invariants_are_local_and_non_retryable() {
        let error = OuterLoopError::session_turn(HermesError::Protocol(
            "assistant to assistant transition is invalid".to_owned(),
        ));
        let verdict = handle_outer_loop_error(&error);
        assert_eq!(verdict.class, OuterErrorClass::LocalProcessing);
        assert!(!verdict.retryable());
        assert_eq!(verdict.reason(), "local_processing_error");
    }

    #[test]
    fn every_qualified_local_processing_origin_stops_before_retry() {
        for module in [
            LocalProcessingModule::AgentRuntimeHelpers,
            LocalProcessingModule::SessionRulesTurns,
        ] {
            let error =
                OuterLoopError::local(HermesError::Validation("bad turn".to_owned()), module);
            assert!(!handle_outer_loop_error(&error).retryable());
        }
    }

    #[test]
    fn escaped_api_errors_are_not_misclassified_as_local_turn_bugs() {
        let error =
            OuterLoopError::api(HermesError::Provider("temporary transport drop".to_owned()));
        let verdict = handle_outer_loop_error(&error);
        assert_eq!(verdict.class, OuterErrorClass::Api);
        assert!(verdict.retryable());
        assert_eq!(verdict.reason(), "provider_error_after_inner_retries");
    }

    #[test]
    fn a_retired_video_file_retries_once_with_changed_request_content() {
        let error = OuterLoopError::video_fallback(HermesError::Provider(
            "HTTP 400: invalid value: 'video_url'".to_owned(),
        ));
        let verdict = handle_outer_loop_error(&error);
        assert_eq!(verdict.class, OuterErrorClass::VideoFallback);
        assert!(verdict.retryable());
        assert_eq!(verdict.reason(), "video_refused_retry_without_file");
    }

    #[test]
    fn permanent_api_and_cancellation_errors_are_terminal() {
        for error in [
            HermesError::Provider("HTTP 401: authentication failed".to_owned()),
            HermesError::Cancelled("stop requested".to_owned()),
            crate::deferred_send::request_deferred_error(),
        ] {
            let error = OuterLoopError::api(error);
            let verdict = handle_outer_loop_error(&error);
            assert_eq!(verdict.class, OuterErrorClass::Terminal);
            assert!(!verdict.retryable());
        }
    }

    #[test]
    fn unclassified_api_errors_are_terminal_not_retryable() {
        for error in [
            HermesError::Security("security boundary refused the provider target".to_owned()),
            HermesError::Validation("request failed local validation".to_owned()),
            HermesError::Config("provider configuration is incomplete".to_owned()),
            HermesError::Io(std::io::Error::other("disk unavailable")),
        ] {
            let error = OuterLoopError::api(error);
            let verdict = handle_outer_loop_error(&error);
            assert_eq!(verdict.class, OuterErrorClass::Terminal, "{error:?}");
            assert!(!verdict.retryable(), "{error:?}");
            assert_eq!(verdict.reason(), "terminal_provider_error");
        }
    }

    #[test]
    fn provider_handled_failures_stop_the_turn_and_surface_unchanged() {
        let error = OuterLoopError::provider_handled(HermesError::Provider(
            "HTTP 429: rate limited".to_owned(),
        ));
        let verdict = handle_outer_loop_error(&error);
        assert_eq!(verdict.class, OuterErrorClass::ProviderHandled);
        assert!(!verdict.retryable());
        assert_eq!(verdict.reason(), "provider_failure_already_handled");
        // The error itself is never replaced, even when its class is retryable.
        assert!(matches!(
            error.into_error(),
            HermesError::Provider(message) if message == "HTTP 429: rate limited"
        ));
    }

    #[test]
    fn provider_handled_origin_wins_over_a_retryable_error_class() {
        let error =
            OuterLoopError::provider_handled(HermesError::Timeout("request timed out".to_owned()));
        let verdict = handle_outer_loop_error(&error);
        assert_eq!(verdict.class, OuterErrorClass::ProviderHandled);
        assert!(!verdict.retryable());
    }

    #[test]
    fn recorded_tracker_attempts_mark_a_failure_provider_handled() {
        let tracker = ProviderTurnTracker::new();
        let route = ProviderRoute::new("test", "model");
        let entry = tracker.failure_revision();
        let raw = HermesError::Provider("transient transport drop".to_owned());
        assert!(!provider_handled_failure(&raw, Some(&tracker), entry));
        assert!(!provider_handled_failure(&raw, None, entry));

        tracker.record_failure(&route, ProviderFailureClass::RateLimit, None);
        assert!(provider_handled_failure(
            &HermesError::Timeout("request timed out".to_owned()),
            Some(&tracker),
            entry
        ));

        // A later call re-captures the advanced revision, so a fresh raw
        // transport drop after it still qualifies for recovery.
        let next_entry = tracker.failure_revision();
        assert!(!provider_handled_failure(&raw, Some(&tracker), next_entry));
    }

    #[test]
    fn classified_http_status_failures_are_provider_handled_without_any_recording() {
        for message in [
            "HTTP 503: overloaded",
            "HTTP 429 Too Many Requests: slow down",
            "HTTP 401: authentication failed",
        ] {
            let error = HermesError::Provider(message.to_owned());
            assert!(provider_handled_failure(&error, None, 0), "{error}");
        }
        for error in [
            HermesError::Provider("transient transport drop".to_owned()),
            HermesError::Timeout("request timed out".to_owned()),
            HermesError::Protocol("broken stream".to_owned()),
            HermesError::Cancelled("stop requested".to_owned()),
        ] {
            assert!(!provider_handled_failure(&error, None, 0), "{error}");
        }
    }
}
