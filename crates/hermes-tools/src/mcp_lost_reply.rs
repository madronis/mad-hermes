#![forbid(unsafe_code)]

use std::future::Future;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use hermes_core::HermesError;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ReplyPhase {
    #[default]
    NotSent,
    Out,
    Answered,
}

#[derive(Clone, Copy, Debug, Default)]
struct Observation {
    phase: ReplyPhase,
    http_status: Option<u16>,
    transport_lost: bool,
    cancelled: bool,
}

#[derive(Debug, Default)]
pub(super) struct McpAttempt {
    observation: Mutex<Observation>,
}

tokio::task_local! {
    static CURRENT_ATTEMPT: Arc<McpAttempt>;
}

pub(super) async fn run_in_attempt<F>(attempt: Arc<McpAttempt>, future: F) -> F::Output
where
    F: Future,
{
    CURRENT_ATTEMPT.scope(attempt, future).await
}

pub(super) fn with_current_attempt<R>(observe: impl FnOnce(&McpAttempt) -> R) -> Option<R> {
    CURRENT_ATTEMPT
        .try_with(|attempt| observe(attempt.as_ref()))
        .ok()
}

impl McpAttempt {
    fn lock(&self) -> MutexGuard<'_, Observation> {
        self.observation
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn request_not_sent(&self) {
        *self.lock() = Observation::default();
    }

    pub(super) fn request_sent(&self) {
        *self.lock() = Observation {
            phase: ReplyPhase::Out,
            ..Observation::default()
        };
    }

    pub(super) fn copy_from(&self, source: &Self) {
        let observation = *source.lock();
        *self.lock() = observation;
    }

    pub(super) fn was_request_sent(&self) -> bool {
        self.lock().phase == ReplyPhase::Out
    }

    pub(super) fn cancelled(&self) {
        self.lock().cancelled = true;
    }

    pub(super) fn server_answered(&self) {
        self.lock().phase = ReplyPhase::Answered;
    }

    pub(super) fn mark_input_required(&self) {
        self.lock().phase = ReplyPhase::Answered;
    }

    pub(super) fn http_status(&self, status: u16) {
        self.lock().http_status = Some(status);
    }

    pub(super) fn has_http_status(&self, expected: u16) -> bool {
        self.lock().http_status == Some(expected)
    }

    pub(super) fn http_transport_error(&self, error: &reqwest::Error) {
        if error.is_timeout()
            || error.is_body()
            || error.is_decode()
            || (error.is_request() && !error.is_connect() && !error.is_redirect())
        {
            self.lock().transport_lost = true;
        }
    }

    pub(super) fn reply_lost(&self, error: &HermesError) -> bool {
        let observation = *self.lock();
        if observation.phase != ReplyPhase::Out
            || observation
                .http_status
                .is_some_and(|status| (400..500).contains(&status))
        {
            return false;
        }
        if observation.transport_lost
            || observation.cancelled
            || observation.http_status.is_some_and(|status| status >= 500)
        {
            return true;
        }
        match error {
            HermesError::Timeout(_) | HermesError::Cancelled(_) | HermesError::Serialization(_) => {
                true
            }
            HermesError::Io(error) => matches!(
                error.kind(),
                std::io::ErrorKind::BrokenPipe
                    | std::io::ErrorKind::ConnectionAborted
                    | std::io::ErrorKind::ConnectionReset
                    | std::io::ErrorKind::NotConnected
                    | std::io::ErrorKind::UnexpectedEof
                    | std::io::ErrorKind::WriteZero
                    | std::io::ErrorKind::TimedOut
            ),
            HermesError::Protocol(message) => {
                message == "MCP stdio server closed stdout"
                    || message == "MCP SSE response has no JSON data event"
                    || message.starts_with("MCP SSE response closed without a matching event")
                    || message.contains("does not match request id")
            }
            _ => false,
        }
    }

    pub(super) fn needs_reauth(&self) -> bool {
        self.has_http_status(401)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_required_phase_excludes_lost_reply_without_an_interactive_round_trip() {
        let attempt = McpAttempt::default();
        attempt.request_sent();
        attempt.mark_input_required();
        assert!(!attempt.reply_lost(&HermesError::Timeout("approval wait timed out".to_owned())));

        attempt.request_sent();
        assert!(attempt.reply_lost(&HermesError::Timeout("MCP request timed out".to_owned())));
    }

    #[test]
    fn messageless_transport_errors_require_an_outstanding_request() {
        let attempt = McpAttempt::default();
        let closed = HermesError::Io(std::io::Error::new(std::io::ErrorKind::ConnectionReset, ""));
        assert!(!attempt.reply_lost(&closed));
        assert!(!attempt.reply_lost(&HermesError::Timeout("queued request timed out".to_owned())));
        attempt.request_sent();
        assert!(attempt.reply_lost(&closed));
        attempt.server_answered();
        assert!(!attempt.reply_lost(&closed));
    }

    #[test]
    fn http_refusals_override_error_shapes_but_server_errors_are_uncertain() {
        let attempt = McpAttempt::default();
        attempt.request_sent();
        attempt.http_status(403);
        assert!(!attempt.reply_lost(&HermesError::Timeout("late timeout".to_owned())));
        attempt.request_sent();
        attempt.http_status(502);
        assert!(attempt.reply_lost(&HermesError::Tool(String::new())));
    }
}
