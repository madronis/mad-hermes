#![forbid(unsafe_code)]

use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use hermes_core::HermesError;

/// Generation value for a request that used no session or credential.
pub(super) const NO_GENERATION: u64 = u64::MAX;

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
    transient_refresh_outage: bool,
}

#[derive(Debug)]
pub(super) struct McpAttempt {
    observation: Mutex<Observation>,
    /// Session generation the request was sent on.
    used_session: AtomicU64,
    /// Whether that session carried a server session id.
    used_session_had_id: AtomicBool,
    /// Credential generation the request was sent with.
    used_credentials: AtomicU64,
}

impl Default for McpAttempt {
    fn default() -> Self {
        Self {
            observation: Mutex::new(Observation::default()),
            used_session: AtomicU64::new(NO_GENERATION),
            used_session_had_id: AtomicBool::new(false),
            used_credentials: AtomicU64::new(NO_GENERATION),
        }
    }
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
        let observation = *self.lock();
        observation.http_status == Some(401) && !observation.transient_refresh_outage
    }

    /// Record that the credentials were refused only because the token
    /// endpoint was transiently unavailable.
    ///
    /// The stored grant was never judged, so the refusal must not be reported
    /// as a sign-out and must not force a new interactive login.
    pub(super) fn transient_refresh_outage(&self) {
        self.lock().transient_refresh_outage = true;
    }

    /// Record the session a request is sent on.
    ///
    /// `generation` tells a later recovery whether the session it would
    /// reset is still the one this request used; `had_id` says whether the
    /// server had issued a session id for it, which is what makes a later
    /// `404` an expired session rather than a missing resource.
    pub(super) fn sent_in_session(&self, generation: u64, had_id: bool) {
        self.used_session.store(generation, Ordering::SeqCst);
        self.used_session_had_id.store(had_id, Ordering::SeqCst);
    }

    /// The session generation the request was sent on, if any was recorded.
    pub(super) fn sent_in_session_generation(&self) -> Option<u64> {
        (self.used_session.load(Ordering::SeqCst) != NO_GENERATION)
            .then(|| self.used_session.load(Ordering::SeqCst))
    }

    /// Whether the session the request was sent on carried a server id.
    pub(super) fn sent_in_session_with_id(&self) -> bool {
        self.used_session_had_id.load(Ordering::SeqCst)
    }

    /// Record the credential generation a request was sent with.
    pub(super) fn sent_with_credentials(&self, generation: u64) {
        self.used_credentials.store(generation, Ordering::SeqCst);
    }

    /// The credential generation the request was sent with, if any was
    /// recorded.
    pub(super) fn sent_with_credentials_generation(&self) -> Option<u64> {
        (self.used_credentials.load(Ordering::SeqCst) != NO_GENERATION)
            .then(|| self.used_credentials.load(Ordering::SeqCst))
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

    #[test]
    fn session_and_credential_generations_record_what_a_request_used() {
        let attempt = McpAttempt::default();
        assert_eq!(attempt.sent_in_session_generation(), None);
        assert_eq!(attempt.sent_with_credentials_generation(), None);
        assert!(!attempt.sent_in_session_with_id());

        attempt.sent_in_session(3, true);
        attempt.sent_with_credentials(7);
        assert_eq!(attempt.sent_in_session_generation(), Some(3));
        assert!(attempt.sent_in_session_with_id());
        assert_eq!(attempt.sent_with_credentials_generation(), Some(7));

        // A session without a server id is still a session, but one whose
        // later 404 is not an expiry.
        attempt.sent_in_session(4, false);
        assert_eq!(attempt.sent_in_session_generation(), Some(4));
        assert!(!attempt.sent_in_session_with_id());

        // A fresh attempt knows nothing about any session or credential.
        let fresh = McpAttempt::default();
        assert_eq!(fresh.sent_in_session_generation(), None);
        assert_eq!(fresh.sent_with_credentials_generation(), None);
    }
}
