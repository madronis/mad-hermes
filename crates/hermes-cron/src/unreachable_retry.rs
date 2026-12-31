//! Automatic bounded re-runs for scheduled fires that provably ran no tool.
//!
//! Port of upstream `cron/unreachable_retry.py`. A recurring job whose model was
//! unreachable fails without doing any work, so waiting a whole schedule period
//! for the next attempt would skip the occurrence (a daily report would lose a
//! day). The ladder instead re-runs such a failure after 5, 15, and 30 minutes,
//! then falls back to the job's own schedule.
//!
//! The classes are deliberately narrow, and both require that no model call
//! completed before the failure:
//!
//! * the provider answered with a transient verdict (a 5xx server error, an
//!   overload, or a timeout) and the agent's own retries ran out;
//! * the provider could not be reached for a transient network reason, such as
//!   a DNS or connection failure.
//!
//! Because no reply ever came back, the agent dispatched no tool, so a re-run
//! cannot double a side effect and spends nothing. Rate limits, billing and
//! authentication failures, malformed requests, policy refusals, and every
//! other verdict never ride the ladder. Manual run-nows never ride it either:
//! their one-off prompt is used up by the failed run and their pending
//! scheduled slot must stay in place.
//!
//! While a re-run is pending the interim failure notice is held. Any run that
//! gets past the transient gate, whether it succeeds or fails for another
//! reason, resets the ladder. Setting `cron.retry_unreachable: false` in
//! `config.yaml` disables the ladder.
//!
//! Upstream keeps the ladder state on the persisted job record under the
//! `unreachable_retry` key. Here [`UnreachableRetryLadder`] is a pure planner
//! and the scheduler persists the state of every job as one
//! [`CronUnreachableRetryRecord`] row, so a scheduler that restarts resumes the
//! ladder at the next rung instead of starting over.

use hermes_core::CronConfig;
use hermes_storage::CronUnreachableRetryRecord;
use serde::{Deserialize, Serialize};
use time::{Duration as TimeDuration, OffsetDateTime};

/// Cowork's ladder: re-run after 5, 15, then 30 minutes; then give up until the
/// schedule's own next occurrence.
pub const RETRY_DELAYS_SECONDS: [i64; 3] = [300, 900, 1800];

/// Text of a failed turn that produced no error text of its own.
pub const DEFAULT_TURN_ERROR: &str = "agent reported failure";

/// Transient provider verdicts: the provider is expected back.
///
/// Port of upstream `agent.error_classifier.TRANSIENT_REASONS`. Membership is
/// the only thing that lets a provider verdict ride the ladder.
pub const TRANSIENT_REASONS: [FailureReason; 3] = [
    FailureReason::Timeout,
    FailureReason::Overloaded,
    FailureReason::ServerError,
];

/// The provider's classified verdict for a failed turn.
///
/// Wire names match upstream `agent.error_classifier.FailoverReason` values.
/// Only the verdicts in [`TRANSIENT_REASONS`] may ride the ladder; every other
/// verdict never re-runs. An executor that meets a verdict this crate does not
/// know reports it as [`FailureReason::Unknown`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureReason {
    /// Authentication or authorization was rejected.
    Auth,
    /// Authentication was still rejected after the credential refresh.
    AuthPermanent,
    /// The credential's credits or billing allowance are exhausted.
    Billing,
    /// The provider throttled the request or its quota.
    RateLimit,
    /// An aggregator's upstream model throttled the request.
    UpstreamRateLimit,
    /// A WAF, CDN, or proxy in front of the provider rejected the request.
    UpstreamBlocked,
    /// The provider's region or territory policy rejected the request.
    RegionBlocked,
    /// The provider is overloaded or at capacity (503 or 529).
    Overloaded,
    /// The provider had an internal server error (500 or 502).
    ServerError,
    /// The connection or the read timed out.
    Timeout,
    /// The TLS certificate chain failed verification.
    SslCertVerification,
    /// The request exceeded the model's usable context.
    ContextOverflow,
    /// The request body exceeded a byte cap (413).
    PayloadTooLarge,
    /// An image exceeded the provider's per-image limit.
    ImageTooLarge,
    /// The provider could not decode an image.
    ImageCorrupt,
    /// The request carried more images than the provider accepts.
    #[serde(rename = "too_many_images")]
    TooManyImages,
    /// The provider does not serve the requested model (404).
    ModelNotFound,
    /// An aggregator's data policy excluded the only endpoint.
    ProviderPolicyBlocked,
    /// A connector result needed a no-training model and none serves it.
    DataPolicyDenied,
    /// The provider's safety filter rejected the prompt.
    ContentPolicyBlocked,
    /// The provider's prompt-injection guardrail rejected the request.
    GuardrailBlocked,
    /// This account cannot use the requested model.
    ModelEntitlement,
    /// A turn emitted reasoning only, with no answer and no tool call.
    IncompleteResponse,
    /// The request was malformed (400).
    FormatError,
    /// A strict chat template rejected adjacent same-role messages.
    RoleAlternation,
    /// The provider rejected a replayed encrypted content blob.
    InvalidEncryptedContent,
    /// The provider rejected list-type content in tool messages.
    MultimodalToolContentUnsupported,
    /// The route rejected a reasoning setting it does not support.
    ReasoningMandatory,
    /// The workspace refused the reasoning effort.
    ReasoningConfiguration,
    /// A thinking block's signature was invalid.
    ThinkingSignature,
    /// The provider gated the request behind a long-context usage tier.
    LongContextTier,
    /// An OAuth login rejected the long-context beta header.
    OauthLongContextBetaForbidden,
    /// The provider rejected a regex pattern or format in its tool grammar.
    LlamaCppGrammarPattern,
    /// The failure could not be classified.
    Unknown,
}

impl FailureReason {
    /// Whether the provider is expected back, so a run that never reached it
    /// may be repeated.
    #[must_use]
    pub fn is_transient(self) -> bool {
        TRANSIENT_REASONS.contains(&self)
    }
}

/// How the executor classified a failed turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnFailure {
    /// The provider answered with this verdict (upstream `failure_reason`).
    Provider(FailureReason),
    /// The provider could not be reached for a transient network reason, such
    /// as a DNS or connection failure, before any request completed.
    Network,
}

/// What the executor reports about a failed turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FailedTurn {
    /// How the executor classified the failure.
    pub class: TurnFailure,
    /// Model calls that completed before the failure (upstream `session_api_calls`).
    ///
    /// A completed call means a reply came back and the run may have acted on
    /// it, so only zero proves that nothing ran and the run may be repeated.
    pub completed_model_calls: u64,
}

/// The error the scheduler raises for a failed turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FailedTurnError {
    /// Text a person reads for the failure.
    pub message: String,
    /// The executor's classification, when it supplied one.
    pub failure: Option<FailedTurn>,
}

/// Build the error the scheduler raises for a failed turn (upstream `failed_turn_error`).
///
/// The text is the executor's own failure text, or [`DEFAULT_TURN_ERROR`] when
/// it produced none, and the executor's classification rides along for
/// [`is_model_unreachable_failure`].
#[must_use]
pub fn failed_turn_error(failure_text: &str, failure: Option<&FailedTurn>) -> FailedTurnError {
    let trimmed = failure_text.trim();
    FailedTurnError {
        message: if trimmed.is_empty() {
            DEFAULT_TURN_ERROR.to_owned()
        } else {
            failure_text.to_owned()
        },
        failure: failure.copied(),
    }
}

/// Whether a failed turn may ride the ladder (upstream `is_model_unreachable_failure`).
///
/// True only when the executor classified the failure and no model call
/// completed before it, so the run consumed nothing and executed nothing, and
/// the failure is a transient provider verdict or a transient network failure.
#[must_use]
pub fn is_model_unreachable_failure(error: &FailedTurnError) -> bool {
    let Some(failure) = error.failure else {
        return false;
    };
    if failure.completed_model_calls > 0 {
        return false;
    }
    match failure.class {
        TurnFailure::Network => true,
        TurnFailure::Provider(reason) => reason.is_transient(),
    }
}

/// Read `cron.retry_unreachable`: on unless it is literally `false`.
///
/// An absent `cron` section keeps the ladder on; the re-run only fires when no
/// model call completed, so the default spends nothing.
#[must_use]
pub fn retry_enabled(cron: Option<&CronConfig>) -> bool {
    cron.is_none_or(|cron| cron.retry_unreachable)
}

/// Ladder state parked for one job while a re-run is pending.
///
/// One [`CronUnreachableRetryRecord`] row per job carries this across scheduler
/// restarts. The state belongs to the occurrence it parked: a later failure
/// continues the ladder only when the fire it settles is that parked re-run
/// itself, so a job whose schedule, pause state, or occurrence changed while a
/// re-run was pending starts the ladder over at its first rung.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnreachableRetryState {
    /// Count of re-runs already scheduled, starting at 1.
    pub attempt: usize,
    /// Instant of the pending re-run.
    pub at: OffsetDateTime,
}

impl UnreachableRetryState {
    /// The state a planned re-run parks: this attempt at this instant.
    #[must_use]
    pub fn parked(retry: PlannedRetry) -> Self {
        Self {
            attempt: retry.attempt,
            at: retry.at,
        }
    }

    /// Read the parked state out of a persisted ladder row.
    ///
    /// `None` when the row parks no re-run: it names no instant, or a count
    /// that is not a natural number.
    #[must_use]
    pub fn from_record(record: &CronUnreachableRetryRecord) -> Option<Self> {
        Some(Self {
            attempt: usize::try_from(record.attempt).ok()?,
            at: record.next_retry_at?,
        })
    }

    /// Whether the parked re-run is the occurrence firing at `scheduled_at`.
    #[must_use]
    pub fn parks(self, scheduled_at: OffsetDateTime) -> bool {
        self.at == scheduled_at
    }
}

/// A re-run the ladder parked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedRetry {
    /// Instant the job's next occurrence was pulled to.
    pub at: OffsetDateTime,
    /// Time from the failure to [`PlannedRetry::at`].
    pub delay: TimeDuration,
    /// Count of re-runs scheduled so far for this occurrence, this one included.
    pub attempt: usize,
}

/// What the ladder did with a transient model-unreachable failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetryPlan {
    /// A re-run was parked ahead of the job's own next occurrence. The caller
    /// persists [`UnreachableRetryState::parked`] for the job.
    Scheduled(PlannedRetry),
    /// Every rung was used, so the ladder was reset and the job waits for its
    /// own next occurrence. The caller drops the job's state.
    Exhausted {
        /// Re-runs that were scheduled before the ladder ran out.
        attempts: usize,
    },
    /// Nothing was parked: the job's own next occurrence comes no later than
    /// the next rung, the job is paused, or the ladder is disabled. The caller
    /// drops the job's state.
    Skipped,
}

/// The automatic re-run ladder for jobs whose model was unreachable.
///
/// The ladder keeps no state of its own: it plans one rung at a time from the
/// state the caller persisted for the job.
#[derive(Debug, Clone, Copy)]
pub struct UnreachableRetryLadder {
    retry_unreachable: bool,
}

impl Default for UnreachableRetryLadder {
    fn default() -> Self {
        Self::new(true)
    }
}

impl UnreachableRetryLadder {
    /// Create a ladder for a scheduler whose `cron.retry_unreachable` setting
    /// is `retry_unreachable`.
    #[must_use]
    pub fn new(retry_unreachable: bool) -> Self {
        Self { retry_unreachable }
    }

    /// Plan the next rung for a transient model-unreachable failure, or park
    /// nothing (upstream `plan_retry`).
    ///
    /// `state` is the re-run the job currently has parked, when it has one.
    /// `natural_next` is the job's own next occurrence, the one the claim of
    /// this fire already wrote. `now` is when the failure was settled. A rung
    /// is only parked when it comes strictly before `natural_next`; the
    /// ladder does not apply to a paused job or a disabled ladder. Every
    /// outcome that parks nothing resets the ladder for the job.
    #[must_use]
    pub fn plan(
        &self,
        job_enabled: bool,
        state: Option<&UnreachableRetryState>,
        natural_next: OffsetDateTime,
        now: OffsetDateTime,
    ) -> RetryPlan {
        if !self.retry_unreachable || !job_enabled {
            return RetryPlan::Skipped;
        }
        let attempt = state.map_or(0, |state| state.attempt);
        let Some(&delay_secs) = RETRY_DELAYS_SECONDS.get(attempt) else {
            return RetryPlan::Exhausted { attempts: attempt };
        };
        let Some(retry_at) = now.checked_add(TimeDuration::seconds(delay_secs)) else {
            return RetryPlan::Skipped;
        };
        if retry_at >= natural_next {
            return RetryPlan::Skipped;
        }
        RetryPlan::Scheduled(PlannedRetry {
            at: retry_at,
            delay: TimeDuration::seconds(delay_secs),
            attempt: attempt + 1,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn at(unix_secs: i64) -> OffsetDateTime {
        OffsetDateTime::from_unix_timestamp(unix_secs).unwrap()
    }

    fn turn(class: TurnFailure, completed_model_calls: u64) -> FailedTurn {
        FailedTurn {
            class,
            completed_model_calls,
        }
    }

    /// The state a planned re-run leaves parked for the next failure.
    fn parked(plan: RetryPlan) -> UnreachableRetryState {
        match plan {
            RetryPlan::Scheduled(retry) => UnreachableRetryState::parked(retry),
            other => panic!("no re-run was parked: {other:?}"),
        }
    }

    fn record(attempt: i64, next_retry_at: Option<OffsetDateTime>) -> CronUnreachableRetryRecord {
        CronUnreachableRetryRecord {
            job_id: "nightly-report".to_owned(),
            attempt,
            next_retry_at,
            natural_next_run_at: Some(at(1_800_000_000) + TimeDuration::days(1)),
            updated_at: at(1_800_000_000),
        }
    }

    #[test]
    fn failed_turn_error_keeps_the_text_and_carries_the_classification() {
        let outage = turn(TurnFailure::Provider(FailureReason::ServerError), 0);
        let error = failed_turn_error("HTTP 500: boom", Some(&outage));
        assert_eq!(error.message, "HTTP 500: boom");
        assert_eq!(error.failure, Some(outage));

        let unclassified = failed_turn_error("  ", None);
        assert_eq!(unclassified.message, DEFAULT_TURN_ERROR);
        assert_eq!(unclassified.failure, None);
    }

    #[test]
    fn only_transient_verdicts_before_any_completed_call_enter_the_ladder() {
        for reason in TRANSIENT_REASONS {
            let outage = failed_turn_error(
                "provider outage",
                Some(&turn(TurnFailure::Provider(reason), 0)),
            );
            assert!(
                is_model_unreachable_failure(&outage),
                "{reason:?} with zero completed calls must ride the ladder"
            );
            // A reply already came back, so the run may have acted on it.
            let answered = failed_turn_error(
                "provider outage",
                Some(&turn(TurnFailure::Provider(reason), 1)),
            );
            assert!(
                !is_model_unreachable_failure(&answered),
                "{reason:?} after a completed call must not ride the ladder"
            );
        }

        let refused = [
            FailureReason::Auth,
            FailureReason::AuthPermanent,
            FailureReason::Billing,
            FailureReason::RateLimit,
            FailureReason::UpstreamRateLimit,
            FailureReason::UpstreamBlocked,
            FailureReason::RegionBlocked,
            FailureReason::FormatError,
            FailureReason::PayloadTooLarge,
            FailureReason::ModelNotFound,
            FailureReason::ContentPolicyBlocked,
            FailureReason::GuardrailBlocked,
            FailureReason::DataPolicyDenied,
            FailureReason::ProviderPolicyBlocked,
            FailureReason::ContextOverflow,
            FailureReason::Unknown,
        ];
        for reason in refused {
            let failure =
                failed_turn_error("refused", Some(&turn(TurnFailure::Provider(reason), 0)));
            assert!(
                !is_model_unreachable_failure(&failure),
                "{reason:?} must never ride the ladder"
            );
        }

        let unreachable = failed_turn_error("ConnectError", Some(&turn(TurnFailure::Network, 0)));
        assert!(is_model_unreachable_failure(&unreachable));
        let answered = failed_turn_error("ConnectError", Some(&turn(TurnFailure::Network, 2)));
        assert!(!is_model_unreachable_failure(&answered));

        let unclassified = failed_turn_error("agent error", None);
        assert!(!is_model_unreachable_failure(&unclassified));
    }

    #[test]
    fn transient_verdicts_are_the_upstream_transport_set_with_matching_wire_names() {
        assert_eq!(
            TRANSIENT_REASONS,
            [
                FailureReason::Timeout,
                FailureReason::Overloaded,
                FailureReason::ServerError
            ]
        );
        for (reason, wire_name) in [
            (FailureReason::ServerError, "server_error"),
            (FailureReason::Overloaded, "overloaded"),
            (FailureReason::Timeout, "timeout"),
            (FailureReason::RateLimit, "rate_limit"),
            (FailureReason::Auth, "auth"),
            (FailureReason::Billing, "billing"),
            (FailureReason::SslCertVerification, "ssl_cert_verification"),
        ] {
            let encoded = serde_json::to_value(reason).unwrap();
            assert_eq!(encoded, serde_json::json!(wire_name));
            let decoded: FailureReason = serde_json::from_value(encoded).unwrap();
            assert_eq!(decoded, reason);
        }
        let unknown: FailureReason = serde_json::from_value(serde_json::json!("unknown")).unwrap();
        assert_eq!(unknown, FailureReason::Unknown);
        assert!(!unknown.is_transient());

        let outage =
            serde_json::to_value(TurnFailure::Provider(FailureReason::Overloaded)).unwrap();
        assert_eq!(outage, serde_json::json!({"provider": "overloaded"}));
        let network = serde_json::to_value(TurnFailure::Network).unwrap();
        assert_eq!(network, serde_json::json!("network"));
    }

    #[test]
    fn too_many_images_is_terminal_and_round_trips_its_wire_name() {
        let reason = FailureReason::TooManyImages;
        let encoded = serde_json::to_value(reason).unwrap();
        assert_eq!(encoded, serde_json::json!("too_many_images"));
        let decoded: FailureReason = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded, reason);
        assert!(!reason.is_transient());

        let failure = failed_turn_error(
            "too many images",
            Some(&turn(TurnFailure::Provider(reason), 0)),
        );
        assert!(!is_model_unreachable_failure(&failure));
    }

    #[test]
    fn ladder_climbs_five_fifteen_thirty_then_waits_for_the_schedule() {
        let ladder = UnreachableRetryLadder::default();
        let now = at(1_800_000_000);
        let natural_next = now + TimeDuration::days(1);

        // No re-run is parked yet, so the outage starts at the first rung.
        let first = ladder.plan(true, None, natural_next, now);
        assert_eq!(
            first,
            RetryPlan::Scheduled(PlannedRetry {
                at: at(1_800_000_300),
                delay: TimeDuration::seconds(300),
                attempt: 1,
            })
        );
        let first_state = parked(first);
        assert_eq!(first_state.attempt, 1);
        assert_eq!(first_state.at, at(1_800_000_300));

        // Each failure of the parked re-run climbs one rung.
        let second = ladder.plan(true, Some(&first_state), natural_next, first_state.at);
        assert_eq!(
            second,
            RetryPlan::Scheduled(PlannedRetry {
                at: at(1_800_001_200),
                delay: TimeDuration::seconds(900),
                attempt: 2,
            })
        );
        let second_state = parked(second);
        let third = ladder.plan(true, Some(&second_state), natural_next, second_state.at);
        assert_eq!(
            third,
            RetryPlan::Scheduled(PlannedRetry {
                at: at(1_800_003_000),
                delay: TimeDuration::seconds(1800),
                attempt: 3,
            })
        );

        let third_state = parked(third);
        assert_eq!(
            ladder.plan(true, Some(&third_state), natural_next, third_state.at),
            RetryPlan::Exhausted { attempts: 3 }
        );

        // The next occurrence gets a fresh ladder when the outage persists.
        let fresh = ladder.plan(true, None, natural_next, at(1_800_003_000));
        assert_eq!(
            fresh,
            RetryPlan::Scheduled(PlannedRetry {
                at: at(1_800_003_300),
                delay: TimeDuration::seconds(300),
                attempt: 1,
            })
        );
    }

    #[test]
    fn ladder_yields_to_the_schedules_own_next_occurrence() {
        let ladder = UnreachableRetryLadder::default();
        let now = at(1_800_000_000);

        // A two-minute cadence beats the first rung: nothing is ever parked.
        let fast = ladder.plan(true, None, now + TimeDuration::minutes(2), now);
        assert_eq!(fast, RetryPlan::Skipped);

        // A ten-minute cadence beats the second rung, so the ladder cannot
        // climb past its first rung.
        let first = ladder.plan(true, None, now + TimeDuration::minutes(10), now);
        assert_eq!(
            first,
            RetryPlan::Scheduled(PlannedRetry {
                at: at(1_800_000_300),
                delay: TimeDuration::seconds(300),
                attempt: 1,
            })
        );
        let first_state = parked(first);
        let second = ladder.plan(true, Some(&first_state), at(1_800_000_600), first_state.at);
        assert_eq!(second, RetryPlan::Skipped);
    }

    #[test]
    fn paused_jobs_and_a_disabled_ladder_never_park_a_rerun() {
        let now = at(1_800_000_000);
        let natural_next = now + TimeDuration::days(1);
        let first = UnreachableRetryLadder::default().plan(true, None, natural_next, now);
        assert_eq!(
            first,
            RetryPlan::Scheduled(PlannedRetry {
                at: at(1_800_000_300),
                delay: TimeDuration::seconds(300),
                attempt: 1
            })
        );

        // A paused job keeps whatever rung it reached; the planner parks nothing.
        let state = parked(first);
        assert_eq!(
            UnreachableRetryLadder::default().plan(false, Some(&state), natural_next, state.at),
            RetryPlan::Skipped
        );
        assert_eq!(
            UnreachableRetryLadder::default().plan(false, None, natural_next, now),
            RetryPlan::Skipped
        );

        let disabled = UnreachableRetryLadder::new(false);
        assert_eq!(
            disabled.plan(true, Some(&state), natural_next, state.at),
            RetryPlan::Skipped
        );
        assert_eq!(
            disabled.plan(true, None, natural_next, now),
            RetryPlan::Skipped
        );
    }

    #[test]
    fn parked_state_reads_a_persisted_row_and_rejects_rows_without_a_rerun() {
        let retry_at = at(1_800_000_300);
        let state = UnreachableRetryState::from_record(&record(2, Some(retry_at))).unwrap();
        assert_eq!(state.attempt, 2);
        assert_eq!(state.at, retry_at);
        assert!(state.parks(retry_at));
        assert!(!state.parks(at(1_800_000_000)));

        // A row without an instant, or with a count that is not a natural
        // number, parks nothing.
        assert_eq!(UnreachableRetryState::from_record(&record(1, None)), None);
        assert_eq!(
            UnreachableRetryState::from_record(&record(-1, Some(retry_at))),
            None
        );

        let parked = UnreachableRetryState::parked(PlannedRetry {
            at: retry_at,
            delay: TimeDuration::seconds(300),
            attempt: 1,
        });
        assert_eq!(parked.attempt, 1);
        assert_eq!(parked.at, retry_at);
    }

    #[test]
    fn retry_unreachable_is_on_unless_the_cron_section_disables_it() {
        assert!(retry_enabled(None));
        assert!(retry_enabled(Some(&CronConfig::default())));
        let disabled = CronConfig {
            retry_unreachable: false,
            ..CronConfig::default()
        };
        assert!(!retry_enabled(Some(&disabled)));
    }
}
