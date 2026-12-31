//! Zero-external-cron-dependency schedule parsing and persistent job execution
//! for the Hermes Agent Rust workspace.

#![forbid(unsafe_code)]

pub mod credit_hold_turn_outcome_and_login_preview_parity;
pub mod delivery;
pub mod dst_schedule;
pub mod expr;
pub mod external;
pub mod named_thread_session_seeding;
pub mod natural;
pub mod plugin_sdk;
pub mod redelivery;
pub mod routine_offer;
pub mod scheduler;
pub mod session_events;
pub mod session_notes;
pub mod skill_prompt;
pub mod store;
pub mod unreachable_retry;

pub use delivery::{
    DEFAULT_MAX_ATTEMPTS, DeliveryFuture, DeliveryItem, DeliveryOutcome, DeliveryPresentation,
    DeliveryQueue, DeliverySink, DeliveryStatusSummary, FAILURE_METADATA_HEADROOM_BYTES,
    FlushReport, MAX_DEAD_LETTERS, MAX_DELIVERY_ATTEMPTS, MAX_DELIVERY_FILE_BYTES,
    MAX_DELIVERY_PAYLOAD_BYTES, MAX_ENQUEUE_SNAPSHOT_BYTES, MAX_PENDING_DELIVERIES,
};
pub use expr::CronExpr;
pub use external::{
    MAX_TICKER_ERROR_CHARS, TICKER_ERROR_FILE, TICKER_FRESHNESS_SECONDS, TICKER_HEARTBEAT_FILE,
    TICKER_INTERVAL_SECONDS, clear_ticker_error, configured_cron_provider,
    configured_profile_count, is_builtin_provider_name, record_ticker_error,
    record_ticker_error_at, record_ticker_heartbeat, record_ticker_heartbeat_at,
    ticker_age_is_fresh, ticker_heartbeat_age, ticker_heartbeat_age_at, ticker_last_error,
    ticker_last_error_at, uses_external_scheduler, uses_external_scheduler_at_home,
    uses_external_scheduler_for,
};
pub use named_thread_session_seeding::*;
pub use natural::parse_schedule_input;
pub use plugin_sdk::{
    COMPLETED_RETENTION_DAYS, CronBackendError, CronCreateOptions, CronServiceError,
    CronServiceResult, MemoryCronBackend, PluginCronBackend, PluginCronJob, PluginCronService,
    StandaloneSendResult,
};
pub use redelivery::{
    MAX_LEDGER_ENTRIES, RedeliverySettlement, RunDeliveryCoverage, SettlementDeliverySink,
    StateStoreRedeliverySettlement, run_delivery_coverage,
};
pub use routine_offer::{
    MAX_ROUTINE_OFFER_SESSIONS, ROUTINE_OFFER_MAX_ASKS, RoutineOfferLedger, RoutineOfferState,
    shared_routine_offer_ledger,
};
pub use scheduler::{
    CronScheduler, CronSpreadConfig, DEFAULT_JOB_TIMEOUT, JobDispatchResult, JobExecutor,
    JobFuture, MAX_CRON_SPREAD_SECS, MissedRunPolicy, cron_spread_offset_secs, effective_due_at,
    validate_cron_spread_secs, validate_platform_charset, validate_target_format,
};
pub use session_events::{
    CronAgentStreams, CronDisplayConfig, CronSessionEventHost, CronSessionEventWire,
    CronSessionExecution, LiveCronSession, SessionEventAuthority, SessionEventKind,
    wire_cron_session_events,
};
pub use skill_prompt::{
    CronJobPromptError, CronSkillPromptEntry, CronSkillPromptError, CronUserPromptError,
    MAX_CRON_SKILL_CONTENT_BYTES, MAX_CRON_SKILL_ENTRIES, SKILL_DIR_NOTE, prepare_cron_user_prompt,
    render_cron_job_prompt, render_cron_skill_parts, render_stored_cron_job_prompt,
    strip_cron_prompt_invisibles,
};
pub use store::{
    CronJobRecord, CronStore, JobStore, SkillRefRewrite, SkillRefRewriteReport,
    normalize_skill_refs, resolve_update_delivery, rewrite_skill_refs, rewrite_skill_refs_with,
};
pub use unreachable_retry::{
    DEFAULT_TURN_ERROR, FailedTurn, FailedTurnError, FailureReason, PlannedRetry,
    RETRY_DELAYS_SECONDS, RetryPlan, TRANSIENT_REASONS, TurnFailure, UnreachableRetryLadder,
    UnreachableRetryState, failed_turn_error, is_model_unreachable_failure, retry_enabled,
};

/// Crate version string.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use hermes_storage::{CronJobRecord, StateStore};
    use time::{Date, Month, OffsetDateTime, Time};

    use super::*;

    fn utc(year: i32, month: u8, day: u8, hour: u8, minute: u8) -> OffsetDateTime {
        OffsetDateTime::new_utc(
            Date::from_calendar_date(year, Month::try_from(month).unwrap(), day).unwrap(),
            Time::from_hms(hour, minute, 0).unwrap(),
        )
    }

    #[tokio::test]
    async fn tick_once_records_malformed_job_and_runs_healthy_jobs() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = CronScheduler::new(store.clone(), 2, MissedRunPolicy::RunOnce).unwrap();
        let now = utc(2026, 12, 12, 10, 0);
        let mut healthy = scheduler
            .create_job("healthy", "* * * * *", "do useful work", "test", None)
            .unwrap();
        healthy.next_run_at = Some(now);
        store.upsert_cron_job(&healthy).unwrap();
        let malformed = CronJobRecord {
            id: "malformed".to_owned(),
            name: "malformed".to_owned(),
            schedule: "99 99 * * *".to_owned(),
            prompt: "must not run".to_owned(),
            platform: "test".to_owned(),
            target: None,
            enabled: true,
            next_run_at: Some(now),
            last_run_at: None,
            last_status: None,
            created_at: now,
        };
        store.upsert_cron_job(&malformed).unwrap();

        let calls = Arc::new(AtomicUsize::new(0));
        let observed = calls.clone();
        let executor = move |job: CronJobRecord| -> JobFuture<'static> {
            observed.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move {
                Ok(JobDispatchResult {
                    ok: true,
                    summary: format!("ran {}", job.id),
                    ..JobDispatchResult::default()
                })
            })
        };
        let runs = scheduler.tick_once(now, &executor).await.unwrap();

        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(runs.len(), 2);
        assert!(
            runs.iter()
                .any(|run| run.job_id == healthy.id && run.status == "success")
        );
        let failed = runs.iter().find(|run| run.job_id == malformed.id).unwrap();
        assert_eq!(failed.status, "failed");
        assert!(failed.summary.contains("invalid stored cron schedule"));
        assert_eq!(store.list_cron_runs(&malformed.id, 10).unwrap().len(), 1);
        assert_eq!(store.list_cron_runs(&healthy.id, 10).unwrap().len(), 1);

        let updated_malformed = store.get_cron_job(&malformed.id).unwrap().unwrap();
        assert_eq!(updated_malformed.next_run_at, None);
        assert_eq!(updated_malformed.last_run_at, Some(now));
        assert_eq!(updated_malformed.last_status.as_deref(), Some("failed"));
        let updated_healthy = store.get_cron_job(&healthy.id).unwrap().unwrap();
        assert!(updated_healthy.next_run_at > Some(now));
        assert_eq!(updated_healthy.last_status.as_deref(), Some("success"));
    }
}
