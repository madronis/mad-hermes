#![forbid(unsafe_code)]
//! Grounded integration tests for the automatic re-run ladder of an unreachable model.
//!
//! Port of upstream `tests/cron/test_unreachable_retry.py` onto the Rust
//! scheduler, which fires jobs through [`CronScheduler::tick_once`], keeps
//! the parked re-run in the job's persisted `next_run_at`, and keeps the
//! ladder state itself in one `cron_unreachable_retries` row per job:
//!
//! * `test_unreachable_failure_pulls_next_run_earlier_then_ladder_exhausts`
//!   and `test_failed_turn_with_transient_provider_verdict_enters_ladder`
//!   drive the scheduler and check the persisted `next_run_at`;
//! * `test_will_retry_mirrors_plan_retry_yield` is the schedule-yield case;
//! * `test_reaching_the_model_resets_ladder_and_oneshots_never_retry` is the
//!   reset case, with a manual run-now standing in for the excluded one-shot,
//!   because every schedule this scheduler stores is a recurring expression;
//! * `test_ladder_reruns_do_not_spend_extra_repeat_budget` has no counterpart:
//!   the Rust job record carries no finite `repeat` budget to protect.
//!
//! The durable ladder state adds cases upstream has no need for, because its
//! state lives on the job record itself: a scheduler that restarts resumes
//! the ladder at the next rung, and a parked re-run never outlives the job
//! or the occurrence it was planned for.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use hermes_core::{CronConfig, HermesError};
use hermes_cron::{
    CronScheduler, DEFAULT_TURN_ERROR, DeliveryQueue, FailedTurn, FailureReason, JobDispatchResult,
    JobExecutor, JobFuture, MissedRunPolicy, RETRY_DELAYS_SECONDS, TurnFailure,
};
use hermes_storage::{CronJobRecord, CronUnreachableRetryRecord, StateStore};
use serde_json::json;
use time::{Date, Duration as TimeDuration, Month, OffsetDateTime, PrimitiveDateTime, Time};

const DAILY_AT_THREE: &str = "0 3 * * *";

fn must<T, E: std::fmt::Debug>(result: Result<T, E>, what: &str) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("{what}: {error:?}"),
    }
}

fn must_some<T>(value: Option<T>, what: &str) -> T {
    match value {
        Some(value) => value,
        None => panic!("{what}"),
    }
}

fn utc(year: i32, month: u8, day: u8, hour: u8, minute: u8) -> OffsetDateTime {
    let date = must(
        Date::from_calendar_date(year, must(Month::try_from(month), "month"), day),
        "calendar date",
    );
    let time = must(Time::from_hms(hour, minute, 0), "clock time");
    PrimitiveDateTime::new(date, time).assume_utc()
}

fn failed_turn(class: TurnFailure, completed_model_calls: u64) -> JobDispatchResult {
    JobDispatchResult {
        ok: false,
        summary: "HTTP 500: boom".to_owned(),
        failure: Some(FailedTurn {
            class,
            completed_model_calls,
        }),
    }
}

fn outage(reason: FailureReason) -> JobDispatchResult {
    failed_turn(TurnFailure::Provider(reason), 0)
}

fn unclassified_failure() -> JobDispatchResult {
    JobDispatchResult {
        ok: false,
        summary: "agent error".to_owned(),
        failure: None,
    }
}

fn success() -> JobDispatchResult {
    JobDispatchResult {
        ok: true,
        summary: "completed".to_owned(),
        failure: None,
    }
}

/// An executor that answers each fire with the next scripted outcome and keeps
/// answering with the last one once the script runs out.
fn scripted(outcomes: Vec<JobDispatchResult>) -> Arc<dyn JobExecutor> {
    let calls = Arc::new(AtomicUsize::new(0));
    Arc::new(move |_job: CronJobRecord| -> JobFuture<'static> {
        let call = calls.fetch_add(1, Ordering::SeqCst);
        let outcome = outcomes
            .get(call)
            .or_else(|| outcomes.last())
            .cloned()
            .unwrap_or_default();
        Box::pin(async move { Ok(outcome) })
    })
}

fn scheduler(store: &Arc<StateStore>) -> CronScheduler {
    must(
        CronScheduler::new(Arc::clone(store), 2, MissedRunPolicy::RunOnce),
        "scheduler",
    )
}

/// Create a job and make its stored occurrence due at `due_at`.
fn due_job(
    store: &StateStore,
    scheduler: &CronScheduler,
    name: &str,
    schedule: &str,
    due_at: OffsetDateTime,
) -> CronJobRecord {
    let mut job = must(
        scheduler.create_job(name, schedule, "summarize the day", "test", None),
        "create job",
    );
    job.next_run_at = Some(due_at);
    must(store.upsert_cron_job(&job), "mark job due");
    job
}

fn mark_due(store: &StateStore, id: &str, due_at: OffsetDateTime) {
    let mut job = must_some(must(store.get_cron_job(id), "load job"), "job was deleted");
    job.next_run_at = Some(due_at);
    must(store.upsert_cron_job(&job), "mark job due");
}

fn next_run(store: &StateStore, id: &str) -> OffsetDateTime {
    let job = must_some(must(store.get_cron_job(id), "load job"), "job was deleted");
    match job.next_run_at {
        Some(at) => at,
        None => panic!("job {id} has no next occurrence"),
    }
}

/// Fire every due job at `now` and return when the single run settled.
async fn settle(
    scheduler: &CronScheduler,
    executor: &dyn JobExecutor,
    now: OffsetDateTime,
) -> OffsetDateTime {
    let runs = must(scheduler.tick_once(now, executor).await, "tick");
    match runs.first().and_then(|run| run.finished_at) {
        Some(finished_at) if runs.len() == 1 => finished_at,
        _ => panic!("expected exactly one settled run, got {runs:?}"),
    }
}

fn disabled_ladder() -> CronConfig {
    must(
        serde_json::from_value(json!({"retry_unreachable": false})),
        "disabled cron config",
    )
}

#[tokio::test]
async fn transient_outage_pulls_next_run_earlier_then_the_ladder_exhausts() {
    let store = Arc::new(must(StateStore::open_in_memory(), "store"));
    let scheduler = scheduler(&store);
    let now = utc(2026, 12, 28, 12, 0);
    let natural_next = utc(2026, 12, 29, 3, 0);
    let job = due_job(&store, &scheduler, "nightly report", DAILY_AT_THREE, now);
    let executor = scripted(vec![outage(FailureReason::ServerError)]);

    // Each failure parks the next rung of the ladder, far before the daily occurrence.
    let mut fire_at = now;
    for (index, delay) in RETRY_DELAYS_SECONDS.iter().enumerate() {
        let settled = settle(&scheduler, executor.as_ref(), fire_at).await;
        assert_eq!(
            next_run(&store, &job.id),
            settled + TimeDuration::seconds(*delay)
        );
        let runs = must(store.list_cron_runs(&job.id, 10), "list runs");
        assert_eq!(runs.len(), index + 1, "every failed run is recorded");
        assert_eq!(runs[0].status, "failed");
        assert_eq!(
            runs[0].summary, "HTTP 500: boom",
            "the failure text is unchanged"
        );
        assert_eq!(
            must(store.get_cron_job(&job.id), "load job").map(|job| job.last_status),
            Some(Some("failed".to_owned()))
        );
        fire_at = next_run(&store, &job.id);
    }
    assert_eq!(RETRY_DELAYS_SECONDS, [300, 900, 1800]);

    // Ladder exhausted: the next unreachable failure keeps the natural schedule.
    settle(&scheduler, executor.as_ref(), fire_at).await;
    assert_eq!(next_run(&store, &job.id), natural_next);
    assert_eq!(
        must(store.list_cron_runs(&job.id, 10), "list runs").len(),
        RETRY_DELAYS_SECONDS.len() + 1
    );
}

#[tokio::test]
async fn overloaded_timeout_and_network_failures_ride_the_same_ladder() {
    let failures = [
        outage(FailureReason::Overloaded),
        outage(FailureReason::Timeout),
        failed_turn(TurnFailure::Network, 0),
    ];
    for failure in failures {
        let store = Arc::new(must(StateStore::open_in_memory(), "store"));
        let scheduler = scheduler(&store);
        let now = utc(2026, 12, 28, 12, 0);
        let job = due_job(&store, &scheduler, "nightly report", DAILY_AT_THREE, now);
        let executor = scripted(vec![failure.clone()]);
        let settled = settle(&scheduler, executor.as_ref(), now).await;
        assert_eq!(
            next_run(&store, &job.id),
            settled + TimeDuration::seconds(300),
            "{failure:?} must park the first rung"
        );
    }
}

#[tokio::test]
async fn refusals_and_completed_calls_never_ride_the_ladder() {
    let refusals = [
        (FailureReason::RateLimit, 0),
        (FailureReason::Auth, 0),
        (FailureReason::AuthPermanent, 0),
        (FailureReason::Billing, 0),
        (FailureReason::FormatError, 0),
        (FailureReason::PayloadTooLarge, 0),
        (FailureReason::ContentPolicyBlocked, 0),
        (FailureReason::Unknown, 0),
        // A reply already came back, so the run may have acted on it.
        (FailureReason::ServerError, 1),
        (FailureReason::Overloaded, 2),
    ];
    for (reason, completed_model_calls) in refusals {
        let store = Arc::new(must(StateStore::open_in_memory(), "store"));
        let scheduler = scheduler(&store);
        let now = utc(2026, 12, 28, 12, 0);
        let natural_next = utc(2026, 12, 29, 3, 0);
        let job = due_job(&store, &scheduler, "nightly report", DAILY_AT_THREE, now);
        let executor = scripted(vec![failed_turn(
            TurnFailure::Provider(reason),
            completed_model_calls,
        )]);
        let settled = settle(&scheduler, executor.as_ref(), now).await;
        assert_eq!(
            next_run(&store, &job.id),
            natural_next,
            "{reason:?} must wait"
        );
        assert!(settled >= now);
        let runs = must(store.list_cron_runs(&job.id, 10), "list runs");
        assert_eq!(runs.len(), 1, "{reason:?} is recorded as one failed run");
        assert_eq!(runs[0].status, "failed");
    }
}

#[tokio::test]
async fn unclassified_failures_keep_the_schedule() {
    let store = Arc::new(must(StateStore::open_in_memory(), "store"));
    let scheduler = scheduler(&store);
    let now = utc(2026, 12, 28, 12, 0);
    let natural_next = utc(2026, 12, 29, 3, 0);
    let job = due_job(&store, &scheduler, "nightly report", DAILY_AT_THREE, now);
    let executor = scripted(vec![unclassified_failure()]);
    settle(&scheduler, executor.as_ref(), now).await;
    assert_eq!(next_run(&store, &job.id), natural_next);

    // A failure without text of its own is reported with the default turn error.
    let executor = scripted(Vec::new());
    mark_due(&store, &job.id, now);
    settle(&scheduler, executor.as_ref(), now).await;
    let runs = must(store.list_cron_runs(&job.id, 10), "list runs");
    assert_eq!(runs[0].summary, DEFAULT_TURN_ERROR);
}

#[tokio::test]
async fn ladder_yields_to_the_jobs_own_sooner_occurrence() {
    // A two-minute cadence beats the first rung, so nothing is ever parked.
    let store = Arc::new(must(StateStore::open_in_memory(), "store"));
    let scheduler = scheduler(&store);
    let now = utc(2026, 12, 28, 12, 0);
    let fast = due_job(&store, &scheduler, "fast poll", "*/2 * * * *", now);
    let executor = scripted(vec![outage(FailureReason::ServerError)]);
    settle(&scheduler, executor.as_ref(), now).await;
    assert_eq!(next_run(&store, &fast.id), now + TimeDuration::minutes(2));

    // A ten-minute cadence beats the second rung, so the ladder can never
    // climb past its first rung: the next failure waits for the schedule.
    let store = Arc::new(must(StateStore::open_in_memory(), "store"));
    let mid_scheduler = self::scheduler(&store);
    let mid = due_job(
        &store,
        &mid_scheduler,
        "ten minute sync",
        "*/10 * * * *",
        now,
    );
    let first = settle(&mid_scheduler, executor.as_ref(), now).await;
    let retry_at = first + TimeDuration::seconds(300);
    assert_eq!(next_run(&store, &mid.id), retry_at);
    settle(&mid_scheduler, executor.as_ref(), retry_at).await;
    assert_eq!(next_run(&store, &mid.id), now + TimeDuration::minutes(10));
}

#[tokio::test]
async fn reaching_the_model_resets_the_ladder() {
    let store = Arc::new(must(StateStore::open_in_memory(), "store"));
    let scheduler = scheduler(&store);
    let now = utc(2026, 12, 28, 12, 0);
    let job = due_job(&store, &scheduler, "nightly report", DAILY_AT_THREE, now);

    // The first failure parks the first rung.
    let executor = scripted(vec![outage(FailureReason::ServerError), success()]);
    let settled = settle(&scheduler, executor.as_ref(), now).await;
    let retry_at = settled + TimeDuration::seconds(300);
    assert_eq!(next_run(&store, &job.id), retry_at);

    // The re-run reaches the model and succeeds: the ladder resets and the
    // job stays on its natural schedule.
    settle(&scheduler, executor.as_ref(), retry_at).await;
    assert_eq!(next_run(&store, &job.id), utc(2026, 12, 29, 3, 0));
    assert_eq!(
        must(store.list_cron_runs(&job.id, 10), "list runs")[0].status,
        "success"
    );

    // A later outage starts again at the first rung, not the second.
    mark_due(&store, &job.id, retry_at + TimeDuration::minutes(5));
    let executor = scripted(vec![outage(FailureReason::ServerError)]);
    let later = settle(
        &scheduler,
        executor.as_ref(),
        retry_at + TimeDuration::minutes(5),
    )
    .await;
    assert_eq!(
        next_run(&store, &job.id),
        later + TimeDuration::seconds(300)
    );
}

#[tokio::test]
async fn a_non_transient_failure_resets_the_ladder() {
    let store = Arc::new(must(StateStore::open_in_memory(), "store"));
    let scheduler = scheduler(&store);
    let now = utc(2026, 12, 28, 12, 0);
    let job = due_job(&store, &scheduler, "nightly report", DAILY_AT_THREE, now);
    let executor = scripted(vec![
        outage(FailureReason::ServerError),
        outage(FailureReason::Auth),
        outage(FailureReason::ServerError),
    ]);

    let settled = settle(&scheduler, executor.as_ref(), now).await;
    let retry_at = settled + TimeDuration::seconds(300);
    assert_eq!(next_run(&store, &job.id), retry_at);

    // The re-run fails for a reason that never rides the ladder: the schedule
    // stands and the parked attempt is dropped.
    settle(&scheduler, executor.as_ref(), retry_at).await;
    assert_eq!(next_run(&store, &job.id), utc(2026, 12, 29, 3, 0));

    mark_due(&store, &job.id, retry_at + TimeDuration::minutes(5));
    let later = settle(
        &scheduler,
        executor.as_ref(),
        retry_at + TimeDuration::minutes(5),
    )
    .await;
    assert_eq!(
        next_run(&store, &job.id),
        later + TimeDuration::seconds(300),
        "the next outage starts at the first rung"
    );
}

#[tokio::test]
async fn manual_runs_never_ride_the_ladder_and_reset_it() {
    let store = Arc::new(must(StateStore::open_in_memory(), "store"));
    let scheduler = scheduler(&store);
    let now = utc(2026, 12, 28, 12, 0);
    let job = due_job(&store, &scheduler, "nightly report", DAILY_AT_THREE, now);

    // A scheduled outage parks the first rung.
    let executor = scripted(vec![outage(FailureReason::ServerError)]);
    let settled = settle(&scheduler, executor.as_ref(), now).await;
    let retry_at = settled + TimeDuration::seconds(300);
    assert_eq!(next_run(&store, &job.id), retry_at);

    // A manual run-now that fails the same way keeps the parked re-run and
    // does not move the schedule, and its outcome resets the ladder.
    let manual = must(
        scheduler
            .run_job_now(
                &job.id,
                retry_at + TimeDuration::seconds(1),
                executor.as_ref(),
            )
            .await,
        "manual run",
    );
    assert_eq!(manual.status, "failed");
    assert_eq!(next_run(&store, &job.id), retry_at);

    // The parked re-run fails in turn: without the reset it would be the second
    // rung of the earlier attempt, but the ladder starts over at the first.
    let parked = settle(&scheduler, executor.as_ref(), retry_at).await;
    assert_eq!(
        next_run(&store, &job.id),
        parked + TimeDuration::seconds(300)
    );
}

#[tokio::test]
async fn a_disabled_ladder_never_reruns() {
    let store = Arc::new(must(StateStore::open_in_memory(), "store"));
    let result = CronScheduler::new(Arc::clone(&store), 2, MissedRunPolicy::RunOnce)
        .map(|scheduler| scheduler.with_cron_config(&disabled_ladder()));
    let scheduler = must(result, "scheduler");
    let now = utc(2026, 12, 28, 12, 0);
    let job = due_job(&store, &scheduler, "nightly report", DAILY_AT_THREE, now);
    let executor = scripted(vec![outage(FailureReason::ServerError)]);
    settle(&scheduler, executor.as_ref(), now).await;
    assert_eq!(next_run(&store, &job.id), utc(2026, 12, 29, 3, 0));
    assert_eq!(
        must(store.list_cron_runs(&job.id, 10), "list runs")[0].status,
        "failed"
    );
}

#[tokio::test]
async fn failure_notice_is_held_while_a_rerun_is_pending() {
    let directory = must(tempfile::tempdir(), "queue directory");
    let queue = Arc::new(must(
        DeliveryQueue::open(directory.path()),
        "delivery queue",
    ));
    let store = Arc::new(must(StateStore::open_in_memory(), "store"));
    let scheduler = scheduler(&store).with_delivery_queue(Arc::clone(&queue));
    let now = utc(2026, 12, 28, 12, 0);
    let mut job = due_job(&store, &scheduler, "nightly report", DAILY_AT_THREE, now);
    job.target = Some("sess-1".to_owned());
    must(store.upsert_cron_job(&job), "set target");
    let executor = scripted(vec![outage(FailureReason::ServerError)]);

    let mut fire_at = now;
    for _ in RETRY_DELAYS_SECONDS {
        settle(&scheduler, executor.as_ref(), fire_at).await;
        assert_eq!(
            must(queue.status(), "queue status").pending,
            0,
            "the interim failure notice is held"
        );
        fire_at = next_run(&store, &job.id);
    }

    // The ladder ran out, so the last failure is reported.
    settle(&scheduler, executor.as_ref(), fire_at).await;
    let status = must(queue.status(), "queue status");
    assert_eq!(status.pending, 1);
    let pending = must(queue.pending(), "pending deliveries");
    assert_eq!(pending[0].payload, "HTTP 500: boom");
}

/// The ladder row a job has parked, or `None` while no re-run is pending.
fn parked_retry(store: &StateStore, id: &str) -> Option<CronUnreachableRetryRecord> {
    must(
        store.load_cron_unreachable_retry(id),
        "load the ladder state",
    )
}

/// The ladder row a job has parked; fails when no re-run is pending.
fn must_be_parked(store: &StateStore, id: &str) -> CronUnreachableRetryRecord {
    must(
        parked_retry(store, id).ok_or("no re-run is parked"),
        "ladder state",
    )
}

fn attempt_of(store: &StateStore, id: &str) -> Option<i64> {
    parked_retry(store, id).map(|row| row.attempt)
}

#[tokio::test]
async fn a_scheduler_restart_resumes_the_ladder_at_the_next_rung() {
    let directory = must(tempfile::tempdir(), "queue directory");
    let queue = Arc::new(must(
        DeliveryQueue::open(directory.path()),
        "delivery queue",
    ));
    let store = Arc::new(must(StateStore::open_in_memory(), "store"));
    let now = utc(2026, 12, 28, 12, 0);
    let natural_next = utc(2026, 12, 29, 3, 0);
    let executor = scripted(vec![outage(FailureReason::ServerError)]);

    // The first scheduler parks the first two rungs: 5 minutes, then 15.
    let first_scheduler = scheduler(&store).with_delivery_queue(Arc::clone(&queue));
    let mut job = due_job(
        &store,
        &first_scheduler,
        "nightly report",
        DAILY_AT_THREE,
        now,
    );
    job.target = Some("sess-1".to_owned());
    must(store.upsert_cron_job(&job), "set target");
    let mut fire_at = now;
    for (index, delay) in RETRY_DELAYS_SECONDS.iter().enumerate().take(2) {
        let settled = settle(&first_scheduler, executor.as_ref(), fire_at).await;
        let retry_at = settled + TimeDuration::seconds(*delay);
        assert_eq!(next_run(&store, &job.id), retry_at);
        let parked = must_be_parked(&store, &job.id);
        assert_eq!(
            parked.attempt,
            must(i64::try_from(index + 1), "attempt fits the column")
        );
        assert_eq!(parked.next_retry_at, Some(retry_at));
        assert_eq!(parked.natural_next_run_at, Some(natural_next));
        fire_at = retry_at;
    }
    assert_eq!(
        must(queue.status(), "queue status").pending,
        0,
        "the interim failure notices are held"
    );

    // A brand-new scheduler on the same store knows nothing about the first
    // one and still climbs to the third rung (30 minutes) for the next
    // failure instead of starting over at the first.
    drop(first_scheduler);
    let second_scheduler = scheduler(&store).with_delivery_queue(Arc::clone(&queue));
    let settled = settle(&second_scheduler, executor.as_ref(), fire_at).await;
    assert_eq!(
        next_run(&store, &job.id),
        settled + TimeDuration::seconds(RETRY_DELAYS_SECONDS[2])
    );
    assert_eq!(attempt_of(&store, &job.id), Some(3));
    assert_eq!(
        must(queue.status(), "queue status").pending,
        0,
        "the interim failure notice is still held"
    );

    // The fourth failure exhausts the ladder: the final failure notice is
    // delivered and the parked attempt is gone.
    settle(
        &second_scheduler,
        executor.as_ref(),
        next_run(&store, &job.id),
    )
    .await;
    assert_eq!(next_run(&store, &job.id), natural_next);
    assert_eq!(parked_retry(&store, &job.id), None);
    let status = must(queue.status(), "queue status");
    assert_eq!(status.pending, 1);
    let pending = must(queue.pending(), "pending deliveries");
    assert_eq!(pending[0].payload, "HTTP 500: boom");
    assert_eq!(
        must(store.list_cron_runs(&job.id, 10), "list runs").len(),
        4,
        "every failed run is recorded exactly once"
    );
}

#[tokio::test]
async fn a_parked_rerun_never_outlives_its_job() {
    let store = Arc::new(must(StateStore::open_in_memory(), "store"));
    let scheduler = scheduler(&store);
    let now = utc(2026, 12, 28, 12, 0);
    let executor = scripted(vec![outage(FailureReason::ServerError)]);

    // Deleting a job drops the re-run it had parked with it.
    let deleted = due_job(&store, &scheduler, "deleted report", DAILY_AT_THREE, now);
    settle(&scheduler, executor.as_ref(), now).await;
    assert_eq!(attempt_of(&store, &deleted.id), Some(1));
    assert!(must(scheduler.delete_job(&deleted.id), "delete job"));
    assert_eq!(parked_retry(&store, &deleted.id), None);
}

#[tokio::test]
async fn a_stale_completion_never_deletes_a_newer_claims_parked_retry() {
    let store = Arc::new(must(StateStore::open_in_memory(), "store"));
    let scheduler = scheduler(&store);
    let now = utc(2026, 12, 28, 12, 0);
    let natural_next = utc(2026, 12, 29, 3, 0);
    let newer_retry_at = utc(2026, 12, 29, 3, 5);
    let job = due_job(&store, &scheduler, "stale report", DAILY_AT_THREE, now);

    let during_run = Arc::clone(&store);
    let newer_claim: Arc<dyn JobExecutor> =
        Arc::new(move |job: CronJobRecord| -> JobFuture<'static> {
            let store = Arc::clone(&during_run);
            Box::pin(async move {
                // A newer claim takes the occurrence this stale run already
                // moved the job to and parks its own durable retry there.
                assert!(
                    must(
                        store.park_cron_unreachable_retry(
                            &job.id,
                            natural_next,
                            natural_next,
                            &CronUnreachableRetryRecord {
                                job_id: job.id.clone(),
                                attempt: 2,
                                next_retry_at: Some(newer_retry_at),
                                natural_next_run_at: Some(natural_next),
                                updated_at: natural_next,
                            },
                        ),
                        "park the newer claim's retry",
                    ),
                    "the newer claim owns the occurrence and parks its retry"
                );
                Ok(outage(FailureReason::ServerError))
            })
        });

    let runs = must(scheduler.tick_once(now, newer_claim.as_ref()).await, "tick");
    assert_eq!(runs.len(), 0, "a stale completion records no run");

    // The stale completion lost its generation check, so it must leave the
    // newer claim's row and the pulled occurrence exactly as committed.
    let preserved = must_be_parked(&store, &job.id);
    assert_eq!(preserved.attempt, 2);
    assert_eq!(preserved.next_retry_at, Some(newer_retry_at));
    assert_eq!(
        next_run(&store, &job.id),
        newer_retry_at,
        "the newer claim's parked occurrence stands"
    );
}

#[tokio::test]
async fn an_edited_schedule_starts_the_ladder_over_instead_of_inheriting_the_parked_attempt() {
    let store = Arc::new(must(StateStore::open_in_memory(), "store"));
    let scheduler = scheduler(&store);
    let now = utc(2026, 12, 28, 12, 0);
    let job = due_job(&store, &scheduler, "nightly report", DAILY_AT_THREE, now);
    let executor = scripted(vec![outage(FailureReason::ServerError)]);

    let settled = settle(&scheduler, executor.as_ref(), now).await;
    let retry_at = settled + TimeDuration::seconds(300);
    assert_eq!(next_run(&store, &job.id), retry_at);
    assert_eq!(attempt_of(&store, &job.id), Some(1));

    // The job is rescheduled while its re-run is parked, the way the cron tool
    // reschedules it: the expression changes and the next occurrence is
    // recomputed.
    let mut edited = must_some(
        must(store.get_cron_job(&job.id), "load job"),
        "job was deleted",
    );
    edited.schedule = "0 4 * * *".to_owned();
    let later = retry_at + TimeDuration::minutes(5);
    edited.next_run_at = Some(later);
    must(store.upsert_cron_job(&edited), "reschedule");

    // The failure of the new occurrence starts at the first rung, not the
    // second rung the parked attempt would otherwise have reached.
    let settled = settle(&scheduler, executor.as_ref(), later).await;
    assert_eq!(
        next_run(&store, &job.id),
        settled + TimeDuration::seconds(300)
    );
    assert_eq!(attempt_of(&store, &job.id), Some(1));
}

#[tokio::test]
async fn pausing_and_resuming_a_job_drop_its_parked_rerun() {
    let store = Arc::new(must(StateStore::open_in_memory(), "store"));
    let scheduler = scheduler(&store);
    let now = utc(2026, 12, 28, 12, 0);
    let job = due_job(&store, &scheduler, "nightly report", DAILY_AT_THREE, now);
    let executor = scripted(vec![outage(FailureReason::ServerError)]);
    settle(&scheduler, executor.as_ref(), now).await;
    assert_eq!(attempt_of(&store, &job.id), Some(1));

    let paused = must(scheduler.set_enabled(&job.id, false), "pause job");
    assert!(!paused.enabled);
    assert_eq!(parked_retry(&store, &job.id), None);

    let resumed = must(scheduler.set_enabled(&job.id, true), "resume job");
    assert!(resumed.next_run_at.is_some());
    assert_eq!(parked_retry(&store, &job.id), None);
}

#[tokio::test]
async fn an_executor_error_keeps_the_schedule_and_leaves_the_run_unclassified() {
    let store = Arc::new(must(StateStore::open_in_memory(), "store"));
    let scheduler = scheduler(&store);
    let now = utc(2026, 12, 28, 12, 0);
    let natural_next = utc(2026, 12, 29, 3, 0);
    let job = due_job(&store, &scheduler, "nightly report", DAILY_AT_THREE, now);
    let failing: Arc<dyn JobExecutor> = Arc::new(|_job: CronJobRecord| -> JobFuture<'static> {
        Box::pin(async {
            Err(HermesError::Provider(
                "the provider failed without a verdict".to_owned(),
            ))
        })
    });

    // A plain error carries no verdict, so the run never rides the ladder.
    settle(&scheduler, failing.as_ref(), now).await;
    assert_eq!(next_run(&store, &job.id), natural_next);
    assert_eq!(parked_retry(&store, &job.id), None);
    let runs = must(store.list_cron_runs(&job.id, 10), "list runs");
    assert_eq!(runs.len(), 1);
    assert_eq!(runs[0].status, "failed");
    assert!(
        runs[0]
            .summary
            .contains("the provider failed without a verdict")
    );
}
