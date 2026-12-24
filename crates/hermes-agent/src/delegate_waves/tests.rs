use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use tokio::sync::{Notify, mpsc};

use super::*;

fn limits(
    lane_width: usize,
    max_tasks: usize,
    max_spend_micros: Option<u64>,
) -> DelegationFanoutLimits {
    DelegationFanoutLimits {
        lane_width,
        max_tasks,
        max_spend_micros,
    }
}

fn task(goal: &str, group: Option<&str>) -> FanoutTaskSpec {
    FanoutTaskSpec {
        goal: goal.to_owned(),
        group: group.map(str::to_owned),
        ..FanoutTaskSpec::default()
    }
}

fn manifest(tasks: Vec<FanoutTaskSpec>, fail_fast: bool) -> FanoutManifest {
    FanoutManifest {
        tasks,
        fail_fast,
        ..FanoutManifest::default()
    }
}

fn success(spend_micros: u64) -> FanoutWorkerOutcome {
    FanoutWorkerOutcome::new(FanoutTerminal::Completed("done".to_owned()), spend_micros)
}

async fn next_start(started: &mut mpsc::UnboundedReceiver<usize>) -> usize {
    started.recv().await.unwrap()
}

async fn wait_for_status(control: &FanoutControl, index: usize, expected: FanoutTaskStatus) {
    for _ in 0..64 {
        let roster = control.roster().await.unwrap();
        if roster[index].status == expected {
            return;
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    panic!("task {index} did not reach {expected:?}");
}

#[tokio::test]
async fn rolling_window_admits_only_freed_slots_in_task_order() {
    let active = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let releases: Vec<Arc<Notify>> = (0..4).map(|_| Arc::new(Notify::new())).collect();
    let (started_tx, mut started_rx) = mpsc::unbounded_channel();
    let call = spawn_fanout(
        manifest(
            (0..4)
                .map(|index| task(&format!("goal {index}"), None))
                .collect(),
            false,
        ),
        limits(2, 4, None),
        {
            let active = Arc::clone(&active);
            let peak = Arc::clone(&peak);
            let releases = releases.clone();
            move |context| {
                let active = Arc::clone(&active);
                let peak = Arc::clone(&peak);
                let releases = releases.clone();
                let started_tx = started_tx.clone();
                Ok(async move {
                    let index = context.task.task_index;
                    let now = active.fetch_add(1, Ordering::AcqRel).saturating_add(1);
                    peak.fetch_max(now, Ordering::AcqRel);
                    started_tx.send(index).unwrap();
                    releases[index].notified().await;
                    active.fetch_sub(1, Ordering::AcqRel);
                    success(0)
                })
            }
        },
    )
    .unwrap();
    assert_eq!(next_start(&mut started_rx).await, 0);
    assert_eq!(next_start(&mut started_rx).await, 1);
    assert!(started_rx.try_recv().is_err());
    let roster = call.control().roster().await.unwrap();
    assert_eq!(roster[2].status, FanoutTaskStatus::Queued);
    assert_eq!(roster[2].started_at, None);
    releases[0].notify_one();
    assert_eq!(next_start(&mut started_rx).await, 2);
    releases[1].notify_one();
    assert_eq!(next_start(&mut started_rx).await, 3);
    releases[2].notify_one();
    releases[3].notify_one();
    let outcome = call.join().await.unwrap();
    assert_eq!(outcome.results.len(), 4);
    assert!(outcome.results.iter().all(|result| {
        result.status == FanoutTaskStatus::Completed && result.summary.as_deref() == Some("done")
    }));
    assert_eq!(outcome.results[3].task_index, 3);
    assert_eq!(peak.load(Ordering::Acquire), 2);
    assert_eq!(active.load(Ordering::Acquire), 0);
}

#[tokio::test]
async fn queued_stop_by_id_never_constructs_the_child() {
    let release = Arc::new(Notify::new());
    let calls = Arc::new(AtomicUsize::new(0));
    let (started_tx, mut started_rx) = mpsc::unbounded_channel();
    let call = spawn_fanout(
        manifest(vec![task("first", None), task("second", None)], false),
        limits(1, 2, None),
        {
            let release = Arc::clone(&release);
            let calls = Arc::clone(&calls);
            move |context| {
                let release = Arc::clone(&release);
                let calls = Arc::clone(&calls);
                let started_tx = started_tx.clone();
                Ok(async move {
                    let index = context.task.task_index;
                    calls.fetch_add(1, Ordering::AcqRel);
                    started_tx.send(index).unwrap();
                    release.notified().await;
                    success(0)
                })
            }
        },
    )
    .unwrap();
    assert_eq!(next_start(&mut started_rx).await, 0);
    let control = call.control();
    let stopped = control
        .stop_by_id("task-1", "stop queued test")
        .await
        .unwrap();
    assert_eq!(stopped, FanoutStop::CancelledBeforeStart);
    let roster = control.roster().await.unwrap();
    assert_eq!(roster[1].status, FanoutTaskStatus::Cancelled);
    assert_eq!(roster[1].started_at, None);
    assert!(roster[1].not_started);
    assert_eq!(roster[1].reason.as_deref(), Some("stop queued test"));
    assert_eq!(calls.load(Ordering::Acquire), 1);
    assert_eq!(
        control.stop_by_id("task-1", "again").await.unwrap(),
        FanoutStop::AlreadySettled
    );
    release.notify_one();
    let outcome = call.join().await.unwrap();
    assert_eq!(outcome.results[1].status, FanoutTaskStatus::Cancelled);
    assert!(outcome.results[1].not_started);
}

#[tokio::test]
async fn fail_fast_cancels_group_and_preserves_other_groups() {
    let fail = Arc::new(Notify::new());
    let independent = Arc::new(Notify::new());
    let (started_tx, mut started_rx) = mpsc::unbounded_channel();
    let call = spawn_fanout(
        manifest(
            vec![
                task("trigger", Some("shared")),
                task("running sibling", Some("shared")),
                task("queued sibling", Some("shared")),
                task("independent", Some("other")),
            ],
            true,
        ),
        limits(2, 4, None),
        {
            let fail = Arc::clone(&fail);
            let independent = Arc::clone(&independent);
            move |context| {
                let fail = Arc::clone(&fail);
                let independent = Arc::clone(&independent);
                let started_tx = started_tx.clone();
                Ok(async move {
                    let index = context.task.task_index;
                    started_tx.send(index).unwrap();
                    match index {
                        0 => {
                            fail.notified().await;
                            FanoutWorkerOutcome::new(
                                FanoutTerminal::Failed("paid task failure".to_owned()),
                                400_000,
                            )
                        }
                        1 => {
                            let mut cancel = context.cancel.clone();
                            let _ = cancel.changed().await;
                            FanoutWorkerOutcome::new(
                                FanoutTerminal::Cancelled("group stopped".to_owned()),
                                0,
                            )
                        }
                        3 => {
                            independent.notified().await;
                            success(0)
                        }
                        _ => success(0),
                    }
                })
            }
        },
    )
    .unwrap();
    assert_eq!(next_start(&mut started_rx).await, 0);
    assert_eq!(next_start(&mut started_rx).await, 1);
    fail.notify_one();
    assert_eq!(next_start(&mut started_rx).await, 3);
    independent.notify_one();
    let outcome = call.join().await.unwrap();
    assert_eq!(outcome.fail_fast.unwrap().trigger_task_index, 0);
    assert_eq!(outcome.results[0].status, FanoutTaskStatus::Failed);
    assert_eq!(outcome.results[0].spend_micros, 400_000);
    assert_eq!(outcome.results[1].cancel_requested_by, Some(0));
    assert_eq!(outcome.results[2].status, FanoutTaskStatus::Cancelled);
    assert!(outcome.results[2].not_started);
    assert!(
        outcome.results[2]
            .error
            .as_deref()
            .unwrap()
            .contains("task 1")
    );
    assert_eq!(outcome.results[3].status, FanoutTaskStatus::Completed);
}

#[tokio::test]
async fn spend_ceiling_and_paid_startup_errors_gate_the_next_admission() {
    for startup_error in [false, true] {
        let calls = Arc::new(AtomicUsize::new(0));
        let call = spawn_fanout(
            manifest(vec![task("costly", None), task("queued", None)], false),
            limits(1, 2, Some(250_000)),
            {
                let calls = Arc::clone(&calls);
                move |context| {
                    calls.fetch_add(1, Ordering::AcqRel);
                    if startup_error {
                        context.charge_spend(250_000);
                        return Err(HermesError::Provider("startup failed".to_owned()));
                    }
                    Ok(async move {
                        context.charge_spend(250_000);
                        FanoutWorkerOutcome::new(
                            FanoutTerminal::Refused("paid backend refusal".to_owned()),
                            250_000,
                        )
                    })
                }
            },
        )
        .unwrap();
        let outcome = call.join().await.unwrap();
        assert_eq!(calls.load(Ordering::Acquire), 1);
        assert_eq!(outcome.total_spend_micros, 250_000);
        assert_eq!(outcome.results[1].status, FanoutTaskStatus::Cancelled);
        assert!(outcome.results[1].not_started);
        assert!(
            outcome.results[1]
                .error
                .as_deref()
                .unwrap()
                .contains("ceiling")
        );
    }
}

#[tokio::test]
async fn queued_tasks_have_no_stall_clock_until_admission() {
    let releases: Vec<Arc<Notify>> = (0..2).map(|_| Arc::new(Notify::new())).collect();
    let (started_tx, mut started_rx) = mpsc::unbounded_channel();
    let mut second = task("timed", None);
    second.stall_timeout = Some(Duration::from_millis(60));
    let call = spawn_fanout(
        manifest(vec![task("blocker", None), second], false),
        limits(1, 2, None),
        {
            let releases = releases.clone();
            move |context| {
                let releases = releases.clone();
                let started_tx = started_tx.clone();
                Ok(async move {
                    let index = context.task.task_index;
                    started_tx.send(index).unwrap();
                    releases[index].notified().await;
                    success(0)
                })
            }
        },
    )
    .unwrap();
    assert_eq!(next_start(&mut started_rx).await, 0);
    tokio::time::sleep(Duration::from_millis(80)).await;
    let roster = call.control().roster().await.unwrap();
    assert_eq!(roster[1].status, FanoutTaskStatus::Queued);
    assert_eq!(roster[1].started_at, None);
    releases[0].notify_one();
    assert_eq!(next_start(&mut started_rx).await, 1);
    wait_for_status(&call.control(), 1, FanoutTaskStatus::TimedOut).await;
    releases[1].notify_one();
    let outcome = call.join().await.unwrap();
    assert_eq!(outcome.results[1].status, FanoutTaskStatus::TimedOut);
}

#[tokio::test]
async fn timed_out_slot_frees_only_on_exit_and_late_spend_charges_once() {
    let late = Arc::new(Notify::new());
    let (started_tx, mut started_rx) = mpsc::unbounded_channel();
    let mut first = task("slow paid", None);
    first.stall_timeout = Some(Duration::from_millis(60));
    let call = spawn_fanout(
        manifest(vec![first, task("next", None)], false),
        limits(1, 2, Some(2_000_000)),
        {
            let late = Arc::clone(&late);
            move |context| {
                let late = Arc::clone(&late);
                let started_tx = started_tx.clone();
                Ok(async move {
                    let index = context.task.task_index;
                    started_tx.send(index).unwrap();
                    if index == 0 {
                        context.charge_spend(500_000);
                        late.notified().await;
                        context.charge_spend(1_500_000);
                        success(1_500_000)
                    } else {
                        success(600_000)
                    }
                })
            }
        },
    )
    .unwrap();
    assert_eq!(next_start(&mut started_rx).await, 0);
    let control = call.control();
    wait_for_status(&control, 0, FanoutTaskStatus::TimedOut).await;
    assert!(started_rx.try_recv().is_err());
    assert_eq!(
        control.stop_by_id("task-0", "stop late").await.unwrap(),
        FanoutStop::StopRequested
    );
    let roster = control.roster().await.unwrap();
    assert_eq!(roster[1].status, FanoutTaskStatus::Queued);
    late.notify_one();
    assert_eq!(next_start(&mut started_rx).await, 1);
    let outcome = call.join().await.unwrap();
    assert_eq!(outcome.results[0].status, FanoutTaskStatus::TimedOut);
    assert_eq!(outcome.results[0].spend_micros, 1_500_000);
    assert_eq!(outcome.results[1].spend_micros, 600_000);
    assert_eq!(outcome.total_spend_micros, 2_100_000);
}

#[tokio::test]
async fn refused_cache_leader_opens_its_cohort_on_refusal() {
    let refuse = Arc::new(Notify::new());
    let (started_tx, mut started_rx) = mpsc::unbounded_channel();
    let mut tasks = vec![task("leader", None), task("follower", None)];
    for task in &mut tasks {
        task.cache_cohort = Some("shared-cache".to_owned());
    }
    let call = spawn_fanout(manifest(tasks, false), limits(2, 2, None), {
        let refuse = Arc::clone(&refuse);
        move |context| {
            let refuse = Arc::clone(&refuse);
            let started_tx = started_tx.clone();
            Ok(async move {
                let index = context.task.task_index;
                started_tx.send(index).unwrap();
                if index == 0 {
                    refuse.notified().await;
                    FanoutWorkerOutcome::new(
                        FanoutTerminal::Refused("leader refused".to_owned()),
                        0,
                    )
                } else {
                    success(0)
                }
            })
        }
    })
    .unwrap();
    assert_eq!(next_start(&mut started_rx).await, 0);
    let roster = call.control().roster().await.unwrap();
    assert_eq!(roster[1].status, FanoutTaskStatus::Queued);
    assert!(started_rx.try_recv().is_err());
    refuse.notify_one();
    assert_eq!(next_start(&mut started_rx).await, 1);
    let outcome = call.join().await.unwrap();
    assert_eq!(outcome.results[0].status, FanoutTaskStatus::Refused);
    assert_eq!(outcome.results[1].status, FanoutTaskStatus::Completed);
}

#[tokio::test]
async fn configuration_reader_is_single_snapshot_and_refusal_starts_nothing() {
    let reads = Arc::new(AtomicUsize::new(0));
    let call = spawn_fanout_with_config(
        manifest(vec![task("snapshot", None)], false),
        {
            let reads = Arc::clone(&reads);
            move || {
                reads.fetch_add(1, Ordering::AcqRel);
                let mut config = HermesConfig::default();
                config.delegation.max_concurrent_children = 1;
                config.delegation.max_tasks_per_call = 1;
                Ok(config)
            }
        },
        |_context| Ok(std::future::ready(success(0))),
    )
    .unwrap();
    let outcome = call.join().await.unwrap();
    assert_eq!(outcome.results.len(), 1);
    assert_eq!(reads.load(Ordering::Acquire), 1);
    let error = spawn_fanout_with_config(
        manifest(vec![task("must not start", None)], false),
        || Err(HermesError::Config("unreadable".to_owned())),
        |_context| Ok(std::future::ready(success(0))),
    )
    .unwrap_err();
    assert!(matches!(error, HermesError::Config(_)));
}

#[tokio::test]
async fn terminal_settlement_is_first_write_wins_and_spend_is_monotonic() {
    let validated = manifest(vec![task("once", None)], false)
        .validate(limits(1, 1, None))
        .unwrap();
    let (_commands, command_rx) = mpsc::unbounded_channel();
    let mut scheduler = Scheduler::new(
        validated,
        limits(1, 1, None),
        Arc::new(|_context| Ok(std::future::ready(success(0)))),
        command_rx,
    );
    let identity = scheduler.identity(0).unwrap().clone();
    scheduler.settle(
        0,
        FanoutTaskOutcome::from_terminal(
            &identity,
            FanoutTerminal::Completed("first".to_owned()),
            100,
            false,
        ),
    );
    scheduler.settle(
        0,
        FanoutTaskOutcome::from_terminal(
            &identity,
            FanoutTerminal::Failed("duplicate".to_owned()),
            1_000,
            false,
        ),
    );
    scheduler.charge(0, 1_000);
    scheduler.charge(0, 1_000);
    assert_eq!(scheduler.outcomes[&0].status, FanoutTaskStatus::Completed);
    assert_eq!(scheduler.outcomes[&0].summary.as_deref(), Some("first"));
    assert_eq!(scheduler.outcomes[&0].spend_micros, 1_000);
    assert_eq!(scheduler.total_spend_micros, 1_000);
}

#[test]
fn manifest_rejects_duplicate_keys_and_zero_timeouts() {
    let mut first = FanoutTaskSpec::new("same goal");
    first.key = Some("shared-key".to_owned());
    let mut second = FanoutTaskSpec::new("same goal");
    second.key = Some("shared-key".to_owned());
    let error = manifest(vec![first, second], false)
        .validate(limits(1, 2, None))
        .unwrap_err();
    assert!(error.to_string().contains("duplicated"));
    let mut zero = FanoutTaskSpec::new("zero");
    zero.stall_timeout = Some(Duration::ZERO);
    assert!(
        manifest(vec![zero], false)
            .validate(limits(1, 1, None))
            .is_err()
    );
    assert!(
        manifest(Vec::new(), false)
            .validate(limits(1, 1, None))
            .is_err()
    );
    assert!(
        manifest(vec![FanoutTaskSpec::new("too many")], false)
            .validate(limits(1, 1, None))
            .is_ok()
    );
}

#[tokio::test]
async fn dropped_control_channel_settles_the_call_without_spinning() {
    let (commands, command_rx) = mpsc::unbounded_channel();
    let (started_tx, mut started_rx) = mpsc::unbounded_channel();
    let validated = manifest(vec![task("first", None), task("queued", None)], false)
        .validate(limits(1, 2, None))
        .unwrap();
    let scheduler = Scheduler::new(
        validated,
        limits(1, 2, None),
        Arc::new(move |context: FanoutWorkerContext| {
            let started_tx = started_tx.clone();
            Ok(async move {
                started_tx.send(context.task.task_index).unwrap();
                let mut cancel = context.cancel.clone();
                let _ = cancel.changed().await;
                FanoutWorkerOutcome::new(
                    FanoutTerminal::Cancelled("stopped with the call".to_owned()),
                    0,
                )
            })
        }),
        command_rx,
    );
    let completion = tokio::spawn(scheduler.run());
    assert_eq!(next_start(&mut started_rx).await, 0);
    drop(commands);
    let outcome = tokio::time::timeout(Duration::from_secs(10), completion)
        .await
        .expect("a closed control channel must settle the call instead of spinning")
        .unwrap()
        .unwrap();
    assert_eq!(outcome.results[0].status, FanoutTaskStatus::Cancelled);
    assert_eq!(
        outcome.results[0].error.as_deref(),
        Some("stopped with the call")
    );
    assert_eq!(outcome.results[1].status, FanoutTaskStatus::Cancelled);
    assert!(outcome.results[1].not_started);
    assert_eq!(
        outcome.results[1].error.as_deref(),
        Some("fan-out control closed")
    );
}

#[tokio::test]
async fn hung_timed_out_worker_abandons_after_the_hold_and_unblocks_join() {
    let (started_tx, mut started_rx) = mpsc::unbounded_channel();
    let mut first = task("hung worker", None);
    first.stall_timeout = Some(Duration::from_millis(40));
    let call = spawn_fanout_with_abandon_hold(
        manifest(vec![first, task("queued", None)], false),
        limits(1, 2, None),
        Duration::from_millis(20),
        {
            let started_tx = started_tx.clone();
            move |context| {
                let started_tx = started_tx.clone();
                Ok(async move {
                    started_tx.send(context.task.task_index).unwrap();
                    if context.task.task_index == 0 {
                        std::future::pending::<()>().await;
                    }
                    success(0)
                })
            }
        },
    )
    .unwrap();
    assert_eq!(next_start(&mut started_rx).await, 0);
    let outcome = tokio::time::timeout(Duration::from_secs(10), call.join())
        .await
        .expect("an abandoned hung worker must unblock join")
        .unwrap();
    assert_eq!(outcome.results[0].status, FanoutTaskStatus::TimedOut);
    assert_eq!(outcome.results[1].status, FanoutTaskStatus::Failed);
    assert!(outcome.results[1].not_started);
    assert_eq!(
        outcome.results[1].error.as_deref(),
        Some("timed-out workers still occupy every slot in this call")
    );
}
