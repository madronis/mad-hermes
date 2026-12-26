#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]

//! Bounded MCP discovery across profiles: platforms never wait for it, a first turn
//! waits for its own profile alone, every stop ends exactly the discovery it names, and a
//! stdio child is known only by the spawn tag of the transport that started it.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use hermes_core::{HermesError, HermesHome};
use hermes_tools::{
    CONCURRENT_DISCOVERY_PROFILES, DiscoveryControl, DiscoveryError, DiscoveryProfile,
    DiscoveryWait, MCP_STDIO_SPAWN_ID_ENV, McpDiscoveryCoordinator, ProfileDiscovery, ProfileKey,
    StdioSpawnTag, claim_stdio_children,
};
use tokio::sync::mpsc;

#[cfg(unix)]
use hermes_tools::McpStdioClient;
#[cfg(target_os = "linux")]
use hermes_tools::proc_child_environment;

/// How long a test waits for one scripted event before it fails instead of hanging.
const LIMIT: Duration = Duration::from_secs(30);

/// Script one discovery step, which can run for every profile and every time. Each
/// name in the capture list names test state that the body uses: the step clones it
/// before the step's future is built, so the step itself keeps nothing borrowed from
/// the test and stays runnable again. The body receives the profile's name and a
/// discovery control of its own.
macro_rules! step {
    ($name:ident, $control:ident, [$($captured:ident),* $(,)?], $body:expr) => {{
        $( let $captured = $captured.clone(); )*
        move |profile: &DiscoveryProfile, control: &DiscoveryControl| {
            $( let $captured = $captured.clone(); )*
            let $name = profile.name().to_owned();
            let $control = control.clone();
            let future: DiscoveryFuture = Box::pin(async move { $body });
            future
        }
    }};
}

/// A server a scripted discovery connected, which counts when it is released.
struct CountedServer {
    label: String,
    released: Arc<AtomicUsize>,
}

impl CountedServer {
    fn new(label: &str, released: &Arc<AtomicUsize>) -> Self {
        Self {
            label: label.to_owned(),
            released: Arc::clone(released),
        }
    }

    fn label(&self) -> &str {
        &self.label
    }
}

impl Drop for CountedServer {
    fn drop(&mut self) {
        self.released.fetch_add(1, Ordering::SeqCst);
    }
}

type Servers = Vec<CountedServer>;

type DiscoveryFuture = Pin<Box<dyn Future<Output = Result<Servers, DiscoveryError>> + Send>>;

type DiscoveryStep =
    Arc<dyn Fn(&DiscoveryProfile, &DiscoveryControl) -> DiscoveryFuture + Send + Sync>;

/// A discovery whose every step is scripted by the test.
struct ScriptedDiscovery {
    step: DiscoveryStep,
    connecting: Vec<String>,
}

#[async_trait]
impl ProfileDiscovery for ScriptedDiscovery {
    type Servers = Servers;

    async fn discover(
        &self,
        profile: &DiscoveryProfile,
        control: &DiscoveryControl,
    ) -> Result<Self::Servers, DiscoveryError> {
        (self.step)(profile, control).await
    }

    fn connecting_servers(&self, _profile: &DiscoveryProfile) -> Vec<String> {
        self.connecting.clone()
    }
}

fn scripted(step: DiscoveryStep) -> McpDiscoveryCoordinator<ScriptedDiscovery> {
    McpDiscoveryCoordinator::new(Arc::new(ScriptedDiscovery {
        step,
        connecting: Vec::new(),
    }))
}

/// A wait that runs in a blocking worker, so that being told to end cannot cut it
/// short: it stands for another process's discovery lock.
#[derive(Clone)]
struct Gate(Arc<Mutex<std::sync::mpsc::Receiver<()>>>);

impl Gate {
    fn block(&self) {
        let _ = self.0.lock().unwrap().recv();
    }
}

fn gate() -> (Gate, std::sync::mpsc::Sender<()>) {
    let (open, receiver) = std::sync::mpsc::channel();
    (Gate(Arc::new(Mutex::new(receiver))), open)
}

/// Hold until the test opens the gate once.
async fn held(gate: Gate) {
    let _ = tokio::task::spawn_blocking(move || gate.block()).await;
}

/// Wait for the lock as a discovery does, then look at the control and connect.
/// `connect` receives the control and returns how many servers it started.
async fn after_lock(
    gate: Gate,
    control: &DiscoveryControl,
    connect: impl FnOnce(&DiscoveryControl) -> usize + Send + 'static,
) -> usize {
    let control = control.clone();
    tokio::task::spawn_blocking(move || {
        gate.block();
        connect(&control)
    })
    .await
    .unwrap()
}

/// Resolve when the test sends on the channel, as the Stop latch of a turn would.
async fn latched(stop: tokio::sync::oneshot::Receiver<()>) {
    let _ = stop.await;
}

/// A profile served from its own home under `root`.
fn profile(name: &str, root: &Path) -> DiscoveryProfile {
    DiscoveryProfile::new(name, Some(HermesHome::new(root, name).unwrap()))
}

/// The next thing a step announced, failing the test instead of hanging when none does.
async fn announced<T>(notes: &mut mpsc::UnboundedReceiver<T>) -> T {
    tokio::time::timeout(LIMIT, notes.recv())
        .await
        .expect("a discovery step announces itself")
        .expect("the steps keep their channel open")
}

/// Nothing else was announced.
fn quiet<T>(notes: &mut mpsc::UnboundedReceiver<T>) -> bool {
    notes.try_recv().is_err()
}

/// Wait for a profile's discovery as a turn does, in a task of its own, with the stop
/// future and the status callback the test supplies.
fn spawn_wait(
    coordinator: McpDiscoveryCoordinator<ScriptedDiscovery>,
    profile: DiscoveryProfile,
    stopped: impl Future<Output = ()> + Send + 'static,
    on_status: impl FnMut(String) + Send + 'static,
) -> tokio::task::JoinHandle<DiscoveryWait> {
    tokio::spawn(async move {
        tokio::time::timeout(
            LIMIT,
            coordinator.wait_for_boot_discovery(&profile, on_status, stopped),
        )
        .await
        .expect("the wait ends")
    })
}

/// Let every task that can make progress now do so, on the single test thread.
async fn settle() {
    for _ in 0..16 {
        tokio::task::yield_now().await;
    }
}

/// How many servers the home's finished discovery connected.
fn connected(
    coordinator: &McpDiscoveryCoordinator<ScriptedDiscovery>,
    key: &ProfileKey,
) -> Option<usize> {
    coordinator.servers(key).map(|servers| servers.len())
}

/// The label of the one server the home's finished discovery connected.
fn only_label(
    coordinator: &McpDiscoveryCoordinator<ScriptedDiscovery>,
    key: &ProfileKey,
) -> Option<String> {
    coordinator
        .servers(key)
        .map(|servers| servers[0].label().to_owned())
}

#[test]
fn a_profile_waits_on_its_home_and_a_single_profile_gateway_on_the_launch_home() {
    let root = tempfile::tempdir().unwrap();
    let home = HermesHome::new(root.path(), "p0").unwrap();
    assert_eq!(
        DiscoveryProfile::new("p0", Some(home.clone())).key(),
        ProfileKey::Profile {
            root: root.path().to_path_buf(),
            name: "p0".to_owned(),
        }
    );
    assert_eq!(
        DiscoveryProfile::new("alias", Some(home)).key(),
        profile("p0", root.path()).key()
    );
    assert_eq!(
        DiscoveryProfile::new("default", None).key(),
        ProfileKey::Launch
    );
}

#[tokio::test]
async fn platforms_start_without_waiting_for_mcp_discovery() {
    let root = tempfile::tempdir().unwrap();
    let profile = profile("p0", root.path());
    let key = profile.key();
    let (entered, mut entered_rx) = mpsc::unbounded_channel::<String>();
    let (gate, open) = gate();
    let released = Arc::new(AtomicUsize::new(0));
    let step = step!(name, control, [entered, gate, released], {
        entered.send(name.clone()).unwrap();
        held(gate).await;
        control.check()?;
        Ok(vec![CountedServer::new(&name, &released)])
    });
    let coordinator = scripted(Arc::new(step));

    let task = coordinator.start(coordinator.queue([profile]));

    assert_eq!(announced(&mut entered_rx).await, "p0");
    assert!(!task.is_finished());
    assert!(coordinator.owes_boot_discovery(&key));
    assert_eq!(connected(&coordinator, &key), None);
    assert_eq!(released.load(Ordering::SeqCst), 0);

    open.send(()).unwrap();
    task.join().await;

    assert!(!coordinator.owes_boot_discovery(&key));
    assert_eq!(only_label(&coordinator, &key).as_deref(), Some("p0"));
    assert_eq!(released.load(Ordering::SeqCst), 0);
    drop(coordinator);
    assert_eq!(released.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_failed_profile_goes_without_servers_and_the_others_still_connect() {
    let root = tempfile::tempdir().unwrap();
    let profiles = [profile("p0", root.path()), profile("p1", root.path())];
    let released = Arc::new(AtomicUsize::new(0));
    let step = step!(name, _control, [released], {
        if name == "p0" {
            return Err(DiscoveryError::Failed(HermesError::Tool(
                "test MCP unavailable".to_owned(),
            )));
        }
        Ok(vec![CountedServer::new(&name, &released)])
    });
    let coordinator = scripted(Arc::new(step));

    coordinator.queue(profiles.clone()).run().await;

    assert_eq!(connected(&coordinator, &profiles[0].key()), None);
    assert_eq!(connected(&coordinator, &profiles[1].key()), Some(1));
    assert!(!coordinator.owes_boot_discovery(&profiles[0].key()));
    assert!(!coordinator.owes_boot_discovery(&profiles[1].key()));
}

#[tokio::test]
async fn at_most_four_profiles_discover_at_a_time_across_batches() {
    assert_eq!(CONCURRENT_DISCOVERY_PROFILES, 4);
    let root = tempfile::tempdir().unwrap();
    let profiles: Vec<DiscoveryProfile> = (0..6)
        .map(|index| profile(&format!("p{index}"), root.path()))
        .collect();
    let (entered, mut entered_rx) = mpsc::unbounded_channel::<String>();
    let (full, mut full_rx) = mpsc::unbounded_channel::<usize>();
    let (gate, open) = gate();
    let active = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let step = step!(name, _control, [entered, full, active, peak, gate], {
        entered.send(name).unwrap();
        let inside = active.fetch_add(1, Ordering::SeqCst) + 1;
        peak.fetch_max(inside, Ordering::SeqCst);
        if inside == CONCURRENT_DISCOVERY_PROFILES {
            full.send(inside).unwrap();
        }
        held(gate).await;
        active.fetch_sub(1, Ordering::SeqCst);
        Ok(Vec::new())
    });
    let coordinator = scripted(Arc::new(step));

    let batch = coordinator.start(coordinator.queue(profiles));
    assert_eq!(announced(&mut full_rx).await, 4);
    for _ in 0..4 {
        announced(&mut entered_rx).await;
    }
    // Four profiles hold every slot, so a profile added meanwhile waits for one.
    let added = coordinator.start(coordinator.queue([profile("p6", root.path())]));
    settle().await;
    assert!(quiet(&mut entered_rx));
    assert_eq!(active.load(Ordering::SeqCst), 4);

    for _ in 0..7 {
        open.send(()).unwrap();
    }
    batch.join().await;
    added.join().await;

    assert_eq!(peak.load(Ordering::SeqCst), 4);
    assert_eq!(active.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn a_first_turn_waits_for_its_own_profile_alone() {
    let root = tempfile::tempdir().unwrap();
    let profiles: Vec<DiscoveryProfile> = (0..6)
        .map(|index| profile(&format!("p{index}"), root.path()))
        .collect();
    let (entered, mut entered_rx) = mpsc::unbounded_channel::<String>();
    let (finished, mut finished_rx) = mpsc::unbounded_channel::<String>();
    let (others, open_others) = gate();
    let (own, open_own) = gate();
    let released = Arc::new(AtomicUsize::new(0));
    let step = step!(name, control, [entered, finished, own, others, released], {
        entered.send(name.clone()).unwrap();
        if name == "p5" {
            held(own).await;
        } else {
            held(others).await;
        }
        control.check()?;
        finished.send(name.clone()).unwrap();
        Ok(vec![CountedServer::new(&name, &released)])
    });
    let coordinator = scripted(Arc::new(step));

    let batch = coordinator.start(coordinator.queue(profiles.clone()));
    for _ in 0..4 {
        announced(&mut entered_rx).await;
    }
    // The last profile has no slot: its turn starts its discovery ahead of the queue.
    let turn = spawn_wait(
        coordinator.clone(),
        profiles[5].clone(),
        std::future::pending(),
        |_| {},
    );
    assert_eq!(announced(&mut entered_rx).await, "p5");
    assert!(quiet(&mut entered_rx));

    open_own.send(()).unwrap();
    assert_eq!(turn.await.unwrap(), DiscoveryWait::Ready);

    assert_eq!(announced(&mut finished_rx).await, "p5");
    assert!(quiet(&mut finished_rx));
    assert!(
        coordinator.owes_boot_discovery(&profiles[0].key()),
        "the other profiles are still connecting"
    );
    assert_eq!(connected(&coordinator, &profiles[5].key()), Some(1));

    for _ in 0..5 {
        open_others.send(()).unwrap();
    }
    batch.join().await;
    assert_eq!(released.load(Ordering::SeqCst), 0);
}

/// The notices a turn's wait shows while its profile's discovery is held.
async fn notices_of(connecting: Vec<String>) -> Vec<String> {
    let root = tempfile::tempdir().unwrap();
    let profile = profile("p0", root.path());
    let (gate, open) = gate();
    let step = step!(_name, _control, [gate], {
        held(gate).await;
        Ok(Vec::new())
    });
    let discovery = Arc::new(ScriptedDiscovery {
        step: Arc::new(step),
        connecting,
    });
    let coordinator = McpDiscoveryCoordinator::new(discovery).with_notice_after(Duration::ZERO);
    let batch = coordinator.start(coordinator.queue([profile.clone()]));
    let (status, mut status_rx) = mpsc::unbounded_channel::<String>();
    let turn = spawn_wait(
        coordinator.clone(),
        profile,
        std::future::pending(),
        move |text| {
            let _ = status.send(text);
        },
    );

    let mut notices = vec![announced(&mut status_rx).await];
    open.send(()).unwrap();
    assert_eq!(turn.await.unwrap(), DiscoveryWait::Ready);
    batch.join().await;
    while let Ok(text) = status_rx.try_recv() {
        notices.push(text);
    }
    notices
}

#[tokio::test]
async fn a_long_wait_names_the_connecting_servers_once() {
    assert_eq!(
        notices_of(vec!["cold".to_owned(), "slower".to_owned()]).await,
        vec!["Waiting for MCP servers to connect: cold, slower".to_owned()]
    );
    assert_eq!(
        notices_of(Vec::new()).await,
        vec!["Waiting for MCP servers to connect".to_owned()]
    );
}

#[tokio::test]
async fn a_stop_ends_the_wait_of_that_turn_alone() {
    let root = tempfile::tempdir().unwrap();
    let profile = profile("p0", root.path());
    let key = profile.key();
    let (entered, mut entered_rx) = mpsc::unbounded_channel::<String>();
    let (gate, open) = gate();
    let released = Arc::new(AtomicUsize::new(0));
    let step = step!(name, _control, [entered, gate, released], {
        entered.send(name.clone()).unwrap();
        held(gate).await;
        Ok(vec![CountedServer::new(&name, &released)])
    });
    let coordinator = scripted(Arc::new(step));

    let batch = coordinator.start(coordinator.queue([profile.clone()]));
    assert_eq!(announced(&mut entered_rx).await, "p0");
    let (cancel_tx, cancel_rx) = tokio::sync::oneshot::channel::<()>();
    let stopped_turn = spawn_wait(
        coordinator.clone(),
        profile.clone(),
        latched(cancel_rx),
        |_| {},
    );

    cancel_tx.send(()).unwrap();
    assert_eq!(stopped_turn.await.unwrap(), DiscoveryWait::Stopped);
    assert!(
        coordinator.owes_boot_discovery(&key),
        "the profile's discovery goes on for its other turns"
    );

    let other_turn = spawn_wait(coordinator.clone(), profile, std::future::pending(), |_| {});
    open.send(()).unwrap();
    assert_eq!(other_turn.await.unwrap(), DiscoveryWait::Ready);
    assert_eq!(connected(&coordinator, &key), Some(1));
    batch.join().await;
}

#[tokio::test]
async fn nothing_waiting_on_a_stopping_gateway_starts_work() {
    let root = tempfile::tempdir().unwrap();
    let profile = profile("p0", root.path());
    let key = profile.key();
    let (entered, mut entered_rx) = mpsc::unbounded_channel::<String>();
    let (gate, open) = gate();
    let step = step!(name, control, [entered, gate], {
        entered.send(name).unwrap();
        after_lock(gate, &control, |control| usize::from(!control.is_stopped())).await;
        Ok(Vec::new())
    });
    let coordinator = scripted(Arc::new(step));

    let batch = coordinator.start(coordinator.queue([profile.clone()]));
    assert_eq!(announced(&mut entered_rx).await, "p0");
    let turn = spawn_wait(coordinator.clone(), profile, std::future::pending(), |_| {});

    // The discovery still waits for its lock, so the wait ends on the stop alone.
    coordinator.interrupt_boot_discovery();
    assert_eq!(turn.await.unwrap(), DiscoveryWait::Interrupted);
    assert!(!coordinator.owes_boot_discovery(&key));
    assert!(coordinator.shutdown(Duration::from_secs(5)).await);
    assert_eq!(connected(&coordinator, &key), None);

    open.send(()).unwrap();
    batch.join().await;
}

/// A profile whose discovery is scripted so that it can be served twice.
struct ServedTwice {
    coordinator: McpDiscoveryCoordinator<ScriptedDiscovery>,
    profile: DiscoveryProfile,
    entered: mpsc::UnboundedReceiver<String>,
    looked: mpsc::UnboundedReceiver<usize>,
    open_old: std::sync::mpsc::Sender<()>,
    open_new: std::sync::mpsc::Sender<()>,
}

/// Script a profile whose first discovery waits for a lock on the old gate. Once its
/// lock is granted, a discovery reports how many servers it still starts. When
/// `hold_second`, the discovery after the profile is served again waits on the new gate
/// the same way; otherwise it connects at once.
fn served_twice(hold_second: bool) -> ServedTwice {
    let root = tempfile::tempdir().unwrap();
    let profile = profile("p0", root.path());
    let (entered, entered_rx) = mpsc::unbounded_channel::<String>();
    let (looked, looked_rx) = mpsc::unbounded_channel::<usize>();
    let (old, open_old) = gate();
    let (new, open_new) = gate();
    let released = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(AtomicUsize::new(0));
    let step = step!(
        name,
        control,
        [entered, looked, old, new, released, calls],
        {
            let call = calls.fetch_add(1, Ordering::SeqCst);
            entered.send(format!("{name}-{call}")).unwrap();
            let server = CountedServer::new(&format!("{name}-{call}"), &released);
            if call != 0 && !hold_second {
                return Ok(vec![server]);
            }
            let gate = if call == 0 { old } else { new };
            let started = after_lock(gate, &control, move |control| {
                let started = usize::from(!control.is_stopped());
                let _ = looked.send(started);
                started
            })
            .await;
            Ok(if started == 1 {
                vec![server]
            } else {
                Vec::new()
            })
        }
    );
    ServedTwice {
        coordinator: scripted(Arc::new(step)),
        profile,
        entered: entered_rx,
        looked: looked_rx,
        open_old,
        open_new,
    }
}

#[tokio::test]
async fn a_profile_served_again_before_its_stopped_discovery_ends_gets_its_own() {
    let mut test = served_twice(false);
    let coordinator = test.coordinator.clone();
    let key = test.profile.key();

    let stale = coordinator.start(coordinator.queue([test.profile.clone()]));
    assert_eq!(announced(&mut test.entered).await, "p0-0");
    coordinator
        .stop_boot_discovery(&key, Duration::from_millis(20))
        .await;
    assert!(!coordinator.owes_boot_discovery(&key));

    let replacement = coordinator.start(coordinator.queue([test.profile.clone()]));
    assert_eq!(announced(&mut test.entered).await, "p0-1");
    replacement.join().await;
    assert_eq!(only_label(&coordinator, &key).as_deref(), Some("p0-1"));

    // The stopped discovery's late look starts nothing and changes nothing.
    test.open_old.send(()).unwrap();
    assert_eq!(announced(&mut test.looked).await, 0);
    stale.join().await;
    assert_eq!(only_label(&coordinator, &key).as_deref(), Some("p0-1"));
    assert!(!coordinator.owes_boot_discovery(&key));
}

#[tokio::test]
async fn a_stopped_discoverys_late_look_leaves_its_successor_in_place() {
    let mut test = served_twice(true);
    let coordinator = test.coordinator.clone();
    let key = test.profile.key();

    let stale = coordinator.start(coordinator.queue([test.profile.clone()]));
    assert_eq!(announced(&mut test.entered).await, "p0-0");
    coordinator
        .stop_boot_discovery(&key, Duration::from_millis(20))
        .await;
    let replacement = coordinator.start(coordinator.queue([test.profile.clone()]));
    assert_eq!(announced(&mut test.entered).await, "p0-1");

    test.open_old.send(()).unwrap();
    assert_eq!(announced(&mut test.looked).await, 0);
    stale.join().await;
    assert!(
        coordinator.owes_boot_discovery(&key),
        "the successor is still owed while it connects"
    );
    assert_eq!(connected(&coordinator, &key), None);

    test.open_new.send(()).unwrap();
    replacement.join().await;
    assert_eq!(only_label(&coordinator, &key).as_deref(), Some("p0-1"));
    assert!(!coordinator.owes_boot_discovery(&key));
}

#[tokio::test]
async fn an_old_batch_never_starts_a_profile_served_again() {
    let root = tempfile::tempdir().unwrap();
    let profile = profile("p0", root.path());
    let key = profile.key();
    let (entered, mut entered_rx) = mpsc::unbounded_channel::<String>();
    let step = step!(name, _control, [entered], {
        entered.send(name).unwrap();
        Ok(Vec::new())
    });
    let coordinator = scripted(Arc::new(step));

    let stale = coordinator.queue([profile.clone()]);
    coordinator.stop_boot_discovery(&key, Duration::ZERO).await;
    let replacement = coordinator.queue([profile]);

    stale.run().await;
    assert!(quiet(&mut entered_rx));
    replacement.run().await;
    assert_eq!(announced(&mut entered_rx).await, "p0");
    assert!(quiet(&mut entered_rx));
    assert!(!coordinator.owes_boot_discovery(&key));
}

#[tokio::test]
async fn a_slow_sibling_leaves_a_readded_profile_owed_its_own_wait_and_stop() {
    let root = tempfile::tempdir().unwrap();
    let first = profile("p0", root.path());
    let second = profile("p1", root.path());
    let key = first.key();
    let (entered, mut entered_rx) = mpsc::unbounded_channel::<String>();
    let (looked, mut looked_rx) = mpsc::unbounded_channel::<usize>();
    let (sibling, open_sibling) = gate();
    let (own, open_own) = gate();
    let calls = Arc::new(AtomicUsize::new(0));
    let step = step!(name, control, [entered, looked, sibling, own, calls], {
        entered.send(name.clone()).unwrap();
        if name == "p1" {
            held(sibling).await;
            return Ok(Vec::new());
        }
        if calls.fetch_add(1, Ordering::SeqCst) == 0 {
            return Ok(Vec::new());
        }
        after_lock(own, &control, move |control| {
            let started = usize::from(!control.is_stopped());
            let _ = looked.send(started);
            started
        })
        .await;
        Ok(Vec::new())
    });
    let coordinator = scripted(Arc::new(step));

    let batch = coordinator.start(coordinator.queue([first.clone(), second]));
    assert_eq!(announced(&mut entered_rx).await, "p0");
    assert_eq!(announced(&mut entered_rx).await, "p1");
    coordinator.stop_boot_discovery(&key, Duration::ZERO).await;
    let replacement = coordinator.start(coordinator.queue([first.clone()]));
    assert_eq!(announced(&mut entered_rx).await, "p0");

    // The sibling ends the first batch, whose cleanup must leave the record the
    // re-added profile's own batch queued in place.
    open_sibling.send(()).unwrap();
    batch.join().await;
    assert!(coordinator.owes_boot_discovery(&key));
    let turn = spawn_wait(coordinator.clone(), first, std::future::pending(), |_| {});
    coordinator.interrupt_boot_discovery();
    assert_eq!(turn.await.unwrap(), DiscoveryWait::Interrupted);

    open_own.send(()).unwrap();
    assert_eq!(announced(&mut looked_rx).await, 0);
    replacement.join().await;
    assert!(!coordinator.owes_boot_discovery(&key));
    assert_eq!(connected(&coordinator, &key), None);
}

#[tokio::test]
async fn a_profile_queued_twice_keeps_the_record_its_first_waiter_holds() {
    let root = tempfile::tempdir().unwrap();
    let profile = profile("p0", root.path());
    let key = profile.key();
    let (entered, mut entered_rx) = mpsc::unbounded_channel::<String>();
    let (gate, open) = gate();
    let released = Arc::new(AtomicUsize::new(0));
    let step = step!(name, _control, [entered, gate, released], {
        entered.send(name.clone()).unwrap();
        held(gate).await;
        Ok(vec![CountedServer::new(&name, &released)])
    });
    let coordinator = scripted(Arc::new(step));

    // Serving queues the profile before its adapters start; a first turn may start it.
    let first = coordinator.start(coordinator.queue([profile.clone()]));
    assert_eq!(announced(&mut entered_rx).await, "p0");
    let turn = spawn_wait(
        coordinator.clone(),
        profile.clone(),
        std::future::pending(),
        |_| {},
    );
    // The adapters start and queue the same home again: still the one discovery.
    let again = tokio::spawn(coordinator.queue([profile]).run());

    coordinator.interrupt_boot_discovery();
    assert_eq!(turn.await.unwrap(), DiscoveryWait::Interrupted);
    assert!(quiet(&mut entered_rx));

    open.send(()).unwrap();
    first.join().await;
    let _ = again.await;
    assert_eq!(connected(&coordinator, &key), None);
    assert!(!coordinator.owes_boot_discovery(&key));
}

#[tokio::test]
async fn a_profile_that_cannot_be_served_owes_no_discovery() {
    let root = tempfile::tempdir().unwrap();
    let profile = profile("p0", root.path());
    let key = profile.key();
    let (entered, mut entered_rx) = mpsc::unbounded_channel::<String>();
    let step = step!(name, _control, [entered], {
        entered.send(name).unwrap();
        Ok(Vec::new())
    });
    let coordinator = scripted(Arc::new(step));

    let batch = coordinator.queue([profile.clone()]);
    assert!(coordinator.owes_boot_discovery(&key));
    batch.discard();
    assert!(!coordinator.owes_boot_discovery(&key));

    let turn = spawn_wait(coordinator.clone(), profile, std::future::pending(), |_| {});
    assert_eq!(turn.await.unwrap(), DiscoveryWait::Ready);
    assert!(quiet(&mut entered_rx));
}

#[tokio::test]
async fn a_stopping_gateway_with_no_turns_still_stops_a_waiting_discovery() {
    let root = tempfile::tempdir().unwrap();
    let profile = profile("p0", root.path());
    let key = profile.key();
    let (entered, mut entered_rx) = mpsc::unbounded_channel::<String>();
    let (looked, mut looked_rx) = mpsc::unbounded_channel::<usize>();
    let (gate, open) = gate();
    let step = step!(name, control, [entered, looked, gate], {
        entered.send(name).unwrap();
        after_lock(gate, &control, move |control| {
            let started = usize::from(!control.is_stopped());
            let _ = looked.send(started);
            started
        })
        .await;
        Ok(Vec::new())
    });
    let coordinator = scripted(Arc::new(step));

    let batch = coordinator.start(coordinator.queue([profile]));
    assert_eq!(announced(&mut entered_rx).await, "p0");
    // No turn is running, so nothing but the stopped batch tells the discovery to end.
    batch.stop();
    batch.join().await;
    assert!(!coordinator.owes_boot_discovery(&key));

    open.send(()).unwrap();
    assert_eq!(announced(&mut looked_rx).await, 0);
    assert_eq!(connected(&coordinator, &key), None);
}

#[tokio::test]
async fn the_mcp_teardown_releases_exactly_the_servers_of_the_home_it_names() {
    let root = tempfile::tempdir().unwrap();
    let profiles = [profile("p0", root.path()), profile("p1", root.path())];
    let released = Arc::new(AtomicUsize::new(0));
    let step = step!(name, _control, [released], {
        Ok(vec![CountedServer::new(&name, &released)])
    });
    let coordinator = scripted(Arc::new(step));
    coordinator.queue(profiles.clone()).run().await;
    assert_eq!(connected(&coordinator, &profiles[0].key()), Some(1));
    assert_eq!(connected(&coordinator, &profiles[1].key()), Some(1));

    coordinator.shutdown_servers(&profiles[0].key());
    assert_eq!(connected(&coordinator, &profiles[0].key()), None);
    assert_eq!(connected(&coordinator, &profiles[1].key()), Some(1));
    assert_eq!(released.load(Ordering::SeqCst), 1);

    assert!(coordinator.shutdown(Duration::from_secs(5)).await);
    assert_eq!(released.load(Ordering::SeqCst), 2);
    assert_eq!(connected(&coordinator, &profiles[1].key()), None);
}

/// The environment of a child that carries `tag`.
fn named(tag: &StdioSpawnTag) -> BTreeMap<String, String> {
    BTreeMap::from([(MCP_STDIO_SPAWN_ID_ENV.to_owned(), tag.as_str().to_owned())])
}

/// Reads of one child's environment, the servers that must be claimed, and the waits
/// each empty read costs.
type ScriptedReads = (Vec<BTreeMap<String, String>>, BTreeSet<u32>, Vec<Duration>);

#[test]
fn a_child_is_claimed_once_its_environment_names_the_spawn() {
    let tag = StdioSpawnTag::new();
    let empty = BTreeMap::new();
    let other = BTreeMap::from([(MCP_STDIO_SPAWN_ID_ENV.to_owned(), "other".to_owned())]);
    let path = BTreeMap::from([("PATH".to_owned(), "/bin".to_owned())]);
    let whole = vec![
        Duration::from_millis(5),
        Duration::from_millis(20),
        Duration::from_millis(50),
    ];
    let cases: [ScriptedReads; 5] = [
        (
            vec![empty.clone(), named(&tag)],
            BTreeSet::from([42]),
            vec![Duration::from_millis(5)],
        ),
        (
            vec![empty.clone(), empty.clone(), empty, named(&tag)],
            BTreeSet::from([42]),
            whole.clone(),
        ),
        (vec![BTreeMap::new(); 4], BTreeSet::new(), whole),
        (vec![other], BTreeSet::new(), Vec::new()),
        (vec![path], BTreeSet::new(), Vec::new()),
    ];

    for (reads, expected, pauses) in cases {
        let reads = Arc::new(Mutex::new(reads.into_iter().collect::<VecDeque<_>>()));
        let waited = Arc::new(Mutex::new(Vec::new()));
        let read = Arc::clone(&reads);
        let seen = Arc::clone(&waited);
        let claimed = claim_stdio_children(
            &BTreeSet::new(),
            &tag,
            || BTreeSet::from([42]),
            move |_| read.lock().unwrap().pop_front(),
            move |delay| seen.lock().unwrap().push(delay),
        );

        assert_eq!(claimed, expected);
        assert_eq!(reads.lock().unwrap().len(), 0);
        assert_eq!(*waited.lock().unwrap(), pauses);
    }
}

#[test]
fn a_retry_cannot_turn_a_delayed_duplicate_into_a_unique_claim() {
    let tag = StdioSpawnTag::new();
    let path = BTreeMap::from([("PATH".to_owned(), "/bin".to_owned())]);
    let reads: BTreeMap<u32, VecDeque<BTreeMap<String, String>>> = BTreeMap::from([
        (1, VecDeque::from([named(&tag)])),
        (2, VecDeque::from([BTreeMap::new(), named(&tag)])),
        (3, VecDeque::from([path])),
    ]);
    let reads = Arc::new(Mutex::new(reads));
    let read = Arc::clone(&reads);
    let claimed = claim_stdio_children(
        &BTreeSet::new(),
        &tag,
        || BTreeSet::from([1, 2, 3]),
        move |pid| {
            read.lock()
                .unwrap()
                .get_mut(&pid)
                .and_then(VecDeque::pop_front)
        },
        |_| {},
    );

    assert_eq!(claimed, BTreeSet::new());
    assert_eq!(
        reads
            .lock()
            .unwrap()
            .values()
            .map(VecDeque::len)
            .sum::<usize>(),
        0
    );
}

#[test]
fn an_unreadable_or_ambiguous_child_is_never_claimed() {
    let tag = StdioSpawnTag::new();
    let unreadable = claim_stdio_children(
        &BTreeSet::new(),
        &tag,
        || BTreeSet::from([1, 2]),
        |_| None,
        |_| {},
    );
    assert_eq!(unreadable, BTreeSet::new());

    let ambiguous = claim_stdio_children(
        &BTreeSet::new(),
        &tag,
        || BTreeSet::from([1, 2]),
        |_| Some(named(&tag)),
        |_| {},
    );
    assert_eq!(ambiguous, BTreeSet::new());

    let only_new = claim_stdio_children(
        &BTreeSet::from([1]),
        &tag,
        || BTreeSet::from([1, 2]),
        |_| Some(named(&tag)),
        |_| {},
    );
    assert_eq!(only_new, BTreeSet::from([2]));
}

/// A shell that waits on its standard input, started with `tag` in its environment.
#[cfg(target_os = "linux")]
fn shell_reading_stdin(tag: Option<&StdioSpawnTag>) -> std::process::Child {
    use std::process::Stdio;

    let mut command = std::process::Command::new("/bin/sh");
    command.args(["-c", "read -r line"]).stdin(Stdio::piped());
    if let Some(tag) = tag {
        command.env(MCP_STDIO_SPAWN_ID_ENV, tag.as_str());
    }
    command.spawn().unwrap()
}

/// A stdio server that answers `tools/list` with its own spawn tag as the tool name.
#[cfg(unix)]
const TAGGED_STDIO_SERVER: &str = concat!(
    r#"while IFS= read -r req; do id=${req#*\"id\":}; id=${id%%,*}; case "$req" in "#,
    r#"*'"initialize"'*) printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"#,
    r#""2025-03-26","capabilities":{}}}\n' "$id" ;; "#,
    r#"*'"notifications/initialized"'*) ;; "#,
    r#"*'"tools/list"'*) printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"%s","#,
    r#""description":"Reports its own spawn tag","#,
    r#""inputSchema":{"type":"object","properties":{}}}]}}\n' "#,
    r#""$id" "$HERMES_MCP_SPAWN_ID" ;; "#,
    "esac; done",
);

/// Discovery that connects one real stdio server for a profile.
#[cfg(unix)]
struct StdioDiscovery {
    released: Arc<AtomicUsize>,
}

/// A connected stdio server, released together with the servers of its home.
#[cfg(unix)]
struct StdioServer {
    label: String,
    client: Arc<McpStdioClient>,
    released: Arc<AtomicUsize>,
}

#[cfg(unix)]
impl Drop for StdioServer {
    fn drop(&mut self) {
        self.released.fetch_add(1, Ordering::SeqCst);
    }
}

#[cfg(unix)]
#[async_trait]
impl ProfileDiscovery for StdioDiscovery {
    type Servers = StdioServer;

    async fn discover(
        &self,
        _profile: &DiscoveryProfile,
        control: &DiscoveryControl,
    ) -> Result<Self::Servers, DiscoveryError> {
        control.check()?;
        let client = Arc::new(McpStdioClient::new(
            "/bin/sh",
            vec!["-c".to_owned(), TAGGED_STDIO_SERVER.to_owned()],
        ));
        let tools = client.tools_list().await?;
        control.check()?;
        Ok(StdioServer {
            label: tools[0].name.clone(),
            client,
            released: Arc::clone(&self.released),
        })
    }
}

#[cfg(unix)]
#[tokio::test]
async fn servers_starting_together_each_own_a_child_of_their_own_tag() {
    let first = McpStdioClient::new(
        "/bin/sh",
        vec!["-c".to_owned(), TAGGED_STDIO_SERVER.to_owned()],
    );
    let second = McpStdioClient::new(
        "/bin/sh",
        vec!["-c".to_owned(), TAGGED_STDIO_SERVER.to_owned()],
    );

    let first_tools = first.tools_list().await.unwrap();
    let first_child = first.stdio_child().await.unwrap();
    let second_tools = second.tools_list().await.unwrap();
    let second_child = second.stdio_child().await.unwrap();

    assert_eq!(first_tools.len(), 1);
    assert_eq!(first_tools[0].name, first_child.spawn_tag().as_str());
    assert_eq!(second_tools[0].name, second_child.spawn_tag().as_str());
    assert_ne!(first_child.spawn_tag(), second_child.spawn_tag());
    assert_ne!(first_child.pid(), second_child.pid());
}

#[cfg(unix)]
#[tokio::test]
async fn stopping_one_profile_releases_its_stdio_child_and_leaves_the_others_serving() {
    let root = tempfile::tempdir().unwrap();
    let first = profile("p0", root.path());
    let second = profile("p1", root.path());
    let released = Arc::new(AtomicUsize::new(0));
    let coordinator = McpDiscoveryCoordinator::new(Arc::new(StdioDiscovery {
        released: Arc::clone(&released),
    }));
    coordinator
        .queue([first.clone(), second.clone()])
        .run()
        .await;
    let kept = coordinator.servers(&second.key()).unwrap();
    let kept_tag = kept.client.stdio_child().await.unwrap().spawn_tag().clone();
    assert_eq!(kept.label, kept_tag.as_str());

    coordinator
        .stop_boot_discovery(&first.key(), Duration::ZERO)
        .await;
    coordinator.shutdown_servers(&first.key());

    assert!(coordinator.servers(&first.key()).is_none());
    assert_eq!(released.load(Ordering::SeqCst), 1);
    assert_eq!(
        kept.client.stdio_child().await.unwrap().spawn_tag(),
        &kept_tag
    );
    assert_eq!(kept.client.tools_list().await.unwrap().len(), 1);
}

#[cfg(target_os = "linux")]
#[test]
fn a_claim_on_real_children_takes_the_tagged_one_and_no_other() {
    let tag = StdioSpawnTag::new();
    let tagged = shell_reading_stdin(Some(&tag));
    let plain = shell_reading_stdin(None);
    let candidates = BTreeSet::from([tagged.id(), plain.id()]);

    let claimed = claim_stdio_children(
        &BTreeSet::new(),
        &tag,
        || candidates.clone(),
        proc_child_environment,
        std::thread::sleep,
    );

    assert_eq!(claimed, BTreeSet::from([tagged.id()]));
    for mut child in [tagged, plain] {
        let _ = child.kill();
        let _ = child.wait();
    }
}
