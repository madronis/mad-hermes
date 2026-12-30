#![forbid(unsafe_code)]

//! Bounded MCP discovery for the profiles a gateway serves, kept off the readiness path.
//!
//! Discovery never holds up platforms or readiness: a dead server takes its whole connect
//! timeout. The profiles connect side by side, a few at a time, and a turn built before its
//! own profile is done waits for that profile alone.

use std::collections::BTreeMap;
use std::future::Future;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use hermes_core::{HermesError, HermesHome};
use serde_json::Value;
use tokio::sync::{Semaphore, watch};
use tokio::task::{JoinHandle, JoinSet};

use crate::mcp::{
    McpContainerRecord, McpContainerRegistry, process_is_alive, stop_tracked_container,
};

/// The discovery cache key for one raw `mcp_servers` entry: the fingerprint of
/// the coerced values the server receives, so a cache is keyed by what the
/// server is sent rather than by the spelling of the configuration.
///
/// The values are coerced exactly as [`crate::mcp::McpStdioClient::from_raw_yaml_config`]
/// sends them, so a numeric argument and its text spelling key alike.
#[must_use]
pub fn mcp_discovery_cache_key(raw: &Value) -> String {
    crate::mcp::mcp_config_fingerprint(raw)
}

/// Most profiles connecting their servers at once, across every batch.
///
/// Each profile may start several stdio servers, so the fan-out is bounded by profile.
pub const CONCURRENT_DISCOVERY_PROFILES: usize = 4;

/// How long a first turn waits before its chat is told which servers are still connecting.
pub const DISCOVERY_WAIT_NOTICE_AFTER: Duration = Duration::from_secs(2);

/// The home whose first discovery a profile waits for.
///
/// Discoveries are owed per home: profiles served from one home share a single discovery,
/// and a home served again gets a discovery of its own, apart from the one it was told to
/// end.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ProfileKey {
    /// The launch home of a single-profile gateway.
    Launch,
    /// A named profile served from its own home by a multiplexing gateway.
    Profile {
        /// Root directory of the profile's home.
        root: PathBuf,
        /// Name of the profile owning the home.
        name: String,
    },
}

/// A profile the gateway serves, with the home its servers are read from.
///
/// The home is `None` for a single-profile gateway, which reads its servers from the launch
/// home.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveryProfile {
    name: String,
    home: Option<HermesHome>,
}

impl DiscoveryProfile {
    /// A profile served under `name` from `home`, or from the launch home when `home` is
    /// `None`.
    pub fn new(name: impl Into<String>, home: Option<HermesHome>) -> Self {
        Self {
            name: name.into(),
            home,
        }
    }

    /// Name the profile is served under.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Home the profile's servers are read from; `None` for the launch home.
    #[must_use]
    pub fn home(&self) -> Option<&HermesHome> {
        self.home.as_ref()
    }

    /// Key of the home whose first discovery this profile waits for.
    #[must_use]
    pub fn key(&self) -> ProfileKey {
        match &self.home {
            None => ProfileKey::Launch,
            Some(home) => ProfileKey::Profile {
                root: home.root().to_path_buf(),
                name: home.profile().to_owned(),
            },
        }
    }
}

/// Why a profile's discovery did not connect its servers.
#[derive(Debug, thiserror::Error)]
pub enum DiscoveryError {
    /// The discovery was told to end. Nothing it started is kept, and since the servers
    /// are optional, this is no failure of the profile.
    #[error("this discovery was stopped before it connected")]
    Stopped,
    /// The profile's servers could not be connected; the profile goes without them.
    #[error(transparent)]
    Failed(#[from] HermesError),
}

/// Discovery of one profile's MCP servers, bound to the profile itself.
#[async_trait]
pub trait ProfileDiscovery: Send + Sync {
    /// What a finished discovery connected for the profile.
    ///
    /// The coordinator keeps it only while the discovery is still owed. A discovery that
    /// was told to end, or whose home was served again in the meantime, has its servers
    /// released instead, so it never replaces a newer discovery's.
    type Servers: Send + Sync + 'static;

    /// Connect the profile's servers inside the profile's own scope.
    ///
    /// A body that blocks, for example on another process's discovery lock, keeps
    /// `control` and reads it before it starts or registers a server.
    async fn discover(
        &self,
        profile: &DiscoveryProfile,
        control: &DiscoveryControl,
    ) -> Result<Self::Servers, DiscoveryError>;

    /// Names of the profile's servers that are still connecting, for a long wait's notice.
    fn connecting_servers(&self, _profile: &DiscoveryProfile) -> Vec<String> {
        Vec::new()
    }
}

/// What a discovery body reads while it connects a profile's servers.
#[derive(Clone)]
pub struct DiscoveryControl {
    record: Arc<BootDiscovery>,
}

impl DiscoveryControl {
    /// Whether this discovery was told to end, however long ago.
    ///
    /// A discovery that was told to end connects no server. Check this immediately before
    /// starting each one, and again after any wait that could have outlived the stop, such
    /// as a blocking wait for another process's discovery lock: the stop is seen whenever
    /// the discovery next looks.
    #[must_use]
    pub fn is_stopped(&self) -> bool {
        self.record.told_to_end.load(Ordering::Acquire)
    }

    /// Refuse to start a server for a discovery that was told to end.
    pub fn check(&self) -> Result<(), DiscoveryError> {
        if self.is_stopped() {
            Err(DiscoveryError::Stopped)
        } else {
            Ok(())
        }
    }

    /// Resolve once this discovery is told to end, at once if it already was.
    pub async fn stopped(&self) {
        wait_flag(self.record.stop.subscribe()).await;
    }
}

/// Whether the caller of a discovery wait may go on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscoveryWait {
    /// The profile's discovery has ended, or none is owed: go on with what it connected.
    Ready,
    /// The caller's own stop ended the wait. The discovery goes on for the profile's
    /// other turns.
    Stopped,
    /// The gateway is stopping: nothing that waited for this discovery may start work.
    Interrupted,
}

/// A served home's first discovery, owed since the gateway started serving it.
struct BootDiscovery {
    key: ProfileKey,
    profile: DiscoveryProfile,
    /// The gateway is stopping: whatever waited for this discovery must not start work.
    interrupted: AtomicBool,
    /// Told to end: a stop that landed before the discovery connected is still seen.
    told_to_end: AtomicBool,
    ended: watch::Sender<bool>,
    stop: watch::Sender<bool>,
}

impl BootDiscovery {
    fn new(profile: DiscoveryProfile) -> Self {
        Self {
            key: profile.key(),
            profile,
            interrupted: AtomicBool::new(false),
            told_to_end: AtomicBool::new(false),
            ended: watch::channel(false).0,
            stop: watch::channel(false).0,
        }
    }

    fn is_interrupted(&self) -> bool {
        self.interrupted.load(Ordering::Acquire)
    }

    fn was_told_to_end(&self) -> bool {
        self.told_to_end.load(Ordering::Acquire)
    }

    /// Tell this discovery to end, and every body still holding it to connect no server.
    fn tell_to_end(&self) {
        self.told_to_end.store(true, Ordering::Release);
        // A plain send is dropped while nobody has subscribed, and a body that only
        // looks later must still see the stop at once, so the flag is latched in.
        self.stop.send_replace(true);
    }

    /// Resolve once this discovery has ended, however it ended.
    async fn wait_ended(&self) {
        wait_flag(self.ended.subscribe()).await;
    }

    /// Resolve once this discovery is told to end, at once if it already was.
    async fn wait_stop(&self) {
        wait_flag(self.stop.subscribe()).await;
    }
}

/// Resolve when a flag turns `true`, whether that happened before or after subscribing.
async fn wait_flag(mut flag: watch::Receiver<bool>) {
    loop {
        if *flag.borrow_and_update() {
            return;
        }
        if flag.changed().await.is_err() {
            return;
        }
    }
}

struct DiscoveryState<D: ?Sized + ProfileDiscovery> {
    owed: BTreeMap<ProfileKey, Arc<BootDiscovery>>,
    running: BTreeMap<ProfileKey, Arc<BootDiscovery>>,
    servers: BTreeMap<ProfileKey, Arc<D::Servers>>,
}

impl<D: ?Sized + ProfileDiscovery> DiscoveryState<D> {
    /// Whether `record` is still what the home owes and what is running for it.
    fn is_current(&self, key: &ProfileKey, record: &Arc<BootDiscovery>) -> bool {
        let owns_slot = self
            .running
            .get(key)
            .is_some_and(|running| Arc::ptr_eq(running, record));
        let owed = self
            .owed
            .get(key)
            .is_some_and(|owed| Arc::ptr_eq(owed, record));
        owns_slot && owed
    }
}

struct CoordinatorInner<D: ?Sized + ProfileDiscovery> {
    discovery: Arc<D>,
    slots: Arc<Semaphore>,
    /// The gateway has stopped this coordinator for good: a wait that has not looked
    /// yet ends interrupted instead of going on, and no discovery starts afterwards.
    interrupted: AtomicBool,
    state: Mutex<DiscoveryState<D>>,
}

impl<D: ?Sized + ProfileDiscovery> CoordinatorInner<D> {
    fn lock(&self) -> MutexGuard<'_, DiscoveryState<D>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether the gateway has ended this coordinator's discoveries for good.
    fn is_interrupted(&self) -> bool {
        self.interrupted.load(Ordering::Acquire)
    }

    /// End every owed discovery: forget them, mark every owed or running record
    /// interrupted, and return the running records so their caller tells them to end.
    ///
    /// Whatever waited for them is released by the mark, and a discovery still waiting,
    /// for another process's lock, connects no server once it has been told. The stop is
    /// also kept for waits that have not looked yet, so nothing that was waiting when
    /// the gateway stopped, or only looks afterwards, goes on to start work.
    fn interrupt(&self) -> Vec<Arc<BootDiscovery>> {
        self.interrupted.store(true, Ordering::Release);
        let mut state = self.lock();
        let owed = std::mem::take(&mut state.owed);
        let running = std::mem::take(&mut state.running);
        for record in owed.values().chain(running.values()) {
            record.interrupted.store(true, Ordering::Release);
        }
        running.into_values().collect()
    }

    /// Forget the discoveries a batch queued that are still its own. One queued for the
    /// same home by a later batch is left alone. Return any still running so the caller
    /// can tell them to end without holding the state lock.
    fn drop_owed(&self, records: &[(ProfileKey, Arc<BootDiscovery>)]) -> Vec<Arc<BootDiscovery>> {
        let mut state = self.lock();
        let mut running_records = Vec::new();
        for (key, record) in records {
            if state
                .owed
                .get(key)
                .is_some_and(|owed| Arc::ptr_eq(owed, record))
            {
                let _ = state.owed.remove(key);
                if state
                    .running
                    .get(key)
                    .is_some_and(|running| Arc::ptr_eq(running, record))
                {
                    running_records.extend(state.running.remove(key));
                }
            }
        }
        running_records
    }
}

impl<D> CoordinatorInner<D>
where
    D: ProfileDiscovery + 'static,
{
    /// The home's running discovery, started now if `record` is still what the home owes.
    ///
    /// `None` when the gateway is stopping or the home owes another discovery in its
    /// place, so no caller waits for that one in place of its own.
    fn start_boot_discovery(
        self: &Arc<Self>,
        key: &ProfileKey,
        record: &Arc<BootDiscovery>,
    ) -> Option<Arc<BootDiscovery>> {
        let mut state = self.lock();
        if self.is_interrupted()
            || !state
                .owed
                .get(key)
                .is_some_and(|owed| Arc::ptr_eq(owed, record))
        {
            return None;
        }
        if let Some(running) = state.running.get(key) {
            return Some(Arc::clone(running));
        }
        let _ = state.running.insert(key.clone(), Arc::clone(record));
        drop(state);
        self.spawn_discovery(Arc::clone(record));
        Some(Arc::clone(record))
    }

    fn spawn_discovery(self: &Arc<Self>, record: Arc<BootDiscovery>) {
        let inner = Arc::clone(self);
        let discovery = Arc::clone(&self.discovery);
        tokio::spawn(async move {
            let control = DiscoveryControl {
                record: Arc::clone(&record),
            };
            let profile = record.profile.clone();
            let started = Instant::now();
            tracing::info!(profile = %profile.name, "MCP tool discovery starting");
            let outcome = tokio::select! {
                biased;
                () = control.stopped() => Err(DiscoveryError::Stopped),
                outcome = discovery.discover(&profile, &control) => outcome,
            };
            inner.finish(&record, outcome, started);
        });
    }

    /// Keep what the discovery connected only while it is still the home's own, then
    /// leave the home's slot to whichever discovery the home owes next.
    fn finish(
        &self,
        record: &Arc<BootDiscovery>,
        outcome: Result<D::Servers, DiscoveryError>,
        started: Instant,
    ) {
        let key = &record.key;
        let mut state = self.lock();
        let current =
            state.is_current(key, record) && !record.was_told_to_end() && !record.is_interrupted();
        let elapsed = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        let mut released: Option<D::Servers> = None;
        let previous = match outcome {
            Ok(servers) if current => {
                let previous = state.servers.insert(key.clone(), Arc::new(servers));
                tracing::info!(
                    profile = %record.profile.name,
                    elapsed_ms = elapsed,
                    "MCP tool discovery finished"
                );
                previous
            }
            Ok(servers) => {
                released = Some(servers);
                tracing::info!(
                    profile = %record.profile.name,
                    "MCP tool discovery stopped before its servers were kept"
                );
                None
            }
            Err(DiscoveryError::Stopped) => {
                tracing::info!(
                    profile = %record.profile.name,
                    elapsed_ms = elapsed,
                    "MCP tool discovery stopped"
                );
                None
            }
            Err(DiscoveryError::Failed(error)) => {
                tracing::warn!(
                    profile = %record.profile.name,
                    elapsed_ms = elapsed,
                    %error,
                    "MCP tool discovery failed"
                );
                None
            }
        };
        if state
            .running
            .get(key)
            .is_some_and(|running| Arc::ptr_eq(running, record))
        {
            let _ = state.running.remove(key);
        }
        if state
            .owed
            .get(key)
            .is_some_and(|owed| Arc::ptr_eq(owed, record))
        {
            let _ = state.owed.remove(key);
        }
        drop(state);
        drop(released);
        drop(previous);
        // The end is latched in for the same reason as the stop: a plain send is dropped
        // while nobody has subscribed, and a discovery that ends before its first waiter
        // looks would otherwise leave every later wait_ended waiting forever.
        record.ended.send_replace(true);
    }

    /// The text a long wait shows: which of the profile's servers are still connecting.
    fn wait_notice(&self, profile: &DiscoveryProfile) -> String {
        let names = self.discovery.connecting_servers(profile);
        if names.is_empty() {
            return "Waiting for MCP servers to connect".to_owned();
        }
        format!("Waiting for MCP servers to connect: {}", names.join(", "))
    }

    fn shutdown_all_servers(&self) {
        let mut state = self.lock();
        let servers = std::mem::take(&mut state.servers);
        drop(servers);
    }
}

/// Coordinator of the MCP discovery owed to the profiles a gateway serves.
pub struct McpDiscoveryCoordinator<D: ?Sized + ProfileDiscovery> {
    inner: Arc<CoordinatorInner<D>>,
    notice_after: Duration,
    /// The Docker MCP containers this gateway's connections started, tracked by
    /// default and ended when the gateway exits.
    containers: Option<Arc<McpContainerRegistry>>,
}

impl<D: ?Sized + ProfileDiscovery> Clone for McpDiscoveryCoordinator<D> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            notice_after: self.notice_after,
            containers: self.containers.clone(),
        }
    }
}

impl<D> McpDiscoveryCoordinator<D>
where
    D: ProfileDiscovery + 'static,
{
    /// Discover through `discovery`, with most [`CONCURRENT_DISCOVERY_PROFILES`] profiles
    /// connecting at once.
    pub fn new(discovery: Arc<D>) -> Self {
        Self::build(
            discovery,
            CONCURRENT_DISCOVERY_PROFILES,
            DISCOVERY_WAIT_NOTICE_AFTER,
        )
    }

    /// Same, with room for `slots` profiles connecting at once.
    pub fn with_slots(discovery: Arc<D>, slots: usize) -> Self {
        Self::build(discovery, slots, DISCOVERY_WAIT_NOTICE_AFTER)
    }

    /// Same, with a first turn's wait naming its servers once it lasts `notice_after`.
    #[must_use]
    pub fn with_notice_after(mut self, notice_after: Duration) -> Self {
        self.notice_after = notice_after;
        self
    }

    /// Same, ending the Docker MCP containers `containers` tracks when the
    /// gateway exits.
    #[must_use]
    pub fn with_container_registry(mut self, containers: Arc<McpContainerRegistry>) -> Self {
        self.containers = Some(containers);
        self
    }

    fn build(discovery: Arc<D>, slots: usize, notice_after: Duration) -> Self {
        Self {
            inner: Arc::new(CoordinatorInner {
                discovery,
                slots: Arc::new(Semaphore::new(slots.max(1))),
                interrupted: AtomicBool::new(false),
                state: Mutex::new(DiscoveryState {
                    owed: BTreeMap::new(),
                    running: BTreeMap::new(),
                    servers: BTreeMap::new(),
                }),
            }),
            notice_after,
            containers: Some(Arc::new(McpContainerRegistry::new())),
        }
    }

    /// Plan every Docker MCP container the gateway owns for the gateway exit,
    /// so a hard exit that waits for no thread ends them.
    #[must_use]
    pub fn plan_gateway_exit_containers(&self) -> Vec<crate::mcp::McpContainerRecord> {
        let Some(containers) = &self.containers else {
            return Vec::new();
        };
        let planned = containers.plan_gateway_exit(Instant::now());
        for record in &planned {
            tracing::info!(
                label = %record.label,
                server = %record.server,
                owner_pid = record.owner_pid,
                "MCP container planned for gateway exit"
            );
        }
        planned
    }

    /// End the Docker MCP containers `planned` tracks, best effort and bounded,
    /// before the gateway exits.
    pub fn end_gateway_exit_containers(&self, planned: &[McpContainerRecord]) {
        end_planned_gateway_exit_containers(planned);
    }

    /// Reap the Docker MCP containers whose owning Hermes process died, best
    /// effort, so a crashed gateway does not leave its servers running.
    pub fn reap_orphan_containers(&self) {
        let Some(containers) = &self.containers else {
            return;
        };
        let planned = containers.plan_orphan_reaping(Instant::now(), process_is_alive);
        for record in &planned {
            tracing::info!(
                label = %record.label,
                server = %record.server,
                owner_pid = record.owner_pid,
                "MCP container reaped for a dead owner"
            );
            stop_tracked_container(record);
        }
        for record in planned {
            containers.remove(&record.label);
        }
    }

    /// Owe each profile's home its first discovery, and return the batch that runs them.
    ///
    /// From here on a turn of these profiles waits for that discovery, and starts it
    /// itself when nothing else has. Call it before anything can run a turn for them.
    /// A home already owed keeps the record its earlier waiters hold: a profile queued
    /// before its adapters start and again after them is owed one discovery, not two.
    pub fn queue(&self, profiles: impl IntoIterator<Item = DiscoveryProfile>) -> DiscoveryBatch<D> {
        self.reap_orphan_containers();
        let mut records = Vec::new();
        let mut stale_servers = Vec::new();
        let mut state = self.inner.lock();
        for profile in profiles {
            let key = profile.key();
            if !state.owed.contains_key(&key) {
                stale_servers.extend(state.servers.remove(&key));
            }
            let record = state
                .owed
                .entry(key.clone())
                .or_insert_with(|| Arc::new(BootDiscovery::new(profile)))
                .clone();
            records.push((key, record));
        }
        drop(state);
        drop(stale_servers);
        DiscoveryBatch {
            inner: Arc::clone(&self.inner),
            records,
        }
    }

    /// Run a batch beside the platforms, without waiting for it, and return the task a
    /// gateway stop ends.
    ///
    /// Platforms and readiness never wait on it: tools found later still connect, and a
    /// profile's first turn waits for that profile alone.
    pub fn start(&self, batch: DiscoveryBatch<D>) -> DiscoveryTask {
        DiscoveryTask {
            handle: Some(tokio::spawn(batch.run())),
        }
    }

    /// Whether the home's first discovery is still owed, which is when a turn for it waits.
    #[must_use]
    pub fn owes_boot_discovery(&self, key: &ProfileKey) -> bool {
        self.inner.lock().owed.contains_key(key)
    }

    /// Before an agent fixes its tool list: wait until this profile's own first discovery
    /// has ended, ahead of any profile queued before it.
    ///
    /// Nothing is owed, or the discovery has ended: the caller goes on. `stopped` resolves
    /// for this caller alone: the wait ends, and the discovery goes on for the profile's
    /// other turns. The gateway is stopping: the caller must not start work. The wait has
    /// no limit of its own, since it ends by the connect limits that bound each server;
    /// one that outlasts the notice delay tells `on_status` which servers are connecting,
    /// once. The profile's discovery is started here when nothing else has.
    pub async fn wait_for_boot_discovery<S>(
        &self,
        profile: &DiscoveryProfile,
        mut on_status: impl FnMut(String),
        stopped: S,
    ) -> DiscoveryWait
    where
        S: Future<Output = ()>,
    {
        let key = profile.key();
        let owed = {
            let state = self.inner.lock();
            // A wait that first runs after the gateway's stop took its record has no way
            // to tell a stopping gateway from a home that owes nothing, so the stop is
            // kept here: nothing that was waiting when the gateway stopped starts work.
            if self.inner.is_interrupted() {
                return DiscoveryWait::Interrupted;
            }
            state.owed.get(&key).cloned()
        };
        let Some(record) = owed else {
            return DiscoveryWait::Ready;
        };
        let Some(running) = self.inner.start_boot_discovery(&key, &record) else {
            return settled(&self.inner, &record);
        };
        let notice = tokio::time::sleep(self.notice_after);
        let told = running.wait_stop();
        let ended = running.wait_ended();
        tokio::pin!(stopped, notice, told, ended);
        let mut noticed = false;
        let mut told_seen = false;
        loop {
            tokio::select! {
                biased;
                () = &mut told, if !told_seen => {
                    told_seen = true;
                    if self.inner.is_interrupted() || running.is_interrupted() {
                        return DiscoveryWait::Interrupted;
                    }
                }
                () = &mut stopped => return DiscoveryWait::Stopped,
                () = &mut ended => break,
                () = &mut notice, if !noticed => {
                    noticed = true;
                    on_status(self.inner.wait_notice(&running.profile));
                }
            }
        }
        settled(&self.inner, &running)
    }

    /// A home is no longer served: forget the discovery it is owed and end the one running.
    ///
    /// Waits up to `timeout` for that discovery to end. It is told to end first, so a
    /// discovery that outlives the timeout still connects no server: the stop is seen
    /// whenever the discovery next looks, and nothing it connects afterwards is kept.
    pub async fn stop_boot_discovery(&self, key: &ProfileKey, timeout: Duration) {
        let record = {
            let mut state = self.inner.lock();
            let _ = state.owed.remove(key);
            state.running.remove(key)
        };
        let Some(record) = record else {
            return;
        };
        record.tell_to_end();
        let _ = tokio::time::timeout(timeout, record.wait_ended()).await;
    }

    /// The whole gateway is stopping and its grace is spent: end every owed discovery, and
    /// with it the waits of turns that have no agent to interrupt yet.
    pub fn interrupt_boot_discovery(&self) {
        for record in self.inner.interrupt() {
            record.tell_to_end();
        }
        let planned = self.plan_gateway_exit_containers();
        self.end_gateway_exit_containers(&planned);
    }

    /// The MCP teardown of one home: release the servers its discovery connected.
    pub fn shutdown_servers(&self, key: &ProfileKey) {
        let servers = self.inner.lock().servers.remove(key);
        drop(servers);
    }

    /// The gateway is stopping: end every owed discovery, release every connected server,
    /// and wait up to `grace` for the running discoveries to end.
    ///
    /// Returns false when a discovery outlived the grace. It was told to end all the same,
    /// so it connects no server afterwards. The container commands run on the blocking
    /// pool, so they never block a Tokio worker thread.
    pub async fn shutdown(&self, grace: Duration) -> bool {
        let told = self.inner.interrupt();
        for record in &told {
            record.tell_to_end();
        }
        self.inner.shutdown_all_servers();
        let planned = self.plan_gateway_exit_containers();
        let _ = tokio::task::spawn_blocking(move || end_planned_gateway_exit_containers(&planned))
            .await;
        tokio::time::timeout(grace, async {
            for record in &told {
                record.wait_ended().await;
            }
        })
        .await
        .is_ok()
    }

    /// What the home's finished discovery connected, for as long as the home is served.
    #[must_use]
    pub fn servers(&self, key: &ProfileKey) -> Option<Arc<D::Servers>> {
        self.inner.lock().servers.get(key).cloned()
    }
}

/// End the Docker MCP containers `planned` tracks, best effort and bounded.
///
/// The blocking body of [`McpDiscoveryCoordinator::end_gateway_exit_containers`],
/// offloaded to the blocking pool so a synchronous container command never
/// blocks a Tokio worker thread.
fn end_planned_gateway_exit_containers(planned: &[McpContainerRecord]) {
    for record in planned {
        tracing::info!(
            label = %record.label,
            server = %record.server,
            owner_pid = record.owner_pid,
            "MCP container ending for gateway exit"
        );
        stop_tracked_container(record);
    }
}

/// The caller goes on unless the gateway stopped the discovery it waited for.
fn settled<D: ?Sized + ProfileDiscovery>(
    inner: &CoordinatorInner<D>,
    record: &BootDiscovery,
) -> DiscoveryWait {
    if inner.is_interrupted() || record.is_interrupted() {
        DiscoveryWait::Interrupted
    } else {
        DiscoveryWait::Ready
    }
}

/// The discoveries owed by one call to queue, each bound to the record that call queued.
pub struct DiscoveryBatch<D: ?Sized + ProfileDiscovery> {
    inner: Arc<CoordinatorInner<D>>,
    records: Vec<(ProfileKey, Arc<BootDiscovery>)>,
}

impl<D> DiscoveryBatch<D>
where
    D: ProfileDiscovery + 'static,
{
    /// Run these discoveries, most of the coordinator's slots at a time, and wait for each.
    ///
    /// A home the gateway served again meanwhile, or told to end, is not started by this
    /// batch in place of its own discovery. Dropping the returned future, as a gateway
    /// stop does, ends every owed discovery: profiles that have not started never do, and
    /// the ones still connecting are told to end before the MCP teardown runs. That holds
    /// from the moment of this call, so a batch stopped before it first runs ends too.
    pub fn run(self) -> impl Future<Output = ()> + Send {
        let mut guard = BatchGuard {
            inner: Arc::clone(&self.inner),
            records: self.records,
            finished: false,
        };
        async move {
            guard.wait_for_records().await;
            guard.finish();
        }
    }

    /// Forget the discoveries this batch queued that are still its own, ending any that
    /// another caller already started. One a later batch queued for the same home stays owed.
    pub fn discard(self) {
        for record in self.inner.drop_owed(&self.records) {
            record.tell_to_end();
        }
    }
}

impl<D> BatchGuard<D>
where
    D: ProfileDiscovery + 'static,
{
    /// Start or join each record with a slot held, and wait for it to end before the
    /// slot is given back.
    async fn wait_for_records(&mut self) {
        let mut waiting = JoinSet::new();
        for (key, record) in &self.records {
            let permit = self.inner.slots.clone().acquire_owned().await;
            let Ok(permit) = permit else {
                break;
            };
            let Some(record) = self.inner.start_boot_discovery(key, record) else {
                continue;
            };
            waiting.spawn(async move {
                record.wait_ended().await;
                drop(permit);
            });
        }
        while waiting.join_next().await.is_some() {}
    }

    /// Mark the batch as ended, so dropping it forgets its records without ending
    /// discoveries the way a gateway stop does.
    fn finish(mut self) {
        self.finished = true;
        drop(self);
    }
}

/// Ends every owed discovery when the batch it belongs to is dropped before it ran to the
/// end, then forgets the records that batch queued.
struct BatchGuard<D: ?Sized + ProfileDiscovery> {
    inner: Arc<CoordinatorInner<D>>,
    records: Vec<(ProfileKey, Arc<BootDiscovery>)>,
    finished: bool,
}

impl<D: ?Sized + ProfileDiscovery> Drop for BatchGuard<D> {
    fn drop(&mut self) {
        if !self.finished {
            // The gateway is stopping, with or without turns to interrupt: a discovery
            // still waiting for a lock must not connect after the MCP teardown.
            for record in self.inner.interrupt() {
                record.tell_to_end();
            }
        }
        for record in self.inner.drop_owed(&self.records) {
            record.tell_to_end();
        }
    }
}

/// A discovery batch running beside the platforms, ended by a gateway stop.
///
/// Dropping the task ends its batch the same way a gateway stop does.
#[derive(Debug)]
pub struct DiscoveryTask {
    handle: Option<JoinHandle<()>>,
}

impl DiscoveryTask {
    /// End the batch as a gateway stop does: the discoveries it still owes never start,
    /// and the ones connecting are told to end.
    pub fn stop(&self) {
        if let Some(handle) = &self.handle {
            handle.abort();
        }
    }

    /// Whether the batch has ended.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.handle.as_ref().is_none_or(JoinHandle::is_finished)
    }

    /// Wait for the batch to end.
    pub async fn join(mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.await;
        }
    }
}

impl Drop for DiscoveryTask {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use async_trait::async_trait;

    use super::*;
    use crate::mcp::{McpContainerRecord, McpContainerRegistry};

    /// A discovery that connects no server, for the coordinator's lifecycle.
    struct EmptyDiscovery;

    #[async_trait]
    impl ProfileDiscovery for EmptyDiscovery {
        type Servers = BTreeMap<String, String>;

        async fn discover(
            &self,
            _profile: &DiscoveryProfile,
            _control: &DiscoveryControl,
        ) -> Result<Self::Servers, DiscoveryError> {
            Ok(BTreeMap::new())
        }
    }

    #[test]
    fn gateway_exit_plans_every_tracked_container() {
        let discovery = Arc::new(EmptyDiscovery);
        let containers = Arc::new(McpContainerRegistry::new());
        let now = Instant::now();
        containers.register(McpContainerRecord::new("conn-a", "server-a", 100).beginning_stop(now));
        containers.register(McpContainerRecord::new("conn-b", "server-b", 100));
        let coordinator = McpDiscoveryCoordinator::with_slots(discovery, 1)
            .with_container_registry(Arc::clone(&containers));
        let planned = coordinator.plan_gateway_exit_containers();
        assert_eq!(
            planned
                .iter()
                .map(|record| record.label.as_str())
                .collect::<Vec<_>>(),
            vec!["conn-a", "conn-b"],
            "a hard gateway exit plans every tracked container, even one whose stop never began"
        );
    }

    #[test]
    fn a_fresh_coordinator_plans_no_container() {
        let discovery = Arc::new(EmptyDiscovery);
        let coordinator = McpDiscoveryCoordinator::with_slots(discovery, 1);
        assert_eq!(
            coordinator.plan_gateway_exit_containers(),
            Vec::<McpContainerRecord>::new()
        );
    }

    #[tokio::test]
    async fn shutdown_ends_the_gateway_and_plans_its_containers() {
        let discovery = Arc::new(EmptyDiscovery);
        let containers = Arc::new(McpContainerRegistry::new());
        let now = Instant::now();
        containers.register(McpContainerRecord::new("conn-a", "server-a", 100).beginning_stop(now));
        let coordinator = McpDiscoveryCoordinator::with_slots(discovery, 1)
            .with_container_registry(Arc::clone(&containers));
        assert!(coordinator.shutdown(Duration::from_millis(10)).await);
        assert_eq!(
            coordinator
                .plan_gateway_exit_containers()
                .iter()
                .map(|record| record.label.as_str())
                .collect::<Vec<_>>(),
            vec!["conn-a"]
        );
    }
}
