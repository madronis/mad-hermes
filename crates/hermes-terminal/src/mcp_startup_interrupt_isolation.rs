//! Interrupt isolation for MCP startup discovery.
//!
//! A profile's first MCP discovery runs on its own thread and polls an interrupt
//! flag to learn that the gateway is stopping. The operating system reuses
//! thread identities, so a flag keyed by thread can outlive its thread and stop
//! whichever thread is next to reuse the identity. Every attempt here owns its
//! flag instead ([`DiscoveryAttempt`]) and shares it with no other attempt: an
//! interrupt reaches exactly the attempt it was aimed at, however late it lands.
//!
//! [`StartupDiscoveries`] holds one slot per profile home and records the
//! home's running attempt weakly. A slot is occupied exactly while its attempt
//! is alive: the attempt releases it when it is dropped, which also happens
//! when the discovery unwinds. A flag is only ever set, never cleared; it
//! lives and dies with its attempt, so the next attempt of the same home always
//! starts clear.
//!
//! Interrupting resolves and flags attempts under the registry lock, which
//! [`StartupDiscoveries::begin`] and [`StartupDiscoveries::take`] take as well:
//! no home changes occupant between an interrupt resolving an attempt and
//! setting its flag.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::thread::{self, JoinHandle};

/// The startup discoveries running per profile home.
#[derive(Debug, Default)]
pub struct StartupDiscoveries {
    /// The running attempt of each home, held weakly so that an ended attempt
    /// frees its home without touching the registry. The entry of an ended
    /// attempt stays until its home begins another.
    slots: Mutex<BTreeMap<String, Weak<AtomicBool>>>,
}

impl StartupDiscoveries {
    /// A registry with no running discovery.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: Mutex::new(BTreeMap::new()),
        }
    }

    /// Starts an attempt for `home_key` whose interrupt flag is clear.
    ///
    /// Returns `None` while a discovery is running for that home; the caller
    /// then waits for it instead of starting another.
    #[must_use]
    pub fn begin(&self, home_key: &str) -> Option<DiscoveryAttempt> {
        let mut slots = self.locked();
        let slot = slots.entry(home_key.to_owned()).or_default();
        if slot.upgrade().is_some() {
            return None;
        }
        let attempt = DiscoveryAttempt {
            interrupted: Arc::new(AtomicBool::new(false)),
        };
        *slot = Arc::downgrade(&attempt.interrupted);
        Some(attempt)
    }

    /// Whether `home_key` has a live attempt: started and not yet dropped.
    #[must_use]
    pub fn is_running(&self, home_key: &str) -> bool {
        self.locked()
            .get(home_key)
            .is_some_and(|slot| slot.upgrade().is_some())
    }

    /// Tells every running discovery to stop and returns how many there were.
    ///
    /// An attempt that was started but not yet spawned is told as well, so it
    /// ends as soon as it runs. An attempt that already ended is not running
    /// and is left alone.
    pub fn interrupt_all(&self) -> usize {
        self.locked()
            .values()
            .filter_map(Weak::upgrade)
            .inspect(|running| running.store(true, Ordering::Release))
            .count()
    }

    /// Removes the attempt running for `home_key` and returns it, leaving the
    /// home free for its next attempt.
    ///
    /// Interrupting the returned attempt is the caller's business: however
    /// late that interrupt lands, it reaches this attempt and no other.
    #[must_use]
    pub fn take(&self, home_key: &str) -> Option<DiscoveryAttempt> {
        let running = self.locked().remove(home_key)?;
        running
            .upgrade()
            .map(|interrupted| DiscoveryAttempt { interrupted })
    }

    /// The registry's slots.
    ///
    /// A panic of a caller holding the lock leaves the map intact: every
    /// operation on it completes before the lock is released, so the state
    /// is never half up to date.
    fn locked(&self) -> MutexGuard<'_, BTreeMap<String, Weak<AtomicBool>>> {
        self.slots.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// One startup discovery attempt and the interrupt flag that only it answers to.
///
/// Clones share the flag and each keeps the attempt's home occupied, so an
/// attempt is handed to [`DiscoveryAttempt::spawn`] rather than kept.
#[derive(Clone, Debug)]
pub struct DiscoveryAttempt {
    /// Set by an interrupt and never cleared: the attempt's answer to
    /// [`DiscoveryAttempt::is_interrupted`].
    interrupted: Arc<AtomicBool>,
}

impl DiscoveryAttempt {
    /// Tells this attempt to stop; [`Self::is_interrupted`] answers `true` from
    /// then on.
    pub fn interrupt(&self) {
        self.interrupted.store(true, Ordering::Release);
    }

    /// Whether this attempt was told to stop.
    #[must_use]
    pub fn is_interrupted(&self) -> bool {
        self.interrupted.load(Ordering::Acquire)
    }

    /// Runs `discover` on a new thread named `name`, lending it this attempt.
    ///
    /// The attempt moves into the thread and keeps the home occupied until
    /// `discover` has returned or unwound.
    ///
    /// # Errors
    ///
    /// Returns the error of a failed spawn. The attempt is dropped with it, so
    /// the home is free again.
    pub fn spawn<T, F>(self, name: impl Into<String>, discover: F) -> io::Result<JoinHandle<T>>
    where
        F: FnOnce(&Self) -> T + Send + 'static,
        T: Send + 'static,
    {
        thread::Builder::new()
            .name(name.into())
            .spawn(move || discover(&self))
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use std::sync::Barrier;
    use std::sync::mpsc::{self, Sender};

    use super::*;

    /// A discovery that waits to be released, then reports whether it was
    /// interrupted.
    struct GatedDiscovery {
        release: Sender<()>,
        worker: JoinHandle<bool>,
    }

    impl GatedDiscovery {
        /// Starts the discovery for `home_key`, which runs until
        /// [`Self::finish`] releases it.
        fn start(discoveries: &StartupDiscoveries, home_key: &str) -> Self {
            let started = discoveries.begin(home_key).expect("the home is free");
            assert!(
                !started.is_interrupted(),
                "a new attempt starts interrupted"
            );
            let (release, gate) = mpsc::channel();
            let worker = started
                .spawn(home_key, move |attempt| {
                    let _ = gate.recv();
                    attempt.is_interrupted()
                })
                .expect("the discovery thread spawns");
            Self { release, worker }
        }

        /// Releases the discovery and returns whether it saw itself
        /// interrupted.
        fn finish(self) -> bool {
            let _ = self.release.send(());
            self.worker
                .join()
                .expect("the discovery thread does not panic")
        }
    }

    #[test]
    fn interrupting_an_in_flight_discovery_cancels_that_attempt_only() {
        let discoveries = StartupDiscoveries::new();
        let first = GatedDiscovery::start(&discoveries, "home-a");
        let sibling = GatedDiscovery::start(&discoveries, "home-b");

        let stopped = discoveries.take("home-a").expect("home-a is running");
        stopped.interrupt();

        assert!(
            !discoveries.is_running("home-a"),
            "the stopped attempt left its home"
        );
        assert!(discoveries.is_running("home-b"));
        assert!(first.finish(), "the interrupted discovery stops");
        assert!(!sibling.finish(), "the other discovery is untouched");
    }

    #[test]
    fn interrupting_every_discovery_reaches_each_one_where_it_runs() {
        let discoveries = StartupDiscoveries::new();
        let homes = ["home-a", "home-b", "home-c"];
        let running: Vec<GatedDiscovery> = homes
            .iter()
            .map(|&home| GatedDiscovery::start(&discoveries, home))
            .collect();

        assert_eq!(discoveries.interrupt_all(), homes.len());

        for (home, discovery) in homes.into_iter().zip(running) {
            assert!(discovery.finish(), "{home} was told to stop");
            assert!(!discoveries.is_running(home));
        }
    }

    #[test]
    fn a_late_interrupt_does_not_reach_the_discovery_that_replaced_it() {
        let discoveries = StartupDiscoveries::new();
        let first = GatedDiscovery::start(&discoveries, "home");

        // The gateway resolves the attempt to interrupt; its home is free
        // for a successor at once.
        let stopped = discoveries.take("home").expect("home is running");
        let second = GatedDiscovery::start(&discoveries, "home");

        // The stopped discovery ends first; its exit must not disturb the
        // successor that already runs in its home.
        assert!(
            !first.finish(),
            "nothing had interrupted the first discovery yet"
        );
        assert!(
            discoveries.is_running("home"),
            "the successor keeps its home"
        );

        // The interrupt lands only now, with the successor already running.
        stopped.interrupt();
        assert!(stopped.is_interrupted());
        assert!(
            !second.finish(),
            "the late interrupt reached the newer discovery"
        );

        // The registry addresses whatever runs now and nothing from before.
        let third = GatedDiscovery::start(&discoveries, "home");
        assert_eq!(discoveries.interrupt_all(), 1);
        assert!(third.finish());
    }

    #[test]
    fn concurrent_discoveries_stay_isolated() {
        let discoveries = StartupDiscoveries::new();
        let running: Vec<GatedDiscovery> = ["home-a", "home-b", "home-c", "home-d"]
            .map(|home| GatedDiscovery::start(&discoveries, home))
            .into_iter()
            .collect();

        let stopped = discoveries.take("home-a").expect("home-a is running");
        let untouched = discoveries.take("home-b").expect("home-b is running");
        stopped.interrupt();
        assert_eq!(
            discoveries.interrupt_all(),
            2,
            "home-c and home-d are the homes still registered"
        );

        let seen: Vec<bool> = running.into_iter().map(GatedDiscovery::finish).collect();
        assert_eq!(seen, [true, false, true, true]);
        assert!(!untouched.is_interrupted());
    }

    #[test]
    fn sequential_discoveries_of_one_home_each_start_clear() {
        let discoveries = StartupDiscoveries::new();
        for interrupted in [false, true, true, false] {
            let discovery = GatedDiscovery::start(&discoveries, "home");
            assert!(
                discoveries.begin("home").is_none(),
                "a home runs one discovery at a time"
            );
            if interrupted {
                assert_eq!(discoveries.interrupt_all(), 1);
            }
            assert_eq!(discovery.finish(), interrupted);
            assert!(
                !discoveries.is_running("home"),
                "an ended discovery frees its home"
            );
        }
    }

    #[test]
    fn concurrent_starts_of_one_home_yield_a_single_attempt() {
        const STARTERS: usize = 8;
        let discoveries = Arc::new(StartupDiscoveries::new());
        let barrier = Arc::new(Barrier::new(STARTERS));
        let workers: Vec<JoinHandle<Option<DiscoveryAttempt>>> = (0..STARTERS)
            .map(|_| {
                let registry = Arc::clone(&discoveries);
                let rendezvous = Arc::clone(&barrier);
                thread::spawn(move || {
                    rendezvous.wait();
                    registry.begin("home")
                })
            })
            .collect();

        let attempts: Vec<Option<DiscoveryAttempt>> = workers
            .into_iter()
            .map(|handle| handle.join().expect("a starter thread panicked"))
            .collect();
        assert_eq!(attempts.iter().filter(|slot| slot.is_some()).count(), 1);
        assert!(discoveries.is_running("home"));
        drop(attempts);
        assert!(
            !discoveries.is_running("home"),
            "an attempt nobody runs frees its home once dropped"
        );
        assert_eq!(discoveries.interrupt_all(), 0);
    }

    #[test]
    fn a_panicking_discovery_frees_its_home() {
        let discoveries = StartupDiscoveries::new();
        let attempt = discoveries.begin("home").expect("the home is free");
        let worker = attempt
            .spawn("home", |_| panic!("the discovery failed"))
            .expect("the discovery thread spawns");

        assert!(
            worker.join().is_err_and(
                |payload| payload.downcast_ref::<&str>() == Some(&"the discovery failed")
            )
        );
        assert!(!discoveries.is_running("home"));
        assert!(discoveries.begin("home").is_some());
    }
}
