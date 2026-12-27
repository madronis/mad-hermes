//! Durable turn clock lifecycle for admitted turns.
//!
//! `TurnClockGuard` fences one admitted turn's `turn_started_at` value with
//! the lease the store issued. The guard adopts a gateway-claimed start or
//! stamps a fresh one, throttles recency heartbeats to one write per
//! [`TURN_CLOCK_HEARTBEAT_INTERVAL`], and clears exactly its own lease when
//! the turn finishes or the guard drops. Every store compare-and-swap makes
//! a stale or missing lease a quiet no-op, so cleanup can never touch a
//! replacement turn's clock, and cleanup failures are logged with sanitized
//! warnings instead of panicking.

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use hermes_core::{HermesResult, SessionId};
use hermes_security::Redactor;
use hermes_storage::{StateStore, TurnClockLease};

/// Minimum spacing between two throttled turn clock heartbeat writes.
pub(crate) const TURN_CLOCK_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(30);

/// The turn clock one admitted turn owns.
///
/// The guard is constructed only after a turn is admitted. It adopts the
/// exact start a gateway already claimed, or stamps a fresh start through the
/// store, and holds the resulting lease until [`TurnClockGuard::finish`] runs
/// or the guard drops. The lease is a capability: a stale or unadmitted turn
/// can never clear a replacement clock because the store clears by
/// compare-and-swap on the exact lease start.
pub(crate) struct TurnClockGuard {
    /// Shared state store that owns the durable clock column.
    store: Arc<StateStore>,
    /// The lease this turn owns, taken exactly once by finish or drop.
    lease: Option<TurnClockLease>,
    /// Instant of the last heartbeat attempt, used for the 30 second throttle.
    last_heartbeat: Mutex<Option<Instant>>,
}

impl TurnClockGuard {
    /// Adopt a claimed start or stamp a fresh one for an admitted turn.
    ///
    /// When `requested_started_at` is `Some`, the store must already hold that
    /// exact start and the guard adopts it without writing. Otherwise the
    /// store stamps `now_epoch_secs` and issues a fresh lease.
    ///
    /// # Errors
    ///
    /// Returns the store error when the session row is missing, the claimed
    /// start does not match the stored clock, or the clock value is invalid.
    pub(crate) fn start(
        store: Arc<StateStore>,
        session_id: &SessionId,
        requested_started_at: Option<f64>,
        now_epoch_secs: f64,
    ) -> HermesResult<Self> {
        let lease = match requested_started_at {
            Some(started_at) => store.adopt_turn_started_at(session_id, started_at)?,
            None => store.set_turn_started_at(session_id, now_epoch_secs)?,
        };
        Ok(Self {
            store,
            lease: Some(lease),
            last_heartbeat: Mutex::new(None),
        })
    }

    /// The exact epoch-seconds start this turn's lease owns.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn started_at(&self) -> Option<f64> {
        self.lease.as_ref().map(TurnClockLease::started_at)
    }

    /// The lease this turn owns, when the guard still holds one.
    #[must_use]
    pub(crate) fn lease(&self) -> Option<&TurnClockLease> {
        self.lease.as_ref()
    }

    /// Refresh recency at most once per [`TURN_CLOCK_HEARTBEAT_INTERVAL`].
    ///
    /// The first call always fires; later calls inside the window are silent
    /// no-ops. A store failure is logged as a sanitized warning and never
    /// panics, because a heartbeat is advisory and the turn keeps running.
    pub(crate) fn heartbeat(&self) {
        let Some(lease) = self.lease.as_ref() else {
            return;
        };
        let now = Instant::now();
        let throttled = {
            let mut last = match self.last_heartbeat.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            let within_window = last.is_some_and(|previous| {
                now.saturating_duration_since(previous) < TURN_CLOCK_HEARTBEAT_INTERVAL
            });
            if !within_window {
                *last = Some(now);
            }
            within_window
        };
        if throttled {
            return;
        }
        if let Err(error) = self.store.heartbeat_turn_clock(lease) {
            tracing::warn!(
                session_id = Redactor::redact_text(lease.session_id().as_str(), None),
                error = Redactor::redact_text(&error.to_string(), None),
                "turn clock heartbeat failed"
            );
        }
    }

    /// Refresh recency without the throttle and report whether the row moved.
    ///
    /// Intended for tests and explicit lifecycle assertions. Returns `true`
    /// only when the lease still owns the row; a stale lease is a quiet
    /// `false`, and a store failure logs a sanitized warning before
    /// returning `false`.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn heartbeat_now(&self) -> bool {
        let Some(lease) = self.lease.as_ref() else {
            return false;
        };
        {
            let mut last = match self.last_heartbeat.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            *last = Some(Instant::now());
        }
        match self.store.heartbeat_turn_clock(lease) {
            Ok(refreshed) => refreshed,
            Err(error) => {
                tracing::warn!(
                    session_id = Redactor::redact_text(lease.session_id().as_str(), None),
                    error = Redactor::redact_text(&error.to_string(), None),
                    "turn clock heartbeat failed"
                );
                false
            }
        }
    }

    /// Clear this turn's clock and release the lease.
    ///
    /// The lease is taken before the store call, so the guard's `Drop`
    /// afterwards is a guaranteed no-op and the clock is cleared exactly once.
    /// A stale lease is a quiet no-op; a store failure logs a sanitized
    /// warning instead of panicking.
    pub(crate) fn finish(mut self) {
        if let Some(lease) = self.lease.take()
            && let Err(error) = self.store.clear_turn_started_at(&lease)
        {
            tracing::warn!(
                session_id = Redactor::redact_text(lease.session_id().as_str(), None),
                error = Redactor::redact_text(&error.to_string(), None),
                "turn clock cleanup failed after the turn ended"
            );
        }
    }
}

impl Drop for TurnClockGuard {
    fn drop(&mut self) {
        if let Some(lease) = self.lease.take()
            && let Err(error) = self.store.clear_turn_started_at(&lease)
        {
            tracing::warn!(
                session_id = Redactor::redact_text(lease.session_id().as_str(), None),
                error = Redactor::redact_text(&error.to_string(), None),
                "turn clock cleanup failed while dropping the turn guard"
            );
        }
    }
}

/// Background task that keeps one turn clock lease's recency fresh.
///
/// The task ticks every [`TURN_CLOCK_HEARTBEAT_INTERVAL`], heartbeats the
/// exact lease it was spawned with, and stops cleanly once the lease no
/// longer owns the row (a stale or already-cleared lease). A store failure
/// logs a sanitized warning and keeps the task alive, because a heartbeat is
/// advisory. Dropping the task aborts the underlying join handle, so a
/// cancelled or finished turn never leaks a live heartbeat task.
pub(crate) struct HeartbeatTask {
    handle: tokio::task::JoinHandle<()>,
}

impl HeartbeatTask {
    /// Spawn the interval heartbeat task for `lease`.
    ///
    /// The task owns a clone of the lease, so it can never extend the
    /// lifetime of the guard that spawned it, and every recency write is
    /// fenced by the store's lease compare-and-swap.
    #[must_use]
    pub(crate) fn spawn(store: Arc<StateStore>, lease: TurnClockLease) -> Self {
        let handle = tokio::spawn(async move {
            let mut ticker = tokio::time::interval(TURN_CLOCK_HEARTBEAT_INTERVAL);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                ticker.tick().await;
                match store.heartbeat_turn_clock(&lease) {
                    Ok(true) => {}
                    // A stale or cleared lease is a quiet stop, not an error.
                    Ok(false) => break,
                    Err(error) => {
                        tracing::warn!(
                            session_id = Redactor::redact_text(lease.session_id().as_str(), None),
                            error = Redactor::redact_text(&error.to_string(), None),
                            "turn clock heartbeat task skipped a recency refresh after a store failure"
                        );
                    }
                }
            }
        });
        Self { handle }
    }
}

impl Drop for HeartbeatTask {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

/// Current wall-clock epoch seconds, or `0.0` before the Unix epoch.
#[must_use]
pub(crate) fn now_epoch_seconds() -> f64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(duration) => duration.as_secs_f64(),
        Err(_) => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use hermes_core::{
        ACTIVE_TURN_WINDOW_SECS, HermesError, SessionMetadata, TokenUsage, visible_turn_started_at,
    };
    use time::OffsetDateTime;

    use super::*;

    const START_EPOCH: f64 = 1_700_000_000.0;

    fn session_metadata(id: &SessionId) -> SessionMetadata {
        SessionMetadata {
            id: id.clone(),
            title: "Turn clock fixture session".to_owned(),
            platform: "cli".to_owned(),
            provider: "example-provider".to_owned(),
            model: "example-model".to_owned(),
            cwd: "/example/workspace".to_owned(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: OffsetDateTime::UNIX_EPOCH,
            updated_at: OffsetDateTime::UNIX_EPOCH,
            turn_started_at: None,
        }
    }

    fn session_updated_at(store: &StateStore, id: &SessionId) -> HermesResult<OffsetDateTime> {
        store
            .get_session(id)?
            .map(|session| session.updated_at)
            .ok_or_else(|| HermesError::NotFound(id.0.clone()))
    }

    #[test]
    fn visible_window_has_a_strict_300_second_boundary() {
        assert_eq!(ACTIVE_TURN_WINDOW_SECS, 300.0);
        let updated = OffsetDateTime::UNIX_EPOCH;
        let started = Some(START_EPOCH);

        // Strictly inside the active window the start stays visible.
        assert_eq!(visible_turn_started_at(started, updated, 299.999), started);
        // Exactly at the boundary the comparison is strict, so it is hidden.
        assert_eq!(visible_turn_started_at(started, updated, 300.0), None);
        // Past the boundary the clock is dead and reported as null.
        assert_eq!(visible_turn_started_at(started, updated, 300.5), None);

        // Idle, non-finite, and negative starts are never visible.
        assert_eq!(visible_turn_started_at(None, updated, 0.0), None);
        assert_eq!(visible_turn_started_at(Some(f64::NAN), updated, 0.0), None);
        assert_eq!(
            visible_turn_started_at(Some(f64::INFINITY), updated, 0.0),
            None
        );
        assert_eq!(visible_turn_started_at(Some(-1.0), updated, 0.0), None);
    }

    #[test]
    fn guard_clears_exactly_once() -> HermesResult<()> {
        let store = Arc::new(StateStore::open_in_memory()?);
        let session_id = SessionId("turn-clock-exactly-once".to_owned());
        store.create_session(&session_metadata(&session_id))?;

        let wall_clock = now_epoch_seconds();
        assert!(wall_clock > 0.0, "epoch seconds must be positive");

        let guard = TurnClockGuard::start(Arc::clone(&store), &session_id, None, START_EPOCH)?;
        assert_eq!(guard.started_at(), Some(START_EPOCH));
        assert_eq!(
            store.session_turn_started_at(&session_id)?,
            Some(START_EPOCH)
        );

        // finish clears the lease's clock exactly once...
        guard.finish();
        assert_eq!(store.session_turn_started_at(&session_id)?, None);

        // ...and takes the lease, so the guard's Drop is a no-op. A
        // replacement turn admitted afterwards keeps its own clock.
        let replacement = store.set_turn_started_at(&session_id, START_EPOCH + 120.0)?;
        assert_eq!(
            store.session_turn_started_at(&session_id)?,
            Some(replacement.started_at())
        );
        Ok(())
    }

    #[test]
    fn guard_clear_failure_is_logged_not_panicked() -> HermesResult<()> {
        // The store's compare-and-swap turns a lost lease into a quiet no-op:
        // a true store error needs the poisoned connection lock, which only
        // the gated storage test-util hook can inject. This test pins the
        // reachable cleanup-failure shapes: the row or the clock disappears
        // under the guard, and neither finish nor Drop may panic. The
        // sanitized warn path stays the only failure channel.
        let store = Arc::new(StateStore::open_in_memory()?);

        let deleted = SessionId("turn-clock-deleted-row".to_owned());
        store.create_session(&session_metadata(&deleted))?;
        let finisher = TurnClockGuard::start(Arc::clone(&store), &deleted, None, START_EPOCH)?;
        store.delete_session(&deleted)?;
        let finish_outcome =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || finisher.finish()));
        assert!(
            finish_outcome.is_ok(),
            "finish must not panic when the clock row is gone"
        );
        assert_eq!(store.count_sessions()?, 0);

        let stopped = SessionId("turn-clock-stopped-row".to_owned());
        store.create_session(&session_metadata(&stopped))?;
        let dropper = TurnClockGuard::start(Arc::clone(&store), &stopped, None, START_EPOCH)?;
        store.stop_session(&stopped, "turn clock failure fixture")?;
        let drop_outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            drop(dropper);
        }));
        assert!(
            drop_outcome.is_ok(),
            "Drop must not panic when a stop cleared the clock"
        );
        assert_eq!(store.session_turn_started_at(&stopped)?, None);
        Ok(())
    }

    #[test]
    fn stale_guard_clear_is_a_noop() -> HermesResult<()> {
        let store = Arc::new(StateStore::open_in_memory()?);
        let session_id = SessionId("turn-clock-stale-guard".to_owned());
        store.create_session(&session_metadata(&session_id))?;

        let first = TurnClockGuard::start(Arc::clone(&store), &session_id, None, START_EPOCH)?;
        assert_eq!(first.started_at(), Some(START_EPOCH));

        // A second admitted turn replaces the clock; the first lease is stale.
        let replacement = store.set_turn_started_at(&session_id, START_EPOCH + 60.0)?;
        assert_eq!(
            store.session_turn_started_at(&session_id)?,
            Some(replacement.started_at())
        );

        // A stale heartbeat is a quiet no-op and leaves the replacement alone.
        assert!(!first.heartbeat_now());
        assert_eq!(
            store.session_turn_started_at(&session_id)?,
            Some(replacement.started_at())
        );

        // Dropping the stale guard cannot clear the replacement clock.
        drop(first);
        assert_eq!(
            store.session_turn_started_at(&session_id)?,
            Some(replacement.started_at())
        );
        Ok(())
    }

    #[test]
    fn adopt_reuses_exact_started_at_and_rejects_mismatch() -> HermesResult<()> {
        let store = Arc::new(StateStore::open_in_memory()?);
        let session_id = SessionId("turn-clock-adopt".to_owned());
        store.create_session(&session_metadata(&session_id))?;

        // The caller claimed this start; the turn guard adopts it exactly.
        let claimed = 1_700_000_500.5;
        store.set_turn_started_at(&session_id, claimed)?;

        let guard = TurnClockGuard::start(
            Arc::clone(&store),
            &session_id,
            Some(claimed),
            claimed + 10.0,
        )?;
        // Adoption reuses the exact claimed start and never writes a new one.
        assert_eq!(guard.started_at(), Some(claimed));
        assert_eq!(guard.lease().map(TurnClockLease::started_at), Some(claimed));
        assert_eq!(store.session_turn_started_at(&session_id)?, Some(claimed));

        // A mismatched adoption is refused and leaves the clock untouched.
        let refused = TurnClockGuard::start(
            Arc::clone(&store),
            &session_id,
            Some(claimed + 1.0),
            claimed + 1.0,
        );
        assert!(matches!(refused, Err(HermesError::Conflict(_))));
        assert_eq!(store.session_turn_started_at(&session_id)?, Some(claimed));

        // Adoption against an idle session is refused the same way.
        let idle = SessionId("turn-clock-adopt-idle".to_owned());
        store.create_session(&session_metadata(&idle))?;
        assert!(matches!(
            TurnClockGuard::start(Arc::clone(&store), &idle, Some(claimed), claimed),
            Err(HermesError::Conflict(_))
        ));

        // The adopting guard still clears exactly its own lease on finish.
        guard.finish();
        assert_eq!(store.session_turn_started_at(&session_id)?, None);
        Ok(())
    }

    #[test]
    fn heartbeat_respects_the_throttle_window() -> HermesResult<()> {
        let store = Arc::new(StateStore::open_in_memory()?);
        let session_id = SessionId("turn-clock-heartbeat".to_owned());
        store.create_session(&session_metadata(&session_id))?;

        let guard = TurnClockGuard::start(Arc::clone(&store), &session_id, None, START_EPOCH)?;
        let created = session_updated_at(&store, &session_id)?;

        // The first heartbeat fires immediately and keeps the original start.
        guard.heartbeat();
        let after_first = session_updated_at(&store, &session_id)?;
        assert!(after_first >= created);
        assert_eq!(
            store.session_turn_started_at(&session_id)?,
            guard.started_at()
        );

        // An immediate second heartbeat is throttled inside the window.
        guard.heartbeat();
        let after_second = session_updated_at(&store, &session_id)?;
        assert_eq!(after_second, after_first);

        // The unthrottled helper refreshes regardless of the window.
        assert!(guard.heartbeat_now());
        let after_now = session_updated_at(&store, &session_id)?;
        assert!(after_now >= after_second);
        assert_eq!(
            store.session_turn_started_at(&session_id)?,
            guard.started_at()
        );
        Ok(())
    }
}
