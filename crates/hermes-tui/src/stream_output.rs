//! Who may paint the reply stream: the one gate every agent-worker display callback runs through.
//!
//! [`StreamOutput`] serialises worker paints. [`StreamOutput::seal`] seals the
//! worker of an interrupted turn the CLI settled without it, [`StreamOutput::admitted`]
//! gates each worker callback, and [`defer_or_run`] keeps terminal lines behind a
//! footer such a worker still owes. This ports the upstream
//! `hermes_cli/cli_stream_output.py` gate (commit range
//! `7ecde9e2beb..5abc6e4a3110a9b6d7766f545a385d270834156d`) into memory-safe Rust.
//!
//! Ordering rules, mirroring upstream: admission is decided once at the outermost
//! entry of a callback; a callback admitted before a seal finishes, including the
//! calls it nests, runs to completion inside its box. Sealing never waits for that
//! worker: while it holds the gate its settlement flush is `owed` and runs at its
//! outermost release, so the rest of that paint lands above the one footer. Until
//! then (`ordering`) a terminal line from any other thread waits behind that footer
//! and prints right after it, in order.

#![forbid(unsafe_code)]

use std::collections::{HashSet, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};

/// Maximum sealed workers remembered per [`StreamOutput`].
///
/// The sealed set is FIFO-evicted at this bound so a long-running session with many
/// interrupted turns never leaks memory.
pub const MAX_SEALED_WORKERS: usize = 256;

/// Maximum deferred paints queued behind an owed footer.
pub const MAX_DEFERRED_PAINTS: usize = 256;

/// Maximum live outputs the ordering registry remembers while footers are owed.
///
/// Past this bound [`StreamOutputRegistry::register`] refuses new outputs instead of
/// growing unbounded.
pub const MAX_REGISTERED_OUTPUTS: usize = 256;

/// Maximum owed flushes queued per [`StreamOutput`] while their workers are still painting.
///
/// At this bound [`StreamOutput::seal_box`] refuses the overflow and hands the untouched
/// flush back in `Err`, so no flush is ever dropped, no closures are ever composed into
/// each other, and the queue never nests.
pub const MAX_OWED_FLUSHES: usize = 256;

/// What a seal call actually did with the owed flush.
///
/// `flushed_immediately` is true when the flush ran before the seal call returned,
/// either because the gate was free or because the calling thread already held it; in
/// that case no deferred ordering window was needed and `ordering_registered` is
/// false. When the flush is owed to a worker that is still painting it is false, and
/// `ordering_registered` truthfully reports whether the ordering registry accepted the
/// registration that makes other threads' terminal lines wait behind the footer, so a
/// refusal under registry pressure is reported instead of silently swallowed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SealOutcome {
    /// True when the owed flush ran before the seal call returned.
    pub flushed_immediately: bool,
    /// True when the ordering registry accepted registration for the deferred window.
    pub ordering_registered: bool,
}

static NEXT_WORKER_ID: AtomicU64 = AtomicU64::new(1);

std::thread_local! {
    static THREAD_WORKER_ID: std::cell::Cell<Option<WorkerId>> =
        const { std::cell::Cell::new(None) };
}

/// Handle identifying one worker stream.
///
/// Opaque monotonic `u64` handle so multi-threaded workers, async tasks and unit tests
/// can all name a worker without raw thread pointers. [`WorkerId::current_thread`] is
/// stable per OS thread; [`WorkerId::fresh`] hands out a unique id per caller, which is
/// how an async task names itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WorkerId(u64);

impl WorkerId {
    /// Construct a handle from its raw value.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// The raw handle value.
    #[must_use]
    pub const fn value(self) -> u64 {
        self.0
    }

    /// A fresh, unique worker handle.
    #[must_use]
    pub fn fresh() -> Self {
        Self(NEXT_WORKER_ID.fetch_add(1, Ordering::Relaxed))
    }

    /// The calling thread's stable worker handle, allocated on first use.
    #[must_use]
    pub fn current_thread() -> Self {
        THREAD_WORKER_ID.with(|slot| {
            if let Some(id) = slot.get() {
                id
            } else {
                let id = WorkerId::fresh();
                slot.set(Some(id));
                id
            }
        })
    }
}

/// The ordering registry: the [`StreamOutput`]s whose sealed worker still owes its box's
/// footer. The terminal is one, so a line from any thread waits behind that footer.
pub struct StreamOutputRegistry {
    ordering: Mutex<Vec<Weak<StreamOutput>>>,
}

impl Default for StreamOutputRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamOutputRegistry {
    /// An empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            ordering: Mutex::new(Vec::new()),
        }
    }

    /// Remember `output` while its footer is owed.
    ///
    /// Dead entries and entries whose gate no longer has an open deferred ordering
    /// window are pruned before pushing, a duplicate is ignored, and once
    /// [`MAX_REGISTERED_OUTPUTS`] live outputs are remembered the registry refuses the
    /// overflow instead of growing unbounded. Returns true when `output` is registered.
    pub fn register(&self, output: &Arc<StreamOutput>) -> bool {
        let mut ordering = self
            .ordering
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ordering.retain(|weak| {
            weak.upgrade()
                .is_some_and(|live| live.ordering_window.load(Ordering::SeqCst))
        });
        let weak = Arc::downgrade(output);
        if ordering.iter().any(|candidate| candidate.ptr_eq(&weak)) {
            return true;
        }
        if ordering.len() >= MAX_REGISTERED_OUTPUTS {
            return false;
        }
        ordering.push(weak);
        true
    }

    /// Forget `output` once its footer painted.
    pub fn unregister(&self, output: &Arc<StreamOutput>) {
        let mut ordering = self
            .ordering
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let weak = Arc::downgrade(output);
        ordering.retain(|candidate| !candidate.ptr_eq(&weak));
    }

    /// Queue `paint` behind the footer any registered output still owes.
    ///
    /// The paint is offered to every registered output in order and the first output
    /// that queues it behind its owed footer consumes it, returning `Ok(())`. When no
    /// output queues it the paint comes back untouched inside `Err(paint)`, so the
    /// caller paints immediately - a refused closure is never dropped here.
    pub fn try_defer_paint(
        &self,
        paint: Box<dyn FnOnce() + Send>,
    ) -> Result<(), Box<dyn FnOnce() + Send>> {
        let outputs = {
            let mut ordering = self
                .ordering
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            ordering.retain(|weak| weak.strong_count() > 0);
            let mut upgraded = Vec::with_capacity(ordering.len());
            for weak in ordering.iter() {
                if let Some(output) = weak.upgrade() {
                    upgraded.push(output);
                }
            }
            upgraded
        };
        let mut pending = paint;
        for output in &outputs {
            match output.defer_inner(pending) {
                Ok(()) => return Ok(()),
                Err(returned) => pending = returned,
            }
        }
        Err(pending)
    }

    /// Queue `paint` behind an owed footer, or run it inline right away.
    ///
    /// Returns true when some registered output queued the paint behind its footer;
    /// false when nothing queued it, in which case `paint` has already run inline. The
    /// closure is never dropped unrun.
    pub fn defer_or_run<F>(&self, paint: F) -> bool
    where
        F: FnOnce() + Send + 'static,
    {
        match self.try_defer_paint(Box::new(paint)) {
            Ok(()) => true,
            Err(paint) => {
                paint();
                false
            }
        }
    }
}

static DEFAULT_REGISTRY: OnceLock<Arc<StreamOutputRegistry>> = OnceLock::new();

/// The shared ordering registry every [`StreamOutput::new`] gate joins.
#[must_use]
pub fn default_registry() -> Arc<StreamOutputRegistry> {
    DEFAULT_REGISTRY
        .get_or_init(|| Arc::new(StreamOutputRegistry::new()))
        .clone()
}

/// `_cprint`'s check: queue `paint` behind a footer a sealed worker still owes.
///
/// `Ok(())` means the paint waits behind that footer; `Err(paint)` returns the closure
/// untouched because nothing is owed, so the caller paints immediately. A refused
/// closure is never dropped here.
pub fn try_defer_paint(paint: Box<dyn FnOnce() + Send>) -> Result<(), Box<dyn FnOnce() + Send>> {
    default_registry().try_defer_paint(paint)
}

/// `_cprint`'s one-shot: queue `paint` behind an owed footer, or run it inline.
///
/// Returns true when the paint waits behind the footer a sealed worker still owes;
/// false when it ran inline right away. The closure always runs exactly once and is
/// never dropped unrun.
pub fn defer_or_run<F>(paint: F) -> bool
where
    F: FnOnce() + Send + 'static,
{
    default_registry().defer_or_run(paint)
}

struct Inner {
    holder: Option<WorkerId>,
    depth: usize,
    sealed: VecDeque<WorkerId>,
    sealed_index: HashSet<WorkerId>,
    owed: VecDeque<Box<dyn FnOnce() + Send>>,
    behind: VecDeque<Box<dyn FnOnce() + Send>>,
}

impl Inner {
    fn seal_worker(&mut self, worker_id: WorkerId) {
        if self.sealed_index.insert(worker_id) {
            self.sealed.push_back(worker_id);
        }
        while self.sealed.len() > MAX_SEALED_WORKERS {
            if let Some(oldest) = self.sealed.pop_front() {
                self.sealed_index.remove(&oldest);
            }
        }
    }

    fn is_sealed(&self, worker_id: WorkerId) -> bool {
        self.sealed_index.contains(&worker_id)
    }
}

/// The one owner of who may paint the reply stream, and change its shared state, right now.
pub struct StreamOutput {
    inner: Mutex<Inner>,
    /// Whether this gate's deferred ordering window is open. Atomic so the registry can
    /// prune stale entries without taking `inner`, which would invert the `inner` ->
    /// `registry` lock order. Every write still happens under `inner`.
    ordering_window: AtomicBool,
    gate_cv: Condvar,
    registry: Arc<StreamOutputRegistry>,
    self_weak: OnceLock<Weak<StreamOutput>>,
}

impl StreamOutput {
    /// A fresh gate with no sealed worker and no owed footer, joined to the default
    /// ordering registry.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Self::with_registry(default_registry())
    }

    /// A fresh gate with no sealed worker and no owed footer, joined to `registry`.
    ///
    /// Tests and callers that must not share the default ordering registry pass their
    /// own [`StreamOutputRegistry`] here.
    #[must_use]
    pub fn with_registry(registry: Arc<StreamOutputRegistry>) -> Arc<Self> {
        let arc = Arc::new(Self {
            inner: Mutex::new(Inner {
                holder: None,
                depth: 0,
                sealed: VecDeque::new(),
                sealed_index: HashSet::new(),
                owed: VecDeque::new(),
                behind: VecDeque::new(),
            }),
            ordering_window: AtomicBool::new(false),
            gate_cv: Condvar::new(),
            registry,
            self_weak: OnceLock::new(),
        });
        let _ = arc.self_weak.set(Arc::downgrade(&arc));
        arc
    }

    /// Hold the paint gate for `worker_id` and run `f` with whether it may paint.
    ///
    /// Only the outermost entry checks whether `worker_id` is sealed: a nested call
    /// inside an already-admitted callback, or inside the owed settlement flush, always
    /// runs. While another thread holds the gate, admission blocks until that outermost
    /// release completes; re-entrant calls on the same holder thread never deadlock. If
    /// `f` panics the gate is still released.
    pub fn admitted<F, R>(&self, worker_id: WorkerId, f: F) -> R
    where
        F: FnOnce(bool) -> R,
    {
        let may_paint = self.enter_admission(worker_id);
        let mut guard = ExitGuard {
            output: self,
            armed: true,
        };
        let result = f(may_paint);
        guard.disarm();
        self.exit_admission();
        result
    }

    /// Hold the paint gate for `worker_id`; run `f` only when it may paint.
    ///
    /// Returns `None` when the outermost entry is sealed, so nothing paints after the
    /// close. Nested calls always run and return `Some`. If `f` panics the gate is still
    /// released.
    pub fn with_admitted<F, R>(&self, worker_id: WorkerId, f: F) -> Option<R>
    where
        F: FnOnce() -> R,
    {
        let may_paint = self.enter_admission(worker_id);
        if !may_paint {
            let mut guard = ExitGuard {
                output: self,
                armed: true,
            };
            guard.disarm();
            self.exit_admission();
            return None;
        }
        let mut guard = ExitGuard {
            output: self,
            armed: true,
        };
        let result = f();
        guard.disarm();
        self.exit_admission();
        Some(result)
    }

    fn enter_admission(&self, worker_id: WorkerId) -> bool {
        let id = WorkerId::current_thread();
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            match inner.holder {
                None => {
                    inner.holder = Some(id);
                    inner.depth += 1;
                    break;
                }
                Some(holder) if holder == id => {
                    inner.depth += 1;
                    break;
                }
                Some(_) => {
                    inner = self
                        .gate_cv
                        .wait(inner)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
            }
        }
        inner.depth > 1 || !inner.is_sealed(worker_id)
    }

    fn exit_admission(&self) {
        let id = WorkerId::current_thread();
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if inner.holder == Some(id) && inner.depth > 0 {
            inner.depth -= 1;
        }
        let outermost = inner.holder == Some(id) && inner.depth == 0;
        drop(inner);
        if outermost {
            self.release();
        }
    }

    /// Seal `worker_id`: nothing it paints from now on reaches the screen.
    ///
    /// `owed_flush` closes its box now, or when the paint the worker is in the middle of
    /// ends. Never waits for that worker: while it holds the gate the flush is owed and
    /// runs at the worker's outermost release, after the in-flight paint. A caller that
    /// already holds the gate runs the flush nested instead. `Ok(SealOutcome)` describes
    /// what happened to the flush.
    ///
    /// When [`MAX_OWED_FLUSHES`] flushes are already owed the worker is still sealed, but
    /// the untouched flush comes back in `Err` for the caller to run or re-queue: it is
    /// never dropped and never composed into another closure.
    pub fn seal<F>(
        &self,
        worker_id: WorkerId,
        owed_flush: F,
    ) -> Result<SealOutcome, Box<dyn FnOnce() + Send>>
    where
        F: FnOnce() + Send + 'static,
    {
        self.seal_box(worker_id, Box::new(owed_flush))
    }

    /// Seal `worker_id` with an owned flush closure.
    ///
    /// The owed queue is bounded by [`MAX_OWED_FLUSHES`]: while there is room the flush
    /// queues and the [`SealOutcome`] describes it. At the bound the worker is still
    /// sealed, but the untouched flush comes back in `Err(owed_flush)` with zero nesting
    /// and zero dropped flushes, so the caller decides how to run or re-queue it.
    pub fn seal_box(
        &self,
        worker_id: WorkerId,
        owed_flush: Box<dyn FnOnce() + Send>,
    ) -> Result<SealOutcome, Box<dyn FnOnce() + Send>> {
        self.seal_inner(worker_id, owed_flush)
    }

    /// Seal `worker_id` with an owned flush, refusing the overflow instead of dropping it.
    ///
    /// Identical to [`StreamOutput::seal_box`]: when [`MAX_OWED_FLUSHES`] flushes are
    /// already owed the untouched flush comes back in `Err(owed_flush)` and the worker is
    /// still sealed. The refused flush is never dropped here.
    pub fn try_seal_box(
        &self,
        worker_id: WorkerId,
        owed_flush: Box<dyn FnOnce() + Send>,
    ) -> Result<SealOutcome, Box<dyn FnOnce() + Send>> {
        self.seal_box(worker_id, owed_flush)
    }

    fn seal_inner(
        &self,
        worker_id: WorkerId,
        owed_flush: Box<dyn FnOnce() + Send>,
    ) -> Result<SealOutcome, Box<dyn FnOnce() + Send>> {
        let id = WorkerId::current_thread();
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.seal_worker(worker_id);
        if inner.owed.len() >= MAX_OWED_FLUSHES {
            return Err(owed_flush);
        }
        inner.owed.push_back(owed_flush);
        let outcome = match inner.holder {
            None => {
                inner.holder = Some(id);
                inner.depth += 1;
                drop(inner);
                self.release();
                SealOutcome {
                    flushed_immediately: true,
                    ordering_registered: false,
                }
            }
            Some(holder) if holder == id => {
                drop(inner);
                self.drain_and_release(false);
                SealOutcome {
                    flushed_immediately: true,
                    ordering_registered: false,
                }
            }
            Some(_) => {
                self.ordering_window.store(true, Ordering::SeqCst);
                let ordering_registered = self.register_ordering();
                drop(inner);
                return Ok(SealOutcome {
                    flushed_immediately: false,
                    ordering_registered,
                });
            }
        };
        Ok(outcome)
    }

    /// Queue `paint` behind the owed footer, unless none is owed or this thread holds the
    /// gate.
    ///
    /// `Ok(())` means the paint waits behind the footer and runs after it in FIFO order.
    /// `Err(paint)` returns the closure untouched when it may paint now (nothing owed,
    /// this thread holds the gate, or the queue is full): invoke it to paint immediately,
    /// it is never dropped here. A full queue refuses cleanly rather than dropping queued
    /// work.
    pub fn try_defer(
        &self,
        paint: Box<dyn FnOnce() + Send>,
    ) -> Result<(), Box<dyn FnOnce() + Send>> {
        self.defer_inner(paint)
    }

    /// Queue `paint` behind the owed footer, or run it inline right away.
    ///
    /// Returns true when the paint waits behind the footer and runs after it in FIFO
    /// order; false when it ran inline immediately (nothing owed, this thread holds the
    /// gate, or the queue was full). The closure always runs exactly once and is never
    /// dropped unrun.
    pub fn defer_or_run<F>(&self, paint: F) -> bool
    where
        F: FnOnce() + Send + 'static,
    {
        match self.try_defer(Box::new(paint)) {
            Ok(()) => true,
            Err(paint) => {
                paint();
                false
            }
        }
    }

    fn defer_inner(&self, paint: Box<dyn FnOnce() + Send>) -> Result<(), Box<dyn FnOnce() + Send>> {
        let id = WorkerId::current_thread();
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let holder = inner.holder;
        if !self.ordering_window.load(Ordering::SeqCst) || holder == Some(id) {
            return Err(paint);
        }
        if inner.behind.len() >= MAX_DEFERRED_PAINTS {
            return Err(paint);
        }
        inner.behind.push_back(paint);
        Ok(())
    }

    /// The outermost release: run any owed flushes, then every queued paint behind them
    /// in FIFO order, still holding the gate, then let go. Only the gate holder thread
    /// runs it; without gate ownership this is a no-op. Kept private so no external
    /// caller can invoke it mid-callback and corrupt the exit guard's depth and holder.
    fn release(&self) {
        let id = WorkerId::current_thread();
        let owns = {
            let inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner.holder == Some(id)
        };
        if owns {
            self.drain_and_release(true);
        }
    }

    fn drain_and_release(&self, release_gate: bool) {
        let mut first_panic: Option<Box<dyn std::any::Any + Send>> = None;
        while let Some(task) = self.next_task(release_gate) {
            {
                let mut inner = self
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                inner.depth += 1;
            }
            let outcome = catch_unwind(AssertUnwindSafe(task));
            {
                let mut inner = self
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                inner.depth = inner.depth.saturating_sub(1);
            }
            if let Err(payload) = outcome
                && first_panic.is_none()
            {
                first_panic = Some(payload);
            }
        }
        if let Some(payload) = first_panic
            && !std::thread::panicking()
        {
            std::panic::resume_unwind(payload);
        }
    }

    fn next_task(&self, release_gate: bool) -> Option<Box<dyn FnOnce() + Send>> {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(task) = inner.owed.pop_front() {
            return Some(task);
        }
        if let Some(task) = inner.behind.pop_front() {
            return Some(task);
        }
        if release_gate {
            let id = WorkerId::current_thread();
            if inner.holder == Some(id) && inner.depth <= 1 {
                inner.holder = None;
                inner.depth = 0;
                let was_ordering = self.ordering_window.swap(false, Ordering::SeqCst);
                if was_ordering {
                    self.unregister_ordering();
                }
                self.gate_cv.notify_all();
            }
        }
        None
    }

    fn register_ordering(&self) -> bool {
        if let Some(arc) = self.self_weak.get().and_then(Weak::upgrade) {
            self.registry.register(&arc)
        } else {
            false
        }
    }

    fn unregister_ordering(&self) {
        if let Some(arc) = self.self_weak.get().and_then(Weak::upgrade) {
            self.registry.unregister(&arc);
        }
    }
}

/// Releases the paint gate even when the admitted callback panics.
struct ExitGuard<'a> {
    output: &'a StreamOutput,
    armed: bool,
}

impl ExitGuard<'_> {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ExitGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.output.exit_admission();
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::assert_is_empty,
    clippy::too_many_lines,
    clippy::panic_in_result_fn
)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Barrier, Mutex};
    use std::thread;

    use super::*;

    fn push(events: &Arc<Mutex<Vec<&'static str>>>, tag: &'static str) {
        events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(tag);
    }

    fn snapshot(events: &Arc<Mutex<Vec<&'static str>>>) -> Vec<&'static str> {
        events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn flush_tagged(
        events: &Arc<Mutex<Vec<&'static str>>>,
        tag: &'static str,
    ) -> impl FnOnce() + Send + 'static {
        let events = Arc::clone(events);
        move || push(&events, tag)
    }

    /// A gate on its own registry, so parallel tests never share the default one.
    fn isolated() -> Arc<StreamOutput> {
        StreamOutput::with_registry(Arc::new(StreamOutputRegistry::new()))
    }

    /// Put a gate into the deferred ordering window the registry tracks, so register
    /// pruning treats it as live instead of an idle stale entry.
    fn mark_deferring(output: &StreamOutput) {
        output.ordering_window.store(true, Ordering::SeqCst);
    }

    #[test]
    fn worker_id_handles_are_opaque_monotonic_and_thread_stable() {
        let first = WorkerId::fresh();
        let second = WorkerId::fresh();
        assert_ne!(first, second);
        assert_eq!(WorkerId::new(first.value()), first);
        assert_eq!(WorkerId::current_thread(), WorkerId::current_thread());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_clone = Arc::clone(&seen);
        let handle = thread::spawn(move || {
            let id = WorkerId::current_thread();
            seen_clone
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(id);
            assert_eq!(WorkerId::current_thread(), id);
        });
        handle.join().unwrap();
        let other = seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)[0];
        assert_ne!(WorkerId::current_thread(), other);
    }

    #[test]
    fn late_delta_after_seal_is_ignored_and_never_paints() {
        let output = isolated();
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        output
            .seal_box(worker, Box::new(flush_tagged(&events, "footer")))
            .ok()
            .expect("the seal must accept the flush");
        let painted = Arc::new(AtomicBool::new(false));
        let painted_clone = Arc::clone(&painted);
        let refused = output.with_admitted(worker, move || {
            painted_clone.store(true, Ordering::SeqCst);
        });
        assert!(refused.is_none());
        assert!(!painted.load(Ordering::SeqCst));
        output.admitted(worker, |may_paint| {
            assert!(!may_paint, "sealed worker must not paint after close");
        });
        assert_eq!(snapshot(&events), vec!["footer"]);
    }

    #[test]
    fn worker_finishing_before_seal_runs_its_own_flush_cleanly() {
        let output = isolated();
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_clone = Arc::clone(&events);
        let output_w = Arc::clone(&output);
        let handle = thread::spawn(move || {
            output_w.admitted(worker, |may_paint| {
                assert!(may_paint);
                push(&events_clone, "paint");
                let own = output_w.with_admitted(worker, || push(&events_clone, "worker-flush"));
                assert!(own.is_some());
            });
        });
        handle.join().unwrap();
        output
            .seal_box(worker, Box::new(flush_tagged(&events, "footer")))
            .ok()
            .expect("the seal must accept the flush");
        assert_eq!(snapshot(&events), vec!["paint", "worker-flush", "footer"]);
    }

    #[test]
    fn seal_during_in_flight_paint_returns_immediately_owes_footer_and_flushes_at_release() {
        let output = isolated();
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_clone = Arc::clone(&events);
        let entered = Arc::new(Barrier::new(2));
        let entered_clone = Arc::clone(&entered);
        let release = Arc::new(Barrier::new(2));
        let release_clone = Arc::clone(&release);
        let output_clone = Arc::clone(&output);
        let handle = thread::spawn(move || {
            output_clone.admitted(worker, |may_paint| {
                assert!(may_paint);
                push(&events_clone, "paint");
                entered_clone.wait();
                release_clone.wait();
            });
        });
        entered.wait();
        output
            .seal_box(worker, Box::new(flush_tagged(&events, "footer")))
            .ok()
            .expect("the seal must accept the flush");
        let events_t = Arc::clone(&events);
        let output_t = Arc::clone(&output);
        let queued = thread::spawn(move || {
            let queued = output_t.defer_or_run(move || push(&events_t, "deferred"));
            assert!(queued, "footer is owed, the line must wait behind it");
        });
        queued.join().unwrap();
        release.wait();
        handle.join().unwrap();
        let ran = snapshot(&events);
        assert_eq!(ran, vec!["paint", "footer", "deferred"]);
    }

    #[test]
    fn nested_callback_inside_admitted_callback_after_seal_still_runs() {
        let output = isolated();
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_clone = Arc::clone(&events);
        let entered = Arc::new(Barrier::new(2));
        let entered_clone = Arc::clone(&entered);
        let resume = Arc::new(Barrier::new(2));
        let resume_clone = Arc::clone(&resume);
        let output_clone = Arc::clone(&output);
        let handle = thread::spawn(move || {
            output_clone.admitted(worker, |may_paint| {
                assert!(may_paint);
                push(&events_clone, "paint");
                entered_clone.wait();
                let nested = output_clone.with_admitted(worker, || {
                    push(&events_clone, "nested");
                });
                assert!(
                    nested.is_some(),
                    "nested call inside an admitted callback must run"
                );
                resume_clone.wait();
            });
        });
        entered.wait();
        output
            .seal_box(worker, Box::new(flush_tagged(&events, "footer")))
            .ok()
            .expect("the seal must accept the flush");
        resume.wait();
        handle.join().unwrap();
        let ran = snapshot(&events);
        assert_eq!(ran, vec!["paint", "nested", "footer"]);
    }

    #[test]
    fn defer_from_another_thread_queues_behind_footer_in_fifo_order() {
        let output = isolated();
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_clone = Arc::clone(&events);
        let entered = Arc::new(Barrier::new(2));
        let entered_clone = Arc::clone(&entered);
        let release = Arc::new(Barrier::new(2));
        let release_clone = Arc::clone(&release);
        let output_clone = Arc::clone(&output);
        let handle = thread::spawn(move || {
            output_clone.admitted(worker, |may_paint| {
                assert!(may_paint);
                push(&events_clone, "paint");
                entered_clone.wait();
                release_clone.wait();
            });
        });
        entered.wait();
        output
            .seal_box(worker, Box::new(flush_tagged(&events, "footer")))
            .ok()
            .expect("the seal must accept the flush");
        let events_a = Arc::clone(&events);
        let events_b = Arc::clone(&events);
        let output_a = Arc::clone(&output);
        let output_b = Arc::clone(&output);
        let first = thread::spawn(move || {
            assert!(
                output_a
                    .try_defer(Box::new(move || push(&events_a, "line-a")))
                    .is_ok()
            );
        });
        first.join().unwrap();
        let second = thread::spawn(move || {
            assert!(
                output_b
                    .try_defer(Box::new(move || push(&events_b, "line-b")))
                    .is_ok()
            );
        });
        second.join().unwrap();
        release.wait();
        handle.join().unwrap();
        let ran = snapshot(&events);
        let footer_at = ran.iter().position(|tag| *tag == "footer").unwrap();
        let a_at = ran.iter().position(|tag| *tag == "line-a").unwrap();
        let b_at = ran.iter().position(|tag| *tag == "line-b").unwrap();
        assert!(footer_at < a_at && a_at < b_at, "{ran:?}");
        assert_eq!(ran.len(), 4);
    }

    #[test]
    fn defer_from_the_lock_holder_gets_its_paint_back_and_paints_inline() {
        let output = isolated();
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_clone = Arc::clone(&events);
        let entered = Arc::new(Barrier::new(2));
        let entered_clone = Arc::clone(&entered);
        let release = Arc::new(Barrier::new(2));
        let release_clone = Arc::clone(&release);
        let output_clone = Arc::clone(&output);
        let handle = thread::spawn(move || {
            output_clone.admitted(worker, |may_paint| {
                assert!(may_paint);
                push(&events_clone, "paint");
                entered_clone.wait();
                let events_inline = Arc::clone(&events_clone);
                let inline =
                    output_clone.try_defer(Box::new(move || push(&events_inline, "inline")));
                match inline {
                    Ok(()) => panic!("the lock holder must never queue"),
                    Err(paint) => paint(),
                }
                push(&events_clone, "inline-painted");
                let events_holder = Arc::clone(&events_clone);
                let held = output_clone.defer_or_run(move || push(&events_holder, "holder-inline"));
                assert!(!held, "the lock holder runs inline, never queues");
                release_clone.wait();
            });
        });
        entered.wait();
        output
            .seal_box(worker, Box::new(flush_tagged(&events, "footer")))
            .ok()
            .expect("the seal must accept the flush");
        release.wait();
        handle.join().unwrap();
        let ran = snapshot(&events);
        assert!(ran.contains(&"inline-painted"));
        assert!(ran.contains(&"inline"));
        assert!(ran.contains(&"holder-inline"));
        assert!(ran.contains(&"footer"));
    }

    #[test]
    fn no_line_slips_between_the_last_queued_drain_and_lock_release() {
        let output = isolated();
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_clone = Arc::clone(&events);
        let entered = Arc::new(Barrier::new(2));
        let entered_clone = Arc::clone(&entered);
        let release = Arc::new(Barrier::new(2));
        let release_clone = Arc::clone(&release);
        let output_clone = Arc::clone(&output);
        let handle = thread::spawn(move || {
            output_clone.admitted(worker, |may_paint| {
                assert!(may_paint);
                push(&events_clone, "paint");
                entered_clone.wait();
                release_clone.wait();
            });
        });
        entered.wait();
        output
            .seal_box(worker, Box::new(flush_tagged(&events, "footer")))
            .ok()
            .expect("the seal must accept the flush");
        let mut painters = Vec::new();
        for _ in 0..8 {
            let events_i = Arc::clone(&events);
            let output_i = Arc::clone(&output);
            painters.push(thread::spawn(move || {
                for _ in 0..8 {
                    let events_j = Arc::clone(&events_i);
                    let outcome = output_i.try_defer(Box::new(move || push(&events_j, "deferred")));
                    match outcome {
                        Ok(()) => {}
                        Err(paint) => {
                            paint();
                            push(&events_i, "immediate");
                        }
                    }
                }
            }));
        }
        for painter in painters {
            painter.join().unwrap();
        }
        release.wait();
        handle.join().unwrap();
        let ran = snapshot(&events);
        let footer_at = ran.iter().position(|tag| *tag == "footer").unwrap();
        let deferred_count = ran.iter().filter(|tag| **tag == "deferred").count();
        let immediate_count = ran.iter().filter(|tag| **tag == "immediate").count();
        assert_eq!(deferred_count + immediate_count, 64);
        assert_eq!(immediate_count, 0);
        assert_eq!(deferred_count, 64);
        let tail = &ran[footer_at + 1..];
        assert_eq!(tail.len(), 64);
        assert!(tail.iter().all(|tag| *tag == "deferred"));
    }

    #[test]
    fn panic_inside_owed_flush_does_not_strand_remaining_tasks_or_deadlock_the_gate() {
        let output = isolated();
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_flush = Arc::clone(&events);
        let panicking_flush = move || {
            push(&events_flush, "flush-before-panic");
            panic!("owed flush exploded");
        };
        let worker_events = Arc::clone(&events);
        let entered = Arc::new(Barrier::new(2));
        let entered_clone = Arc::clone(&entered);
        let release = Arc::new(Barrier::new(2));
        let release_clone = Arc::clone(&release);
        let output_clone = Arc::clone(&output);
        let handle = thread::spawn(move || {
            output_clone.admitted(worker, |may_paint| {
                assert!(may_paint);
                push(&worker_events, "paint");
                entered_clone.wait();
                release_clone.wait();
            });
        });
        entered.wait();
        output
            .seal_box(worker, Box::new(panicking_flush))
            .ok()
            .expect("the seal must accept the flush");
        let events_d = Arc::clone(&events);
        let output_d = Arc::clone(&output);
        let queued = thread::spawn(move || {
            assert!(
                output_d
                    .try_defer(Box::new(move || push(&events_d, "deferred-after")))
                    .is_ok()
            );
        });
        queued.join().unwrap();
        release.wait();
        let outcome = handle.join();
        assert!(
            outcome.is_err(),
            "the panicking flush must surface on the worker"
        );
        let ran = snapshot(&events);
        assert!(ran.contains(&"flush-before-panic"));
        assert!(ran.contains(&"deferred-after"));
        let footer_index = ran
            .iter()
            .position(|tag| *tag == "flush-before-panic")
            .unwrap();
        let after_index = ran.iter().position(|tag| *tag == "deferred-after").unwrap();
        assert!(footer_index < after_index);
        let probe = Arc::clone(&output);
        let reopened = probe.admitted(WorkerId::fresh(), |may_paint| {
            assert!(may_paint);
            true
        });
        assert!(reopened);
    }

    #[test]
    fn panic_inside_a_deferred_paint_does_not_strand_later_tasks_or_the_gate() {
        let output = isolated();
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_clone = Arc::clone(&events);
        let entered = Arc::new(Barrier::new(2));
        let entered_clone = Arc::clone(&entered);
        let release = Arc::new(Barrier::new(2));
        let release_clone = Arc::clone(&release);
        let output_clone = Arc::clone(&output);
        let handle = thread::spawn(move || {
            output_clone.admitted(worker, |may_paint| {
                assert!(may_paint);
                push(&events_clone, "paint");
                entered_clone.wait();
                release_clone.wait();
            });
        });
        entered.wait();
        output
            .seal_box(worker, Box::new(flush_tagged(&events, "footer")))
            .ok()
            .expect("the seal must accept the flush");
        let events_panic = Arc::clone(&events);
        let output_panic = Arc::clone(&output);
        let first = thread::spawn(move || {
            assert!(
                output_panic
                    .try_defer(Box::new(move || {
                        push(&events_panic, "boom-start");
                        panic!("deferred paint exploded");
                    }))
                    .is_ok()
            );
        });
        first.join().unwrap();
        let events_late = Arc::clone(&events);
        let output_late = Arc::clone(&output);
        let second = thread::spawn(move || {
            assert!(
                output_late
                    .try_defer(Box::new(move || push(&events_late, "late-task")))
                    .is_ok()
            );
        });
        second.join().unwrap();
        release.wait();
        let outcome = handle.join();
        assert!(outcome.is_err());
        let ran = snapshot(&events);
        let footer_index = ran.iter().position(|tag| *tag == "footer").unwrap();
        let boom_index = ran.iter().position(|tag| *tag == "boom-start").unwrap();
        let late_index = ran.iter().position(|tag| *tag == "late-task").unwrap();
        assert!(
            footer_index < boom_index && boom_index < late_index,
            "{ran:?}"
        );
        let probe = Arc::clone(&output);
        let reopened = probe.with_admitted(WorkerId::fresh(), || true);
        assert_eq!(reopened, Some(true));
    }

    #[test]
    fn admission_blocks_while_another_thread_paints_until_outermost_release_completes() {
        let output = isolated();
        let worker = WorkerId::fresh();
        let other = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_clone = Arc::clone(&events);
        let entered = Arc::new(Barrier::new(2));
        let entered_clone = Arc::clone(&entered);
        let release = Arc::new(Barrier::new(2));
        let release_clone = Arc::clone(&release);
        let output_clone = Arc::clone(&output);
        let handle = thread::spawn(move || {
            output_clone.admitted(worker, |may_paint| {
                assert!(may_paint);
                push(&events_clone, "paint");
                entered_clone.wait();
                release_clone.wait();
            });
        });
        entered.wait();
        let finished = Arc::new(AtomicBool::new(false));
        let finished_clone = Arc::clone(&finished);
        let output_wait = Arc::clone(&output);
        let events_wait = Arc::clone(&events);
        let waiter = thread::spawn(move || {
            output_wait.admitted(other, |may_paint| {
                assert!(may_paint);
                push(&events_wait, "wait-admitted");
            });
            finished_clone.store(true, Ordering::SeqCst);
        });
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(
            !finished.load(Ordering::SeqCst),
            "admission must block mid-paint"
        );
        release.wait();
        handle.join().unwrap();
        waiter.join().unwrap();
        assert!(finished.load(Ordering::SeqCst));
    }

    #[test]
    fn bounded_sealed_set_evicts_oldest_workers_fifo() {
        let output = isolated();
        let mut ids = Vec::new();
        for _ in 0..(MAX_SEALED_WORKERS + 16) {
            let id = WorkerId::fresh();
            output
                .seal_box(id, Box::new(|| {}))
                .ok()
                .expect("the seal must accept the flush");
            ids.push(id);
        }
        let evicted = ids[..16].to_vec();
        let kept = ids[16..].to_vec();
        assert_eq!(kept.len(), MAX_SEALED_WORKERS);
        for id in evicted {
            let may = output.admitted(id, |may_paint| may_paint);
            assert!(may, "the oldest sealed worker must be evicted");
        }
        for id in kept {
            let may = output.admitted(id, |may_paint| may_paint);
            assert!(!may, "a sealed worker inside the bound must stay sealed");
        }
    }

    #[test]
    fn bounded_behind_queue_refuses_cleanly_when_full() {
        let output = isolated();
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_clone = Arc::clone(&events);
        let entered = Arc::new(Barrier::new(2));
        let entered_clone = Arc::clone(&entered);
        let release = Arc::new(Barrier::new(2));
        let release_clone = Arc::clone(&release);
        let output_clone = Arc::clone(&output);
        let handle = thread::spawn(move || {
            output_clone.admitted(worker, |may_paint| {
                assert!(may_paint);
                push(&events_clone, "paint");
                entered_clone.wait();
                release_clone.wait();
            });
        });
        entered.wait();
        output
            .seal_box(worker, Box::new(flush_tagged(&events, "footer")))
            .ok()
            .expect("the seal must accept the flush");
        let events_fill = Arc::clone(&events);
        let output_fill = Arc::clone(&output);
        let filler = thread::spawn(move || {
            for index in 0..MAX_DEFERRED_PAINTS {
                let events_i = Arc::clone(&events_fill);
                let outcome = output_fill.try_defer(Box::new(move || push(&events_i, "queued")));
                assert!(outcome.is_ok(), "slot {index} must queue");
            }
        });
        filler.join().unwrap();
        let events_extra = Arc::clone(&events);
        let output_extra = Arc::clone(&output);
        let extra = thread::spawn(move || {
            let ok = output_extra.defer_or_run(move || push(&events_extra, "overflow"));
            assert!(!ok, "a full queue runs the paint inline");
        });
        extra.join().unwrap();
        release.wait();
        handle.join().unwrap();
        let ran = snapshot(&events);
        let queued = ran.iter().filter(|tag| **tag == "queued").count();
        assert_eq!(queued, MAX_DEFERRED_PAINTS);
        assert!(
            ran.contains(&"overflow"),
            "the refused paint must run inline, never drop"
        );
        let footer_at = ran.iter().position(|tag| *tag == "footer").unwrap();
        let overflow_at = ran.iter().position(|tag| *tag == "overflow").unwrap();
        assert!(overflow_at < footer_at, "{ran:?}");
    }

    #[test]
    fn registry_register_prunes_dead_entries_and_refuses_overflow() {
        let registry = Arc::new(StreamOutputRegistry::new());
        let mut outputs = Vec::new();
        for _ in 0..MAX_REGISTERED_OUTPUTS {
            let output = StreamOutput::with_registry(Arc::clone(&registry));
            assert!(registry.register(&output), "slots fill up to the bound");
            mark_deferring(&output);
            outputs.push(output);
        }
        let extra = StreamOutput::with_registry(Arc::clone(&registry));
        assert!(
            !registry.register(&extra),
            "overflow past the bound is refused"
        );
        assert!(
            registry.register(&outputs[0]),
            "a duplicate inside the bound stays registered"
        );
        drop(outputs);
        let fresh = StreamOutput::with_registry(Arc::clone(&registry));
        assert!(
            registry.register(&fresh),
            "pruning dead entries makes room again"
        );
    }

    #[test]
    fn defer_or_run_queues_when_owed_and_runs_inline_when_idle_holder_or_full() {
        let output = isolated();
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_idle = Arc::clone(&events);
        let queued = output.defer_or_run(move || push(&events_idle, "idle-paint"));
        assert!(!queued, "nothing owed means paint now");
        assert_eq!(snapshot(&events), vec!["idle-paint"]);

        let registry = Arc::new(StreamOutputRegistry::new());
        let gated = StreamOutput::with_registry(Arc::clone(&registry));
        registry.register(&gated);
        let worker = WorkerId::fresh();
        let events_gate = Arc::new(Mutex::new(Vec::new()));
        let events_clone = Arc::clone(&events_gate);
        let entered = Arc::new(Barrier::new(2));
        let entered_clone = Arc::clone(&entered);
        let release = Arc::new(Barrier::new(2));
        let release_clone = Arc::clone(&release);
        let gated_clone = Arc::clone(&gated);
        let handle = thread::spawn(move || {
            gated_clone.admitted(worker, |may_paint| {
                assert!(may_paint);
                push(&events_clone, "paint");
                entered_clone.wait();
                let events_holder = Arc::clone(&events_clone);
                let held = gated_clone.defer_or_run(move || push(&events_holder, "holder-paint"));
                assert!(!held, "the lock holder runs inline, never queues");
                let events_refused = Arc::clone(&events_clone);
                let outcome = registry
                    .try_defer_paint(Box::new(move || push(&events_refused, "refused-paint")));
                match outcome {
                    Ok(()) => panic!("the holder output must refuse the registry paint"),
                    Err(paint) => paint(),
                }
                let events_registry = Arc::clone(&events_clone);
                let ran_registry =
                    registry.defer_or_run(move || push(&events_registry, "registry-inline"));
                assert!(
                    !ran_registry,
                    "the holder output runs the registry paint inline"
                );
                release_clone.wait();
            });
        });
        entered.wait();
        gated
            .seal_box(worker, Box::new(flush_tagged(&events_gate, "footer")))
            .ok()
            .expect("the seal must accept the flush");
        release.wait();
        handle.join().unwrap();
        let ran = snapshot(&events_gate);
        let footer_at = ran.iter().position(|tag| *tag == "footer").unwrap();
        assert!(ran.contains(&"holder-paint"));
        assert!(ran.contains(&"refused-paint"));
        assert!(ran.contains(&"registry-inline"));
        for tag in ["holder-paint", "refused-paint", "registry-inline"] {
            let at = ran.iter().position(|candidate| *candidate == tag).unwrap();
            assert!(at < footer_at, "{ran:?}");
        }
    }

    #[test]
    fn defer_paint_helper_waits_behind_a_registered_output_footer_and_paints_now_otherwise() {
        let output = StreamOutput::new();
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_clone = Arc::clone(&events);
        let entered = Arc::new(Barrier::new(2));
        let entered_clone = Arc::clone(&entered);
        let release = Arc::new(Barrier::new(2));
        let release_clone = Arc::clone(&release);
        let output_clone = Arc::clone(&output);
        let handle = thread::spawn(move || {
            output_clone.admitted(worker, |may_paint| {
                assert!(may_paint);
                push(&events_clone, "paint");
                entered_clone.wait();
                release_clone.wait();
            });
        });
        entered.wait();
        output
            .seal_box(worker, Box::new(flush_tagged(&events, "footer")))
            .ok()
            .expect("the seal must accept the flush");
        let events_g = Arc::clone(&events);
        let gated = thread::spawn(move || {
            let events_g2 = Arc::clone(&events_g);
            let outcome = try_defer_paint(Box::new(move || push(&events_g, "global-deferred")));
            assert!(outcome.is_ok(), "the owed footer must hold the line");
            let queued_registry =
                default_registry().defer_or_run(move || push(&events_g2, "global-queued"));
            assert!(queued_registry, "the owed footer must hold the line too");
        });
        gated.join().unwrap();
        release.wait();
        handle.join().unwrap();
        let ran = snapshot(&events);
        assert_eq!(
            ran,
            vec!["paint", "footer", "global-deferred", "global-queued"]
        );
        let events_idle = Arc::clone(&events);
        let idle = try_defer_paint(Box::new(move || push(&events_idle, "idle-now")));
        match idle {
            Ok(()) => panic!("nothing owed means paint now"),
            Err(paint) => paint(),
        }
        let events_run = Arc::clone(&events);
        let inline_now = defer_or_run(move || push(&events_run, "idle-run"));
        assert!(!inline_now, "nothing owed means paint now");
        assert_eq!(
            snapshot(&events),
            vec![
                "paint",
                "footer",
                "global-deferred",
                "global-queued",
                "idle-now",
                "idle-run"
            ]
        );
    }

    #[test]
    fn two_seals_while_a_worker_paints_run_both_flushes_in_fifo_order() {
        let output = isolated();
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_clone = Arc::clone(&events);
        let entered = Arc::new(Barrier::new(2));
        let entered_clone = Arc::clone(&entered);
        let release = Arc::new(Barrier::new(2));
        let release_clone = Arc::clone(&release);
        let output_clone = Arc::clone(&output);
        let handle = thread::spawn(move || {
            output_clone.admitted(worker, |may_paint| {
                assert!(may_paint);
                push(&events_clone, "paint");
                entered_clone.wait();
                release_clone.wait();
            });
        });
        entered.wait();
        let first = output
            .seal(worker, flush_tagged(&events, "flush-one"))
            .ok()
            .expect("the first seal must queue its flush");
        let second = output
            .seal(worker, flush_tagged(&events, "flush-two"))
            .ok()
            .expect("the second seal must queue its flush");
        assert_eq!(
            first,
            SealOutcome {
                flushed_immediately: false,
                ordering_registered: true,
            }
        );
        assert_eq!(
            second,
            SealOutcome {
                flushed_immediately: false,
                ordering_registered: true,
            }
        );
        let events_d = Arc::clone(&events);
        let output_d = Arc::clone(&output);
        let deferred = thread::spawn(move || {
            assert!(
                output_d.defer_or_run(move || push(&events_d, "deferred")),
                "the owed footers must hold the line"
            );
        });
        deferred.join().unwrap();
        release.wait();
        handle.join().unwrap();
        assert_eq!(
            snapshot(&events),
            vec!["paint", "flush-one", "flush-two", "deferred"],
            "both owed flushes must run in FIFO order before any deferred paint"
        );
    }

    #[test]
    fn seal_box_and_try_seal_box_refuse_intact_at_cap_and_still_seal_worker() {
        let output = isolated();
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_clone = Arc::clone(&events);
        let entered = Arc::new(Barrier::new(2));
        let entered_clone = Arc::clone(&entered);
        let release = Arc::new(Barrier::new(2));
        let release_clone = Arc::clone(&release);
        let output_clone = Arc::clone(&output);
        let handle = thread::spawn(move || {
            output_clone.admitted(worker, |may_paint| {
                assert!(may_paint);
                push(&events_clone, "paint");
                entered_clone.wait();
                release_clone.wait();
            });
        });
        entered.wait();
        for _ in 0..MAX_OWED_FLUSHES {
            let outcome = output
                .seal_box(worker, Box::new(flush_tagged(&events, "queued")))
                .ok()
                .expect("the owed queue must fill up to the bound");
            assert!(!outcome.flushed_immediately);
        }
        let refused = output
            .seal_box(worker, Box::new(flush_tagged(&events, "refused")))
            .expect_err("the cap must refuse the overflow intact");
        let also_refused = output
            .try_seal_box(worker, Box::new(flush_tagged(&events, "also-refused")))
            .expect_err("try_seal_box must refuse the overflow intact too");
        refused();
        also_refused();
        release.wait();
        handle.join().unwrap();
        let ran = snapshot(&events);
        assert_eq!(ran[0], "paint");
        assert_eq!(
            ran[1], "refused",
            "the refused flush runs when the caller invokes it"
        );
        assert_eq!(
            ran[2], "also-refused",
            "the try_seal_box refusal runs when the caller invokes it"
        );
        assert_eq!(ran.len(), 3 + MAX_OWED_FLUSHES);
        assert!(ran[3..].iter().all(|tag| *tag == "queued"));
        let may = output.admitted(worker, |may_paint| may_paint);
        assert!(
            !may,
            "the worker stays sealed even when the cap refuses its flush"
        );
    }

    #[test]
    fn a_panicking_owed_flush_still_runs_the_later_owed_flushes_and_deferred_paints() {
        let output = isolated();
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_clone = Arc::clone(&events);
        let entered = Arc::new(Barrier::new(2));
        let entered_clone = Arc::clone(&entered);
        let release = Arc::new(Barrier::new(2));
        let release_clone = Arc::clone(&release);
        let output_clone = Arc::clone(&output);
        let handle = thread::spawn(move || {
            output_clone.admitted(worker, |may_paint| {
                assert!(may_paint);
                push(&events_clone, "paint");
                entered_clone.wait();
                release_clone.wait();
            });
        });
        entered.wait();
        let events_boom = Arc::clone(&events);
        let first = output.seal_box(
            worker,
            Box::new(move || {
                push(&events_boom, "boom-start");
                panic!("first owed flush exploded");
            }),
        );
        assert!(first.is_ok(), "the first flush must queue");
        let second = output.seal_box(worker, Box::new(flush_tagged(&events, "second-flush")));
        assert!(second.is_ok(), "the second flush must queue");
        let events_d = Arc::clone(&events);
        let output_d = Arc::clone(&output);
        let deferred = thread::spawn(move || {
            assert!(
                output_d.defer_or_run(move || push(&events_d, "deferred-after")),
                "the owed footers must hold the line"
            );
        });
        deferred.join().unwrap();
        release.wait();
        let outcome = handle.join();
        assert!(
            outcome.is_err(),
            "the panicking flush must surface on the worker"
        );
        let ran = snapshot(&events);
        let boom_at = ran.iter().position(|tag| *tag == "boom-start").unwrap();
        let second_at = ran.iter().position(|tag| *tag == "second-flush").unwrap();
        let deferred_at = ran.iter().position(|tag| *tag == "deferred-after").unwrap();
        assert!(boom_at < second_at && second_at < deferred_at, "{ran:?}");
        let probe = Arc::clone(&output);
        let reopened = probe.admitted(WorkerId::fresh(), |may_paint| {
            assert!(may_paint);
            true
        });
        assert!(reopened, "the gate must be free after the drain");
    }

    #[test]
    fn seal_outcome_reports_immediate_midpaint_and_saturated_registry() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let immediate = isolated()
            .seal(WorkerId::fresh(), flush_tagged(&events, "idle-footer"))
            .ok()
            .expect("an idle gate must accept the flush");
        assert_eq!(
            immediate,
            SealOutcome {
                flushed_immediately: true,
                ordering_registered: false,
            },
            "an idle gate runs the flush now and needs no ordering window"
        );
        assert_eq!(snapshot(&events), vec!["idle-footer"]);

        let mid_registry = Arc::new(StreamOutputRegistry::new());
        let mid_gate = StreamOutput::with_registry(Arc::clone(&mid_registry));
        let mid_worker = WorkerId::fresh();
        let mid_events = Arc::new(Mutex::new(Vec::new()));
        let mid_events_clone = Arc::clone(&mid_events);
        let mid_entered = Arc::new(Barrier::new(2));
        let mid_entered_clone = Arc::clone(&mid_entered);
        let mid_release = Arc::new(Barrier::new(2));
        let mid_release_clone = Arc::clone(&mid_release);
        let mid_gate_clone = Arc::clone(&mid_gate);
        let mid_handle = thread::spawn(move || {
            mid_gate_clone.admitted(mid_worker, |may_paint| {
                assert!(may_paint);
                push(&mid_events_clone, "paint");
                mid_entered_clone.wait();
                mid_release_clone.wait();
            });
        });
        mid_entered.wait();
        let mid = mid_gate
            .seal(mid_worker, flush_tagged(&mid_events, "mid-footer"))
            .ok()
            .expect("a mid-paint seal must queue its flush");
        assert_eq!(
            mid,
            SealOutcome {
                flushed_immediately: false,
                ordering_registered: true,
            },
            "a mid-paint seal owes the flush and opens the ordering window"
        );
        mid_release.wait();
        mid_handle.join().unwrap();
        assert_eq!(snapshot(&mid_events), vec!["paint", "mid-footer"]);

        let saturated_registry = Arc::new(StreamOutputRegistry::new());
        let mut fillers = Vec::new();
        for _ in 0..MAX_REGISTERED_OUTPUTS {
            let filler = StreamOutput::with_registry(Arc::clone(&saturated_registry));
            assert!(saturated_registry.register(&filler));
            mark_deferring(&filler);
            fillers.push(filler);
        }
        let starved_gate = StreamOutput::with_registry(Arc::clone(&saturated_registry));
        let starved_worker = WorkerId::fresh();
        let starved_events = Arc::new(Mutex::new(Vec::new()));
        let starved_events_clone = Arc::clone(&starved_events);
        let starved_entered = Arc::new(Barrier::new(2));
        let starved_entered_clone = Arc::clone(&starved_entered);
        let starved_release = Arc::new(Barrier::new(2));
        let starved_release_clone = Arc::clone(&starved_release);
        let starved_gate_clone = Arc::clone(&starved_gate);
        let starved_handle = thread::spawn(move || {
            starved_gate_clone.admitted(starved_worker, |may_paint| {
                assert!(may_paint);
                push(&starved_events_clone, "paint");
                starved_entered_clone.wait();
                starved_release_clone.wait();
            });
        });
        starved_entered.wait();
        let starved = starved_gate
            .seal(
                starved_worker,
                flush_tagged(&starved_events, "starved-footer"),
            )
            .ok()
            .expect("a saturated registry must still accept the flush");
        assert_eq!(
            starved,
            SealOutcome {
                flushed_immediately: false,
                ordering_registered: false,
            },
            "a saturated registry must report the refusal explicitly"
        );
        starved_release.wait();
        starved_handle.join().unwrap();
        assert!(
            snapshot(&starved_events).contains(&"starved-footer"),
            "the flush still runs at the worker's outermost release"
        );
    }

    #[test]
    fn register_prunes_idle_stale_entries_so_they_never_consume_a_slot() {
        let registry = Arc::new(StreamOutputRegistry::new());
        let mut fillers = Vec::new();
        for _ in 0..(MAX_REGISTERED_OUTPUTS - 1) {
            let filler = StreamOutput::with_registry(Arc::clone(&registry));
            assert!(registry.register(&filler));
            mark_deferring(&filler);
            fillers.push(filler);
        }
        let idle = StreamOutput::with_registry(Arc::clone(&registry));
        assert!(
            registry.register(&idle),
            "the idle entry takes the last slot"
        );
        let overflow = StreamOutput::with_registry(Arc::clone(&registry));
        assert!(
            registry.register(&overflow),
            "pruning the idle entry as stale frees its slot for a deferring output"
        );
    }

    #[test]
    fn final_release_atomically_closes_the_window_and_strands_no_paint() {
        let registry = Arc::new(StreamOutputRegistry::new());
        let gated = StreamOutput::with_registry(Arc::clone(&registry));
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_clone = Arc::clone(&events);
        let entered = Arc::new(Barrier::new(2));
        let entered_clone = Arc::clone(&entered);
        let release = Arc::new(Barrier::new(2));
        let release_clone = Arc::clone(&release);
        let gated_clone = Arc::clone(&gated);
        let handle = thread::spawn(move || {
            gated_clone.admitted(worker, |may_paint| {
                assert!(may_paint);
                push(&events_clone, "paint");
                entered_clone.wait();
                release_clone.wait();
            });
        });
        entered.wait();
        gated
            .seal(worker, flush_tagged(&events, "footer"))
            .ok()
            .expect("the seal must accept the flush");
        let events_d = Arc::clone(&events);
        let gated_d = Arc::clone(&gated);
        let deferred = thread::spawn(move || {
            assert!(
                gated_d.defer_or_run(move || push(&events_d, "deferred")),
                "the owed footer must hold the line"
            );
        });
        deferred.join().unwrap();
        release.wait();
        handle.join().unwrap();
        assert_eq!(snapshot(&events), vec!["paint", "footer", "deferred"]);
        let events_after = Arc::clone(&events);
        let outcome =
            registry.try_defer_paint(Box::new(move || push(&events_after, "after-registry")));
        match outcome {
            Ok(()) => panic!("the closed window must not strand a paint"),
            Err(paint) => paint(),
        }
        let events_gate = Arc::clone(&events);
        let ran = gated.defer_or_run(move || push(&events_gate, "after-gate"));
        assert!(!ran, "the closed gate runs paints inline");
        assert_eq!(
            snapshot(&events),
            vec![
                "paint",
                "footer",
                "deferred",
                "after-registry",
                "after-gate"
            ]
        );
        assert!(
            gated.admitted(WorkerId::fresh(), |may_paint| may_paint),
            "the final release must leave the gate free for the next worker"
        );
    }

    #[test]
    fn hardened_exit_guard_releases_the_gate_exactly_once_when_a_callback_panics() {
        let output = isolated();
        let events = Arc::new(Mutex::new(Vec::new()));
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            output.admitted::<_, ()>(WorkerId::fresh(), |_| panic!("callback exploded"));
        }));
        assert!(outcome.is_err());
        let seal = output
            .seal(WorkerId::fresh(), flush_tagged(&events, "idle-footer"))
            .ok()
            .expect("the unwind must leave the gate free");
        assert!(
            seal.flushed_immediately,
            "the unwind must leave the gate free and its holder and depth consistent"
        );
        assert_eq!(snapshot(&events), vec!["idle-footer"]);
        let may = output.admitted(WorkerId::fresh(), |may_paint| may_paint);
        assert!(may);
    }

    #[test]
    fn a_seal_from_the_gate_holder_thread_runs_the_flush_nested_immediately() {
        let output = isolated();
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_clone = Arc::clone(&events);
        let ran = output.admitted(worker, |may_paint| {
            assert!(may_paint);
            push(&events_clone, "paint");
            let seal = output
                .seal(worker, flush_tagged(&events_clone, "nested-footer"))
                .ok()
                .expect("the holder seal must run nested");
            assert!(
                seal.flushed_immediately,
                "the gate holder runs the owed flush nested"
            );
            push(&events_clone, "after-seal");
            true
        });
        assert!(ran);
        assert_eq!(
            snapshot(&events),
            vec!["paint", "nested-footer", "after-seal"]
        );
    }
}
