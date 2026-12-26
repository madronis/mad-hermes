//! Who may paint the reply stream: the one gate every agent-worker display callback runs through.
//!
//! [`StreamOutput`] serialises worker paints. [`StreamOutput::seal`] seals the
//! worker of an interrupted turn the CLI settled without it, [`StreamOutput::admitted`]
//! gates each worker callback, and [`defer_or_run`] keeps terminal lines behind a
//! footer such a worker still owes. Admission is decided once at the outermost
//! entry of a callback; a callback admitted before a seal finishes, including the
//! calls it nests, runs to completion inside its box. Sealing never waits for that
//! worker: while another thread holds the gate its settlement flush is `owed` and
//! runs at outermost release, and other threads' terminal lines wait behind it.

#![forbid(unsafe_code)]

use std::collections::{HashSet, VecDeque};
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::thread::{self, ThreadId};

/// Maximum sealed workers remembered explicitly per [`StreamOutput`].
///
/// Overflow advances a monotonic floor instead of unsealing an evicted worker,
/// so memory stays bounded even when an abandoned worker remains stuck.
pub const MAX_SEALED_WORKERS: usize = 256;

/// Maximum deferred paints queued behind an owed footer.
pub const MAX_DEFERRED_PAINTS: usize = 256;

/// Maximum live outputs the ordering registry remembers while footers are owed.
pub const MAX_REGISTERED_OUTPUTS: usize = 256;

/// Maximum owed flushes queued per [`StreamOutput`] while another thread paints.
pub const MAX_OWED_FLUSHES: usize = 256;

/// An owned terminal paint operation transferred between output queues.
pub type Paint = Box<dyn FnOnce() + Send>;

/// What a seal call did with its settlement flush.
///
/// A refused flush is owned by the caller again. It is returned only after the
/// internal mutex is released, so running or dropping it cannot re-enter a
/// locked gate.
pub struct SealOutcome {
    /// True when this call's flush ran before the seal call returned.
    pub flushed_immediately: bool,
    /// True when the ordering registry accepted the deferred ordering window.
    pub ordering_registered: bool,
    /// The untouched flush when the bounded owed queue was full.
    pub refused_flush: Option<Paint>,
}

impl fmt::Debug for SealOutcome {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SealOutcome")
            .field("flushed_immediately", &self.flushed_immediately)
            .field("ordering_registered", &self.ordering_registered)
            .field("refused_flush", &self.refused_flush.is_some())
            .finish()
    }
}

/// Whether a terminal paint was queued or returned to its caller.
///
/// `PaintNow` means no other footer constrains the paint, or the caller already
/// holds the gate. `QueueFull` means an open reply box still owes a footer but
/// its bounded queue cannot accept another line. Callers must distinguish these
/// cases when printing a saturated queue's paint inline would corrupt the box.
#[must_use]
pub enum DeferStatus {
    /// The paint is queued behind an owed footer in FIFO order.
    Queued,
    /// The paint may run immediately, returned untouched.
    PaintNow(Paint),
    /// The owed-footer queue is full, so the paint is returned untouched.
    QueueFull(Paint),
}

impl fmt::Debug for DeferStatus {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Queued => formatter.write_str("Queued"),
            Self::PaintNow(_) => formatter.write_str("PaintNow(..)"),
            Self::QueueFull(_) => formatter.write_str("QueueFull(..)"),
        }
    }
}

static NEXT_WORKER_ID: AtomicU64 = AtomicU64::new(1);

std::thread_local! {
    static THREAD_WORKER_ID: std::cell::Cell<Option<WorkerId>> =
        const { std::cell::Cell::new(None) };
}

/// Handle identifying one logical worker stream.
///
/// This logical namespace is independent of the operating-system thread that
/// happens to hold the paint gate. [`WorkerId::fresh`] allocates monotonically,
/// which lets sealing retain a permanent floor under bounded memory.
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

    /// The calling thread's stable logical worker handle, allocated on first use.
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

/// The outputs whose sealed workers still owe a reply-box footer.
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
    /// Registration is internal so external callers cannot saturate the shared
    /// default registry. The caller owns every upgraded `Arc` and must drop the
    /// returned vector only after releasing any output mutex it holds.
    pub(crate) fn register(&self, output: &Weak<StreamOutput>) -> (bool, Vec<Arc<StreamOutput>>) {
        let mut ordering = self
            .ordering
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut upgraded = Vec::with_capacity(ordering.len());
        ordering.retain(|weak| {
            if let Some(live) = weak.upgrade() {
                let keep = live.ordering_window.load(Ordering::SeqCst);
                upgraded.push(live);
                keep
            } else {
                false
            }
        });
        let accepted = if ordering.iter().any(|candidate| candidate.ptr_eq(output)) {
            true
        } else if ordering.len() >= MAX_REGISTERED_OUTPUTS {
            false
        } else {
            ordering.push(output.clone());
            true
        };
        drop(ordering);
        (accepted, upgraded)
    }

    /// Forget `output` once its footer painted.
    pub(crate) fn unregister(&self, output: &Weak<StreamOutput>) {
        let mut ordering = self
            .ordering
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ordering.retain(|candidate| !candidate.ptr_eq(output));
    }

    /// Queue `paint` behind the first registered output that owes a footer.
    ///
    /// Upgraded outputs are collected into a `Vec` and the registry lock is
    /// released before that `Vec` can drop. `QueueFull` is returned immediately
    /// rather than disguising saturation as permission to paint inline. A holder
    /// that receives `PaintNow` keeps its paint instead of scanning into another
    /// output's queue.
    pub fn try_defer_paint(&self, paint: Paint) -> DeferStatus {
        let outputs = {
            let mut ordering = self
                .ordering
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            ordering.retain(|weak| weak.strong_count() > 0);
            let mut upgraded = Vec::with_capacity(ordering.len());
            for weak in &*ordering {
                if let Some(output) = weak.upgrade() {
                    upgraded.push(output);
                }
            }
            upgraded
        };
        let mut pending = paint;
        for output in &outputs {
            let (status, paint_now_for_holder) = output.defer_inner(pending);
            match status {
                DeferStatus::Queued => return DeferStatus::Queued,
                DeferStatus::PaintNow(returned) if paint_now_for_holder => {
                    return DeferStatus::PaintNow(returned);
                }
                DeferStatus::PaintNow(returned) => pending = returned,
                DeferStatus::QueueFull(returned) => {
                    return DeferStatus::QueueFull(returned);
                }
            }
        }
        DeferStatus::PaintNow(pending)
    }

    /// Queue `paint`, or run it inline for both `PaintNow` and `QueueFull`.
    ///
    /// Returns true only for `Queued`. This convenience helper deliberately
    /// treats saturation as paint-now; callers that must not print inside an
    /// open reply box use [`StreamOutputRegistry::try_defer_paint`] instead.
    pub fn defer_or_run<F>(&self, paint: F) -> bool
    where
        F: FnOnce() + Send + 'static,
    {
        run_or_report(self.try_defer_paint(Box::new(paint)))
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

/// Queue `paint` behind a footer a sealed worker still owes.
///
/// The returned [`DeferStatus`] distinguishes permission to paint from a full
/// queue. No caller closure is dropped by this function.
pub fn try_defer_paint(paint: Paint) -> DeferStatus {
    default_registry().try_defer_paint(paint)
}

/// Queue `paint`, or run it inline immediately.
///
/// Returns true only when queued. Both an idle gate and a full queue run inline;
/// use [`try_defer_paint`] when saturation must remain distinguishable.
pub fn defer_or_run<F>(paint: F) -> bool
where
    F: FnOnce() + Send + 'static,
{
    default_registry().defer_or_run(paint)
}

fn run_or_report(status: DeferStatus) -> bool {
    match status {
        DeferStatus::Queued => true,
        DeferStatus::PaintNow(paint) | DeferStatus::QueueFull(paint) => {
            paint();
            false
        }
    }
}

struct Inner {
    holder: Option<ThreadId>,
    depth: usize,
    outermost_admitted: bool,
    sealed: VecDeque<WorkerId>,
    sealed_index: HashSet<WorkerId>,
    sealed_floor: u64,
    owed: VecDeque<Paint>,
    behind: VecDeque<Paint>,
}

impl Inner {
    fn seal_worker(&mut self, worker_id: WorkerId) {
        if worker_id.value() <= self.sealed_floor {
            return;
        }
        if self.sealed_index.insert(worker_id) {
            self.sealed.push_back(worker_id);
        }
        while self.sealed.len() > MAX_SEALED_WORKERS {
            if let Some(oldest) = self.sealed.pop_front() {
                self.sealed_floor = self.sealed_floor.max(oldest.value());
                self.sealed_index.remove(&oldest);
            }
        }
    }

    fn is_sealed(&self, worker_id: WorkerId) -> bool {
        worker_id.value() <= self.sealed_floor || self.sealed_index.contains(&worker_id)
    }
}

/// The owner of which logical worker may paint the reply stream right now.
pub struct StreamOutput {
    inner: Mutex<Inner>,
    /// Atomic so registry pruning never takes `inner` and invert the lock order
    /// `inner` then `registry` used by sealing and final release.
    ordering_window: AtomicBool,
    gate_cv: Condvar,
    registry: Arc<StreamOutputRegistry>,
    self_weak: OnceLock<Weak<StreamOutput>>,
}

impl StreamOutput {
    /// A fresh gate joined to the default ordering registry.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Self::with_registry(default_registry())
    }

    /// A fresh gate joined to `registry`.
    #[must_use]
    pub fn with_registry(registry: Arc<StreamOutputRegistry>) -> Arc<Self> {
        let arc = Arc::new(Self {
            inner: Mutex::new(Inner {
                holder: None,
                depth: 0,
                outermost_admitted: false,
                sealed: VecDeque::new(),
                sealed_index: HashSet::new(),
                sealed_floor: 0,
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

    /// Return whether `worker_id` has been permanently sealed.
    ///
    /// This takes the mutex only for a constant-time state check; it never
    /// waits on the admission condition variable.
    pub fn is_sealed(&self, worker_id: WorkerId) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_sealed(worker_id)
    }

    /// Hold the paint gate for `worker_id` and run `f` with its admission decision.
    ///
    /// The outermost entry checks the seal. Nested entries inherit that decision,
    /// including `false` when the outer callback was refused. While another
    /// thread holds the gate this uses a blocking [`Condvar`], so the gate must
    /// not be held across `.await`. An `ExitGuard` releases it on return or panic.
    pub fn admitted<F, R>(&self, worker_id: WorkerId, f: F) -> R
    where
        F: FnOnce(bool) -> R,
    {
        let may_paint = self.enter_admission(worker_id);
        let _guard = ExitGuard { output: self };
        f(may_paint)
    }

    /// Hold the paint gate and run `f` only when the outer admission allows it.
    ///
    /// Returns `None` when refused, including when nested inside a refused outer
    /// callback. Like [`StreamOutput::admitted`], this is blocking and must not be
    /// held across `.await`.
    pub fn with_admitted<F, R>(&self, worker_id: WorkerId, f: F) -> Option<R>
    where
        F: FnOnce() -> R,
    {
        let may_paint = self.enter_admission(worker_id);
        let _guard = ExitGuard { output: self };
        if may_paint { Some(f()) } else { None }
    }

    fn enter_admission(&self, worker_id: WorkerId) -> bool {
        let tid = thread::current().id();
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            match inner.holder {
                None => {
                    inner.holder = Some(tid);
                    inner.depth = 1;
                    inner.outermost_admitted = !inner.is_sealed(worker_id);
                    break;
                }
                Some(holder) if holder == tid => {
                    inner.depth = inner.depth.saturating_add(1);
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
        inner.outermost_admitted
    }

    fn exit_admission(&self) {
        let tid = thread::current().id();
        let should_release = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if inner.holder == Some(tid) && inner.depth > 0 {
                inner.depth -= 1;
                inner.depth == 0
            } else {
                false
            }
        };
        if should_release {
            self.release();
        }
    }

    /// Seal `worker_id` so none of its later callbacks may paint.
    ///
    /// An idle gate drains the flush immediately. Another holder thread leaves
    /// it in the bounded owed queue and opens the ordering window. A seal made
    /// by the holder thread runs only this flush at `depth + 1`; it never drains
    /// externally queued flushes or paints and never closes that ordering window.
    pub fn seal<F>(&self, worker_id: WorkerId, owed_flush: F) -> SealOutcome
    where
        F: FnOnce() + Send + 'static,
    {
        self.seal_box(worker_id, Box::new(owed_flush))
    }

    /// Seal `worker_id` with an owned flush closure.
    ///
    /// At [`MAX_OWED_FLUSHES`], the untouched closure is returned in
    /// [`SealOutcome::refused_flush`] after releasing the internal mutex.
    pub fn seal_box(&self, worker_id: WorkerId, owed_flush: Paint) -> SealOutcome {
        self.seal_inner(worker_id, owed_flush)
    }

    /// Alias for [`StreamOutput::seal_box`] for callers performing a fallible queue operation.
    pub fn try_seal_box(&self, worker_id: WorkerId, owed_flush: Paint) -> SealOutcome {
        self.seal_inner(worker_id, owed_flush)
    }

    fn seal_inner(&self, worker_id: WorkerId, owed_flush: Paint) -> SealOutcome {
        let tid = thread::current().id();
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.seal_worker(worker_id);
        match inner.holder {
            None => {
                if inner.owed.len() >= MAX_OWED_FLUSHES {
                    drop(inner);
                    return SealOutcome {
                        flushed_immediately: false,
                        ordering_registered: false,
                        refused_flush: Some(owed_flush),
                    };
                }
                inner.holder = Some(tid);
                inner.depth = 0;
                inner.outermost_admitted = true;
                inner.owed.push_back(owed_flush);
                drop(inner);
                self.release();
                SealOutcome {
                    flushed_immediately: true,
                    ordering_registered: false,
                    refused_flush: None,
                }
            }
            Some(holder) if holder == tid => {
                let previous_admission = inner.outermost_admitted;
                inner.depth = inner.depth.saturating_add(1);
                inner.outermost_admitted = true;
                drop(inner);
                let outcome = catch_unwind(AssertUnwindSafe(owed_flush));
                let mut inner = self
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if inner.holder == Some(tid) && inner.depth > 0 {
                    inner.depth -= 1;
                }
                inner.outermost_admitted = previous_admission;
                drop(inner);
                if let Err(payload) = outcome
                    && !thread::panicking()
                {
                    std::panic::resume_unwind(payload);
                }
                SealOutcome {
                    flushed_immediately: true,
                    ordering_registered: false,
                    refused_flush: None,
                }
            }
            Some(_) => {
                self.ordering_window.store(true, Ordering::SeqCst);
                let (ordering_registered, upgraded) = self.register_ordering();
                let refused_flush = if inner.owed.len() >= MAX_OWED_FLUSHES {
                    Some(owed_flush)
                } else {
                    inner.owed.push_back(owed_flush);
                    None
                };
                drop(inner);
                drop(upgraded);
                SealOutcome {
                    flushed_immediately: false,
                    ordering_registered,
                    refused_flush,
                }
            }
        }
    }

    /// Queue `paint` behind this output's owed footer.
    ///
    /// `PaintNow` means no footer is owed or this thread already holds the gate.
    /// `QueueFull` is distinct so a caller can avoid corrupting an open reply box.
    pub fn try_defer(&self, paint: Paint) -> DeferStatus {
        self.defer_inner(paint).0
    }

    /// Queue `paint`, or run it inline for both `PaintNow` and `QueueFull`.
    ///
    /// Returns true only when queued. Call [`StreamOutput::try_defer`] to handle
    /// saturation without immediately painting inside an open reply box.
    pub fn defer_or_run<F>(&self, paint: F) -> bool
    where
        F: FnOnce() + Send + 'static,
    {
        run_or_report(self.try_defer(Box::new(paint)))
    }

    fn defer_inner(&self, paint: Paint) -> (DeferStatus, bool) {
        let tid = thread::current().id();
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !self.ordering_window.load(Ordering::SeqCst) {
            return (DeferStatus::PaintNow(paint), false);
        }
        if inner.holder == Some(tid) {
            return (DeferStatus::PaintNow(paint), true);
        }
        if inner.behind.len() >= MAX_DEFERRED_PAINTS {
            return (DeferStatus::QueueFull(paint), false);
        }
        inner.behind.push_back(paint);
        (DeferStatus::Queued, false)
    }

    /// Run owed flushes then deferred lines and release only at outermost depth zero.
    ///
    /// Private by design: only admission guards and immediate sealing can enter
    /// the drain path, so no caller can release an outer callback's gate early.
    fn release(&self) {
        let tid = thread::current().id();
        let owns = {
            let inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner.holder == Some(tid) && inner.depth == 0
        };
        if owns {
            self.drain_and_release(true);
        }
    }

    fn drain_and_release(&self, release_gate: bool) {
        let tid = thread::current().id();
        let mut first_panic = None;
        while let Some(task) = self.next_task(release_gate) {
            let outcome = catch_unwind(AssertUnwindSafe(task));
            {
                let mut inner = self
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if inner.holder == Some(tid) && inner.depth > 0 {
                    inner.depth -= 1;
                }
            }
            if let Err(payload) = outcome
                && first_panic.is_none()
            {
                first_panic = Some(payload);
            }
        }
        if let Some(payload) = first_panic
            && !thread::panicking()
        {
            std::panic::resume_unwind(payload);
        }
    }

    fn next_task(&self, release_gate: bool) -> Option<Paint> {
        let tid = thread::current().id();
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if inner.holder != Some(tid) {
            return None;
        }
        let task = inner.owed.pop_front().or_else(|| inner.behind.pop_front());
        if let Some(task) = task {
            inner.depth = inner.depth.saturating_add(1);
            inner.outermost_admitted = true;
            return Some(task);
        }
        if release_gate && inner.holder == Some(tid) && inner.depth == 0 {
            inner.holder = None;
            inner.outermost_admitted = false;
            let was_ordering = self.ordering_window.swap(false, Ordering::SeqCst);
            if was_ordering {
                self.unregister_ordering();
            }
            self.gate_cv.notify_all();
        }
        None
    }

    fn register_ordering(&self) -> (bool, Vec<Arc<StreamOutput>>) {
        self.self_weak
            .get()
            .map_or_else(|| (false, Vec::new()), |weak| self.registry.register(weak))
    }

    fn unregister_ordering(&self) {
        if let Some(weak) = self.self_weak.get() {
            self.registry.unregister(weak);
        }
    }
}

/// Releases the paint gate exactly once when an admitted callback exits.
struct ExitGuard<'a> {
    output: &'a StreamOutput,
}

impl Drop for ExitGuard<'_> {
    fn drop(&mut self) {
        self.output.exit_admission();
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
    use std::sync::atomic::Ordering;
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

    fn isolated() -> Arc<StreamOutput> {
        StreamOutput::with_registry(Arc::new(StreamOutputRegistry::new()))
    }

    fn accepted(outcome: SealOutcome) -> SealOutcome {
        assert!(
            outcome.refused_flush.is_none(),
            "the test gate must accept its flush: {outcome:?}"
        );
        outcome
    }

    fn mark_deferring(output: &StreamOutput) {
        output.ordering_window.store(true, Ordering::SeqCst);
    }

    fn register(registry: &StreamOutputRegistry, output: &Arc<StreamOutput>) -> bool {
        let (accepted, upgraded) = registry.register(&Arc::downgrade(output));
        drop(upgraded);
        accepted
    }

    #[test]
    fn worker_id_handles_are_monotonic_and_thread_stable() {
        let first = WorkerId::fresh();
        let second = WorkerId::fresh();
        assert!(second.value() > first.value());
        assert_eq!(WorkerId::new(first.value()), first);
        assert_eq!(WorkerId::current_thread(), WorkerId::current_thread());
        let other = thread::spawn(WorkerId::current_thread).join().unwrap();
        assert_ne!(WorkerId::current_thread(), other);
    }

    #[test]
    fn refused_outer_admission_still_refuses_nested_reentry() {
        let output = isolated();
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let outcome = accepted(output.seal(worker, flush_tagged(&events, "footer")));
        assert!(outcome.flushed_immediately);
        assert!(!outcome.ordering_registered);
        output.admitted(worker, |may_paint| {
            assert!(!may_paint);
            let nested = output.with_admitted(worker, || {
                panic!("a nested call must not bypass the outer refusal");
            });
            assert!(nested.is_none());
        });
        assert!(output.with_admitted(worker, || true).is_none());
        assert!(output.is_sealed(worker));
        assert_eq!(snapshot(&events), vec!["footer"]);
    }

    #[test]
    fn seal_during_paint_owes_footer_then_drains_deferred_lines() {
        let output = isolated();
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let entered = Arc::new(Barrier::new(2));
        let contend = Arc::new(Barrier::new(2));
        let worker_events = Arc::clone(&events);
        let worker_entered = Arc::clone(&entered);
        let worker_contend = Arc::clone(&contend);
        let worker_output = Arc::clone(&output);
        let handle = thread::spawn(move || {
            worker_output.admitted(worker, |may_paint| {
                assert!(may_paint);
                push(&worker_events, "paint");
                worker_entered.wait();
                worker_contend.wait();
            });
        });
        entered.wait();
        let outcome = accepted(output.seal(worker, flush_tagged(&events, "footer")));
        assert!(!outcome.flushed_immediately);
        assert!(outcome.ordering_registered);
        assert!(matches!(
            output.try_defer(Box::new(flush_tagged(&events, "notice"))),
            DeferStatus::Queued
        ));
        contend.wait();
        handle.join().unwrap();
        assert_eq!(snapshot(&events), vec!["paint", "footer", "notice"]);
    }

    #[test]
    fn nested_callback_inside_admitted_callback_after_seal_still_runs() {
        let output = isolated();
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let sealed = Arc::new(Barrier::new(2));
        let contend = Arc::new(Barrier::new(2));
        let worker_events = Arc::clone(&events);
        let worker_sealed = Arc::clone(&sealed);
        let worker_contend = Arc::clone(&contend);
        let worker_output = Arc::clone(&output);
        let handle = thread::spawn(move || {
            worker_output.admitted(worker, |may_paint| {
                assert!(may_paint);
                push(&worker_events, "paint");
                worker_sealed.wait();
                worker_sealed.wait();
                let nested = worker_output.with_admitted(worker, || {
                    push(&worker_events, "nested");
                });
                assert!(nested.is_some());
                worker_contend.wait();
            });
        });
        sealed.wait();
        accepted(output.seal(worker, flush_tagged(&events, "footer")));
        sealed.wait();
        contend.wait();
        handle.join().unwrap();
        assert_eq!(snapshot(&events), vec!["paint", "nested", "footer"]);
    }

    #[test]
    fn holder_seal_runs_only_its_flush_and_never_drains_notice_mid_paint() {
        let output = isolated();
        let first_worker = WorkerId::fresh();
        let second_worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let sealed = Arc::new(Barrier::new(2));
        let contend = Arc::new(Barrier::new(2));
        let worker_events = Arc::clone(&events);
        let worker_sealed = Arc::clone(&sealed);
        let worker_contend = Arc::clone(&contend);
        let worker_output = Arc::clone(&output);
        let handle = thread::spawn(move || {
            worker_output.admitted(first_worker, |may_paint| {
                assert!(may_paint);
                push(&worker_events, "paint-part-1");
                worker_sealed.wait();
                worker_sealed.wait();
                let outcome = accepted(worker_output.seal(
                    second_worker,
                    flush_tagged(&worker_events, "nested-flush-2"),
                ));
                assert!(outcome.flushed_immediately);
                assert!(
                    !snapshot(&worker_events).contains(&"notice"),
                    "holder seal drained a deferred notice before part 2"
                );
                push(&worker_events, "paint-part-2");
                worker_contend.wait();
            });
        });
        sealed.wait();
        accepted(output.seal(first_worker, flush_tagged(&events, "owed-flush-1")));
        assert!(matches!(
            output.try_defer(Box::new(flush_tagged(&events, "notice"))),
            DeferStatus::Queued
        ));
        sealed.wait();
        contend.wait();
        handle.join().unwrap();
        assert_eq!(
            snapshot(&events),
            vec![
                "paint-part-1",
                "nested-flush-2",
                "paint-part-2",
                "owed-flush-1",
                "notice",
            ]
        );
    }

    #[test]
    fn defer_from_the_lock_holder_gets_its_paint_back_and_paints_inline() {
        let output = isolated();
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let sealed = Arc::new(Barrier::new(2));
        let contend = Arc::new(Barrier::new(2));
        let worker_events = Arc::clone(&events);
        let worker_sealed = Arc::clone(&sealed);
        let worker_contend = Arc::clone(&contend);
        let worker_output = Arc::clone(&output);
        let handle = thread::spawn(move || {
            worker_output.admitted(worker, |may_paint| {
                assert!(may_paint);
                push(&worker_events, "paint");
                worker_sealed.wait();
                worker_sealed.wait();
                let status = worker_output
                    .try_defer(Box::new(flush_tagged(&worker_events, "holder-inline")));
                match status {
                    DeferStatus::PaintNow(paint) => paint(),
                    DeferStatus::Queued | DeferStatus::QueueFull(_) => {
                        panic!("the holder must get PaintNow")
                    }
                }
                push(&worker_events, "after-inline");
                worker_contend.wait();
            });
        });
        sealed.wait();
        accepted(output.seal(worker, flush_tagged(&events, "footer")));
        assert!(matches!(
            output.try_defer(Box::new(flush_tagged(&events, "notice"))),
            DeferStatus::Queued
        ));
        sealed.wait();
        contend.wait();
        handle.join().unwrap();
        assert_eq!(
            snapshot(&events),
            vec!["paint", "holder-inline", "after-inline", "footer", "notice"]
        );
    }

    #[test]
    fn defer_or_run_queues_when_owed_and_runs_inline_when_idle_holder_or_full() {
        let output = isolated();
        let idle_events = Arc::new(Mutex::new(Vec::new()));
        assert!(!output.defer_or_run(flush_tagged(&idle_events, "idle")));
        assert_eq!(snapshot(&idle_events), vec!["idle"]);

        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let sealed = Arc::new(Barrier::new(2));
        let contend = Arc::new(Barrier::new(2));
        let worker_events = Arc::clone(&events);
        let worker_sealed = Arc::clone(&sealed);
        let worker_contend = Arc::clone(&contend);
        let worker_output = Arc::clone(&output);
        let handle = thread::spawn(move || {
            worker_output.admitted(worker, |may_paint| {
                assert!(may_paint);
                push(&worker_events, "paint");
                worker_sealed.wait();
                worker_sealed.wait();
                assert!(!worker_output.defer_or_run(flush_tagged(&worker_events, "holder-inline")));
                worker_contend.wait();
            });
        });
        sealed.wait();
        accepted(output.seal(worker, flush_tagged(&events, "footer")));
        for _ in 0..MAX_DEFERRED_PAINTS {
            assert!(matches!(
                output.try_defer(Box::new(flush_tagged(&events, "queued"))),
                DeferStatus::Queued
            ));
        }
        sealed.wait();
        match output.try_defer(Box::new(flush_tagged(&events, "discriminated-full"))) {
            DeferStatus::QueueFull(paint) => paint(),
            DeferStatus::Queued | DeferStatus::PaintNow(_) => {
                panic!("a saturated behind queue must return QueueFull")
            }
        }
        assert!(!output.defer_or_run(flush_tagged(&events, "helper-full")));
        contend.wait();
        handle.join().unwrap();
        let ran = snapshot(&events);
        assert_eq!(
            ran.iter().filter(|tag| **tag == "queued").count(),
            MAX_DEFERRED_PAINTS
        );
        let footer_at = ran.iter().position(|tag| *tag == "footer").unwrap();
        for tag in ["holder-inline", "discriminated-full", "helper-full"] {
            let at = ran.iter().position(|candidate| *candidate == tag).unwrap();
            assert!(at < footer_at, "{tag} painted after the footer: {ran:?}");
        }
        assert!(ran[footer_at + 1..].iter().all(|tag| *tag == "queued"));
    }

    #[test]
    fn no_line_slips_between_the_last_queued_drain_and_lock_release() {
        const PAINTERS: usize = 8;
        const PAINTS_PER_THREAD: usize = 8;
        let output = isolated();
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let sealed = Arc::new(Barrier::new(2));
        let contend = Arc::new(Barrier::new(PAINTERS + 2));
        let worker_events = Arc::clone(&events);
        let worker_sealed = Arc::clone(&sealed);
        let worker_contend = Arc::clone(&contend);
        let worker_output = Arc::clone(&output);
        let handle = thread::spawn(move || {
            worker_output.admitted(worker, |may_paint| {
                assert!(may_paint);
                push(&worker_events, "paint");
                worker_sealed.wait();
                worker_contend.wait();
            });
        });
        sealed.wait();
        accepted(output.seal(worker, flush_tagged(&events, "footer")));
        let mut painters = Vec::new();
        for _ in 0..PAINTERS {
            let painter_events = Arc::clone(&events);
            let painter_contend = Arc::clone(&contend);
            let painter_output = Arc::clone(&output);
            painters.push(thread::spawn(move || {
                painter_contend.wait();
                for _ in 0..PAINTS_PER_THREAD {
                    let status = painter_output
                        .try_defer(Box::new(flush_tagged(&painter_events, "deferred")));
                    match status {
                        DeferStatus::Queued => {}
                        DeferStatus::PaintNow(paint) | DeferStatus::QueueFull(paint) => {
                            paint();
                            push(&painter_events, "immediate");
                        }
                    }
                }
            }));
        }
        contend.wait();
        handle.join().unwrap();
        for painter in painters {
            painter.join().unwrap();
        }
        let ran = snapshot(&events);
        // The in-flight paint and the footer it owed lead: the ordering window
        // only closes once the footer has been drained, so nothing else paints
        // ahead of it.
        assert_eq!(&ran[..2], &["paint", "footer"]);
        // Every line is painted exactly once. One queued while the window was
        // open is drained by the release, and one offered after it closed is
        // handed back and painted inline right away; none is painted twice or
        // left behind in the queue.
        assert_eq!(
            ran.iter().filter(|tag| **tag == "deferred").count(),
            PAINTERS * PAINTS_PER_THREAD
        );
        let inline = ran.iter().filter(|tag| **tag == "immediate").count();
        assert_eq!(ran.len(), 2 + PAINTERS * PAINTS_PER_THREAD + inline);
        // An inline paint is only ever handed back once the window has
        // closed, which is after the footer was drained.
        assert!(
            ran.iter()
                .position(|tag| *tag == "immediate")
                .is_none_or(|position| position > 1),
            "an inline paint preceded the footer: {ran:?}"
        );
    }

    #[test]
    fn owed_queue_cap_returns_the_untouched_flush_and_keeps_worker_sealed() {
        let output = isolated();
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let entered = Arc::new(Barrier::new(2));
        let contend = Arc::new(Barrier::new(2));
        let worker_entered = Arc::clone(&entered);
        let worker_contend = Arc::clone(&contend);
        let worker_output = Arc::clone(&output);
        let handle = thread::spawn(move || {
            worker_output.admitted(worker, |may_paint| {
                assert!(may_paint);
                worker_entered.wait();
                worker_contend.wait();
            });
        });
        entered.wait();
        for _ in 0..MAX_OWED_FLUSHES {
            let outcome = accepted(output.seal(worker, flush_tagged(&events, "queued")));
            assert!(!outcome.flushed_immediately);
        }
        let outcome = output.try_seal_box(worker, Box::new(flush_tagged(&events, "refused")));
        assert!(!outcome.flushed_immediately);
        let refused = outcome.refused_flush.expect("cap must return the flush");
        refused();
        contend.wait();
        handle.join().unwrap();
        let ran = snapshot(&events);
        assert_eq!(ran[0], "refused");
        assert_eq!(ran.len(), 1 + MAX_OWED_FLUSHES);
        assert!(ran[1..].iter().all(|tag| *tag == "queued"));
        assert!(!output.admitted(worker, |may_paint| may_paint));
    }

    #[test]
    fn bounded_sealed_set_never_unseals_evicted_or_stuck_workers() {
        let output = isolated();
        let mut ids = Vec::new();
        for _ in 0..(MAX_SEALED_WORKERS + 16) {
            let id = WorkerId::fresh();
            accepted(output.seal(id, || {}));
            ids.push(id);
        }
        for id in ids {
            assert!(!output.admitted(id, |may_paint| may_paint));
        }
        assert!(output.admitted(WorkerId::fresh(), |may_paint| may_paint));
    }

    #[test]
    fn registry_bounds_registration_and_prunes_idle_or_dead_entries() {
        let registry = Arc::new(StreamOutputRegistry::new());
        let mut outputs = Vec::new();
        for _ in 0..MAX_REGISTERED_OUTPUTS {
            let output = StreamOutput::with_registry(Arc::clone(&registry));
            mark_deferring(&output);
            assert!(register(&registry, &output));
            outputs.push(output);
        }
        let extra = StreamOutput::with_registry(Arc::clone(&registry));
        assert!(!register(&registry, &extra));
        assert!(register(&registry, &outputs[0]));
        drop(outputs);
        assert!(register(&registry, &extra));
        extra.ordering_window.store(false, Ordering::SeqCst);
        let fresh = StreamOutput::with_registry(Arc::clone(&registry));
        mark_deferring(&fresh);
        assert!(register(&registry, &fresh));
    }

    #[test]
    fn panicking_owed_flush_does_not_strand_later_tasks_or_the_gate() {
        let output = isolated();
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let entered = Arc::new(Barrier::new(2));
        let contend = Arc::new(Barrier::new(2));
        let worker_entered = Arc::clone(&entered);
        let worker_contend = Arc::clone(&contend);
        let worker_output = Arc::clone(&output);
        let handle = thread::spawn(move || {
            worker_output.admitted(worker, |may_paint| {
                assert!(may_paint);
                worker_entered.wait();
                worker_contend.wait();
            });
        });
        entered.wait();
        let panic_events = Arc::clone(&events);
        accepted(output.seal(worker, move || {
            push(&panic_events, "boom");
            panic!("owed flush exploded");
        }));
        accepted(output.seal(worker, flush_tagged(&events, "second")));
        assert!(matches!(
            output.try_defer(Box::new(flush_tagged(&events, "notice"))),
            DeferStatus::Queued
        ));
        contend.wait();
        assert!(handle.join().is_err());
        assert_eq!(snapshot(&events), vec!["boom", "second", "notice"]);
        assert!(output.admitted(WorkerId::fresh(), |may_paint| may_paint));
    }

    #[test]
    fn exit_guard_releases_exactly_once_after_callback_panic() {
        let output = isolated();
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            output.admitted::<_, ()>(WorkerId::fresh(), |_| {
                panic!("admitted callback exploded");
            });
        }));
        assert!(outcome.is_err());
        let events = Arc::new(Mutex::new(Vec::new()));
        let seal = accepted(output.seal(WorkerId::fresh(), flush_tagged(&events, "footer")));
        assert!(seal.flushed_immediately);
        assert_eq!(snapshot(&events), vec!["footer"]);
    }

    #[test]
    fn registry_try_defer_preserves_queue_full_status() {
        let registry = Arc::new(StreamOutputRegistry::new());
        let output = StreamOutput::with_registry(Arc::clone(&registry));
        let worker = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        let entered = Arc::new(Barrier::new(2));
        let contend = Arc::new(Barrier::new(2));
        let worker_entered = Arc::clone(&entered);
        let worker_contend = Arc::clone(&contend);
        let worker_output = Arc::clone(&output);
        let handle = thread::spawn(move || {
            worker_output.admitted(worker, |may_paint| {
                assert!(may_paint);
                worker_entered.wait();
                worker_contend.wait();
            });
        });
        entered.wait();
        accepted(output.seal(worker, flush_tagged(&events, "footer")));
        for _ in 0..MAX_DEFERRED_PAINTS {
            assert!(matches!(
                registry.try_defer_paint(Box::new(flush_tagged(&events, "queued"))),
                DeferStatus::Queued
            ));
        }
        match registry.try_defer_paint(Box::new(flush_tagged(&events, "full"))) {
            DeferStatus::QueueFull(paint) => paint(),
            DeferStatus::Queued | DeferStatus::PaintNow(_) => {
                panic!("registry saturation must remain distinct")
            }
        }
        contend.wait();
        handle.join().unwrap();
        let ran = snapshot(&events);
        assert_eq!(ran[0], "full");
        assert_eq!(ran[1], "footer");
        assert_eq!(ran.len(), 2 + MAX_DEFERRED_PAINTS);
    }

    #[test]
    fn holder_paint_now_stops_before_a_later_registered_output() {
        let registry = Arc::new(StreamOutputRegistry::new());
        let holder = StreamOutput::with_registry(Arc::clone(&registry));
        let other = StreamOutput::with_registry(Arc::clone(&registry));
        mark_deferring(&holder);
        mark_deferring(&other);
        assert!(register(&registry, &holder));
        assert!(register(&registry, &other));
        let events = Arc::new(Mutex::new(Vec::new()));

        holder.admitted(WorkerId::fresh(), |may_paint| {
            assert!(may_paint);
            let status = registry.try_defer_paint(Box::new(flush_tagged(&events, "holder")));
            match status {
                DeferStatus::PaintNow(paint) => paint(),
                DeferStatus::Queued | DeferStatus::QueueFull(_) => {
                    panic!("the current holder must paint inline");
                }
            }
            assert!(
                other
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .behind
                    .is_empty()
            );
        });
        assert_eq!(snapshot(&events), vec!["holder"]);
    }

    #[test]
    fn late_worker_paints_are_dropped_while_fresh_worker_is_admitted() {
        let output = isolated();
        let abandoned = WorkerId::fresh();
        let next = WorkerId::fresh();
        let events = Arc::new(Mutex::new(Vec::new()));
        output.admitted(abandoned, |may_paint| {
            assert!(may_paint);
            push(&events, "before-cancel");
        });
        accepted(output.seal(abandoned, flush_tagged(&events, "settled")));
        assert!(
            output
                .with_admitted(abandoned, || push(&events, "late-delta"))
                .is_none()
        );
        output.admitted(next, |may_paint| {
            assert!(may_paint);
            push(&events, "next-turn");
        });
        assert_eq!(
            snapshot(&events),
            vec!["before-cancel", "settled", "next-turn"]
        );
    }

    #[test]
    fn saturated_registry_is_reported_in_seal_outcome() {
        let registry = Arc::new(StreamOutputRegistry::new());
        let mut fillers = Vec::new();
        for _ in 0..MAX_REGISTERED_OUTPUTS {
            let filler = StreamOutput::with_registry(Arc::clone(&registry));
            mark_deferring(&filler);
            assert!(register(&registry, &filler));
            fillers.push(filler);
        }
        let output = StreamOutput::with_registry(Arc::clone(&registry));
        let worker = WorkerId::fresh();
        let entered = Arc::new(Barrier::new(2));
        let contend = Arc::new(Barrier::new(2));
        let worker_entered = Arc::clone(&entered);
        let worker_contend = Arc::clone(&contend);
        let worker_output = Arc::clone(&output);
        let handle = thread::spawn(move || {
            worker_output.admitted(worker, |may_paint| {
                assert!(may_paint);
                worker_entered.wait();
                worker_contend.wait();
            });
        });
        entered.wait();
        let outcome = accepted(output.seal(worker, || {}));
        assert!(!outcome.flushed_immediately);
        assert!(!outcome.ordering_registered);
        contend.wait();
        handle.join().unwrap();
    }
}
