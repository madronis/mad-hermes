//! Conservative settlement of cron runs whose complete text is redelivered.
//!
//! A successful queued text is not, by itself, proof that its run completed:
//! reconnect notices, partial output, attachments, and additional destinations
//! can all remain undelivered. Producers therefore mark whole-run obligations
//! explicitly, and [`SettlementDeliverySink`] settles only complete sends of
//! those obligations.

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};

use hermes_storage::StateStore;

use crate::delivery::{DeliveryFuture, DeliveryItem, DeliverySink};

/// Maximum dead-lettered obligations retained by `DeliveryFailureLedger`.
///
/// The ledger is an in-memory accelerator beside the durable queue, not the
/// queue itself. Capping it keeps a stream of dead-lettered runs from growing
/// process memory without bound; the oldest obligation is forgotten first.
pub const MAX_LEDGER_ENTRIES: usize = 1_024;

/// Whether one queued item may settle its run after complete redelivery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunDeliveryCoverage {
    /// This text is the run's entire outbound delivery, with no attachment or
    /// second destination still owed.
    WholeDelivery,
    /// This is a partial chunk, a notice, an attachment-bearing delivery, or
    /// one of several destinations, so its arrival proves nothing run-wide.
    PartialOrUnrelated,
}

/// Decide the run-wide coverage declared by a queue item.
#[must_use]
pub const fn run_delivery_coverage(item: &DeliveryItem) -> RunDeliveryCoverage {
    if !item.is_reconnect_report && !item.run_id.is_empty() && item.completes_run_delivery {
        RunDeliveryCoverage::WholeDelivery
    } else {
        RunDeliveryCoverage::PartialOrUnrelated
    }
}

/// Write-back interface implemented by a cron execution ledger.
///
/// Implementations must make settlement idempotent and leave unrelated runs
/// untouched. The callback receives queue-assigned obligation identity as well
/// as the producer's job and run identifiers so an implementation can reject
/// ambiguous obligations that are linked to more than one run.
pub trait RedeliverySettlement: Send + Sync {
    /// Mark this completely redelivered obligation as delivered, returning
    /// whether a previously failed run was settled or was already settled.
    fn settle_redelivered(&self, obligation_id: &str, job_id: &str, run_id: &str) -> bool;
}

#[derive(Debug, Default)]
struct LedgerEntries {
    failed: HashMap<String, (String, String)>,
    order: VecDeque<String>,
}

#[derive(Debug, Default)]
pub(crate) struct DeliveryFailureLedger {
    entries: Mutex<LedgerEntries>,
}

impl DeliveryFailureLedger {
    pub(crate) fn record_failure(&self, item: &DeliveryItem) {
        if run_delivery_coverage(item) != RunDeliveryCoverage::WholeDelivery {
            return;
        }
        let mut entries = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if entries
            .failed
            .insert(item.id.clone(), (item.job_id.clone(), item.run_id.clone()))
            .is_none()
        {
            entries.order.push_back(item.id.clone());
        }
        while entries.failed.len() > MAX_LEDGER_ENTRIES {
            let Some(oldest) = entries.order.pop_front() else {
                break;
            };
            entries.failed.remove(&oldest);
        }
    }

    #[cfg(test)]
    pub(crate) fn contains(&self, obligation_id: &str) -> bool {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .failed
            .contains_key(obligation_id)
    }

    #[cfg(test)]
    pub(crate) fn entry_count(&self) -> usize {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .failed
            .len()
    }
}

impl RedeliverySettlement for DeliveryFailureLedger {
    fn settle_redelivered(&self, obligation_id: &str, job_id: &str, run_id: &str) -> bool {
        let mut entries = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let matches = entries
            .failed
            .get(obligation_id)
            .is_some_and(|(failed_job, failed_run)| failed_job == job_id && failed_run == run_id);
        if !matches {
            return false;
        }
        let removed = entries.failed.remove(obligation_id).is_some();
        entries
            .order
            .retain(|queued| queued.as_str() != obligation_id);
        removed
    }
}

/// Durable settlement backed by a shared [`StateStore`].
///
/// The concrete write goes into the store's settlement table, so reopening the
/// process, recreating the queue, or restarting the scheduler still observes
/// the same obligation as settled. A storage error is logged and reported as
/// settled (fail closed): an unreadable proof must never make a run whose
/// occurrence already finished eligible for dispatch again.
#[derive(Clone)]
pub struct StateStoreRedeliverySettlement {
    store: Arc<StateStore>,
}

/// Decide whether a durable settlement releases an obligation for redelivery.
///
/// A readable `false` means the store answered that this obligation is not
/// settled, so the failure ledger keeps it. An unreadable or unwritable proof
/// reports settled, because replaying a finished run is the worse outcome.
const fn fail_closed_settlement(outcome: Result<bool, ()>) -> bool {
    match outcome {
        Ok(settled) => settled,
        Err(()) => true,
    }
}

impl StateStoreRedeliverySettlement {
    /// Back settlement with `store`.
    #[must_use]
    pub fn new(store: Arc<StateStore>) -> Self {
        Self { store }
    }
}

impl RedeliverySettlement for StateStoreRedeliverySettlement {
    fn settle_redelivered(&self, obligation_id: &str, job_id: &str, run_id: &str) -> bool {
        match self
            .store
            .settle_cron_redelivery(obligation_id, job_id, run_id)
        {
            Ok(settled) => settled,
            Err(error) => {
                tracing::warn!(
                    %error,
                    obligation_id = %obligation_id,
                    job_id = %job_id,
                    run_id = %run_id,
                    "durable cron redelivery settlement failed; keeping the finished run settled"
                );
                fail_closed_settlement(Err(()))
            }
        }
    }
}

/// Delivery sink that adds conservative run settlement to ordinary queue I/O.
///
/// Complete sends settle only items marked as a whole-run delivery. Incomplete
/// attachments, retryable failures, permanent failures, reconnect reports, and
/// partial text retain their original outcome without touching a run. Within
/// this sink's lifetime each obligation is offered to the settlement ledger at
/// most once.
pub struct SettlementDeliverySink<'a, S> {
    inner: &'a dyn DeliverySink,
    settlement: &'a S,
    offered: Mutex<HashSet<String>>,
}

impl<'a, S: RedeliverySettlement> SettlementDeliverySink<'a, S> {
    /// Wrap `inner` with run write-back through `settlement`.
    pub fn new(inner: &'a dyn DeliverySink, settlement: &'a S) -> Self {
        Self {
            inner,
            settlement,
            offered: Mutex::new(HashSet::new()),
        }
    }

    fn settle_once(&self, item: &DeliveryItem) {
        if run_delivery_coverage(item) != RunDeliveryCoverage::WholeDelivery {
            return;
        }
        let first_offer = self
            .offered
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(item.id.clone());
        if first_offer {
            let _settled = self
                .settlement
                .settle_redelivered(&item.id, &item.job_id, &item.run_id);
        }
    }
}

impl<S> DeliverySink for SettlementDeliverySink<'_, S>
where
    S: RedeliverySettlement + Send + Sync,
{
    fn deliver(&self, item: &DeliveryItem) -> DeliveryFuture<'_> {
        let item = item.clone();
        Box::pin(async move {
            let outcome = self.inner.deliver(&item).await;
            if outcome.is_complete() {
                self.settle_once(&item);
            }
            outcome
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::assert_is_empty)]
mod tests {
    use std::sync::Arc;

    use crate::delivery::{DeliveryItem, DeliveryOutcome, DeliveryPresentation};

    use super::*;

    #[derive(Debug, Default)]
    struct RecordingSettlement {
        calls: Mutex<Vec<(String, String, String)>>,
        ambiguous: HashSet<String>,
    }

    impl RedeliverySettlement for RecordingSettlement {
        fn settle_redelivered(&self, obligation_id: &str, job_id: &str, run_id: &str) -> bool {
            self.calls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push((
                    obligation_id.to_owned(),
                    job_id.to_owned(),
                    run_id.to_owned(),
                ));
            !self.ambiguous.contains(obligation_id)
        }
    }

    fn item(run_id: &str, coverage: RunDeliveryCoverage) -> DeliveryItem {
        let mut item = DeliveryItem::new_run_delivery(
            "job-1",
            run_id,
            "test",
            "target-1",
            "the complete run text",
            format!("cron:job-1:{run_id}"),
            1,
        )
        .with_presentation(DeliveryPresentation::Notice);
        item.id = format!("obligation-{run_id}");
        item.completes_run_delivery = coverage == RunDeliveryCoverage::WholeDelivery;
        item
    }

    fn calls(settlement: &RecordingSettlement) -> Vec<(String, String, String)> {
        settlement
            .calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    #[tokio::test]
    async fn only_the_runs_whole_completed_text_settles_its_failure() {
        let run = item("run-whole", RunDeliveryCoverage::WholeDelivery);
        let settlement = RecordingSettlement::default();
        let sink = |_item: &DeliveryItem| DeliveryOutcome::Delivered;
        let wrapped = SettlementDeliverySink::new(&sink, &settlement);

        assert_eq!(wrapped.deliver(&run).await, DeliveryOutcome::Delivered);
        wrapped.deliver(&run).await;
        assert_eq!(
            calls(&settlement),
            vec![(
                "obligation-run-whole".to_owned(),
                "job-1".to_owned(),
                "run-whole".to_owned()
            )]
        );
    }

    #[tokio::test]
    async fn partial_unrelated_incomplete_and_failed_text_never_settles_a_run() {
        let partial = item("run-partial", RunDeliveryCoverage::PartialOrUnrelated);
        let other_run = item("run-other", RunDeliveryCoverage::PartialOrUnrelated);
        let mut notice = item("", RunDeliveryCoverage::WholeDelivery);
        notice.is_reconnect_report = true;
        let settlement = RecordingSettlement::default();
        let sink = |item: &DeliveryItem| match item.run_id.as_str() {
            "run-partial" => DeliveryOutcome::DeliveredIncomplete {
                incomplete_attachments: 1,
                warning: "attachment still owed".to_owned(),
            },
            "run-retry" => DeliveryOutcome::RetryableError("offline".to_owned()),
            "run-refused" => DeliveryOutcome::PermanentError("refused".to_owned()),
            _ => DeliveryOutcome::Delivered,
        };
        let wrapped = SettlementDeliverySink::new(&sink, &settlement);

        for item in [
            partial,
            other_run,
            notice,
            item("run-retry", RunDeliveryCoverage::WholeDelivery),
            item("run-refused", RunDeliveryCoverage::WholeDelivery),
        ] {
            let _outcome = wrapped.deliver(&item).await;
        }
        assert_eq!(calls(&settlement).len(), 0);
    }

    #[test]
    fn an_unreadable_durable_settlement_never_reoffers_a_finished_run() {
        assert!(fail_closed_settlement(Err(())));
        assert!(fail_closed_settlement(Ok(true)));
        assert!(!fail_closed_settlement(Ok(false)));
    }

    #[tokio::test]
    async fn shared_obligation_identity_is_not_settled_twice_across_runs() {
        let first = item("run-first", RunDeliveryCoverage::WholeDelivery);
        let mut second = item("run-second", RunDeliveryCoverage::WholeDelivery);
        second.id = first.id.clone();
        let settlement = Arc::new(RecordingSettlement::default());
        let sink = |_item: &DeliveryItem| DeliveryOutcome::Delivered;
        let wrapped = SettlementDeliverySink::new(&sink, settlement.as_ref());

        wrapped.deliver(&first).await;
        wrapped.deliver(&second).await;

        assert_eq!(calls(&settlement).len(), 1);
    }

    #[test]
    fn failure_ledger_is_bounded_and_evicts_oldest_entries() {
        let ledger = DeliveryFailureLedger::default();
        for index in 0..MAX_LEDGER_ENTRIES.saturating_add(8) {
            ledger.record_failure(&item(
                &format!("run-{index}"),
                RunDeliveryCoverage::WholeDelivery,
            ));
        }
        assert_eq!(ledger.entry_count(), MAX_LEDGER_ENTRIES);
        assert!(!ledger.contains("obligation-run-0"));
        assert!(ledger.contains(&format!(
            "obligation-run-{}",
            MAX_LEDGER_ENTRIES.saturating_add(7)
        )));
    }
}
