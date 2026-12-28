//! Turn-scoped record of the models a provider rejected as not served.
//!
//! A [`FallbackProvider`](crate::FallbackProvider) chain answers a request on
//! whichever of its routes serves it, and a route may name a model the caller
//! never asked for. The chain's final error therefore cannot say which model
//! the provider refused, and naming the requested one would be a guess. Every
//! request that fails as a missing model records the model it named under a
//! ledger the caller installs around its turn ([`scope_rejected_models`]), and
//! the caller reads that ledger once the turn has settled.

use std::future::Future;
use std::sync::{Arc, Mutex, MutexGuard};

use hermes_core::HermesError;

use crate::diagnostics::ProviderFailureClass;

/// Distinct models one turn can be refused. A chain names at most the primary
/// and sixteen fallback models, which leaves room for its auxiliary requests.
const MAX_REJECTED_MODELS: usize = 32;

/// Models the provider rejected as not served while one turn ran.
///
/// The record keeps first-refusal order and lists a model once. It is a fact
/// about the requests that named those models, never about the model a caller
/// wished had served the turn.
#[derive(Debug, Default)]
pub struct RejectedModels {
    models: Mutex<Vec<String>>,
}

impl RejectedModels {
    fn state(&self) -> MutexGuard<'_, Vec<String>> {
        match self.models.lock() {
            Ok(models) => models,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn note(&self, model: &str) {
        if model.is_empty() {
            return;
        }
        let mut models = self.state();
        if models.len() < MAX_REJECTED_MODELS && !models.iter().any(|known| known == model) {
            models.push(model.to_owned());
        }
    }

    /// The recorded models, in the order the provider refused them.
    #[must_use]
    pub fn models(&self) -> Vec<String> {
        self.state().clone()
    }
}

tokio::task_local! {
    static REJECTED_MODELS: Arc<RejectedModels>;
}

/// Record the model of a request the provider rejected as not served.
///
/// Every other failure is ignored: only a `model_not_found` classification
/// says that the model itself was refused. The record lands in the ledger
/// installed for the current turn by [`scope_rejected_models`]; outside a turn
/// nothing is kept.
pub fn note_rejected_model(error: &HermesError, model: &str) {
    if ProviderFailureClass::from_agent_error(error) != Some(ProviderFailureClass::ModelNotFound) {
        return;
    }
    if let Ok(rejected) = REJECTED_MODELS.try_with(Arc::clone) {
        rejected.note(model);
    }
}

/// Run `future` with `ledger` recording every model its provider traffic
/// rejects as not served.
pub async fn scope_rejected_models<F: Future>(ledger: Arc<RejectedModels>, future: F) -> F::Output {
    REJECTED_MODELS.scope(ledger, future).await
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use hermes_core::HermesError;

    use super::*;

    fn missing() -> HermesError {
        HermesError::Provider("HTTP 404: model not found".to_owned())
    }

    #[tokio::test]
    async fn a_turn_keeps_each_refused_model_once_and_in_order() {
        let ledger = Arc::new(RejectedModels::default());
        scope_rejected_models(Arc::clone(&ledger), async {
            note_rejected_model(&missing(), "chosen");
            note_rejected_model(&missing(), "fallback");
            note_rejected_model(&missing(), "chosen");
            // Another failure class does not refuse the model.
            note_rejected_model(
                &HermesError::Provider("HTTP 503: overloaded".to_owned()),
                "busy",
            );
            note_rejected_model(&missing(), "");
        })
        .await;
        assert_eq!(ledger.models(), ["chosen", "fallback"]);
    }

    #[tokio::test]
    async fn a_record_outside_a_scoped_turn_is_dropped() {
        note_rejected_model(&missing(), "chosen");
        let ledger = Arc::new(RejectedModels::default());
        assert_eq!(ledger.models(), Vec::<String>::new());
    }

    #[tokio::test]
    async fn the_record_is_bounded() {
        let ledger = Arc::new(RejectedModels::default());
        scope_rejected_models(Arc::clone(&ledger), async {
            for index in 0..MAX_REJECTED_MODELS + 8 {
                note_rejected_model(&missing(), &format!("model-{index}"));
            }
        })
        .await;
        let models = ledger.models();
        assert_eq!(models.len(), MAX_REJECTED_MODELS);
        assert_eq!(models.last().unwrap(), "model-31");
    }
}
