//! Nous Portal auth keepalive health notices.
//!
//! The keepalive is an I/O-free orchestration layer. Callers inject the
//! singleton credential resolver, an optional credential pool, and a health
//! sink. Only a terminal re-login requirement or a terminal pool empty/dead
//! transition publishes [`StaleReason::RefreshRejected`]; ordinary transient
//! failures and cooldown-only pools stay silent.

use crate::auth_health::{ProviderAuthHealthStore, StaleReason};
use crate::pool::CredentialState;

/// Canonical detail used when the local Nous status has no error text.
pub const NOUS_RELOGIN_FALLBACK_DETAIL: &str = "Nous Portal sign-in expired.";

/// Provider slug watched by the Nous keepalive.
const NOUS_PROVIDER: &str = "nous";

/// A terminal or transient singleton refresh failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NousAuthRefreshError {
    /// The local grant is terminal and needs a fresh sign-in.
    ReloginRequired(String),
    /// The failure may clear on a later keepalive tick.
    Transient(String),
}

impl NousAuthRefreshError {
    /// Return whether this failure requires a new sign-in.
    #[must_use]
    pub fn is_relogin_required(&self) -> bool {
        matches!(self, Self::ReloginRequired(_))
    }
}

/// Injected singleton Nous credential state and refresh operation.
pub trait NousKeepaliveBackend {
    /// Return whether any singleton Nous auth state exists.
    fn has_auth_state(&self) -> bool;

    /// Return whether the current state belongs to the free guest tier.
    fn is_guest(&self) -> bool {
        false
    }

    /// Refresh the singleton runtime credentials.
    fn resolve_runtime_credentials(&self) -> Result<(), NousAuthRefreshError>;

    /// Return the local Nous status error used as the notice detail.
    fn local_status_error(&self) -> Option<String> {
        None
    }
}

/// One non-secret Nous pool row state used by the keepalive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NousPoolEntry {
    /// Dead/exhausted/active lifecycle state.
    pub status: CredentialState,
    /// Whether the access token is expired or inside the refresh horizon.
    pub access_expiring: bool,
    /// Whether the invoke agent key is present and outside its refresh horizon.
    pub agent_key_usable: bool,
}

impl NousPoolEntry {
    /// Construct a usable active row.
    #[must_use]
    pub const fn active() -> Self {
        Self {
            status: CredentialState::Active,
            access_expiring: false,
            agent_key_usable: true,
        }
    }

    /// Construct a permanently dead row.
    #[must_use]
    pub const fn dead() -> Self {
        Self {
            status: CredentialState::Dead,
            access_expiring: false,
            agent_key_usable: false,
        }
    }

    /// Construct a cooldown-only row.
    #[must_use]
    pub const fn exhausted() -> Self {
        Self {
            status: CredentialState::Exhausted,
            access_expiring: false,
            agent_key_usable: false,
        }
    }

    /// Mark the access token as expiring.
    #[must_use]
    pub const fn with_access_expiring(mut self, access_expiring: bool) -> Self {
        self.access_expiring = access_expiring;
        self
    }

    /// Mark the invoke agent key as usable or unusable.
    #[must_use]
    pub const fn with_agent_key_usable(mut self, agent_key_usable: bool) -> Self {
        self.agent_key_usable = agent_key_usable;
        self
    }

    /// Return whether this row is permanently dead.
    #[must_use]
    pub fn is_dead(self) -> bool {
        self.status == CredentialState::Dead
    }
}

/// Injected Nous credential-pool operations.
///
/// Every method has a conservative default so a minimal or legacy pool still
/// participates without panicking. Unknown row detail is never treated as a
/// live credential; it simply produces no terminal notice.
pub trait NousCredentialPool {
    /// Return every pool row known to this implementation.
    fn entries(&self) -> Vec<NousPoolEntry> {
        Vec::new()
    }

    /// Return whether the pool contains any credential rows.
    fn has_credentials(&self) -> bool {
        !self.entries().is_empty()
    }

    /// Select a currently request-ready row, or `None` when none is eligible.
    fn select(&self) -> Option<NousPoolEntry> {
        self.entries()
            .into_iter()
            .find(|entry| entry.status == CredentialState::Active)
    }

    /// Return the currently selected row without advancing selection.
    fn peek(&self) -> Option<NousPoolEntry> {
        self.entries().into_iter().find(|entry| !entry.is_dead())
    }

    /// Refresh the selected row, returning a usable row on success.
    fn try_refresh_current(&self) -> Option<NousPoolEntry> {
        None
    }
}

/// Sink that publishes provider auth failures to the health monitor store.
pub trait ProviderAuthFailureSink {
    /// Publish one canonical failure notice.
    fn report_provider_auth_failure(&self, provider: &str, reason: StaleReason, detail: &str);
}

impl<F> ProviderAuthFailureSink for F
where
    F: Fn(&str, StaleReason, &str),
{
    fn report_provider_auth_failure(&self, provider: &str, reason: StaleReason, detail: &str) {
        self(provider, reason, detail);
    }
}

/// Adapter that publishes keepalive failures into a concrete health store.
#[derive(Debug, Clone, Copy)]
pub struct StoreAuthFailureSink<'a> {
    store: &'a ProviderAuthHealthStore,
    home_key: &'a str,
    profile: Option<&'a str>,
    now_secs: f64,
}

impl<'a> StoreAuthFailureSink<'a> {
    /// Bind a store to one home/profile/time slot.
    #[must_use]
    pub const fn new(
        store: &'a ProviderAuthHealthStore,
        home_key: &'a str,
        profile: Option<&'a str>,
        now_secs: f64,
    ) -> Self {
        Self {
            store,
            home_key,
            profile,
            now_secs,
        }
    }
}

impl ProviderAuthFailureSink for StoreAuthFailureSink<'_> {
    fn report_provider_auth_failure(&self, provider: &str, reason: StaleReason, detail: &str) {
        let _commit = self.store.report_provider_auth_failure(
            self.home_key,
            provider,
            reason,
            detail,
            self.profile,
            self.now_secs,
        );
    }
}

/// Return whether a Nous pool is nonempty and every row is dead.
///
/// An empty pool and a cooldown-only pool both return `false`: neither proves
/// that the local sign-in was terminally rejected.
#[must_use]
pub fn nous_pool_all_dead(pool: &dyn NousCredentialPool) -> bool {
    let entries = pool.entries();
    !entries.is_empty() && entries.iter().all(|entry| entry.is_dead())
}

/// Publish the canonical Nous re-login notice.
///
/// The local status error wins when it is nonblank; otherwise the supplied
/// fallback is used, and an empty fallback becomes
/// [`NOUS_RELOGIN_FALLBACK_DETAIL`]. The provider slug and stale reason are
/// fixed so every keepalive path emits the same wire contract as the evaluator.
pub fn publish_nous_relogin_required(
    local_status_error: Option<&str>,
    fallback_detail: &str,
    sink: &dyn ProviderAuthFailureSink,
) {
    let local = local_status_error
        .map(str::trim)
        .filter(|detail| !detail.is_empty());
    let fallback = {
        let fallback = fallback_detail.trim();
        if fallback.is_empty() {
            NOUS_RELOGIN_FALLBACK_DETAIL
        } else {
            fallback
        }
    };
    sink.report_provider_auth_failure(
        NOUS_PROVIDER,
        StaleReason::RefreshRejected,
        local.unwrap_or(fallback),
    );
}

/// Return whether a pool row can serve requests without another refresh.
fn pool_entry_usable(entry: NousPoolEntry) -> bool {
    entry.status == CredentialState::Active && !entry.access_expiring && entry.agent_key_usable
}

/// Refresh one selected pool row and report only terminal empty/dead outcomes.
///
/// `Some(true)` means the selected row is usable or the refresh produced a row
/// that is active, unexpired, and has a usable agent key. A refresh result that
/// is dead, exhausted, expiring, or missing its agent key is not usable and must
/// not be reported as success. `Some(false)` means a pool exists but has no
/// usable row. `None` means there is no Nous pool and the caller should try the
/// singleton state.
fn refresh_selected_pool_entry(
    pool: &dyn NousCredentialPool,
    backend: &dyn NousKeepaliveBackend,
    sink: &dyn ProviderAuthFailureSink,
) -> Option<bool> {
    if !pool.has_credentials() {
        return None;
    }
    let Some(entry) = pool.select() else {
        if nous_pool_all_dead(pool) {
            publish_nous_relogin_required(
                backend.local_status_error().as_deref(),
                NOUS_RELOGIN_FALLBACK_DETAIL,
                sink,
            );
        }
        return Some(false);
    };
    if entry.is_dead() {
        if nous_pool_all_dead(pool) {
            publish_nous_relogin_required(
                backend.local_status_error().as_deref(),
                NOUS_RELOGIN_FALLBACK_DETAIL,
                sink,
            );
        }
        return Some(false);
    }
    if entry.status == CredentialState::Exhausted {
        // A rate-limited row is not signed out and must never produce a
        // terminal re-login notice.
        return Some(false);
    }
    if entry.access_expiring || !entry.agent_key_usable {
        let refreshed_usable = pool.try_refresh_current().is_some_and(pool_entry_usable);
        if refreshed_usable {
            return Some(true);
        }
        let emptied_or_all_dead =
            pool.peek().is_none() && (!pool.has_credentials() || nous_pool_all_dead(pool));
        if emptied_or_all_dead {
            publish_nous_relogin_required(
                backend.local_status_error().as_deref(),
                NOUS_RELOGIN_FALLBACK_DETAIL,
                sink,
            );
        }
        return Some(false);
    }
    Some(true)
}

/// Run one Nous auth keepalive refresh, publishing terminal re-login notices.
///
/// The credential pool is authoritative when it exists. Otherwise a configured
/// singleton state is refreshed. A terminal singleton error, an all-dead pool
/// selection, or a terminal pool refresh that leaves no live credential emits
/// [`StaleReason::RefreshRejected`]. Transient singleton failures, guest state,
/// and cooldown-only pools are silent.
pub fn refresh_nous_auth_keepalive_once(
    pool: Option<&dyn NousCredentialPool>,
    backend: &dyn NousKeepaliveBackend,
    sink: &dyn ProviderAuthFailureSink,
) -> bool {
    if let Some(pool) = pool
        && let Some(result) = refresh_selected_pool_entry(pool, backend, sink)
    {
        return result;
    }
    if !backend.has_auth_state() || backend.is_guest() {
        return false;
    }
    match backend.resolve_runtime_credentials() {
        Ok(()) => true,
        Err(NousAuthRefreshError::ReloginRequired(detail)) => {
            publish_nous_relogin_required(backend.local_status_error().as_deref(), &detail, sink);
            false
        }
        Err(NousAuthRefreshError::Transient(_)) => false,
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;
    use crate::auth_health::{AuthHealthStatus, ProviderAuthHealthStore};

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum RefreshAction {
        None,
        Clear,
        MarkDead,
    }

    struct FakePool {
        entries: RefCell<Vec<NousPoolEntry>>,
        selected: Option<NousPoolEntry>,
        peeked: RefCell<Option<NousPoolEntry>>,
        refresh_result: Option<NousPoolEntry>,
        refresh_action: RefreshAction,
    }

    impl FakePool {
        fn with_entries(entries: Vec<NousPoolEntry>) -> Self {
            Self {
                entries: RefCell::new(entries),
                selected: None,
                peeked: RefCell::new(None),
                refresh_result: None,
                refresh_action: RefreshAction::None,
            }
        }

        fn selecting(mut self, selected: NousPoolEntry) -> Self {
            self.selected = Some(selected);
            self
        }

        fn peeking(mut self, peeked: Option<NousPoolEntry>) -> Self {
            self.peeked = RefCell::new(peeked);
            self
        }

        fn refreshing(mut self, result: Option<NousPoolEntry>, action: RefreshAction) -> Self {
            self.refresh_result = result;
            self.refresh_action = action;
            self
        }
    }

    impl NousCredentialPool for FakePool {
        fn entries(&self) -> Vec<NousPoolEntry> {
            self.entries.borrow().clone()
        }

        fn has_credentials(&self) -> bool {
            !self.entries.borrow().is_empty()
        }

        fn select(&self) -> Option<NousPoolEntry> {
            self.selected
        }

        fn peek(&self) -> Option<NousPoolEntry> {
            *self.peeked.borrow()
        }

        fn try_refresh_current(&self) -> Option<NousPoolEntry> {
            match self.refresh_action {
                RefreshAction::None => {}
                RefreshAction::Clear => {
                    self.entries.borrow_mut().clear();
                    *self.peeked.borrow_mut() = None;
                }
                RefreshAction::MarkDead => {
                    for entry in self.entries.borrow_mut().iter_mut() {
                        entry.status = CredentialState::Dead;
                    }
                    *self.peeked.borrow_mut() = None;
                }
            }
            self.refresh_result
        }
    }

    struct FakeBackend {
        has_state: bool,
        guest: bool,
        result: Result<(), NousAuthRefreshError>,
        local_status_error: Option<String>,
    }

    impl FakeBackend {
        fn singleton(result: Result<(), NousAuthRefreshError>) -> Self {
            Self {
                has_state: true,
                guest: false,
                result,
                local_status_error: None,
            }
        }

        fn with_status_error(mut self, detail: &str) -> Self {
            self.local_status_error = Some(detail.to_owned());
            self
        }
    }

    impl NousKeepaliveBackend for FakeBackend {
        fn has_auth_state(&self) -> bool {
            self.has_state
        }

        fn is_guest(&self) -> bool {
            self.guest
        }

        fn resolve_runtime_credentials(&self) -> Result<(), NousAuthRefreshError> {
            self.result.clone()
        }

        fn local_status_error(&self) -> Option<String> {
            self.local_status_error.clone()
        }
    }

    #[derive(Default)]
    struct Reports {
        entries: RefCell<Vec<(String, StaleReason, String)>>,
    }

    impl Reports {
        fn snapshot(&self) -> Vec<(String, StaleReason, String)> {
            self.entries.borrow().clone()
        }
    }

    impl ProviderAuthFailureSink for Reports {
        fn report_provider_auth_failure(&self, provider: &str, reason: StaleReason, detail: &str) {
            self.entries
                .borrow_mut()
                .push((provider.to_owned(), reason, detail.to_owned()));
        }
    }

    fn reports_refresh_failure(
        pool: Option<&dyn NousCredentialPool>,
        backend: &dyn NousKeepaliveBackend,
        expected_detail: &str,
    ) {
        let reports = Reports::default();
        assert!(!refresh_nous_auth_keepalive_once(pool, backend, &reports));
        assert_eq!(
            reports.snapshot(),
            vec![(
                "nous".to_owned(),
                StaleReason::RefreshRejected,
                expected_detail.to_owned()
            )]
        );
    }

    #[test]
    fn terminal_singleton_error_publishes_local_status_detail() {
        let backend = FakeBackend::singleton(Err(NousAuthRefreshError::ReloginRequired(
            "fixture terminal detail".to_owned(),
        )))
        .with_status_error("fixture status detail");
        reports_refresh_failure(None, &backend, "fixture status detail");
    }

    #[test]
    fn transient_and_guest_failures_never_publish() {
        let transient = FakeBackend::singleton(Err(NousAuthRefreshError::Transient(
            "fixture transient detail".to_owned(),
        )));
        let reports = Reports::default();
        assert!(!refresh_nous_auth_keepalive_once(
            None, &transient, &reports
        ));
        assert_eq!(reports.snapshot().len(), 0);

        let guest = FakeBackend {
            has_state: true,
            guest: true,
            result: Err(NousAuthRefreshError::ReloginRequired(
                "fixture terminal detail".to_owned(),
            )),
            local_status_error: Some("fixture status detail".to_owned()),
        };
        assert!(!refresh_nous_auth_keepalive_once(None, &guest, &reports));
        assert_eq!(reports.snapshot().len(), 0);
    }

    #[test]
    fn empty_pool_falls_back_to_a_successful_singleton_refresh() {
        let backend = FakeBackend::singleton(Ok(()));
        let pool = FakePool::with_entries(Vec::new());
        let reports = Reports::default();
        assert!(refresh_nous_auth_keepalive_once(
            Some(&pool),
            &backend,
            &reports
        ));
        assert_eq!(reports.snapshot().len(), 0);
    }

    #[test]
    fn terminal_singleton_without_status_uses_canonical_fallback() {
        let backend =
            FakeBackend::singleton(Err(NousAuthRefreshError::ReloginRequired(String::new())));
        reports_refresh_failure(None, &backend, NOUS_RELOGIN_FALLBACK_DETAIL);
    }

    #[test]
    fn all_dead_selection_publishes_but_cooldown_only_is_silent() {
        let backend = FakeBackend::singleton(Ok(())).with_status_error("fixture status detail");
        let dead = FakePool::with_entries(vec![NousPoolEntry::dead()]);
        reports_refresh_failure(Some(&dead), &backend, "fixture status detail");

        let exhausted = FakePool::with_entries(vec![NousPoolEntry::exhausted()]);
        let reports = Reports::default();
        assert!(!refresh_nous_auth_keepalive_once(
            Some(&exhausted),
            &backend,
            &reports
        ));
        assert_eq!(reports.snapshot().len(), 0);
    }

    #[test]
    fn terminal_refresh_reports_only_when_no_live_sibling_survives() {
        let backend = FakeBackend::singleton(Ok(()));
        let no_sibling = FakePool::with_entries(vec![NousPoolEntry::dead()])
            .selecting(NousPoolEntry::active().with_access_expiring(true))
            .peeking(None);
        reports_refresh_failure(Some(&no_sibling), &backend, NOUS_RELOGIN_FALLBACK_DETAIL);

        let healthy_sibling =
            FakePool::with_entries(vec![NousPoolEntry::dead(), NousPoolEntry::active()])
                .selecting(NousPoolEntry::active().with_access_expiring(true))
                .peeking(Some(NousPoolEntry::active()));
        let reports = Reports::default();
        assert!(!refresh_nous_auth_keepalive_once(
            Some(&healthy_sibling),
            &backend,
            &reports
        ));
        assert_eq!(reports.snapshot().len(), 0);
    }

    #[test]
    fn terminal_refresh_that_empties_or_dead_marks_pool_publishes() {
        let backend = FakeBackend::singleton(Ok(()));
        let emptying = FakePool::with_entries(vec![NousPoolEntry::active()])
            .selecting(NousPoolEntry::active().with_access_expiring(true))
            .peeking(Some(NousPoolEntry::active()))
            .refreshing(None, RefreshAction::Clear);
        reports_refresh_failure(Some(&emptying), &backend, NOUS_RELOGIN_FALLBACK_DETAIL);

        let dead_marking = FakePool::with_entries(vec![NousPoolEntry::active()])
            .selecting(NousPoolEntry::active().with_access_expiring(true))
            .peeking(Some(NousPoolEntry::active()))
            .refreshing(None, RefreshAction::MarkDead);
        reports_refresh_failure(Some(&dead_marking), &backend, NOUS_RELOGIN_FALLBACK_DETAIL);
    }

    #[test]
    fn unusable_refreshed_pool_rows_are_not_reported_as_usable() {
        let backend = FakeBackend::singleton(Ok(()));
        for refreshed in [
            NousPoolEntry::dead(),
            NousPoolEntry::exhausted(),
            NousPoolEntry::active().with_access_expiring(true),
            NousPoolEntry::active().with_agent_key_usable(false),
        ] {
            let pool =
                FakePool::with_entries(vec![NousPoolEntry::active(), NousPoolEntry::active()])
                    .selecting(NousPoolEntry::active().with_access_expiring(true))
                    .peeking(Some(NousPoolEntry::active()))
                    .refreshing(Some(refreshed), RefreshAction::None);
            let reports = Reports::default();
            assert!(
                !refresh_nous_auth_keepalive_once(Some(&pool), &backend, &reports),
                "{refreshed:?}"
            );
            assert_eq!(reports.snapshot().len(), 0, "{refreshed:?}");
        }

        let recovered = FakePool::with_entries(vec![NousPoolEntry::active()])
            .selecting(NousPoolEntry::active().with_access_expiring(true))
            .peeking(Some(NousPoolEntry::active()))
            .refreshing(Some(NousPoolEntry::active()), RefreshAction::None);
        let reports = Reports::default();
        assert!(refresh_nous_auth_keepalive_once(
            Some(&recovered),
            &backend,
            &reports
        ));
        assert_eq!(reports.snapshot().len(), 0);

        // An unusable refresh result after the pool becomes all dead is
        // terminal and must publish the canonical re-login notice.
        let dead_after_refresh = FakePool::with_entries(vec![NousPoolEntry::active()])
            .selecting(NousPoolEntry::active().with_access_expiring(true))
            .peeking(None)
            .refreshing(Some(NousPoolEntry::dead()), RefreshAction::MarkDead);
        reports_refresh_failure(
            Some(&dead_after_refresh),
            &backend,
            NOUS_RELOGIN_FALLBACK_DETAIL,
        );
    }

    #[test]
    fn all_dead_helper_requires_a_nonempty_pool() {
        let empty = FakePool::with_entries(Vec::new());
        assert!(!nous_pool_all_dead(&empty));

        let dead = FakePool::with_entries(vec![NousPoolEntry::dead()]);
        assert!(nous_pool_all_dead(&dead));

        let exhausted = FakePool::with_entries(vec![NousPoolEntry::exhausted()]);
        assert!(!nous_pool_all_dead(&exhausted));
    }

    #[test]
    fn store_sink_publishes_a_canonical_refresh_rejected_snapshot() {
        let store = ProviderAuthHealthStore::new();
        let sink = StoreAuthFailureSink::new(&store, "fixture-home", None, 10.0);
        let backend = FakeBackend::singleton(Err(NousAuthRefreshError::ReloginRequired(
            "fixture terminal detail".to_owned(),
        )))
        .with_status_error("fixture status detail");
        assert!(!refresh_nous_auth_keepalive_once(None, &backend, &sink));
        let health = store.current_health("fixture-home", "nous");
        assert_eq!(
            health.as_ref().map(|health| health.status),
            Some(AuthHealthStatus::Stale)
        );
        assert_eq!(
            health.as_ref().and_then(|health| health.reason),
            Some(StaleReason::RefreshRejected)
        );
        assert_eq!(
            health.as_ref().and_then(|health| health.detail.as_deref()),
            Some("fixture status detail")
        );
    }
}
