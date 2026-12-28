//! Cold-start budgets and retry policy for session-local editor MCP servers.
//!
//! Selection freezes tolerate partial discovery. Turns require the frozen
//! servers, retry servers omitted by an earlier freeze, and retain a successful
//! retry so refreezing does not start that server a second time.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult};

/// Cold-start budget for an editor turn, including a previously omitted server.
pub const EDITOR_MCP_TURN_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

/// Budget for a partial selection freeze, which may continue without a server.
pub const EDITOR_MCP_FREEZE_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Initial delay between failed turn-start retry passes.
pub const EDITOR_MCP_RETRY_BASE_SECONDS: i64 = 30;

/// Maximum delay between failed turn-start retry passes.
pub const EDITOR_MCP_RETRY_CAP_SECONDS: i64 = 600;

/// Why an editor MCP connection is being requested.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditorMcpConnectPhase {
    /// Fresh selection discovery, where omission is allowed.
    PartialFreeze,
    /// Turn-start validation or execution, where cold starts get more time.
    Turn,
}

/// Transport timeout to use for one editor MCP discovery phase.
#[must_use]
pub const fn editor_mcp_connect_budget(phase: EditorMcpConnectPhase) -> Duration {
    match phase {
        EditorMcpConnectPhase::PartialFreeze => EDITOR_MCP_FREEZE_CONNECT_TIMEOUT,
        EditorMcpConnectPhase::Turn => EDITOR_MCP_TURN_CONNECT_TIMEOUT,
    }
}

/// Factory for session-owned MCP transports.
#[async_trait]
pub trait EditorMcpConnector: Send + Sync {
    /// One initialized server connection retained by the session.
    type Connection: Send + Sync + 'static;

    /// Connect `server` within `budget`.
    ///
    /// `retry_now` tells the transport manager to clear this session-scoped
    /// connection failure cooldown before making the attempt. It does not clear
    /// another profile's same-named server.
    async fn connect(
        &self,
        server: &str,
        budget: Duration,
        retry_now: bool,
    ) -> HermesResult<Self::Connection>;
}

/// Connections and manifest growth discovered at the start of one turn.
#[derive(Debug, Clone)]
pub struct EditorMcpTurnSelection<C> {
    /// Live connections keyed by their original editor server names.
    pub connections: BTreeMap<String, Arc<C>>,
    /// Servers that had been left out and successfully joined in this pass.
    pub rejoined: Vec<String>,
}

impl<C> EditorMcpTurnSelection<C> {
    /// Whether the caller must refreeze its editor tool manifest for new servers.
    #[must_use]
    pub fn manifest_grew(&self) -> bool {
        !self.rejoined.is_empty()
    }
}

#[derive(Debug, Default)]
struct RetryState {
    selection: String,
    failures: u32,
    next_retry_at: i64,
}

/// Session-owned editor MCP connection and retry state.
///
/// Reconstructing this value from a persisted server-name selection deliberately
/// starts with no connections and an immediately due retry. A gateway restart
/// therefore cannot permanently preserve a startup omission.
pub struct SessionLocalMcp<D: EditorMcpConnector> {
    connector: Arc<D>,
    frozen: BTreeSet<String>,
    left_out: BTreeSet<String>,
    pending_rejoined: BTreeSet<String>,
    connections: BTreeMap<String, Arc<D::Connection>>,
    retry: RetryState,
}

impl<D: EditorMcpConnector> SessionLocalMcp<D> {
    /// Construct a session-local coordinator using `connector`.
    #[must_use]
    pub fn new(connector: Arc<D>) -> Self {
        Self {
            connector,
            frozen: BTreeSet::new(),
            left_out: BTreeSet::new(),
            pending_rejoined: BTreeSet::new(),
            connections: BTreeMap::new(),
            retry: RetryState::default(),
        }
    }

    /// Names in the committed editor selection.
    #[must_use]
    pub fn frozen_names(&self) -> &BTreeSet<String> {
        &self.frozen
    }

    /// Return a currently retained connection.
    #[must_use]
    pub fn connection(&self, server: &str) -> Option<Arc<D::Connection>> {
        self.connections.get(server).cloned()
    }

    /// Restore a persisted selection with immediately due cold-start retries.
    #[must_use]
    pub fn restored(connector: Arc<D>, servers: impl IntoIterator<Item = String>) -> Self {
        let mut restored = Self::new(connector);
        restored.frozen = servers.into_iter().collect();
        restored.left_out = restored.frozen.clone();
        restored.pending_rejoined = restored.frozen.clone();
        restored.retry.selection = selection_fingerprint(&restored.frozen);
        restored
    }

    /// Discover a new selection with the partial-freeze budget.
    ///
    /// Failed servers are omitted from `connections`, but the full selection is
    /// remembered so the next turn can retry them. Existing healthy connections
    /// are reused rather than closing and reopening their stdio processes.
    pub async fn freeze_selection(
        &mut self,
        servers: impl IntoIterator<Item = String>,
        now: i64,
    ) -> BTreeMap<String, Arc<D::Connection>> {
        self.frozen = servers.into_iter().collect();
        self.pending_rejoined.clear();
        self.retry = RetryState {
            selection: selection_fingerprint(&self.frozen),
            failures: 0,
            next_retry_at: now,
        };
        self.connections
            .retain(|server, _| self.frozen.contains(server));
        for server in self.frozen.clone() {
            if self.connections.contains_key(&server) {
                continue;
            }
            let budget = editor_mcp_connect_budget(EditorMcpConnectPhase::PartialFreeze);
            match connect_with_budget(self.connector.as_ref(), &server, budget, false).await {
                Ok(connection) => {
                    let _ = self.connections.insert(server, Arc::new(connection));
                }
                Err(error) => {
                    tracing::warn!(%error, "editor MCP server failed selection discovery");
                }
            }
        }
        self.left_out = self.missing_servers().into_iter().collect();
        self.connections.clone()
    }

    /// Validate or refill the frozen selection at the start of a turn.
    ///
    /// The first turn after a freeze always retries an omitted server. Later
    /// failures wait 30 seconds, doubling to 10 minutes. Every attempt uses the
    /// 15-second turn budget and explicitly clears a recent transport cooldown.
    /// Successful connections stay retained for the caller's atomic refreeze.
    pub async fn prepare_turn(
        &mut self,
        now: i64,
    ) -> Option<EditorMcpTurnSelection<D::Connection>> {
        let missing = self.missing_servers();
        let retry_due = self.retry_due(now);
        if retry_due {
            for server in missing {
                let budget = editor_mcp_connect_budget(EditorMcpConnectPhase::Turn);
                match connect_with_budget(self.connector.as_ref(), &server, budget, true).await {
                    Ok(connection) => {
                        let _ = self
                            .connections
                            .insert(server.clone(), Arc::new(connection));
                        if self.left_out.remove(&server) {
                            let _ = self.pending_rejoined.insert(server);
                        }
                    }
                    Err(error) => {
                        tracing::warn!(%error, "editor MCP server failed turn discovery");
                    }
                }
            }
            if self.missing_servers().is_empty() {
                self.retry.failures = 0;
                self.retry.next_retry_at = now;
            } else {
                self.record_retry_failure(now);
            }
        }
        if !self.missing_servers().is_empty() {
            return None;
        }
        let rejoined = std::mem::take(&mut self.pending_rejoined)
            .into_iter()
            .collect();
        Some(EditorMcpTurnSelection {
            connections: self.connections.clone(),
            rejoined,
        })
    }

    /// Drop a dead transport while retaining its selection and retry-eligibility state.
    pub fn drop_connection(&mut self, server: &str) {
        let _ = self.connections.remove(server);
    }

    /// Clear every retained connection, for session or viewer teardown.
    pub fn disconnect_all(&mut self) {
        self.connections.clear();
    }

    fn missing_servers(&self) -> Vec<String> {
        self.frozen
            .difference(
                &self
                    .connections
                    .keys()
                    .cloned()
                    .collect::<BTreeSet<String>>(),
            )
            .cloned()
            .collect()
    }

    fn retry_due(&self, now: i64) -> bool {
        self.retry.selection != selection_fingerprint(&self.frozen)
            || now >= self.retry.next_retry_at
    }

    fn record_retry_failure(&mut self, now: i64) {
        let selection = selection_fingerprint(&self.frozen);
        self.retry.failures = if self.retry.selection == selection {
            self.retry.failures.saturating_add(1)
        } else {
            1
        };
        let exponent = self.retry.failures.saturating_sub(1).min(10);
        let delay = EDITOR_MCP_RETRY_BASE_SECONDS
            .saturating_mul(2_i64.saturating_pow(exponent))
            .min(EDITOR_MCP_RETRY_CAP_SECONDS);
        self.retry.selection = selection;
        self.retry.next_retry_at = now.saturating_add(delay);
    }
}

async fn connect_with_budget<D: EditorMcpConnector>(
    connector: &D,
    server: &str,
    budget: Duration,
    retry_now: bool,
) -> HermesResult<D::Connection> {
    match tokio::time::timeout(budget, connector.connect(server, budget, retry_now)).await {
        Ok(result) => result,
        Err(_) => Err(HermesError::Timeout(format!(
            "editor MCP server '{server}' did not connect within {} ms",
            budget.as_millis()
        ))),
    }
}

fn selection_fingerprint(servers: &BTreeSet<String>) -> String {
    let mut fingerprint = String::new();
    for server in servers {
        fingerprint.push_str(&server.len().to_string());
        fingerprint.push(':');
        fingerprint.push_str(server);
        fingerprint.push(';');
    }
    fingerprint
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[derive(Debug, PartialEq, Eq)]
    struct Connection {
        server: String,
    }

    struct ScriptedConnector {
        starts: AtomicUsize,
        delay: Duration,
        outcomes: Mutex<VecDeque<bool>>,
        observations: Mutex<Vec<(Duration, bool)>>,
    }

    impl ScriptedConnector {
        fn new(delay: Duration, outcomes: impl IntoIterator<Item = bool>) -> Self {
            Self {
                starts: AtomicUsize::new(0),
                delay,
                outcomes: Mutex::new(outcomes.into_iter().collect()),
                observations: Mutex::new(Vec::new()),
            }
        }
    }

    #[async_trait]
    impl EditorMcpConnector for ScriptedConnector {
        type Connection = Connection;

        async fn connect(
            &self,
            server: &str,
            budget: Duration,
            retry_now: bool,
        ) -> HermesResult<Self::Connection> {
            self.starts.fetch_add(1, Ordering::SeqCst);
            self.observations.lock().unwrap().push((budget, retry_now));
            tokio::time::sleep(self.delay).await;
            if self.outcomes.lock().unwrap().pop_front().unwrap_or(true) {
                Ok(Connection {
                    server: server.to_owned(),
                })
            } else {
                Err(HermesError::Tool("scripted startup failure".to_owned()))
            }
        }
    }

    #[tokio::test]
    async fn six_second_cold_start_survives_freeze_and_turn() {
        let connector = Arc::new(ScriptedConnector::new(Duration::from_secs(6), [true]));
        let mut session = SessionLocalMcp::new(Arc::clone(&connector));
        let found = session.freeze_selection(["slow".to_owned()], 0).await;
        assert_eq!(found["slow"].server, "slow");
        assert_eq!(connector.starts.load(Ordering::SeqCst), 1);
        assert_eq!(
            connector.observations.lock().unwrap()[0],
            (Duration::from_secs(10), false)
        );

        session.drop_connection("slow");
        let selected = session.prepare_turn(1).await.unwrap();
        assert_eq!(selected.connections["slow"].server, "slow");
        assert_eq!(
            connector.observations.lock().unwrap()[1],
            (Duration::from_secs(15), true)
        );
        assert_eq!(connector.starts.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn omitted_server_rejoins_once_and_refreeze_reuses_that_connection() {
        let connector = Arc::new(ScriptedConnector::new(Duration::ZERO, [false, true]));
        let mut session = SessionLocalMcp::new(Arc::clone(&connector));
        assert!(
            session
                .freeze_selection(["late".to_owned()], 0)
                .await
                .is_empty()
        );

        let first = session.prepare_turn(1).await.unwrap();
        assert_eq!(first.rejoined, vec!["late"]);
        assert!(first.manifest_grew());
        assert_eq!(connector.starts.load(Ordering::SeqCst), 2);

        let second = session.prepare_turn(2).await.unwrap();
        assert_eq!(second.rejoined, Vec::<String>::new());
        assert_eq!(connector.starts.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn failed_turn_clears_cooldown_and_bounded_backoff_does_not_drop_server() {
        let connector = Arc::new(ScriptedConnector::new(
            Duration::ZERO,
            [true, false, false, true],
        ));
        let mut session = SessionLocalMcp::new(Arc::clone(&connector));
        session.freeze_selection(["flaky".to_owned()], 0).await;
        session.drop_connection("flaky");
        assert!(session.prepare_turn(1).await.is_none());
        assert_eq!(connector.starts.load(Ordering::SeqCst), 2);
        assert!(session.prepare_turn(2).await.is_none());
        assert_eq!(connector.starts.load(Ordering::SeqCst), 2);

        assert!(session.prepare_turn(31).await.is_none());
        assert_eq!(connector.starts.load(Ordering::SeqCst), 3);
        assert!(session.prepare_turn(61).await.is_none());
        assert_eq!(connector.starts.load(Ordering::SeqCst), 3);
        assert!(session.prepare_turn(91).await.is_some());
        assert_eq!(connector.starts.load(Ordering::SeqCst), 4);
    }

    #[tokio::test]
    async fn restored_selection_retries_immediately_after_gateway_restart() {
        let connector = Arc::new(ScriptedConnector::new(Duration::ZERO, [true]));
        let mut restored =
            SessionLocalMcp::restored(Arc::clone(&connector), ["slow-before-restart".to_owned()]);
        let selected = restored.prepare_turn(100).await.unwrap();
        assert_eq!(selected.rejoined, vec!["slow-before-restart"]);
        assert_eq!(connector.starts.load(Ordering::SeqCst), 1);
    }
}
