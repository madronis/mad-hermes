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

    /// Space the first reconnect of a restored selection by the initial retry window.
    ///
    /// A session restored immediately after a startup outage stands in with
    /// its saved tools on turn 0; recording the first retry failure there
    /// schedules the first reconnect one initial retry window out instead of
    /// re-dialing the down server synchronously on turn 0. A retry state that
    /// already counts a failure keeps its schedule.
    pub fn defer_initial_retry(&mut self, now: i64) {
        if self.retry.failures == 0 {
            self.record_retry_failure(now);
        }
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

// ===== Unsent calls, short outages, and refused servers =====================

/// Value recorded among a call's HTTP statuses: no server can have acted on it.
pub const RPC_NOT_SENT: u16 = 0;

/// How long a call may wait for a parked server: enough for one that is back up.
pub const KNOWN_DOWN_WAIT_SEC: Duration = Duration::from_secs(1);

/// How long an unsent call may wait for a server that is restarting.
pub const RESTART_WAIT_SEC: Duration = Duration::from_secs(5);

/// How often a wait for a restarting server wakes it again.
pub const RESTART_WAKE_INTERVAL_SEC: Duration = Duration::from_millis(500);

/// How often a refused call may look whether its server is back.
pub const REFUSED_WAKE_INTERVAL_SEC: Duration = Duration::from_secs(5);

/// The error for a call whose server could not be reached: nothing was sent.
pub const UNREACHABLE_MSG: &str = "Failed: MCP server '{s}' is unreachable. The call was not sent and nothing ran there. Hermes is reconnecting in the background. Do NOT retry immediately: go on without this server, or try again later.";

/// The error for a call whose local server process had already exited: nothing was sent.
pub const STDIO_EXITED_MSG: &str = "Failed: the process of local MCP server '{s}' had exited. The call was not sent and nothing ran there. Hermes is restarting it in the background. Do NOT retry immediately: go on without this server, or try again later.";

/// The error for a call whose local server exited after the call began: the outcome is unknown.
pub const STDIO_OUTCOME_UNCERTAIN_MSG: &str = "MCP server '{s}' lost its stdio subprocess after the tool call began. The operation may have completed, so Hermes did not replay it. Do NOT retry automatically; inspect the external state first.";

/// The error for a call whose server could not be reached: nothing was sent.
#[must_use]
pub fn unreachable_message(server_name: &str) -> String {
    UNREACHABLE_MSG.replace("{s}", server_name)
}

/// The error for a call whose local server process had already exited: nothing was sent.
#[must_use]
pub fn stdio_exited_message(server_name: &str) -> String {
    STDIO_EXITED_MSG.replace("{s}", server_name)
}

/// The error for a call whose local server exited after the call began: the outcome is unknown.
#[must_use]
pub fn stdio_outcome_uncertain_message(server_name: &str) -> String {
    STDIO_OUTCOME_UNCERTAIN_MSG.replace("{s}", server_name)
}

/// The error for a call whose OAuth sign-in was rejected: ask for a fresh login, never retry.
pub const NEEDS_REAUTH_MSG: &str = "MCP server '{s}' requires re-authentication.{detail} Run `hermes mcp login {s}` (or delete the tokens file under ~/.hermes/mcp-tokens/ and restart). Do NOT retry this tool - ask the user to re-authenticate.";

/// The error for a call a server that served the connection anonymously rejected with 401: it
/// requires sign-in.
pub const NEEDS_SIGNIN_MSG: &str = "MCP server '{s}' accepted the connection anonymously but rejected this call with 401 - it requires sign-in. Run `hermes mcp login {s}` to set up OAuth for it. Do NOT retry this tool - ask the user to sign in.";

/// The error for a call whose configured static headers were refused.
pub const BAD_TOKEN_MSG: &str = "MCP server '{s}' rejected this call with 401: the configured static headers (bearer token / API key) were refused. Do NOT retry this tool - ask the user to check the credential in `mcp_servers.{s}.headers`.";

/// The error for a call whose app-published access token was refused.
pub const APP_TOKEN_MSG: &str = "MCP server '{s}' rejected this call with 401: the access token its app published was refused. Do NOT retry this tool - ask the user to restart the app (or reconnect it in Hermes), then try again.";

/// How a registered HTTP server authenticates, which decides what a rejected sign-in asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthShape {
    /// OAuth sign-in: a 401 asks for a fresh login.
    Oauth,
    /// A static bearer token or API key in `headers`.
    Headers,
    /// A bearer token read from the app's runtime file at connect.
    App,
    /// The server accepted the connection anonymously but 401s on the call.
    Anonymous,
}

/// The error for a call whose sign-in was rejected, asking for a login instead of retrying.
#[must_use]
pub fn auth_failure_message(shape: AuthShape, server_name: &str, detail: &str) -> String {
    let template = match shape {
        AuthShape::Oauth => NEEDS_REAUTH_MSG,
        AuthShape::Anonymous => NEEDS_SIGNIN_MSG,
        AuthShape::Headers => BAD_TOKEN_MSG,
        AuthShape::App => APP_TOKEN_MSG,
    };
    template
        .replace("{s}", server_name)
        .replace("{detail}", detail)
}

/// The refusal to report after a sign-in refresh retry failed: the unsent refusal when the
/// server is not auth-parked and there is no metadata outage, else `None`.
///
/// A parked sign-in or a metadata outage has its own error; only a retry that met a closed door
/// reports that nothing was sent.
#[must_use]
#[allow(clippy::missing_const_for_fn)]
pub fn unsent_refusal_after_auth_recovery(
    parked: bool,
    metadata_outage: bool,
    unsent: Option<String>,
) -> Option<String> {
    if !parked && !metadata_outage {
        unsent
    } else {
        None
    }
}

/// True when every request this call made met a closed door. One that got through means the
/// tool may have run.
#[must_use]
pub fn never_sent(statuses: &BTreeMap<String, u16>) -> bool {
    !statuses.is_empty() && statuses.values().all(|status| *status == RPC_NOT_SENT)
}

/// Record that a request met a closed door: the transport can still tell a refused connection
/// from an answer lost mid-call, so only it marks the request.
pub fn note_rpc_not_sent(statuses: &mut BTreeMap<String, u16>, request_id: &str) {
    let _ = statuses.insert(request_id.to_owned(), RPC_NOT_SENT);
}

/// Whether a server is parked: it has tools but no session, and stays paused until its next
/// self-probe.
#[must_use]
#[allow(clippy::missing_const_for_fn)]
pub fn is_parked(parked_tool_names: &[String]) -> bool {
    !parked_tool_names.is_empty()
}

/// The shared outage clock of one remote server.
///
/// The first waiting call starts it, calls made beside it share it, and later ones find it run
/// out; a new session resets it. Ports `tools/mcp/unsent_calls.py::outage_wait_left`.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct OutageClock {
    until: Option<f64>,
}

impl OutageClock {
    /// An outage clock with no outage running.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Seconds the calls to this server may still wait in this outage.
    pub fn wait_left(&mut self, now: f64) -> f64 {
        let until = self
            .until
            .get_or_insert(now + RESTART_WAIT_SEC.as_secs_f64());
        (*until - now).max(0.0)
    }

    /// A new session resets the outage clock.
    pub const fn reset(&mut self) {
        self.until = None;
    }
}

/// A server task's state as the unsent-call wait loop reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct WaitTarget {
    /// The server's session generation, when it has one.
    pub session: Option<u64>,
    /// Whether the server is ready.
    pub ready: bool,
    /// Whether the server is shutting down.
    pub shutdown: bool,
    /// Whether the server is parked now.
    pub parked: bool,
    /// The server's failed-attempt sequence.
    pub failures: u32,
}

/// Why a wait for a server to come back ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitUntilBackOutcome {
    /// A ready session other than the failed one arrived.
    Back,
    /// The deadline, shutdown, a new park, or a new failure ended the wait first.
    GiveUp,
    /// The user interrupted the wait.
    Interrupted,
}

/// One scripted step of the wait loop: the clock reading and the server state at that step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaitStep {
    /// Monotonic clock reading for this step.
    pub now: f64,
    /// Whether the user has interrupted.
    pub interrupted: bool,
    /// Server state for this step.
    pub target: WaitTarget,
}

/// The `wait_until_back` loop, driven by scripted clock readings and server states.
///
/// Returns the outcome and how many times the server was woken. With `failures` (the count of
/// failed attempts so far) the first new failure ends the wait; without, the server is tried
/// again every [`RESTART_WAKE_INTERVAL_SEC`], as one that is restarting refuses until it is up.
#[must_use]
pub fn wait_until_back(
    seconds: Duration,
    failed_session: Option<u64>,
    failures: Option<u32>,
    steps: impl IntoIterator<Item = WaitStep>,
) -> (WaitUntilBackOutcome, u32) {
    let mut steps = steps.into_iter();
    let Some(first) = steps.next() else {
        return (WaitUntilBackOutcome::GiveUp, 0);
    };
    let deadline = first.now + seconds.as_secs_f64();
    let mut next_wake = first.now + RESTART_WAKE_INTERVAL_SEC.as_secs_f64();
    let was_parked = first.target.parked;
    let mut wakes = 0_u32;
    let mut current = first;
    loop {
        if current
            .target
            .session
            .is_some_and(|session| Some(session) != failed_session)
            && current.target.ready
        {
            return (WaitUntilBackOutcome::Back, wakes);
        }
        if current.interrupted {
            return (WaitUntilBackOutcome::Interrupted, wakes);
        }
        if current.now >= deadline
            || current.target.shutdown
            || (current.target.parked && !was_parked)
            || failures.is_some_and(|count| current.target.failures > count)
        {
            return (WaitUntilBackOutcome::GiveUp, wakes);
        }
        if failures.is_none() && current.now >= next_wake {
            wakes += 1;
            next_wake = current.now + RESTART_WAKE_INTERVAL_SEC.as_secs_f64();
        }
        let Some(next) = steps.next() else {
            return (WaitUntilBackOutcome::GiveUp, wakes);
        };
        current = next;
    }
}

/// Whether a refused call may look whether its server is back: at most once every
/// [`REFUSED_WAKE_INTERVAL_SEC`], and only while the server has no session.
///
/// A reconnect that succeeds closes the breaker. Spaced out, so a model that keeps calling
/// does not start a crashing local server over and over.
#[must_use]
pub fn wake_while_refused(has_session: bool, last_wake_at: Option<f64>, now: f64) -> bool {
    let last = last_wake_at.unwrap_or(-REFUSED_WAKE_INTERVAL_SEC.as_secs_f64());
    !has_session && now - last >= REFUSED_WAKE_INTERVAL_SEC.as_secs_f64()
}

/// The facts `_acquire_call_server` reads about one server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct CallServerFacts {
    /// Whether the server has a live session.
    pub has_session: bool,
    /// Whether the server can be woken proactively.
    pub can_wake: bool,
    /// Whether a connect attempt is running.
    pub in_connect_attempt: bool,
    /// Whether the server is parked.
    pub parked: bool,
    /// Whether the transport is HTTP (remote) rather than stdio (local).
    pub is_http: bool,
    /// Seconds left in the shared outage wait, when the server is remote.
    pub outage_wait_left: Option<Duration>,
}

/// The wait `_session_back_shortly` asks for, when the server is being brought back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionWait {
    /// How long to wait for the session.
    pub seconds: Duration,
    /// Whether a new failed attempt ends the wait.
    pub bound_by_failures: bool,
}

/// Whether a server without a session gets one within moments, and the wait to run.
///
/// A read-only call to a remote server may wait for its restart (see [`OutageClock`]). Any
/// other call waits for the one attempt that is running or that it starts: a refreshed
/// sign-in, an expired session, a local server's new process. `None` means nothing is
/// bringing the server back.
#[must_use]
pub fn session_back_shortly(
    facts: CallServerFacts,
    tool_timeout: Option<Duration>,
    read_only: bool,
) -> Option<SessionWait> {
    if !facts.can_wake && !facts.in_connect_attempt {
        return None;
    }
    let limit = tool_timeout.unwrap_or(RESTART_WAIT_SEC);
    if read_only
        && !facts.parked
        && facts.is_http
        && let Some(left) = facts.outage_wait_left
        && !left.is_zero()
    {
        return Some(SessionWait {
            seconds: left.min(limit),
            bound_by_failures: false,
        });
    }
    let base = if facts.parked {
        KNOWN_DOWN_WAIT_SEC
    } else {
        RESTART_WAIT_SEC
    };
    Some(SessionWait {
        seconds: base.min(limit),
        bound_by_failures: true,
    })
}

/// The outcome of acquiring a server for a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcquireOutcome {
    /// The call may be dispatched.
    Dispatch,
    /// The server is unreachable: the call was not sent and nothing ran there.
    Unreachable,
    /// The server is not connected and nothing is bringing it back.
    NotConnected,
}

/// Acquire a server for a call, or the error to report.
///
/// `wait_back` is whether the wait `session_back_shortly` asked for succeeded. A server that
/// is unreachable fails at once and says nothing was sent; a server that is not connected and
/// has nothing bringing it back reports the plain not-connected error.
#[must_use]
pub const fn acquire_call_server(
    facts: Option<CallServerFacts>,
    wait_back: bool,
) -> AcquireOutcome {
    let Some(facts) = facts else {
        return AcquireOutcome::NotConnected;
    };
    if facts.has_session || wait_back {
        return AcquireOutcome::Dispatch;
    }
    if facts.in_connect_attempt || facts.can_wake {
        return AcquireOutcome::Unreachable;
    }
    AcquireOutcome::NotConnected
}

/// How a tool call's attempt failed, as far as whether it can have reached the server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallFailureKind {
    /// The local stdio subprocess had already exited before the call.
    StdioChildExited {
        /// Whether the call was already in flight when the subprocess exited.
        in_flight: bool,
    },
    /// Any other failure.
    Other,
}

/// What to say about an attempt that cannot have reached the server; `None` when it may have.
///
/// A pre-dispatch stdio exit and a call whose every request met a closed door cannot have
/// reached the server, so the call is reconnected in the background and the model is told
/// nothing was sent.
#[must_use]
pub fn unsent_message(
    failure: CallFailureKind,
    statuses: &BTreeMap<String, u16>,
    server_name: &str,
) -> Option<String> {
    if let CallFailureKind::StdioChildExited { in_flight: false } = failure {
        return Some(STDIO_EXITED_MSG.replace("{s}", server_name));
    }
    if never_sent(statuses) {
        return Some(UNREACHABLE_MSG.replace("{s}", server_name));
    }
    None
}

/// Have the server reconnect and wait for it as long as an unsent call may: a local server's
/// restart until its first failed start, a remote server's only for read-only calls.
///
/// `None` means the call cannot wait (no server, a parked server, or a write-capable remote
/// call). Half of the call's own time stays for the call: one cut off after it was sent is
/// worse than one not sent.
#[must_use]
pub fn back_for_unsent_call(
    facts: CallServerFacts,
    read_only: bool,
    tool_timeout: Duration,
) -> Option<SessionWait> {
    if facts.parked || (facts.is_http && !read_only) {
        return None;
    }
    let seconds = if facts.is_http {
        facts.outage_wait_left.unwrap_or(Duration::ZERO)
    } else {
        RESTART_WAIT_SEC
    }
    .min(tool_timeout / 2);
    Some(SessionWait {
        seconds,
        bound_by_failures: !facts.is_http,
    })
}

/// The session this attempt goes out on.
///
/// `None` left (it dropped while the call waited its turn) sends nothing: the status records
/// [`RPC_NOT_SENT`] and the caller fails the call.
pub fn session_to_send_on(
    session: Option<u64>,
    statuses: &mut BTreeMap<String, u16>,
    server_name: &str,
) -> Result<u64, String> {
    if let Some(session) = session {
        Ok(session)
    } else {
        let _ = statuses.insert(String::new(), RPC_NOT_SENT);
        Err(format!("MCP server '{server_name}' is not connected"))
    }
}

/// Whether the refused-request watcher must keep polling: it fails once this call's request
/// was refused (every status is [`RPC_NOT_SENT`]).
///
/// The SDK's legacy SSE client drops that error, so the call would otherwise wait out its
/// whole timeout.
#[must_use]
pub fn refused_request_pending(statuses: Option<&BTreeMap<String, u16>>) -> bool {
    statuses.is_none_or(|statuses| !never_sent(statuses))
}

/// The error for a call whose request the server refused.
#[must_use]
pub fn refused_connection_message(server_name: &str) -> String {
    format!("MCP server '{server_name}' refused the connection")
}

/// Whether the server's HTTP transport is the legacy SSE client, whose dropped refusal error
/// the refused-request watcher must race.
#[must_use]
pub fn uses_sse(is_http: bool, sse_fallback: bool, transport: Option<&str>) -> bool {
    is_http && (sse_fallback || transport == Some("sse"))
}

/// Whether a timeout that left the attempt early must be reported as the call's own budget
/// expiring: the attempt was given less than the full timeout (part of it waited for the
/// server), and it ran for at least that shortened budget.
#[must_use]
pub fn timeout_cut_short(time_left: Duration, tool_timeout: Duration, elapsed: Duration) -> bool {
    time_left != tool_timeout && elapsed >= time_left
}

/// The timeout error for a call that spent part of its budget waiting for the server to
/// restart.
#[must_use]
pub fn call_timeout_message(tool_timeout: Duration) -> String {
    format!(
        "MCP call timed out after {:.1}s, part of it waiting for the server to restart",
        tool_timeout.as_secs_f64()
    )
}

/// Whether a server is known: a registered server task or a lazy (schema-cache) config.
///
/// A server that lost its session keeps its tools: a call says it is unreachable and wakes it.
#[must_use]
pub const fn check_fn_available(known_server: bool, lazy_config: bool) -> bool {
    known_server || lazy_config
}

/// `{tool: server}` for those of `names` whose MCP server is down for now.
///
/// An open chat keeps these tools: a call answers that the server is unreachable and wakes it,
/// and `tools[]` does not move twice for one outage.
#[must_use]
pub fn down_mcp_tools<'a, I, F>(names: I, lookup: F) -> BTreeMap<String, String>
where
    I: IntoIterator<Item = &'a str>,
    F: Fn(&str) -> Option<String>,
{
    names
        .into_iter()
        .filter_map(|name| lookup(name).map(|server| (name.to_owned(), server)))
        .collect()
}

/// The registered names plus the tools of servers that are down for now, so a refresh keeps
/// them.
#[must_use]
pub fn prefix_registered_with_down_tools<'a, F>(
    registered: &[&'a str],
    agent_tool_names: &[&'a str],
    lookup: F,
) -> BTreeSet<String>
where
    F: Fn(&str) -> Option<String>,
{
    let mut names: BTreeSet<String> = registered.iter().copied().map(str::to_owned).collect();
    for name in agent_tool_names.iter().copied() {
        if !names.contains(name) && lookup(name).is_some() {
            let _ = names.insert(name.to_owned());
        }
    }
    names
}

/// The facts `restore_agent_tool_prefix` reads to carry a pinned tool across a rebuild.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PinnedToolRestore {
    /// Names pinned by the saved prefix.
    pub pinned: BTreeSet<String>,
    /// Names the fresh agent already has.
    pub fresh: BTreeSet<String>,
    /// Names the registry knows.
    pub registered: BTreeSet<String>,
    /// Pinned names that are device-backed computer-use tools.
    pub device_computer_use: BTreeSet<String>,
    /// `{tool: server}` for pinned tools whose server is down for now.
    pub down: BTreeMap<String, String>,
    /// Names the toolset config permits here.
    pub config_permitted: BTreeSet<String>,
    /// Parked tools selected by the enabled/disabled toolsets.
    pub parked_selected: BTreeSet<String>,
}

impl PinnedToolRestore {
    /// The pinned names carried across the rebuild: registered or down, not fresh, not device
    /// computer use, permitted by config, with parked tools kept when selected.
    #[must_use]
    pub fn carried(&self) -> BTreeSet<String> {
        let down_names: BTreeSet<String> = self.down.keys().cloned().collect();
        let registered: BTreeSet<String> = self.registered.union(&down_names).cloned().collect();
        let mut carried: BTreeSet<String> = self
            .pinned
            .iter()
            .filter(|name| !self.fresh.contains(name.as_str()))
            .filter(|name| registered.contains(name.as_str()))
            .filter(|name| !self.device_computer_use.contains(name.as_str()))
            .cloned()
            .collect();
        let parked: BTreeSet<String> = carried.intersection(&down_names).cloned().collect();
        carried.retain(|name| self.config_permitted.contains(name.as_str()));
        for name in parked {
            if self.parked_selected.contains(&name) {
                let _ = carried.insert(name);
            }
        }
        carried
    }
}

/// One server task's reconnect budget.
///
/// The geometric backoff and the scheduled attempt a tool call may bring forward without
/// changing the schedule, so a model that keeps calling does not hurry a server that is
/// restarting into parking.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RetryBudget {
    /// Current backoff before the next attempt.
    pub backoff: Duration,
    /// When the scheduled attempt is due, while an extra one a tool call asked for runs before
    /// it.
    pub due: Option<f64>,
}

impl RetryBudget {
    /// A budget with the given backoff and no scheduled attempt.
    #[must_use]
    pub const fn new(backoff: Duration) -> Self {
        Self { backoff, due: None }
    }

    /// The delay before the next attempt: the jittered backoff, or the time left until a
    /// scheduled attempt a tool call brought forward.
    #[must_use]
    pub fn delay(&self, now: f64) -> Duration {
        match self.due {
            Some(due) => {
                Duration::try_from_secs_f64((due - now).max(0.0)).unwrap_or(Duration::ZERO)
            }
            None => self.backoff,
        }
    }

    /// Record a reconnect signal that ended the wait early.
    ///
    /// A call-woken server that had connected keeps its schedule (`due`); any other reconnect
    /// resets the backoff.
    pub const fn on_reconnect(&mut self, woken_by_call: bool, ever_connected: bool, due: f64) {
        if woken_by_call && ever_connected {
            self.due = Some(due);
        } else {
            self.backoff = Duration::from_secs(1);
        }
    }

    /// A successful connect clears the scheduled attempt.
    pub const fn on_connected(&mut self) {
        self.due = None;
    }

    /// Whether a failure counts toward the reconnect retries.
    ///
    /// A server that did connect, then dropped, counts whoever asked for the attempt; a
    /// scheduled attempt does not.
    pub const fn counts_failure(&mut self, ready: bool) -> bool {
        if ready {
            self.due = None;
        }
        self.due.is_none()
    }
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

    #[test]
    fn never_sent_requires_every_request_to_have_met_a_closed_door() {
        let mut statuses = BTreeMap::new();
        assert!(!never_sent(&statuses));
        note_rpc_not_sent(&mut statuses, "req-1");
        assert!(never_sent(&statuses));
        note_rpc_not_sent(&mut statuses, "req-2");
        assert!(never_sent(&statuses));
        let _ = statuses.insert("req-3".to_owned(), 200);
        assert!(!never_sent(&statuses));
    }

    #[test]
    fn a_rejected_sign_in_asks_for_a_login_instead_of_retrying() {
        let message = auth_failure_message(AuthShape::Oauth, "server", " The token expired.");
        assert!(message.contains("requires re-authentication"), "{message}");
        assert!(message.contains("hermes mcp login server"), "{message}");
        assert!(message.contains("The token expired."), "{message}");
        let message = auth_failure_message(AuthShape::Anonymous, "server", "");
        assert!(message.contains("requires sign-in"), "{message}");
        let message = auth_failure_message(AuthShape::Headers, "server", "");
        assert!(message.contains("static headers"), "{message}");
        let message = auth_failure_message(AuthShape::App, "server", "");
        assert!(message.contains("app published"), "{message}");
    }

    #[test]
    fn a_refused_retry_reports_the_unsent_refusal_unless_parked_or_in_metadata_outage() {
        let refusal = Some("nothing was sent".to_owned());
        assert_eq!(
            unsent_refusal_after_auth_recovery(false, false, refusal.clone()),
            Some("nothing was sent".to_owned())
        );
        assert_eq!(
            unsent_refusal_after_auth_recovery(true, false, refusal.clone()),
            None
        );
        assert_eq!(
            unsent_refusal_after_auth_recovery(false, true, refusal.clone()),
            None
        );
        assert_eq!(unsent_refusal_after_auth_recovery(false, false, None), None);
    }

    #[test]
    fn outage_clock_is_shared_and_resets_with_a_new_session() {
        let mut clock = OutageClock::new();
        assert_eq!(clock.wait_left(100.0), RESTART_WAIT_SEC.as_secs_f64());
        assert_eq!(clock.wait_left(101.0), RESTART_WAIT_SEC.as_secs_f64() - 1.0);
        assert_eq!(clock.wait_left(105.0), 0.0);
        clock.reset();
        assert_eq!(clock.wait_left(200.0), RESTART_WAIT_SEC.as_secs_f64());
    }

    const fn wait_target(session: Option<u64>, ready: bool) -> WaitTarget {
        WaitTarget {
            session,
            ready,
            shutdown: false,
            parked: false,
            failures: 0,
        }
    }

    const fn wait_step(now: f64, target: WaitTarget) -> WaitStep {
        WaitStep {
            now,
            interrupted: false,
            target,
        }
    }

    #[test]
    fn wait_until_back_returns_when_a_new_ready_session_arrives() {
        let steps = [
            wait_step(0.0, wait_target(None, false)),
            wait_step(0.1, wait_target(Some(2), true)),
        ];
        assert_eq!(
            wait_until_back(Duration::from_secs(5), Some(1), None, steps),
            (WaitUntilBackOutcome::Back, 0)
        );
    }

    #[test]
    fn wait_until_back_ignores_the_failed_session_and_honors_interruption() {
        let steps = [
            wait_step(0.0, wait_target(Some(1), true)),
            WaitStep {
                interrupted: true,
                ..wait_step(0.1, wait_target(Some(1), true))
            },
        ];
        assert_eq!(
            wait_until_back(Duration::from_secs(5), Some(1), None, steps),
            (WaitUntilBackOutcome::Interrupted, 0)
        );
    }

    #[test]
    fn wait_until_back_gives_up_on_shutdown_new_park_or_new_failure() {
        let shutdown = WaitStep {
            target: WaitTarget {
                shutdown: true,
                ..wait_target(None, false)
            },
            ..wait_step(0.0, wait_target(None, false))
        };
        assert_eq!(
            wait_until_back(Duration::from_secs(5), None, None, [shutdown]),
            (WaitUntilBackOutcome::GiveUp, 0)
        );
        let steps = [
            wait_step(0.0, wait_target(None, false)),
            WaitStep {
                target: WaitTarget {
                    parked: true,
                    ..wait_target(None, false)
                },
                ..wait_step(0.1, wait_target(None, false))
            },
        ];
        assert_eq!(
            wait_until_back(Duration::from_secs(5), None, None, steps),
            (WaitUntilBackOutcome::GiveUp, 0)
        );
        let failure = WaitStep {
            target: WaitTarget {
                failures: 1,
                ..wait_target(None, false)
            },
            ..wait_step(0.0, wait_target(None, false))
        };
        assert_eq!(
            wait_until_back(Duration::from_secs(5), None, Some(0), [failure]),
            (WaitUntilBackOutcome::GiveUp, 0)
        );
    }

    #[test]
    fn wait_until_back_wakes_a_restarting_server_on_the_wake_interval() {
        let steps = [
            wait_step(0.0, wait_target(None, false)),
            wait_step(1.0, wait_target(None, false)),
            wait_step(2.0, wait_target(Some(1), true)),
        ];
        assert_eq!(
            wait_until_back(Duration::from_secs(5), None, None, steps),
            (WaitUntilBackOutcome::Back, 1)
        );
    }

    #[test]
    fn refused_calls_look_back_at_most_once_every_five_seconds() {
        assert!(wake_while_refused(false, None, 0.0));
        assert!(!wake_while_refused(true, None, 0.0));
        assert!(wake_while_refused(false, Some(0.0), 5.0));
        assert!(!wake_while_refused(false, Some(0.0), 4.9));
    }

    const fn call_server_facts() -> CallServerFacts {
        CallServerFacts {
            has_session: false,
            can_wake: true,
            in_connect_attempt: false,
            parked: false,
            is_http: true,
            outage_wait_left: None,
        }
    }

    #[test]
    fn a_read_only_remote_call_waits_out_the_shared_outage_but_a_write_does_not() {
        let facts = CallServerFacts {
            outage_wait_left: Some(Duration::from_secs(3)),
            ..call_server_facts()
        };
        let wait = session_back_shortly(facts, Some(Duration::from_secs(10)), true).unwrap();
        assert_eq!(wait.seconds, Duration::from_secs(3));
        assert!(!wait.bound_by_failures);
        let wait = session_back_shortly(facts, Some(Duration::from_secs(10)), false).unwrap();
        assert_eq!(wait.seconds, RESTART_WAIT_SEC);
        assert!(wait.bound_by_failures);
    }

    #[test]
    fn a_parked_server_fails_within_one_second_and_stays_parked() {
        let facts = CallServerFacts {
            can_wake: false,
            in_connect_attempt: true,
            parked: true,
            is_http: false,
            ..call_server_facts()
        };
        let wait = session_back_shortly(facts, None, false).unwrap();
        assert_eq!(wait.seconds, KNOWN_DOWN_WAIT_SEC);
        assert!(wait.bound_by_failures);
        // Nothing is bringing it back: no wait at all.
        let idle = CallServerFacts {
            can_wake: false,
            in_connect_attempt: false,
            ..facts
        };
        assert_eq!(session_back_shortly(idle, None, false), None);
    }

    #[test]
    fn acquire_reports_unreachable_only_when_something_is_bringing_the_server_back() {
        let facts = call_server_facts();
        assert_eq!(
            acquire_call_server(Some(facts), true),
            AcquireOutcome::Dispatch
        );
        assert_eq!(
            acquire_call_server(Some(facts), false),
            AcquireOutcome::Unreachable
        );
        let idle = CallServerFacts {
            can_wake: false,
            in_connect_attempt: false,
            ..facts
        };
        assert_eq!(
            acquire_call_server(Some(idle), false),
            AcquireOutcome::NotConnected
        );
        assert_eq!(
            acquire_call_server(None, false),
            AcquireOutcome::NotConnected
        );
        let live = CallServerFacts {
            has_session: true,
            ..facts
        };
        assert_eq!(
            acquire_call_server(Some(live), false),
            AcquireOutcome::Dispatch
        );
    }

    #[test]
    fn an_unsent_call_says_nothing_was_sent_and_a_mid_call_exit_is_uncertain() {
        let mut statuses = BTreeMap::new();
        note_rpc_not_sent(&mut statuses, "req-1");
        let message = unsent_message(CallFailureKind::Other, &statuses, "server").unwrap();
        assert!(message.contains("was not sent"), "{message}");
        assert!(message.contains("server"), "{message}");
        let message = unsent_message(
            CallFailureKind::StdioChildExited { in_flight: false },
            &BTreeMap::new(),
            "server",
        )
        .unwrap();
        assert!(message.contains("had exited"), "{message}");
        // A mid-call exit may have run the side effect, so it is not an unsent call.
        assert_eq!(
            unsent_message(
                CallFailureKind::StdioChildExited { in_flight: true },
                &BTreeMap::new(),
                "server",
            ),
            None
        );
        assert_eq!(
            unsent_message(CallFailureKind::Other, &BTreeMap::new(), "server"),
            None
        );
    }

    #[test]
    fn an_unsent_call_waits_half_its_budget_and_a_write_remote_call_does_not_wait() {
        let remote = CallServerFacts {
            outage_wait_left: Some(Duration::from_secs(4)),
            ..call_server_facts()
        };
        let wait = back_for_unsent_call(remote, true, Duration::from_secs(10)).unwrap();
        assert_eq!(wait.seconds, Duration::from_secs(4));
        assert!(!wait.bound_by_failures);
        assert_eq!(
            back_for_unsent_call(remote, false, Duration::from_secs(10)),
            None
        );
        let local = CallServerFacts {
            is_http: false,
            outage_wait_left: None,
            ..remote
        };
        let wait = back_for_unsent_call(local, false, Duration::from_secs(10)).unwrap();
        assert_eq!(wait.seconds, Duration::from_secs(5));
        assert!(wait.bound_by_failures);
        let parked = CallServerFacts {
            parked: true,
            ..local
        };
        assert_eq!(
            back_for_unsent_call(parked, false, Duration::from_secs(10)),
            None
        );
    }

    #[test]
    fn a_session_dropped_while_waiting_sends_nothing() {
        let mut statuses = BTreeMap::new();
        assert_eq!(session_to_send_on(Some(7), &mut statuses, "server"), Ok(7));
        assert_eq!(statuses, BTreeMap::new());
        assert_eq!(
            session_to_send_on(None, &mut statuses, "server"),
            Err("MCP server 'server' is not connected".to_owned())
        );
        assert_eq!(statuses.get(""), Some(&RPC_NOT_SENT));
    }

    #[test]
    fn the_refused_watcher_polls_until_every_request_met_a_closed_door() {
        assert!(refused_request_pending(None));
        let mut statuses = BTreeMap::new();
        assert!(refused_request_pending(Some(&statuses)));
        note_rpc_not_sent(&mut statuses, "req-1");
        assert!(!refused_request_pending(Some(&statuses)));
        let _ = statuses.insert("req-2".to_owned(), 200);
        assert!(refused_request_pending(Some(&statuses)));
    }

    #[test]
    fn only_the_legacy_sse_http_transport_races_the_refused_watcher() {
        assert!(uses_sse(true, true, None));
        assert!(uses_sse(true, false, Some("sse")));
        assert!(!uses_sse(true, false, Some("streamable_http")));
        assert!(!uses_sse(false, true, Some("sse")));
    }

    #[test]
    fn a_timeout_cut_short_reports_the_calls_own_budget() {
        assert!(timeout_cut_short(
            Duration::from_secs(3),
            Duration::from_secs(5),
            Duration::from_secs(3)
        ));
        assert!(!timeout_cut_short(
            Duration::from_secs(5),
            Duration::from_secs(5),
            Duration::from_secs(5)
        ));
        assert!(!timeout_cut_short(
            Duration::from_secs(3),
            Duration::from_secs(5),
            Duration::from_secs(2)
        ));
        assert_eq!(
            call_timeout_message(Duration::from_secs(5)),
            "MCP call timed out after 5.0s, part of it waiting for the server to restart"
        );
    }

    #[test]
    fn a_server_that_lost_its_session_is_still_known() {
        assert!(check_fn_available(true, false));
        assert!(check_fn_available(false, true));
        assert!(!check_fn_available(false, false));
    }

    fn down_lookup(name: &str) -> Option<String> {
        if name == "mcp__down__tool" {
            Some("down".to_owned())
        } else {
            None
        }
    }

    #[test]
    fn down_mcp_tools_keeps_the_tools_of_a_server_that_went_down() {
        let down = down_mcp_tools(["mcp__down__tool", "mcp__up__tool"], down_lookup);
        assert_eq!(down.len(), 1);
        assert_eq!(
            down.get("mcp__down__tool").map(String::as_str),
            Some("down")
        );
        let registered = prefix_registered_with_down_tools(
            &["mcp__up__tool"],
            &["mcp__up__tool", "mcp__down__tool"],
            down_lookup,
        );
        assert_eq!(registered.len(), 2);
        assert!(registered.contains("mcp__down__tool"));
    }

    #[test]
    fn a_pinned_tool_of_a_down_server_is_carried_and_a_parked_selected_one_bypasses_config() {
        let restore = PinnedToolRestore {
            pinned: BTreeSet::from([
                "keep".to_owned(),
                "dropped".to_owned(),
                "fresh".to_owned(),
                "device".to_owned(),
                "down".to_owned(),
                "parked".to_owned(),
            ]),
            fresh: BTreeSet::from(["fresh".to_owned()]),
            registered: BTreeSet::from(["keep".to_owned(), "dropped".to_owned()]),
            device_computer_use: BTreeSet::from(["device".to_owned()]),
            down: BTreeMap::from([
                ("down".to_owned(), "server-a".to_owned()),
                ("parked".to_owned(), "server-b".to_owned()),
            ]),
            config_permitted: BTreeSet::from(["keep".to_owned(), "down".to_owned()]),
            parked_selected: BTreeSet::from(["parked".to_owned()]),
        };
        // "keep" is registered and permitted; "dropped" is registered but not permitted;
        // "fresh" is already on the fresh agent; "device" is device computer use; "down" is
        // carried because its server is down; "parked" is carried because it is parked and
        // selected even though config does not permit it.
        assert_eq!(
            restore.carried(),
            BTreeSet::from(["keep".to_owned(), "down".to_owned(), "parked".to_owned()])
        );
    }

    #[test]
    fn a_call_woken_reconnect_keeps_the_schedule_and_a_plain_one_resets_the_backoff() {
        let mut budget = RetryBudget::new(Duration::from_secs(4));
        assert_eq!(budget.delay(10.0), Duration::from_secs(4));
        budget.on_reconnect(true, true, 20.0);
        assert_eq!(budget.delay(10.0), Duration::from_secs(10));
        assert_eq!(budget.delay(25.0), Duration::ZERO);
        budget.on_connected();
        assert_eq!(budget.delay(30.0), Duration::from_secs(4));
        budget.on_reconnect(false, true, 40.0);
        assert_eq!(budget.backoff, Duration::from_secs(1));
        assert_eq!(budget.due, None);
        assert!(budget.counts_failure(false));
        budget.due = Some(50.0);
        assert!(!budget.counts_failure(false));
        assert!(budget.counts_failure(true));
    }
}
