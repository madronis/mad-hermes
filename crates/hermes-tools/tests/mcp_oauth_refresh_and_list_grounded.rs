#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Grounded checks for MCP OAuth refresh outages and bounded `tools/list`.
//!
//! A transient token endpoint failure keeps the stored grant and waits a
//! bounded, token-bound `Retry-After`. Each `tools/list` page is bounded
//! independently, a timed-out page never destroys the last good catalog, and
//! the next call can still use the transport.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header::AUTHORIZATION};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use hermes_core::{HermesError, HermesResult};
use hermes_tools::mcp::{
    MAX_MCP_TOOLS, MCP_PROTOCOL_VERSION, McpAuthRecovery, McpClient, McpHttpClient, McpToolCatalog,
    McpToolDescriptor, McpToolsPage,
};
use hermes_tools::mcp_oauth::{
    MAX_OAUTH_REFRESH_RETRY_AFTER_SECS, MIN_OAUTH_REFRESH_RETRY_AFTER_SECS, OAuthRefreshCooldown,
    OAuthRefreshFailure, OAuthRefreshOutcome, OAuthRefreshState, OAuthRefreshStatus,
    RefreshAttempt, oauth_refresh_failure_from_error, oauth_refresh_retry_after,
};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use zeroize::Zeroizing;

fn descriptor(name: &str) -> McpToolDescriptor {
    McpToolDescriptor::new(
        name,
        "grounded test tool",
        json!({"type": "object", "properties": {}}),
    )
}

fn descriptors(prefix: &str, count: usize) -> Vec<McpToolDescriptor> {
    (0..count)
        .map(|index| descriptor(&format!("{prefix}_{index}")))
        .collect()
}

fn names(catalog: &McpToolCatalog) -> Vec<String> {
    catalog
        .snapshot()
        .into_iter()
        .map(|descriptor| descriptor.name)
        .collect()
}

fn plain(token: Option<Zeroizing<String>>) -> Option<String> {
    token.map(|token| token.as_str().to_owned())
}

#[test]
fn transient_refresh_outage_preserves_the_existing_grant() {
    let state = OAuthRefreshState::new();
    let now = Instant::now();
    for status in [429_u16, 500, 503] {
        state.install_grant("access-old", "refresh-old");
        let failure = OAuthRefreshFailure::from_token_endpoint_status(status, None);
        let attempt = state.begin_refresh(now).expect("a fresh grant may refresh");
        assert!(failure.preserves_grant(), "{status}");
        assert!(
            state.record_transient_failure(&attempt, &failure, now),
            "{status}"
        );
        assert_eq!(plain(state.access_token()).as_deref(), Some("access-old"));
        assert_eq!(plain(state.refresh_token()).as_deref(), Some("refresh-old"));
    }

    state.install_grant("access-old", "refresh-old");
    let network = OAuthRefreshFailure::network_outage(None);
    let attempt = state.begin_refresh(now).expect("a fresh grant may refresh");
    assert!(network.preserves_grant());
    assert!(state.record_transient_failure(&attempt, &network, now));
    assert_eq!(plain(state.access_token()).as_deref(), Some("access-old"));
    assert_eq!(plain(state.refresh_token()).as_deref(), Some("refresh-old"));
}

#[test]
fn retry_after_is_floored_at_one_second_and_capped_at_one_hour() {
    let one = Duration::from_secs(MIN_OAUTH_REFRESH_RETRY_AFTER_SECS);
    let hour = Duration::from_secs(MAX_OAUTH_REFRESH_RETRY_AFTER_SECS);
    for raw in ["-5", "0", "-0.5", "soon", "", "  "] {
        assert_eq!(oauth_refresh_retry_after(Some(raw)), one, "{raw:?}");
    }
    assert_eq!(oauth_refresh_retry_after(None), one);
    assert_eq!(
        OAuthRefreshFailure::from_token_endpoint_status(429, Some("-5")).retry_after(),
        one
    );
    assert_eq!(oauth_refresh_retry_after(Some("86400")), hour);
    assert_eq!(
        OAuthRefreshFailure::from_token_endpoint_status(503, Some("86400")).retry_after(),
        hour
    );
}

#[test]
fn long_retry_after_never_blocks_a_new_sign_in_or_rotated_grant() {
    let state = OAuthRefreshState::new();
    let now = Instant::now();
    let hour = Duration::from_secs(MAX_OAUTH_REFRESH_RETRY_AFTER_SECS);
    state.install_grant("access-old", "refresh-old");
    let failure = OAuthRefreshFailure::from_token_endpoint_status(503, Some("86400"));
    let attempt = state.begin_refresh(now).expect("a fresh grant may refresh");
    assert!(failure.preserves_grant());
    assert!(state.record_transient_failure(&attempt, &failure, now));
    assert_eq!(
        state.begin_refresh(now).unwrap_err(),
        OAuthRefreshStatus::Deferred { retry_after: hour }
    );
    assert!(matches!(
        state.begin_refresh(now + Duration::from_secs(3_599)),
        Err(OAuthRefreshStatus::Deferred { .. })
    ));
    assert!(state.begin_refresh(now + hour).is_ok());

    state.install_grant("access-new", "refresh-new");
    let attempt = state
        .begin_refresh(now)
        .expect("a new sign-in is not blocked");
    assert_eq!(plain(state.access_token()).as_deref(), Some("access-new"));

    assert!(state.record_transient_failure(&attempt, &failure, now));
    assert!(state.record_refresh_success(&attempt, "access-peer", Some("refresh-peer"), None));
    let attempt = state
        .begin_refresh(now)
        .expect("success clears the cooldown");
    assert_eq!(attempt.refresh_token(), "refresh-peer");
    assert_eq!(
        plain(state.refresh_token()).as_deref(),
        Some("refresh-peer")
    );
}

#[test]
fn late_transient_failure_for_old_token_never_blocks_rotated_grant() {
    let state = OAuthRefreshState::new();
    let now = Instant::now();
    state.install_grant("access-r1", "refresh-r1");
    let attempt_r1 = state
        .begin_refresh(now)
        .expect("R1 starts the refresh attempt");

    // Another process installs R2 while R1's refresh is still in flight.
    state.install_grant("access-r2", "refresh-r2");

    let late_failure = OAuthRefreshFailure::from_token_endpoint_status(503, Some("3600"));
    assert!(
        state.record_transient_failure(&attempt_r1, &late_failure, now),
        "the late failure belongs to R1 and must be recorded for R1"
    );

    let attempt_r2 = state
        .begin_refresh(now)
        .expect("R2 must not inherit R1's one-hour cooldown");
    assert_eq!(attempt_r2.refresh_token(), "refresh-r2");
    assert!(state.record_refresh_success(
        &attempt_r2,
        "access-r2-new",
        Some("refresh-r2-new"),
        None,
    ));
    assert_eq!(
        plain(state.access_token()).as_deref(),
        Some("access-r2-new")
    );
    assert_eq!(
        plain(state.refresh_token()).as_deref(),
        Some("refresh-r2-new")
    );
}

#[test]
fn cooldown_is_keyed_by_the_failed_refresh_token_identity() {
    let cooldown = OAuthRefreshCooldown::new();
    let now = Instant::now();
    let hour = Duration::from_secs(MAX_OAUTH_REFRESH_RETRY_AFTER_SECS);
    cooldown.record("refresh-old", Duration::from_hours(24), now);
    assert_eq!(cooldown.remaining("refresh-old", now), Some(hour));
    assert_eq!(cooldown.remaining("refresh-new", now), None);
    cooldown.clear();
    assert_eq!(cooldown.remaining("refresh-old", now), None);
}

#[test]
fn cooldown_debug_never_prints_refresh_token_digests() {
    let state = OAuthRefreshState::new();
    let now = Instant::now();
    state.install_grant("access-debug", "refresh-debug-secret");
    let attempt = state.begin_refresh(now).expect("a fresh grant may refresh");
    let digest = attempt.refresh_token_digest();
    let digest_hex = digest.iter().fold(String::new(), |mut acc, byte| {
        let _ = std::fmt::Write::write_fmt(&mut acc, format_args!("{byte:02x}"));
        acc
    });
    let failure = OAuthRefreshFailure::from_token_endpoint_status(503, Some("120"));
    assert!(state.record_transient_failure(&attempt, &failure, now));
    let debug = format!("{state:?}");
    assert!(debug.contains("entry_count"), "{debug}");
    assert!(!debug.contains(&digest_hex), "{debug}");
    assert!(!debug.contains(&format!("{digest:?}")), "{debug}");
    assert!(!debug.contains("refresh-debug-secret"), "{debug}");
}

#[test]
fn cooldown_map_is_bounded_at_sixty_four_entries() {
    let cooldown = OAuthRefreshCooldown::new();
    let now = Instant::now();
    for index in 0..65 {
        cooldown.record(&format!("refresh-{index}"), Duration::from_secs(60), now);
    }
    let count = cooldown.entry_count();
    assert!(count <= 64, "{count}");
}

#[test]
fn late_success_and_rejection_after_grant_swap_are_ignored() {
    let state = OAuthRefreshState::new();
    let now = Instant::now();
    state.install_grant("access-r1", "refresh-r1");
    let attempt_r1 = state.begin_refresh(now).expect("R1 starts the refresh");
    state.install_grant("access-r2", "refresh-r2");

    assert!(!state.record_refresh_success(&attempt_r1, "access-late", Some("refresh-late"), None,));
    assert!(!state.record_credential_rejection(&attempt_r1));
    assert_eq!(plain(state.access_token()).as_deref(), Some("access-r2"));
    assert_eq!(plain(state.refresh_token()).as_deref(), Some("refresh-r2"));
}

#[test]
fn refresh_error_classification_keeps_grants_for_outages() {
    let outage = oauth_refresh_failure_from_error(&HermesError::Provider(
        "HTTP 503: token endpoint unavailable".to_owned(),
    ));
    assert!(outage.preserves_grant());
    let timeout = oauth_refresh_failure_from_error(&HermesError::Timeout(
        "token endpoint timed out".to_owned(),
    ));
    assert!(timeout.preserves_grant());
    let wrapped = oauth_refresh_failure_from_error(&HermesError::Provider(
        "HTTP 401: authentication failed (status=503): busy".to_owned(),
    ));
    assert!(wrapped.preserves_grant());
    let rejected = oauth_refresh_failure_from_error(&HermesError::Provider(
        "HTTP 400: invalid_grant".to_owned(),
    ));
    assert!(!rejected.preserves_grant());
    let unauthorized = oauth_refresh_failure_from_error(&HermesError::Provider(
        "HTTP 401: Unauthorized".to_owned(),
    ));
    assert!(!unauthorized.preserves_grant());
}

#[tokio::test]
async fn unanswered_tools_list_page_times_out_and_later_refreshes_still_work() {
    let catalog = McpToolCatalog::new(vec![descriptor("cached_tool")]);
    let error = tokio::time::timeout(
        Duration::from_secs(2),
        catalog.refresh_pages(Duration::from_millis(25), |_cursor| {
            std::future::pending::<HermesResult<McpToolsPage>>()
        }),
    )
    .await
    .expect("refresh must be bounded")
    .unwrap_err();
    assert!(matches!(error, HermesError::Timeout(_)), "{error}");
    assert_eq!(names(&catalog), vec!["cached_tool".to_owned()]);

    let count = catalog
        .refresh_pages(Duration::from_secs(1), |_cursor| async {
            Ok(McpToolsPage {
                tools: vec![descriptor("fresh_tool")],
                next_cursor: None,
            })
        })
        .await
        .expect("a later refresh must still work");
    assert_eq!(count, 1);
    assert_eq!(names(&catalog), vec!["fresh_tool".to_owned()]);
}

#[tokio::test]
async fn each_tools_list_page_gets_its_own_timeout() {
    let catalog = McpToolCatalog::new(Vec::new());
    let count = catalog
        .refresh_pages(Duration::from_millis(500), |cursor| async move {
            tokio::time::sleep(Duration::from_millis(300)).await;
            match cursor.as_deref() {
                None => Ok(McpToolsPage {
                    tools: vec![descriptor("first_a"), descriptor("first_b")],
                    next_cursor: Some("second".to_owned()),
                }),
                Some("second") => Ok(McpToolsPage {
                    tools: vec![descriptor("second_a"), descriptor("second_b")],
                    next_cursor: None,
                }),
                Some(other) => Err(HermesError::Protocol(format!("unexpected cursor {other}"))),
            }
        })
        .await
        .expect("each page is inside its own timeout");
    assert_eq!(count, 4);
    assert_eq!(
        names(&catalog),
        vec![
            "first_a".to_owned(),
            "first_b".to_owned(),
            "second_a".to_owned(),
            "second_b".to_owned()
        ]
    );
}

#[tokio::test]
async fn page_cap_is_per_page_and_multi_page_catalogs_are_not_truncated() {
    let catalog = McpToolCatalog::new(Vec::new());
    let count = catalog
        .refresh_pages(Duration::from_secs(1), |cursor| async move {
            match cursor.as_deref() {
                None => Ok(McpToolsPage {
                    tools: descriptors("page_a", 200),
                    next_cursor: Some("page_b".to_owned()),
                }),
                Some("page_b") => Ok(McpToolsPage {
                    tools: descriptors("page_b", 200),
                    next_cursor: None,
                }),
                Some(other) => Err(HermesError::Protocol(format!("unexpected cursor {other}"))),
            }
        })
        .await
        .expect("two valid pages must both be retained");
    assert_eq!(count, 400);
    assert_eq!(catalog.len(), 400);

    let guarded = McpToolCatalog::new(vec![descriptor("kept")]);
    let error = guarded
        .refresh_pages(Duration::from_secs(1), |_cursor| async {
            Ok(McpToolsPage {
                tools: descriptors("overflow", MAX_MCP_TOOLS + 1),
                next_cursor: None,
            })
        })
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Security(_)), "{error}");
    assert_eq!(names(&guarded), vec!["kept".to_owned()]);
}

#[tokio::test]
async fn unanswered_http_tools_list_releases_the_transport_for_the_next_call() {
    #[derive(Clone)]
    struct SlowList {
        calls: Arc<AtomicUsize>,
    }

    async fn slow_list(State(state): State<SlowList>, Json(request): Json<Value>) -> Response {
        let id = request["id"].clone();
        match request["method"].as_str() {
            Some("initialize") => Json(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {"protocolVersion": MCP_PROTOCOL_VERSION}
            }))
            .into_response(),
            Some("notifications/initialized") => StatusCode::ACCEPTED.into_response(),
            Some("tools/list") => {
                if state.calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
                Json(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "tools": [{
                            "name": "after_timeout",
                            "description": "after timeout",
                            "inputSchema": {"type": "object", "properties": {}}
                        }]
                    }
                }))
                .into_response()
            }
            _ => StatusCode::BAD_REQUEST.into_response(),
        }
    }

    let calls = Arc::new(AtomicUsize::new(0));
    let app = Router::new()
        .route("/mcp", post(slow_list))
        .with_state(SlowList {
            calls: Arc::clone(&calls),
        });
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let address = listener.local_addr().expect("local address");
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let client = McpHttpClient::new_allow_private(format!("http://{address}/mcp"))
        .expect("client")
        .with_request_timeout(Duration::from_millis(200));
    let first = client.tools_list().await;
    assert!(first.is_err(), "the unanswered page must time out");
    let second = tokio::time::timeout(Duration::from_secs(2), client.tools_list())
        .await
        .expect("the next list must not deadlock")
        .expect("the next list must succeed");
    assert_eq!(second[0].name, "after_timeout");
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    server.abort();
}

#[derive(Clone)]
struct OAuthMock {
    tool_authorizations: Arc<Mutex<Vec<String>>>,
    tool_lists: Arc<AtomicUsize>,
}

async fn oauth_mcp_handler(
    State(mock): State<OAuthMock>,
    headers: HeaderMap,
    Json(request): Json<Value>,
) -> Response {
    let id = request["id"].clone();
    match request["method"].as_str() {
        Some("initialize") => Json(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {"protocolVersion": MCP_PROTOCOL_VERSION}
        }))
        .into_response(),
        Some("notifications/initialized") => StatusCode::ACCEPTED.into_response(),
        Some("tools/list") => {
            let _ = mock.tool_lists.fetch_add(1, Ordering::SeqCst);
            let authorization = headers
                .get(AUTHORIZATION)
                .and_then(|value| value.to_str().ok())
                .unwrap_or_default()
                .to_owned();
            mock.tool_authorizations
                .lock()
                .expect("tool authorization list")
                .push(authorization.clone());
            if authorization == "Bearer access-new" {
                Json(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "tools": [{
                            "name": "oauth_tool",
                            "description": "oauth grounded tool",
                            "inputSchema": {"type": "object", "properties": {}}
                        }]
                    }
                }))
                .into_response()
            } else {
                StatusCode::UNAUTHORIZED.into_response()
            }
        }
        _ => StatusCode::BAD_REQUEST.into_response(),
    }
}

async fn oauth_http_server() -> (String, OAuthMock) {
    let mock = OAuthMock {
        tool_authorizations: Arc::new(Mutex::new(Vec::new())),
        tool_lists: Arc::new(AtomicUsize::new(0)),
    };
    let app = Router::new()
        .route("/mcp", post(oauth_mcp_handler))
        .with_state(mock.clone());
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let address = listener.local_addr().expect("local address");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{address}/mcp"), mock)
}

struct OAuthRecovery {
    calls: AtomicUsize,
    seen: Mutex<Vec<String>>,
    fail_first: bool,
}

#[async_trait::async_trait]
impl McpAuthRecovery for OAuthRecovery {
    async fn refresh_bearer_token(&self) -> HermesResult<Option<String>> {
        Ok(None)
    }

    async fn refresh_oauth_grant(&self, attempt: &RefreshAttempt) -> OAuthRefreshOutcome {
        let _ = self.calls.fetch_add(1, Ordering::SeqCst);
        self.seen
            .lock()
            .expect("seen refresh tokens")
            .push(attempt.refresh_token().to_owned());
        if self.fail_first && attempt.refresh_token() == "refresh-old" {
            return OAuthRefreshOutcome::Transient(
                OAuthRefreshFailure::from_token_endpoint_status(503, Some("3600")),
            );
        }
        OAuthRefreshOutcome::Refreshed {
            access_token: "access-new".to_owned(),
            refresh_token: Some("refresh-new".to_owned()),
            expires_in: None,
        }
    }
}

#[tokio::test]
async fn live_http_401_recovery_refreshes_through_oauth_refresh_state() {
    let (endpoint, mock) = oauth_http_server().await;
    let state = Arc::new(OAuthRefreshState::new());
    state.install_grant("access-old", "refresh-old");
    let recovery = Arc::new(OAuthRecovery {
        calls: AtomicUsize::new(0),
        seen: Mutex::new(Vec::new()),
        fail_first: false,
    });
    let client = McpHttpClient::new_allow_private(endpoint)
        .expect("client")
        .with_bearer_token("access-old")
        .with_oauth_refresh_state(Arc::clone(&state))
        .with_auth_recovery(recovery.clone())
        .with_request_timeout(Duration::from_secs(2));

    let tools = tokio::time::timeout(Duration::from_secs(2), client.list_tools_unpinned())
        .await
        .expect("the recovered listing must be bounded")
        .expect("the refreshed 401 must recover");
    assert_eq!(tools[0].name, "oauth_tool");
    assert_eq!(recovery.calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        recovery
            .seen
            .lock()
            .expect("seen refresh tokens")
            .as_slice(),
        ["refresh-old"]
    );
    assert_eq!(plain(state.access_token()).as_deref(), Some("access-new"));
    assert_eq!(plain(state.refresh_token()).as_deref(), Some("refresh-new"));
    assert_eq!(
        mock.tool_authorizations
            .lock()
            .expect("tool authorization list")
            .as_slice(),
        ["Bearer access-old", "Bearer access-new"]
    );
}

#[tokio::test]
async fn live_401_refresh_cooldown_defers_then_accepts_a_newer_grant() {
    let (endpoint, mock) = oauth_http_server().await;
    let state = Arc::new(OAuthRefreshState::new());
    state.install_grant("access-old", "refresh-old");
    let recovery = Arc::new(OAuthRecovery {
        calls: AtomicUsize::new(0),
        seen: Mutex::new(Vec::new()),
        fail_first: true,
    });
    let client = McpHttpClient::new_allow_private(endpoint)
        .expect("client")
        .with_bearer_token("access-old")
        .with_oauth_refresh_state(Arc::clone(&state))
        .with_auth_recovery(recovery.clone())
        .with_request_timeout(Duration::from_secs(2));

    assert!(client.list_tools_unpinned().await.is_err());
    assert_eq!(recovery.calls.load(Ordering::SeqCst), 1);
    assert_eq!(plain(state.access_token()).as_deref(), Some("access-old"));
    assert_eq!(plain(state.refresh_token()).as_deref(), Some("refresh-old"));

    // The same refresh token is still inside its one-hour cooldown, so the
    // next 401 must not call the refresh hook again.
    assert!(client.list_tools_unpinned().await.is_err());
    assert_eq!(recovery.calls.load(Ordering::SeqCst), 1);

    // A newer grant has its own refresh-token identity and clears the wait.
    state.install_grant("access-new", "refresh-new");
    let tools = tokio::time::timeout(Duration::from_secs(2), client.list_tools_unpinned())
        .await
        .expect("the newer grant must refresh without waiting")
        .expect("the newer grant must recover");
    assert_eq!(tools[0].name, "oauth_tool");
    assert_eq!(recovery.calls.load(Ordering::SeqCst), 2);
    assert_eq!(
        recovery
            .seen
            .lock()
            .expect("seen refresh tokens")
            .as_slice(),
        ["refresh-old", "refresh-new"]
    );
    assert_eq!(
        mock.tool_authorizations
            .lock()
            .expect("tool authorization list")
            .last()
            .map(String::as_str),
        Some("Bearer access-new")
    );
}
