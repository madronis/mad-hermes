//! Grounded tests for the bounded per-peer failed bearer authentication lockout.
//!
//! The HTTP fixtures mirror production serving by wiring the connected peer
//! address into request extensions, so every assertion runs against the peer
//! bucket a real client lands in.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use hermes_agent::{AIAgent, AgentConfig};
use hermes_core::{GatewayConfig, HermesConfig, HermesHome};
use hermes_cron::{CronScheduler, MissedRunPolicy};
use hermes_gateway::{
    AUTH_FAILURE_COOLDOWN, AUTH_FAILURE_MAX_PEERS, AUTH_FAILURE_THRESHOLD, AUTH_FAILURE_WINDOW,
    AuthAdmission, AuthFailureTracker, AuthPeer, GatewayState, SessionTurnCoordinator,
    TurnControls, build_router,
};
use hermes_security::PairingGate;
use hermes_storage::StateStore;
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;
use zeroize::Zeroizing;

const GATEWAY_TOKEN: &str = "auth-rate-limit-grounded-token";
const WRONG_TOKEN: &str = "wrong-token";

fn peer(octets: [u8; 4]) -> AuthPeer {
    AuthPeer::Ip(IpAddr::V4(Ipv4Addr::from(octets)))
}

/// The `index`-th address of the documentation prefix `2001:db8::/32`.
fn doc_peer(index: usize) -> AuthPeer {
    let [first, second, third, fourth] = u32::try_from(index)
        .expect("index fits in u32")
        .to_be_bytes();
    AuthPeer::Ip(IpAddr::V6(Ipv6Addr::new(
        0x2001,
        0x0db8,
        0,
        0,
        0,
        0,
        u16::from_be_bytes([first, second]),
        u16::from_be_bytes([third, fourth]),
    )))
}

fn fail(tracker: &AuthFailureTracker, peer: AuthPeer, now: Instant) -> AuthAdmission {
    tracker.admit(peer, now, || false)
}

fn succeed(tracker: &AuthFailureTracker, peer: AuthPeer, now: Instant) -> AuthAdmission {
    tracker.admit(peer, now, || true)
}

fn locked() -> AuthAdmission {
    AuthAdmission::LockedOut {
        retry_after: AUTH_FAILURE_COOLDOWN,
    }
}

struct Fixture {
    _directory: tempfile::TempDir,
    base: String,
    server: JoinHandle<()>,
    client: reqwest::Client,
}

/// Build the gateway state a desktop or server profile would serve: an
/// in-memory store, a scripted agent, and a bearer-protected HTTP surface.
fn gateway_state(directory: &tempfile::TempDir) -> Arc<GatewayState> {
    let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
    home.ensure_layout().unwrap();
    let workspace = directory.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let store = Arc::new(StateStore::open_in_memory().unwrap());
    let agent = Arc::new(
        AIAgent::new_scripted(
            AgentConfig {
                config: HermesConfig::default(),
                context_window: 32_768,
                workspace_root: workspace,
                home: home.clone(),
            },
            Arc::clone(&store),
            Vec::new(),
        )
        .unwrap(),
    );
    let cron =
        Arc::new(CronScheduler::new(Arc::clone(&store), 1, MissedRunPolicy::RunOnce).unwrap());
    Arc::new(GatewayState {
        agent,
        store,
        cron,
        coordinator: Arc::new(SessionTurnCoordinator::new()),
        controls: Arc::new(TurnControls::default()),
        pairing: Arc::new(Mutex::new(
            PairingGate::new(b"auth-rate-limit-grounded-pairing").unwrap(),
        )),
        bearer_token: Some(Zeroizing::new(GATEWAY_TOKEN.to_owned())),
        webhook_secret: None,
        whatsapp_app_secret: None,
        whatsapp_verify_token: None,
        msgraph_client_state: None,
        matrix_webhook_token: None,
        mattermost_webhook_token: None,
        signal_webhook_token: None,
        google_chat_webhook_token: None,
        line_channel_secret: None,
        bluebubbles_webhook_token: None,
        ntfy_webhook_token: None,
        dingtalk_webhook_token: None,
        feishu_webhook_token: None,
        wecom_webhook_token: None,
        weixin_webhook_token: None,
        qq_webhook_token: None,
        sms_webhook_token: None,
        email_webhook_token: None,
        irc_webhook_token: None,
        simplex_webhook_token: None,
        home_assistant_webhook_token: None,
        approval_broker: None,
        telegram_health: None,
        web_dist_dir: None,
        platform_outbox: None,
        config: GatewayConfig {
            bind: "127.0.0.1".to_owned(),
            port: 0,
            ..GatewayConfig::default()
        },
    })
}

impl Fixture {
    async fn spawn() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let router = build_router(gateway_state(&directory));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        // Production serving wires the connected peer into request extensions.
        let server = tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                router.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await;
        });
        Self {
            _directory: directory,
            base: format!("http://{address}"),
            server,
            client: reqwest::Client::builder().no_proxy().build().unwrap(),
        }
    }

    async fn get(&self, path: &str, bearer: Option<&str>, extra: &[(&str, String)]) -> Reply {
        let mut request = self.client.get(format!("{}{path}", self.base));
        if let Some(bearer) = bearer {
            request = request.bearer_auth(bearer);
        }
        for (name, value) in extra {
            request = request.header(*name, value.as_str());
        }
        let response = request.send().await.unwrap();
        let retry_after = response
            .headers()
            .get("retry-after")
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse::<u64>().ok());
        let status = response.status().as_u16();
        let body = response.json::<Value>().await.unwrap();
        Reply {
            status,
            retry_after,
            body,
        }
    }

    /// Send a WebSocket upgrade carrying `authorization` and return the
    /// response head.
    async fn ws_upgrade(&self, authorization: &str) -> String {
        let authority = self
            .base
            .strip_prefix("http://")
            .expect("loopback base URL")
            .to_owned();
        let mut stream = TcpStream::connect(&authority).await.unwrap();
        let ws_key = ["dGhlIHNhbXBs", "ZSBub25jZQ=="].concat();
        let request = format!(
            "GET /ws HTTP/1.1\r\nHost: {authority}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {ws_key}\r\nSec-WebSocket-Version: 13\r\n{authorization}\r\n"
        );
        stream.write_all(request.as_bytes()).await.unwrap();
        let mut head = Vec::new();
        let mut chunk = [0_u8; 1024];
        while !head.windows(4).any(|window| window == b"\r\n\r\n") {
            let read = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut chunk))
                .await
                .unwrap()
                .unwrap();
            assert!(read > 0, "upgrade response ended early");
            head.extend_from_slice(&chunk[..read]);
        }
        String::from_utf8(head).unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.server.abort();
    }
}

struct Reply {
    status: u16,
    retry_after: Option<u64>,
    body: Value,
}

#[tokio::test]
async fn failures_below_the_threshold_are_401_and_the_lockout_is_429_with_retry_after() {
    let fixture = Fixture::spawn().await;
    for _ in 0..AUTH_FAILURE_THRESHOLD - 1 {
        let reply = fixture
            .get("/v1/capabilities", Some(WRONG_TOKEN), &[])
            .await;
        assert_eq!(reply.status, 401);
        assert_eq!(reply.retry_after, None);
    }
    // The attempt that reaches the threshold is still an ordinary refusal.
    let threshold = fixture
        .get("/v1/capabilities", Some(WRONG_TOKEN), &[])
        .await;
    assert_eq!(threshold.status, 401);

    let locked_out = fixture
        .get("/v1/capabilities", Some(WRONG_TOKEN), &[])
        .await;
    assert_eq!(locked_out.status, 429);
    assert!(
        locked_out
            .retry_after
            .is_some_and(|seconds| (1..=AUTH_FAILURE_COOLDOWN.as_secs()).contains(&seconds))
    );
    assert_eq!(
        locked_out.body["error"]["message"],
        "Too many failed authentication attempts"
    );

    // The lockout precedes the credential check, so guessing stops being observable.
    let correct = fixture
        .get("/v1/capabilities", Some(GATEWAY_TOKEN), &[])
        .await;
    assert_eq!(correct.status, 429);

    // Liveness stays available: the public status route keeps answering while
    // refusing to project anything the bearer would unlock.
    let status = fixture.get("/api/status", Some(GATEWAY_TOKEN), &[]).await;
    assert_eq!(status.status, 200);
    assert_eq!(status.body["status"], "ok");
    assert!(status.body.get("session_count").is_none());
}

#[tokio::test]
async fn forwarding_headers_do_not_select_the_lockout_bucket() {
    let fixture = Fixture::spawn().await;
    for index in 0..AUTH_FAILURE_THRESHOLD {
        let reply = fixture
            .get(
                "/v1/capabilities",
                Some(WRONG_TOKEN),
                &[
                    ("x-forwarded-for", format!("203.0.113.{index}")),
                    ("x-real-ip", format!("198.51.100.{index}")),
                    ("forwarded", format!("for=192.0.2.{index}")),
                ],
            )
            .await;
        assert_eq!(reply.status, 401, "attempt {index}");
    }
    // A request claiming yet another client address is still the same peer.
    let spoofed = fixture
        .get(
            "/v1/capabilities",
            Some(WRONG_TOKEN),
            &[("x-forwarded-for", "203.0.113.250".to_owned())],
        )
        .await;
    assert_eq!(spoofed.status, 429);
    // So is one that claims nothing at all.
    let plain = fixture
        .get("/v1/capabilities", Some(WRONG_TOKEN), &[])
        .await;
    assert_eq!(plain.status, 429);
}

#[tokio::test]
async fn a_successful_authentication_resets_the_failure_record() {
    let fixture = Fixture::spawn().await;
    for _ in 0..AUTH_FAILURE_THRESHOLD - 1 {
        let reply = fixture
            .get("/v1/capabilities", Some(WRONG_TOKEN), &[])
            .await;
        assert_eq!(reply.status, 401);
    }
    let success = fixture
        .get("/v1/capabilities", Some(GATEWAY_TOKEN), &[])
        .await;
    assert_eq!(success.status, 200);

    // Without the reset these failures would complete the earlier window and
    // the last few would be refused with 429.
    for _ in 0..AUTH_FAILURE_THRESHOLD - 1 {
        let reply = fixture
            .get("/v1/capabilities", Some(WRONG_TOKEN), &[])
            .await;
        assert_eq!(reply.status, 401);
    }
    let threshold = fixture
        .get("/v1/capabilities", Some(WRONG_TOKEN), &[])
        .await;
    assert_eq!(threshold.status, 401);
    let locked_out = fixture
        .get("/v1/capabilities", Some(WRONG_TOKEN), &[])
        .await;
    assert_eq!(locked_out.status, 429);
}

#[tokio::test]
async fn a_websocket_upgrade_cannot_brute_force_the_bearer() {
    let fixture = Fixture::spawn().await;
    for _ in 0..AUTH_FAILURE_THRESHOLD {
        let head = fixture
            .ws_upgrade(&format!("Authorization: Bearer {WRONG_TOKEN}\r\n"))
            .await;
        assert!(head.starts_with("HTTP/1.1 401"), "{head}");
    }
    let head = fixture
        .ws_upgrade(&format!("Authorization: Bearer {GATEWAY_TOKEN}\r\n"))
        .await;
    assert!(head.starts_with("HTTP/1.1 429"), "{head}");
    let retry_after = head
        .to_ascii_lowercase()
        .lines()
        .find_map(|line| line.strip_prefix("retry-after:"))
        .and_then(|value| value.trim().parse::<u64>().ok());
    assert!(
        retry_after.is_some_and(|seconds| (1..=AUTH_FAILURE_COOLDOWN.as_secs()).contains(&seconds)),
        "{head}"
    );
}

#[test]
fn one_peer_locking_out_leaves_a_distinct_peer_unaffected() {
    let tracker = AuthFailureTracker::new();
    let first = peer([192, 0, 2, 1]);
    let second = peer([192, 0, 2, 2]);
    let now = Instant::now();
    for _ in 0..AUTH_FAILURE_THRESHOLD {
        assert_eq!(fail(&tracker, first, now), AuthAdmission::Unauthorized);
    }
    assert_eq!(succeed(&tracker, first, now), locked());
    assert_eq!(succeed(&tracker, second, now), AuthAdmission::Authenticated);
    for _ in 0..AUTH_FAILURE_THRESHOLD {
        assert_eq!(fail(&tracker, second, now), AuthAdmission::Unauthorized);
    }
    assert_eq!(succeed(&tracker, second, now), locked());
    assert_eq!(tracker.tracked_peers(), 2);
}

#[test]
fn the_cooldown_bounds_the_lockout_and_the_peer_then_starts_over() {
    let tracker = AuthFailureTracker::new();
    let peer = peer([192, 0, 2, 1]);
    let start = Instant::now();
    for _ in 0..AUTH_FAILURE_THRESHOLD {
        assert_eq!(fail(&tracker, peer, start), AuthAdmission::Unauthorized);
    }
    assert_eq!(
        succeed(&tracker, peer, start + AUTH_FAILURE_COOLDOWN / 2),
        AuthAdmission::LockedOut {
            retry_after: AUTH_FAILURE_COOLDOWN / 2
        }
    );
    let lifted = start + AUTH_FAILURE_COOLDOWN;
    for _ in 0..AUTH_FAILURE_THRESHOLD {
        assert_eq!(fail(&tracker, peer, lifted), AuthAdmission::Unauthorized);
    }
    assert_eq!(fail(&tracker, peer, lifted), locked());
}

#[test]
fn failures_older_than_the_window_stop_counting() {
    let tracker = AuthFailureTracker::new();
    let peer = peer([192, 0, 2, 1]);
    let start = Instant::now();
    for _ in 0..AUTH_FAILURE_THRESHOLD - 1 {
        assert_eq!(fail(&tracker, peer, start), AuthAdmission::Unauthorized);
    }
    let later = start + AUTH_FAILURE_WINDOW;
    for _ in 0..AUTH_FAILURE_THRESHOLD - 1 {
        assert_eq!(fail(&tracker, peer, later), AuthAdmission::Unauthorized);
    }
    assert_eq!(fail(&tracker, peer, later), AuthAdmission::Unauthorized);
    assert_eq!(succeed(&tracker, peer, later), locked());
}

#[test]
fn requests_without_a_peer_share_one_bounded_bucket() {
    assert_eq!(AuthPeer::from_socket_addr(None), AuthPeer::Unknown);
    let tracker = AuthFailureTracker::new();
    let now = Instant::now();
    for _ in 0..AUTH_FAILURE_THRESHOLD {
        assert_eq!(
            fail(&tracker, AuthPeer::Unknown, now),
            AuthAdmission::Unauthorized
        );
    }
    assert_eq!(succeed(&tracker, AuthPeer::Unknown, now), locked());
    assert_eq!(tracker.tracked_peers(), 1);
    assert_eq!(
        succeed(&tracker, peer([192, 0, 2, 1]), now),
        AuthAdmission::Authenticated
    );
}

#[test]
fn the_peer_key_ignores_the_port_and_folds_ipv4_mapped_addresses() {
    let mapped = SocketAddr::new(
        IpAddr::V6("::ffff:192.0.2.1".parse::<Ipv6Addr>().unwrap()),
        41414,
    );
    let plain = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 1)), 41415);
    assert_eq!(
        AuthPeer::from_socket_addr(Some(mapped)),
        AuthPeer::from_socket_addr(Some(plain))
    );

    let tracker = AuthFailureTracker::new();
    let now = Instant::now();
    for _ in 0..AUTH_FAILURE_THRESHOLD {
        assert_eq!(
            fail(&tracker, AuthPeer::from_socket_addr(Some(mapped)), now),
            AuthAdmission::Unauthorized
        );
    }
    assert_eq!(
        succeed(&tracker, AuthPeer::from_socket_addr(Some(plain)), now),
        locked()
    );
}

#[test]
fn a_full_table_evicts_lapsed_records_before_tracking_a_new_peer() {
    let tracker = AuthFailureTracker::new();
    let start = Instant::now();
    for index in 0..AUTH_FAILURE_MAX_PEERS {
        assert_eq!(
            fail(&tracker, doc_peer(index), start),
            AuthAdmission::Unauthorized
        );
    }
    assert_eq!(tracker.tracked_peers(), AUTH_FAILURE_MAX_PEERS);

    let much_later = start + AUTH_FAILURE_WINDOW + AUTH_FAILURE_COOLDOWN;
    let newcomer = doc_peer(AUTH_FAILURE_MAX_PEERS);
    assert_eq!(
        fail(&tracker, newcomer, much_later),
        AuthAdmission::Unauthorized
    );
    assert_eq!(tracker.tracked_peers(), 1);
}

#[test]
fn a_full_table_evicts_the_least_recently_active_peer_and_stays_bounded() {
    let tracker = AuthFailureTracker::new();
    let start = Instant::now();
    let least_recent = doc_peer(0);
    let active = doc_peer(1);
    let newcomer = doc_peer(AUTH_FAILURE_MAX_PEERS);
    assert_eq!(
        fail(&tracker, least_recent, start),
        AuthAdmission::Unauthorized
    );
    let busy = start + Duration::from_secs(1);
    for index in 2..AUTH_FAILURE_MAX_PEERS {
        assert_eq!(
            fail(&tracker, doc_peer(index), busy),
            AuthAdmission::Unauthorized
        );
    }
    let active_busy = busy + Duration::from_millis(500);
    for _ in 0..3 {
        assert_eq!(
            fail(&tracker, active, active_busy),
            AuthAdmission::Unauthorized
        );
    }
    assert_eq!(tracker.tracked_peers(), AUTH_FAILURE_MAX_PEERS);

    let full = busy + Duration::from_secs(1);
    assert_eq!(fail(&tracker, newcomer, full), AuthAdmission::Unauthorized);
    assert_eq!(tracker.tracked_peers(), AUTH_FAILURE_MAX_PEERS);

    // The evicted peer needs a whole new threshold before it is locked out.
    for _ in 0..AUTH_FAILURE_THRESHOLD {
        assert_eq!(
            fail(&tracker, least_recent, full),
            AuthAdmission::Unauthorized
        );
    }
    assert_eq!(succeed(&tracker, least_recent, full), locked());

    // The peer that stayed keeps its three failures and locks out after seven more.
    for _ in 0..AUTH_FAILURE_THRESHOLD - 3 {
        assert_eq!(fail(&tracker, active, full), AuthAdmission::Unauthorized);
    }
    assert_eq!(succeed(&tracker, active, full), locked());

    // Peers keep arriving: the table never grows past its bound.
    let crowd = full + Duration::from_secs(1);
    for index in AUTH_FAILURE_MAX_PEERS + 1..AUTH_FAILURE_MAX_PEERS * 3 {
        assert_eq!(
            fail(&tracker, doc_peer(index), crowd),
            AuthAdmission::Unauthorized
        );
        assert!(tracker.tracked_peers() <= AUTH_FAILURE_MAX_PEERS);
    }
    assert_eq!(tracker.tracked_peers(), AUTH_FAILURE_MAX_PEERS);
}

#[test]
fn a_full_table_never_evicts_a_running_lockout() {
    let tracker = AuthFailureTracker::new();
    let start = Instant::now();
    let locked_peer = doc_peer(0);
    for _ in 0..AUTH_FAILURE_THRESHOLD {
        assert_eq!(
            fail(&tracker, locked_peer, start),
            AuthAdmission::Unauthorized
        );
    }
    assert_eq!(succeed(&tracker, locked_peer, start), locked());

    // Every newer peer is more recently active than `locked_peer`, so an
    // eviction that ignored lockouts would pick `locked_peer` as soon as
    // the table fills, and again for every peer after that.
    let later = start + Duration::from_secs(1);
    let retry_after = AUTH_FAILURE_COOLDOWN.saturating_sub(Duration::from_secs(1));
    for index in 1..=AUTH_FAILURE_MAX_PEERS + 10 {
        assert_eq!(
            fail(&tracker, doc_peer(index), later),
            AuthAdmission::Unauthorized
        );
        assert!(tracker.tracked_peers() <= AUTH_FAILURE_MAX_PEERS);
        assert_eq!(
            succeed(&tracker, locked_peer, later),
            AuthAdmission::LockedOut { retry_after }
        );
    }
    assert_eq!(tracker.tracked_peers(), AUTH_FAILURE_MAX_PEERS);
}

#[test]
fn a_table_of_running_lockouts_tracks_no_newcomer_and_stays_capped() {
    let tracker = AuthFailureTracker::new();
    let start = Instant::now();
    for index in 0..AUTH_FAILURE_MAX_PEERS {
        for _ in 0..AUTH_FAILURE_THRESHOLD {
            assert_eq!(
                fail(&tracker, doc_peer(index), start),
                AuthAdmission::Unauthorized
            );
        }
        assert_eq!(succeed(&tracker, doc_peer(index), start), locked());
    }
    assert_eq!(tracker.tracked_peers(), AUTH_FAILURE_MAX_PEERS);

    // No record may be evicted, so the newcomer's failures are not tracked
    // and it never locks out. Each of its attempts is still refused.
    let newcomer = doc_peer(AUTH_FAILURE_MAX_PEERS);
    for _ in 0..AUTH_FAILURE_THRESHOLD * 2 {
        assert_eq!(fail(&tracker, newcomer, start), AuthAdmission::Unauthorized);
        assert_eq!(tracker.tracked_peers(), AUTH_FAILURE_MAX_PEERS);
    }
    for index in 0..AUTH_FAILURE_MAX_PEERS {
        assert_eq!(succeed(&tracker, doc_peer(index), start), locked());
    }

    // The lapsed lockouts are pruned and the newcomer is tracked from then on.
    let later = start + AUTH_FAILURE_COOLDOWN;
    assert_eq!(fail(&tracker, newcomer, later), AuthAdmission::Unauthorized);
    assert_eq!(tracker.tracked_peers(), 1);
}

#[tokio::test]
async fn each_request_counts_as_one_attempt_on_every_protected_route() {
    let fixture = Fixture::spawn().await;
    // The global guard checks `/api/*` and `/v1/*`, and the dashboard routes
    // and the chat-completion routes each check again in their own layer. A
    // request that fails both is still a single attempt.
    let routes = ["/api/sessions", "/v1/models", "/v1/capabilities"];
    for (attempt, route) in routes
        .iter()
        .cycle()
        .take(AUTH_FAILURE_THRESHOLD - 1)
        .enumerate()
    {
        let reply = fixture.get(route, Some(WRONG_TOKEN), &[]).await;
        assert_eq!(reply.status, 401, "attempt {} on {route}", attempt + 1);
        assert_eq!(
            reply.retry_after,
            None,
            "attempt {} on {route}",
            attempt + 1
        );
    }

    // Ten refused requests are ten failures: the attempt that reaches the
    // threshold is still an ordinary refusal, on a route not tried before.
    let threshold = fixture.get("/api/config", Some(WRONG_TOKEN), &[]).await;
    assert_eq!(threshold.status, 401);

    // The lockout then holds on every protected route.
    for route in routes {
        let reply = fixture.get(route, Some(WRONG_TOKEN), &[]).await;
        assert_eq!(reply.status, 429, "{route}");
    }
}

#[tokio::test]
async fn a_request_that_passes_both_layers_discards_the_record() {
    let fixture = Fixture::spawn().await;
    let routes = ["/api/sessions", "/v1/models", "/v1/capabilities"];
    for (attempt, route) in routes
        .iter()
        .cycle()
        .take(AUTH_FAILURE_THRESHOLD - 1)
        .enumerate()
    {
        let reply = fixture.get(route, Some(WRONG_TOKEN), &[]).await;
        assert_eq!(reply.status, 401, "attempt {} on {route}", attempt + 1);
    }

    // Passing the global guard and then the route-local middleware is one
    // attempt that authenticates, and it discards the record. Without the
    // discard the failures on the later routes would complete the lockout.
    for route in routes {
        let reply = fixture.get(route, Some(GATEWAY_TOKEN), &[]).await;
        assert_eq!(reply.status, 200, "{route}");
        let wrong = fixture.get(route, Some(WRONG_TOKEN), &[]).await;
        assert_eq!(wrong.status, 401, "{route} after the reset");
    }
}
