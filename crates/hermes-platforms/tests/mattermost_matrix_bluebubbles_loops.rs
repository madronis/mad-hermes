//! Deterministic loopback regressions for native platform loops.

#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::type_complexity,
    clippy::unwrap_used
)]

use std::collections::HashMap;
use std::future;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::routing::{get, post, put};
use axum::{Json, Router};
use hermes_core::{HermesError, HermesResult};
use hermes_platforms::InboundMessage;
use hermes_platforms::bluebubbles::{
    BLUEBUBBLES_MAX_INBOUND_BODY_BYTES, BlueBubblesAdapter, BlueBubblesConfig,
    BlueBubblesNativeConfig, BlueBubblesNativeLoop,
};
use hermes_platforms::email::{
    EmailAdapter, EmailConfig, EmailNativeConfig, EmailNativeLoop, EmailOutboundReply,
};
use hermes_platforms::matrix::{
    MATRIX_MAX_SYNC_BODY_BYTES, MatrixAdapter, MatrixConfig, MatrixNativeConfig, MatrixNativeLoop,
};
use hermes_platforms::mattermost::{
    MATTERMOST_MAX_INBOUND_BODY_BYTES, MattermostAdapter, MattermostConfig, MattermostNativeConfig,
    MattermostNativeLoop,
};
use serde_json::{Value, json};
use time::OffsetDateTime;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;

const MATTERMOST_CHANNEL: &str = "channel1";
const MATRIX_ROOM: &str = "!room:example.org";
const MATRIX_BOT: &str = "@bot:example.org";
const MATRIX_ALLOWED: &str = "@alice:example.org";
const BLUEBUBBLES_CHAT: &str = "iMessage;-;+15551230001";
const BLUEBUBBLES_HANDLE: &str = "+15551230001";
const EMAIL_MAILBOX: &str = "bridge@example.org";
const EMAIL_ALLOWED: &str = "alice@example.org";

async fn spawn_app(app: Router) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("loopback fixture bind");
    let address = listener.local_addr().expect("loopback fixture address");
    tokio::spawn(async move {
        axum::serve(listener, app)
            .await
            .expect("loopback fixture serve");
    });
    address
}

async fn join_loop(task: JoinHandle<HermesResult<()>>) -> HermesResult<()> {
    tokio::time::timeout(Duration::from_secs(5), task)
        .await
        .expect("native loop timeout")
        .expect("native loop task")
}

async fn stop_loop(
    task: JoinHandle<HermesResult<()>>,
    shutdown: watch::Sender<bool>,
) -> HermesResult<()> {
    shutdown.send(true).expect("shutdown receiver exists");
    join_loop(task).await
}

fn mattermost_native(address: SocketAddr) -> MattermostNativeLoop {
    let adapter = MattermostAdapter::new(
        MattermostConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            "mattermost-token-placeholder",
            true,
        )
        .expect("mattermost config"),
    )
    .expect("mattermost adapter");
    let config = MattermostNativeConfig::new(
        vec![MATTERMOST_CHANNEL.to_owned()],
        "botuser",
        vec!["alice".to_owned()],
    )
    .expect("mattermost native config")
    .with_poll_interval(Duration::from_millis(1))
    .expect("mattermost poll interval");
    let native = MattermostNativeLoop::new(adapter, config);
    native.set_cursor(0).expect("mattermost replay cursor");
    native
}

fn matrix_native(address: SocketAddr) -> MatrixNativeLoop {
    let adapter = MatrixAdapter::new(
        MatrixConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            "matrix-token-placeholder",
            true,
        )
        .expect("matrix config"),
    )
    .expect("matrix adapter");
    let config = MatrixNativeConfig::new(
        vec![MATRIX_ROOM.to_owned()],
        MATRIX_BOT,
        vec![MATRIX_ALLOWED.to_owned()],
    )
    .expect("matrix native config")
    .with_sync_timeout(Duration::from_millis(50))
    .expect("matrix sync timeout")
    .with_retry_interval(Duration::from_millis(1))
    .expect("matrix retry interval");
    let native = MatrixNativeLoop::new(adapter, config);
    native
        .set_next_batch(Some("s0".to_owned()))
        .expect("matrix incremental cursor");
    native
}

fn bluebubbles_native(address: SocketAddr) -> BlueBubblesNativeLoop {
    let adapter = BlueBubblesAdapter::new(
        BlueBubblesConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            "bluebubbles-password-placeholder",
            true,
        )
        .expect("bluebubbles config"),
        "bluebubbles-pairing-placeholder",
    )
    .expect("bluebubbles adapter");
    let config = BlueBubblesNativeConfig::new(
        vec![BLUEBUBBLES_CHAT.to_owned()],
        vec![BLUEBUBBLES_HANDLE.to_owned()],
    )
    .expect("bluebubbles native config")
    .with_poll_interval(Duration::from_millis(1))
    .expect("bluebubbles poll interval");
    let native = BlueBubblesNativeLoop::new(adapter, config);
    native.set_cursor(0).expect("bluebubbles replay cursor");
    native
}

fn email_adapter(address: SocketAddr) -> EmailAdapter {
    EmailAdapter::new(
        EmailConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            EMAIL_MAILBOX,
            "email-key-placeholder",
            "email-webhook-placeholder",
            true,
        )
        .expect("email config"),
        "email-pairing-placeholder",
    )
    .expect("email adapter")
}

fn email_native(address: SocketAddr) -> EmailNativeLoop {
    let config = EmailNativeConfig::new(vec![EMAIL_ALLOWED.to_owned()])
        .expect("email native config")
        .with_poll_interval(Duration::from_millis(1))
        .expect("email poll interval");
    let native = EmailNativeLoop::new(email_adapter(address), config);
    native.set_cursor(0).expect("email replay cursor");
    native
}

#[derive(Clone)]
struct MattermostState {
    calls: Arc<AtomicUsize>,
    second_poll: mpsc::UnboundedSender<()>,
    replies: Arc<Mutex<Vec<Value>>>,
    queries: Arc<Mutex<Vec<HashMap<String, String>>>>,
    future_timestamp: i64,
}

async fn mattermost_poll(
    State(state): State<MattermostState>,
    Path(channel): Path<String>,
    Query(query): Query<HashMap<String, String>>,
) -> (StatusCode, Json<Value>) {
    state
        .queries
        .lock()
        .expect("mattermost queries")
        .push(query);
    if state.calls.fetch_add(1, Ordering::SeqCst) > 0 {
        let _ = state.second_poll.send(());
        return (StatusCode::OK, Json(json!({ "order": [], "posts": {} })));
    }
    let valid_timestamp = 1_700_000_000_123_i64;
    let posts = json!({
        "valid": {
            "id": "valid",
            "channel_id": channel,
            "user_id": "alice",
            "message": "accepted",
            "create_at": valid_timestamp,
            "delete_at": 0
        },
        "old": {
            "id": "old",
            "channel_id": MATTERMOST_CHANNEL,
            "user_id": "alice",
            "message": "already processed",
            "create_at": 1_700_000_000_000_i64,
            "delete_at": 0
        },
        "missing": {
            "id": "missing",
            "channel_id": MATTERMOST_CHANNEL,
            "user_id": "alice",
            "message": "missing timestamp"
        },
        "negative": {
            "id": "negative",
            "channel_id": MATTERMOST_CHANNEL,
            "user_id": "alice",
            "message": "negative timestamp",
            "create_at": -1
        },
        "string": {
            "id": "string",
            "channel_id": MATTERMOST_CHANNEL,
            "user_id": "alice",
            "message": "string timestamp",
            "create_at": "1700000000999"
        },
        "wrong_delete": {
            "id": "wrongdelete",
            "channel_id": MATTERMOST_CHANNEL,
            "user_id": "alice",
            "message": "wrong delete type",
            "create_at": 1_700_000_000_323_i64,
            "delete_at": "0"
        },
        "future": {
            "id": "future",
            "channel_id": MATTERMOST_CHANNEL,
            "user_id": "alice",
            "message": "future timestamp",
            "create_at": state.future_timestamp
        }
    });
    (
        StatusCode::OK,
        Json(json!({
            "order": ["future", "wrong_delete", "valid", "old", "string", "negative", "missing"],
            "posts": posts
        })),
    )
}

async fn mattermost_reply(
    State(state): State<MattermostState>,
    body: Bytes,
) -> (StatusCode, Json<Value>) {
    state
        .replies
        .lock()
        .expect("mattermost replies")
        .push(serde_json::from_slice(&body).unwrap_or(Value::Null));
    (StatusCode::CREATED, Json(json!({ "id": "reply" })))
}

#[tokio::test]
async fn mattermost_rejects_malformed_and_future_cursor_values() {
    let (poll_tx, mut poll_rx) = mpsc::unbounded_channel();
    let state = MattermostState {
        calls: Arc::new(AtomicUsize::new(0)),
        second_poll: poll_tx,
        replies: Arc::new(Mutex::new(Vec::new())),
        queries: Arc::new(Mutex::new(Vec::new())),
        future_timestamp: OffsetDateTime::now_utc()
            .unix_timestamp()
            .saturating_add(86_400)
            .saturating_mul(1_000),
    };
    let app = Router::new()
        .route("/api/v4/channels/{channel_id}/posts", get(mattermost_poll))
        .route("/api/v4/posts", post(mattermost_reply))
        .with_state(state.clone());
    let native = mattermost_native(spawn_app(app).await);
    native
        .set_cursor(1_700_000_000_000)
        .expect("mattermost millisecond cursor");
    let native_for_assert = native.clone();
    let (message_tx, mut message_rx) = mpsc::unbounded_channel();
    let handler = move |message: InboundMessage| {
        let message_tx = message_tx.clone();
        async move {
            let _ = message_tx.send(message);
            Ok::<Option<String>, HermesError>(Some("reply".to_owned()))
        }
    };
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let task = tokio::spawn(async move { native.run(shutdown_rx, handler).await });

    let message = tokio::time::timeout(Duration::from_secs(5), message_rx.recv())
        .await
        .expect("mattermost message timeout")
        .expect("mattermost message");
    assert_eq!(message.text, "accepted");
    tokio::time::timeout(Duration::from_secs(5), poll_rx.recv())
        .await
        .expect("mattermost second poll timeout")
        .expect("mattermost second poll");
    let result = stop_loop(task, shutdown_tx).await;
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(native_for_assert.cursor(), 1_700_000_000_123);
    assert_eq!(state.replies.lock().expect("mattermost replies").len(), 1);
    let queries = state.queries.lock().expect("mattermost queries");
    assert!(queries.len() >= 2);
    for query in queries.iter() {
        assert_eq!(query.get("page").map(String::as_str), Some("0"));
        assert_eq!(query.get("per_page").map(String::as_str), Some("8"));
        assert_eq!(query.get("since"), None);
    }
    assert!(matches!(
        message_rx.try_recv(),
        Err(mpsc::error::TryRecvError::Empty | mpsc::error::TryRecvError::Disconnected)
    ));
}

#[derive(Clone)]
struct AdaptiveMattermostState {
    successful_pages: Arc<AtomicUsize>,
    completed: mpsc::UnboundedSender<()>,
    per_pages: Arc<Mutex<Vec<usize>>>,
}

async fn adaptive_mattermost_poll(
    State(state): State<AdaptiveMattermostState>,
    Path(channel): Path<String>,
    Query(query): Query<HashMap<String, String>>,
) -> (StatusCode, Json<Value>) {
    let per_page = query
        .get("per_page")
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(0);
    state
        .per_pages
        .lock()
        .expect("adaptive mattermost page sizes")
        .push(per_page);
    if per_page > 4 {
        return (
            StatusCode::OK,
            Json(json!({
                "padding": "x".repeat(MATTERMOST_MAX_INBOUND_BODY_BYTES + 1)
            })),
        );
    }
    if state.successful_pages.fetch_add(1, Ordering::SeqCst) > 0 {
        let _ = state.completed.send(());
        return (StatusCode::OK, Json(json!({ "order": [], "posts": {} })));
    }
    (
        StatusCode::OK,
        Json(json!({
            "order": ["adaptive"],
            "posts": {
                "adaptive": {
                    "id": "adaptive",
                    "channel_id": channel,
                    "user_id": "alice",
                    "message": "recovered",
                    "create_at": 1_700_000_000_000_i64,
                    "delete_at": 0
                }
            }
        })),
    )
}

#[tokio::test]
async fn mattermost_oversized_page_halves_per_page_and_recovers() {
    let (completed_tx, mut completed_rx) = mpsc::unbounded_channel();
    let state = AdaptiveMattermostState {
        successful_pages: Arc::new(AtomicUsize::new(0)),
        completed: completed_tx,
        per_pages: Arc::new(Mutex::new(Vec::new())),
    };
    let app = Router::new()
        .route(
            "/api/v4/channels/{channel_id}/posts",
            get(adaptive_mattermost_poll),
        )
        .with_state(state.clone());
    let native = mattermost_native(spawn_app(app).await);
    let (message_tx, mut message_rx) = mpsc::unbounded_channel();
    let handler = move |message: InboundMessage| {
        let message_tx = message_tx.clone();
        async move {
            let _ = message_tx.send(message);
            Ok::<Option<String>, HermesError>(None)
        }
    };
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let task = tokio::spawn(async move { native.run(shutdown_rx, handler).await });
    let message = tokio::time::timeout(Duration::from_secs(5), message_rx.recv())
        .await
        .expect("adaptive mattermost message timeout")
        .expect("adaptive mattermost message");
    assert_eq!(message.text, "recovered");
    tokio::time::timeout(Duration::from_secs(5), completed_rx.recv())
        .await
        .expect("adaptive mattermost completion timeout")
        .expect("adaptive mattermost completion");
    let result = stop_loop(task, shutdown_tx).await;
    assert!(result.is_ok(), "{result:?}");
    let per_pages = state
        .per_pages
        .lock()
        .expect("adaptive mattermost page sizes");
    assert!(per_pages.len() >= 4);
    assert_eq!(&per_pages[..4], &[8, 4, 8, 4]);
}

#[derive(Clone)]
struct MatrixState {
    calls: Arc<AtomicUsize>,
    second_sync: mpsc::UnboundedSender<()>,
    replies: Arc<AtomicUsize>,
}

async fn matrix_admission_sync(State(state): State<MatrixState>) -> (StatusCode, Json<Value>) {
    if state.calls.fetch_add(1, Ordering::SeqCst) > 0 {
        let _ = state.second_sync.send(());
        return (
            StatusCode::OK,
            Json(json!({ "next_batch": "s1", "rooms": { "join": {} } })),
        );
    }
    (
        StatusCode::OK,
        Json(json!({
            "next_batch": "s1",
            "rooms": {
                "join": {
                    (MATRIX_ROOM): {
                        "timeline": {
                            "limited": false,
                            "events": [
                                {
                                    "type": "m.room.message",
                                    "event_id": "$denied:example.org",
                                    "sender": "@mallory:example.org",
                                    "origin_server_ts": 1_700_000_000_000_i64,
                                    "content": { "msgtype": "m.text", "body": "denied" }
                                },
                                {
                                    "type": "m.room.message",
                                    "event_id": "$allowed:example.org",
                                    "sender": MATRIX_ALLOWED,
                                    "origin_server_ts": 1_700_000_000_001_i64,
                                    "content": { "msgtype": "m.text", "body": "accepted" }
                                }
                            ]
                        }
                    }
                }
            }
        })),
    )
}

async fn matrix_reply(State(state): State<MatrixState>) -> (StatusCode, Json<Value>) {
    state.replies.fetch_add(1, Ordering::SeqCst);
    (
        StatusCode::OK,
        Json(json!({ "event_id": "$reply:example.org" })),
    )
}

#[tokio::test]
async fn matrix_admits_only_allowlisted_senders() {
    let (sync_tx, mut sync_rx) = mpsc::unbounded_channel();
    let state = MatrixState {
        calls: Arc::new(AtomicUsize::new(0)),
        second_sync: sync_tx,
        replies: Arc::new(AtomicUsize::new(0)),
    };
    let app = Router::new()
        .route("/_matrix/client/v3/sync", get(matrix_admission_sync))
        .route(
            "/_matrix/client/v3/rooms/{room_id}/send/m.room.message/{txn_id}",
            put(matrix_reply),
        )
        .with_state(state.clone());
    let native = matrix_native(spawn_app(app).await);
    let native_for_assert = native.clone();
    let (message_tx, mut message_rx) = mpsc::unbounded_channel();
    let handler = move |message: InboundMessage| {
        let message_tx = message_tx.clone();
        async move {
            let _ = message_tx.send(message);
            Ok::<Option<String>, HermesError>(Some("reply".to_owned()))
        }
    };
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let task = tokio::spawn(async move { native.run(shutdown_rx, handler).await });

    let message = tokio::time::timeout(Duration::from_secs(5), message_rx.recv())
        .await
        .expect("matrix message timeout")
        .expect("matrix message");
    assert_eq!(message.sender_id, MATRIX_ALLOWED);
    tokio::time::timeout(Duration::from_secs(5), sync_rx.recv())
        .await
        .expect("matrix second sync timeout")
        .expect("matrix second sync");
    let result = stop_loop(task, shutdown_tx).await;
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(native_for_assert.next_batch().as_deref(), Some("s1"));
    assert_eq!(state.replies.load(Ordering::SeqCst), 1);
    assert!(matches!(
        message_rx.try_recv(),
        Err(mpsc::error::TryRecvError::Empty | mpsc::error::TryRecvError::Disconnected)
    ));
}

#[derive(Clone)]
struct InitialMatrixState {
    calls: Arc<AtomicUsize>,
    second_sync: mpsc::UnboundedSender<()>,
}

async fn matrix_initial_limited_sync(
    State(state): State<InitialMatrixState>,
) -> (StatusCode, Json<Value>) {
    if state.calls.fetch_add(1, Ordering::SeqCst) > 0 {
        let _ = state.second_sync.send(());
        return (
            StatusCode::OK,
            Json(json!({ "next_batch": "initial", "rooms": { "join": {} } })),
        );
    }
    (
        StatusCode::OK,
        Json(json!({
            "next_batch": "initial",
            "rooms": {
                "join": {
                    (MATRIX_ROOM): {
                        "timeline": {
                            "limited": true,
                            "prev_batch": "historical",
                            "events": [{
                                "type": "m.room.message",
                                "event_id": "$historical:example.org",
                                "sender": MATRIX_ALLOWED,
                                "origin_server_ts": 1_700_000_000_000_i64,
                                "content": { "msgtype": "m.text", "body": "historical" }
                            }]
                        }
                    }
                }
            }
        })),
    )
}

#[tokio::test]
async fn matrix_initial_limited_sync_only_establishes_cursor() {
    let (sync_tx, mut sync_rx) = mpsc::unbounded_channel();
    let state = InitialMatrixState {
        calls: Arc::new(AtomicUsize::new(0)),
        second_sync: sync_tx,
    };
    let app = Router::new()
        .route("/_matrix/client/v3/sync", get(matrix_initial_limited_sync))
        .with_state(state);
    let native = matrix_native(spawn_app(app).await);
    native
        .set_next_batch(None)
        .expect("matrix cold-start cursor");
    let native_for_assert = native.clone();
    let (message_tx, mut message_rx) = mpsc::unbounded_channel();
    let handler = move |message: InboundMessage| {
        let message_tx = message_tx.clone();
        async move {
            let _ = message_tx.send(message);
            Ok::<Option<String>, HermesError>(None)
        }
    };
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let task = tokio::spawn(async move { native.run(shutdown_rx, handler).await });
    tokio::time::timeout(Duration::from_secs(5), sync_rx.recv())
        .await
        .expect("matrix second sync timeout")
        .expect("matrix second sync");
    let result = stop_loop(task, shutdown_tx).await;
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(native_for_assert.next_batch().as_deref(), Some("initial"));
    assert!(matches!(
        message_rx.try_recv(),
        Err(mpsc::error::TryRecvError::Empty | mpsc::error::TryRecvError::Disconnected)
    ));
}

#[derive(Clone)]
struct BackfillMatrixState {
    sync_calls: Arc<AtomicUsize>,
    backfill_calls: Arc<AtomicUsize>,
    backfill_queries: Arc<Mutex<Vec<HashMap<String, String>>>>,
    second_sync: mpsc::UnboundedSender<()>,
}

async fn matrix_incremental_limited_sync(
    State(state): State<BackfillMatrixState>,
) -> (StatusCode, Json<Value>) {
    if state.sync_calls.fetch_add(1, Ordering::SeqCst) > 0 {
        let _ = state.second_sync.send(());
        return (
            StatusCode::OK,
            Json(json!({ "next_batch": "s1", "rooms": { "join": {} } })),
        );
    }
    (
        StatusCode::OK,
        Json(json!({
            "next_batch": "s1",
            "rooms": {
                "join": {
                    (MATRIX_ROOM): {
                        "timeline": {
                            "limited": true,
                            "prev_batch": "p0",
                            "events": [{
                                "type": "m.room.message",
                                "event_id": "$current:example.org",
                                "sender": MATRIX_ALLOWED,
                                "origin_server_ts": 1_700_000_001_000_i64,
                                "content": { "msgtype": "m.text", "body": "current" }
                            }]
                        }
                    }
                }
            }
        })),
    )
}

async fn matrix_backfill_page(
    State(state): State<BackfillMatrixState>,
    Query(query): Query<HashMap<String, String>>,
) -> (StatusCode, Json<Value>) {
    state
        .backfill_queries
        .lock()
        .expect("matrix backfill queries")
        .push(query.clone());
    let page = state.backfill_calls.fetch_add(1, Ordering::SeqCst) + 1;
    (
        StatusCode::OK,
        Json(json!({
            "chunk": [{
                "type": "m.room.message",
                "event_id": format!("$backfill{page}:example.org"),
                "sender": MATRIX_ALLOWED,
                "origin_server_ts": 1_700_000_000_000_i64 + i64::try_from(page).unwrap_or(0),
                "content": { "msgtype": "m.text", "body": format!("backfill-{page}") }
            }],
            "end": query.get("to").cloned().unwrap_or_default()
        })),
    )
}

#[tokio::test]
async fn matrix_incremental_limited_sync_uses_bounded_backfill_and_advances() {
    let (sync_tx, mut sync_rx) = mpsc::unbounded_channel();
    let state = BackfillMatrixState {
        sync_calls: Arc::new(AtomicUsize::new(0)),
        backfill_calls: Arc::new(AtomicUsize::new(0)),
        backfill_queries: Arc::new(Mutex::new(Vec::new())),
        second_sync: sync_tx,
    };
    let app = Router::new()
        .route(
            "/_matrix/client/v3/sync",
            get(matrix_incremental_limited_sync),
        )
        .route(
            "/_matrix/client/v3/rooms/{room_id}/messages",
            get(matrix_backfill_page),
        )
        .with_state(state.clone());
    let native = matrix_native(spawn_app(app).await);
    let native_for_assert = native.clone();
    let (message_tx, mut message_rx) = mpsc::unbounded_channel();
    let handler = move |message: InboundMessage| {
        let message_tx = message_tx.clone();
        async move {
            let _ = message_tx.send(message.text);
            Ok::<Option<String>, HermesError>(None)
        }
    };
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let task = tokio::spawn(async move { native.run(shutdown_rx, handler).await });
    tokio::time::timeout(Duration::from_secs(5), sync_rx.recv())
        .await
        .expect("matrix post-backfill sync timeout")
        .expect("matrix post-backfill sync");
    let result = stop_loop(task, shutdown_tx).await;
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(state.backfill_calls.load(Ordering::SeqCst), 1);
    let backfill_queries = state
        .backfill_queries
        .lock()
        .expect("matrix backfill queries");
    assert_eq!(backfill_queries.len(), 1);
    assert_eq!(
        backfill_queries[0].get("from").map(String::as_str),
        Some("p0")
    );
    assert_eq!(
        backfill_queries[0].get("to").map(String::as_str),
        Some("s0")
    );
    assert_eq!(native_for_assert.next_batch().as_deref(), Some("s1"));
    let mut texts = Vec::new();
    while let Ok(text) = message_rx.try_recv() {
        texts.push(text);
    }
    assert_eq!(texts, vec!["backfill-1", "current"]);
}

#[derive(Clone)]
struct AdaptiveMatrixState {
    successful_syncs: Arc<AtomicUsize>,
    completed: mpsc::UnboundedSender<()>,
    sync_limits: Arc<Mutex<Vec<usize>>>,
    backfill_limits: Arc<Mutex<Vec<usize>>>,
}

fn matrix_query_timeline_limit(query: &HashMap<String, String>) -> usize {
    query
        .get("filter")
        .and_then(|filter| serde_json::from_str::<Value>(filter).ok())
        .and_then(|filter| {
            filter
                .pointer("/room/timeline/limit")
                .and_then(Value::as_u64)
        })
        .and_then(|limit| usize::try_from(limit).ok())
        .unwrap_or(0)
}

async fn adaptive_matrix_sync(
    State(state): State<AdaptiveMatrixState>,
    Query(query): Query<HashMap<String, String>>,
) -> (StatusCode, Json<Value>) {
    let limit = matrix_query_timeline_limit(&query);
    state
        .sync_limits
        .lock()
        .expect("adaptive matrix sync limits")
        .push(limit);
    if limit > 4 {
        return (
            StatusCode::OK,
            Json(json!({
                "padding": "x".repeat(MATRIX_MAX_SYNC_BODY_BYTES + 1)
            })),
        );
    }
    if state.successful_syncs.fetch_add(1, Ordering::SeqCst) > 0 {
        let _ = state.completed.send(());
        return (
            StatusCode::OK,
            Json(json!({ "next_batch": "s1", "rooms": { "join": {} } })),
        );
    }
    (
        StatusCode::OK,
        Json(json!({
            "next_batch": "s1",
            "rooms": {
                "join": {
                    (MATRIX_ROOM): {
                        "timeline": {
                            "limited": true,
                            "prev_batch": "adaptive-backfill",
                            "events": [{
                                "type": "m.room.message",
                                "event_id": "$adaptive-current:example.org",
                                "sender": MATRIX_ALLOWED,
                                "origin_server_ts": 1_700_000_001_000_i64,
                                "content": { "msgtype": "m.text", "body": "current" }
                            }]
                        }
                    }
                }
            }
        })),
    )
}

async fn adaptive_matrix_backfill(
    State(state): State<AdaptiveMatrixState>,
    Query(query): Query<HashMap<String, String>>,
) -> (StatusCode, Json<Value>) {
    let limit = query
        .get("limit")
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(0);
    state
        .backfill_limits
        .lock()
        .expect("adaptive matrix backfill limits")
        .push(limit);
    if limit > 4 {
        return (
            StatusCode::OK,
            Json(json!({
                "padding": "x".repeat(MATRIX_MAX_SYNC_BODY_BYTES + 1)
            })),
        );
    }
    (
        StatusCode::OK,
        Json(json!({
            "chunk": [{
                "type": "m.room.message",
                "event_id": "$adaptive-backfill:example.org",
                "sender": MATRIX_ALLOWED,
                "origin_server_ts": 1_700_000_000_000_i64,
                "content": { "msgtype": "m.text", "body": "backfill" }
            }],
            "end": "s0"
        })),
    )
}

#[tokio::test]
async fn matrix_oversized_sync_and_backfill_halve_limits_and_recover() {
    let (completed_tx, mut completed_rx) = mpsc::unbounded_channel();
    let state = AdaptiveMatrixState {
        successful_syncs: Arc::new(AtomicUsize::new(0)),
        completed: completed_tx,
        sync_limits: Arc::new(Mutex::new(Vec::new())),
        backfill_limits: Arc::new(Mutex::new(Vec::new())),
    };
    let app = Router::new()
        .route("/_matrix/client/v3/sync", get(adaptive_matrix_sync))
        .route(
            "/_matrix/client/v3/rooms/{room_id}/messages",
            get(adaptive_matrix_backfill),
        )
        .with_state(state.clone());
    let native = matrix_native(spawn_app(app).await);
    let (message_tx, mut message_rx) = mpsc::unbounded_channel();
    let handler = move |message: InboundMessage| {
        let message_tx = message_tx.clone();
        async move {
            let _ = message_tx.send(message.text);
            Ok::<Option<String>, HermesError>(None)
        }
    };
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let task = tokio::spawn(async move { native.run(shutdown_rx, handler).await });
    tokio::time::timeout(Duration::from_secs(5), completed_rx.recv())
        .await
        .expect("adaptive matrix completion timeout")
        .expect("adaptive matrix completion");
    let result = stop_loop(task, shutdown_tx).await;
    assert!(result.is_ok(), "{result:?}");
    let mut texts = Vec::new();
    while let Ok(text) = message_rx.try_recv() {
        texts.push(text);
    }
    assert_eq!(texts, vec!["backfill", "current"]);
    let sync_limits = state
        .sync_limits
        .lock()
        .expect("adaptive matrix sync limits");
    assert!(sync_limits.len() >= 4);
    assert_eq!(&sync_limits[..4], &[8, 4, 8, 4]);
    let backfill_limits = state
        .backfill_limits
        .lock()
        .expect("adaptive matrix backfill limits");
    assert_eq!(backfill_limits.as_slice(), &[8, 4]);
}

#[derive(Clone)]
struct BlueBubblesState {
    calls: Arc<AtomicUsize>,
    second_poll: mpsc::UnboundedSender<()>,
    replies: Arc<AtomicUsize>,
    after_values: Arc<Mutex<Vec<i64>>>,
    future_timestamp: i64,
}

async fn bluebubbles_poll(
    State(state): State<BlueBubblesState>,
    Json(body): Json<Value>,
) -> (StatusCode, Json<Value>) {
    let after = body.get("after").and_then(Value::as_i64).unwrap_or(-1);
    state
        .after_values
        .lock()
        .expect("bluebubbles after values")
        .push(after);
    if state.calls.fetch_add(1, Ordering::SeqCst) > 0 {
        let _ = state.second_poll.send(());
    }
    let records = vec![
        json!({
            "guid": "old",
            "text": "already processed",
            "handle": { "address": BLUEBUBBLES_HANDLE },
            "chats": [{ "guid": BLUEBUBBLES_CHAT }],
            "dateCreated": 1_700_000_000_000_i64
        }),
        json!({
            "guid": "valid",
            "text": "accepted",
            "handle": { "address": BLUEBUBBLES_HANDLE },
            "chats": [{ "guid": BLUEBUBBLES_CHAT }],
            "dateCreated": 1_700_000_000_123_i64
        }),
        json!({
            "guid": "future",
            "text": "future",
            "handle": { "address": BLUEBUBBLES_HANDLE },
            "chats": [{ "guid": BLUEBUBBLES_CHAT }],
            "dateCreated": state.future_timestamp
        }),
        json!({
            "guid": "malformed",
            "text": "malformed",
            "handle": { "address": BLUEBUBBLES_HANDLE },
            "chats": [{ "guid": "iMessage;-;../escape" }],
            "dateCreated": 1_700_000_000_323_i64
        }),
    ];
    let records: Vec<Value> = records
        .into_iter()
        .filter(|record| {
            record
                .get("dateCreated")
                .and_then(Value::as_i64)
                .is_some_and(|date_created| date_created > after)
        })
        .collect();
    (StatusCode::OK, Json(json!({ "data": records })))
}

async fn bluebubbles_reply(State(state): State<BlueBubblesState>) -> (StatusCode, Json<Value>) {
    state.replies.fetch_add(1, Ordering::SeqCst);
    (StatusCode::OK, Json(json!({ "status": 200 })))
}

#[tokio::test]
async fn bluebubbles_rejects_malformed_and_future_cursor_values() {
    let (poll_tx, mut poll_rx) = mpsc::unbounded_channel();
    let state = BlueBubblesState {
        calls: Arc::new(AtomicUsize::new(0)),
        second_poll: poll_tx,
        replies: Arc::new(AtomicUsize::new(0)),
        after_values: Arc::new(Mutex::new(Vec::new())),
        future_timestamp: OffsetDateTime::now_utc()
            .unix_timestamp()
            .saturating_add(86_400)
            .saturating_mul(1_000),
    };
    let app = Router::new()
        .route("/api/v1/message/query", post(bluebubbles_poll))
        .route("/api/v1/message/text", post(bluebubbles_reply))
        .with_state(state.clone());
    let native = bluebubbles_native(spawn_app(app).await);
    native
        .set_cursor(1_700_000_000_000)
        .expect("bluebubbles millisecond cursor");
    let native_for_assert = native.clone();
    let (message_tx, mut message_rx) = mpsc::unbounded_channel();
    let handler = move |message: InboundMessage| {
        let message_tx = message_tx.clone();
        async move {
            let _ = message_tx.send(message);
            Ok::<Option<String>, HermesError>(Some("reply".to_owned()))
        }
    };
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let task = tokio::spawn(async move { native.run(shutdown_rx, handler).await });

    let message = tokio::time::timeout(Duration::from_secs(5), message_rx.recv())
        .await
        .expect("bluebubbles message timeout")
        .expect("bluebubbles message");
    assert_eq!(message.text, "accepted");
    tokio::time::timeout(Duration::from_secs(5), poll_rx.recv())
        .await
        .expect("bluebubbles second poll timeout")
        .expect("bluebubbles second poll");
    let result = stop_loop(task, shutdown_tx).await;
    assert!(result.is_ok(), "{result:?}");
    // Valid-timestamp malformed records are never dispatched, yet still advance
    // the cursor past themselves so they cannot pin polling; far-future
    // timestamps remain rejected.
    assert_eq!(native_for_assert.cursor(), 1_700_000_000_323);
    assert_eq!(state.replies.load(Ordering::SeqCst), 1);
    let after_values = state.after_values.lock().expect("bluebubbles after values");
    assert!(after_values.len() >= 2);
    assert_eq!(after_values[0], 1_700_000_000_000);
    assert_eq!(after_values[1], 1_700_000_000_323);
    assert!(matches!(
        message_rx.try_recv(),
        Err(mpsc::error::TryRecvError::Empty | mpsc::error::TryRecvError::Disconnected)
    ));
}

#[derive(Clone)]
struct AdaptiveBlueBubblesState {
    successful_pages: Arc<AtomicUsize>,
    completed: mpsc::UnboundedSender<()>,
    limits: Arc<Mutex<Vec<usize>>>,
}

async fn adaptive_bluebubbles_poll(
    State(state): State<AdaptiveBlueBubblesState>,
    Json(body): Json<Value>,
) -> (StatusCode, Json<Value>) {
    let limit = body
        .get("limit")
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(0);
    state
        .limits
        .lock()
        .expect("adaptive bluebubbles limits")
        .push(limit);
    if limit > 4 {
        return (
            StatusCode::OK,
            Json(json!({
                "padding": "x".repeat(BLUEBUBBLES_MAX_INBOUND_BODY_BYTES + 1)
            })),
        );
    }
    if state.successful_pages.fetch_add(1, Ordering::SeqCst) > 0 {
        let _ = state.completed.send(());
        return (StatusCode::OK, Json(json!({ "data": [] })));
    }
    (
        StatusCode::OK,
        Json(json!({
            "data": [{
                "guid": "adaptive",
                "text": "recovered",
                "handle": { "address": BLUEBUBBLES_HANDLE },
                "chats": [{ "guid": BLUEBUBBLES_CHAT }],
                "dateCreated": 1_700_000_000_000_i64
            }]
        })),
    )
}

#[tokio::test]
async fn bluebubbles_oversized_page_halves_limit_and_recovers() {
    let (completed_tx, mut completed_rx) = mpsc::unbounded_channel();
    let state = AdaptiveBlueBubblesState {
        successful_pages: Arc::new(AtomicUsize::new(0)),
        completed: completed_tx,
        limits: Arc::new(Mutex::new(Vec::new())),
    };
    let app = Router::new()
        .route("/api/v1/message/query", post(adaptive_bluebubbles_poll))
        .with_state(state.clone());
    let native = bluebubbles_native(spawn_app(app).await);
    let (message_tx, mut message_rx) = mpsc::unbounded_channel();
    let handler = move |message: InboundMessage| {
        let message_tx = message_tx.clone();
        async move {
            let _ = message_tx.send(message);
            Ok::<Option<String>, HermesError>(None)
        }
    };
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let task = tokio::spawn(async move { native.run(shutdown_rx, handler).await });
    let message = tokio::time::timeout(Duration::from_secs(5), message_rx.recv())
        .await
        .expect("adaptive bluebubbles message timeout")
        .expect("adaptive bluebubbles message");
    assert_eq!(message.text, "recovered");
    tokio::time::timeout(Duration::from_secs(5), completed_rx.recv())
        .await
        .expect("adaptive bluebubbles completion timeout")
        .expect("adaptive bluebubbles completion");
    let result = stop_loop(task, shutdown_tx).await;
    assert!(result.is_ok(), "{result:?}");
    let limits = state.limits.lock().expect("adaptive bluebubbles limits");
    assert!(limits.len() >= 4);
    assert_eq!(&limits[..4], &[8, 4, 8, 4]);
}

#[derive(Clone)]
struct EmailState {
    calls: Arc<AtomicUsize>,
    second_poll: mpsc::UnboundedSender<()>,
    replies: Arc<AtomicUsize>,
    future_timestamp: i64,
}

async fn email_poll(State(state): State<EmailState>) -> (StatusCode, Json<Value>) {
    if state.calls.fetch_add(1, Ordering::SeqCst) > 0 {
        let _ = state.second_poll.send(());
        return (StatusCode::OK, Json(json!({ "messages": [] })));
    }
    (
        StatusCode::OK,
        Json(json!({
            "messages": [
                {
                    "from": EMAIL_ALLOWED,
                    "to": "BRIDGE@EXAMPLE.ORG",
                    "text": "millisecond timestamp",
                    "message_id": "<valid@example.org>",
                    "auth_verified": true,
                    "timestamp": 1_700_000_000_123_i64
                },
                {
                    "from": EMAIL_ALLOWED,
                    "to": "other@example.org",
                    "text": "wrong mailbox",
                    "message_id": "<other@example.org>",
                    "auth_verified": true,
                    "timestamp": 1_700_000_000_223_i64
                },
                {
                    "from": EMAIL_ALLOWED,
                    "to": EMAIL_MAILBOX,
                    "text": "future timestamp",
                    "message_id": "<future@example.org>",
                    "auth_verified": true,
                    "timestamp": state.future_timestamp
                },
                {
                    "from": EMAIL_ALLOWED,
                    "to": EMAIL_MAILBOX,
                    "text": "missing provider id",
                    "timestamp": 1_700_000_000_323_i64
                }
            ]
        })),
    )
}

async fn email_reply(State(state): State<EmailState>) -> (StatusCode, Json<Value>) {
    state.replies.fetch_add(1, Ordering::SeqCst);
    (StatusCode::CREATED, Json(json!({ "accepted": true })))
}

#[tokio::test]
async fn email_milliseconds_mailbox_binding_and_future_cursor_are_consistent() {
    let (poll_tx, mut poll_rx) = mpsc::unbounded_channel();
    let state = EmailState {
        calls: Arc::new(AtomicUsize::new(0)),
        second_poll: poll_tx,
        replies: Arc::new(AtomicUsize::new(0)),
        future_timestamp: OffsetDateTime::now_utc()
            .unix_timestamp()
            .saturating_add(86_400)
            .saturating_mul(1_000),
    };
    let app = Router::new()
        .route("/v1/messages", get(email_poll).post(email_reply))
        .with_state(state.clone());
    let address = spawn_app(app).await;
    let native = email_native(address);
    let native_for_assert = native.clone();
    let (message_tx, mut message_rx) = mpsc::unbounded_channel();
    let handler = move |message: InboundMessage| {
        let message_tx = message_tx.clone();
        async move {
            let _ = message_tx.send(message);
            Ok::<Option<EmailOutboundReply>, HermesError>(Some(EmailOutboundReply::new("reply")))
        }
    };
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let task = tokio::spawn(async move { native.run(shutdown_rx, handler).await });

    let message = tokio::time::timeout(Duration::from_secs(5), message_rx.recv())
        .await
        .expect("email message timeout")
        .expect("email message");
    assert_eq!(message.text, "millisecond timestamp");
    assert_eq!(message.timestamp.unix_timestamp(), 1_700_000_000);
    tokio::time::timeout(Duration::from_secs(5), poll_rx.recv())
        .await
        .expect("email second poll timeout")
        .expect("email second poll");
    let result = stop_loop(task, shutdown_tx).await;
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(native_for_assert.cursor(), 1_700_000_000_223);
    assert_eq!(state.replies.load(Ordering::SeqCst), 1);
    assert!(matches!(
        message_rx.try_recv(),
        Err(mpsc::error::TryRecvError::Empty | mpsc::error::TryRecvError::Disconnected)
    ));

    let adapter = email_adapter(address);
    let accepted = adapter
        .parse_webhook_payload(&json!({
            "from": EMAIL_ALLOWED,
            "to": "BRIDGE@EXAMPLE.ORG",
            "text": "accepted"
        }))
        .expect("mailbox-bound webhook");
    assert_eq!(accepted.len(), 1);
    let refused = adapter
        .parse_webhook_payload(&json!({
            "from": EMAIL_ALLOWED,
            "to": "other@example.org",
            "text": "refused"
        }))
        .expect("out-of-scope webhook");
    assert_eq!(refused.len(), 0);
}

#[derive(Clone)]
struct BlockingMatrixState {
    put_started: mpsc::UnboundedSender<()>,
    puts: Arc<AtomicUsize>,
}

async fn matrix_single_event() -> (StatusCode, Json<Value>) {
    (
        StatusCode::OK,
        Json(json!({
            "next_batch": "blocked",
            "rooms": {
                "join": {
                    (MATRIX_ROOM): {
                        "timeline": {
                            "events": [{
                                "type": "m.room.message",
                                "event_id": "$blocked:example.org",
                                "sender": MATRIX_ALLOWED,
                                "origin_server_ts": 1_700_000_000_000_i64,
                                "content": { "msgtype": "m.text", "body": "blocked" }
                            }]
                        }
                    }
                }
            }
        })),
    )
}

async fn matrix_blocked_put(State(state): State<BlockingMatrixState>) -> StatusCode {
    state.puts.fetch_add(1, Ordering::SeqCst);
    let _ = state.put_started.send(());
    future::pending::<()>().await;
    StatusCode::OK
}

#[tokio::test]
async fn matrix_shutdown_interrupts_blocked_handler() {
    let app = Router::new().route("/_matrix/client/v3/sync", get(matrix_single_event));
    let native = matrix_native(spawn_app(app).await);
    let native_for_assert = native.clone();
    let (started_tx, mut started_rx) = mpsc::unbounded_channel();
    let handler = move |_message: InboundMessage| {
        let started_tx = started_tx.clone();
        async move {
            let _ = started_tx.send(());
            future::pending::<HermesResult<Option<String>>>().await
        }
    };
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let task = tokio::spawn(async move { native.run(shutdown_rx, handler).await });
    tokio::time::timeout(Duration::from_secs(5), started_rx.recv())
        .await
        .expect("blocked handler start timeout")
        .expect("blocked handler start");
    let result = stop_loop(task, shutdown_tx).await;
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(native_for_assert.next_batch().as_deref(), Some("s0"));
}

#[tokio::test]
async fn matrix_shutdown_interrupts_blocked_outbound_send() {
    let (put_tx, mut put_rx) = mpsc::unbounded_channel();
    let state = BlockingMatrixState {
        put_started: put_tx,
        puts: Arc::new(AtomicUsize::new(0)),
    };
    let app = Router::new()
        .route("/_matrix/client/v3/sync", get(matrix_single_event))
        .route(
            "/_matrix/client/v3/rooms/{room_id}/send/m.room.message/{txn_id}",
            put(matrix_blocked_put),
        )
        .with_state(state.clone());
    let native = matrix_native(spawn_app(app).await);
    let native_for_assert = native.clone();
    let handler = |_message: InboundMessage| async move {
        Ok::<Option<String>, HermesError>(Some("reply".to_owned()))
    };
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let task = tokio::spawn(async move { native.run(shutdown_rx, handler).await });
    tokio::time::timeout(Duration::from_secs(5), put_rx.recv())
        .await
        .expect("blocked outbound start timeout")
        .expect("blocked outbound start");
    let result = stop_loop(task, shutdown_tx).await;
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(state.puts.load(Ordering::SeqCst), 1);
    assert_eq!(native_for_assert.next_batch().as_deref(), Some("s0"));
}

#[derive(Clone)]
struct StalledBackfillMatrixState {
    backfill_started: mpsc::UnboundedSender<()>,
}

async fn matrix_limited_sync() -> (StatusCode, Json<Value>) {
    (
        StatusCode::OK,
        Json(json!({
            "next_batch": "s1",
            "rooms": {
                "join": {
                    (MATRIX_ROOM): {
                        "timeline": {
                            "limited": true,
                            "prev_batch": "p0",
                            "events": []
                        }
                    }
                }
            }
        })),
    )
}

async fn matrix_stalled_backfill(
    State(state): State<StalledBackfillMatrixState>,
) -> (StatusCode, Json<Value>) {
    let _ = state.backfill_started.send(());
    future::pending::<()>().await;
    (StatusCode::OK, Json(json!({ "chunk": [], "end": "s0" })))
}

#[tokio::test]
async fn matrix_shutdown_interrupts_stalled_backfill() {
    let (backfill_tx, mut backfill_rx) = mpsc::unbounded_channel();
    let state = StalledBackfillMatrixState {
        backfill_started: backfill_tx,
    };
    let app = Router::new()
        .route("/_matrix/client/v3/sync", get(matrix_limited_sync))
        .route(
            "/_matrix/client/v3/rooms/{room_id}/messages",
            get(matrix_stalled_backfill),
        )
        .with_state(state);
    let native = matrix_native(spawn_app(app).await);
    let native_for_assert = native.clone();
    let handler = |_message: InboundMessage| async { Ok::<Option<String>, HermesError>(None) };
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let task = tokio::spawn(async move { native.run(shutdown_rx, handler).await });
    tokio::time::timeout(Duration::from_secs(5), backfill_rx.recv())
        .await
        .expect("stalled backfill start timeout")
        .expect("stalled backfill start");
    let started = tokio::time::Instant::now();
    let result = stop_loop(task, shutdown_tx).await;
    assert!(result.is_ok(), "{result:?}");
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(2),
        "matrix loop did not exit promptly after shutdown: {elapsed:?}"
    );
    assert_eq!(native_for_assert.next_batch().as_deref(), Some("s0"));
}

async fn mattermost_single_event() -> (StatusCode, Json<Value>) {
    (
        StatusCode::OK,
        Json(json!({
            "order": ["blocked"],
            "posts": {
                "blocked": {
                    "id": "blocked",
                    "channel_id": MATTERMOST_CHANNEL,
                    "user_id": "alice",
                    "message": "blocked",
                    "create_at": 1_700_000_000_000_i64,
                    "delete_at": 0
                }
            }
        })),
    )
}

#[tokio::test]
async fn mattermost_shutdown_interrupts_blocked_handler() {
    let app = Router::new().route(
        "/api/v4/channels/{channel_id}/posts",
        get(mattermost_single_event),
    );
    let native = mattermost_native(spawn_app(app).await);
    let native_for_assert = native.clone();
    let (started_tx, mut started_rx) = mpsc::unbounded_channel();
    let handler = move |_message: InboundMessage| {
        let started_tx = started_tx.clone();
        async move {
            let _ = started_tx.send(());
            future::pending::<HermesResult<Option<String>>>().await
        }
    };
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let task = tokio::spawn(async move { native.run(shutdown_rx, handler).await });
    tokio::time::timeout(Duration::from_secs(5), started_rx.recv())
        .await
        .expect("mattermost blocked handler start timeout")
        .expect("mattermost blocked handler start");
    let result = stop_loop(task, shutdown_tx).await;
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(
        native_for_assert
            .cursor_for_channel(MATTERMOST_CHANNEL)
            .expect("mattermost channel cursor"),
        Some(0)
    );
}

async fn bluebubbles_single_event() -> (StatusCode, Json<Value>) {
    (
        StatusCode::OK,
        Json(json!({
            "data": [{
                "guid": "blocked",
                "text": "blocked",
                "handle": { "address": BLUEBUBBLES_HANDLE },
                "chats": [{ "guid": BLUEBUBBLES_CHAT }],
                "dateCreated": 1_700_000_000_000_i64
            }]
        })),
    )
}

#[tokio::test]
async fn bluebubbles_shutdown_interrupts_blocked_handler() {
    let app = Router::new().route("/api/v1/message/query", post(bluebubbles_single_event));
    let native = bluebubbles_native(spawn_app(app).await);
    let native_for_assert = native.clone();
    let (started_tx, mut started_rx) = mpsc::unbounded_channel();
    let handler = move |_message: InboundMessage| {
        let started_tx = started_tx.clone();
        async move {
            let _ = started_tx.send(());
            future::pending::<HermesResult<Option<String>>>().await
        }
    };
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let task = tokio::spawn(async move { native.run(shutdown_rx, handler).await });
    tokio::time::timeout(Duration::from_secs(5), started_rx.recv())
        .await
        .expect("bluebubbles blocked handler start timeout")
        .expect("bluebubbles blocked handler start");
    let result = stop_loop(task, shutdown_tx).await;
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(native_for_assert.cursor(), 0);
}

async fn email_single_event() -> (StatusCode, Json<Value>) {
    (
        StatusCode::OK,
        Json(json!({
            "messages": [{
                "from": EMAIL_ALLOWED,
                "to": EMAIL_MAILBOX,
                "text": "blocked",
                "message_id": "<blocked@example.org>",
                "auth_verified": true,
                "timestamp": 1_700_000_000_000_i64
            }]
        })),
    )
}

#[tokio::test]
async fn email_shutdown_interrupts_blocked_handler() {
    let app = Router::new().route("/v1/messages", get(email_single_event));
    let native = email_native(spawn_app(app).await);
    let native_for_assert = native.clone();
    let (started_tx, mut started_rx) = mpsc::unbounded_channel();
    let handler = move |_message: InboundMessage| {
        let started_tx = started_tx.clone();
        async move {
            let _ = started_tx.send(());
            future::pending::<HermesResult<Option<EmailOutboundReply>>>().await
        }
    };
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let task = tokio::spawn(async move { native.run(shutdown_rx, handler).await });
    tokio::time::timeout(Duration::from_secs(5), started_rx.recv())
        .await
        .expect("email blocked handler start timeout")
        .expect("email blocked handler start");
    let result = stop_loop(task, shutdown_tx).await;
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(native_for_assert.cursor(), 0);
}

#[tokio::test]
async fn native_loops_exit_before_network_when_shutdown_is_set() {
    let address = "127.0.0.1:1"
        .parse::<SocketAddr>()
        .expect("loopback address");
    let mattermost = mattermost_native(address);
    let matrix = matrix_native(address);
    let bluebubbles = bluebubbles_native(address);
    let email = email_native(address);
    let (_shutdown_tx, shutdown_rx) = watch::channel(true);

    let mattermost_result = mattermost
        .run(shutdown_rx.clone(), |_message| async {
            Ok::<Option<String>, HermesError>(None)
        })
        .await;
    assert!(mattermost_result.is_ok(), "{mattermost_result:?}");
    let matrix_result = matrix
        .run(shutdown_rx.clone(), |_message| async {
            Ok::<Option<String>, HermesError>(None)
        })
        .await;
    assert!(matrix_result.is_ok(), "{matrix_result:?}");
    let bluebubbles_result = bluebubbles
        .run(shutdown_rx.clone(), |_message| async {
            Ok::<Option<String>, HermesError>(None)
        })
        .await;
    assert!(bluebubbles_result.is_ok(), "{bluebubbles_result:?}");
    let email_result = email
        .run(shutdown_rx, |_message| async {
            Ok::<Option<EmailOutboundReply>, HermesError>(None)
        })
        .await;
    assert!(email_result.is_ok(), "{email_result:?}");
}
