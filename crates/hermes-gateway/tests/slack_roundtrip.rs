//! Loopback integration tests for Slack Socket Mode native events and slash commands.
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use futures_util::{Sink, SinkExt, Stream, StreamExt};
use hermes_core::{HermesResult, SecretScope};
use hermes_gateway::slack_socket::{
    DEFAULT_MAX_SLACK_SEEN_ENVELOPES, MAX_SLACK_MESSAGE_CHARS, SlackClickerAllowlist,
    SlackInboundTurn, SlackSocketAck, SlackSocketDispatcher, SlackSocketStopReason,
    SlackTurnHandler, SlackWebClient, parse_slack_socket_envelope,
};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{WebSocketStream, accept_async, connect_async};
use zeroize::Zeroizing;

const BOT_TOKEN: &str = concat!("xoxb-", "roundtrip-token-48271");
const DUMMY_SECRET: &str = "roundtrip-sensitive-value-9842";
const ALLOWED_USER: &str = "U_ALLOWED";
const ALLOWED_CHANNEL: &str = "C_ALLOWED";
const ALLOWED_TEAM: &str = "T_ALLOWED";
const BOT_USER: &str = "U_BOT";
const ACK_TIMEOUT: Duration = Duration::from_millis(500);
const TURN_DELAY: Duration = Duration::from_millis(150);
const QUIET_PERIOD: Duration = Duration::from_millis(300);
const TEST_TIMEOUT: Duration = Duration::from_secs(5);

struct MockTurnHandler {
    calls: AtomicUsize,
    turns: Mutex<Vec<SlackInboundTurn>>,
    reply: String,
}

impl MockTurnHandler {
    fn new() -> Self {
        Self::with_reply(format!("completed {DUMMY_SECRET}"))
    }

    fn with_reply(reply: impl Into<String>) -> Self {
        Self {
            calls: AtomicUsize::new(0),
            turns: Mutex::new(Vec::new()),
            reply: reply.into(),
        }
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn turns(&self) -> Vec<SlackInboundTurn> {
        self.turns.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl SlackTurnHandler for MockTurnHandler {
    async fn handle_turn(&self, turn: &SlackInboundTurn) -> HermesResult<String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.turns.lock().unwrap().push(turn.clone());
        tokio::time::sleep(TURN_DELAY).await;
        Ok(self.reply.clone())
    }
}

struct AckOrderTurnHandler {
    ack_flushed: Arc<AtomicBool>,
    started_before_ack: AtomicBool,
    calls: AtomicUsize,
}

impl AckOrderTurnHandler {
    fn new(ack_flushed: Arc<AtomicBool>) -> Self {
        Self {
            ack_flushed,
            started_before_ack: AtomicBool::new(false),
            calls: AtomicUsize::new(0),
        }
    }
}

#[async_trait::async_trait]
impl SlackTurnHandler for AckOrderTurnHandler {
    async fn handle_turn(&self, _turn: &SlackInboundTurn) -> HermesResult<String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if !self.ack_flushed.load(Ordering::SeqCst) {
            self.started_before_ack.store(true, Ordering::SeqCst);
        }
        Ok("ack ordered".to_owned())
    }
}

type ScriptedMessage = Result<Message, tokio_tungstenite::tungstenite::Error>;

struct ScriptedSocket {
    inbound: mpsc::Receiver<ScriptedMessage>,
    expected_envelope_id: String,
    fail_send: bool,
    ack_flushed: Arc<AtomicBool>,
}

fn scripted_socket(raw: &str, fail_send: bool) -> (ScriptedSocket, Arc<AtomicBool>) {
    let expected_envelope_id = parse_slack_socket_envelope(raw, 256 * 1024)
        .unwrap()
        .envelope_id;
    let (sender, inbound) = mpsc::channel(1);
    sender.try_send(Ok(Message::text(raw.to_owned()))).unwrap();
    drop(sender);
    let ack_flushed = Arc::new(AtomicBool::new(false));
    (
        ScriptedSocket {
            inbound,
            expected_envelope_id,
            fail_send,
            ack_flushed: Arc::clone(&ack_flushed),
        },
        ack_flushed,
    )
}

impl Stream for ScriptedSocket {
    type Item = ScriptedMessage;

    fn poll_next(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.get_mut().inbound.poll_recv(context)
    }
}

impl Sink<Message> for ScriptedSocket {
    type Error = tokio_tungstenite::tungstenite::Error;

    fn poll_ready(
        self: Pin<&mut Self>,
        _context: &mut Context<'_>,
    ) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn start_send(self: Pin<&mut Self>, message: Message) -> Result<(), Self::Error> {
        if self.fail_send {
            return Err(tokio_tungstenite::tungstenite::Error::Io(
                std::io::Error::new(std::io::ErrorKind::BrokenPipe, "scripted ack failure"),
            ));
        }
        let acknowledgement: SlackSocketAck = serde_json::from_str(message.to_text()?).unwrap();
        assert_eq!(acknowledgement.envelope_id, self.expected_envelope_id);
        Ok(())
    }

    fn poll_flush(
        self: Pin<&mut Self>,
        _context: &mut Context<'_>,
    ) -> Poll<Result<(), Self::Error>> {
        self.ack_flushed.store(true, Ordering::SeqCst);
        Poll::Ready(Ok(()))
    }

    fn poll_close(
        self: Pin<&mut Self>,
        _context: &mut Context<'_>,
    ) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }
}

#[derive(Debug)]
struct RecordedRequest {
    path: String,
    authorization: Option<String>,
    body: Value,
    raw: String,
}

struct MockHttp {
    address: SocketAddr,
    requests: mpsc::Receiver<RecordedRequest>,
    server: JoinHandle<()>,
}

async fn spawn_mock_http(expected_requests: usize) -> MockHttp {
    spawn_mock_http_responding(expected_requests, r#"{"ok":true}"#).await
}

async fn spawn_mock_http_responding(
    expected_requests: usize,
    response_body: &'static str,
) -> MockHttp {
    let listener = timeout(TEST_TIMEOUT, TcpListener::bind("127.0.0.1:0"))
        .await
        .unwrap()
        .unwrap();
    let address = listener.local_addr().unwrap();
    let (request_tx, requests) = mpsc::channel(8);
    let server = tokio::spawn(async move {
        for _ in 0..expected_requests {
            let (mut stream, _) = timeout(TEST_TIMEOUT, listener.accept())
                .await
                .unwrap()
                .unwrap();
            let raw = timeout(TEST_TIMEOUT, read_http_request(&mut stream))
                .await
                .unwrap();
            let request = parse_http_request(&raw);
            timeout(
                TEST_TIMEOUT,
                write_http_response(&mut stream, response_body),
            )
            .await
            .unwrap();
            request_tx.send(request).await.unwrap();
        }
    });
    MockHttp {
        address,
        requests,
        server,
    }
}

async fn read_http_request(stream: &mut TcpStream) -> String {
    let mut request = Vec::new();
    let header_end = loop {
        if let Some(position) = request.windows(4).position(|window| window == b"\r\n\r\n") {
            break position + 4;
        }
        let mut buffer = [0_u8; 4096];
        let read = stream.read(&mut buffer).await.unwrap();
        assert!(read > 0, "connection closed before HTTP headers");
        request.extend_from_slice(&buffer[..read]);
        assert!(
            request.len() <= 256 * 1024,
            "HTTP request exceeded test limit"
        );
    };
    let headers = String::from_utf8(request[..header_end].to_vec()).unwrap();
    let content_length = headers
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().unwrap())
        })
        .unwrap_or(0);
    while request.len() < header_end + content_length {
        let mut buffer = [0_u8; 4096];
        let read = stream.read(&mut buffer).await.unwrap();
        assert!(read > 0, "connection closed before HTTP body");
        request.extend_from_slice(&buffer[..read]);
        assert!(
            request.len() <= 256 * 1024,
            "HTTP request exceeded test limit"
        );
    }
    request.truncate(header_end + content_length);
    String::from_utf8(request).unwrap()
}

fn parse_http_request(raw: &str) -> RecordedRequest {
    let (headers, body) = raw.split_once("\r\n\r\n").unwrap();
    let path = headers
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .unwrap()
        .to_owned();
    assert!(headers.starts_with("POST "));
    let authorization = headers.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.eq_ignore_ascii_case("authorization")
            .then(|| value.trim().to_owned())
    });
    RecordedRequest {
        path,
        authorization,
        body: serde_json::from_str(body).unwrap(),
        raw: raw.to_owned(),
    }
}

async fn write_http_response(stream: &mut TcpStream, body: &str) {
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(response.as_bytes()).await.unwrap();
    stream.shutdown().await.unwrap();
}

fn event_envelope(id: &str, user: &str, channel: &str, team: &str) -> Value {
    json!({
        "envelope_id": id,
        "type": "events_api",
        "accepts_response_payload": true,
        "payload": {
            "event_id": format!("event-{id}"),
            "team_id": team,
            "event": {
                "type": "app_mention",
                "user": user,
                "channel": channel,
                "channel_type": "channel",
                "team": team,
                "text": "hello",
                "ts": "1700000000.000100"
            }
        }
    })
}

fn slash_envelope(http_address: SocketAddr) -> Value {
    json!({
        "envelope_id": "slash-allowed",
        "type": "slash_commands",
        "accepts_response_payload": true,
        "payload": {
            "team_id": ALLOWED_TEAM,
            "channel_id": ALLOWED_CHANNEL,
            "channel_type": "channel",
            "user_id": ALLOWED_USER,
            "command": "/summarize",
            "text": "daily report",
            "response_url": format!("http://{http_address}/response/slash")
        }
    })
}

async fn send_and_assert_immediate_ack(
    socket: &mut WebSocketStream<TcpStream>,
    envelope: Value,
) -> SlackSocketAck {
    let envelope_id = envelope["envelope_id"].as_str().unwrap().to_owned();
    let parsed = parse_slack_socket_envelope(&envelope.to_string(), 256 * 1024).unwrap();
    assert_eq!(parsed.envelope_id, envelope_id);
    let started = Instant::now();
    socket
        .send(Message::text(envelope.to_string()))
        .await
        .unwrap();
    let message = timeout(ACK_TIMEOUT, socket.next())
        .await
        .expect("acknowledgment did not arrive within the prompt-ack window")
        .unwrap()
        .unwrap();
    assert!(started.elapsed() < Duration::from_secs(3));
    let acknowledgement: SlackSocketAck = serde_json::from_str(message.to_text().unwrap()).unwrap();
    assert_eq!(acknowledgement.envelope_id, envelope_id);
    acknowledgement
}

async fn serve_socket_exchange(listener: TcpListener, http_address: SocketAddr) {
    let (stream, _) = timeout(TEST_TIMEOUT, listener.accept())
        .await
        .unwrap()
        .unwrap();
    let mut socket = timeout(TEST_TIMEOUT, accept_async(stream))
        .await
        .unwrap()
        .unwrap();
    let allowed = event_envelope(
        "events-allowed",
        ALLOWED_USER,
        ALLOWED_CHANNEL,
        ALLOWED_TEAM,
    );
    send_and_assert_immediate_ack(&mut socket, allowed).await;
    send_and_assert_immediate_ack(&mut socket, slash_envelope(http_address)).await;

    let mut denied = vec![
        event_envelope("events-self", BOT_USER, ALLOWED_CHANNEL, ALLOWED_TEAM),
        event_envelope("events-user", "U_DENIED", ALLOWED_CHANNEL, ALLOWED_TEAM),
        event_envelope("events-channel", ALLOWED_USER, "C_DENIED", ALLOWED_TEAM),
        event_envelope("events-team", ALLOWED_USER, ALLOWED_CHANNEL, "DENIED"),
    ];
    let mut bot = event_envelope("events-bot", ALLOWED_USER, ALLOWED_CHANNEL, ALLOWED_TEAM);
    bot["payload"]["event"]["bot_id"] = json!("B_OTHER");
    denied.push(bot);
    let mut subtype = event_envelope(
        "events-subtype",
        ALLOWED_USER,
        ALLOWED_CHANNEL,
        ALLOWED_TEAM,
    );
    subtype["payload"]["event"]["subtype"] = json!("bot_message");
    denied.push(subtype);

    for envelope in denied {
        send_and_assert_immediate_ack(&mut socket, envelope).await;
    }
    timeout(TEST_TIMEOUT, socket.close(None))
        .await
        .unwrap()
        .unwrap();
}

fn configure_dispatcher<H>(handler: Arc<H>, http_address: SocketAddr) -> Arc<SlackSocketDispatcher>
where
    H: SlackTurnHandler + 'static,
{
    let mut secrets = SecretScope::in_memory();
    secrets.set("ROUNDTRIP_DUMMY_SECRET", DUMMY_SECRET).unwrap();
    let delivery = Arc::new(
        SlackWebClient::with_loopback_api_base_for_test(
            Zeroizing::new(BOT_TOKEN.to_owned()),
            &format!("http://{http_address}"),
            &secrets,
        )
        .unwrap(),
    );
    let allowlist = SlackClickerAllowlist::new([ALLOWED_USER])
        .with_channels([ALLOWED_CHANNEL])
        .with_teams([ALLOWED_TEAM]);
    let dispatcher =
        SlackSocketDispatcher::new(allowlist, BTreeMap::new(), DEFAULT_MAX_SLACK_SEEN_ENVELOPES)
            .with_native_turns(handler, delivery, BOT_USER)
            .unwrap();
    Arc::new(dispatcher)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_roundtrip_acks_first_delivers_redacted_replies_and_denies_quietly() {
    let mut http = spawn_mock_http(2).await;
    let handler = Arc::new(MockTurnHandler::new());
    let dispatcher = configure_dispatcher(Arc::clone(&handler), http.address);
    let listener = timeout(TEST_TIMEOUT, TcpListener::bind("127.0.0.1:0"))
        .await
        .unwrap()
        .unwrap();
    let address = listener.local_addr().unwrap();
    let socket_server = tokio::spawn(serve_socket_exchange(listener, http.address));
    let (client, _) = timeout(
        TEST_TIMEOUT,
        connect_async(format!("ws://{address}/socket")),
    )
    .await
    .unwrap()
    .unwrap();
    let (_shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let session = tokio::spawn({
        let dispatcher = Arc::clone(&dispatcher);
        async move {
            dispatcher
                .run_slack_socket_session(client, shutdown_rx)
                .await
        }
    });

    let first = timeout(TEST_TIMEOUT, http.requests.recv())
        .await
        .unwrap()
        .unwrap();
    let second = timeout(TEST_TIMEOUT, http.requests.recv())
        .await
        .unwrap()
        .unwrap();
    timeout(TEST_TIMEOUT, socket_server).await.unwrap().unwrap();
    timeout(TEST_TIMEOUT, http.server).await.unwrap().unwrap();
    timeout(TEST_TIMEOUT, session)
        .await
        .unwrap()
        .unwrap()
        .unwrap();

    let (chat, response) = if first.path == "/api/chat.postMessage" {
        (first, second)
    } else {
        (second, first)
    };
    assert_eq!(response.path, "/response/slash");
    assert!(response.authorization.is_none());
    let expected_authorization = format!("Bearer {BOT_TOKEN}");
    assert_eq!(
        chat.authorization.as_deref(),
        Some(expected_authorization.as_str())
    );
    assert_eq!(chat.body["channel"], ALLOWED_CHANNEL);
    assert_eq!(chat.body["thread_ts"], "1700000000.000100");
    assert_eq!(chat.body["text"], "completed [REDACTED]");
    assert_eq!(response.body["text"], "completed [REDACTED]");
    assert_eq!(response.body["response_type"], "ephemeral");
    for raw in [&chat.raw, &response.raw] {
        assert!(
            !raw.contains(DUMMY_SECRET),
            "raw dummy secret reached the wire"
        );
    }

    assert_eq!(handler.calls(), 2);
    let turns = handler.turns();
    assert_eq!(turns.len(), 2);
    let event = turns
        .iter()
        .find(|turn| turn.envelope_id == "events-allowed")
        .unwrap();
    assert_eq!(
        event.approval_audience.requester_id.as_deref(),
        Some(ALLOWED_USER)
    );
    assert!(event.approval_audience.is_shared_chat());
    let slash = turns
        .iter()
        .find(|turn| turn.envelope_id == "slash-allowed")
        .unwrap();
    assert_eq!(slash.text, "/summarize daily report");
}

#[tokio::test]
async fn native_handler_waits_for_ack_send_to_finish() {
    let mut http = spawn_mock_http(1).await;
    let raw = event_envelope(
        "events-ack-order",
        ALLOWED_USER,
        ALLOWED_CHANNEL,
        ALLOWED_TEAM,
    )
    .to_string();
    let (socket, ack_flushed) = scripted_socket(&raw, false);
    let handler = Arc::new(AckOrderTurnHandler::new(Arc::clone(&ack_flushed)));
    let dispatcher = configure_dispatcher(Arc::clone(&handler), http.address);
    let (_shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);

    let reason = timeout(
        TEST_TIMEOUT,
        dispatcher.run_slack_socket_session(socket, shutdown_rx),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(reason, SlackSocketStopReason::Closed);
    let request = timeout(TEST_TIMEOUT, http.requests.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(request.path, "/api/chat.postMessage");
    timeout(TEST_TIMEOUT, http.server).await.unwrap().unwrap();

    assert!(ack_flushed.load(Ordering::SeqCst));
    assert_eq!(handler.calls.load(Ordering::SeqCst), 1);
    assert!(!handler.started_before_ack.load(Ordering::SeqCst));
}

#[tokio::test]
async fn failed_native_ack_evicts_dedup_entry_and_retry_executes() {
    let mut http = spawn_mock_http(1).await;
    let handler = Arc::new(MockTurnHandler::new());
    let dispatcher = configure_dispatcher(Arc::clone(&handler), http.address);
    let raw = event_envelope(
        "events-ack-retry",
        ALLOWED_USER,
        ALLOWED_CHANNEL,
        ALLOWED_TEAM,
    )
    .to_string();
    let (socket, _) = scripted_socket(&raw, true);
    let (_shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);

    timeout(
        TEST_TIMEOUT,
        dispatcher.run_slack_socket_session(socket, shutdown_rx),
    )
    .await
    .unwrap()
    .unwrap_err();
    assert_eq!(handler.calls(), 0);

    let retry_ack = dispatcher
        .handle_envelope_json(&raw)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(retry_ack.envelope_id, "events-ack-retry");
    let request = timeout(TEST_TIMEOUT, http.requests.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(request.path, "/api/chat.postMessage");
    timeout(TEST_TIMEOUT, http.server).await.unwrap().unwrap();
    assert_eq!(handler.calls(), 1);
}

#[tokio::test]
async fn response_url_rejection_stops_remaining_reply_chunks() {
    let mut http = spawn_mock_http_responding(2, r#"{"ok":false}"#).await;
    let handler = Arc::new(MockTurnHandler::with_reply(
        "x".repeat(MAX_SLACK_MESSAGE_CHARS + 1),
    ));
    let dispatcher = configure_dispatcher(Arc::clone(&handler), http.address);
    let envelope = slash_envelope(http.address);

    dispatcher
        .handle_envelope_json(&envelope.to_string())
        .await
        .unwrap()
        .unwrap();
    let first = timeout(TEST_TIMEOUT, http.requests.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(first.path, "/response/slash");
    assert_eq!(
        first.body["text"].as_str().unwrap().chars().count(),
        MAX_SLACK_MESSAGE_CHARS
    );
    assert!(
        timeout(QUIET_PERIOD, http.requests.recv()).await.is_err(),
        "a rejected response_url delivery must not send later chunks"
    );
    http.server.abort();
    let _ = http.server.await;
    assert_eq!(handler.calls(), 1);
}

#[tokio::test]
async fn slash_commands_require_response_url_without_public_fallback() {
    let mut http = spawn_mock_http(2).await;
    let handler = Arc::new(MockTurnHandler::new());
    let dispatcher = configure_dispatcher(Arc::clone(&handler), http.address);

    for (envelope_id, response_url) in [
        ("slash-missing-response-url", None),
        ("slash-malformed-response-url", Some(json!(17))),
    ] {
        let mut envelope = slash_envelope(http.address);
        envelope["envelope_id"] = json!(envelope_id);
        if let Some(response_url) = response_url {
            envelope["payload"]["response_url"] = response_url;
        } else {
            envelope["payload"]
                .as_object_mut()
                .unwrap()
                .remove("response_url");
        }
        dispatcher
            .handle_envelope_json(&envelope.to_string())
            .await
            .unwrap()
            .unwrap();
    }

    assert!(
        timeout(QUIET_PERIOD, http.requests.recv()).await.is_err(),
        "a slash command without a valid response_url must not post to the channel"
    );
    assert_eq!(handler.calls(), 0);
    http.server.abort();
    let _ = http.server.await;
}
