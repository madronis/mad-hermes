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
    SlackInboundFileKind, SlackInboundTurn, SlackSocketAck, SlackSocketDispatcher,
    SlackSocketStopReason, SlackTurnHandler, SlackWebClient, parse_slack_socket_envelope,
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

struct RecordingEchoHandler {
    turns: Mutex<Vec<SlackInboundTurn>>,
}

impl RecordingEchoHandler {
    fn new() -> Self {
        Self {
            turns: Mutex::new(Vec::new()),
        }
    }

    fn recorded_turns(&self) -> Vec<SlackInboundTurn> {
        self.turns.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl SlackTurnHandler for RecordingEchoHandler {
    async fn handle_turn(&self, turn: &SlackInboundTurn) -> HermesResult<String> {
        self.turns.lock().unwrap().push(turn.clone());
        Ok(turn.text.clone())
    }
}

#[derive(Debug)]
struct RecordedFileDownload {
    path: String,
    authorization: Option<String>,
}

struct FileDownloadResponse {
    status: &'static str,
    content_type: &'static str,
    content_length: Option<usize>,
    location: Option<String>,
    body: Vec<u8>,
}

impl FileDownloadResponse {
    fn bytes(content_type: &'static str, body: Vec<u8>) -> Self {
        Self {
            status: "200 OK",
            content_type,
            content_length: Some(body.len()),
            location: None,
            body,
        }
    }

    fn streaming(content_type: &'static str, body: Vec<u8>) -> Self {
        Self {
            status: "200 OK",
            content_type,
            content_length: None,
            location: None,
            body,
        }
    }

    fn redirect(location: String) -> Self {
        Self {
            status: "302 Found",
            content_type: "text/plain",
            content_length: None,
            location: Some(location),
            body: Vec::new(),
        }
    }
}

struct MockFileServer {
    address: SocketAddr,
    downloads: mpsc::Receiver<RecordedFileDownload>,
    server: JoinHandle<()>,
}

async fn spawn_file_server(response: FileDownloadResponse) -> MockFileServer {
    let listener = timeout(TEST_TIMEOUT, TcpListener::bind("127.0.0.1:0"))
        .await
        .unwrap()
        .unwrap();
    let address = listener.local_addr().unwrap();
    let (sender, downloads) = mpsc::channel(8);
    let server = tokio::spawn(async move {
        // Accept any number of connections so tests can also assert that no
        // download was ever opened; the task is aborted by the test.
        while let Ok((mut stream, _)) = listener.accept().await {
            let recorded = read_file_download_request(&mut stream).await;
            let _ = sender.send(recorded).await;
            write_file_download_response(&mut stream, &response).await;
        }
    });
    MockFileServer {
        address,
        downloads,
        server,
    }
}

async fn read_file_download_request(stream: &mut TcpStream) -> RecordedFileDownload {
    let mut request = Vec::new();
    let headers_end = loop {
        if let Some(position) = request.windows(4).position(|window| window == b"\r\n\r\n") {
            break position;
        }
        let mut buffer = [0_u8; 4096];
        let read = timeout(TEST_TIMEOUT, stream.read(&mut buffer))
            .await
            .unwrap()
            .unwrap();
        assert!(read > 0, "connection closed before file download headers");
        request.extend_from_slice(&buffer[..read]);
        assert!(
            request.len() <= 256 * 1024,
            "file download request exceeded test limit"
        );
    };
    let headers = String::from_utf8(request[..headers_end].to_vec()).unwrap();
    assert!(headers.starts_with("GET "), "file downloads must be GETs");
    let path = headers
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .unwrap()
        .to_owned();
    let authorization = headers.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.eq_ignore_ascii_case("authorization")
            .then(|| value.trim().to_owned())
    });
    RecordedFileDownload {
        path,
        authorization,
    }
}

async fn write_file_download_response(stream: &mut TcpStream, response: &FileDownloadResponse) {
    let mut head = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\n",
        response.status, response.content_type
    );
    if let Some(length) = response.content_length {
        let _ = std::fmt::Write::write_fmt(&mut head, format_args!("Content-Length: {length}\r\n"));
    }
    if let Some(location) = &response.location {
        let _ = std::fmt::Write::write_fmt(&mut head, format_args!("Location: {location}\r\n"));
    }
    head.push_str("Connection: close\r\n\r\n");
    // The client may reject and close mid-stream; every write is best-effort.
    if timeout(TEST_TIMEOUT, stream.write_all(head.as_bytes()))
        .await
        .is_err()
    {
        return;
    }
    let _ = timeout(TEST_TIMEOUT, stream.write_all(&response.body)).await;
    let _ = timeout(TEST_TIMEOUT, stream.shutdown()).await;
}

fn configure_dispatcher_with_media_cap<H>(
    handler: Arc<H>,
    http_address: SocketAddr,
    media_cap: u64,
) -> Arc<SlackSocketDispatcher>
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
            .unwrap()
            .with_inbound_media_cap(media_cap);
    Arc::new(dispatcher)
}

fn file_event_envelope(envelope_id: &str, text: &str, files: &Value) -> Value {
    json!({
        "envelope_id": envelope_id,
        "type": "events_api",
        "accepts_response_payload": true,
        "payload": {
            "team_id": ALLOWED_TEAM,
            "event": {
                "type": "message",
                "user": ALLOWED_USER,
                "channel": ALLOWED_CHANNEL,
                "channel_type": "im",
                "text": text,
                "ts": "1700000000.000300",
                "files": files
            }
        }
    })
}

fn file_entry(mimetype: &str, name: &str, size: &Value, url: &str) -> Value {
    json!({
        "mimetype": mimetype,
        "name": name,
        "size": size,
        "id": format!("F-{name}"),
        "url_private_download": url,
    })
}

fn file_url(server: &MockFileServer, name: &str) -> String {
    format!(
        "http://{}/files-pri/{ALLOWED_TEAM}/{}",
        server.address, name
    )
}

async fn dispatch_and_await_reply(dispatcher: &SlackSocketDispatcher, envelope: &Value) {
    dispatcher
        .handle_envelope_json(&envelope.to_string())
        .await
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn oversized_files_are_skipped_before_the_download_and_named() {
    let mut http = spawn_mock_http(1).await;
    let mut files_server =
        spawn_file_server(FileDownloadResponse::bytes("image/png", vec![b'x'; 128])).await;
    let handler = Arc::new(RecordingEchoHandler::new());
    let dispatcher = configure_dispatcher_with_media_cap(Arc::clone(&handler), http.address, 1024);
    let envelope = file_event_envelope(
        "event-skip-oversized",
        "see attached",
        &json!([
            file_entry(
                "image/png",
                "big.png",
                &json!(4096),
                &file_url(&files_server, "big.png")
            ),
            file_entry(
                "video/mp4",
                "clip.mp4",
                &json!(4096),
                &file_url(&files_server, "clip.mp4")
            ),
        ]),
    );

    dispatch_and_await_reply(&dispatcher, &envelope).await;
    let reply = timeout(TEST_TIMEOUT, http.requests.recv())
        .await
        .unwrap()
        .unwrap();
    timeout(TEST_TIMEOUT, http.server).await.unwrap().unwrap();
    assert_eq!(
        reply.body["text"]
            .as_str()
            .unwrap()
            .matches("was not downloaded")
            .count(),
        2,
        "both oversized files must be named in the reply: {}",
        reply.body["text"]
    );

    let turns = handler.recorded_turns();
    assert_eq!(turns.len(), 1);
    let text = &turns[0].text;
    assert!(
        text.starts_with(
            "[Slack attachment notice]\n- Slack attachment big.png \
(4.0 KB, image/png) was not downloaded: it is over the 1.0 KB attachment limit.\n\
- Slack attachment clip.mp4 (4.0 KB, video/mp4) was not downloaded: it is over the 1.0 KB \
attachment limit.\n\nsee attached"
        ),
        "the notice block must name both files before the user text: {text}"
    );

    assert!(
        timeout(QUIET_PERIOD, files_server.downloads.recv())
            .await
            .is_err(),
        "an oversized file must be skipped before the download opens"
    );
    files_server.server.abort();
    let _ = files_server.server.await;
}

#[tokio::test]
async fn understated_sizes_are_stopped_mid_stream_and_named() {
    let mut http = spawn_mock_http(1).await;
    let mut files_server = spawn_file_server(FileDownloadResponse::streaming(
        "video/mp4",
        vec![b'x'; 3072],
    ))
    .await;
    let handler = Arc::new(RecordingEchoHandler::new());
    let dispatcher = configure_dispatcher_with_media_cap(Arc::clone(&handler), http.address, 1024);
    let envelope = file_event_envelope(
        "event-understated",
        "see attached",
        &json!([file_entry(
            "video/mp4",
            "liar.mp4",
            &json!(512),
            &file_url(&files_server, "liar.mp4")
        )]),
    );

    dispatch_and_await_reply(&dispatcher, &envelope).await;
    let download = timeout(TEST_TIMEOUT, files_server.downloads.recv())
        .await
        .unwrap();
    timeout(TEST_TIMEOUT, http.requests.recv())
        .await
        .unwrap()
        .unwrap();
    timeout(TEST_TIMEOUT, http.server).await.unwrap().unwrap();
    let download = download.unwrap();
    assert!(download.path.ends_with("/liar.mp4"));
    assert_eq!(
        download.authorization.as_deref(),
        Some(format!("Bearer {BOT_TOKEN}").as_str()),
        "the bot token must only travel to a validated file URL"
    );

    let turns = handler.recorded_turns();
    assert_eq!(turns.len(), 1);
    let text = &turns[0].text;
    assert!(
        text.contains(
            "[Slack attachment notice]\n- Slack attachment liar.mp4 was not downloaded: \
it is over the 1.0 KB attachment limit.\n\nsee attached"
        ),
        "a streaming-capped file must be named with the enforced limit: {text}"
    );
    files_server.server.abort();
    let _ = files_server.server.await;
}

#[tokio::test]
async fn declared_oversized_content_lengths_are_rejected_before_the_body() {
    let mut http = spawn_mock_http(1).await;
    // The declared length is over the cap while the body never arrives: the
    // download must reject on the header alone, without reading the body.
    let mut files_server = spawn_file_server(FileDownloadResponse {
        status: "200 OK",
        content_type: "image/png",
        content_length: Some(3072),
        location: None,
        body: Vec::new(),
    })
    .await;
    let handler = Arc::new(RecordingEchoHandler::new());
    let dispatcher = configure_dispatcher_with_media_cap(Arc::clone(&handler), http.address, 1024);
    let envelope = file_event_envelope(
        "event-declared-length",
        "see attached",
        &json!([file_entry(
            "image/png",
            "declared.png",
            &json!(512),
            &file_url(&files_server, "declared.png")
        )]),
    );

    dispatch_and_await_reply(&dispatcher, &envelope).await;
    assert!(
        timeout(TEST_TIMEOUT, files_server.downloads.recv())
            .await
            .is_ok(),
        "the download must open before the declared length is checked"
    );
    timeout(TEST_TIMEOUT, http.requests.recv())
        .await
        .unwrap()
        .unwrap();
    timeout(TEST_TIMEOUT, http.server).await.unwrap().unwrap();

    let turns = handler.recorded_turns();
    let text = &turns[0].text;
    assert!(
        text.contains(
            "- Slack attachment declared.png was not downloaded: it is over the 1.0 KB \
attachment limit."
        ),
        "an oversized Content-Length must be named as a capped file: {text}"
    );
    files_server.server.abort();
    let _ = files_server.server.await;
}

#[tokio::test]
async fn a_skipped_files_notice_never_hides_a_command_caption() {
    let mut http = spawn_mock_http(1).await;
    let mut files_server =
        spawn_file_server(FileDownloadResponse::bytes("image/png", vec![b'x'; 128])).await;
    let handler = Arc::new(RecordingEchoHandler::new());
    let dispatcher = configure_dispatcher_with_media_cap(Arc::clone(&handler), http.address, 1024);
    let envelope = file_event_envelope(
        "event-command-caption",
        "/goal summarize this",
        &json!([file_entry(
            "application/pdf",
            "big.pdf",
            &json!(4096),
            &file_url(&files_server, "big.pdf")
        )]),
    );

    dispatch_and_await_reply(&dispatcher, &envelope).await;
    let reply = timeout(TEST_TIMEOUT, http.requests.recv())
        .await
        .unwrap()
        .unwrap();
    timeout(TEST_TIMEOUT, http.server).await.unwrap().unwrap();
    assert_eq!(reply.body["text"], "/goal summarize this");

    let turns = handler.recorded_turns();
    assert_eq!(turns.len(), 1);
    assert_eq!(turns[0].text, "/goal summarize this");
    assert!(
        !turns[0].text.contains("not downloaded"),
        "the notice must never shift the / off the command caption"
    );

    assert!(
        timeout(QUIET_PERIOD, files_server.downloads.recv())
            .await
            .is_err(),
        "an oversized file under a command caption must still be skipped before the download"
    );
    files_server.server.abort();
    let _ = files_server.server.await;
}

#[tokio::test]
async fn disabled_caps_stay_disabled_while_documents_keep_their_cap() {
    let mut http = spawn_mock_http(1).await;
    let mut files_server =
        spawn_file_server(FileDownloadResponse::bytes("image/png", vec![b'x'; 3072])).await;
    let handler = Arc::new(RecordingEchoHandler::new());
    // A media cap of zero disables the cap for the image, while the document
    // stays bounded by Slack's 20 MB bot upload cap.
    let dispatcher = configure_dispatcher_with_media_cap(Arc::clone(&handler), http.address, 0);
    let envelope = file_event_envelope(
        "event-disabled-cap",
        "see attached",
        &json!([
            file_entry(
                "image/png",
                "free.png",
                &json!(3072),
                &file_url(&files_server, "free.png")
            ),
            file_entry(
                "application/pdf",
                "doc.pdf",
                &json!(20 * 1024 * 1024 + 1),
                &file_url(&files_server, "doc.pdf")
            ),
        ]),
    );

    dispatch_and_await_reply(&dispatcher, &envelope).await;
    let download = timeout(TEST_TIMEOUT, files_server.downloads.recv())
        .await
        .unwrap();
    timeout(TEST_TIMEOUT, http.requests.recv())
        .await
        .unwrap()
        .unwrap();
    timeout(TEST_TIMEOUT, http.server).await.unwrap().unwrap();
    let download = download.unwrap();
    assert!(download.path.ends_with("/free.png"));
    assert!(
        timeout(QUIET_PERIOD, files_server.downloads.recv())
            .await
            .is_err(),
        "the oversized document must be skipped before the download opens"
    );

    let turns = handler.recorded_turns();
    let text = &turns[0].text;
    assert!(
        text.contains(
            "- Slack attachment doc.pdf (20.0 MB, application/pdf) was not downloaded: \
it is over the 20.0 MB attachment limit."
        ),
        "a disabled media cap still bounds documents at Slack's upload cap: {text}"
    );
    assert!(
        !text.contains("free.png"),
        "a disabled media cap must stay disabled for non-document kinds: {text}"
    );
    assert!(text.ends_with("see attached"));
    files_server.server.abort();
    let _ = files_server.server.await;
}

#[tokio::test]
async fn downloaded_text_attachment_is_surfaced_on_the_recorded_turn() {
    let body = b"hello from slack\n".to_vec();
    let body_len = u64::try_from(body.len()).unwrap();
    let mut http = spawn_mock_http(1).await;
    let mut files_server = spawn_file_server(FileDownloadResponse::bytes("text/plain", body)).await;
    let handler = Arc::new(RecordingEchoHandler::new());
    let dispatcher = configure_dispatcher_with_media_cap(Arc::clone(&handler), http.address, 1024);
    let envelope = file_event_envelope(
        "event-downloaded-text",
        "summarize",
        &json!([file_entry(
            "text/plain",
            "notes.txt",
            &json!(body_len),
            &file_url(&files_server, "notes.txt")
        )]),
    );

    dispatch_and_await_reply(&dispatcher, &envelope).await;
    let download = timeout(TEST_TIMEOUT, files_server.downloads.recv())
        .await
        .unwrap();
    let reply = timeout(TEST_TIMEOUT, http.requests.recv())
        .await
        .unwrap()
        .unwrap();
    timeout(TEST_TIMEOUT, http.server).await.unwrap().unwrap();
    assert!(download.unwrap().path.ends_with("/notes.txt"));
    assert_eq!(reply.body["text"], "summarize");

    let turns = handler.recorded_turns();
    assert_eq!(turns.len(), 1);
    let attachments = &turns[0].downloaded_attachments;
    assert_eq!(
        attachments.len(),
        1,
        "the downloaded file must not be dropped"
    );
    let attachment = &attachments[0];
    assert_eq!(attachment.id, "F-notes.txt");
    assert_eq!(attachment.name, "notes.txt");
    assert_eq!(attachment.mimetype, "text/plain");
    assert_eq!(attachment.kind, SlackInboundFileKind::Document);
    assert_eq!(attachment.size, body_len);
    assert_eq!(attachment.sha256.len(), 64);
    assert!(
        attachment
            .sha256
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
    );
    assert_eq!(
        attachment.text_preview.as_deref(),
        Some("hello from slack\n")
    );

    files_server.server.abort();
    let _ = files_server.server.await;
}

#[tokio::test]
async fn html_file_responses_are_named_as_access_failures() {
    let mut http = spawn_mock_http(1).await;
    let mut files_server = spawn_file_server(FileDownloadResponse::bytes(
        "text/html; charset=utf-8",
        b"<html>sign in</html>".to_vec(),
    ))
    .await;
    let handler = Arc::new(RecordingEchoHandler::new());
    let dispatcher = configure_dispatcher_with_media_cap(Arc::clone(&handler), http.address, 1024);
    let envelope = file_event_envelope(
        "event-html-answer",
        "see attached",
        &json!([file_entry(
            "image/png",
            "page.png",
            &json!(512),
            &file_url(&files_server, "page.png")
        )]),
    );

    dispatch_and_await_reply(&dispatcher, &envelope).await;
    assert!(
        timeout(TEST_TIMEOUT, files_server.downloads.recv())
            .await
            .is_ok()
    );
    timeout(TEST_TIMEOUT, http.requests.recv())
        .await
        .unwrap()
        .unwrap();
    timeout(TEST_TIMEOUT, http.server).await.unwrap().unwrap();

    let turns = handler.recorded_turns();
    let text = &turns[0].text;
    assert!(
        text.contains(
            "- Slack attachment access failed for page.png: Slack returned an HTML/login \
or non-media response. This usually means a scope, auth, or file-permission problem."
        ),
        "an HTML answer must be named as an access failure: {text}"
    );
    files_server.server.abort();
    let _ = files_server.server.await;
}

#[tokio::test]
async fn file_download_redirects_are_revalidated_against_the_cdn() {
    let mut http = spawn_mock_http(1).await;
    let mut files_server = spawn_file_server(FileDownloadResponse::redirect(
        "https://evil.example.invalid/files-pri/T1/token.pdf".to_owned(),
    ))
    .await;
    let handler = Arc::new(RecordingEchoHandler::new());
    let dispatcher = configure_dispatcher_with_media_cap(Arc::clone(&handler), http.address, 1024);
    let envelope = file_event_envelope(
        "event-evil-redirect",
        "see attached",
        &json!([file_entry(
            "application/pdf",
            "token.pdf",
            &json!(512),
            &file_url(&files_server, "token.pdf")
        )]),
    );

    dispatch_and_await_reply(&dispatcher, &envelope).await;
    assert!(
        timeout(TEST_TIMEOUT, files_server.downloads.recv())
            .await
            .is_ok(),
        "the download must open before the redirect is re-validated"
    );
    timeout(TEST_TIMEOUT, http.requests.recv())
        .await
        .unwrap()
        .unwrap();
    timeout(TEST_TIMEOUT, http.server).await.unwrap().unwrap();

    // A redirect off the file CDN would exfiltrate the bot token: it is
    // refused, and the refusal is logged rather than turned into a notice.
    let turns = handler.recorded_turns();
    assert_eq!(turns.len(), 1);
    assert_eq!(turns[0].text, "see attached");
    assert!(!turns[0].text.contains("not downloaded"));
    files_server.server.abort();
    let _ = files_server.server.await;
}

struct GatedEchoHandler {
    turns: Mutex<Vec<SlackInboundTurn>>,
    started: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
    gated_envelope: String,
}

impl GatedEchoHandler {
    fn recorded_turns(&self) -> Vec<SlackInboundTurn> {
        self.turns.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl SlackTurnHandler for GatedEchoHandler {
    async fn handle_turn(&self, turn: &SlackInboundTurn) -> HermesResult<String> {
        self.turns.lock().unwrap().push(turn.clone());
        if turn.envelope_id == self.gated_envelope {
            self.started.notify_one();
            self.release.notified().await;
        }
        Ok(turn.text.clone())
    }
}

fn configure_dispatcher_with_global_budget<H>(
    handler: Arc<H>,
    http_address: SocketAddr,
    global_budget: u64,
) -> Arc<SlackSocketDispatcher>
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
    // U1/C1 and U2/C2 map to distinct ordering stripes (pinned by the
    // in-crate dispatcher tests), so turns on those sessions run
    // concurrently instead of queueing behind each other.
    let allowlist = SlackClickerAllowlist::new(["U1", "U2"]);
    let dispatcher =
        SlackSocketDispatcher::new(allowlist, BTreeMap::new(), DEFAULT_MAX_SLACK_SEEN_ENVELOPES)
            .with_native_turns(handler, delivery, BOT_USER)
            .unwrap()
            .with_global_attachment_budget(global_budget);
    Arc::new(dispatcher)
}

fn channel_files_event(
    envelope_id: &str,
    channel: &str,
    user: &str,
    text: &str,
    files: &Value,
) -> Value {
    json!({
        "envelope_id": envelope_id,
        "type": "events_api",
        "accepts_response_payload": true,
        "payload": {
            "team_id": ALLOWED_TEAM,
            "event": {
                "type": "message",
                "user": user,
                "channel": channel,
                "channel_type": "channel",
                "text": text,
                "ts": "1700000000.000300",
                "files": files
            }
        }
    })
}

async fn wait_for_recorded_turn(handler: &GatedEchoHandler, envelope_id: &str) -> SlackInboundTurn {
    timeout(TEST_TIMEOUT, async {
        loop {
            if let Some(turn) = handler
                .recorded_turns()
                .into_iter()
                .find(|turn| turn.envelope_id == envelope_id)
            {
                return turn;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap()
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn concurrent_turns_share_the_global_attachment_budget() {
    let mut http = spawn_mock_http(3).await;
    let files_server =
        spawn_file_server(FileDownloadResponse::bytes("image/png", vec![b'x'; 1536])).await;

    let started = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let handler = Arc::new(GatedEchoHandler {
        turns: Mutex::new(Vec::new()),
        started: Arc::clone(&started),
        release: Arc::clone(&release),
        gated_envelope: "event-global-a".to_owned(),
    });
    let dispatcher =
        configure_dispatcher_with_global_budget(Arc::clone(&handler), http.address, 3072);

    // Turn A's two 1536-byte files jointly saturate the 3.0 KB global
    // budget, and the gated turn keeps holding that reservation open.
    let files_a = json!([
        file_entry(
            "image/png",
            "a1.png",
            &json!(1536),
            &file_url(&files_server, "a1.png")
        ),
        file_entry(
            "image/png",
            "a2.png",
            &json!(1536),
            &file_url(&files_server, "a2.png")
        ),
    ]);
    dispatch_and_await_reply(
        &dispatcher,
        &channel_files_event("event-global-a", "C1", "U1", "first", &files_a),
    )
    .await;
    timeout(TEST_TIMEOUT, started.notified()).await.unwrap();
    let turn_a = wait_for_recorded_turn(&handler, "event-global-a").await;
    assert_eq!(turn_a.downloaded_attachments.len(), 2);
    assert_eq!(turn_a.text, "first");

    // Turn B runs concurrently on another session: the saturated global
    // budget must refuse its files with a clear notice, never a download.
    let files_b = json!([
        file_entry(
            "image/png",
            "b1.png",
            &json!(1536),
            &file_url(&files_server, "b1.png")
        ),
        file_entry(
            "image/png",
            "b2.png",
            &json!(1536),
            &file_url(&files_server, "b2.png")
        ),
    ]);
    dispatch_and_await_reply(
        &dispatcher,
        &channel_files_event("event-global-b", "C2", "U2", "second", &files_b),
    )
    .await;
    let turn_b = wait_for_recorded_turn(&handler, "event-global-b").await;
    assert!(
        turn_b.downloaded_attachments.is_empty(),
        "turn B must not download while turn A saturates the global budget"
    );
    assert_eq!(
        turn_b.text,
        "[Slack attachment notice]\n\
         - Slack attachment b1.png was not downloaded: the 3.0 KB global inbound attachment \
         budget shared across concurrent turns would be exceeded.\n\
         - Slack attachment b2.png was not downloaded: the 3.0 KB global inbound attachment \
         budget shared across concurrent turns would be exceeded.\n\n\
         second",
        "turn B must name both files with the global budget notice"
    );

    // Turn B's reply is delivered while turn A is still gated, so the two
    // turns genuinely executed concurrently against the shared budget.
    let reply_b = timeout(TEST_TIMEOUT, http.requests.recv())
        .await
        .unwrap()
        .unwrap();
    assert!(
        reply_b.body["text"]
            .as_str()
            .unwrap()
            .contains("global inbound attachment budget"),
        "turn B's delivered reply must carry the budget notice"
    );

    // Finishing turn A releases its reservation, and the next turn on the
    // same session can download again through the freed budget.
    release.notify_one();
    let reply_a = timeout(TEST_TIMEOUT, http.requests.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(reply_a.body["text"], "first");

    let files_c = json!([file_entry(
        "image/png",
        "c1.png",
        &json!(1536),
        &file_url(&files_server, "c1.png")
    )]);
    dispatch_and_await_reply(
        &dispatcher,
        &channel_files_event("event-global-c", "C1", "U1", "third", &files_c),
    )
    .await;
    let turn_c = wait_for_recorded_turn(&handler, "event-global-c").await;
    assert_eq!(
        turn_c.downloaded_attachments.len(),
        1,
        "the released global budget must be reusable by a later turn"
    );
    assert_eq!(
        turn_c.text, "third",
        "turn C must download without a budget notice"
    );
    let reply_c = timeout(TEST_TIMEOUT, http.requests.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(reply_c.body["text"], "third");

    timeout(TEST_TIMEOUT, http.server).await.unwrap().unwrap();
    files_server.server.abort();
    let _ = files_server.server.await;
}

#[tokio::test]
async fn downloaded_hostile_attachment_metadata_is_neutralized() {
    let body = b"readable file content".to_vec();
    let mut http = spawn_mock_http(1).await;
    let files_server = spawn_file_server(FileDownloadResponse::bytes(
        "application/octet-stream",
        body.clone(),
    ))
    .await;
    let handler = Arc::new(RecordingEchoHandler::new());
    let dispatcher = configure_dispatcher_with_media_cap(Arc::clone(&handler), http.address, 1024);

    // The uploader-controlled name and mimetype carry live Slack mrkdwn
    // broadcast and link directives; the download URL stays valid so the
    // download really opens and the hostile metadata really flows through.
    let files = json!([file_entry(
        "<https://evil.invalid|click>/plain",
        "<!channel> <@U123> @everyone.txt",
        &json!(u64::try_from(body.len()).unwrap()),
        &file_url(&files_server, "hostile.txt")
    )]);
    dispatch_and_await_reply(
        &dispatcher,
        &file_event_envelope("event-hostile-meta", "summarize the attachment", &files),
    )
    .await;
    let reply = timeout(TEST_TIMEOUT, http.requests.recv())
        .await
        .unwrap()
        .unwrap();
    timeout(TEST_TIMEOUT, http.server).await.unwrap().unwrap();
    assert_eq!(reply.body["text"], "summarize the attachment");

    let turns = handler.recorded_turns();
    assert_eq!(turns.len(), 1);
    let attachment = turns[0]
        .downloaded_attachments
        .last()
        .expect("the hostile file must download successfully");
    assert_eq!(attachment.name, "[!channel] [_U123] _everyone.txt");
    assert_eq!(attachment.mimetype, "[https://evil.invalid|click]/plain");
    assert_eq!(
        attachment.size,
        u64::try_from(body.len()).unwrap(),
        "neutralization must not change the real byte count"
    );
    assert_eq!(
        attachment.text_preview.as_deref(),
        Some("readable file content")
    );
    assert_eq!(
        turns[0].text, "summarize the attachment",
        "a successful download must not add a notice"
    );
    files_server.server.abort();
    let _ = files_server.server.await;
}
