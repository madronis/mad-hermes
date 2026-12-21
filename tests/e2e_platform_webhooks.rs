#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

//! Real-subprocess binary E2E checks for native WhatsApp and Microsoft Graph
//! platform webhooks served by `hermes gateway serve`.
//!
//! Each test runs the compiled `hermes` binary against an isolated `HERMES_HOME`
//! with an on-disk SQLite `state.db`, verifies fail-closed authentication and
//! authenticated dispatch against a loopback mock OpenAI-compatible endpoint,
//! and proves replay deduplication survives a full process restart.

use std::error::Error;
use std::fmt::Write as _;
use std::net::{SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use hermes_security::Redactor;
use hermes_storage::{StateStore, WebhookEventClaim};
use serde_json::{Value, json};
use tempfile::tempdir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::process::{Child, Command};
use tokio::task::JoinHandle;

type TestResult<T> = Result<T, Box<dyn Error>>;

const WHATSAPP_APP_SECRET: &str = "wa-e2e-app-secret";
const WHATSAPP_VERIFY_TOKEN: &str = "wa-e2e-verify";
const WHATSAPP_PHONE_NUMBER_ID: &str = "15550001111";
const MSGRAPH_CLIENT_STATE: &str = "ms-e2e-client-state";
const MSGRAPH_TENANT_ID: &str = "tenant-e2e";
const WHATSAPP_WEBHOOK_PATH: &str = "/webhooks/whatsapp";
const MSGRAPH_WEBHOOK_PATH: &str = "/webhooks/msgraph";
const ALLOW_BOTH: &str = "    - \"whatsapp:15550001\"\n    - \"msgraph:user-1\"\n";
const WHATSAPP_EVENT_ID: &str = "wamid.wave37-e2e";
const MSGRAPH_EVENT_ID: &str = "teams-message-wave37-e2e";
const WHATSAPP_PROMPT: &str = "hello from the wave37 whatsapp binary harness";
const MSGRAPH_PROMPT: &str = "hello from the wave37 msgraph binary harness";
const WHATSAPP_REPLY: &str = "wave37-whatsapp-binary-reply";
const MSGRAPH_REPLY: &str = "wave37-msgraph-binary-reply";
const GATEWAY_ENVS: &[(&str, &str)] = &[
    ("WHATSAPP_APP_SECRET", WHATSAPP_APP_SECRET),
    ("WHATSAPP_VERIFY_TOKEN", WHATSAPP_VERIFY_TOKEN),
    ("WHATSAPP_PHONE_NUMBER_ID", WHATSAPP_PHONE_NUMBER_ID),
    ("MSGRAPH_CLIENT_STATE", MSGRAPH_CLIENT_STATE),
    ("MSGRAPH_TENANT_ID", MSGRAPH_TENANT_ID),
];

/// Loopback OpenAI-compatible endpoint: `(address, request_count, server)`.
struct MockLlm(SocketAddr, Arc<AtomicUsize>, JoinHandle<()>);

impl MockLlm {
    async fn spawn(reply: &'static str) -> TestResult<Self> {
        let requests = Arc::new(AtomicUsize::new(0));
        let app = Router::new()
            .route("/v1/chat/completions", post(mock_chat_completions))
            .with_state((Arc::clone(&requests), reply));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Ok(Self(address, requests, server))
    }

    fn request_count(&self) -> usize {
        self.1.load(Ordering::SeqCst)
    }
}

impl Drop for MockLlm {
    fn drop(&mut self) {
        self.2.abort();
    }
}

async fn mock_chat_completions(
    State((requests, reply)): State<(Arc<AtomicUsize>, &'static str)>,
) -> Json<Value> {
    requests.fetch_add(1, Ordering::SeqCst);
    Json(json!({
        "id": "chatcmpl-wave37",
        "object": "chat.completion",
        "model": "local-model",
        "choices": [{"index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": reply}}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}
    }))
}

/// Real `hermes gateway serve` child: `(child, address, stderr_path)`.
struct GatewayProcess(Option<Child>, SocketAddr, PathBuf);

impl GatewayProcess {
    async fn spawn(home: &Path, workspace: &Path) -> TestResult<Self> {
        let port = free_port()?;
        let address = SocketAddr::from(([127, 0, 0, 1], port));
        let stderr_path = workspace.join(format!("gateway-{port}.stderr"));
        let flag = format!("--port={port}");
        let args = ["gateway", "serve", "--bind", "127.0.0.1", &flag];
        let mut command = Command::new(env!("CARGO_BIN_EXE_hermes"));
        command
            .args(args)
            .current_dir(workspace)
            .env_clear()
            .env("HOME", workspace)
            .env("HERMES_HOME", home)
            .env("NO_COLOR", "1")
            .envs(GATEWAY_ENVS.iter().copied())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::from(std::fs::File::create(&stderr_path)?));
        let mut gateway = Self(Some(command.spawn()?), address, stderr_path);
        gateway.wait_ready().await?;
        Ok(gateway)
    }

    async fn wait_ready(&mut self) -> TestResult<()> {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
        loop {
            let child = self.0.as_mut().ok_or("gateway child missing")?;
            if let Some(status) = child.try_wait()? {
                return Err(self.exit_error(&format!("gateway exited before ready ({status})")));
            }
            let health = http_get(self.1, "/healthz").await;
            let ready = http_get(self.1, "/readyz").await;
            if matches!(health, Ok((200, _))) && matches!(ready, Ok((200, _))) {
                return Ok(());
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(self.exit_error("gateway was not ready within 60s"));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    fn exit_error(&self, message: &str) -> Box<dyn Error> {
        let stderr = std::fs::read_to_string(&self.2).unwrap_or_default();
        format!("{message}\nstderr:\n{stderr}").into()
    }

    /// Send SIGTERM and require a clean, successful process exit.
    async fn stop(mut self) -> TestResult<()> {
        #[cfg(unix)]
        {
            let child = self.0.as_ref().ok_or("missing gateway pid")?;
            let pid = child.id().ok_or("missing gateway pid")?;
            let mut kill = Command::new("kill");
            let signal = kill.arg("-TERM").arg(pid.to_string()).status().await?;
            assert!(signal.success(), "failed to SIGTERM pid {pid}");
        }
        #[cfg(not(unix))]
        if let Some(child) = self.0.as_mut() {
            child.start_kill()?;
        }
        let waited = {
            let child = self.0.as_mut().ok_or("gateway child missing")?;
            tokio::time::timeout(Duration::from_secs(20), child.wait())
        };
        let status = waited.await??;
        self.0 = None;
        let stderr = std::fs::read_to_string(&self.2).unwrap_or_default();
        let failure = format!("gateway exited with {status}\nstderr:\n{stderr}");
        #[cfg(unix)]
        assert!(status.success(), "{failure}");
        #[cfg(not(unix))]
        let _ = failure;
        Ok(())
    }
}

impl Drop for GatewayProcess {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.start_kill();
        }
    }
}

struct RestartCase {
    platform: &'static str,
    event_id: &'static str,
    prompt: &'static str,
    reply: &'static str,
    allow_yaml: &'static str,
    payload: String,
    headers: Vec<(&'static str, String)>,
}

async fn run_restart_dedup(case: &RestartCase) -> TestResult<()> {
    let llm = MockLlm::spawn(case.reply).await?;
    let dir = tempdir()?;
    let home = dir.path().join("home");
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&home)?;
    std::fs::create_dir_all(&workspace)?;
    write_config(&home, llm.0.port(), case.allow_yaml)?;
    let path = format!("/webhooks/{}", case.platform);

    for replay in [false, true] {
        let gateway = GatewayProcess::spawn(&home, &workspace).await?;
        let (status, body) = http_post(gateway.1, &path, &case.headers, &case.payload).await?;
        assert_eq!(status, 200, "{body}");
        let value: Value = serde_json::from_str(&body)?;
        if replay {
            assert_eq!(value["duplicate"], true);
            assert_eq!(value["outcome"], "duplicate");
        } else {
            assert_eq!(value["outcome"], "accepted");
            assert_eq!(value["response"], case.reply);
        }
        assert_eq!(llm.request_count(), 1);
        gateway.stop().await?;
        assert_persisted(&home, case)?;
    }
    Ok(())
}

#[tokio::test]
async fn binary_whatsapp_and_msgraph_fail_closed_with_401() -> TestResult<()> {
    let dir = tempdir()?;
    let home = dir.path().join("home");
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&home)?;
    std::fs::create_dir_all(&workspace)?;
    write_config(&home, free_port()?, ALLOW_BOTH)?;

    let gateway = GatewayProcess::spawn(&home, &workspace).await?;
    let addr = gateway.1;
    let challenge = format!(
        "{WHATSAPP_WEBHOOK_PATH}?hub.mode=subscribe&hub.verify_token={WHATSAPP_VERIFY_TOKEN}&hub.challenge=wave37-challenge"
    );
    let (status, body) = http_get(addr, &challenge).await?;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body, "wave37-challenge");

    let wa_body = whatsapp_payload(WHATSAPP_EVENT_ID, WHATSAPP_PROMPT);
    let (status, body) = http_post(addr, WHATSAPP_WEBHOOK_PATH, &[], &wa_body).await?;
    assert_eq!(status, 401, "{body}");
    let zeros = "0".repeat(64);
    let bad_sig = [("x-hub-signature-256", format!("sha256={zeros}"))];
    let (status, body) = http_post(addr, WHATSAPP_WEBHOOK_PATH, &bad_sig, &wa_body).await?;
    assert_eq!(status, 401, "{body}");

    let bad_state = msgraph_payload(MSGRAPH_EVENT_ID, MSGRAPH_PROMPT, "wrong-client-state");
    let (status, body) = http_post(addr, MSGRAPH_WEBHOOK_PATH, &[], &bad_state).await?;
    assert_eq!(status, 401, "{body}");
    let missing_state = json!({"value": [{"tenantId": MSGRAPH_TENANT_ID, "resourceData": {
        "id": MSGRAPH_EVENT_ID, "chatId": "19:wave37-thread.tacv2",
        "from": {"user": {"id": "user-1"}},
        "body": {"contentType": "text", "content": MSGRAPH_PROMPT}}}]})
    .to_string();
    let (status, body) = http_post(addr, MSGRAPH_WEBHOOK_PATH, &[], &missing_state).await?;
    assert_eq!(status, 401, "{body}");
    gateway.stop().await?;

    let store = StateStore::open(&home.join("state.db"))?;
    assert_eq!(store.count_sessions()?, 0);
    let now = now_unix()?;
    for (platform, event_id) in [
        ("whatsapp", WHATSAPP_EVENT_ID),
        ("msgraph", MSGRAPH_EVENT_ID),
    ] {
        let claim = store.claim_webhook_event(platform, event_id, now, 86_400)?;
        let is_new = matches!(claim, WebhookEventClaim::Claimed);
        assert!(is_new, "unexpected {platform} ledger row for {event_id}");
        assert!(store.release_webhook_event(platform, event_id)?);
    }
    Ok(())
}

#[tokio::test]
async fn binary_whatsapp_webhook_dispatches_and_dedups_across_restart() -> TestResult<()> {
    let payload = whatsapp_payload(WHATSAPP_EVENT_ID, WHATSAPP_PROMPT);
    let digest = hmac_sha256_hex(WHATSAPP_APP_SECRET, &payload)?;
    let signature = format!("sha256={digest}");
    run_restart_dedup(&RestartCase {
        platform: "whatsapp",
        event_id: WHATSAPP_EVENT_ID,
        prompt: WHATSAPP_PROMPT,
        reply: WHATSAPP_REPLY,
        allow_yaml: "    - \"whatsapp:15550001\"\n",
        payload,
        headers: vec![("x-hub-signature-256", signature)],
    })
    .await
}

#[tokio::test]
async fn binary_msgraph_webhook_dispatches_and_dedups_across_restart() -> TestResult<()> {
    let payload = msgraph_payload(MSGRAPH_EVENT_ID, MSGRAPH_PROMPT, MSGRAPH_CLIENT_STATE);
    run_restart_dedup(&RestartCase {
        platform: "msgraph",
        event_id: MSGRAPH_EVENT_ID,
        prompt: MSGRAPH_PROMPT,
        reply: MSGRAPH_REPLY,
        allow_yaml: "    - \"msgraph:user-1\"\n",
        payload,
        headers: Vec::new(),
    })
    .await
}

fn write_config(home: &Path, llm_port: u16, allow_yaml: &str) -> TestResult<()> {
    let config = format!(
        "provider: local\nmodel: local-model\nbase_url: \"http://127.0.0.1:{llm_port}/v1\"\n\
         display:\n  streaming: false\nsecurity:\n  allow_private_urls: true\n\
         toolsets:\n  enabled:\n    - filesystem\ngateway:\n  allow_from:\n{allow_yaml}"
    );
    std::fs::write(home.join("config.yaml"), config)?;
    Ok(())
}

fn whatsapp_payload(event_id: &str, prompt: &str) -> String {
    json!({
        "object": "whatsapp_business_account",
        "entry": [{"changes": [{"value": {
            "metadata": {"phone_number_id": WHATSAPP_PHONE_NUMBER_ID},
            "messages": [{"from": "15550001", "id": event_id, "timestamp": "1700000000",
                "text": {"body": prompt}, "type": "text"}]
        }}]}]
    })
    .to_string()
}

fn msgraph_payload(event_id: &str, prompt: &str, client_state: &str) -> String {
    json!({"value": [{
        "subscriptionId": "subscription-wave37",
        "clientState": client_state,
        "tenantId": MSGRAPH_TENANT_ID,
        "resourceData": {
            "id": event_id,
            "chatId": "19:wave37-thread.tacv2",
            "chatType": "groupChat",
            "from": {"user": {"id": "user-1"}},
            "body": {"contentType": "text", "content": prompt}
        }
    }]})
    .to_string()
}

fn assert_persisted(home: &Path, case: &RestartCase) -> TestResult<()> {
    let store = StateStore::open(&home.join("state.db"))?;
    assert_eq!(store.count_sessions()?, 1);
    let sessions = store.list_sessions(16, 0)?;
    assert_eq!(sessions.len(), 1);
    let messages = store.load_messages(&sessions[0].id)?;
    assert!(messages.iter().any(|line| line.content == case.prompt));
    assert!(messages.iter().any(|line| line.content == case.reply));
    let platform = case.platform;
    let claim = store.claim_webhook_event(platform, case.event_id, now_unix()?, 86_400)?;
    let duplicate = matches!(claim, WebhookEventClaim::Duplicate);
    assert!(duplicate, "missing {platform} ledger row");
    Ok(())
}

fn hmac_sha256_hex(secret: &str, message: &str) -> TestResult<String> {
    const BLOCK: usize = 64;
    let mut key = [0_u8; BLOCK];
    if secret.len() > BLOCK {
        let digest = decode_hex(&Redactor::sha256_hex(secret.as_bytes()))?;
        key[..digest.len()].copy_from_slice(&digest);
    } else {
        key[..secret.len()].copy_from_slice(secret.as_bytes());
    }
    let mut inner = Vec::with_capacity(BLOCK + message.len());
    let mut outer = Vec::with_capacity(BLOCK + 32);
    inner.extend(key.iter().copied().map(|byte| byte ^ 0x36));
    outer.extend(key.iter().copied().map(|byte| byte ^ 0x5c));
    inner.extend_from_slice(message.as_bytes());
    outer.extend_from_slice(&decode_hex(&Redactor::sha256_hex(&inner))?);
    Ok(Redactor::sha256_hex(&outer))
}

fn decode_hex(hex_digest: &str) -> TestResult<Vec<u8>> {
    let mut decoded = Vec::with_capacity(hex_digest.len() / 2);
    let (pairs, _) = hex_digest.as_bytes().as_chunks::<2>();
    for pair in pairs {
        decoded.push(u8::from_str_radix(std::str::from_utf8(pair)?, 16)?);
    }
    Ok(decoded)
}

async fn http_get(address: SocketAddr, path: &str) -> TestResult<(u16, String)> {
    http_request(address, "GET", path, &[], None).await
}

async fn http_post(
    address: SocketAddr,
    path: &str,
    headers: &[(&'static str, String)],
    body: &str,
) -> TestResult<(u16, String)> {
    http_request(address, "POST", path, headers, Some(body)).await
}

async fn http_request(
    address: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&'static str, String)],
    body: Option<&str>,
) -> TestResult<(u16, String)> {
    let connect = TcpStream::connect(address);
    let mut stream = tokio::time::timeout(Duration::from_secs(5), connect).await??;
    let mut request =
        format!("{method} {path} HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\n");
    for (name, value) in headers {
        let _ = write!(request, "{name}: {value}\r\n");
    }
    let length = body.map_or(0, str::len);
    let _ = write!(request, "Content-Length: {length}\r\n\r\n");
    request.push_str(body.unwrap_or_default());
    let raw = tokio::time::timeout(Duration::from_secs(30), async {
        stream.write_all(request.as_bytes()).await?;
        let mut buffer = Vec::new();
        stream.read_to_end(&mut buffer).await?;
        Ok::<Vec<u8>, std::io::Error>(buffer)
    })
    .await??;
    let decoded = String::from_utf8(raw)?;
    let marker = "\r\n\r\n";
    let (head, body_text) = decoded
        .split_once(marker)
        .ok_or("malformed HTTP response")?;
    let mut parts = head.split_whitespace();
    let code = parts.nth(1).ok_or("malformed HTTP status line")?;
    Ok((code.parse::<u16>()?, body_text.to_owned()))
}

fn free_port() -> TestResult<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}

fn now_unix() -> TestResult<i64> {
    let seconds = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    Ok(i64::try_from(seconds)?)
}
