#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

//! Real-subprocess binary E2E checks for native platform webhooks served by
//! `hermes gateway serve`.
//!
//! Each test runs the compiled `hermes` binary against an isolated `HERMES_HOME`
//! with an on-disk SQLite `state.db`, verifies fail-closed authentication and
//! authenticated dispatch against a loopback mock OpenAI-compatible endpoint,
//! and proves replay deduplication survives a full process restart.

use std::collections::BTreeSet;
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
use tempfile::{TempDir, tempdir};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::process::{Child, Command};
use tokio::task::JoinHandle;

type TestResult<T> = Result<T, Box<dyn Error>>;

const GATEWAY_SPAWN_ATTEMPTS: usize = 5;
const GATEWAY_BEARER_ENV: &str = "HERMES_GATEWAY_BEARER_TOKEN";
const PORT_COLLISION_MARKER: &str = "gateway port collision";
static NEXT_GATEWAY_ID: AtomicUsize = AtomicUsize::new(0);
const WEBHOOK_LEASE_SECS: i64 = 86_400;

const WHATSAPP_APP_SECRET: &str = "wa-e2e-app-secret";
const WHATSAPP_VERIFY_TOKEN: &str = "wa-e2e-verify";
const WHATSAPP_PHONE_NUMBER_ID: &str = "15550001111";
const MSGRAPH_CLIENT_STATE: &str = "ms-e2e-client-state";
const MSGRAPH_TENANT_ID: &str = "tenant-e2e";
const WHATSAPP_WEBHOOK_PATH: &str = "/webhooks/whatsapp";
const MSGRAPH_WEBHOOK_PATH: &str = "/webhooks/msgraph";
const ALLOW_BOTH: &str = "    - \"whatsapp:15550001\"\n    - \"msgraph:user-1\"\n";
const WHATSAPP_EVENT_ID: &str = "wamid.e2e-binary-event";
const MSGRAPH_EVENT_ID: &str = "teams-message-e2e-binary-event";
const WHATSAPP_PROMPT: &str = "whatsapp binary e2e prompt";
const MSGRAPH_PROMPT: &str = "msgraph binary e2e prompt";
const WHATSAPP_REPLY: &str = "whatsapp-binary-e2e-reply";
const MSGRAPH_REPLY: &str = "msgraph-binary-e2e-reply";

const LINE_CHANNEL_SECRET: &str = "line-e2e-channel-secret";
const LINE_CHANNEL_ACCESS_TOKEN: &str = "line-e2e-access-token";
const LINE_USER_ID: &str = "Ue2elineuser";
const LINE_EVENT_ID: &str = "line-e2e-event-1";
const LINE_WEBHOOK_PATH: &str = "/webhooks/line";
const LINE_PROMPT: &str = "line binary e2e prompt";
const LINE_REPLY: &str = "line-binary-e2e-reply";
const LINE_ALLOW: &str = "    - \"line:Ue2elineuser\"\n";

const EMAIL_WEBHOOK_TOKEN: &str = "email-e2e-webhook-token";
const EMAIL_SENDER: &str = "sender@example.invalid";
const EMAIL_MESSAGE_ID: &str = "email-e2e-message-1";
const EMAIL_WEBHOOK_PATH: &str = "/webhooks/email";
const EMAIL_PROMPT: &str = "email binary e2e prompt";
const EMAIL_REPLY: &str = "email-binary-e2e-reply";
const EMAIL_ALLOW: &str = "    - \"email:sender@example.invalid\"\n";

const HOME_ASSISTANT_WEBHOOK_TOKEN: &str = "home-assistant-e2e-webhook-token";
const HOME_ASSISTANT_USER_ID: &str = "user_e2e";
const HOME_ASSISTANT_KITCHEN_ENTITY: &str = "light.kitchen";
const HOME_ASSISTANT_GARAGE_ENTITY: &str = "switch.garage";
const HOME_ASSISTANT_APPROVAL_EVENT_ID: &str = "ha-e2e-approval-1";
const HOME_ASSISTANT_KITCHEN_EVENT_ID: &str = "ha-e2e-kitchen-1";
const HOME_ASSISTANT_GARAGE_EVENT_ID: &str = "ha-e2e-garage-1";
const HOME_ASSISTANT_WEBHOOK_PATH: &str = "/webhooks/home_assistant";
const HOME_ASSISTANT_KITCHEN_PROMPT: &str = "home assistant kitchen e2e prompt";
const HOME_ASSISTANT_GARAGE_PROMPT: &str = "home assistant garage e2e prompt";
const HOME_ASSISTANT_REPLY: &str = "home-assistant-binary-e2e-reply";
const HOME_ASSISTANT_ALLOW: &str = "    - \"home_assistant:user_e2e\"\n";

const GATEWAY_ENVS: &[(&str, &str)] = &[
    ("WHATSAPP_APP_SECRET", WHATSAPP_APP_SECRET),
    ("WHATSAPP_VERIFY_TOKEN", WHATSAPP_VERIFY_TOKEN),
    ("WHATSAPP_PHONE_NUMBER_ID", WHATSAPP_PHONE_NUMBER_ID),
    ("MSGRAPH_CLIENT_STATE", MSGRAPH_CLIENT_STATE),
    ("MSGRAPH_TENANT_ID", MSGRAPH_TENANT_ID),
];
const LINE_ENVS: &[(&str, &str)] = &[
    ("LINE_CHANNEL_SECRET", LINE_CHANNEL_SECRET),
    ("LINE_CHANNEL_ACCESS_TOKEN", LINE_CHANNEL_ACCESS_TOKEN),
];
const EMAIL_ENVS_UNTRUSTED: &[(&str, &str)] = &[("EMAIL_WEBHOOK_TOKEN", EMAIL_WEBHOOK_TOKEN)];
const EMAIL_ENVS_TRUSTED: &[(&str, &str)] = &[
    ("EMAIL_WEBHOOK_TOKEN", EMAIL_WEBHOOK_TOKEN),
    ("EMAIL_TRUST_FROM_HEADER", "true"),
];
const HOME_ASSISTANT_ENVS: &[(&str, &str)] =
    &[("HOME_ASSISTANT_WEBHOOK_TOKEN", HOME_ASSISTANT_WEBHOOK_TOKEN)];
const PLATFORM_CLI_ENVS: &[(&str, &str)] = &[
    ("SIGNAL_HTTP_URL", "https://signal.example.org"),
    ("SIGNAL_ACCOUNT", "+15550001000"),
    ("WHATSAPP_PHONE_NUMBER_ID", WHATSAPP_PHONE_NUMBER_ID),
    ("WHATSAPP_ACCESS_TOKEN", "wa-e2e-access-token"),
    ("WHATSAPP_APP_SECRET", WHATSAPP_APP_SECRET),
    ("WHATSAPP_VERIFY_TOKEN", WHATSAPP_VERIFY_TOKEN),
    ("MSGRAPH_TENANT_ID", MSGRAPH_TENANT_ID),
    ("MSGRAPH_ACCESS_TOKEN", "ms-e2e-access-token"),
    ("MSGRAPH_CLIENT_STATE", MSGRAPH_CLIENT_STATE),
    ("LINE_CHANNEL_SECRET", LINE_CHANNEL_SECRET),
    ("LINE_CHANNEL_ACCESS_TOKEN", LINE_CHANNEL_ACCESS_TOKEN),
    ("EMAIL_WEBHOOK_TOKEN", EMAIL_WEBHOOK_TOKEN),
    ("HOME_ASSISTANT_WEBHOOK_TOKEN", HOME_ASSISTANT_WEBHOOK_TOKEN),
];
const GATEWAY_PLATFORM_NAMES: [&str; 23] = [
    "telegram",
    "discord",
    "slack",
    "whatsapp",
    "msgraph",
    "webhook",
    "ntfy",
    "matrix",
    "mattermost",
    "signal",
    "line",
    "bluebubbles",
    "email",
    "home_assistant",
    "feishu",
    "wecom",
    "weixin",
    "qq",
    "sms",
    "google_chat",
    "dingtalk",
    "irc",
    "simplex",
];

/// Loopback OpenAI-compatible endpoint.
struct MockLlm {
    address: SocketAddr,
    requests: Arc<AtomicUsize>,
    server: JoinHandle<()>,
}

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
        Ok(Self {
            address,
            requests,
            server,
        })
    }

    fn address(&self) -> SocketAddr {
        self.address
    }

    fn request_count(&self) -> usize {
        self.requests.load(Ordering::SeqCst)
    }
}

impl Drop for MockLlm {
    fn drop(&mut self) {
        self.server.abort();
    }
}

async fn mock_chat_completions(
    State((requests, reply)): State<(Arc<AtomicUsize>, &'static str)>,
) -> Json<Value> {
    requests.fetch_add(1, Ordering::SeqCst);
    Json(json!({
        "id": "chatcmpl-e2e",
        "object": "chat.completion",
        "model": "local-model",
        "choices": [{"index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": reply}}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}
    }))
}

/// Isolated `HERMES_HOME` and process working directory.
struct TestHome {
    _directory: TempDir,
    home: PathBuf,
    workspace: PathBuf,
}

impl TestHome {
    fn new(llm_port: u16, allow_yaml: &str) -> TestResult<Self> {
        let directory = tempdir()?;
        let home = directory.path().join("home");
        let workspace = directory.path().join("workspace");
        std::fs::create_dir_all(&home)?;
        std::fs::create_dir_all(&workspace)?;
        write_config(&home, llm_port, allow_yaml)?;
        Ok(Self {
            _directory: directory,
            home,
            workspace,
        })
    }
}

/// Bearer token unique to one spawned gateway instance.
///
/// A port plus a per-process counter can still repeat when two independently
/// spawned test binaries pick the same port, so the process id and a nanosecond
/// wall-clock stamp are mixed in as well; a collision would let a readiness
/// probe accept a foreign listener.
fn unique_gateway_token(port: u16) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos());
    format!(
        "e2e-gw-token-{}-{port}-{nanos}-{}",
        std::process::id(),
        NEXT_GATEWAY_ID.fetch_add(1, Ordering::SeqCst)
    )
}

/// Real `hermes gateway serve` child with a bounded fresh-port retry loop.
struct GatewayProcess {
    child: Option<Child>,
    address: SocketAddr,
    stderr_path: PathBuf,
    bearer_token: String,
}

#[cfg(windows)]
fn preserve_windows_runtime_env(command: &mut Command) {
    for name in ["SystemRoot", "WINDIR", "COMSPEC", "TEMP", "TMP"] {
        if let Some(value) = std::env::var_os(name) {
            command.env(name, value);
        }
    }
}

impl GatewayProcess {
    async fn spawn(home: &TestHome) -> TestResult<Self> {
        Self::spawn_with_env(home, GATEWAY_ENVS).await
    }

    async fn spawn_with_env(home: &TestHome, envs: &[(&str, &str)]) -> TestResult<Self> {
        let mut last_collision = None;
        for _ in 0..GATEWAY_SPAWN_ATTEMPTS {
            match Self::spawn_once(home, envs).await {
                Ok(gateway) => return Ok(gateway),
                Err(error) if is_spawn_port_collision(error.as_ref()) => {
                    last_collision = Some(error);
                }
                Err(error) => return Err(error),
            }
        }
        match last_collision {
            Some(error) => Err(error),
            None => Err("gateway did not start after repeated port allocation".into()),
        }
    }

    async fn spawn_once(home: &TestHome, envs: &[(&str, &str)]) -> TestResult<Self> {
        let port = free_port()?;
        let address = SocketAddr::from(([127, 0, 0, 1], port));
        let stderr_path = home.workspace.join(format!("gateway-{port}.stderr"));
        let flag = format!("--port={port}");
        let args = ["gateway", "serve", "--bind", "127.0.0.1", flag.as_str()];
        // Every instance gets a unique bearer token so a readiness probe can
        // prove the listener on `port` is ours even when another parallel test
        // raced us to the same port after `free_port` released it.
        let env_token = envs
            .iter()
            .find_map(|(key, value)| (*key == GATEWAY_BEARER_ENV).then_some((*value).to_owned()));
        let inject_token = env_token.is_none();
        let bearer_token = env_token.unwrap_or_else(|| unique_gateway_token(port));
        let mut command = Command::new(env!("CARGO_BIN_EXE_hermes"));
        command.args(args).current_dir(&home.workspace).env_clear();
        #[cfg(windows)]
        preserve_windows_runtime_env(&mut command);
        command
            .env("HOME", &home.workspace)
            .env("HERMES_HOME", &home.home)
            .env("NO_COLOR", "1")
            .envs(envs.iter().copied())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::from(std::fs::File::create(&stderr_path)?));
        if inject_token {
            command.env(GATEWAY_BEARER_ENV, &bearer_token);
        }
        let mut gateway = Self {
            child: Some(command.spawn()?),
            address,
            stderr_path,
            bearer_token,
        };
        if let Err(error) = gateway.wait_ready().await {
            gateway.kill_and_wait().await;
            return Err(error);
        }
        Ok(gateway)
    }

    async fn wait_ready(&mut self) -> TestResult<()> {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
        loop {
            let child = self.child.as_mut().ok_or("gateway child missing")?;
            if let Some(status) = child.try_wait()? {
                return Err(self.exit_error(&format!("gateway exited before ready ({status})")));
            }
            let health = http_get(self.address, "/healthz").await;
            let ready = http_get(self.address, "/readyz").await;
            if matches!(health, Ok((200, _))) && matches!(ready, Ok((200, _))) {
                let authorization = bearer_header(&self.bearer_token);
                match http_get_with_headers(self.address, "/api/mode", &[authorization]).await {
                    Ok((200, _)) => return Ok(()),
                    Ok((status, _)) => {
                        // Healthy responses without our unique token mean a
                        // different process won the port race.
                        return Err(format!(
                            "{PORT_COLLISION_MARKER}: authenticated probe returned {status}"
                        )
                        .into());
                    }
                    Err(_) => {}
                }
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(self.exit_error("gateway was not ready within 60s"));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    fn read_stderr(&self) -> String {
        std::fs::read_to_string(&self.stderr_path).unwrap_or_default()
    }

    fn exit_error(&self, message: &str) -> Box<dyn Error> {
        let stderr = self.read_stderr();
        format!("{message}\nstderr:\n{stderr}").into()
    }

    async fn kill_and_wait(&mut self) {
        let Some(mut child) = self.child.take() else {
            return;
        };
        let _ = child.start_kill();
        let _ = tokio::time::timeout(Duration::from_secs(5), child.wait()).await;
    }

    /// Send SIGTERM and require a clean, successful process exit.
    async fn stop(mut self) -> TestResult<()> {
        #[cfg(unix)]
        {
            let child = self.child.as_ref().ok_or("missing gateway pid")?;
            let pid = child.id().ok_or("missing gateway pid")?;
            let mut kill = Command::new("kill");
            let signal = kill.arg("-TERM").arg(pid.to_string()).status().await?;
            if !signal.success() {
                return Err(format!("failed to SIGTERM pid {pid}").into());
            }
        }
        #[cfg(not(unix))]
        if let Some(child) = self.child.as_mut() {
            child.start_kill()?;
        }
        let waited = {
            let child = self.child.as_mut().ok_or("gateway child missing")?;
            tokio::time::timeout(Duration::from_secs(20), child.wait())
        };
        let status = waited.await??;
        self.child = None;
        let stderr = self.read_stderr();
        let failure = format!("gateway exited with {status}\nstderr:\n{stderr}");
        #[cfg(unix)]
        if !status.success() {
            return Err(failure.into());
        }
        #[cfg(not(unix))]
        let _ = failure;
        Ok(())
    }
}

impl Drop for GatewayProcess {
    fn drop(&mut self) {
        if let Some(child) = self.child.as_mut() {
            let _ = child.start_kill();
        }
    }
}

fn is_address_in_use_error(error: &(dyn Error + 'static)) -> bool {
    let detail = error.to_string().to_ascii_lowercase();
    ["address already in use", "eaddrinuse", "addrinuse"]
        .iter()
        .any(|needle| detail.contains(needle))
}

fn is_spawn_port_collision(error: &(dyn Error + 'static)) -> bool {
    is_address_in_use_error(error) || error.to_string().contains(PORT_COLLISION_MARKER)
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
    let home = TestHome::new(llm.address().port(), case.allow_yaml)?;
    let path = format!("/webhooks/{}", case.platform);

    for replay in [false, true] {
        let gateway = GatewayProcess::spawn(&home).await?;
        let (status, body) =
            http_post(gateway.address, &path, &case.headers, &case.payload).await?;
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
        assert_persisted(&home.home, case)?;
    }
    Ok(())
}

struct WebhookDispatchCase<'a> {
    platform: &'a str,
    event_id: &'a str,
    path: &'a str,
    prompt: &'a str,
    reply: &'a str,
    payload: &'a str,
    headers: &'a [(&'static str, String)],
}

async fn run_dispatch_and_replay(
    llm: &MockLlm,
    home: &TestHome,
    envs: &[(&str, &str)],
    case: &WebhookDispatchCase<'_>,
) -> TestResult<()> {
    let gateway = GatewayProcess::spawn_with_env(home, envs).await?;
    let (status, body) = http_post(gateway.address, case.path, case.headers, case.payload).await?;
    assert_eq!(status, 200, "{body}");
    let value: Value = serde_json::from_str(&body)?;
    assert_eq!(value["outcome"], "accepted", "{body}");
    assert_eq!(value["response"], case.reply, "{body}");
    gateway.stop().await?;
    assert_eq!(llm.request_count(), 1);
    assert_single_session_with(&home.home, case.prompt, case.reply)?;
    assert_webhook_duplicate(&home.home, case.platform, case.event_id)?;

    let gateway = GatewayProcess::spawn_with_env(home, envs).await?;
    let (status, body) = http_post(gateway.address, case.path, case.headers, case.payload).await?;
    assert_eq!(status, 200, "{body}");
    let value: Value = serde_json::from_str(&body)?;
    assert_eq!(value["duplicate"], true, "{body}");
    assert_eq!(value["outcome"], "duplicate", "{body}");
    assert_eq!(llm.request_count(), 1);
    gateway.stop().await?;
    assert_single_session_with(&home.home, case.prompt, case.reply)?;
    assert_webhook_duplicate(&home.home, case.platform, case.event_id)?;
    Ok(())
}

#[tokio::test]
async fn binary_whatsapp_and_msgraph_fail_closed_with_401() -> TestResult<()> {
    let llm = MockLlm::spawn(WHATSAPP_REPLY).await?;
    let home = TestHome::new(llm.address().port(), ALLOW_BOTH)?;

    let gateway = GatewayProcess::spawn(&home).await?;
    let addr = gateway.address;
    let challenge = format!(
        "{WHATSAPP_WEBHOOK_PATH}?hub.mode=subscribe&hub.verify_token={WHATSAPP_VERIFY_TOKEN}&hub.challenge=e2e-challenge"
    );
    let (status, body) = http_get(addr, &challenge).await?;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body, "e2e-challenge");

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
        "id": MSGRAPH_EVENT_ID, "chatId": "19:e2e-thread.tacv2",
        "from": {"user": {"id": "user-1"}},
        "body": {"contentType": "text", "content": MSGRAPH_PROMPT}}}]})
    .to_string();
    let (status, body) = http_post(addr, MSGRAPH_WEBHOOK_PATH, &[], &missing_state).await?;
    assert_eq!(status, 401, "{body}");
    assert_eq!(llm.request_count(), 0);
    gateway.stop().await?;

    assert_no_sessions_or_claims(&home.home, "whatsapp", WHATSAPP_EVENT_ID)?;
    assert_no_sessions_or_claims(&home.home, "msgraph", MSGRAPH_EVENT_ID)?;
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

#[tokio::test]
async fn binary_line_webhook_fail_closed_dispatches_and_dedups_across_restart() -> TestResult<()> {
    let llm = MockLlm::spawn(LINE_REPLY).await?;
    let home = TestHome::new(llm.address().port(), LINE_ALLOW)?;
    let payload = line_payload(LINE_EVENT_ID, LINE_PROMPT);

    let event_id = line_event_id();
    let gateway = GatewayProcess::spawn_with_env(&home, LINE_ENVS).await?;
    let (status, body) = http_post(gateway.address, LINE_WEBHOOK_PATH, &[], &payload).await?;
    assert_eq!(status, 401, "{body}");
    let invalid = [("x-line-signature", "not-a-valid-signature".to_owned())];
    let (status, body) = http_post(gateway.address, LINE_WEBHOOK_PATH, &invalid, &payload).await?;
    assert_eq!(status, 401, "{body}");
    assert_eq!(llm.request_count(), 0);
    gateway.stop().await?;
    assert_no_sessions_or_claims(&home.home, "line", &event_id)?;

    let signature = line_signature(LINE_CHANNEL_SECRET, &payload)?;
    let headers = [("x-line-signature", signature)];
    let case = WebhookDispatchCase {
        platform: "line",
        event_id: &event_id,
        path: LINE_WEBHOOK_PATH,
        prompt: LINE_PROMPT,
        reply: LINE_REPLY,
        payload: &payload,
        headers: &headers,
    };
    run_dispatch_and_replay(&llm, &home, LINE_ENVS, &case).await
}

#[tokio::test]
async fn binary_email_webhook_enforces_fail_closed_from_header_guard_and_opt_in() -> TestResult<()>
{
    let llm = MockLlm::spawn(EMAIL_REPLY).await?;
    let home = TestHome::new(llm.address().port(), EMAIL_ALLOW)?;
    let payload = email_payload(EMAIL_PROMPT);
    let headers = [bearer_header(EMAIL_WEBHOOK_TOKEN)];
    let event_id = email_event_id();

    let gateway = GatewayProcess::spawn_with_env(&home, EMAIL_ENVS_UNTRUSTED).await?;
    let (status, body) = http_post(gateway.address, EMAIL_WEBHOOK_PATH, &[], &payload).await?;
    assert_eq!(status, 401, "{body}");
    let (status, body) = http_post(gateway.address, EMAIL_WEBHOOK_PATH, &headers, &payload).await?;
    assert_eq!(status, 403, "{body}");
    let value: Value = serde_json::from_str(&body)?;
    assert!(
        value["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("EMAIL_TRUST_FROM_HEADER")),
        "{body}"
    );
    assert_eq!(llm.request_count(), 0);
    gateway.stop().await?;
    assert_no_sessions_or_claims(&home.home, "email", &event_id)?;

    let case = WebhookDispatchCase {
        platform: "email",
        event_id: &event_id,
        path: EMAIL_WEBHOOK_PATH,
        prompt: EMAIL_PROMPT,
        reply: EMAIL_REPLY,
        payload: &payload,
        headers: &headers,
    };
    run_dispatch_and_replay(&llm, &home, EMAIL_ENVS_TRUSTED, &case).await
}

#[tokio::test]
async fn binary_home_assistant_webhook_is_shared_and_blocks_approvals_escalation() -> TestResult<()>
{
    let llm = MockLlm::spawn(HOME_ASSISTANT_REPLY).await?;
    let home = TestHome::new(llm.address().port(), HOME_ASSISTANT_ALLOW)?;
    let headers = [bearer_header(HOME_ASSISTANT_WEBHOOK_TOKEN)];
    let gateway = GatewayProcess::spawn_with_env(&home, HOME_ASSISTANT_ENVS).await?;

    let approval = home_assistant_payload(
        HOME_ASSISTANT_KITCHEN_ENTITY,
        "/approvals",
        HOME_ASSISTANT_APPROVAL_EVENT_ID,
    );
    let (status, body) =
        http_post(gateway.address, HOME_ASSISTANT_WEBHOOK_PATH, &[], &approval).await?;
    assert_eq!(status, 401, "{body}");
    let (status, body) = http_post(
        gateway.address,
        HOME_ASSISTANT_WEBHOOK_PATH,
        &headers,
        &approval,
    )
    .await?;
    assert_eq!(status, 403, "{body}");
    let value: Value = serde_json::from_str(&body)?;
    assert_eq!(value["accepted"], false, "{body}");
    assert_eq!(llm.request_count(), 0);

    let kitchen = home_assistant_payload(
        HOME_ASSISTANT_KITCHEN_ENTITY,
        HOME_ASSISTANT_KITCHEN_PROMPT,
        HOME_ASSISTANT_KITCHEN_EVENT_ID,
    );
    let garage = home_assistant_payload(
        HOME_ASSISTANT_GARAGE_ENTITY,
        HOME_ASSISTANT_GARAGE_PROMPT,
        HOME_ASSISTANT_GARAGE_EVENT_ID,
    );
    for payload in [&kitchen, &garage] {
        let (status, body) = http_post(
            gateway.address,
            HOME_ASSISTANT_WEBHOOK_PATH,
            &headers,
            payload,
        )
        .await?;
        assert_eq!(status, 200, "{body}");
        let value: Value = serde_json::from_str(&body)?;
        assert_eq!(value["outcome"], "accepted", "{body}");
        assert_eq!(value["response"], HOME_ASSISTANT_REPLY, "{body}");
    }
    assert_eq!(llm.request_count(), 2);
    gateway.stop().await?;

    assert_home_assistant_sessions(&home.home)?;
    for entity in [HOME_ASSISTANT_KITCHEN_ENTITY, HOME_ASSISTANT_GARAGE_ENTITY] {
        let event_id = if entity == HOME_ASSISTANT_KITCHEN_ENTITY {
            HOME_ASSISTANT_KITCHEN_EVENT_ID
        } else {
            HOME_ASSISTANT_GARAGE_EVENT_ID
        };
        assert_webhook_duplicate(
            &home.home,
            "home_assistant",
            &scoped_webhook_event_id(entity, event_id),
        )?;
    }
    Ok(())
}

#[tokio::test]
async fn binary_gateway_platforms_cli_reports_mounted_platforms_including_signal() -> TestResult<()>
{
    let llm = MockLlm::spawn("platform-cli-unused-reply").await?;
    let home = TestHome::new(llm.address().port(), "    - \"signal:+15550001000\"\n")?;
    let mut command = Command::new(env!("CARGO_BIN_EXE_hermes"));
    command
        .args(["gateway", "platforms", "--json"])
        .current_dir(&home.workspace)
        .env_clear();
    #[cfg(windows)]
    preserve_windows_runtime_env(&mut command);
    let output = command
        .env("HOME", &home.workspace)
        .env("HERMES_HOME", &home.home)
        .env("NO_COLOR", "1")
        .envs(PLATFORM_CLI_ENVS.iter().copied())
        .output()
        .await?;
    assert!(
        output.status.success(),
        "gateway platforms failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(llm.request_count(), 0);
    let stdout = std::str::from_utf8(&output.stdout)?;
    let report: Value = serde_json::from_str(stdout)?;
    let platforms = report["platforms"]
        .as_array()
        .ok_or("platforms field is not an array")?;
    assert_eq!(report["count"], platforms.len());
    // The catalog exposes all 23 mounted gateway webhook routes.
    assert_eq!(platforms.len(), GATEWAY_PLATFORM_NAMES.len());
    for name in GATEWAY_PLATFORM_NAMES {
        let entry = platform_entry(&report, name)?;
        assert_eq!(entry["platform"], name);
    }

    let signal = platform_entry(&report, "signal")?;
    assert_eq!(signal["configured"], true);
    assert_eq!(signal["has_bridge_url"], true);
    assert_eq!(signal["has_account"], true);
    assert_eq!(signal["validation_error"], Value::Null);
    assert_eq!(platform_entry(&report, "whatsapp")?["configured"], true);
    assert_eq!(platform_entry(&report, "msgraph")?["configured"], true);

    let ledger = &report["delivery_ledger"];
    assert_eq!(ledger["persisted"], false);
    assert_eq!(ledger["entries"], 0);
    assert_eq!(ledger["capacity"], 10_000);
    assert_eq!(ledger["default_max_entries"], 10_000);
    let ledger_path = ledger["path"]
        .as_str()
        .ok_or("delivery ledger path is missing")?;
    assert!(ledger_path.ends_with("delivery-ledger.json"));
    for secret in [
        "https://signal.example.org",
        "+15550001000",
        WHATSAPP_APP_SECRET,
        "wa-e2e-access-token",
        MSGRAPH_CLIENT_STATE,
        "ms-e2e-access-token",
        LINE_CHANNEL_SECRET,
        LINE_CHANNEL_ACCESS_TOKEN,
        EMAIL_WEBHOOK_TOKEN,
        HOME_ASSISTANT_WEBHOOK_TOKEN,
    ] {
        assert!(!stdout.contains(secret), "CLI output leaked a secret");
    }
    Ok(())
}

fn platform_entry<'a>(report: &'a Value, name: &str) -> TestResult<&'a Value> {
    report["platforms"]
        .as_array()
        .ok_or("platforms field is not an array")?
        .iter()
        .find(|entry| entry["platform"] == name)
        .ok_or_else(|| -> Box<dyn Error> { format!("platform list is missing {name}").into() })
}

fn write_config(home: &Path, llm_port: u16, allow_yaml: &str) -> TestResult<()> {
    // `auxiliary.title_generation.enabled: false` keeps the shared mock LLM's
    // request count equal to the main turns under test: an auto-title call is a
    // second paid request on the same route, and it races the assertion.
    let config = format!(
        "provider: local\nmodel: local-model\nbase_url: \"http://127.0.0.1:{llm_port}/v1\"\n\
         display:\n  streaming: false\nsecurity:\n  allow_private_urls: true\n\
         auxiliary:\n  title_generation:\n    enabled: false\n\
         toolsets:\n  enabled:\n    - filesystem\ngateway:\n  allow_from:\n{allow_yaml}"
    );
    std::fs::write(home.join("config.yaml"), config)?;
    Ok(())
}

fn bearer_header(token: &str) -> (&'static str, String) {
    ("authorization", format!("Bearer {token}"))
}

fn line_payload(event_id: &str, prompt: &str) -> String {
    json!({
        "destination": "Ue2edestination",
        "events": [{
            "type": "message",
            "timestamp": 1_700_000_000_000_i64,
            "source": {"type": "user", "userId": LINE_USER_ID},
            "message": {"id": event_id, "type": "text", "text": prompt}
        }]
    })
    .to_string()
}

fn email_payload(prompt: &str) -> String {
    json!({
        "from": EMAIL_SENDER,
        "to": "recipient@example.invalid",
        "subject": "Binary E2E message",
        "text": prompt,
        "message_id": EMAIL_MESSAGE_ID,
        "timestamp": 1_700_000_000_i64
    })
    .to_string()
}

fn home_assistant_payload(entity_id: &str, prompt: &str, event_id: &str) -> String {
    json!({
        "entity_id": entity_id,
        "user_id": HOME_ASSISTANT_USER_ID,
        "message": prompt,
        "event_id": event_id,
        "timestamp": "2023-11-14T22:13:20Z"
    })
    .to_string()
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
        "subscriptionId": "subscription-e2e",
        "clientState": client_state,
        "tenantId": MSGRAPH_TENANT_ID,
        "resourceData": {
            "id": event_id,
            "chatId": "19:e2e-thread.tacv2",
            "chatType": "groupChat",
            "from": {"user": {"id": "user-1"}},
            "body": {"contentType": "text", "content": prompt}
        }
    }]})
    .to_string()
}

fn assert_single_session_with(home: &Path, prompt: &str, reply: &str) -> TestResult<()> {
    let store = StateStore::open(&home.join("state.db"))?;
    assert_eq!(store.count_sessions()?, 1);
    let sessions = store.list_sessions(16, 0)?;
    let session = sessions.first().ok_or("missing persisted session")?;
    let messages = store.load_messages(&session.id)?;
    assert!(
        messages.iter().any(|message| message.content == prompt),
        "missing persisted inbound prompt"
    );
    assert!(
        messages.iter().any(|message| message.content == reply),
        "missing persisted assistant reply"
    );
    Ok(())
}

fn assert_webhook_duplicate(home: &Path, platform: &str, event_id: &str) -> TestResult<()> {
    let store = StateStore::open(&home.join("state.db"))?;
    let claim = store.claim_webhook_event(platform, event_id, now_unix()?, WEBHOOK_LEASE_SECS)?;
    let duplicate = matches!(claim, WebhookEventClaim::Duplicate);
    assert!(duplicate, "missing {platform} ledger row for {event_id}");
    Ok(())
}

fn assert_no_sessions_or_claims(home: &Path, platform: &str, event_id: &str) -> TestResult<()> {
    let store = StateStore::open(&home.join("state.db"))?;
    assert_eq!(store.count_sessions()?, 0);
    let claim = store.claim_webhook_event(platform, event_id, now_unix()?, WEBHOOK_LEASE_SECS)?;
    let claimed = matches!(claim, WebhookEventClaim::Claimed);
    assert!(claimed, "unexpected {platform} ledger row for {event_id}");
    assert!(store.release_webhook_event(platform, event_id)?);
    Ok(())
}

fn assert_home_assistant_sessions(home: &Path) -> TestResult<()> {
    let store = StateStore::open(&home.join("state.db"))?;
    let sessions = store.list_sessions(16, 0)?;
    assert_eq!(sessions.len(), 2);
    let mut chat_ids = BTreeSet::new();
    for session in sessions {
        let origin = store
            .get_session_origin(&session.id)?
            .ok_or("missing home assistant session origin")?;
        assert_eq!(origin.user_id.as_deref(), Some(HOME_ASSISTANT_USER_ID));
        assert_eq!(origin.chat_type.as_deref(), Some("group"));
        let chat_id = origin
            .chat_id
            .ok_or("missing home assistant session chat id")?;
        let expected_prompt = match chat_id.as_str() {
            HOME_ASSISTANT_KITCHEN_ENTITY => HOME_ASSISTANT_KITCHEN_PROMPT,
            HOME_ASSISTANT_GARAGE_ENTITY => HOME_ASSISTANT_GARAGE_PROMPT,
            _ => return Err("unexpected home assistant entity session".into()),
        };
        let messages = store.load_messages(&session.id)?;
        assert!(
            messages
                .iter()
                .any(|message| message.content == expected_prompt)
        );
        assert!(
            messages
                .iter()
                .any(|message| message.content == HOME_ASSISTANT_REPLY)
        );
        chat_ids.insert(chat_id);
    }
    assert_eq!(chat_ids.len(), 2);
    assert!(chat_ids.contains(HOME_ASSISTANT_KITCHEN_ENTITY));
    assert!(chat_ids.contains(HOME_ASSISTANT_GARAGE_ENTITY));
    Ok(())
}

fn assert_persisted(home: &Path, case: &RestartCase) -> TestResult<()> {
    assert_single_session_with(home, case.prompt, case.reply)?;
    assert_webhook_duplicate(home, case.platform, case.event_id)
}

fn line_event_id() -> String {
    scoped_webhook_event_id(LINE_USER_ID, LINE_EVENT_ID)
}

fn email_event_id() -> String {
    scoped_webhook_event_id(EMAIL_SENDER, EMAIL_MESSAGE_ID)
}

fn scoped_webhook_event_id(scope: &str, provider_id: &str) -> String {
    format!("{}:{scope}:{provider_id}", scope.len())
}

fn line_signature(secret: &str, message: &str) -> TestResult<String> {
    let digest = decode_hex(&hmac_sha256_hex(secret, message)?)?;
    Ok(base64_encode(&digest))
}

fn base64_encode(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut encoded = String::with_capacity(bytes.len().saturating_add(2) / 3 * 4);
    for chunk in bytes.chunks(3) {
        let first = chunk.first().copied().unwrap_or(0);
        let second = chunk.get(1).copied().unwrap_or(0);
        let third = chunk.get(2).copied().unwrap_or(0);
        encoded.push(char::from(ALPHABET[usize::from(first >> 2)]));
        encoded.push(char::from(
            ALPHABET[usize::from((first & 0x03) << 4 | second >> 4)],
        ));
        if chunk.len() >= 2 {
            encoded.push(char::from(
                ALPHABET[usize::from((second & 0x0f) << 2 | third >> 6)],
            ));
        } else {
            encoded.push('=');
        }
        if chunk.len() == 3 {
            encoded.push(char::from(ALPHABET[usize::from(third & 0x3f)]));
        } else {
            encoded.push('=');
        }
    }
    encoded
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

async fn http_get_with_headers(
    address: SocketAddr,
    path: &str,
    headers: &[(&'static str, String)],
) -> TestResult<(u16, String)> {
    http_request(address, "GET", path, headers, None).await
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
    request.push_str(body.map_or("", |text| text));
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
