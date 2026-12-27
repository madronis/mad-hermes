#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

//! Real-subprocess binary E2E checks for graduated subsystem entrypoints.
//!
//! Covered surfaces:
//! - `hermes doctor` derives and renders the active terminal backend's
//!   `approval_boundary` facts in JSON and text output, and reports the
//!   `gateway_service_env` systemd environment check by key names only.
//! - Headless `hermes --prompt` / `hermes chat -q` failures classify provider
//!   authentication and rate-limit errors through the structured error-surface
//!   descriptor without leaking configured credentials.
//! - `hermes tools list` exposes the `project_verify` tool in the compiled
//!   binary's terminal toolset registry.
//! - `hermes chat --session` reconciles replay tool-call identifiers before
//!   sending the OpenAI chat completions request.
//! - `hermes sessions show` reports safe continuation eligibility and projected
//!   replay orphan counts, while `hermes sessions compress` projects bounded
//!   live voice transcripts and redacts secrets.
//! - `hermes gateway serve` answers WebSocket `approval.respond` for an unknown
//!   or expired approval identifier fail-closed without crashing.
//!
//! Every child process runs under a strict timeout against a hermetic
//! `HERMES_HOME`, and every loopback server binds an ephemeral `127.0.0.1`
//! port so runs are deterministic and isolated.

use std::error::Error;
use std::net::{SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use hermes_core::{Message, SessionId, SessionMetadata, TokenUsage, ToolCall};
use hermes_storage::StateStore;
use serde_json::{Value, json};
use tempfile::{TempDir, tempdir};
use time::OffsetDateTime;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::process::{Child, Command};
use tokio::task::JoinHandle;

type TestResult<T> = Result<T, Box<dyn Error>>;

/// Hard ceiling for any single child process; exceeded deadlines fail the test.
const CHILD_TIMEOUT: Duration = Duration::from_secs(60);
/// Canary credential written to the isolated profile `.env` for leak assertions.
const CANARY_API_KEY: &str = "hermes-e2e-subsystem-parity-canary-93841";

const LOCAL_TERMINAL_CONFIG: &str =
    "provider: local\nmodel: local-model\nterminal:\n  backend: local\n";
const DOCKER_TERMINAL_CONFIG: &str = "provider: local\nmodel: local-model\nterminal:\n  backend: docker\n  docker_image: \"alpine:3.20\"\n";
const SSH_TERMINAL_CONFIG: &str = "provider: local\nmodel: local-model\nterminal:\n  backend: ssh\n  ssh_target: \"ops@example.invalid\"\n";

/// Captured outcome of one real-binary invocation.
struct CliOutcome {
    success: bool,
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

#[cfg(windows)]
fn preserve_windows_runtime_env(command: &mut Command) {
    for name in ["SystemRoot", "WINDIR", "COMSPEC", "TEMP", "TMP"] {
        if let Some(value) = std::env::var_os(name) {
            command.env(name, value);
        }
    }
}

/// Run the compiled binary once under a strict timeout with a hermetic
/// environment and closed standard input.
async fn run_hermes(home: &Path, workspace: &Path, args: &[&str]) -> TestResult<CliOutcome> {
    let mut command = Command::new(env!("CARGO_BIN_EXE_hermes"));
    command.args(args).current_dir(workspace).env_clear();
    #[cfg(windows)]
    preserve_windows_runtime_env(&mut command);
    command
        .env("HOME", workspace)
        .env("HERMES_HOME", home)
        .env("NO_COLOR", "1")
        .kill_on_drop(true)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(Stdio::null());
    let child = command.spawn()?;
    let output = tokio::time::timeout(CHILD_TIMEOUT, child.wait_with_output()).await??;
    Ok(CliOutcome {
        success: output.status.success(),
        code: output.status.code(),
        stdout: String::from_utf8(output.stdout)?,
        stderr: String::from_utf8(output.stderr)?,
    })
}

/// Isolated profile root (`home`) and working directory (`workspace`) kept
/// alive by the returned tempdir handle.
fn isolated_profile() -> TestResult<(TempDir, PathBuf, PathBuf)> {
    let dir = tempdir()?;
    let home = dir.path().join("home");
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&home)?;
    std::fs::create_dir_all(&workspace)?;
    Ok((dir, home, workspace))
}

fn write_profile_config(home: &Path, config: &str) -> TestResult<()> {
    std::fs::write(home.join("config.yaml"), config)?;
    Ok(())
}

fn write_chat_config(home: &Path, port: u16) -> TestResult<()> {
    let config = format!(
        "provider: local\nmodel: local-model\nbase_url: \"http://127.0.0.1:{port}/v1\"\n\
         display:\n  streaming: false\n\
         security:\n  allow_private_urls: true\n  allowed_private_provider_hosts:\n    - \"127.0.0.1\"\n"
    );
    write_profile_config(home, &config)
}

fn write_env_secret(home: &Path, key: &str, value: &str) -> TestResult<()> {
    let path = home.join(".env");
    std::fs::write(&path, format!("{key}={value}\n"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
    }
    Ok(())
}

fn doctor_boundary_check(report: &Value) -> TestResult<&Value> {
    let checks = report["checks"]
        .as_array()
        .ok_or("doctor JSON missing checks array")?;
    checks
        .iter()
        .find(|check| check["name"].as_str() == Some("approval_boundary"))
        .ok_or_else(|| "doctor JSON missing approval_boundary check".into())
}

fn approval_boundary_detail(report: &Value) -> TestResult<&str> {
    doctor_boundary_check(report)?
        .get("detail")
        .and_then(Value::as_str)
        .ok_or_else(|| "approval_boundary check detail is not a string".into())
}

/// Loopback provider behaviors served by the mock chat endpoint.
#[derive(Debug, Clone, Copy)]
enum MockErrorBehavior {
    Unauthorized,
    RateLimited,
    Complete(&'static str),
}

type MockErrorState = (
    Arc<AtomicUsize>,
    Arc<Mutex<String>>,
    Arc<Mutex<Value>>,
    MockErrorBehavior,
);

/// Loopback OpenAI-compatible endpoint returning one fixed error or completion.
struct MockProvider {
    address: SocketAddr,
    requests: Arc<AtomicUsize>,
    bearer: Arc<Mutex<String>>,
    body: Arc<Mutex<Value>>,
    server: JoinHandle<()>,
}

impl MockProvider {
    async fn spawn(behavior: MockErrorBehavior) -> TestResult<Self> {
        let requests = Arc::new(AtomicUsize::new(0));
        let bearer = Arc::new(Mutex::new(String::new()));
        let body = Arc::new(Mutex::new(Value::Null));
        let app = Router::new()
            .route("/v1/chat/completions", post(mock_chat_response))
            .with_state((
                Arc::clone(&requests),
                Arc::clone(&bearer),
                Arc::clone(&body),
                behavior,
            ));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Ok(Self {
            address,
            requests,
            bearer,
            body,
            server,
        })
    }

    fn port(&self) -> u16 {
        self.address.port()
    }

    fn request_count(&self) -> usize {
        self.requests.load(Ordering::SeqCst)
    }

    fn last_bearer(&self) -> TestResult<String> {
        let guard = self
            .bearer
            .lock()
            .map_err(|_| "mock bearer lock poisoned")?;
        Ok((*guard).clone())
    }

    fn last_messages(&self) -> TestResult<Vec<Value>> {
        let guard = self
            .body
            .lock()
            .map_err(|_| "mock request body lock poisoned")?;
        guard["messages"]
            .as_array()
            .cloned()
            .ok_or_else(|| "provider request missing messages array".into())
    }
}

impl Drop for MockProvider {
    fn drop(&mut self) {
        self.server.abort();
    }
}

async fn mock_chat_response(
    State((requests, bearer, body, behavior)): State<MockErrorState>,
    headers: HeaderMap,
    Json(request): Json<Value>,
) -> Response {
    requests.fetch_add(1, Ordering::SeqCst);
    if let Ok(mut guard) = body.lock() {
        *guard = request;
    }
    if let Some(value) = headers
        .get("authorization")
        .and_then(|value| value.to_str().ok())
        && let Ok(mut guard) = bearer.lock()
    {
        *guard = value.to_owned();
    }
    match behavior {
        MockErrorBehavior::Unauthorized => (
            StatusCode::UNAUTHORIZED,
            Json(json!({
                "error": {
                    "message": format!(
                        "invalid credential rejected; Authorization: Bearer {CANARY_API_KEY}"
                    ),
                    "type": "authentication_error",
                    "code": "invalid_api_key"
                }
            })),
        )
            .into_response(),
        MockErrorBehavior::RateLimited => (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({
                "error": {
                    "message": format!("rate limit exceeded for key {CANARY_API_KEY}"),
                    "type": "rate_limit_error",
                    "code": "rate_limit_exceeded"
                }
            })),
        )
            .into_response(),
        MockErrorBehavior::Complete(reply) => Json(json!({
            "id": "chatcmpl-e2e-subsystem",
            "object": "chat.completion",
            "model": "local-model",
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": reply}
            }],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}
        }))
        .into_response(),
    }
}

fn assert_failed_error_diagnostic(outcome: &CliOutcome, label: &str) {
    assert!(
        !outcome.success,
        "{label} must fail closed\nstdout:\n{}\nstderr:\n{}",
        outcome.stdout, outcome.stderr
    );
    assert_ne!(outcome.code, Some(0), "{label} must return non-zero code");
    assert!(
        outcome.stdout.trim().is_empty(),
        "{label} must not emit stdout: {}",
        outcome.stdout
    );
    assert!(
        !outcome.stderr.trim().is_empty(),
        "{label} must explain failure on stderr"
    );
    assert!(
        outcome.stderr.contains("hermes:"),
        "{label} stderr missing CLI error prefix: {}",
        outcome.stderr
    );
    assert!(
        outcome.stderr.contains("error_surface="),
        "{label} stderr missing structured error surface: {}",
        outcome.stderr
    );
    assert!(
        !outcome.stdout.contains(CANARY_API_KEY),
        "{label} leaked canary API key to stdout"
    );
    assert!(
        !outcome.stderr.contains(CANARY_API_KEY),
        "{label} leaked canary API key to stderr: {}",
        outcome.stderr
    );
    assert!(
        !outcome
            .stderr
            .chars()
            .any(|character| character.is_control() && !matches!(character, '\n' | '\r')),
        "{label} leaked control characters to stderr: {:?}",
        outcome.stderr
    );
}

/// `hermes doctor --json` and text output derive the `approval_boundary` check
/// from the configured terminal backend without probing it.
#[tokio::test]
async fn doctor_approval_boundary_reflects_configured_terminal_backend() -> TestResult<()> {
    let (_dir, home, workspace) = isolated_profile()?;

    write_profile_config(&home, LOCAL_TERMINAL_CONFIG)?;
    let local_json = run_hermes(&home, &workspace, &["doctor", "--json"]).await?;
    assert!(
        local_json.success,
        "doctor --json failed for local backend\nstdout:\n{}\nstderr:\n{}",
        local_json.stdout, local_json.stderr
    );
    let local_report: Value = serde_json::from_str(local_json.stdout.trim())?;
    let local_check = doctor_boundary_check(&local_report)?;
    assert_eq!(local_check["status"].as_str(), Some("PASS"));
    let local_detail = approval_boundary_detail(&local_report)?;
    assert!(
        local_detail.contains("Runs on: this process"),
        "local boundary detail missing host: {local_detail}"
    );
    assert!(
        local_detail.contains("Availability: verified"),
        "local boundary detail missing availability: {local_detail}"
    );
    assert!(
        local_detail.contains("Files: the whole host filesystem"),
        "local boundary detail missing files: {local_detail}"
    );
    assert!(
        local_detail.contains("Network: unrestricted"),
        "local boundary detail missing network: {local_detail}"
    );

    let local_text = run_hermes(&home, &workspace, &["doctor"]).await?;
    assert!(
        local_text.success,
        "doctor text output failed for local backend\nstdout:\n{}\nstderr:\n{}",
        local_text.stdout, local_text.stderr
    );
    assert!(
        local_text.stdout.contains("approval_boundary"),
        "doctor text output missing approval_boundary check:\n{}",
        local_text.stdout
    );
    assert!(
        local_text.stdout.contains("Runs on: this process"),
        "doctor text output missing local boundary summary:\n{}",
        local_text.stdout
    );
    assert!(
        local_text.stdout.contains("Network: unrestricted"),
        "doctor text output missing local boundary network:\n{}",
        local_text.stdout
    );

    write_profile_config(&home, DOCKER_TERMINAL_CONFIG)?;
    let docker_json = run_hermes(&home, &workspace, &["doctor", "--json"]).await?;
    assert!(
        docker_json.success,
        "doctor --json failed for docker backend\nstdout:\n{}\nstderr:\n{}",
        docker_json.stdout, docker_json.stderr
    );
    let docker_report: Value = serde_json::from_str(docker_json.stdout.trim())?;
    let docker_check = doctor_boundary_check(&docker_report)?;
    assert_eq!(docker_check["status"].as_str(), Some("PASS"));
    let docker_detail = approval_boundary_detail(&docker_report)?;
    assert!(
        docker_detail.contains("Runs on: the agent's tool host"),
        "docker boundary detail missing host: {docker_detail}"
    );
    assert!(
        docker_detail.contains("Availability: configured"),
        "docker boundary detail missing availability: {docker_detail}"
    );
    assert!(
        docker_detail.contains("Files: not reported"),
        "docker boundary detail missing files: {docker_detail}"
    );
    assert!(
        docker_detail.contains("Network: off"),
        "docker boundary detail missing network: {docker_detail}"
    );

    write_profile_config(&home, SSH_TERMINAL_CONFIG)?;
    let ssh_json = run_hermes(&home, &workspace, &["doctor", "--json"]).await?;
    assert!(
        ssh_json.success,
        "doctor --json failed for ssh backend\nstdout:\n{}\nstderr:\n{}",
        ssh_json.stdout, ssh_json.stderr
    );
    let ssh_report: Value = serde_json::from_str(ssh_json.stdout.trim())?;
    let ssh_check = doctor_boundary_check(&ssh_report)?;
    assert_eq!(ssh_check["status"].as_str(), Some("PASS"));
    let ssh_detail = approval_boundary_detail(&ssh_report)?;
    assert!(
        ssh_detail.contains("Runs on: the agent's SSH host"),
        "ssh boundary detail missing host: {ssh_detail}"
    );
    assert!(
        ssh_detail.contains("Files: the whole host filesystem"),
        "ssh boundary detail missing files: {ssh_detail}"
    );
    assert!(
        ssh_detail.contains("Network: unknown"),
        "ssh boundary detail missing network: {ssh_detail}"
    );

    Ok(())
}

/// Headless chat provider 401 and 429 failures render classified
/// error-surface diagnostics to stderr and never leak the configured API key.
#[tokio::test]
async fn headless_chat_error_surface_classifies_auth_and_rate_limit_without_leaking_credentials()
-> TestResult<()> {
    let (_dir, home, workspace) = isolated_profile()?;
    write_env_secret(&home, "LOCAL_API_KEY", CANARY_API_KEY)?;

    let unauthorized = MockProvider::spawn(MockErrorBehavior::Unauthorized).await?;
    write_chat_config(&home, unauthorized.port())?;
    let auth = run_hermes(&home, &workspace, &["--prompt", "ping"]).await?;
    assert_failed_error_diagnostic(&auth, "HTTP 401");
    assert!(
        auth.stderr.contains("\"layer\":\"auth\""),
        "401 diagnostic missing auth layer: {}",
        auth.stderr
    );
    assert!(
        auth.stderr.contains("\"code\":\"auth_permanent\""),
        "401 diagnostic missing auth_permanent code: {}",
        auth.stderr
    );
    assert!(
        auth.stderr.contains("\"retryable\":false"),
        "401 diagnostic must be non-retryable: {}",
        auth.stderr
    );
    assert!(
        auth.stderr.contains("Authentication failed for local"),
        "401 diagnostic missing actionable guidance: {}",
        auth.stderr
    );
    assert!(
        unauthorized.request_count() >= 1,
        "401 endpoint saw no requests"
    );
    assert_eq!(
        unauthorized.last_bearer()?,
        format!("Bearer {CANARY_API_KEY}"),
        "configured credential must reach the provider request"
    );
    drop(unauthorized);

    let rate_limited = MockProvider::spawn(MockErrorBehavior::RateLimited).await?;
    write_chat_config(&home, rate_limited.port())?;
    let limited = run_hermes(&home, &workspace, &["chat", "-q", "ping"]).await?;
    assert_failed_error_diagnostic(&limited, "HTTP 429");
    assert!(
        limited.stderr.contains("\"layer\":\"provider\""),
        "429 diagnostic missing provider layer: {}",
        limited.stderr
    );
    assert!(
        limited.stderr.contains("\"code\":\"rate_limit\""),
        "429 diagnostic missing rate_limit code: {}",
        limited.stderr
    );
    assert!(
        limited.stderr.contains("\"retryable\":true"),
        "429 diagnostic must be retryable: {}",
        limited.stderr
    );
    assert!(
        limited.stderr.contains("rate limiting requests"),
        "429 diagnostic missing actionable guidance: {}",
        limited.stderr
    );
    assert!(
        rate_limited.request_count() >= 1,
        "429 endpoint saw no requests"
    );
    assert_eq!(
        rate_limited.last_bearer()?,
        format!("Bearer {CANARY_API_KEY}"),
        "configured credential must reach the provider request"
    );

    Ok(())
}

fn free_port() -> TestResult<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}

fn seed_session(store: &StateStore, id: &str, title: &str) -> TestResult<()> {
    let now = OffsetDateTime::now_utc();
    store.create_session(&SessionMetadata {
        id: SessionId(id.to_owned()),
        title: title.to_owned(),
        platform: "cli".to_owned(),
        provider: "local".to_owned(),
        model: "local-model".to_owned(),
        cwd: String::new(),
        parent_session_id: None,
        usage: TokenUsage::default(),
        message_count: 0,
        created_at: now,
        updated_at: now,
        turn_started_at: None,
    })?;
    Ok(())
}

async fn sessions_show_json(home: &Path, workspace: &Path, id: &str) -> TestResult<Value> {
    let outcome = run_hermes(home, workspace, &["--json", "sessions", "show", id]).await?;
    assert!(
        outcome.success,
        "sessions show failed for {id}\nstdout:\n{}\nstderr:\n{}",
        outcome.stdout, outcome.stderr
    );
    Ok(serde_json::from_str(outcome.stdout.trim())?)
}

struct MinimalWsClient {
    stream: TcpStream,
    pending: Vec<u8>,
}

impl MinimalWsClient {
    async fn connect(address: SocketAddr) -> TestResult<Self> {
        let mut stream = TcpStream::connect(address).await?;
        let request = format!(
            "GET /ws HTTP/1.1\r\nHost: {address}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: AAAAAAAAAAAAAAAAAAAAAA==\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        stream.write_all(request.as_bytes()).await?;
        stream.flush().await?;
        let mut response = Vec::new();
        loop {
            let mut buffer = [0_u8; 1024];
            let read = stream.read(&mut buffer).await?;
            if read == 0 {
                return Err("websocket handshake closed early".into());
            }
            response.extend_from_slice(&buffer[..read]);
            if let Some(pos) = response.windows(4).position(|window| window == b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&response[..pos + 4]);
                if !head.starts_with("HTTP/1.1 101") {
                    return Err(format!("websocket handshake rejected: {head}").into());
                }
                return Ok(Self {
                    stream,
                    pending: response[pos + 4..].to_vec(),
                });
            }
        }
    }

    async fn send_json(&mut self, value: &Value) -> TestResult<()> {
        let payload = value.to_string().into_bytes();
        let mut frame = Vec::new();
        frame.push(0x81);
        if payload.len() < 126 {
            frame.push(0x80 | u8::try_from(payload.len())?);
        } else if u16::try_from(payload.len()).is_ok() {
            frame.push(0x80 | 0x7e);
            frame.extend_from_slice(&u16::try_from(payload.len())?.to_be_bytes());
        } else {
            frame.push(0x80 | 0x7f);
            frame.extend_from_slice(&u64::try_from(payload.len())?.to_be_bytes());
        }
        let mask = [0x11_u8, 0x22, 0x33, 0x44];
        frame.extend_from_slice(&mask);
        frame.extend(
            payload
                .iter()
                .enumerate()
                .map(|(index, byte)| byte ^ mask[index % 4]),
        );
        self.stream.write_all(&frame).await?;
        self.stream.flush().await?;
        Ok(())
    }

    async fn read_bytes(&mut self, len: usize) -> TestResult<Vec<u8>> {
        let mut output = Vec::with_capacity(len);
        while output.len() < len {
            if self.pending.is_empty() {
                let mut buffer = [0_u8; 1024];
                let read = self.stream.read(&mut buffer).await?;
                if read == 0 {
                    return Err("websocket closed mid-frame".into());
                }
                self.pending.extend_from_slice(&buffer[..read]);
            }
            let take = (len - output.len()).min(self.pending.len());
            output.extend(self.pending.drain(..take));
        }
        Ok(output)
    }

    async fn next_json(&mut self) -> TestResult<Value> {
        loop {
            let header = self.read_bytes(2).await?;
            let opcode = header[0] & 0x0f;
            let masked = header[1] & 0x80 != 0;
            let mut len = usize::from(header[1] & 0x7f);
            if len == 126 {
                let extended = self.read_bytes(2).await?;
                len = usize::from(u16::from_be_bytes([extended[0], extended[1]]));
            } else if len == 127 {
                let extended = self.read_bytes(8).await?;
                let mut bytes = [0_u8; 8];
                bytes.copy_from_slice(&extended);
                len = usize::try_from(u64::from_be_bytes(bytes))?;
            }
            let mask = if masked {
                Some(self.read_bytes(4).await?)
            } else {
                None
            };
            let mut payload = self.read_bytes(len).await?;
            if let Some(mask) = mask {
                for (index, byte) in payload.iter_mut().enumerate() {
                    *byte ^= mask[index % 4];
                }
            }
            if opcode == 0x8 {
                return Err("websocket closed before response".into());
            }
            if opcode == 0x1 {
                return Ok(serde_json::from_slice(&payload)?);
            }
        }
    }

    async fn rpc(&mut self, id: i64, method: &str, params: Value) -> TestResult<Value> {
        let request = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        self.send_json(&request).await?;
        loop {
            let message = tokio::time::timeout(Duration::from_secs(10), self.next_json()).await??;
            if message.get("id").and_then(Value::as_i64) == Some(id) {
                return Ok(message);
            }
        }
    }
}

struct GatewayProcess {
    child: Option<Child>,
    address: SocketAddr,
    stderr_path: PathBuf,
    bearer_token: String,
}

impl GatewayProcess {
    fn spawn(home: &Path, workspace: &Path) -> TestResult<Self> {
        let port = free_port()?;
        let address = SocketAddr::from(([127, 0, 0, 1], port));
        let stderr_path = workspace.join(format!("gateway-{port}.stderr"));
        let bearer_token = format!("e2e-subsystem-token-{}-{port}", std::process::id());
        let flag = format!("--port={port}");
        let mut command = Command::new(env!("CARGO_BIN_EXE_hermes"));
        command
            .args(["gateway", "serve", "--bind", "127.0.0.1", flag.as_str()])
            .current_dir(workspace)
            .env_clear();
        #[cfg(windows)]
        preserve_windows_runtime_env(&mut command);
        command
            .env("HOME", workspace)
            .env("HERMES_HOME", home)
            .env("NO_COLOR", "1")
            .env("HERMES_GATEWAY_BEARER_TOKEN", &bearer_token)
            .kill_on_drop(true)
            .stdout(Stdio::null())
            .stderr(Stdio::from(std::fs::File::create(&stderr_path)?))
            .stdin(Stdio::null());
        let child = command.spawn()?;
        Ok(Self {
            child: Some(child),
            address,
            stderr_path,
            bearer_token,
        })
    }

    fn has_exited(&mut self) -> TestResult<bool> {
        match self.child.as_mut() {
            Some(child) => Ok(child.try_wait()?.is_some()),
            None => Ok(true),
        }
    }

    async fn shutdown(mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.start_kill();
            let _ = tokio::time::timeout(Duration::from_secs(5), child.wait()).await;
        }
    }
}

impl Drop for GatewayProcess {
    fn drop(&mut self) {
        if let Some(child) = self.child.as_mut() {
            let _ = child.start_kill();
        }
    }
}

async fn wait_for_gateway_socket(process: &mut GatewayProcess) -> TestResult<MinimalWsClient> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    loop {
        let exited = match process.child.as_mut() {
            Some(child) => child.try_wait()?,
            None => None,
        };
        if let Some(status) = exited {
            let stderr = std::fs::read_to_string(&process.stderr_path).unwrap_or_default();
            return Err(
                format!("gateway exited before ready ({status})\nstderr:\n{stderr}").into(),
            );
        }
        match tokio::time::timeout(
            Duration::from_secs(2),
            MinimalWsClient::connect(process.address),
        )
        .await
        {
            Ok(Ok(client)) => return Ok(client),
            Ok(Err(_)) | Err(_) if tokio::time::Instant::now() < deadline => {
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            Ok(Err(error)) => {
                return Err(format!("gateway websocket did not become ready: {error}").into());
            }
            Err(_) => return Err("gateway websocket handshake timed out".into()),
        }
    }
}

/// `hermes tools list --json` exposes `project_verify` in the compiled binary's
/// built-in terminal toolset registry.
#[tokio::test]
async fn tools_list_registers_project_verify_in_terminal_toolset() -> TestResult<()> {
    let (_dir, home, workspace) = isolated_profile()?;
    write_profile_config(&home, LOCAL_TERMINAL_CONFIG)?;

    let outcome = run_hermes(&home, &workspace, &["tools", "list", "--json"]).await?;
    assert!(
        outcome.success,
        "tools list --json failed\nstdout:\n{}\nstderr:\n{}",
        outcome.stdout, outcome.stderr
    );
    let report: Value = serde_json::from_str(outcome.stdout.trim())?;
    let tools = report["tools"]
        .as_array()
        .ok_or("tools list JSON missing tools array")?;
    let project_verify = tools
        .iter()
        .find(|tool| tool["name"].as_str() == Some("project_verify"))
        .ok_or("compiled tool registry missing project_verify")?;
    assert_eq!(project_verify["toolset"].as_str(), Some("terminal"));
    let toolsets = report["toolsets"]
        .as_array()
        .ok_or("tools list JSON missing toolsets array")?;
    assert!(
        toolsets
            .iter()
            .any(|toolset| toolset.as_str() == Some("terminal")),
        "tools list JSON missing terminal toolset: {}",
        report["toolsets"]
    );
    Ok(())
}

/// `hermes doctor --json` reports the isolated `gateway.systemd.env` key names
/// only, applies `UnsetEnvironment=`, and never leaks canary values.
#[tokio::test]
async fn doctor_gateway_service_env_reports_key_names_only_without_leaking_secret() -> TestResult<()>
{
    let (_dir, home, workspace) = isolated_profile()?;
    write_profile_config(&home, LOCAL_TERMINAL_CONFIG)?;
    write_env_secret(&home, "LOCAL_API_KEY", CANARY_API_KEY)?;
    let systemd_env = format!(
        "Environment=KEEP_ME=$'tab\\there'\n\
         Environment=DROP_ME=$'secret-{CANARY_API_KEY}'\n\
         Environment=OTHER=plain\n\
         UnsetEnvironment=DROP_ME\n"
    );
    std::fs::write(home.join("gateway.systemd.env"), systemd_env)?;

    let outcome = run_hermes(&home, &workspace, &["doctor", "--json"]).await?;
    assert!(
        outcome.success,
        "doctor --json failed\nstdout:\n{}\nstderr:\n{}",
        outcome.stdout, outcome.stderr
    );
    let report: Value = serde_json::from_str(outcome.stdout.trim())?;
    let checks = report["checks"]
        .as_array()
        .ok_or("doctor JSON missing checks array")?;
    let check = checks
        .iter()
        .find(|check| check["name"].as_str() == Some("gateway_service_env"))
        .ok_or("doctor JSON missing gateway_service_env check")?;
    assert_eq!(check["status"].as_str(), Some("PASS"));
    let detail = check["detail"]
        .as_str()
        .ok_or("gateway_service_env detail is not a string")?;
    assert!(detail.contains("inspected 2"), "{detail}");
    assert!(detail.contains("KEEP_ME"), "{detail}");
    assert!(detail.contains("OTHER"), "{detail}");
    assert!(!detail.contains("DROP_ME"), "{detail}");
    assert!(!detail.contains("plain"), "{detail}");
    assert!(!detail.contains(CANARY_API_KEY), "{detail}");
    assert!(!detail.contains('\t'), "{detail}");
    assert!(
        !outcome.stdout.contains(CANARY_API_KEY),
        "canary leaked to doctor stdout"
    );
    assert!(
        !outcome.stderr.contains(CANARY_API_KEY),
        "canary leaked to doctor stderr"
    );
    Ok(())
}

/// `hermes chat --session` resumes a seeded tool-call transcript and sends the
/// reconciled tool result identifier to the loopback provider.
#[tokio::test]
async fn chat_replay_reconciles_variant_tool_call_ids_in_provider_request() -> TestResult<()> {
    const SESSION_ID: &str = "sess-replay-ids";
    const REPLY: &str = "replay ids reconciled reply";

    let provider = MockProvider::spawn(MockErrorBehavior::Complete(REPLY)).await?;
    let (_dir, home, workspace) = isolated_profile()?;
    write_chat_config(&home, provider.port())?;
    let store = StateStore::open(&home.join("state.db"))?;
    seed_session(&store, SESSION_ID, "ReplayIds")?;
    let session_id = SessionId(SESSION_ID.to_owned());
    store.append_message(&session_id, &Message::user("earlier request"))?;
    store.append_message(
        &session_id,
        &Message::assistant(
            "",
            None,
            vec![ToolCall {
                id: "call_abc|fc_999".to_owned(),
                name: "lookup".to_owned(),
                arguments: json!({}),
            }],
        ),
    )?;
    store.append_message(
        &session_id,
        &Message::tool_result("fc_999", "lookup", "lookup result"),
    )?;
    drop(store);

    let outcome = run_hermes(
        &home,
        &workspace,
        &["chat", "--session", SESSION_ID, "-q", "continue"],
    )
    .await?;
    assert!(
        outcome.success,
        "chat --session failed\nstdout:\n{}\nstderr:\n{}",
        outcome.stdout, outcome.stderr
    );
    assert_eq!(outcome.stdout.trim(), REPLY);
    assert!(provider.request_count() >= 1, "provider saw no requests");

    let messages = provider.last_messages()?;
    let assistant_call_id = messages
        .iter()
        .filter(|message| message["role"].as_str() == Some("assistant"))
        .flat_map(|message| {
            message["tool_calls"]
                .as_array()
                .cloned()
                .unwrap_or_default()
        })
        .find(|call| call["function"]["name"].as_str() == Some("lookup"))
        .and_then(|call| call["id"].as_str().map(str::to_owned))
        .ok_or("provider request missing lookup tool call id")?;
    assert_eq!(assistant_call_id, "call_abc");
    let tool_message = messages
        .iter()
        .find(|message| {
            message["role"].as_str() == Some("tool") && message["name"].as_str() == Some("lookup")
        })
        .ok_or("provider request missing lookup tool result")?;
    assert_eq!(
        tool_message["tool_call_id"].as_str(),
        Some(assistant_call_id.as_str())
    );
    Ok(())
}

/// `hermes sessions show --json` projects replay orphans and safe continuation
/// eligibility for verified read-only, orphan write, and persisted stop cases.
#[allow(clippy::too_many_lines)]
#[tokio::test]
async fn sessions_show_reports_replay_orphans_and_safe_continuation_fences() -> TestResult<()> {
    let (_dir, home, workspace) = isolated_profile()?;
    write_profile_config(&home, LOCAL_TERMINAL_CONFIG)?;
    let store = StateStore::open(&home.join("state.db"))?;

    let read_id = SessionId("sess-read-only".to_owned());
    seed_session(&store, read_id.as_str(), "ReadOnly")?;
    for message in [
        Message::system("system"),
        Message::user("read"),
        Message::assistant(
            "",
            None,
            vec![ToolCall {
                id: "read-1".to_owned(),
                name: "read_file".to_owned(),
                arguments: json!({}),
            }],
        ),
        Message::tool_result("read-1", "read_file", "contents"),
    ] {
        store.append_message(&read_id, &message)?;
    }

    let orphan_id = SessionId("sess-orphan-write".to_owned());
    seed_session(&store, orphan_id.as_str(), "OrphanWrite")?;
    for message in [
        Message::system("system"),
        Message::user("write"),
        Message::assistant(
            "",
            None,
            vec![ToolCall {
                id: "write-1".to_owned(),
                name: "write_file".to_owned(),
                arguments: json!({}),
            }],
        ),
    ] {
        store.append_message(&orphan_id, &message)?;
    }

    let stopped_id = SessionId("sess-stopped".to_owned());
    seed_session(&store, stopped_id.as_str(), "Stopped")?;
    for message in [
        Message::system("system"),
        Message::user("read"),
        Message::assistant(
            "",
            None,
            vec![ToolCall {
                id: "read-1".to_owned(),
                name: "read_file".to_owned(),
                arguments: json!({}),
            }],
        ),
        Message::tool_result("read-1", "read_file", "contents"),
    ] {
        store.append_message(&stopped_id, &message)?;
    }
    store.stop_session(&stopped_id, "user")?;
    drop(store);

    let read_show = sessions_show_json(&home, &workspace, read_id.as_str()).await?;
    assert_eq!(
        read_show["safe_continuation"]["eligible"].as_bool(),
        Some(true),
        "{read_show}"
    );
    assert_eq!(
        read_show["projected_orphan_count"].as_u64(),
        Some(0),
        "{read_show}"
    );

    let orphan_show = sessions_show_json(&home, &workspace, orphan_id.as_str()).await?;
    assert_eq!(
        orphan_show["safe_continuation"]["eligible"].as_bool(),
        Some(false),
        "{orphan_show}"
    );
    assert_eq!(
        orphan_show["safe_continuation"]["reason"].as_str(),
        Some("unanswered_tool_call"),
        "{orphan_show}"
    );
    assert_eq!(
        orphan_show["projected_orphan_count"].as_u64(),
        Some(1),
        "{orphan_show}"
    );

    let stopped_show = sessions_show_json(&home, &workspace, stopped_id.as_str()).await?;
    assert_eq!(
        stopped_show["safe_continuation"]["eligible"].as_bool(),
        Some(false),
        "{stopped_show}"
    );
    assert_eq!(
        stopped_show["safe_continuation"]["reason"].as_str(),
        Some("user_stopped"),
        "{stopped_show}"
    );
    Ok(())
}

/// `hermes sessions compress --json` projects a seeded live voice transcript
/// through the compaction path and redacts configured secrets from the summary.
#[tokio::test]
async fn sessions_compress_projects_live_voice_transcripts_without_leaking_secrets()
-> TestResult<()> {
    const SESSION_ID: &str = "sess-voice-transcript";

    let (_dir, home, workspace) = isolated_profile()?;
    let config = format!(
        "provider: local\nmodel: local-model\nbase_url: \"http://127.0.0.1:{}/v1\"\n\
         display:\n  streaming: false\n\
         security:\n  allow_private_urls: true\n  allowed_private_provider_hosts:\n    - \"127.0.0.1\"\n\
         compression:\n  keep_recent_turns: 1\n",
        free_port()?
    );
    write_profile_config(&home, &config)?;
    write_env_secret(&home, "LOCAL_API_KEY", CANARY_API_KEY)?;
    let store = StateStore::open(&home.join("state.db"))?;
    let session_id = SessionId(SESSION_ID.to_owned());
    seed_session(&store, SESSION_ID, "VoiceTranscripts")?;
    let mut voice_user = Message::user(format!("voice request {}", "recorded detail ".repeat(80)));
    voice_user.display_metadata = Some(serde_json::Map::from_iter([(
        hermes_core::VOICE_TRANSCRIPT_METADATA_KEY.to_owned(),
        json!(format!("spoken alpha line\nspoken beta {CANARY_API_KEY}")),
    )]));
    store.append_message(&session_id, &Message::system("system prompt"))?;
    store.append_message(&session_id, &voice_user)?;
    store.append_message(
        &session_id,
        &Message::assistant(
            format!("recorded reply {}", "history detail ".repeat(220)),
            None,
            Vec::new(),
        ),
    )?;
    store.append_message(&session_id, &Message::user("newest request"))?;
    drop(store);

    let outcome = run_hermes(
        &home,
        &workspace,
        &["--json", "sessions", "compress", SESSION_ID],
    )
    .await?;
    assert!(
        outcome.success,
        "sessions compress failed\nstdout:\n{}\nstderr:\n{}",
        outcome.stdout, outcome.stderr
    );
    let result: Value = serde_json::from_str(outcome.stdout.trim())?;
    assert_eq!(result["compressed"].as_bool(), Some(true), "{result}");
    assert!(
        !outcome.stdout.contains(CANARY_API_KEY),
        "canary leaked to sessions compress stdout"
    );
    assert!(
        !outcome.stderr.contains(CANARY_API_KEY),
        "canary leaked to sessions compress stderr"
    );

    let store = StateStore::open(&home.join("state.db"))?;
    let messages = store.load_messages(&session_id)?;
    let summary = messages
        .iter()
        .map(|message| message.content.as_str())
        .find(|content| content.contains(hermes_core::VOICE_TRANSCRIPT_HEADER.trim_end()))
        .ok_or("compacted transcript missing projected live voice transcript")?;
    assert!(summary.contains("spoken alpha line"), "{summary}");
    assert!(!summary.contains(CANARY_API_KEY), "{summary}");
    assert!(
        messages
            .iter()
            .all(|message| !message.content.contains(CANARY_API_KEY)),
        "compacted transcript leaked the canary secret"
    );
    Ok(())
}

/// `hermes gateway serve` answers a WebSocket `approval.respond` with
/// `approve_always` for an unknown or expired approval id fail-closed.
#[tokio::test]
async fn gateway_approval_respond_fails_closed_for_unknown_expired_rule_id() -> TestResult<()> {
    let (_dir, home, workspace) = isolated_profile()?;
    write_chat_config(&home, free_port()?)?;
    let mut gateway = GatewayProcess::spawn(&home, &workspace)?;
    let mut client = wait_for_gateway_socket(&mut gateway).await?;

    let auth = client
        .rpc(1, "auth", json!({"token": gateway.bearer_token.as_str()}))
        .await?;
    assert_eq!(
        auth["result"]["authenticated"].as_bool(),
        Some(true),
        "{auth}"
    );

    let approval_id = "expired-approval-unknown-id";
    let approval = client
        .rpc(
            2,
            "approval.respond",
            json!({"approval_id": approval_id, "choice": "approve_always"}),
        )
        .await?;
    assert!(
        approval.get("error").is_none(),
        "approval.respond returned an error: {approval}"
    );
    assert_eq!(
        approval["result"]["approval_id"].as_str(),
        Some(approval_id),
        "{approval}"
    );
    assert_eq!(
        approval["result"]["accepted"].as_bool(),
        Some(false),
        "{approval}"
    );
    assert!(
        !gateway.has_exited()?,
        "gateway exited after unknown approval response"
    );
    drop(client);
    gateway.shutdown().await;
    Ok(())
}
