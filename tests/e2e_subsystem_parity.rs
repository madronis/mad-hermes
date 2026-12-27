#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

//! Real-subprocess binary E2E checks for graduated subsystem entrypoints.
//!
//! Covered surfaces:
//! - `hermes doctor` derives and renders the active terminal backend's
//!   `approval_boundary` facts in JSON and text output.
//! - Headless `hermes --prompt` / `hermes chat -q` failures classify provider
//!   authentication and rate-limit errors through the structured error-surface
//!   descriptor without leaking configured credentials.
//!
//! Every child process runs under a strict timeout against a hermetic
//! `HERMES_HOME`, and every loopback server binds an ephemeral `127.0.0.1`
//! port so runs are deterministic and isolated.

use std::error::Error;
use std::net::SocketAddr;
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
use serde_json::{Value, json};
use tempfile::{TempDir, tempdir};
use tokio::process::Command;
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

/// Terminal backend variants served by the loopback error endpoint.
#[derive(Debug, Clone, Copy)]
enum MockErrorBehavior {
    Unauthorized,
    RateLimited,
}

type MockErrorState = (Arc<AtomicUsize>, Arc<Mutex<String>>, MockErrorBehavior);

/// Loopback OpenAI-compatible endpoint returning one fixed error status.
struct MockProvider {
    address: SocketAddr,
    requests: Arc<AtomicUsize>,
    bearer: Arc<Mutex<String>>,
    server: JoinHandle<()>,
}

impl MockProvider {
    async fn spawn(behavior: MockErrorBehavior) -> TestResult<Self> {
        let requests = Arc::new(AtomicUsize::new(0));
        let bearer = Arc::new(Mutex::new(String::new()));
        let app = Router::new()
            .route("/v1/chat/completions", post(mock_chat_error))
            .with_state((Arc::clone(&requests), Arc::clone(&bearer), behavior));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Ok(Self {
            address,
            requests,
            bearer,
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
}

impl Drop for MockProvider {
    fn drop(&mut self) {
        self.server.abort();
    }
}

async fn mock_chat_error(
    State((requests, bearer, behavior)): State<MockErrorState>,
    headers: HeaderMap,
) -> Response {
    requests.fetch_add(1, Ordering::SeqCst);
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
