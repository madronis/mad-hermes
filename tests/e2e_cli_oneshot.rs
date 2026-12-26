#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

//! Real-subprocess binary E2E checks for the headless one-shot chat surface.
//!
//! Each test runs the compiled `hermes` binary against an isolated `HERMES_HOME`
//! with an on-disk SQLite `state.db` and a loopback OpenAI-compatible endpoint.
//! Covered: the `chat -q/--query` single-turn query flag, the global headless
//! `--prompt` one-shot flag with clean JSON output, session persistence and
//! resume through the real `sessions` subcommands, fail-closed upstream errors
//! that never leak the configured credential, `--version` and `doctor --json`,
//! and non-TTY stdin behavior. Every child process runs under a strict
//! timeout, so a command that blocks on terminal input fails the test instead
//! of hanging the suite.

use std::error::Error;
use std::net::{SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use hermes_storage::StateStore;
use serde_json::{Value, json};
use tempfile::{TempDir, tempdir};
use tokio::process::Command;
use tokio::task::JoinHandle;

type TestResult<T> = Result<T, Box<dyn Error>>;

/// Hard ceiling for any single child process; exceeded deadlines fail the test.
const CHILD_TIMEOUT: Duration = Duration::from_secs(90);
/// Credential written to the isolated profile `.env` for leak assertions.
const E2E_API_KEY: &str = "cli-e2e-leak-canary-token";

/// Shared loopback endpoint state.
type MockState = (Arc<AtomicUsize>, Arc<Mutex<String>>, MockBehavior);

/// Upstream behavior served by the loopback endpoint for every request.
#[derive(Debug, Clone, Copy)]
enum MockBehavior {
    /// Answer with a fixed assistant reply.
    Reply(&'static str),
    /// Fail every request with HTTP 500.
    InternalServerError,
    /// Request one long-running terminal command, then answer with a reply.
    #[cfg(unix)]
    TerminalToolCall {
        command: &'static str,
        reply: &'static str,
    },
}

/// Loopback OpenAI-compatible endpoint: `(address, requests, bearer, server)`.
struct MockLlm(
    SocketAddr,
    Arc<AtomicUsize>,
    Arc<Mutex<String>>,
    JoinHandle<()>,
);

impl MockLlm {
    async fn spawn(behavior: MockBehavior) -> TestResult<Self> {
        let requests = Arc::new(AtomicUsize::new(0));
        let bearer = Arc::new(Mutex::new(String::new()));
        let app = Router::new()
            .route("/v1/chat/completions", post(mock_chat_completions))
            .with_state((Arc::clone(&requests), Arc::clone(&bearer), behavior));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Ok(Self(address, requests, bearer, server))
    }

    fn request_count(&self) -> usize {
        self.1.load(Ordering::SeqCst)
    }

    /// Last `Authorization` header observed by the endpoint.
    fn last_bearer(&self) -> TestResult<String> {
        let guard = self.2.lock().map_err(|_| "mock bearer lock poisoned")?;
        Ok((*guard).clone())
    }
}

impl Drop for MockLlm {
    fn drop(&mut self) {
        self.3.abort();
    }
}

/// Build the fixed assistant reply used for non-tool-call turns.
fn reply_response(reply: &'static str) -> Response {
    Json(json!({
        "id": "chatcmpl-e2e-cli",
        "object": "chat.completion",
        "model": "local-model",
        "choices": [{"index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": reply}}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}
    }))
    .into_response()
}

async fn mock_chat_completions(
    State((requests, bearer, behavior)): State<MockState>,
    headers: HeaderMap,
) -> Response {
    let request_index = requests.fetch_add(1, Ordering::SeqCst);
    // The request index only distinguishes the Unix-only terminal tool call.
    #[cfg(not(unix))]
    let _ = request_index;
    if let Some(value) = headers
        .get("authorization")
        .and_then(|value| value.to_str().ok())
        && let Ok(mut guard) = bearer.lock()
    {
        *guard = value.to_owned();
    }
    match behavior {
        #[cfg(unix)]
        MockBehavior::TerminalToolCall { command, .. } if request_index == 0 => Json(json!({
            "id": "chatcmpl-e2e-cli-tool",
            "object": "chat.completion",
            "model": "local-model",
            "choices": [{"index": 0, "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": "",
                    "tool_calls": [{
                        "id": "call_e2e_terminal",
                        "type": "function",
                        "function": {
                            "name": "terminal",
                            "arguments": json!({
                                "command": command,
                                "timeout_secs": 60
                            }).to_string()
                        }
                    }]}}],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}
        }))
        .into_response(),
        #[cfg(unix)]
        MockBehavior::Reply(reply) | MockBehavior::TerminalToolCall { reply, .. } => {
            reply_response(reply)
        }
        #[cfg(not(unix))]
        MockBehavior::Reply(reply) => reply_response(reply),
        MockBehavior::InternalServerError => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

/// How the child's standard input is wired.
enum StdinMode {
    /// Closed immediately (`Stdio::null()`).
    Null,
    /// Piped, then closed right after spawn so the child observes EOF.
    Piped,
}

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
/// environment and the given standard-input wiring.
async fn run_hermes(
    home: &Path,
    workspace: &Path,
    args: &[&str],
    stdin_mode: StdinMode,
) -> TestResult<CliOutcome> {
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
        .stdin(match stdin_mode {
            StdinMode::Null => Stdio::null(),
            StdinMode::Piped => Stdio::piped(),
        });
    let mut child = command.spawn()?;
    // Closing our end of a piped stdin makes the child observe EOF immediately.
    drop(child.stdin.take());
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

/// Point the profile at a loopback OpenAI-compatible endpoint.
fn write_config(home: &Path, llm_port: u16) -> TestResult<()> {
    let config = format!(
        "provider: local\nmodel: local-model\nbase_url: \"http://127.0.0.1:{llm_port}/v1\"\n\
         display:\n  streaming: false\nsecurity:\n  allow_private_urls: true\n\
         toolsets:\n  enabled:\n    - filesystem"
    );
    std::fs::write(home.join("config.yaml"), config)?;
    Ok(())
}

/// Point the profile at a loopback endpoint with terminal execution enabled.
#[cfg(unix)]
fn write_terminal_config(home: &Path, llm_port: u16) -> TestResult<()> {
    let config = format!(
        "provider: local\nmodel: local-model\nbase_url: \"http://127.0.0.1:{llm_port}/v1\"\n\
         display:\n  streaming: false\nsecurity:\n  allow_private_urls: true\n\
         approval:\n  mode: yolo\n\
         toolsets:\n  enabled:\n    - terminal"
    );
    std::fs::write(home.join("config.yaml"), config)?;
    Ok(())
}

/// Write the profile `.env` credential with owner-only permissions.
fn write_env_secret(home: &Path) -> TestResult<()> {
    let path = home.join(".env");
    std::fs::write(&path, format!("LOCAL_API_KEY={E2E_API_KEY}\n"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
    }
    Ok(())
}

/// Assert a `sessions show` JSON payload contains a user and an assistant turn.
fn assert_exchange(value: &Value, prompt: &str, reply: &str) -> TestResult<()> {
    let messages = value["messages"]
        .as_array()
        .ok_or("sessions show JSON missing messages array")?;
    let has_user_turn = messages.iter().any(|message| {
        message["role"].as_str() == Some("user") && message["content"].as_str() == Some(prompt)
    });
    let has_assistant_turn = messages.iter().any(|message| {
        message["role"].as_str() == Some("assistant") && message["content"].as_str() == Some(reply)
    });
    assert!(has_user_turn, "transcript is missing the user turn");
    assert!(
        has_assistant_turn,
        "transcript is missing the assistant turn"
    );
    Ok(())
}

fn free_port() -> TestResult<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}

/// `chat -q/--query` performs one headless turn against the configured
/// endpoint, prints exactly the assistant reply, and persists the session
/// transcript in `state.db`.
#[tokio::test]
async fn chat_query_oneshot_round_trips_and_persists_transcript() -> TestResult<()> {
    const REPLY: &str = "cli-e2e-query-oneshot-reply";
    const SHORT_FLAG_PROMPT: &str = "cli-e2e short query flag prompt";
    const LONG_FLAG_PROMPT: &str = "cli-e2e long query flag prompt";

    let llm = MockLlm::spawn(MockBehavior::Reply(REPLY)).await?;
    let (_dir, home, workspace) = isolated_profile()?;
    write_config(&home, llm.0.port())?;

    let short_flag = run_hermes(
        &home,
        &workspace,
        &["chat", "-q", SHORT_FLAG_PROMPT],
        StdinMode::Null,
    )
    .await?;
    assert!(
        short_flag.success,
        "chat -q failed\nstdout:\n{}\nstderr:\n{}",
        short_flag.stdout, short_flag.stderr
    );
    assert_eq!(short_flag.stdout.trim(), REPLY);
    assert_eq!(short_flag.stdout.lines().count(), 1);

    let long_flag = run_hermes(
        &home,
        &workspace,
        &["chat", "--query", LONG_FLAG_PROMPT],
        StdinMode::Null,
    )
    .await?;
    assert!(
        long_flag.success,
        "chat --query failed\nstdout:\n{}\nstderr:\n{}",
        long_flag.stdout, long_flag.stderr
    );
    assert_eq!(long_flag.stdout.trim(), REPLY);

    assert!(llm.request_count() >= 2, "endpoint saw too few requests");

    let store = StateStore::open(&home.join("state.db"))?;
    assert_eq!(store.count_sessions()?, 2);
    let sessions = store.list_sessions(16, 0)?;
    assert_eq!(sessions.len(), 2);
    let mut contents = Vec::new();
    for session in &sessions {
        let messages = store.load_messages(&session.id)?;
        assert!(
            messages.len() >= 2,
            "session transcript is missing turns: {}",
            session.id
        );
        contents.extend(messages.into_iter().map(|message| message.content));
    }
    assert!(
        contents
            .iter()
            .any(|content| content.as_str() == SHORT_FLAG_PROMPT),
        "persisted transcript is missing the short-flag prompt"
    );
    assert!(
        contents
            .iter()
            .any(|content| content.as_str() == LONG_FLAG_PROMPT),
        "persisted transcript is missing the long-flag prompt"
    );
    assert!(
        contents
            .iter()
            .filter(|content| content.as_str() == REPLY)
            .count()
            >= 2,
        "persisted transcript is missing assistant replies"
    );
    Ok(())
}

/// The global headless `--prompt` flag and `--json` mode emit only the clean
/// response, with no banner or status chrome, and the headless prompt flag
/// cannot be combined with the chat query flag.
#[tokio::test]
async fn headless_prompt_flag_emits_clean_oneshot_output() -> TestResult<()> {
    const REPLY: &str = "cli-e2e-headless-clean-reply";
    const GLOBAL_PROMPT: &str = "cli-e2e global headless prompt";
    const JSON_PROMPT: &str = "cli-e2e structured json prompt";

    let llm = MockLlm::spawn(MockBehavior::Reply(REPLY)).await?;
    let (_dir, home, workspace) = isolated_profile()?;
    write_config(&home, llm.0.port())?;

    let headless = run_hermes(&home, &workspace, &["-p", GLOBAL_PROMPT], StdinMode::Null).await?;
    assert!(
        headless.success,
        "headless --prompt failed\nstdout:\n{}\nstderr:\n{}",
        headless.stdout, headless.stderr
    );
    assert_eq!(headless.stdout.trim(), REPLY);
    assert_eq!(headless.stdout.lines().count(), 1);

    let structured = run_hermes(
        &home,
        &workspace,
        &["--json", "chat", "--query", JSON_PROMPT],
        StdinMode::Null,
    )
    .await?;
    assert!(
        structured.success,
        "json chat --query failed\nstdout:\n{}\nstderr:\n{}",
        structured.stdout, structured.stderr
    );
    let value: Value = serde_json::from_str(structured.stdout.trim())?;
    assert_eq!(value["response"].as_str(), Some(REPLY));
    let session_id = value["session_id"]
        .as_str()
        .ok_or("chat JSON missing session_id")?;
    assert_ne!(session_id, "");

    let conflict = run_hermes(
        &home,
        &workspace,
        &["-p", GLOBAL_PROMPT, "chat", "-q", JSON_PROMPT],
        StdinMode::Null,
    )
    .await?;
    assert!(
        !conflict.success,
        "combined --prompt and chat -q must fail closed\nstdout:\n{}\nstderr:\n{}",
        conflict.stdout, conflict.stderr
    );
    assert!(conflict.stderr.contains("cannot combine"));
    Ok(())
}

/// `sessions list`, `sessions show`, and `chat --session` expose the session
/// persisted by a one-shot query through the real binary.
#[tokio::test]
async fn sessions_listing_and_resume_expose_persisted_session() -> TestResult<()> {
    const REPLY: &str = "cli-e2e-sessions-reply";
    const FIRST_PROMPT: &str = "cli-e2e sessions first prompt";
    const RESUME_PROMPT: &str = "cli-e2e sessions resume prompt";

    let llm = MockLlm::spawn(MockBehavior::Reply(REPLY)).await?;
    let (_dir, home, workspace) = isolated_profile()?;
    write_config(&home, llm.0.port())?;

    let first = run_hermes(
        &home,
        &workspace,
        &["--json", "chat", "-q", FIRST_PROMPT],
        StdinMode::Null,
    )
    .await?;
    assert!(
        first.success,
        "one-shot query failed\nstdout:\n{}\nstderr:\n{}",
        first.stdout, first.stderr
    );
    let first_value: Value = serde_json::from_str(first.stdout.trim())?;
    let session_id = first_value["session_id"]
        .as_str()
        .ok_or("chat JSON missing session_id")?
        .to_owned();

    let listing = run_hermes(
        &home,
        &workspace,
        &["sessions", "list", "--json"],
        StdinMode::Null,
    )
    .await?;
    assert!(
        listing.success,
        "sessions list --json failed\nstdout:\n{}\nstderr:\n{}",
        listing.stdout, listing.stderr
    );
    let listing_value: Value = serde_json::from_str(listing.stdout.trim())?;
    let listed = listing_value["sessions"]
        .as_array()
        .ok_or("sessions list JSON missing sessions array")?;
    assert!(
        listed
            .iter()
            .any(|entry| entry["id"].as_str() == Some(session_id.as_str())),
        "sessions list does not show the persisted session"
    );

    let plain = run_hermes(&home, &workspace, &["sessions", "list"], StdinMode::Null).await?;
    assert!(
        plain.success,
        "sessions list failed\nstdout:\n{}\nstderr:\n{}",
        plain.stdout, plain.stderr
    );
    assert!(plain.stdout.contains(&session_id));

    let show = run_hermes(
        &home,
        &workspace,
        &["--json", "sessions", "show", session_id.as_str()],
        StdinMode::Null,
    )
    .await?;
    assert!(
        show.success,
        "sessions show failed\nstdout:\n{}\nstderr:\n{}",
        show.stdout, show.stderr
    );
    let show_value: Value = serde_json::from_str(show.stdout.trim())?;
    assert_exchange(&show_value, FIRST_PROMPT, REPLY)?;

    let resumed = run_hermes(
        &home,
        &workspace,
        &[
            "--json",
            "chat",
            "--session",
            session_id.as_str(),
            "-q",
            RESUME_PROMPT,
        ],
        StdinMode::Null,
    )
    .await?;
    assert!(
        resumed.success,
        "session resume failed\nstdout:\n{}\nstderr:\n{}",
        resumed.stdout, resumed.stderr
    );
    let resumed_value: Value = serde_json::from_str(resumed.stdout.trim())?;
    assert_eq!(
        resumed_value["session_id"].as_str(),
        Some(session_id.as_str())
    );
    assert_eq!(resumed_value["response"].as_str(), Some(REPLY));

    let show_after = run_hermes(
        &home,
        &workspace,
        &["--json", "sessions", "show", session_id.as_str()],
        StdinMode::Null,
    )
    .await?;
    assert!(
        show_after.success,
        "sessions show after resume failed\nstdout:\n{}\nstderr:\n{}",
        show_after.stdout, show_after.stderr
    );
    let after_value: Value = serde_json::from_str(show_after.stdout.trim())?;
    assert_exchange(&after_value, FIRST_PROMPT, REPLY)?;
    assert_exchange(&after_value, RESUME_PROMPT, REPLY)?;

    let store = StateStore::open(&home.join("state.db"))?;
    assert_eq!(store.count_sessions()?, 1);
    Ok(())
}

/// Upstream HTTP 500 and unreachable endpoints fail closed with a non-zero
/// exit while the configured credential never reaches stdout or stderr.
#[tokio::test]
async fn upstream_failures_fail_closed_without_leaking_credentials() -> TestResult<()> {
    const FAILURE_PROMPT: &str = "cli-e2e upstream failure prompt";

    let llm = MockLlm::spawn(MockBehavior::InternalServerError).await?;
    let (_dir, home, workspace) = isolated_profile()?;
    write_config(&home, llm.0.port())?;
    write_env_secret(&home)?;

    let server_error = run_hermes(
        &home,
        &workspace,
        &["chat", "-q", FAILURE_PROMPT],
        StdinMode::Null,
    )
    .await?;
    assert!(
        !server_error.success,
        "HTTP 500 upstream must exit non-zero\nstdout:\n{}\nstderr:\n{}",
        server_error.stdout, server_error.stderr
    );
    assert_ne!(server_error.code, Some(0));
    assert!(
        server_error.stdout.trim().is_empty(),
        "failed one-shot must not print a reply"
    );
    assert!(server_error.stderr.contains("hermes:"));
    assert!(llm.request_count() >= 1, "endpoint saw no requests");
    assert_eq!(
        llm.last_bearer()?,
        format!("Bearer {E2E_API_KEY}"),
        "credential must reach the upstream request"
    );
    assert!(
        !server_error.stdout.contains(E2E_API_KEY),
        "credential leaked to stdout"
    );
    assert!(
        !server_error.stderr.contains(E2E_API_KEY),
        "credential leaked to stderr"
    );

    write_config(&home, free_port()?)?;
    let unreachable = run_hermes(
        &home,
        &workspace,
        &["chat", "-q", FAILURE_PROMPT],
        StdinMode::Null,
    )
    .await?;
    assert!(
        !unreachable.success,
        "unreachable upstream must exit non-zero\nstdout:\n{}\nstderr:\n{}",
        unreachable.stdout, unreachable.stderr
    );
    assert_ne!(unreachable.code, Some(0));
    assert!(
        unreachable.stdout.trim().is_empty(),
        "failed one-shot must not print a reply"
    );
    assert!(unreachable.stderr.contains("hermes:"));
    assert!(
        !unreachable.stdout.contains(E2E_API_KEY),
        "credential leaked to stdout"
    );
    assert!(
        !unreachable.stderr.contains(E2E_API_KEY),
        "credential leaked to stderr"
    );
    Ok(())
}

/// Headless commands with closed or immediately-EOF piped stdin never block on
/// terminal input and complete inside the strict child timeout.
#[tokio::test]
async fn non_tty_stdin_never_blocks_headless_commands() -> TestResult<()> {
    const REPLY: &str = "cli-e2e-non-tty-reply";

    let llm = MockLlm::spawn(MockBehavior::Reply(REPLY)).await?;
    let (_dir, home, workspace) = isolated_profile()?;
    write_config(&home, llm.0.port())?;

    let null_stdin = run_hermes(
        &home,
        &workspace,
        &["chat", "-q", "cli-e2e closed stdin prompt"],
        StdinMode::Null,
    )
    .await?;
    assert!(
        null_stdin.success,
        "closed-stdin one-shot failed\nstdout:\n{}\nstderr:\n{}",
        null_stdin.stdout, null_stdin.stderr
    );
    assert_eq!(null_stdin.stdout.trim(), REPLY);

    let piped_stdin = run_hermes(
        &home,
        &workspace,
        &["--json", "chat", "--query", "cli-e2e piped stdin prompt"],
        StdinMode::Piped,
    )
    .await?;
    assert!(
        piped_stdin.success,
        "piped-stdin one-shot failed\nstdout:\n{}\nstderr:\n{}",
        piped_stdin.stdout, piped_stdin.stderr
    );
    let value: Value = serde_json::from_str(piped_stdin.stdout.trim())?;
    assert_eq!(value["response"].as_str(), Some(REPLY));

    let listing = run_hermes(&home, &workspace, &["sessions", "list"], StdinMode::Null).await?;
    assert!(
        listing.success,
        "closed-stdin session listing failed\nstdout:\n{}\nstderr:\n{}",
        listing.stdout, listing.stderr
    );
    assert!(listing.stdout.contains("message(s)"));
    Ok(())
}

/// `--version`, the `version` subcommand, and `doctor --json` answer through
/// the real binary without exposing the configured credential.
#[tokio::test]
async fn version_and_doctor_json_reports_are_secret_free() -> TestResult<()> {
    let (_dir, home, workspace) = isolated_profile()?;
    write_config(&home, free_port()?)?;
    write_env_secret(&home)?;

    let version = run_hermes(&home, &workspace, &["--version"], StdinMode::Null).await?;
    assert!(
        version.success,
        "--version failed\nstdout:\n{}\nstderr:\n{}",
        version.stdout, version.stderr
    );
    assert!(version.stdout.contains(env!("CARGO_PKG_VERSION")));

    let subcommand = run_hermes(&home, &workspace, &["version"], StdinMode::Null).await?;
    assert!(
        subcommand.success,
        "version subcommand failed\nstdout:\n{}\nstderr:\n{}",
        subcommand.stdout, subcommand.stderr
    );
    assert!(subcommand.stdout.contains(env!("CARGO_PKG_VERSION")));

    let doctor = run_hermes(&home, &workspace, &["--json", "doctor"], StdinMode::Null).await?;
    assert!(
        doctor.success,
        "doctor --json failed\nstdout:\n{}\nstderr:\n{}",
        doctor.stdout, doctor.stderr
    );
    let report: Value = serde_json::from_str(doctor.stdout.trim())?;
    assert!(report["status"].is_string());
    assert!(
        report["checks"]
            .as_array()
            .is_some_and(|checks| !checks.is_empty()),
        "doctor report is missing checks"
    );
    assert!(
        !doctor.stdout.contains(E2E_API_KEY),
        "credential leaked to stdout"
    );
    assert!(
        !doctor.stderr.contains(E2E_API_KEY),
        "credential leaked to stderr"
    );
    Ok(())
}

/// Return whether a Unix process group still has at least one member.
#[cfg(unix)]
fn process_group_exists(pgid: u32) -> TestResult<bool> {
    let output = std::process::Command::new("kill")
        .arg("-0")
        .arg("--")
        .arg(format!("-{pgid}"))
        .env("LC_ALL", "C")
        .output()?;
    if output.status.success() {
        return Ok(true);
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    if stderr.contains("No such process") || stderr.contains("ESRCH") {
        return Ok(false);
    }
    Err(format!("kill -0 for process group {pgid} failed unexpectedly: {stderr}").into())
}

/// RAII guard that tears down the tool's process group when the test exits
/// early by panic or timeout, before Hermes can reap it.
#[cfg(unix)]
#[derive(Default)]
struct ToolProcessGroupGuard {
    pgid: Option<u32>,
    disarmed: bool,
}

#[cfg(unix)]
impl ToolProcessGroupGuard {
    fn arm(&mut self, pgid: u32) {
        self.pgid = Some(pgid);
    }

    fn disarm(&mut self) {
        self.disarmed = true;
    }
}

#[cfg(unix)]
impl Drop for ToolProcessGroupGuard {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        let Some(pgid) = self.pgid else {
            return;
        };
        let target = format!("-{pgid}");
        let _ = std::process::Command::new("kill")
            .arg("-TERM")
            .arg("--")
            .arg(&target)
            .status();
        std::thread::sleep(Duration::from_millis(200));
        let _ = std::process::Command::new("kill")
            .arg("-KILL")
            .arg("--")
            .arg(&target)
            .status();
    }
}

/// SIGTERM during a running tool call cancels the turn, exits non-zero, and
/// reaps the tool's dedicated process group with no orphaned child processes.
#[cfg(unix)]
#[tokio::test]
async fn headless_sigterm_cancels_turn_and_reaps_tool_process_group() -> TestResult<()> {
    const PROMPT: &str = "cli-e2e sigterm cancellation prompt";
    const TOOL_COMMAND: &str =
        "printf '%s\\n' \"$$\" > tool.pid.tmp; mv tool.pid.tmp tool.pid; sleep 30";
    const FINAL_REPLY: &str = "cli-e2e sigterm final reply";

    let llm = MockLlm::spawn(MockBehavior::TerminalToolCall {
        command: TOOL_COMMAND,
        reply: FINAL_REPLY,
    })
    .await?;
    let (_dir, home, workspace) = isolated_profile()?;
    write_terminal_config(&home, llm.0.port())?;
    // The execution backend starts each command as its own process-group
    // leader, so the shell PID written here is also its PGID.
    let pid_file = workspace.join("tool.pid");
    let mut tool_guard = ToolProcessGroupGuard::default();

    let mut child = Command::new(env!("CARGO_BIN_EXE_hermes"))
        .args(["-p", PROMPT])
        .current_dir(&workspace)
        .env_clear()
        .env("HOME", &workspace)
        .env("HERMES_HOME", &home)
        .env("NO_COLOR", "1")
        .kill_on_drop(true)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(Stdio::null())
        .spawn()?;
    let hermes_pid = child.id().ok_or("missing hermes process id")?;

    let start_deadline = tokio::time::Instant::now() + Duration::from_secs(60);
    let tool_pgid = loop {
        if let Some(raw) = std::fs::read_to_string(&pid_file).ok()
            && let Ok(pid) = raw.trim().parse::<u32>()
        {
            break pid;
        }
        if let Some(status) = child.try_wait()? {
            return Err(format!("hermes exited before the tool process started ({status})").into());
        }
        if tokio::time::Instant::now() >= start_deadline {
            return Err("tool process did not start within 60s".into());
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    tool_guard.arm(tool_pgid);

    let signalled = Command::new("kill")
        .arg("-TERM")
        .arg(hermes_pid.to_string())
        .status()
        .await?;
    if !signalled.success() {
        return Err(format!("failed to send SIGTERM to hermes pid {hermes_pid}").into());
    }

    let started = tokio::time::Instant::now();
    let output = tokio::time::timeout(Duration::from_secs(5), child.wait_with_output())
        .await
        .map_err(|_| "hermes did not exit within 5s of SIGTERM")??;
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(5),
        "hermes took {elapsed:?} to exit after SIGTERM"
    );
    assert_ne!(
        output.status.code(),
        Some(0),
        "SIGTERM cancellation must exit non-zero"
    );
    let stderr = String::from_utf8(output.stderr)?;
    assert!(
        stderr.contains("operation cancelled"),
        "expected a clean cancellation error\nstderr:\n{stderr}"
    );

    let reap_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while process_group_exists(tool_pgid)? {
        if tokio::time::Instant::now() >= reap_deadline {
            return Err(format!("tool process group {tool_pgid} survived cancellation").into());
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    tool_guard.disarm();
    assert!(llm.request_count() >= 1, "endpoint saw no requests");
    Ok(())
}

/// An unauthenticated non-loopback bind is refused before any profile layout
/// creation, so an unwritable home still reports the bind policy failure.
#[tokio::test]
async fn gateway_non_loopback_bind_refused_before_profile_layout() -> TestResult<()> {
    let (_dir, home, workspace) = isolated_profile()?;
    // A regular file where `ensure_layout` must create a directory keeps the
    // layout unwritable even for privileged test runners.
    std::fs::write(home.join("skills"), b"layout sentinel")?;
    let port = free_port()?.to_string();

    let outcome = run_hermes(
        &home,
        &workspace,
        &[
            "gateway",
            "serve",
            "--bind",
            "0.0.0.0",
            "--port",
            port.as_str(),
        ],
        StdinMode::Null,
    )
    .await?;
    assert!(
        !outcome.success,
        "gateway must fail closed\nstdout:\n{}\nstderr:\n{}",
        outcome.stdout, outcome.stderr
    );
    assert_ne!(outcome.code, Some(0));
    assert_eq!(outcome.stdout.len(), 0, "refusal must not print to stdout");
    assert!(
        outcome
            .stderr
            .contains("refusing unauthenticated non-loopback gateway bind on 0.0.0.0"),
        "missing bind refusal\nstderr:\n{}",
        outcome.stderr
    );
    assert!(
        !home.join("logs").exists(),
        "profile layout was created before the bind policy check"
    );
    assert!(
        !home.join("state.db").exists(),
        "database was opened before the bind policy check"
    );
    Ok(())
}
