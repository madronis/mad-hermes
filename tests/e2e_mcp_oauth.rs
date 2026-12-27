#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

//! Real-subprocess binary E2E checks for RFC 8252 loopback redirect validation
//! and MCP OAuth preflight on `hermes auth pkce-url`.

use std::error::Error;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use serde_json::Value;
use tempfile::{TempDir, tempdir};
use tokio::process::Command;

type TestResult<T> = Result<T, Box<dyn Error>>;

/// Hard ceiling for any single child process; exceeded deadlines fail the test.
const CHILD_TIMEOUT: Duration = Duration::from_secs(90);
const AUTHORIZE_URL: &str = "https://auth.example.com/oauth/authorize";
const TOKEN_URL: &str = "https://auth.example.com/oauth/token";
const CLIENT_ID: &str = "hermes-e2e-cli";
const STATIC_HEADER_CANARY: &str = "canary-secret-8821";
const USERINFO_CANARY: &str = "redirect-userinfo-canary-7712";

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

/// Run `hermes --json auth pkce-url` for one provider and optional redirect URI.
async fn run_pkce_url(
    home: &Path,
    workspace: &Path,
    provider: &str,
    redirect_uri: Option<&str>,
) -> TestResult<CliOutcome> {
    let mut args = vec![
        "--json",
        "auth",
        "pkce-url",
        provider,
        "--authorize-url",
        AUTHORIZE_URL,
        "--token-url",
        TOKEN_URL,
        "--client-id",
        CLIENT_ID,
    ];
    if let Some(uri) = redirect_uri {
        args.push("--redirect-uri");
        args.push(uri);
    }
    run_hermes(home, workspace, &args).await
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

/// Write an isolated MCP server configuration with OAuth, static-header, and
/// stdio entries for binary preflight checks.
fn write_mcp_oauth_config(home: &Path) -> TestResult<()> {
    let lines = [
        "mcp_servers:".to_owned(),
        "  docs:".to_owned(),
        "    transport: https".to_owned(),
        "    url: \"https://mcp.example.com/v1\"".to_owned(),
        "    auth: oauth".to_owned(),
        "  static_auth:".to_owned(),
        "    transport: https".to_owned(),
        "    url: \"https://mcp.example.com/static\"".to_owned(),
        "    headers:".to_owned(),
        format!("      Authorization: \"Bearer {STATIC_HEADER_CANARY}\""),
        "  local_stdio:".to_owned(),
        "    transport: stdio".to_owned(),
        "    command: \"echo\"".to_owned(),
        "    args:".to_owned(),
        "      - \"mcp\"".to_owned(),
    ];
    std::fs::write(home.join("config.yaml"), lines.join("\n"))?;
    Ok(())
}

/// Assert a failed CLI outcome exited non-zero, emitted no stdout, and never
/// leaked the supplied secret canary.
fn assert_rejected(outcome: &CliOutcome, label: &str, canary: &str) {
    assert!(
        !outcome.success,
        "{label} must fail closed\nstdout:\n{}\nstderr:\n{}",
        outcome.stdout, outcome.stderr
    );
    assert_ne!(outcome.code, Some(0), "{label} must return non-zero code");
    assert!(
        outcome.stdout.trim().is_empty(),
        "{label} must not emit stdout on failure: {}",
        outcome.stdout
    );
    assert!(
        !outcome.stderr.trim().is_empty(),
        "{label} must explain failure on stderr"
    );
    assert!(
        !outcome.stdout.contains(canary),
        "{label} leaked canary to stdout"
    );
    assert!(
        !outcome.stderr.contains(canary),
        "{label} leaked canary to stderr"
    );
}

/// Plain-HTTP `--redirect-uri` values must pass RFC 8252 explicit-port loopback
/// validation while rejecting non-loopback hosts, missing ports, userinfo,
/// queries, and fragments.
#[tokio::test]
async fn auth_pkce_url_validates_rfc8252_loopback_redirect_and_rejects_non_loopback_http()
-> TestResult<()> {
    let (_dir, home, workspace) = isolated_profile()?;

    let valid_cases = [
        (
            "http://127.0.0.1:8765/callback",
            "redirect_uri=http%3A%2F%2F127.0.0.1%3A8765%2Fcallback",
        ),
        (
            "HTTP://localhost:8765/cb",
            "redirect_uri=http%3A%2F%2Flocalhost%3A8765%2Fcb",
        ),
        (
            "http://[::1]:8765/callback",
            "redirect_uri=http%3A%2F%2F%5B%3A%3A1%5D%3A8765%2Fcallback",
        ),
        (
            "https://app.example.com/oauth/callback",
            "redirect_uri=https%3A%2F%2Fapp.example.com%2Foauth%2Fcallback",
        ),
    ];
    for (redirect_uri, expected_query_part) in valid_cases {
        let outcome = run_pkce_url(&home, &workspace, "github", Some(redirect_uri)).await?;
        assert!(
            outcome.success,
            "redirect {redirect_uri} failed\nstdout:\n{}\nstderr:\n{}",
            outcome.stdout, outcome.stderr
        );
        let payload: Value = serde_json::from_str(outcome.stdout.trim())?;
        assert_eq!(payload["provider"].as_str(), Some("github"));
        assert_eq!(payload["code_challenge_method"].as_str(), Some("S256"));
        assert!(
            payload["code_challenge"]
                .as_str()
                .is_some_and(|challenge| challenge.len() == 43),
            "unexpected code_challenge for {redirect_uri}"
        );
        assert!(
            payload["state"]
                .as_str()
                .is_some_and(|state| state.len() >= 32),
            "unexpected state for {redirect_uri}"
        );
        let url = payload["url"].as_str().ok_or("pkce-url JSON missing url")?;
        assert!(
            url.contains(expected_query_part),
            "url {url} missing {expected_query_part}"
        );
        assert!(payload.get("mcp_oauth").is_none());
    }

    let userinfo_redirect = format!("http://user:{USERINFO_CANARY}@127.0.0.1:8765/callback");
    let rejected_cases = [
        ("non-loopback http", "http://evil.example:8765/callback"),
        ("missing loopback port", "http://127.0.0.1/callback"),
        ("loopback userinfo", userinfo_redirect.as_str()),
        ("loopback query", "http://127.0.0.1:8765/callback?extra=1"),
        ("loopback fragment", "http://127.0.0.1:8765/callback#frag"),
    ];
    for (label, redirect_uri) in rejected_cases {
        let outcome = run_pkce_url(&home, &workspace, "github", Some(redirect_uri)).await?;
        assert_rejected(&outcome, label, USERINFO_CANARY);
    }
    Ok(())
}

/// `mcp:<server>` runs MCP OAuth preflight and coordinator registration,
/// succeeding for OAuth HTTPS servers while rejecting static-header, stdio,
/// and unknown servers without leaking configured secrets.
#[tokio::test]
async fn auth_pkce_url_mcp_server_runs_oauth_preflight_and_rejects_static_credential_headers()
-> TestResult<()> {
    let (_dir, home, workspace) = isolated_profile()?;
    write_mcp_oauth_config(&home)?;
    let redirect = "http://127.0.0.1:8765/callback";

    let docs = run_pkce_url(&home, &workspace, "mcp:docs", Some(redirect)).await?;
    assert!(
        docs.success,
        "mcp:docs failed\nstdout:\n{}\nstderr:\n{}",
        docs.stdout, docs.stderr
    );
    assert!(!docs.stdout.contains(STATIC_HEADER_CANARY));
    assert!(!docs.stderr.contains(STATIC_HEADER_CANARY));
    let payload: Value = serde_json::from_str(docs.stdout.trim())?;
    assert_eq!(payload["provider"].as_str(), Some("mcp:docs"));
    assert_eq!(payload["code_challenge_method"].as_str(), Some("S256"));
    assert!(
        payload["code_challenge"]
            .as_str()
            .is_some_and(|challenge| challenge.len() == 43)
    );
    assert!(
        payload["state"]
            .as_str()
            .is_some_and(|state| state.len() >= 32)
    );
    assert_eq!(payload["mcp_oauth"]["server"].as_str(), Some("docs"));
    assert_eq!(
        payload["mcp_oauth"]["redirect_uri"].as_str(),
        Some(redirect)
    );
    assert_eq!(payload["mcp_oauth"]["preflight"].as_str(), Some("ok"));
    assert!(payload.get("code_verifier").is_none());

    let static_auth = run_pkce_url(&home, &workspace, "mcp:static_auth", Some(redirect)).await?;
    assert_rejected(&static_auth, "mcp:static_auth", STATIC_HEADER_CANARY);
    assert!(
        static_auth.stderr.contains("header/API-key auth"),
        "unexpected static_auth error: {}",
        static_auth.stderr
    );

    let local_stdio = run_pkce_url(&home, &workspace, "mcp:local_stdio", Some(redirect)).await?;
    assert_rejected(&local_stdio, "mcp:local_stdio", STATIC_HEADER_CANARY);
    assert!(
        local_stdio.stderr.contains("stdio"),
        "unexpected local_stdio error: {}",
        local_stdio.stderr
    );

    let missing = run_pkce_url(&home, &workspace, "mcp:missing", Some(redirect)).await?;
    assert_rejected(&missing, "mcp:missing", STATIC_HEADER_CANARY);
    assert!(
        missing.stderr.contains("not found"),
        "unexpected missing error: {}",
        missing.stderr
    );
    Ok(())
}
