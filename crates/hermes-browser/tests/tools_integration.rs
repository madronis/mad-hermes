//! Browser/session and computer-use tool tests with deterministic CDP transports.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine as _;
use hermes_browser::{
    AllowAllLease, BatchStep, BrowserDesktopBackend, BrowserSessionManager, BrowserTool,
    BrowserUrlPolicy, CdpClient, CdpConfig, CdpTransport, ComputerUseTool, DesktopBackend,
    MAX_DOM_SNAPSHOT_CHARS, MouseButton, SessionConfig, StepBatch, StepDispatcher, StepErrorKind,
    StepVerdict, UNCERTAIN_OUTCOME_NOTE, VaultPreviewRedactor, Viewport, run_steps,
};
use hermes_core::{
    ApprovalConfig, ApprovalMode, HermesError, HermesHome, HermesResult, SecretScope, SessionId,
};
use hermes_skills::SkillManager;
use hermes_storage::StateStore;
use hermes_terminal::{LocalTerminal, TerminalBackend};
use hermes_tools::{Tool, ToolContext};
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::sync::Mutex;
use tokio::task::JoinHandle;

const PNG_BASE64: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=";

#[derive(Debug, Clone)]
struct RecordedCommand {
    method: String,
    params: Value,
    session_id: Option<String>,
}

#[derive(Debug)]
struct MockTransport {
    dom: String,
    evaluation: Value,
    commands: Mutex<Vec<RecordedCommand>>,
    closes: AtomicUsize,
}

impl Default for MockTransport {
    fn default() -> Self {
        Self::new("<html><body>Hello</body></html>", json!(42))
    }
}

impl MockTransport {
    fn new(dom: &str, evaluation: Value) -> Self {
        Self {
            dom: dom.to_owned(),
            evaluation,
            commands: Mutex::new(Vec::new()),
            closes: AtomicUsize::new(0),
        }
    }

    async fn commands(&self) -> Vec<RecordedCommand> {
        self.commands.lock().await.clone()
    }

    fn close_count(&self) -> usize {
        self.closes.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl CdpTransport for MockTransport {
    async fn command(&self, method: &str, params: Value) -> HermesResult<Value> {
        self.commands.lock().await.push(RecordedCommand {
            method: method.to_owned(),
            params: params.clone(),
            session_id: None,
        });
        let result = match method {
            "Page.navigate" => json!({
                "frameId": "main",
                "loaderId": "loader-1",
                "title": "Mock document",
            }),
            "Runtime.evaluate" => {
                let expression = params
                    .get("expression")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let value = if expression.contains("document.documentElement.outerHTML") {
                    self.dom.clone().into()
                } else if expression.contains("document.querySelector") {
                    json!({"x": 30.0, "y": 40.0})
                } else {
                    self.evaluation.clone()
                };
                json!({"result": {"type": "object", "value": value}})
            }
            "Page.captureScreenshot" => json!({"data": PNG_BASE64}),
            _ => json!({}),
        };
        Ok(result)
    }

    async fn close(&self) -> HermesResult<()> {
        self.closes.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

struct IdentityTransport {
    identity: Mutex<Option<Value>>,
    commands: Mutex<Vec<RecordedCommand>>,
}

impl IdentityTransport {
    fn new(url: &str, load: f64) -> Self {
        Self {
            identity: Mutex::new(Some(Self::page(url, load))),
            commands: Mutex::new(Vec::new()),
        }
    }

    fn page(url: &str, load: f64) -> Value {
        json!({"title": "Draft", "url": url, "load": load})
    }

    async fn set_page(&self, url: &str, load: f64) {
        *self.identity.lock().await = Some(Self::page(url, load));
    }

    async fn fail_identity_reads(&self) {
        *self.identity.lock().await = None;
    }

    async fn input_command_count(&self) -> usize {
        self.commands
            .lock()
            .await
            .iter()
            .filter(|command| command.method.starts_with("Input."))
            .count()
    }
}

#[async_trait]
impl CdpTransport for IdentityTransport {
    async fn command(&self, method: &str, params: Value) -> HermesResult<Value> {
        self.commands.lock().await.push(RecordedCommand {
            method: method.to_owned(),
            params: params.clone(),
            session_id: None,
        });
        match method {
            "Runtime.evaluate" => {
                let expression = params
                    .get("expression")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if expression.contains("performance.timeOrigin") {
                    let identity =
                        self.identity.lock().await.clone().ok_or_else(|| {
                            HermesError::Protocol("identity read failed".to_owned())
                        })?;
                    Ok(json!({"result": {"type": "object", "value": identity}}))
                } else {
                    Ok(json!({"result": {"type": "object", "value": null}}))
                }
            }
            "Page.captureScreenshot" => Ok(json!({"data": PNG_BASE64})),
            _ => Ok(json!({})),
        }
    }

    async fn close(&self) -> HermesResult<()> {
        Ok(())
    }
}

fn context(root: &Path) -> ToolContext {
    context_with_secrets(root, SecretScope::default())
}

fn context_with_secrets(root: &Path, secrets: SecretScope) -> ToolContext {
    let home = HermesHome::new(root, "default").unwrap();
    let terminal: Arc<dyn TerminalBackend> = Arc::new(LocalTerminal::new(root.to_path_buf()));
    ToolContext {
        call_id: Some("browser-test-call".to_owned()),
        cancel_rx: None,
        workspace_root: root.to_path_buf(),
        path_policy: hermes_security::PathPolicy::new(root).unwrap(),
        approval: hermes_security::ApprovalEngine::new(ApprovalConfig {
            mode: ApprovalMode::Yolo,
            ..ApprovalConfig::default()
        })
        .unwrap(),
        store: Arc::new(StateStore::open_in_memory().unwrap()),
        skills: Arc::new(SkillManager::new(&home, Vec::new())),
        hermes_home: home,
        terminal,
        bg_processes: Arc::new(hermes_terminal::BackgroundProcessRegistry::new(
            root.to_path_buf(),
        )),
        session_id: SessionId::generate(),
        secrets: Arc::new(secrets),
        delegation_depth: 0,
        max_delegation_depth: 2,
        subagent_runner: None,
        secret_prompt_run: hermes_skills::SecretPromptRun::default(),
        secret_capture: None,
    }
}

async fn manager_with_main(
    transport: Arc<MockTransport>,
    session_id: &str,
) -> Arc<BrowserSessionManager> {
    let sessions = Arc::new(BrowserSessionManager::default());
    sessions
        .open_session(session_id, "main", transport)
        .await
        .unwrap();
    sessions
}

async fn execute(tool: &dyn Tool, args: Value, ctx: &ToolContext) -> Value {
    let result = tool.execute(args, ctx).await.unwrap();
    assert!(!result.is_error);
    let output: Value = serde_json::from_str(&result.output).unwrap();
    assert_eq!(output, result.metadata);
    result.metadata
}

#[tokio::test]
async fn browser_navigation_checks_policy_before_every_transport_call() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let transport = Arc::new(MockTransport::default());
    let sessions = manager_with_main(Arc::clone(&transport), ctx.session_id.as_str()).await;
    let tool = BrowserTool::new(Arc::clone(&sessions), BrowserUrlPolicy::new_allow_private());

    let result = execute(
        &tool,
        json!({"action": "navigate", "url": "http://127.0.0.1:9222/start"}),
        &ctx,
    )
    .await;
    assert_eq!(result["action"], "navigate");
    assert_eq!(result["url"], "http://127.0.0.1:9222/start");
    assert_eq!(result["title"], "Mock document");
    let info = sessions
        .info(ctx.session_id.as_str(), "main")
        .await
        .unwrap();
    assert_eq!(info.url_history, ["http://127.0.0.1:9222/start"]);
    assert_eq!(info.last_title.as_deref(), Some("Mock document"));

    let file_error = tool
        .execute(
            json!({"action": "navigate", "url": "file:///etc/passwd"}),
            &ctx,
        )
        .await
        .unwrap_err();
    assert!(matches!(file_error, HermesError::Security(_)));

    let public_only = BrowserTool::new(sessions, BrowserUrlPolicy::new());
    let loopback_error = public_only
        .execute(
            json!({"action": "navigate", "url": "http://127.0.0.1:9222/private"}),
            &ctx,
        )
        .await
        .unwrap_err();
    assert!(matches!(loopback_error, HermesError::Security(_)));
    assert_eq!(transport.commands().await.len(), 1);
}

#[tokio::test]
async fn rejected_navigation_never_opens_a_lazily_configured_tab() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let server = LoopbackCdpServer::start().await;
    let sessions = Arc::new(BrowserSessionManager::default());
    let tool = BrowserTool::with_cdp_config(
        Arc::clone(&sessions),
        BrowserUrlPolicy::new_allow_private(),
        server.config(),
    );

    // The URL is rejected before the lazy transport is bound: no browser tab
    // is opened, registered, or contacted.
    let error = tool
        .execute(
            json!({"action": "navigate", "tab": "main", "url": "file:///etc/passwd"}),
            &ctx,
        )
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Security(_)), "{error}");
    assert_eq!(sessions.session_count().await, 0);
    assert!(server.commands().await.is_empty());
}

#[tokio::test]
async fn browser_snapshot_evaluation_and_tabs_redact_nested_secrets() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let transport = Arc::new(MockTransport::new(
        "<html><body>transport-secret-42 password=hunter2secret</body></html>",
        json!({"answer": "transport-secret-42", "nested": ["token=abcdef123456"]}),
    ));
    let sessions = manager_with_main(Arc::clone(&transport), ctx.session_id.as_str()).await;
    let mut secrets = SecretScope::in_memory();
    secrets.set("BROWSER_VALUE", "transport-secret-42").unwrap();
    let tool = BrowserTool::new(Arc::clone(&sessions), BrowserUrlPolicy::new_allow_private())
        .with_redactor(VaultPreviewRedactor::with_secrets(Arc::new(secrets)));

    let snapshot = execute(&tool, json!({"action": "snapshot", "max_chars": 512}), &ctx).await;
    assert_eq!(snapshot["action"], "snapshot");
    assert!(!snapshot.to_string().contains("transport-secret-42"));
    assert!(!snapshot.to_string().contains("hunter2secret"));
    assert_eq!(snapshot["truncated"], false);

    let evaluation = execute(
        &tool,
        json!({"action": "evaluate", "expression": "window.secretState"}),
        &ctx,
    )
    .await;
    assert!(!evaluation.to_string().contains("transport-secret-42"));
    assert!(!evaluation.to_string().contains("abcdef123456"));

    sessions
        .set_title(
            ctx.session_id.as_str(),
            "main",
            Some("transport-secret-42".to_owned()),
        )
        .await
        .unwrap();
    let tabs = execute(&tool, json!({"action": "tabs"}), &ctx).await;
    assert_eq!(tabs["count"], 1);
    assert!(!tabs.to_string().contains("transport-secret-42"));
}

#[tokio::test]
async fn browser_snapshot_redacts_before_truncating_across_max_chars_sweep() {
    const DOM: &str = "prefix MY_SUPER_SECRET_TOKEN_99 VAULT_ONLY_TOKEN_778899 sk-abcdefghijklmnop1234 password=hunter2secret suffix";
    const EXPECTED_REDACTED: &str =
        "prefix [REDACTED] [REDACTED] [REDACTED] password=[REDACTED] suffix";

    let directory = TempDir::new().unwrap();
    let mut ctx_secrets = SecretScope::in_memory();
    ctx_secrets
        .set("SNAPSHOT_SECRET", "MY_SUPER_SECRET_TOKEN_99")
        .unwrap();
    let mut vault_secrets = SecretScope::in_memory();
    vault_secrets
        .set("VAULT_SECRET", "VAULT_ONLY_TOKEN_778899")
        .unwrap();
    let ctx = context_with_secrets(directory.path(), ctx_secrets);
    let transport = Arc::new(MockTransport::new(DOM, json!(null)));
    let sessions = manager_with_main(transport, ctx.session_id.as_str()).await;
    let tool = BrowserTool::new(sessions, BrowserUrlPolicy::new_allow_private())
        .with_redactor(VaultPreviewRedactor::with_secrets(Arc::new(vault_secrets)));

    let redacted_len = EXPECTED_REDACTED.chars().count();
    for max_chars in 1..=DOM.chars().count() {
        let snapshot = execute(
            &tool,
            json!({"action": "snapshot", "max_chars": max_chars}),
            &ctx,
        )
        .await;
        let html = snapshot["html"].as_str().unwrap();
        let html_len = html.chars().count();
        assert!(
            html_len <= max_chars,
            "max_chars={max_chars} produced {html_len} chars: {html:?}"
        );
        for leaked in ["MY_SUPER", "VAULT_ONLY", "sk-abcd", "hunter2"] {
            assert!(
                !html.contains(leaked),
                "max_chars={max_chars} leaked {leaked:?} in {html:?}"
            );
        }
        assert_eq!(
            snapshot["truncated"].as_bool().unwrap(),
            max_chars < redacted_len,
            "max_chars={max_chars}"
        );
        if max_chars == DOM.chars().count() {
            assert_eq!(html, EXPECTED_REDACTED);
        }
    }
}

#[tokio::test]
async fn browser_snapshot_redacts_secret_straddling_max_dom_snapshot_chars() {
    let directory = TempDir::new().unwrap();
    let mut ctx_secrets = SecretScope::in_memory();
    ctx_secrets
        .set("BOUNDARY_SECRET", "BOUNDARY_SECRET_TOKEN_42")
        .unwrap();
    let ctx = context_with_secrets(directory.path(), ctx_secrets);
    let padding = "a".repeat(MAX_DOM_SNAPSHOT_CHARS - 20);
    let suffix = "b".repeat(64);
    let dom = format!("{padding}BOUNDARY_SECRET_TOKEN_42{suffix}");
    let transport = Arc::new(MockTransport::new(&dom, json!(null)));
    let sessions = manager_with_main(transport, ctx.session_id.as_str()).await;
    let tool = BrowserTool::new(sessions, BrowserUrlPolicy::new_allow_private());

    let snapshot = execute(
        &tool,
        json!({"action": "snapshot", "max_chars": MAX_DOM_SNAPSHOT_CHARS}),
        &ctx,
    )
    .await;
    let html = snapshot["html"].as_str().unwrap();
    assert_eq!(snapshot["truncated"], true);
    assert_eq!(html.chars().count(), MAX_DOM_SNAPSHOT_CHARS);
    assert!(!html.contains("BOUNDARY_SECRET"));
    assert!(html.ends_with("\n…[truncated]"));
}

#[tokio::test]
async fn browser_input_screenshot_dialog_and_close_actions_execute() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let transport = Arc::new(MockTransport::default());
    let sessions = manager_with_main(Arc::clone(&transport), ctx.session_id.as_str()).await;
    let tool = BrowserTool::new(Arc::clone(&sessions), BrowserUrlPolicy::new_allow_private());

    let screenshot = execute(
        &tool,
        json!({"action": "screenshot", "full_page": true}),
        &ctx,
    )
    .await;
    assert_eq!(screenshot["mime_type"], "image/png");
    assert_eq!(screenshot["full_page"], true);
    assert_eq!(screenshot["image_base64"], PNG_BASE64);
    let expected = base64::engine::general_purpose::STANDARD
        .decode(PNG_BASE64)
        .unwrap();
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(screenshot["image_base64"].as_str().unwrap())
        .unwrap();
    assert_eq!(decoded, expected);

    let click = execute(
        &tool,
        json!({"action": "click", "x": 40.0, "y": 50.0}),
        &ctx,
    )
    .await;
    assert_eq!(click["target"]["x"], 40.0);
    let selector = execute(
        &tool,
        json!({"action": "click", "selector": "#submit"}),
        &ctx,
    )
    .await;
    assert_eq!(selector["target"]["selector"], "#submit");
    let typed = execute(&tool, json!({"action": "type", "text": "héllo"}), &ctx).await;
    assert_eq!(typed["characters"], 5);
    assert!(typed.get("text").is_none());
    let dialog = execute(&tool, json!({"action": "dialog", "accept": false}), &ctx).await;
    assert_eq!(dialog["accepted"], false);
    assert_eq!(dialog["open"], false);
    let closed = execute(&tool, json!({"action": "close"}), &ctx).await;
    assert_eq!(closed["closed"], true);
    assert_eq!(sessions.session_count().await, 0);
    assert_eq!(transport.close_count(), 1);

    let commands = transport.commands().await;
    assert!(commands.iter().any(|command| {
        command.method == "Runtime.evaluate"
            && command.params["expression"]
                .as_str()
                .is_some_and(|expression| expression.contains("document.querySelector"))
    }));
    assert!(
        commands
            .iter()
            .any(|command| command.params["text"] == "héllo")
    );
}

#[tokio::test]
async fn browser_tool_rejects_invalid_arguments_without_transport_activity() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let transport = Arc::new(MockTransport::default());
    let sessions = manager_with_main(Arc::clone(&transport), ctx.session_id.as_str()).await;
    let tool = BrowserTool::new(sessions, BrowserUrlPolicy::new_allow_private());

    for args in [
        json!([]),
        json!({"action": "unknown"}),
        json!({"action": "snapshot", "max_chars": 0}),
        json!({"action": "click", "x": 9_999.0, "y": 0.0}),
        json!({"action": "click", "selector": "#a", "x": 1.0, "y": 2.0}),
        json!({"action": "type", "text": ""}),
        json!({"action": "evaluate", "expression": "  "}),
        json!({"action": "dialog", "accept": false, "prompt_text": "not allowed"}),
        json!({"action": "tabs", "unexpected": true}),
    ] {
        let error = tool.execute(args.clone(), &ctx).await.unwrap_err();
        assert!(
            matches!(error, HermesError::Validation(_)),
            "{args}: {error}"
        );
    }
    assert_eq!(transport.commands().await.len(), 0);
}

#[tokio::test]
async fn sessions_are_namespaced_and_history_and_lifecycle_are_bounded() {
    let first = Arc::new(MockTransport::default());
    let second = Arc::new(MockTransport::default());
    let sessions = BrowserSessionManager::with_config(SessionConfig {
        max_sessions: 2,
        max_url_history: 2,
        ..SessionConfig::default()
    });
    sessions
        .open_session("one", "main", first.clone())
        .await
        .unwrap();
    sessions
        .open_session("two", "main", second.clone())
        .await
        .unwrap();
    assert!(
        sessions
            .open_session("one", "main", first.clone())
            .await
            .is_err()
    );
    assert!(
        sessions
            .open_session("three", "main", Arc::new(MockTransport::default()))
            .await
            .is_err()
    );

    for index in 0..3 {
        sessions
            .record_navigation(
                "one",
                "main",
                &format!("https://example.test/{index}"),
                Some(format!("Title {index}")),
            )
            .await
            .unwrap();
    }
    let info = sessions.info("one", "main").await.unwrap();
    assert_eq!(
        info.url_history,
        ["https://example.test/1", "https://example.test/2"]
    );
    assert_eq!(info.last_title.as_deref(), Some("Title 2"));
    assert_eq!(sessions.list_sessions("one").await.len(), 1);
    assert_eq!(sessions.list_sessions("two").await.len(), 1);
    assert!(!sessions.close_session("one", "missing").await.unwrap());
    assert_eq!(sessions.close_all().await.unwrap(), 2);
    assert_eq!(sessions.session_count().await, 0);
    assert_eq!(first.close_count(), 1);
    assert_eq!(second.close_count(), 1);
}

#[tokio::test]
async fn expired_sessions_are_removed_and_transports_closed() {
    let transport = Arc::new(MockTransport::default());
    let sessions = BrowserSessionManager::new(Duration::from_millis(1));
    sessions
        .open_session("one", "main", transport.clone())
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert_eq!(sessions.cleanup_expired().await.unwrap(), 1);
    assert_eq!(sessions.session_count().await, 0);
    assert_eq!(transport.close_count(), 1);
    assert_eq!(sessions.cleanup_expired().await.unwrap(), 0);
}

#[tokio::test]
async fn page_drift_refuses_single_cdp_actions_before_input() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let transport = Arc::new(IdentityTransport::new("https://example.test/a", 10.0));
    let tool = ComputerUseTool::browser(transport.clone(), Viewport::default());
    execute(&tool, json!({"action": "screenshot"}), &ctx).await;
    transport.set_page("https://example.test/b", 20.0).await;

    for args in [
        json!({"action": "click", "x": 1, "y": 2}),
        json!({"action": "type", "text": "changed"}),
        json!({"action": "key", "key": "Enter"}),
    ] {
        let stopped = tool.execute(args, &ctx).await.unwrap();
        assert!(stopped.is_error);
        assert_eq!(stopped.metadata["code"], "stale_capture");
    }
    assert_eq!(transport.input_command_count().await, 0);
}

#[tokio::test]
async fn identity_read_errors_refuse_cdp_input_after_capture_and_before_input() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let transport = Arc::new(IdentityTransport::new("https://example.test/a", 10.0));
    let tool = ComputerUseTool::browser(transport.clone(), Viewport::default());

    transport.fail_identity_reads().await;
    execute(&tool, json!({"action": "screenshot"}), &ctx).await;
    transport.set_page("https://example.test/a", 10.0).await;
    let failed_capture = tool
        .execute(json!({"action": "click", "x": 1, "y": 2}), &ctx)
        .await
        .unwrap();
    assert!(failed_capture.is_error);
    assert_eq!(failed_capture.metadata["code"], "stale_capture");
    assert_eq!(transport.input_command_count().await, 0);

    execute(&tool, json!({"action": "screenshot"}), &ctx).await;
    transport.fail_identity_reads().await;
    let failed_live_read = tool
        .execute(json!({"action": "key", "key": "Enter"}), &ctx)
        .await
        .unwrap();
    assert!(failed_live_read.is_error);
    assert_eq!(failed_live_read.metadata["code"], "stale_capture");
    assert_eq!(transport.input_command_count().await, 0);
}

#[tokio::test]
async fn evicted_capture_fails_closed_for_single_and_batch_until_fresh_capture() {
    let directory = TempDir::new().unwrap();
    let first = context(directory.path());
    let transport = Arc::new(IdentityTransport::new("https://example.test/a", 10.0));
    let tool = ComputerUseTool::browser(transport.clone(), Viewport::default());
    execute(&tool, json!({"action": "screenshot"}), &first).await;

    for _ in 0..256 {
        let filler = context(directory.path());
        execute(&tool, json!({"action": "screenshot"}), &filler).await;
    }

    let single = tool
        .execute(json!({"action": "mouse_move", "x": 1, "y": 2}), &first)
        .await
        .unwrap();
    assert!(single.is_error);
    assert_eq!(single.metadata["error_kind"], "stale_capture");
    assert_eq!(single.metadata["code"], "stale_capture");
    let batch = tool
        .execute(
            json!({
                "action": "run_steps",
                "steps": [{"action": "mouse_move", "x": 1, "y": 2}]
            }),
            &first,
        )
        .await
        .unwrap();
    assert!(batch.is_error);
    assert_eq!(batch.metadata["error_kind"], "stale_capture");
    assert_eq!(batch.metadata["code"], "stale_capture");
    assert_eq!(batch.metadata["completed"], 0);
    assert_eq!(batch.metadata["failed_step"], 1);
    assert_eq!(transport.input_command_count().await, 0);

    execute(&tool, json!({"action": "screenshot"}), &first).await;
    let recovered_single = tool
        .execute(json!({"action": "mouse_move", "x": 1, "y": 2}), &first)
        .await
        .unwrap();
    assert!(!recovered_single.is_error);
    let recovered_batch = tool
        .execute(
            json!({
                "action": "run_steps",
                "steps": [{"action": "mouse_move", "x": 1, "y": 2}]
            }),
            &first,
        )
        .await
        .unwrap();
    assert!(!recovered_batch.is_error);
    assert_eq!(transport.input_command_count().await, 2);
}

#[tokio::test]
async fn computer_use_mouse_keyboard_and_scroll_actions_execute() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let transport = Arc::new(MockTransport::default());
    let tool = ComputerUseTool::browser(transport.clone(), Viewport::new(640, 480).unwrap());
    assert_eq!(tool.name(), "computer_use");
    assert_eq!(tool.toolset(), "computer_use");
    let schema = tool.parameters_schema();
    let actions = schema["properties"]["action"]["enum"].as_array().unwrap();
    assert_eq!(actions.len(), 15);
    assert!(actions.contains(&json!("run_steps")));
    assert!(actions.contains(&json!("controls")));
    assert!(actions.contains(&json!("set_value")));

    for (args, action) in [
        (
            json!({"action": "mouse_move", "x": 10.0, "y": 20.0}),
            "mouse_move",
        ),
        (
            json!({"action": "left_click", "x": 10.0, "y": 20.0}),
            "left_click",
        ),
        (
            json!({"action": "right_click", "x": 10.0, "y": 20.0}),
            "right_click",
        ),
        (
            json!({"action": "double_click", "x": 10.0, "y": 20.0}),
            "double_click",
        ),
        (json!({"action": "type", "text": "hé"}), "type"),
        (json!({"action": "set_value", "text": "hé"}), "set_value"),
        (json!({"action": "key", "key": "Enter"}), "key"),
        (
            json!({"action": "scroll", "x": 10.0, "y": 20.0, "delta_y": -120.0}),
            "scroll",
        ),
    ] {
        let result = execute(&tool, args, &ctx).await;
        assert_eq!(result["action"], action);
    }

    let commands = transport.commands().await;
    assert_eq!(commands.len(), 16);
    assert_eq!(commands[0].params["type"], "mouseMoved");
    assert_eq!(commands[9].method, "Runtime.evaluate");
    assert_eq!(commands[10].method, "Input.insertText");
    assert_eq!(commands[10].params["text"], "hé");
    assert_eq!(commands[11].method, "Runtime.evaluate");
    assert_eq!(commands[12].method, "Runtime.evaluate");
    assert!(
        commands[12].params["expression"]
            .as_str()
            .unwrap()
            .contains("element.value=text")
    );
    assert_eq!(commands[13].method, "Input.dispatchKeyEvent");
    assert_eq!(commands[13].params["key"], "Enter");
    assert_eq!(commands[13].params["text"], "\r");
    assert_eq!(commands[14].params["type"], "keyUp");
    assert_eq!(commands[15].params["type"], "mouseWheel");
    assert_eq!(commands[15].params["deltaY"], -120.0);
    assert!(
        commands
            .iter()
            .any(|command| command.params["text"] == "hé")
    );
}

#[tokio::test]
async fn computer_use_live_gestures_keep_buttons_modifiers_and_alt_normalization() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let transport = Arc::new(MockTransport::default());
    let tool = ComputerUseTool::browser(transport.clone(), Viewport::new(640, 480).unwrap());

    let double = execute(
        &tool,
        json!({
            "action": "double_click",
            "x": 10.0,
            "y": 20.0,
            "button": "right",
            "modifiers": ["option"],
        }),
        &ctx,
    )
    .await;
    assert_eq!(double["button"], "right");
    assert_eq!(double["click_count"], 2);
    assert_eq!(double["modifiers"], json!(["alt"]));

    let drag = execute(
        &tool,
        json!({
            "action": "drag",
            "from_x": 10.0,
            "from_y": 20.0,
            "to_x": 100.0,
            "to_y": 120.0,
            "button": "middle",
            "modifiers": ["option", "shift"],
        }),
        &ctx,
    )
    .await;
    assert_eq!(drag["from_x"], 10.0);
    assert_eq!(drag["to_y"], 120.0);
    assert_eq!(drag["button"], "middle");
    assert_eq!(drag["modifiers"], json!(["alt", "shift"]));

    let combo = execute(&tool, json!({"action": "key", "key": "option+Tab"}), &ctx).await;
    assert_eq!(combo["key"], "tab");
    assert_eq!(combo["modifiers"], json!(["alt"]));

    let commands = transport.commands().await;
    assert!(commands.iter().any(|command| {
        command.method == "Input.dispatchMouseEvent"
            && command.params["type"] == "mousePressed"
            && command.params["button"] == "right"
            && command.params["clickCount"] == 2
            && command.params["modifiers"] == 1
    }));
    assert!(commands.iter().any(|command| {
        command.method == "Input.dispatchMouseEvent"
            && command.params["type"] == "mouseMoved"
            && command.params["button"] == "middle"
            && command.params["buttons"] == 4
            && command.params["modifiers"] == 9
    }));
    assert!(commands.iter().any(|command| {
        command.method == "Input.dispatchKeyEvent"
            && command.params["key"] == "Tab"
            && command.params["modifiers"] == 1
    }));

    let prepared = tool
        .prepare_approval(
            &json!({
                "action": "drag",
                "from_element": 3,
                "to_element": 5,
                "button": "right",
                "modifiers": ["option"],
            }),
            &ctx,
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        prepared.summary_fields["description"],
        "drag 3 \u{2192} 5 with the right button holding 'alt'"
    );
}

#[tokio::test]
async fn computer_use_rejects_unknown_modifiers_and_conflicting_fixed_button_before_cdp() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let transport = Arc::new(MockTransport::default());
    let tool = ComputerUseTool::browser(transport.clone(), Viewport::new(640, 480).unwrap());

    for args in [
        json!({"action": "click", "x": 10.0, "y": 20.0, "modifiers": ["hyper"]}),
        json!({"action": "double_click", "x": 10.0, "y": 20.0, "modifiers": ["super"]}),
        json!({
            "action": "drag",
            "from_x": 10.0,
            "from_y": 20.0,
            "to_x": 30.0,
            "to_y": 40.0,
            "modifiers": ["bogus"]
        }),
        json!({
            "action": "run_steps",
            "steps": [{
                "action": "click",
                "x": 10.0,
                "y": 20.0,
                "modifiers": ["hyper"]
            }]
        }),
        json!({"action": "right_click", "x": 10.0, "y": 20.0, "button": "left"}),
        json!({"action": "middle_click", "x": 10.0, "y": 20.0, "button": "right"}),
        json!({"action": "left_click", "x": 10.0, "y": 20.0, "button": "middle"}),
    ] {
        let error = tool.execute(args.clone(), &ctx).await.unwrap_err();
        assert!(
            matches!(error, HermesError::Validation(_)),
            "{args}: {error}"
        );
    }
    assert_eq!(transport.commands().await.len(), 0);

    let matching = execute(
        &tool,
        json!({
            "action": "right_click",
            "x": 10.0,
            "y": 20.0,
            "button": "right"
        }),
        &ctx,
    )
    .await;
    assert_eq!(matching["button"], "right");
    assert_eq!(transport.commands().await.len(), 2);
}

#[tokio::test]
async fn computer_use_live_element_drag_verifies_captured_snapshot_against_fresh_state() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let window_state = json!({
        "screenshot_width": 200,
        "screenshot_height": 100,
        "snapshot_id": "s1",
        "elements": [
            {
                "element_index": 0,
                "role": "button",
                "label": "Card",
                "element_token": "card-token",
                "frame": {"x": 10, "y": 10, "w": 40, "h": 20},
                "screenshot_frame": {"x": 10, "y": 10, "w": 40, "h": 20}
            },
            {
                "element_index": 1,
                "role": "button",
                "label": "Bin",
                "element_token": "bin-token",
                "frame": {"x": 120, "y": 50, "w": 40, "h": 20},
                "screenshot_frame": {"x": 120, "y": 50, "w": 40, "h": 20}
            }
        ]
    });
    let backend = Arc::new(WindowStateBackend::new(window_state.clone()));
    let tool = ComputerUseTool::new(
        Arc::clone(&backend) as Arc<dyn DesktopBackend>,
        Viewport::new(640, 480).unwrap(),
    );

    let captured = execute(&tool, json!({"action": "screenshot"}), &ctx).await;
    assert_eq!(captured["action"], "screenshot");

    let dragged = execute(
        &tool,
        json!({
            "action": "drag",
            "from_element": 0,
            "to_element": 1,
            "from_coordinate": [1, 2],
            "to_coordinate": [3, 4],
        }),
        &ctx,
    )
    .await;
    assert_eq!(dragged["element_drag_verified"], true);
    assert_eq!(dragged["from_x"], 30.0);
    assert_eq!(dragged["from_y"], 20.0);
    assert_eq!(dragged["to_x"], 140.0);
    assert_eq!(dragged["to_y"], 60.0);
    let drags = backend.drags().await;
    assert_eq!(drags.len(), 1);
    assert_eq!(drags[0].0, 30.0);
    assert_eq!(drags[0].1, 20.0);
    assert_eq!(drags[0].2, 140.0);
    assert_eq!(drags[0].3, 60.0);

    let blocked = json!({
        "screenshot_width": 200,
        "screenshot_height": 100,
        "snapshot_id": "s1",
        "elements": window_state["elements"].clone(),
        "popups": [{"bounds": {"x": 15, "y": 15, "width": 30, "height": 30}}]
    });
    backend.set_state(blocked).await;
    let error = tool
        .execute(
            json!({"action": "drag", "from_element": 0, "to_element": 1}),
            &ctx,
        )
        .await
        .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("No input was sent"), "{message}");
    assert!(
        message.contains("Capture again before dragging by visible coordinates."),
        "{message}"
    );
    assert_eq!(backend.drags().await.len(), 1);

    let moved = json!({
        "screenshot_width": 200,
        "screenshot_height": 100,
        "snapshot_id": "s2",
        "elements": [
            {
                "element_index": 0,
                "role": "button",
                "label": "Card",
                "element_token": "card-token",
                "frame": {"x": 30, "y": 10, "w": 40, "h": 20},
                "screenshot_frame": {"x": 30, "y": 10, "w": 40, "h": 20}
            },
            window_state["elements"][1].clone()
        ]
    });
    backend.set_state(moved).await;
    let error = tool
        .execute(
            json!({"action": "drag", "from_element": 0, "to_element": 1}),
            &ctx,
        )
        .await
        .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("No input was sent"), "{message}");
    assert!(
        message.contains("Capture again before dragging by visible coordinates."),
        "{message}"
    );
    assert_eq!(backend.drags().await.len(), 1);

    let replaced = json!({
        "screenshot_width": 200,
        "screenshot_height": 100,
        "snapshot_id": "s2",
        "elements": [
            window_state["elements"][0].clone(),
            {
                "element_index": 1,
                "role": "button",
                "label": "Bin",
                "element_token": "replacement-token",
                "frame": {"x": 120, "y": 50, "w": 40, "h": 20},
                "screenshot_frame": {"x": 120, "y": 50, "w": 40, "h": 20}
            }
        ]
    });
    backend.set_state(replaced).await;
    let error = tool
        .execute(
            json!({"action": "drag", "from_element": 0, "to_element": 1}),
            &ctx,
        )
        .await
        .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("No input was sent"), "{message}");
    assert!(
        message.contains("Capture again before dragging by visible coordinates."),
        "{message}"
    );
    assert_eq!(backend.drags().await.len(), 1);
}

#[tokio::test]
async fn computer_use_stale_caller_window_state_cannot_bypass_live_drag_verification() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let stale_state = json!({
        "screenshot_width": 200,
        "screenshot_height": 100,
        "snapshot_id": "s1",
        "elements": [
            {
                "element_index": 0,
                "role": "button",
                "label": "Card",
                "element_token": "card-token",
                "frame": {"x": 10, "y": 10, "w": 40, "h": 20},
                "screenshot_frame": {"x": 10, "y": 10, "w": 40, "h": 20}
            },
            {
                "element_index": 1,
                "role": "button",
                "label": "Bin",
                "element_token": "bin-token",
                "frame": {"x": 120, "y": 50, "w": 40, "h": 20},
                "screenshot_frame": {"x": 120, "y": 50, "w": 40, "h": 20}
            }
        ]
    });
    let moved_state = json!({
        "screenshot_width": 200,
        "screenshot_height": 100,
        "snapshot_id": "s2",
        "elements": [
            {
                "element_index": 0,
                "role": "button",
                "label": "Card",
                "element_token": "card-token",
                "frame": {"x": 30, "y": 10, "w": 40, "h": 20},
                "screenshot_frame": {"x": 30, "y": 10, "w": 40, "h": 20}
            },
            stale_state["elements"][1].clone()
        ]
    });
    let transport = Arc::new(MockTransport::default());
    let backend = Arc::new(CdpLiveWindowBackend::new(
        stale_state.clone(),
        Arc::clone(&transport),
    ));
    let tool = ComputerUseTool::new(
        Arc::clone(&backend) as Arc<dyn DesktopBackend>,
        Viewport::new(640, 480).unwrap(),
    );
    let captured = execute(&tool, json!({"action": "screenshot"}), &ctx).await;
    assert_eq!(captured["action"], "screenshot");

    backend.set_state(moved_state).await;
    let error = tool
        .execute(
            json!({
                "action": "drag",
                "from_element": 0,
                "to_element": 1,
                "window_state": stale_state,
            }),
            &ctx,
        )
        .await
        .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("No input was sent"), "{message}");
    assert!(
        message.contains("Capture again before dragging by visible coordinates."),
        "{message}"
    );
    assert!(
        transport.commands().await.is_empty(),
        "a stale caller window_state must not dispatch a drag through CDP"
    );
}

#[tokio::test]
async fn computer_use_live_run_steps_wires_gesture_arguments_through_guard() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let transport = Arc::new(MockTransport::default());
    let tool = ComputerUseTool::browser(transport.clone(), Viewport::new(640, 480).unwrap());
    let result = execute(
        &tool,
        json!({
            "action": "run_steps",
            "steps": [
                {
                    "action": "double_click",
                    "x": 10,
                    "y": 20,
                    "button": "right",
                    "modifiers": ["option"]
                },
                {
                    "action": "drag",
                    "from_x": 5,
                    "from_y": 6,
                    "to_x": 50,
                    "to_y": 60,
                    "button": "middle",
                    "modifiers": ["option", "shift"]
                },
                {"action": "key", "key": "option+Tab"}
            ]
        }),
        &ctx,
    )
    .await;
    assert_eq!(result["ok"], true);
    assert_eq!(result["completed"], 3);
    let commands = transport.commands().await;
    assert!(commands.iter().any(|command| {
        command.params["type"] == "mousePressed"
            && command.params["button"] == "right"
            && command.params["modifiers"] == 1
    }));
    assert!(commands.iter().any(|command| {
        command.params["type"] == "mouseMoved"
            && command.params["button"] == "middle"
            && command.params["modifiers"] == 9
    }));
    assert!(
        commands
            .iter()
            .any(|command| { command.params["key"] == "Tab" && command.params["modifiers"] == 1 })
    );
}

#[tokio::test]
async fn computer_use_screenshots_and_annotations_redact_and_cleanup() {
    let directory = TempDir::new().unwrap();
    let mut invocation_secrets = SecretScope::in_memory();
    invocation_secrets
        .set("TURN_SECRET", "turn-secret-456")
        .unwrap();
    let ctx = context_with_secrets(directory.path(), invocation_secrets);
    let mut configured_secrets = SecretScope::in_memory();
    configured_secrets
        .set("ANNOTATION_SECRET", "overlay-secret-123")
        .unwrap();
    let transport = Arc::new(MockTransport::default());
    let tool = ComputerUseTool::browser(transport.clone(), Viewport::default()).with_redactor(
        VaultPreviewRedactor::with_secrets(Arc::new(configured_secrets)),
    );

    let screenshot = execute(&tool, json!({"action": "screenshot"}), &ctx).await;
    assert_eq!(screenshot["action"], "screenshot");
    assert_eq!(screenshot["image_base64"], PNG_BASE64);
    assert_eq!(screenshot["full_page"], false);

    let annotated = execute(
        &tool,
        json!({
            "action": "annotate_preview",
            "annotation": "overlay-secret-123 turn-secret-456",
        }),
        &ctx,
    )
    .await;
    assert_eq!(annotated["full_page"], true);
    assert!(!annotated.to_string().contains("overlay-secret-123"));
    assert!(!annotated.to_string().contains("turn-secret-456"));
    assert_eq!(annotated["image_base64"], PNG_BASE64);

    let commands = transport.commands().await;
    assert_eq!(commands.len(), 7);
    assert_eq!(commands[0].method, "Page.captureScreenshot");
    // The capture records the live page identity it was taken on, before the
    // control listing reads the same page.
    assert_eq!(commands[1].method, "Runtime.evaluate");
    assert!(
        commands[1].params["expression"]
            .as_str()
            .unwrap()
            .contains("document.title")
    );
    assert_eq!(commands[2].method, "Runtime.evaluate");
    assert_eq!(commands[3].method, "Runtime.evaluate");
    assert!(
        commands[3].params["expression"]
            .as_str()
            .unwrap()
            .contains("note.textContent=")
    );
    assert_eq!(commands[4].method, "Page.getLayoutMetrics");
    assert_eq!(commands[5].method, "Page.captureScreenshot");
    assert_eq!(commands[5].params["captureBeyondViewport"], true);
    assert!(commands[5].params["clip"].is_object());
    assert!(
        commands[6].params["expression"]
            .as_str()
            .unwrap()
            .contains("note.remove()")
    );
}

#[tokio::test]
async fn computer_use_screenshot_dedup_requires_confirmed_model_delivery() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let transport = Arc::new(MockTransport::default());
    let tool = ComputerUseTool::browser(transport.clone(), Viewport::default());

    // Capturing is not delivery: the result is pending until a runner confirms
    // the image reached the model, so the next identical capture still carries
    // the pixels.
    let first = execute(&tool, json!({"action": "screenshot"}), &ctx).await;
    assert_eq!(first["image_base64"], PNG_BASE64);
    assert_eq!(first["screenshot_delivery_pending"], true);
    assert_eq!(tool.screenshot_ledger().tracked_sessions(), 0);

    let second = execute(&tool, json!({"action": "screenshot"}), &ctx).await;
    assert_eq!(second["image_base64"], PNG_BASE64);
    let ticket = second["screenshot_delivery_ticket"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(tool.confirm_delivered_screenshot(ctx.session_id.as_str(), &ticket));
    assert_eq!(tool.screenshot_ledger().tracked_sessions(), 1);

    let omitted = execute(&tool, json!({"action": "screenshot"}), &ctx).await;
    assert_eq!(omitted["screen_unchanged"], true);
    assert_eq!(omitted.get("image_base64"), None);
    assert_eq!(
        transport
            .commands()
            .await
            .iter()
            .filter(|command| command.method == "Page.captureScreenshot")
            .count(),
        3,
        "the omitted capture still reads the pixels before deciding"
    );

    // A request-level image strip dropped the frame the model was shown.
    assert!(tool.forget_delivered_screenshots(ctx.session_id.as_str()));
    let redelivered = execute(&tool, json!({"action": "screenshot"}), &ctx).await;
    assert_eq!(redelivered["image_base64"], PNG_BASE64);
}

/// Dispatcher reporting one lost input reply after an answered step.
struct LostReplyDispatcher {
    calls: AtomicUsize,
}

#[async_trait]
impl StepDispatcher for LostReplyDispatcher {
    async fn dispatch(&self, _step: &BatchStep) -> Result<StepVerdict, StepErrorKind> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(if call == 0 {
            StepVerdict::Verified
        } else {
            StepVerdict::Uncertain
        })
    }
}

#[tokio::test]
async fn a_lost_input_reply_stops_a_public_batch_and_asks_for_fresh_state() {
    let batch = StepBatch::preflight(
        &json!({
            "action": "run_steps",
            "steps": [
                {"action": "type", "text": "first"},
                {"action": "key", "key": "Enter"},
                {"action": "left_click", "x": 1, "y": 2}
            ]
        }),
        Viewport::default(),
    )
    .unwrap();
    let dispatcher = LostReplyDispatcher {
        calls: AtomicUsize::new(0),
    };

    let receipt = run_steps(&batch, &dispatcher, &AllowAllLease)
        .await
        .unwrap();

    assert_eq!(receipt.completed, 1);
    assert_eq!(receipt.failed_step, Some(2));
    assert_eq!(receipt.verdict, Some(StepVerdict::Uncertain));
    assert_eq!(receipt.error_kind, None);
    assert_eq!(
        dispatcher.calls.load(Ordering::SeqCst),
        2,
        "the third input of the batch is never dispatched"
    );
    let output = receipt.to_json();
    assert_eq!(output["verdict"], "uncertain");
    assert_eq!(output["next_step"], "fresh_state");
    assert_eq!(output["note"], UNCERTAIN_OUTCOME_NOTE);
}

#[tokio::test]
async fn computer_use_rejects_unsafe_or_invalid_actions_without_backend_calls() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let transport = Arc::new(MockTransport::default());
    let tool = ComputerUseTool::browser(transport.clone(), Viewport::new(100, 50).unwrap());

    for args in [
        json!({"action": "mouse_move", "x": 100.0, "y": 0.0}),
        json!({"action": "left_click", "x": -1.0, "y": 0.0}),
        json!({"action": "right_click", "x": 0.0, "y": 50.0}),
        json!({"action": "key", "key": "Ctrl+"}),
        json!({"action": "key", "key": ""}),
        json!({"action": "type", "text": ""}),
        json!({"action": "scroll", "x": 0.0, "y": 0.0}),
        json!({"action": "scroll", "x": 0.0, "y": 0.0, "delta_y": 10_001.0}),
        json!({"action": "annotate_preview", "annotation": "  "}),
        json!({"action": "screenshot", "full_page": "yes"}),
        json!({"action": "spawn_shell"}),
    ] {
        let error = tool.execute(args.clone(), &ctx).await.unwrap_err();
        assert!(
            matches!(error, HermesError::Validation(_)),
            "{args}: {error}"
        );
    }
    assert_eq!(transport.commands().await.len(), 0);
}

#[tokio::test]
async fn browser_desktop_backend_validates_direct_calls() {
    let transport = Arc::new(MockTransport::default());
    let backend = BrowserDesktopBackend::new(transport.clone());

    assert!(backend.mouse_move(f64::NAN, 0.0).await.is_err());
    assert!(backend.mouse_move(-1.0, 0.0).await.is_err());
    assert!(backend.click(0.0, 0.0, MouseButton::Left, 0).await.is_err());
    assert!(
        backend
            .click(0.0, 0.0, MouseButton::Right, 3)
            .await
            .is_err()
    );
    assert!(backend.type_text("").await.is_err());
    assert!(backend.scroll(0.0, 0.0, 0.0, 0.0).await.is_err());
    assert!(backend.key("Ctrl+C").await.is_err());
    let unknown = vec!["hyper".to_owned()];
    assert!(
        backend
            .click_with_modifiers(0.0, 0.0, MouseButton::Left, 1, &unknown)
            .await
            .is_err()
    );
    assert!(
        backend
            .drag(0.0, 0.0, 1.0, 1.0, MouseButton::Left, &unknown)
            .await
            .is_err()
    );
    assert!(backend.key_combo("Tab", &unknown).await.is_err());
    assert_eq!(transport.commands().await.len(), 0);
}

/// Desktop backend which records every annotation it is asked to paint.
#[derive(Default)]
struct RecordingBackend {
    annotations: Mutex<Vec<String>>,
}

#[async_trait]
impl DesktopBackend for RecordingBackend {
    async fn mouse_move(&self, _x: f64, _y: f64) -> HermesResult<()> {
        Ok(())
    }

    async fn click(
        &self,
        _x: f64,
        _y: f64,
        _button: MouseButton,
        _click_count: u8,
    ) -> HermesResult<()> {
        Ok(())
    }

    async fn type_text(&self, _text: &str) -> HermesResult<()> {
        Ok(())
    }

    async fn key(&self, _key: &str) -> HermesResult<()> {
        Ok(())
    }

    async fn scroll(&self, _x: f64, _y: f64, _delta_x: f64, _delta_y: f64) -> HermesResult<()> {
        Ok(())
    }

    async fn screenshot(&self, _full_page: bool) -> HermesResult<String> {
        Ok(PNG_BASE64.to_owned())
    }

    async fn annotate_preview(&self, annotation: &str, _full_page: bool) -> HermesResult<String> {
        self.annotations.lock().await.push(annotation.to_owned());
        Ok(PNG_BASE64.to_owned())
    }
}

/// Desktop backend whose live window state can move while drags go to CDP.
struct CdpLiveWindowBackend {
    state: Mutex<Value>,
    cdp: BrowserDesktopBackend,
}

impl CdpLiveWindowBackend {
    fn new(state: Value, transport: Arc<MockTransport>) -> Self {
        Self {
            state: Mutex::new(state),
            cdp: BrowserDesktopBackend::new(transport),
        }
    }

    async fn set_state(&self, state: Value) {
        *self.state.lock().await = state;
    }
}

#[async_trait]
impl DesktopBackend for CdpLiveWindowBackend {
    async fn mouse_move(&self, _x: f64, _y: f64) -> HermesResult<()> {
        Ok(())
    }

    async fn click(
        &self,
        _x: f64,
        _y: f64,
        _button: MouseButton,
        _click_count: u8,
    ) -> HermesResult<()> {
        Ok(())
    }

    async fn type_text(&self, _text: &str) -> HermesResult<()> {
        Ok(())
    }

    async fn key(&self, _key: &str) -> HermesResult<()> {
        Ok(())
    }

    async fn scroll(&self, _x: f64, _y: f64, _delta_x: f64, _delta_y: f64) -> HermesResult<()> {
        Ok(())
    }

    async fn screenshot(&self, _full_page: bool) -> HermesResult<String> {
        Ok(PNG_BASE64.to_owned())
    }

    async fn annotate_preview(&self, _annotation: &str, _full_page: bool) -> HermesResult<String> {
        Ok(PNG_BASE64.to_owned())
    }

    async fn observe_window_state(&self) -> Option<Value> {
        Some(self.state.lock().await.clone())
    }

    async fn drag(
        &self,
        from_x: f64,
        from_y: f64,
        to_x: f64,
        to_y: f64,
        button: MouseButton,
        modifiers: &[String],
    ) -> HermesResult<()> {
        self.cdp
            .drag(from_x, from_y, to_x, to_y, button, modifiers)
            .await
    }
}

type RecordedDrag = (f64, f64, f64, f64, MouseButton, Vec<String>);

/// Desktop backend whose live window state and drags the test can inspect.
struct WindowStateBackend {
    state: Mutex<Value>,
    drags: Mutex<Vec<RecordedDrag>>,
}

impl WindowStateBackend {
    fn new(state: Value) -> Self {
        Self {
            state: Mutex::new(state),
            drags: Mutex::new(Vec::new()),
        }
    }

    async fn set_state(&self, state: Value) {
        *self.state.lock().await = state;
    }

    async fn drags(&self) -> Vec<RecordedDrag> {
        self.drags.lock().await.clone()
    }
}

#[async_trait]
impl DesktopBackend for WindowStateBackend {
    async fn mouse_move(&self, _x: f64, _y: f64) -> HermesResult<()> {
        Ok(())
    }

    async fn click(
        &self,
        _x: f64,
        _y: f64,
        _button: MouseButton,
        _click_count: u8,
    ) -> HermesResult<()> {
        Ok(())
    }

    async fn type_text(&self, _text: &str) -> HermesResult<()> {
        Ok(())
    }

    async fn key(&self, _key: &str) -> HermesResult<()> {
        Ok(())
    }

    async fn scroll(&self, _x: f64, _y: f64, _delta_x: f64, _delta_y: f64) -> HermesResult<()> {
        Ok(())
    }

    async fn screenshot(&self, _full_page: bool) -> HermesResult<String> {
        Ok(PNG_BASE64.to_owned())
    }

    async fn annotate_preview(&self, _annotation: &str, _full_page: bool) -> HermesResult<String> {
        Ok(PNG_BASE64.to_owned())
    }

    async fn observe_window_state(&self) -> Option<Value> {
        Some(self.state.lock().await.clone())
    }

    async fn drag(
        &self,
        from_x: f64,
        from_y: f64,
        to_x: f64,
        to_y: f64,
        button: MouseButton,
        modifiers: &[String],
    ) -> HermesResult<()> {
        self.drags
            .lock()
            .await
            .push((from_x, from_y, to_x, to_y, button, modifiers.to_vec()));
        Ok(())
    }
}

#[tokio::test]
async fn computer_use_annotate_preview_redacts_before_painting() {
    let directory = TempDir::new().unwrap();
    let mut secrets = SecretScope::in_memory();
    secrets.set("ANNOTATE_SECRET", "paint-secret-789").unwrap();
    let ctx = context_with_secrets(directory.path(), secrets);
    let backend = Arc::new(RecordingBackend::default());
    let tool = ComputerUseTool::new(
        Arc::clone(&backend) as Arc<dyn DesktopBackend>,
        Viewport::default(),
    );

    let annotated = execute(
        &tool,
        json!({
            "action": "annotate_preview",
            "annotation": "annotating paint-secret-789",
        }),
        &ctx,
    )
    .await;
    assert_eq!(annotated["image_base64"], PNG_BASE64);
    assert!(!annotated.to_string().contains("paint-secret-789"));

    // The secret never reached the painter, so it can never be burned into
    // the preview pixels: only the redacted text was painted.
    let painted = backend.annotations.lock().await.clone();
    assert_eq!(painted, ["annotating [REDACTED]"]);
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct LoopbackTarget {
    target_id: String,
    browser_context_id: String,
}

#[derive(Default)]
struct LoopbackBehavior {
    create_reply_delay: Option<Duration>,
    evaluation_reply_delay: Option<Duration>,
    extra_create_targets: usize,
    suppress_next_create_target: bool,
    close_next_target_connection: bool,
}

/// Minimal loopback CDP peer used by the lazy-connection tool tests.
struct LoopbackCdpServer {
    endpoint: String,
    commands: Arc<Mutex<Vec<RecordedCommand>>>,
    behavior: Arc<Mutex<LoopbackBehavior>>,
    targets: Arc<Mutex<Vec<LoopbackTarget>>>,
    task: JoinHandle<()>,
}

impl LoopbackCdpServer {
    #[allow(clippy::too_many_lines)]
    async fn start() -> Self {
        use axum::extract::State;
        use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
        use axum::response::IntoResponse;
        use axum::routing::get;
        use axum::{Json, Router};
        use futures_util::StreamExt;

        #[derive(Clone)]
        struct State_ {
            socket_url: String,
            commands: Arc<Mutex<Vec<RecordedCommand>>>,
            behavior: Arc<Mutex<LoopbackBehavior>>,
            targets: Arc<Mutex<Vec<LoopbackTarget>>>,
            next_id: Arc<AtomicUsize>,
        }

        async fn version(State(state): State<State_>) -> Json<Value> {
            Json(json!({
                "Browser": "HermesMock/1.0",
                "Protocol-Version": "1.3",
                "webSocketDebuggerUrl": state.socket_url,
            }))
        }

        async fn targets(State(state): State<State_>) -> Json<Value> {
            Json(json!([{
                "id": "hermes",
                "type": "page",
                "title": "Loopback tool page",
                "url": "about:blank",
                "webSocketDebuggerUrl": state.socket_url,
            }]))
        }

        async fn upgrade(
            State(state): State<State_>,
            websocket: WebSocketUpgrade,
        ) -> impl IntoResponse {
            websocket.on_upgrade(move |socket| serve(socket, state))
        }

        async fn serve(mut socket: WebSocket, state: State_) {
            while let Some(Ok(message)) = socket.next().await {
                let Message::Text(text) = message else {
                    continue;
                };
                let Ok(request) = serde_json::from_str::<Value>(&text) else {
                    continue;
                };
                let Some(id) = request.get("id").and_then(Value::as_u64) else {
                    continue;
                };
                let method = request
                    .get("method")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let params = request.get("params").cloned().unwrap_or_else(|| json!({}));
                state.commands.lock().await.push(RecordedCommand {
                    method: method.clone(),
                    params: params.clone(),
                    session_id: request
                        .get("sessionId")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                });
                let (delay, close_target_connection) = {
                    let mut behavior = state.behavior.lock().await;
                    match method.as_str() {
                        "Target.createTarget" => (behavior.create_reply_delay.take(), false),
                        "Runtime.evaluate" => (behavior.evaluation_reply_delay.take(), false),
                        "Target.closeTarget" => (
                            None,
                            std::mem::take(&mut behavior.close_next_target_connection),
                        ),
                        _ => (None, false),
                    }
                };
                let result = match method.as_str() {
                    "Target.createBrowserContext" => {
                        let seq = state.next_id.fetch_add(1, Ordering::SeqCst);
                        json!({"browserContextId": format!("ctx-{seq}")})
                    }
                    "Target.getTargets" => {
                        let infos = state
                            .targets
                            .lock()
                            .await
                            .iter()
                            .map(|target| {
                                json!({
                                    "targetId": target.target_id,
                                    "type": "page",
                                    "url": "about:blank",
                                    "browserContextId": target.browser_context_id,
                                })
                            })
                            .collect::<Vec<_>>();
                        json!({"targetInfos": infos})
                    }
                    "Target.createTarget" => {
                        let browser_context_id = params
                            .get("browserContextId")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned();
                        let (extra_targets, suppress_target) = {
                            let mut behavior = state.behavior.lock().await;
                            (
                                std::mem::take(&mut behavior.extra_create_targets),
                                std::mem::take(&mut behavior.suppress_next_create_target),
                            )
                        };
                        let mut primary_target_id = None;
                        if !suppress_target {
                            for index in 0..=extra_targets {
                                let seq = state.next_id.fetch_add(1, Ordering::SeqCst);
                                let target_id = format!("target-{seq}");
                                if index == 0 {
                                    primary_target_id = Some(target_id.clone());
                                }
                                state.targets.lock().await.push(LoopbackTarget {
                                    target_id,
                                    browser_context_id: browser_context_id.clone(),
                                });
                            }
                        }
                        json!({"targetId": primary_target_id.unwrap_or_default()})
                    }
                    "Target.attachToTarget" => {
                        let seq = state.next_id.fetch_add(1, Ordering::SeqCst);
                        json!({"sessionId": format!("sid-{seq}")})
                    }
                    "Target.closeTarget" => {
                        let target_id = params.get("targetId").and_then(Value::as_str);
                        state
                            .targets
                            .lock()
                            .await
                            .retain(|target| Some(target.target_id.as_str()) != target_id);
                        json!({"success": true})
                    }
                    "Target.disposeBrowserContext" => {
                        let context_id = params.get("browserContextId").and_then(Value::as_str);
                        state.targets.lock().await.retain(|target| {
                            Some(target.browser_context_id.as_str()) != context_id
                        });
                        json!({})
                    }
                    "Page.navigate" => json!({
                        "frameId": "main",
                        "loaderId": "loader-1",
                        "title": "Navigated loopback page",
                    }),
                    "Runtime.evaluate" => json!({
                        "result": {"type": "object", "value": "<html><body>ok</body></html>"}
                    }),
                    _ => json!({}),
                };
                if let Some(delay) = delay {
                    tokio::time::sleep(delay).await;
                }
                if close_target_connection {
                    return;
                }
                let response = json!({"id": id, "result": result});
                if socket
                    .send(Message::Text(response.to_string().into()))
                    .await
                    .is_err()
                {
                    break;
                }
            }
        }

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let endpoint = format!("http://{address}");
        let socket_url = format!("ws://{address}/devtools/browser/hermes");
        let commands: Arc<Mutex<Vec<RecordedCommand>>> = Arc::default();
        let behavior: Arc<Mutex<LoopbackBehavior>> = Arc::default();
        let target_list: Arc<Mutex<Vec<LoopbackTarget>>> = Arc::default();
        let state = State_ {
            socket_url,
            commands: Arc::clone(&commands),
            behavior: Arc::clone(&behavior),
            targets: Arc::clone(&target_list),
            next_id: Arc::new(AtomicUsize::new(1)),
        };
        let app = Router::new()
            .route("/json/version", get(version))
            .route("/json/list", get(targets))
            .route("/devtools/browser/hermes", get(upgrade))
            .with_state(state);
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        Self {
            endpoint,
            commands,
            behavior,
            targets: target_list,
            task,
        }
    }

    fn config(&self) -> CdpConfig {
        let mut config = CdpConfig::new(self.endpoint.clone());
        config.timeout = Duration::from_secs(5);
        config
    }

    fn short_timeout_config(&self) -> CdpConfig {
        let mut config = self.config();
        config.timeout = Duration::from_millis(800);
        config
    }

    async fn lose_next_create_reply(&self, extra_targets: usize) {
        let mut behavior = self.behavior.lock().await;
        behavior.create_reply_delay = Some(Duration::from_millis(2500));
        behavior.extra_create_targets = extra_targets;
        behavior.suppress_next_create_target = false;
    }

    async fn lose_next_create_reply_without_target(&self) {
        let mut behavior = self.behavior.lock().await;
        behavior.create_reply_delay = Some(Duration::from_millis(2500));
        behavior.suppress_next_create_target = true;
    }

    async fn close_connection_on_next_target_close(&self) {
        self.behavior.lock().await.close_next_target_connection = true;
    }

    async fn delay_next_evaluation(&self) {
        self.behavior.lock().await.evaluation_reply_delay = Some(Duration::from_millis(2500));
    }

    async fn target_ids(&self) -> std::collections::BTreeSet<String> {
        self.targets
            .lock()
            .await
            .iter()
            .map(|target| target.target_id.clone())
            .collect()
    }

    async fn commands(&self) -> Vec<RecordedCommand> {
        self.commands.lock().await.clone()
    }
}

impl Drop for LoopbackCdpServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn command_count(commands: &[RecordedCommand], method: &str) -> usize {
    commands
        .iter()
        .filter(|command| command.method == method)
        .count()
}

#[tokio::test]
async fn late_exclusive_create_reply_disposes_context_without_retrying() {
    let server = LoopbackCdpServer::start().await;
    server.lose_next_create_reply(0).await;
    let error = CdpClient::connect(server.short_timeout_config())
        .await
        .unwrap_err();
    assert!(matches!(&error, HermesError::Timeout(_)), "{error}");
    assert!(error.to_string().contains("Target.createTarget"), "{error}");

    let commands = server.commands().await;
    assert_eq!(command_count(&commands, "Target.createTarget"), 1);
    assert_eq!(command_count(&commands, "Target.closeTarget"), 0);
    assert_eq!(command_count(&commands, "Target.disposeBrowserContext"), 1);
    let create = commands
        .iter()
        .find(|command| command.method == "Target.createTarget")
        .unwrap();
    let dispose = commands
        .iter()
        .find(|command| command.method == "Target.disposeBrowserContext")
        .unwrap();
    assert_eq!(
        dispose.params["browserContextId"],
        create.params["browserContextId"]
    );
    assert!(server.target_ids().await.is_empty());
}

#[tokio::test]
async fn closed_client_close_reclaims_owned_target_once() {
    let server = LoopbackCdpServer::start().await;
    let client = CdpClient::connect(server.short_timeout_config())
        .await
        .unwrap();
    let initial = server.commands().await;
    let target_id = initial
        .iter()
        .find(|command| command.method == "Target.attachToTarget")
        .and_then(|command| command.params["targetId"].as_str())
        .unwrap()
        .to_owned();
    let context_id = initial
        .iter()
        .find(|command| command.method == "Target.createTarget")
        .and_then(|command| command.params["browserContextId"].as_str())
        .unwrap()
        .to_owned();

    server.delay_next_evaluation().await;
    let error = client
        .command("Runtime.evaluate", json!({"expression": "1"}))
        .await
        .unwrap_err();
    assert!(matches!(&error, HermesError::Timeout(_)), "{error}");
    assert!(CdpTransport::is_closed(&client));
    client.close().await.unwrap();
    client.close().await.unwrap();

    let commands = server.commands().await;
    assert_eq!(command_count(&commands, "Target.closeTarget"), 1);
    assert_eq!(command_count(&commands, "Target.disposeBrowserContext"), 1);
    assert!(commands.iter().any(|command| {
        command.method == "Target.closeTarget" && command.params["targetId"] == target_id
    }));
    assert!(commands.iter().any(|command| {
        command.method == "Target.disposeBrowserContext"
            && command.params["browserContextId"] == context_id
    }));
    assert!(server.target_ids().await.is_empty());
}

#[tokio::test]
async fn target_close_disconnect_reconnects_to_dispose_owned_context() {
    let server = LoopbackCdpServer::start().await;
    let client = CdpClient::connect(server.config()).await.unwrap();
    let initial = server.commands().await;
    let context_id = initial
        .iter()
        .find(|command| command.method == "Target.createTarget")
        .and_then(|command| command.params["browserContextId"].as_str())
        .unwrap()
        .to_owned();
    server.close_connection_on_next_target_close().await;

    client.close().await.unwrap();

    assert!(CdpTransport::is_closed(&client));
    let commands = server.commands().await;
    assert_eq!(command_count(&commands, "Target.closeTarget"), 1);
    assert_eq!(command_count(&commands, "Target.disposeBrowserContext"), 1);
    let dispose = commands
        .iter()
        .find(|command| command.method == "Target.disposeBrowserContext")
        .unwrap();
    assert_eq!(dispose.params["browserContextId"], context_id);
    assert!(server.target_ids().await.is_empty());
}

async fn exercise_shared_late_create(extra_targets: usize) {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let server = LoopbackCdpServer::start().await;
    let sessions = Arc::new(BrowserSessionManager::default());
    let tool = BrowserTool::with_cdp_config(
        Arc::clone(&sessions),
        BrowserUrlPolicy::new_allow_private(),
        server.short_timeout_config(),
    );
    execute(&tool, json!({"action": "open", "tab": "main"}), &ctx).await;
    let targets_before = server.target_ids().await;
    assert_eq!(targets_before.len(), 1);

    server.lose_next_create_reply(extra_targets).await;
    let error = tool
        .execute(json!({"action": "open", "tab": "research"}), &ctx)
        .await
        .unwrap_err();
    assert!(matches!(&error, HermesError::Timeout(_)), "{error}");
    assert!(error.to_string().contains("Target.createTarget"), "{error}");

    let commands = server.commands().await;
    assert_eq!(command_count(&commands, "Target.createTarget"), 2);
    assert_eq!(command_count(&commands, "Target.disposeBrowserContext"), 0);
    let targets_after = server.target_ids().await;
    let close_count = command_count(&commands, "Target.closeTarget");
    if extra_targets == 0 {
        assert_eq!(close_count, 1, "{commands:?}");
        assert_eq!(targets_after, targets_before);
        let closed_target = commands
            .iter()
            .find(|command| command.method == "Target.closeTarget")
            .and_then(|command| command.params["targetId"].as_str())
            .unwrap();
        assert!(!targets_before.contains(closed_target));
    } else {
        assert_eq!(close_count, 0, "{commands:?}");
        assert_eq!(
            targets_after.difference(&targets_before).count(),
            extra_targets + 1
        );
    }
}

#[tokio::test]
async fn late_shared_create_reply_closes_exactly_one_new_target() {
    exercise_shared_late_create(0).await;
}

#[tokio::test]
async fn late_shared_create_with_multiple_new_targets_does_not_guess() {
    exercise_shared_late_create(1).await;
}

#[tokio::test]
async fn late_shared_create_with_zero_new_targets_leaves_existing_targets_untouched() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let server = LoopbackCdpServer::start().await;
    let sessions = Arc::new(BrowserSessionManager::default());
    let tool = BrowserTool::with_cdp_config(
        Arc::clone(&sessions),
        BrowserUrlPolicy::new_allow_private(),
        server.short_timeout_config(),
    );
    execute(&tool, json!({"action": "open", "tab": "main"}), &ctx).await;
    let targets_before = server.target_ids().await;
    server.lose_next_create_reply_without_target().await;

    let error = tool
        .execute(json!({"action": "open", "tab": "research"}), &ctx)
        .await
        .unwrap_err();
    assert!(matches!(&error, HermesError::Timeout(_)), "{error}");
    let commands = server.commands().await;
    assert_eq!(command_count(&commands, "Target.createTarget"), 2);
    assert_eq!(command_count(&commands, "Target.closeTarget"), 0);
    assert_eq!(command_count(&commands, "Target.disposeBrowserContext"), 0);
    assert_eq!(server.target_ids().await, targets_before);
}

#[tokio::test]
async fn closed_registered_tabs_are_reclaimed_and_reopened() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let session_id = ctx.session_id.as_str();
    let server = LoopbackCdpServer::start().await;
    let sessions = Arc::new(BrowserSessionManager::default());
    let tool = BrowserTool::with_cdp_config(
        Arc::clone(&sessions),
        BrowserUrlPolicy::new_allow_private(),
        server.short_timeout_config(),
    );
    execute(&tool, json!({"action": "open", "tab": "main"}), &ctx).await;
    let initial = server.commands().await;
    let first_target = initial
        .iter()
        .find(|command| command.method == "Target.attachToTarget")
        .and_then(|command| command.params["targetId"].as_str())
        .unwrap()
        .to_owned();
    let first_context = initial
        .iter()
        .find(|command| command.method == "Target.createTarget")
        .and_then(|command| command.params["browserContextId"].as_str())
        .unwrap()
        .to_owned();

    server.delay_next_evaluation().await;
    let error = tool
        .execute(json!({"action": "evaluate", "expression": "1"}), &ctx)
        .await
        .unwrap_err();
    assert!(matches!(&error, HermesError::Timeout(_)), "{error}");

    let navigated = execute(
        &tool,
        json!({"action": "navigate", "url": format!("{}/replacement", server.endpoint)}),
        &ctx,
    )
    .await;
    assert_eq!(navigated["action"], "navigate");
    let commands = server.commands().await;
    assert!(commands.iter().any(|command| {
        command.method == "Target.closeTarget" && command.params["targetId"] == first_target
    }));
    assert!(commands.iter().any(|command| {
        command.method == "Target.disposeBrowserContext"
            && command.params["browserContextId"] == first_context
    }));
    assert!(!server.target_ids().await.contains(&first_target));

    let reopened = execute(&tool, json!({"action": "open", "tab": "main"}), &ctx).await;
    assert_eq!(reopened["opened"], false);
    server.delay_next_evaluation().await;
    let error = tool
        .execute(json!({"action": "evaluate", "expression": "2"}), &ctx)
        .await
        .unwrap_err();
    assert!(matches!(&error, HermesError::Timeout(_)), "{error}");
    let replaced = execute(&tool, json!({"action": "open", "tab": "main"}), &ctx).await;
    assert_eq!(replaced["opened"], true);
    assert_eq!(
        command_count(&server.commands().await, "Target.createTarget"),
        3
    );

    server.delay_next_evaluation().await;
    let error = tool
        .execute(json!({"action": "evaluate", "expression": "3"}), &ctx)
        .await
        .unwrap_err();
    assert!(matches!(&error, HermesError::Timeout(_)), "{error}");
    let error = sessions
        .transport(session_id, "main")
        .await
        .err()
        .expect("closed transport should not be reused");
    assert!(matches!(&error, HermesError::NotFound(_)), "{error}");
    assert!(error.to_string().contains("is closed"), "{error}");
    assert_eq!(sessions.session_count().await, 0);

    execute(&tool, json!({"action": "open", "tab": "main"}), &ctx).await;
    let closed = execute(&tool, json!({"action": "close", "tab": "main"}), &ctx).await;
    assert_eq!(closed["closed"], true);
    let closed_again = execute(&tool, json!({"action": "close", "tab": "main"}), &ctx).await;
    assert_eq!(closed_again["closed"], false);
}

#[tokio::test]
async fn idle_tabs_still_close_and_reopen_normally() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let server = LoopbackCdpServer::start().await;
    // The reopened tab must outlive the assertions below even on a slow or busy
    // machine, so the idle lifetime is far longer than the work it covers.
    let sessions = Arc::new(BrowserSessionManager::new(Duration::from_millis(500)));
    let tool = BrowserTool::with_cdp_config(
        Arc::clone(&sessions),
        BrowserUrlPolicy::new_allow_private(),
        server.config(),
    );
    execute(&tool, json!({"action": "open", "tab": "main"}), &ctx).await;
    tokio::time::sleep(Duration::from_millis(600)).await;

    let reopened = execute(&tool, json!({"action": "open", "tab": "main"}), &ctx).await;
    assert_eq!(reopened["opened"], true);
    assert_eq!(sessions.session_count().await, 1);
    let commands = server.commands().await;
    assert_eq!(command_count(&commands, "Target.closeTarget"), 1);
    assert_eq!(command_count(&commands, "Target.disposeBrowserContext"), 1);
}

#[tokio::test]
async fn browser_tool_with_cdp_config_lazily_connects_and_opens_tabs() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let server = LoopbackCdpServer::start().await;
    let sessions = Arc::new(BrowserSessionManager::default());
    let tool = BrowserTool::with_cdp_config(
        Arc::clone(&sessions),
        BrowserUrlPolicy::new_allow_private(),
        server.config(),
    );

    // No tab is registered, yet navigate lazily connects through CDP.
    let target = format!("{}/start", server.endpoint);
    let result = execute(&tool, json!({"action": "navigate", "url": target}), &ctx).await;
    assert_eq!(result["tab"], "main");
    assert_eq!(result["title"], "Navigated loopback page");
    assert_eq!(sessions.session_count().await, 1);
    let commands = server.commands().await;
    assert_eq!(
        commands
            .iter()
            .map(|c| c.method.as_str())
            .collect::<Vec<_>>(),
        vec![
            "Fetch.enable",
            "Target.setAutoAttach",
            "Browser.setDownloadBehavior",
            "Target.createBrowserContext",
            "Target.getTargets",
            "Target.createTarget",
            "Target.attachToTarget",
            "Page.enable",
            "Fetch.enable",
            "Target.setAutoAttach",
            "Browser.setDownloadBehavior",
            "Page.navigate",
        ]
    );
    assert_eq!(commands[0].session_id, None);
    assert_eq!(commands[2].params, json!({"behavior": "deny"}));
    assert_eq!(commands[6].params["flatten"], true);
    assert!(commands[7].session_id.is_some());
    assert_eq!(commands[8].session_id, commands[7].session_id);
    assert_eq!(commands[9].session_id, commands[7].session_id);
    assert_eq!(
        commands[9].params,
        json!({
            "autoAttach": true,
            "waitForDebuggerOnStart": true,
            "flatten": true,
        })
    );
    assert_eq!(commands[10].params["behavior"], "deny");
    assert_eq!(
        commands[10].params["browserContextId"],
        commands[5].params["browserContextId"]
    );
    assert_eq!(commands[11].session_id, commands[7].session_id);
    assert_eq!(commands[11].params["url"], target);
    let info = sessions
        .info(ctx.session_id.as_str(), "main")
        .await
        .unwrap();
    assert_eq!(info.url_history, [target.as_str()]);

    // The explicit open action creates a second tab against the same mock.
    let opened = execute(&tool, json!({"action": "open", "tab": "research"}), &ctx).await;
    assert_eq!(opened["opened"], true);
    assert_eq!(opened["tab"], "research");
    // The internal CDP endpoint authority is never disclosed to the model.
    assert_eq!(opened["endpoint"], "http://[REDACTED_URL]");
    assert!(!opened.to_string().contains(&server.endpoint));
    assert_eq!(sessions.session_count().await, 2);
    let navigated = execute(
        &tool,
        json!({"action": "navigate", "tab": "research", "url": format!("{}/docs", server.endpoint)}),
        &ctx,
    )
    .await;
    assert_eq!(navigated["tab"], "research");
    let all_commands = server.commands().await;
    assert_eq!(
        all_commands
            .iter()
            .filter(|command| command.method == "Page.navigate")
            .count(),
        2
    );
    // Browser-level `Fetch.enable` is issued only once per `CdpClient`, even
    // when opening additional tabs in the same browser context.
    assert_eq!(
        all_commands
            .iter()
            .filter(|command| command.method == "Fetch.enable" && command.session_id.is_none())
            .count(),
        1
    );
    assert_eq!(
        all_commands
            .iter()
            .filter(|command| command.method == "Fetch.enable" && command.session_id.is_some())
            .count(),
        2
    );

    // Re-opening a live tab is idempotent and opens no second connection.
    let before_reopen = server.commands().await.len();
    let reopened = execute(&tool, json!({"action": "open", "tab": "research"}), &ctx).await;
    assert_eq!(reopened["opened"], false);
    assert_eq!(sessions.session_count().await, 2);
    assert_eq!(server.commands().await.len(), before_reopen);

    // Closing the lazily opened tab closes its real transport.
    let closed = execute(&tool, json!({"action": "close", "tab": "main"}), &ctx).await;
    assert_eq!(closed["closed"], true);
    assert_eq!(sessions.session_count().await, 1);
}

#[tokio::test]
async fn concurrent_shared_context_opens_are_serialized_without_closing_siblings() {
    let directory = TempDir::new().unwrap();
    let ctx = Arc::new(context(directory.path()));
    let server = LoopbackCdpServer::start().await;
    let sessions = Arc::new(BrowserSessionManager::default());
    let tool = Arc::new(BrowserTool::with_cdp_config(
        Arc::clone(&sessions),
        BrowserUrlPolicy::new_allow_private(),
        server.config(),
    ));
    execute(
        tool.as_ref(),
        json!({"action": "open", "tab": "main"}),
        ctx.as_ref(),
    )
    .await;
    server.lose_next_create_reply(0).await;

    let first_task = {
        let tool = Arc::clone(&tool);
        let ctx = Arc::clone(&ctx);
        tokio::spawn(async move {
            execute(
                tool.as_ref(),
                json!({"action": "open", "tab": "research"}),
                ctx.as_ref(),
            )
            .await
        })
    };
    tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            if command_count(&server.commands().await, "Target.createTarget") == 2 {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();

    let second_task = {
        let tool = Arc::clone(&tool);
        let ctx = Arc::clone(&ctx);
        tokio::spawn(async move {
            execute(
                tool.as_ref(),
                json!({"action": "open", "tab": "sibling"}),
                ctx.as_ref(),
            )
            .await
        })
    };
    tokio::time::sleep(Duration::from_millis(50)).await;
    let during_create = server.commands().await;
    assert_eq!(command_count(&during_create, "Target.createTarget"), 2);
    assert_eq!(command_count(&during_create, "Target.getTargets"), 2);

    first_task.await.unwrap();
    second_task.await.unwrap();
    assert_eq!(sessions.session_count().await, 3);
    assert_eq!(server.target_ids().await.len(), 3);
    let commands = server.commands().await;
    assert_eq!(command_count(&commands, "Target.closeTarget"), 0);
    assert_eq!(command_count(&commands, "Target.disposeBrowserContext"), 0);
    let first_open_finished = commands
        .iter()
        .enumerate()
        .filter(|(_, command)| command.method == "Target.setAutoAttach")
        .nth(1)
        .map(|(index, _)| index)
        .unwrap();
    let second_open_started = commands
        .iter()
        .enumerate()
        .filter(|(_, command)| command.method == "Target.getTargets")
        .nth(2)
        .map(|(index, _)| index)
        .unwrap();
    assert!(first_open_finished < second_open_started, "{commands:?}");
}

#[tokio::test]
async fn browser_open_without_endpoint_configuration_and_untrusted_override_are_rejected() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let sessions = Arc::new(BrowserSessionManager::default());
    let tool = BrowserTool::new(Arc::clone(&sessions), BrowserUrlPolicy::new_allow_private());

    let error = tool
        .execute(json!({"action": "open"}), &ctx)
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Validation(_)), "{error}");

    // Untrusted caller-supplied CDP endpoints must be rejected even when a
    // live loopback server exists (prevents arbitrary loopback/remote SSRF).
    let server = LoopbackCdpServer::start().await;
    let error = tool
        .execute(
            json!({"action": "open", "tab": "probe", "endpoint": server.endpoint}),
            &ctx,
        )
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Validation(_)), "{error}");
    assert_eq!(sessions.session_count().await, 0);

    // Even a tool with an operator-configured CDP endpoint must refuse any
    // caller-supplied `endpoint` override.
    let configured = BrowserTool::with_cdp_config(
        Arc::clone(&sessions),
        BrowserUrlPolicy::new_allow_private(),
        server.config(),
    );
    let error = configured
        .execute(
            json!({"action": "open", "tab": "probe", "endpoint": "http://127.0.0.1:8787"}),
            &ctx,
        )
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Validation(_)), "{error}");
    assert_eq!(sessions.session_count().await, 0);

    // Unknown fields are still rejected for the open action.
    let error = configured
        .execute(
            json!({"action": "open", "tab": "other", "session": "bogus"}),
            &ctx,
        )
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Validation(_)), "{error}");
}

#[tokio::test]
async fn sessions_isolate_browser_contexts_and_targets_and_dispose_on_last_tab_close() {
    let directory = TempDir::new().unwrap();
    let ctx_a = context(directory.path());
    let ctx_b = context(directory.path());
    assert_ne!(ctx_a.session_id, ctx_b.session_id);

    let server = LoopbackCdpServer::start().await;
    let sessions = Arc::new(BrowserSessionManager::default());
    let tool = BrowserTool::with_cdp_config(
        Arc::clone(&sessions),
        BrowserUrlPolicy::new_allow_private(),
        server.config(),
    );

    execute(&tool, json!({"action": "open", "tab": "main"}), &ctx_a).await;
    execute(&tool, json!({"action": "open", "tab": "second"}), &ctx_a).await;
    execute(&tool, json!({"action": "open", "tab": "main"}), &ctx_b).await;

    let commands = server.commands().await;
    let created_contexts: Vec<_> = commands
        .iter()
        .filter(|c| c.method == "Target.createBrowserContext")
        .collect();
    assert_eq!(created_contexts.len(), 2);

    let created_targets: Vec<_> = commands
        .iter()
        .filter(|c| c.method == "Target.createTarget")
        .collect();
    assert_eq!(created_targets.len(), 3);
    assert_eq!(
        created_targets[0].params["browserContextId"],
        created_targets[1].params["browserContextId"]
    );
    assert_ne!(
        created_targets[0].params["browserContextId"],
        created_targets[2].params["browserContextId"]
    );

    let attaches: Vec<_> = commands
        .iter()
        .filter(|c| c.method == "Target.attachToTarget")
        .collect();
    assert_eq!(attaches.len(), 3);
    let target_ids: std::collections::BTreeSet<_> = attaches
        .iter()
        .map(|c| c.params["targetId"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(target_ids.len(), 3);
    assert_eq!(
        commands
            .iter()
            .filter(|c| c.method == "Fetch.enable" && c.session_id.is_none())
            .count(),
        2
    );

    // Closing the first tab of session A closes only its target, not the context.
    execute(&tool, json!({"action": "close", "tab": "main"}), &ctx_a).await;
    let commands = server.commands().await;
    assert_eq!(
        commands
            .iter()
            .filter(|c| c.method == "Target.closeTarget")
            .count(),
        1
    );
    assert_eq!(
        commands
            .iter()
            .filter(|c| c.method == "Target.disposeBrowserContext")
            .count(),
        0
    );

    // Closing the last tab of session A disposes session A's browser context.
    execute(&tool, json!({"action": "close", "tab": "second"}), &ctx_a).await;
    let commands = server.commands().await;
    assert_eq!(
        commands
            .iter()
            .filter(|c| c.method == "Target.closeTarget")
            .count(),
        2
    );
    assert_eq!(
        commands
            .iter()
            .filter(|c| c.method == "Target.disposeBrowserContext")
            .count(),
        1
    );
    let disposed = commands
        .iter()
        .find(|c| c.method == "Target.disposeBrowserContext")
        .unwrap();
    assert_eq!(
        disposed.params["browserContextId"],
        created_targets[0].params["browserContextId"]
    );
}

#[derive(Default)]
struct ClosedTabTransport {
    closed: std::sync::atomic::AtomicBool,
    closes: AtomicUsize,
}

#[async_trait]
impl CdpTransport for ClosedTabTransport {
    async fn command(&self, _method: &str, _params: Value) -> HermesResult<Value> {
        Ok(json!({}))
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }

    async fn close(&self) -> HermesResult<()> {
        self.closed.store(true, Ordering::SeqCst);
        self.closes.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

#[tokio::test]
async fn browser_tabs_excludes_closed_transports_and_updates_count() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let sessions = Arc::new(BrowserSessionManager::default());
    let transport = Arc::new(ClosedTabTransport::default());
    sessions
        .open_session(ctx.session_id.as_str(), "main", transport.clone())
        .await
        .unwrap();
    transport.closed.store(true, Ordering::SeqCst);
    let tool = BrowserTool::new(Arc::clone(&sessions), BrowserUrlPolicy::new_allow_private());

    let tabs = execute(&tool, json!({"action": "tabs"}), &ctx).await;
    assert_eq!(tabs["count"], 0);
    assert_eq!(tabs["tabs"], json!([]));
    assert_eq!(
        sessions.list_sessions(ctx.session_id.as_str()).await.len(),
        0
    );
    assert_eq!(sessions.session_count().await, 0);
    assert_eq!(transport.closes.load(Ordering::SeqCst), 1);
}

struct HangingCloseTransport;

#[async_trait]
impl CdpTransport for HangingCloseTransport {
    async fn command(&self, _method: &str, _params: Value) -> HermesResult<Value> {
        Ok(json!({}))
    }

    async fn close(&self) -> HermesResult<()> {
        std::future::pending::<()>().await;
        Ok(())
    }
}

#[tokio::test]
async fn hung_expired_session_does_not_fail_unrelated_browser_tool_call() {
    let directory = TempDir::new().unwrap();
    let ctx_stale = context(directory.path());
    let ctx_live = context(directory.path());
    let sessions = Arc::new(BrowserSessionManager::new(Duration::from_millis(50)));
    sessions
        .open_session(
            ctx_stale.session_id.as_str(),
            "main",
            Arc::new(HangingCloseTransport),
        )
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(80)).await;

    let tool = BrowserTool::new(Arc::clone(&sessions), BrowserUrlPolicy::new_allow_private());
    let tabs = execute(&tool, json!({"action": "tabs"}), &ctx_live).await;
    assert_eq!(tabs["count"], 0);
    assert_eq!(sessions.session_count().await, 0);
}

struct PngTransport {
    png: String,
}

#[async_trait]
impl CdpTransport for PngTransport {
    async fn command(&self, method: &str, _params: Value) -> HermesResult<Value> {
        match method {
            "Page.captureScreenshot" => Ok(json!({"data": self.png})),
            "Runtime.evaluate" => Ok(json!({
                "result": {
                    "type": "object",
                    "value": {
                        "image_base64": self.png,
                        "data": self.png,
                        "screenshot": self.png,
                    }
                }
            })),
            _ => Ok(json!({})),
        }
    }

    async fn close(&self) -> HermesResult<()> {
        Ok(())
    }
}

#[tokio::test]
async fn evaluate_redacts_png_prefixed_fields_while_screenshot_and_annotate_preserve_top_level_png()
{
    let valid_png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=";
    let directory = TempDir::new().unwrap();
    let mut secrets = SecretScope::in_memory();
    secrets.set("PNG_SUB", "AAAANSUhEUgAAAAE").unwrap();
    let ctx = context_with_secrets(directory.path(), secrets);

    let transport = Arc::new(PngTransport {
        png: valid_png.to_owned(),
    });
    let sessions = Arc::new(BrowserSessionManager::default());
    sessions
        .open_session(ctx.session_id.as_str(), "main", transport.clone())
        .await
        .unwrap();
    let browser = BrowserTool::new(sessions, BrowserUrlPolicy::new_allow_private());

    let eval = execute(
        &browser,
        json!({"action": "evaluate", "expression": "1"}),
        &ctx,
    )
    .await;
    let eval_rendered = eval.to_string();
    assert!(
        !eval_rendered.contains("AAAANSUhEUgAAAAE"),
        "{eval_rendered}"
    );

    let shot = execute(&browser, json!({"action": "screenshot"}), &ctx).await;
    assert_eq!(shot["image_base64"], valid_png);

    let computer = ComputerUseTool::browser(transport, Viewport::default());
    let annotated = execute(
        &computer,
        json!({"action": "annotate_preview", "annotation": "note AAAANSUhEUgAAAAE"}),
        &ctx,
    )
    .await;
    assert_eq!(annotated["annotation"], "note [REDACTED]");
    assert_eq!(annotated["image_base64"], valid_png);
}
