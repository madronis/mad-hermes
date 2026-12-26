//! Deterministic page-ref orchestration tests with no browser process.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use hermes_browser::cdp::{CdpTarget, CdpTransport, PendingDialog};
use hermes_browser::exec_harness::redact_browser_input_for_display;
use hermes_browser::{
    BrowserDialogTool, BrowserSessionManager, BrowserTool, BrowserUrlPolicy, click_ref, fill_ref,
    page_list,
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

#[derive(Debug, Clone)]
struct RecordedCommand {
    method: String,
    params: Value,
    page_function: Option<String>,
}

#[derive(Debug, Clone)]
struct Frame {
    id: String,
    loader_id: String,
    url: String,
}

impl Default for Frame {
    fn default() -> Self {
        Self {
            id: "frame-main".to_owned(),
            loader_id: "loader-one".to_owned(),
            url: "https://example.test/".to_owned(),
        }
    }
}

#[derive(Debug)]
struct ScriptedTransport {
    commands: Mutex<Vec<RecordedCommand>>,
    responses: Mutex<BTreeMap<String, VecDeque<HermesResult<Value>>>>,
    defaults: Mutex<BTreeMap<String, Value>>,
    dialogs: Mutex<Vec<PendingDialog>>,
    targets: Mutex<Vec<CdpTarget>>,
    frame: Mutex<Frame>,
    after_input_frame: Mutex<Option<Frame>>,
    after_input_targets: Mutex<Vec<CdpTarget>>,
    close_on_input: AtomicBool,
    close_after_quiet: AtomicBool,
    dialog_on_input: AtomicBool,
    dialog_on_fill: AtomicBool,
    fail_targets: AtomicBool,
    target_queries: AtomicUsize,
    closed: AtomicBool,
}

impl Default for ScriptedTransport {
    fn default() -> Self {
        Self {
            commands: Mutex::new(Vec::new()),
            responses: Mutex::new(BTreeMap::new()),
            defaults: Mutex::new(BTreeMap::new()),
            dialogs: Mutex::new(Vec::new()),
            targets: Mutex::new(vec![target("main", "https://example.test/")]),
            frame: Mutex::new(Frame::default()),
            after_input_frame: Mutex::new(None),
            after_input_targets: Mutex::new(Vec::new()),
            close_on_input: AtomicBool::new(false),
            close_after_quiet: AtomicBool::new(false),
            dialog_on_input: AtomicBool::new(false),
            dialog_on_fill: AtomicBool::new(false),
            fail_targets: AtomicBool::new(false),
            target_queries: AtomicUsize::new(0),
            closed: AtomicBool::new(false),
        }
    }
}

impl ScriptedTransport {
    fn enqueue(&self, function: &str, values: impl IntoIterator<Item = Value>) {
        self.responses
            .lock()
            .unwrap()
            .entry(function.to_owned())
            .or_default()
            .extend(values.into_iter().map(Ok));
    }

    fn enqueue_error(&self, function: &str, error: HermesError) {
        self.responses
            .lock()
            .unwrap()
            .entry(function.to_owned())
            .or_default()
            .push_back(Err(error));
    }

    fn set_default(&self, function: &str, value: Value) {
        self.defaults
            .lock()
            .unwrap()
            .insert(function.to_owned(), value);
    }

    fn default_answer(function: &str) -> Value {
        match function {
            "list" => json!({
                "url": "https://example.test/",
                "title": "Example",
                "more": 0,
                "cutText": 0,
                "skipped": [],
                "notices": [],
                "lines": ["abcde1 textbox \"Name\" = \"old\""],
            }),
            "aim" | "still" => json!({"x": 12.0, "y": 18.0}),
            "quiet" => json!({"idle": 1_000, "moved": false, "ready": "complete"}),
            "fill" => json!({"type": true, "empty": false}),
            "ready" => json!({}),
            "after" => json!({
                "held": null,
                "notices": [],
                "changed": {"n": 0, "lines": []},
                "added": {"n": 0, "lines": []},
                "gone": {"n": 0, "lines": []},
                "redrawn": {"n": 0, "lines": []},
            }),
            _ => json!(true),
        }
    }

    fn answer(&self, function: &str) -> HermesResult<Value> {
        let queued = self
            .responses
            .lock()
            .unwrap()
            .get_mut(function)
            .and_then(VecDeque::pop_front);
        if let Some(answer) = queued {
            return answer;
        }
        if let Some(answer) = self.defaults.lock().unwrap().get(function).cloned() {
            return Ok(answer);
        }
        Ok(Self::default_answer(function))
    }

    fn commands(&self) -> Vec<RecordedCommand> {
        self.commands.lock().unwrap().clone()
    }

    fn input_commands(&self) -> Vec<RecordedCommand> {
        self.commands()
            .into_iter()
            .filter(|command| command.method.starts_with("Input."))
            .collect()
    }

    fn dialog(message: &str) -> PendingDialog {
        PendingDialog::new("d-1", "alert", message, "", "https://example.test/", "main")
            .bounded()
            .unwrap()
    }

    fn finish_input(&self) -> HermesResult<()> {
        if let Some(frame) = self.after_input_frame.lock().unwrap().take() {
            *self.frame.lock().unwrap() = frame;
        }
        let additions = self.after_input_targets.lock().unwrap().clone();
        self.targets.lock().unwrap().extend(additions);
        if self.close_on_input.swap(false, Ordering::SeqCst) {
            self.closed.store(true, Ordering::SeqCst);
            return Err(HermesError::Cancelled("target closed".to_owned()));
        }
        if self.dialog_on_input.swap(false, Ordering::SeqCst) {
            self.dialogs.lock().unwrap().push(Self::dialog("Continue?"));
            return Err(HermesError::Timeout(
                "dialog held the input reply".to_owned(),
            ));
        }
        Ok(())
    }
}

fn target(id: &str, url: &str) -> CdpTarget {
    CdpTarget {
        id: id.to_owned(),
        kind: "page".to_owned(),
        title: id.to_owned(),
        url: url.to_owned(),
        web_socket_debugger_url: None,
    }
}

fn page_function(expression: &str) -> Option<String> {
    [
        "list", "before", "quiet", "after", "aim", "still", "fill", "ready",
    ]
    .into_iter()
    .find(|function| expression.starts_with(&format!("H.{function}(")))
    .map(str::to_owned)
}

fn evaluation(value: &Value) -> Value {
    json!({"result": {"type": "object", "value": value}})
}

#[async_trait]
impl CdpTransport for ScriptedTransport {
    async fn command(&self, method: &str, params: Value) -> HermesResult<Value> {
        let function = if method == "Runtime.evaluate" {
            params
                .get("expression")
                .and_then(Value::as_str)
                .and_then(page_function)
        } else {
            None
        };
        self.commands.lock().unwrap().push(RecordedCommand {
            method: method.to_owned(),
            params: params.clone(),
            page_function: function.clone(),
        });
        if method.starts_with("Input.") {
            self.finish_input()?;
            return Ok(json!({}));
        }
        if self.is_closed() {
            return Err(HermesError::Cancelled("target closed".to_owned()));
        }
        match method {
            "Page.getFrameTree" => {
                let frame = self.frame.lock().unwrap().clone();
                Ok(json!({
                    "frameTree": {"frame": {
                        "id": frame.id,
                        "loaderId": frame.loader_id,
                        "url": frame.url,
                    }},
                }))
            }
            "Page.createIsolatedWorld" => Ok(json!({"executionContextId": 7})),
            "Runtime.evaluate" => {
                if let Some(function) = function {
                    let answer = self.answer(&function);
                    if function == "quiet" && self.close_after_quiet.swap(false, Ordering::SeqCst) {
                        self.closed.store(true, Ordering::SeqCst);
                    }
                    if function == "fill" && self.dialog_on_fill.swap(false, Ordering::SeqCst) {
                        self.dialogs
                            .lock()
                            .unwrap()
                            .push(Self::dialog("Fill blocked"));
                    }
                    answer.map(|value| evaluation(&value))
                } else {
                    Ok(evaluation(&json!(true)))
                }
            }
            _ => Ok(json!({})),
        }
    }

    async fn evaluate_page_ref(
        &self,
        expression: &str,
        context_id: Option<i64>,
        await_promise: bool,
    ) -> HermesResult<Value> {
        self.command(
            "Runtime.evaluate",
            json!({
                "expression": expression,
                "contextId": context_id,
                "returnByValue": true,
                "silent": true,
                "awaitPromise": await_promise,
                "userGesture": false,
                "allowUnsafeEvalBlockedByCSP": true,
            }),
        )
        .await
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }

    async fn close(&self) -> HermesResult<()> {
        self.closed.store(true, Ordering::SeqCst);
        Ok(())
    }

    fn take_pending_dialogs(&self) -> Vec<PendingDialog> {
        std::mem::take(&mut *self.dialogs.lock().unwrap())
    }

    fn peek_pending_dialogs(&self) -> Vec<PendingDialog> {
        self.dialogs.lock().unwrap().clone()
    }

    async fn page_targets(&self) -> HermesResult<Vec<CdpTarget>> {
        self.target_queries.fetch_add(1, Ordering::SeqCst);
        if self.fail_targets.load(Ordering::SeqCst) {
            return Err(HermesError::Protocol(
                "transient target discovery failure".to_owned(),
            ));
        }
        Ok(self.targets.lock().unwrap().clone())
    }
}

#[tokio::test]
async fn listing_is_reading_order_and_stops_at_cross_origin_frames() {
    let transport = ScriptedTransport::default();
    transport.enqueue(
        "list",
        [json!({
            "url": "https://example.test/form",
            "title": "Form",
            "notices": ["Saved"],
            "lines": [
                "# Account",
                "abcde1 textbox \"Password\" filled",
                "abcde2 button \"Save\"",
            ],
            "more": 3,
            "cutText": 21,
            "skipped": ["https://other.test/frame"],
        })],
    );

    let listing = page_list(&transport, "password").await.unwrap();
    let password = listing.find("Password").unwrap();
    assert!(listing.contains("notice: Saved"));
    assert!(listing.contains("abcde2 button \"Save\""));
    assert!(!listing.contains("hunter2"));
    assert!(listing.contains("3 more controls"));
    assert!(listing.contains("21 more characters"));
    assert!(listing.contains("(frame from another site, not listed: https://other.test/frame)"));
    assert!(password > listing.find("# Account").unwrap());
    let commands = transport.commands();
    let world = commands
        .iter()
        .find(|command| command.method == "Page.createIsolatedWorld")
        .unwrap();
    assert_eq!(world.params["worldName"], "hermes_page_list");
    let setup = commands
        .iter()
        .find(|command| {
            command.method == "Runtime.evaluate"
                && command.params["expression"]
                    .as_str()
                    .is_some_and(|expression| expression.contains("const H = globalThis.H"))
        })
        .unwrap();
    let source = setup.params["expression"].as_str().unwrap();
    assert!(source.contains("new WeakRef(el)"));
    assert!(source.contains("++H.n"));
    assert!(!source.contains("H.keys"));
    assert!(!source.contains("contentDocument.body.innerText"));
}

#[tokio::test]
async fn stale_hidden_disabled_and_nested_controls_receive_no_click() {
    for (answer, expected) in [
        (json!({"error": "stale"}), "is gone"),
        (json!({"error": "hidden"}), "not visible"),
        (json!({"error": "disabled"}), "disabled or read-only"),
        (
            json!({"error": "covered", "by": "Inner"}),
            "covered by \"Inner\"",
        ),
    ] {
        let transport = ScriptedTransport::default();
        transport.enqueue("aim", [answer]);
        let error = click_ref(&transport, "abcde1").await.unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");
        assert!(error.to_string().contains(expected), "{error}");
        assert!(transport.input_commands().is_empty());
    }
}

#[tokio::test]
async fn redrawn_controls_are_reported_as_new_refs_not_reused_targets() {
    let transport = ScriptedTransport::default();
    transport.enqueue("aim", [json!({"error": "stale"})]);
    let error = click_ref(&transport, "aaaaa9").await.unwrap_err();
    assert!(error.to_string().contains("is gone"));
    assert!(transport.input_commands().is_empty());

    let transport = ScriptedTransport::default();
    transport.enqueue(
        "after",
        [json!({
            "held": null,
            "notices": [],
            "changed": {"n": 0, "lines": []},
            "added": {"n": 0, "lines": []},
            "gone": {"n": 0, "lines": []},
            "redrawn": {"n": 1, "lines": ["bbbbb2 button \"Delete\""]},
        })],
    );
    let report = click_ref(&transport, "abcde1").await.unwrap();
    assert!(report.contains("new ref: bbbbb2 button \"Delete\""));
    assert!(!report.contains("gone:"));
}

#[tokio::test]
async fn a_moving_control_is_followed_until_stable_then_clicked_once() {
    let transport = ScriptedTransport::default();
    transport.enqueue(
        "still",
        [
            json!({"moved": true}),
            json!({"moved": true}),
            json!({"x": 30.0, "y": 40.0}),
        ],
    );
    let report = click_ref(&transport, "abcde1").await.unwrap();
    assert!(report.starts_with("clicked abcde1"));
    let input = transport.input_commands();
    assert_eq!(input.len(), 2);
    assert!(input.iter().all(|command| {
        command.method == "Input.dispatchMouseEvent"
            && command.params["x"] == 30.0
            && command.params["y"] == 40.0
    }));
    let commands = transport.commands();
    let last_still = commands
        .iter()
        .rposition(|command| command.page_function.as_deref() == Some("still"))
        .unwrap();
    let first_input = commands
        .iter()
        .position(|command| command.method.starts_with("Input."))
        .unwrap();
    let after = commands
        .iter()
        .rposition(|command| command.page_function.as_deref() == Some("after"))
        .unwrap();
    assert!(last_still < first_input && first_input < after);
}

#[tokio::test]
async fn a_control_that_never_stops_is_refused_without_input() {
    let transport = ScriptedTransport::default();
    transport.set_default("still", json!({"moved": true}));
    let error = click_ref(&transport, "abcde1").await.unwrap_err();
    assert!(matches!(error, HermesError::Conflict(_)), "{error}");
    assert!(error.to_string().contains("keeps moving"));
    assert!(transport.input_commands().is_empty());
}

#[tokio::test]
async fn invalid_exact_values_are_refused_before_text_input() {
    for (answer, expected) in [
        (
            json!({"error": "length", "max": 4, "given": 9}),
            "at most 4 characters, not 9",
        ),
        (
            json!({"error": "range", "min": "0", "max": "10", "step": "2"}),
            "in steps of 2",
        ),
        (json!({"error": "trim"}), "drop the extra spaces"),
        (json!({"error": "line"}), "one line"),
        (json!({"error": "format", "kind": "color"}), "#3366ff"),
        (
            json!({"error": "option", "options": ["Red", "Green"]}),
            "Options: Red | Green",
        ),
    ] {
        let transport = ScriptedTransport::default();
        transport.enqueue("fill", [answer]);
        let error = fill_ref(&transport, "abcde1", "private-value")
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains(expected), "{error}");
        assert!(!error.to_string().contains("private-value"));
        assert!(transport.input_commands().is_empty());
    }
}

#[tokio::test]
async fn fill_reports_post_input_mismatch_without_disclosing_sensitive_values() {
    let transport = ScriptedTransport::default();
    transport.enqueue(
        "after",
        [json!({
            "held": {"value": "(555)"},
            "notices": [],
            "changed": {"n": 0, "lines": []},
            "added": {"n": 0, "lines": []},
            "gone": {"n": 0, "lines": []},
            "redrawn": {"n": 0, "lines": []},
        })],
    );
    let report = fill_ref(&transport, "abcde1", "555").await.unwrap();
    assert!(report.contains("it holds \"(555)\""));

    let transport = ScriptedTransport::default();
    transport.enqueue(
        "after",
        [json!({
            "held": {},
            "notices": [],
            "changed": {"n": 0, "lines": []},
            "added": {"n": 0, "lines": []},
            "gone": {"n": 0, "lines": []},
            "redrawn": {"n": 0, "lines": []},
        })],
    );
    let report = fill_ref(&transport, "abcde1", "hunter2").await.unwrap();
    assert!(report.contains("it is not what was given"));
    assert!(!report.contains("hunter2"));
}

#[tokio::test]
async fn multi_select_labels_are_added_without_clears_and_existing_choices_stay_visible() {
    let transport = ScriptedTransport::default();
    transport.enqueue("fill", [json!({"done": true})]);
    transport.enqueue(
        "after",
        [json!({
            "held": null,
            "notices": [],
            "changed": {
                "n": 1,
                "lines": ["bbbbb2 select \"Tags\" several allowed = \"Red\", \"Green\", \"Blue\""],
            },
            "added": {"n": 0, "lines": []},
            "gone": {"n": 0, "lines": []},
            "redrawn": {"n": 0, "lines": []},
        })],
    );
    let report = fill_ref(&transport, "abcde1", "green").await.unwrap();
    assert!(report.contains("\"Red\", \"Green\", \"Blue\""));
    assert!(!report.contains("but the page changed the value"));
    assert!(transport.input_commands().is_empty());
    let commands = transport.commands();
    let setup = commands
        .iter()
        .find(|command| {
            command.method == "Runtime.evaluate"
                && command.params["expression"]
                    .as_str()
                    .is_some_and(|expression| expression.contains("const H = globalThis.H"))
        })
        .unwrap();
    let source = setup.params["expression"].as_str().unwrap();
    assert!(source.contains("o.selected = true"));
    assert!(!source.contains("el.selectedIndex = o.index"));
    assert!(source.contains("flat(o.label) === v"));
}

#[tokio::test]
async fn a_click_that_closes_its_tab_is_reported_as_completed() {
    let transport = ScriptedTransport::default();
    transport.close_on_input.store(true, Ordering::SeqCst);
    let report = click_ref(&transport, "abcde1").await.unwrap();
    assert!(report.starts_with("clicked abcde1\nthis tab closed:"));
}

#[tokio::test]
async fn a_dialog_opened_by_input_is_reported_not_retried() {
    let transport = ScriptedTransport::default();
    transport.dialog_on_input.store(true, Ordering::SeqCst);
    let report = click_ref(&transport, "abcde1").await.unwrap();
    assert!(report.starts_with("clicked abcde1\na alert dialog is open"));
    assert!(report.contains("Continue?"));
    assert_eq!(transport.input_commands().len(), 1);
}

#[tokio::test]
async fn navigation_and_new_tabs_are_part_of_the_action_report() {
    let transport = ScriptedTransport::default();
    *transport.after_input_frame.lock().unwrap() = Some(Frame {
        id: "frame-main".to_owned(),
        loader_id: "loader-two".to_owned(),
        url: "https://example.test/next".to_owned(),
    });
    transport
        .after_input_targets
        .lock()
        .unwrap()
        .push(target("second", "https://example.test/popup"));
    let report = click_ref(&transport, "abcde1").await.unwrap();
    assert!(report.contains("url: https://example.test/next"));
    assert!(report.contains("new tab second"));
    assert!(report.contains("https://example.test/popup"));
    assert!(report.contains("new page:"));
}

fn tool_context(root: &Path) -> ToolContext {
    let home = HermesHome::new(root, "default").unwrap();
    let terminal: Arc<dyn TerminalBackend> = Arc::new(LocalTerminal::new(root.to_path_buf()));
    ToolContext {
        call_id: Some("page-ref-test".to_owned()),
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
        secrets: Arc::new(SecretScope::in_memory()),
        delegation_depth: 0,
        max_delegation_depth: 2,
        subagent_runner: None,
        secret_prompt_run: hermes_skills::SecretPromptRun::Interactive,
        secret_capture: None,
    }
}

#[tokio::test]
async fn browser_tool_executes_ref_actions_with_redacted_result_envelopes() {
    let directory = TempDir::new().unwrap();
    let ctx = tool_context(directory.path());
    let transport = Arc::new(ScriptedTransport::default());
    let sessions = Arc::new(BrowserSessionManager::default());
    sessions
        .open_session(ctx.session_id.as_str(), "main", transport)
        .await
        .unwrap();
    let tool = BrowserTool::new(sessions, BrowserUrlPolicy::new());

    let listing = tool
        .execute(json!({"action": "page_list", "find": ""}), &ctx)
        .await
        .unwrap();
    assert_eq!(listing.metadata["action"], "page_list");
    assert!(
        listing.metadata["listing"]
            .as_str()
            .unwrap()
            .contains("abcde1 textbox")
    );

    let clicked = tool
        .execute(json!({"action": "click_ref", "ref": "abcde1"}), &ctx)
        .await
        .unwrap();
    assert!(
        clicked.metadata["report"]
            .as_str()
            .unwrap()
            .starts_with("clicked abcde1")
    );

    let filled = tool
        .execute(
            json!({"action": "fill_ref", "ref": "abcde1", "text": "hunter2"}),
            &ctx,
        )
        .await
        .unwrap();
    assert!(
        filled.metadata["report"]
            .as_str()
            .unwrap()
            .starts_with("filled abcde1")
    );
    assert_eq!(filled.metadata["characters"], 7);
    assert!(!filled.output.contains("hunter2"));
}

#[tokio::test]
async fn browser_tool_honors_absorbed_dialogs_without_transport_reads() {
    let directory = TempDir::new().unwrap();
    let ctx = tool_context(directory.path());
    let transport = Arc::new(ScriptedTransport::default());
    let sessions = Arc::new(BrowserSessionManager::default());
    sessions
        .open_session(ctx.session_id.as_str(), "main", transport.clone())
        .await
        .unwrap();
    let dialogs = BrowserDialogTool::new(sessions.clone());
    dialogs
        .enqueue_dialog_with_transport(
            ctx.session_id.as_str(),
            ScriptedTransport::dialog("Registered"),
            transport.clone(),
        )
        .unwrap();
    let tool = BrowserTool::new(sessions.clone(), BrowserUrlPolicy::new());

    let listed = tool
        .execute(json!({"action": "page_list"}), &ctx)
        .await
        .unwrap();
    assert!(
        listed.metadata["listing"]
            .as_str()
            .unwrap()
            .contains("Registered")
    );
    let clicked = tool
        .execute(json!({"action": "click_ref", "ref": "abcde1"}), &ctx)
        .await
        .unwrap();
    assert!(
        clicked.metadata["report"]
            .as_str()
            .unwrap()
            .contains("was not clicked")
    );
    let filled = tool
        .execute(
            json!({"action": "fill_ref", "ref": "abcde1", "text": "hunter2"}),
            &ctx,
        )
        .await
        .unwrap();
    assert!(
        filled.metadata["report"]
            .as_str()
            .unwrap()
            .contains("was not filled")
    );
    assert!(transport.commands().is_empty());
    assert_eq!(dialogs.pending_dialogs(ctx.session_id.as_str()).len(), 1);
}

#[tokio::test]
async fn browser_tool_exposes_all_ref_actions_additively() {
    let tool = BrowserTool::new(
        Arc::new(BrowserSessionManager::default()),
        BrowserUrlPolicy::new(),
    );
    let schema = tool.parameters_schema();
    let actions = schema["properties"]["action"]["enum"].as_array().unwrap();
    assert_eq!(actions.len(), 13);
    for action in ["page_list", "click_ref", "fill_ref", "snapshot", "click"] {
        assert!(actions.contains(&json!(action)), "missing {action}");
    }
    assert_eq!(schema["properties"]["max_items"]["default"], 60);
    assert!(schema["properties"]["ref"].is_object());
}

#[test]
fn exec_harness_reexports_the_fill_ref_safe_display_redactor() {
    let displayed = redact_browser_input_for_display("fill_ref('abcde1', 'never-display-me')");
    assert_eq!(displayed, "fill_ref('abcde1', '***')");
    assert!(!displayed.contains("never-display-me"));
}

#[tokio::test]
async fn focus_theft_after_a_nested_control_refill_sends_no_text() {
    let transport = ScriptedTransport::default();
    transport.enqueue("fill", [json!({"type": true, "empty": false})]);
    transport.enqueue("ready", [json!({"error": "focus"})]);
    let error = fill_ref(&transport, "abcde1", "must-not-leak")
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Conflict(_)), "{error}");
    assert!(error.to_string().contains("did not keep the focus"));
    assert!(transport.input_commands().is_empty());
}

#[tokio::test]
async fn an_open_dialog_short_circuits_repeated_page_listings_without_draining() {
    let transport = ScriptedTransport::default();
    transport
        .dialogs
        .lock()
        .unwrap()
        .push(ScriptedTransport::dialog("Revoked"));
    for _ in 0..2 {
        let listing = page_list(&transport, "").await.unwrap();
        assert!(listing.contains("alert dialog is open"));
        assert!(listing.contains("Revoked"));
    }
    assert!(transport.commands().is_empty());
    assert_eq!(transport.dialogs.lock().unwrap().len(), 1);
    assert_eq!(transport.take_pending_dialogs().len(), 1);
    assert!(transport.dialogs.lock().unwrap().is_empty());
}

#[tokio::test]
async fn fill_inner_timeout_preserves_the_dialog_without_typing() {
    let transport = ScriptedTransport::default();
    transport.enqueue_error("fill", HermesError::Timeout("dialog held focus".to_owned()));
    transport.dialog_on_fill.store(true, Ordering::SeqCst);
    let report = fill_ref(&transport, "abcde1", "must-not-leak")
        .await
        .unwrap();
    assert!(report.starts_with("abcde1 was not filled\na alert dialog is open"));
    assert!(report.contains("Fill blocked"));
    assert_eq!(transport.dialogs.lock().unwrap().len(), 1);
    assert!(transport.input_commands().is_empty());
}

#[tokio::test]
async fn quiet_polling_queries_targets_only_at_baseline_and_completion() {
    let transport = ScriptedTransport::default();
    transport.enqueue(
        "quiet",
        [
            json!({"idle": 0, "moved": false, "ready": "complete"}),
            json!({"idle": 0, "moved": false, "ready": "complete"}),
            json!({"idle": 1_000, "moved": false, "ready": "complete"}),
        ],
    );
    let report = click_ref(&transport, "abcde1").await.unwrap();
    assert!(report.starts_with("clicked abcde1"));
    assert_eq!(transport.target_queries.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn page_ref_evaluation_uses_only_the_internal_isolated_world_csp_exception() {
    let transport = ScriptedTransport::default();
    page_list(&transport, "").await.unwrap();
    let evaluations = transport
        .commands()
        .into_iter()
        .filter(|command| command.method == "Runtime.evaluate")
        .collect::<Vec<_>>();
    assert!(evaluations.len() >= 2);
    assert!(evaluations.iter().all(|command| {
        command.params["allowUnsafeEvalBlockedByCSP"] == true
            && command.params["returnByValue"] == true
            && command.params["silent"] == true
            && command.params["contextId"] == 7
    }));

    transport.evaluate_js("1 + 1").await.unwrap();
    let public = transport
        .commands()
        .into_iter()
        .rfind(|command| command.method == "Runtime.evaluate")
        .unwrap();
    assert_eq!(public.params["allowUnsafeEvalBlockedByCSP"], false);
}

#[tokio::test]
async fn target_discovery_failure_does_not_abort_ref_actions() {
    let transport = ScriptedTransport::default();
    transport.fail_targets.store(true, Ordering::SeqCst);
    let report = click_ref(&transport, "abcde1").await.unwrap();
    assert!(report.starts_with("clicked abcde1"));
    assert_eq!(transport.input_commands().len(), 2);
}

#[tokio::test]
async fn a_destroyed_context_is_retried_after_one_hundred_milliseconds() {
    let transport = ScriptedTransport::default();
    transport.enqueue_error(
        "list",
        HermesError::Protocol("Cannot find context with specified id".to_owned()),
    );
    let started = std::time::Instant::now();
    let listing = page_list(&transport, "").await.unwrap();
    assert!(listing.contains("abcde1 textbox"));
    assert!(started.elapsed() >= std::time::Duration::from_millis(100));
    let retries = transport
        .commands()
        .into_iter()
        .filter(|command| command.page_function.as_deref() == Some("list"))
        .count();
    assert_eq!(retries, 2);
}

#[tokio::test]
async fn a_close_after_the_quiet_probe_reports_completed_actions() {
    for changed_document in [false, true] {
        let transport = ScriptedTransport::default();
        transport.close_after_quiet.store(true, Ordering::SeqCst);
        if changed_document {
            *transport.after_input_frame.lock().unwrap() = Some(Frame {
                id: "frame-main".to_owned(),
                loader_id: "loader-two".to_owned(),
                url: "https://example.test/next".to_owned(),
            });
        }
        let report = click_ref(&transport, "abcde1").await.unwrap();
        assert!(
            report.starts_with("clicked abcde1\nthis tab closed:"),
            "changed_document={changed_document}: {report}"
        );
    }
}

#[tokio::test]
async fn listing_urls_and_cross_origin_sources_drop_all_secret_url_components() {
    let transport = ScriptedTransport::default();
    transport.enqueue(
        "list",
        [json!({
            "url": "https://oauth:secret@example.test:8443/callback?code=oauth-secret#session-secret",
            "title": "Callback",
            "notices": [],
            "lines": [],
            "more": 0,
            "cutText": 0,
            "skipped": ["https://frame:secret@other.test/widget?session=frame-secret#fragment-secret"],
        })],
    );
    let listing = page_list(&transport, "").await.unwrap();
    assert!(listing.contains("https://example.test:8443/callback"));
    assert!(listing.contains("https://other.test/widget"));
    for secret in [
        "oauth:secret",
        "oauth-secret",
        "session-secret",
        "frame:secret",
        "frame-secret",
        "fragment-secret",
    ] {
        assert!(!listing.contains(secret), "{secret} leaked in {listing}");
    }
}

#[tokio::test]
async fn action_navigation_and_new_tab_urls_drop_query_fragment_and_userinfo() {
    let transport = ScriptedTransport::default();
    *transport.after_input_frame.lock().unwrap() = Some(Frame {
        id: "frame-main".to_owned(),
        loader_id: "loader-two".to_owned(),
        url: "https://user:secret@example.test/next?code=query-secret#fragment-secret".to_owned(),
    });
    transport.after_input_targets.lock().unwrap().push(target(
        "second",
        "https://tab:secret@example.test/popup?session=tab-secret#tab-fragment",
    ));
    let report = click_ref(&transport, "abcde1").await.unwrap();
    assert!(report.contains("url: https://example.test/next"));
    assert!(report.contains("https://example.test/popup"));
    for secret in [
        "user:secret",
        "query-secret",
        "fragment-secret",
        "tab:secret",
        "tab-secret",
        "tab-fragment",
    ] {
        assert!(!report.contains(secret), "{secret} leaked in {report}");
    }
}

#[tokio::test]
async fn page_script_bounds_secret_matching_and_names_readonly_small_frames() {
    let transport = ScriptedTransport::default();
    page_list(&transport, "").await.unwrap();
    let commands = transport.commands();
    let setup = commands
        .iter()
        .find(|command| {
            command.method == "Runtime.evaluate"
                && command.params["expression"]
                    .as_str()
                    .is_some_and(|expression| expression.contains("const H = globalThis.H"))
        })
        .unwrap();
    let source = setup.params["expression"].as_str().unwrap();
    assert!(source.contains("Math.min(1024, left)"));
    assert!(source.contains("let left = 8192"));
    assert!(!source.contains(".join(' ').slice(0, 512)"));
    assert!(!source.contains(".*"));
    assert!(source.contains("hasPhrase(tokens, phrase)"));
    assert!(source.contains("phraseQualifier"));
    assert!(source.contains("/^(INPUT|SELECT|TEXTAREA)$/"));
    assert!(source.contains("el.getAttribute('role') === 'textbox'"));
    assert!(source.contains("el.isContentEditable"));
    for vocabulary in [
        "'cvv2'",
        "'cvc2'",
        "'pin'",
        "'pw'",
        "'pwd'",
        "'card no'",
        "'ccnum'",
        "'securitycode'",
        "'cardcode'",
        "'verificationcode'",
        "'expmm'",
        "'expyy'",
        "'expyyyy'",
        "'expmonth'",
        "'expyear'",
        "'expirymonth'",
        "'expiryyear'",
        "'expirationmonth'",
        "'expirationyear'",
        "'expirydate'",
        "'expirationdate'",
        "'mmyyyy'",
        "'mmyy'",
        "'mm yyyy'",
        "'mm yy'",
        "'validthru'",
        "'onetime'",
        "'twofactor'",
        "'onetimecode'",
        "'twofactorcode'",
        "'6 digit code'",
        "'passcode'",
        "'otp'",
        "'totp'",
        "'secret'",
        "'token'",
        "'auth code'",
        "'verification code'",
    ] {
        assert!(source.contains(vocabulary), "missing {vocabulary}");
    }
    assert!(source.contains("el.getAttribute('aria-readonly') === 'true'"));
    assert!(source.contains(r"cut(given.trim().split(/\s+/)[0], 32)"));
    assert!(source.contains("min: cut(el.min || '0', 32)"));
    assert!(source.contains("depth > 16 || out.length >= 64"));
    assert!(source.contains("skipped.length < 20"));
    assert!(source.contains("notices.size < 20"));
    // The reference map is capped: dead references are swept once per scan,
    // the oldest entry is evicted when the map is full, and at most one page
    // of new references is issued per scan.
    assert!(source.contains("const REF_LIMIT = 4096;"));
    assert!(source.contains("H.refs.size >= REF_LIMIT"));
    assert!(source.contains("H.refs.keys().next().value"));
    assert!(source.contains("if (H.n - before >= REF_LIMIT) break; i.ref = ref(i.el);"));
    assert!(!source.contains("H.refs.size > 4096"));
    assert!(source.contains("r.width <= 0 || r.height <= 0"));
    assert!(!source.contains("r.width > 20"));
    let editors = source
        .split("H.fill =")
        .nth(1)
        .and_then(|source| source.split("H.after =").next())
        .unwrap();
    assert_eq!(editors.matches("reach(id, false)").count(), 2);
    assert!(!editors.contains("reach(id, true)"));
}

#[test]
fn browser_and_exec_tools_redact_input_only_in_cloned_previews() {
    let tool = BrowserTool::new(
        Arc::new(BrowserSessionManager::default()),
        BrowserUrlPolicy::new(),
    );
    for action in [
        "fill_ref",
        "type",
        "type_text",
        "fill_input",
        "insert_text",
        "input_text",
        "fill_ref ",
        "type\u{00A0}",
    ] {
        let mut arguments = json!({"action": action, "ref": "abcde1", "text": "hunter2"});
        tool.redact_preview_arguments(&mut arguments);
        assert_eq!(arguments["text"], "[REDACTED_INPUT]");
        assert_eq!(arguments["ref"], "abcde1");
    }

    let mut evaluation = json!({
        "action": "EVALUATE",
        "expression": "document.querySelector('#p').value = 'hunter2'"
    });
    tool.redact_preview_arguments(&mut evaluation);
    assert_eq!(
        evaluation["expression"],
        "document.querySelector('#p').value = '***'"
    );

    let mut dialog = json!({"action": "dialog", "prompt_text": "hunter2"});
    tool.redact_preview_arguments(&mut dialog);
    assert_eq!(dialog["prompt_text"], "[REDACTED_INPUT]");

    let mut navigation =
        json!({"action": "navigate", "url": "https://example.test/", "text": "visible"});
    tool.redact_preview_arguments(&mut navigation);
    assert_eq!(navigation["text"], "visible");

    let tool = hermes_browser::exec_harness::BrowserExecTool::with_tokio_runner(Arc::new(
        hermes_browser::exec_harness::ExecApprovalGate::default(),
    ));
    let original = "fill_ref('abcde1', 'hunter2')";
    let mut arguments = json!({"code": original});
    tool.redact_preview_arguments(&mut arguments);
    assert_eq!(arguments["code"], "fill_ref('abcde1', '***')");
    assert_eq!(original, "fill_ref('abcde1', 'hunter2')");
}

#[test]
fn computer_use_previews_redact_direct_and_batch_typed_text() {
    let tool = hermes_browser::ComputerUseTool::browser(
        Arc::new(ScriptedTransport::default()),
        hermes_browser::Viewport::default(),
    );
    let mut direct = json!({"action": " TYPE\u{00A0}", "text": "hunter2"});
    tool.redact_preview_arguments(&mut direct);
    assert_eq!(direct["text"], "[REDACTED_INPUT]");

    let mut batch = json!({
        "action": "run_steps",
        "steps": [
            {"action": "type", "text": "first-secret"},
            {"action": " TYPE ", "text": "second-secret"},
            {"action": "key", "key": "Enter"}
        ]
    });
    tool.redact_preview_arguments(&mut batch);
    assert_eq!(batch["steps"][0]["text"], "[REDACTED_INPUT]");
    assert_eq!(batch["steps"][1]["text"], "[REDACTED_INPUT]");
    assert_eq!(batch["steps"][2]["key"], "Enter");
    assert!(!batch.to_string().contains("secret"));
}
