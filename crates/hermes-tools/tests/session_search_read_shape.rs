//! The direct session read shape: the session's stored summary plus the
//! visible ends of its transcript, so a long session's reply never loads the
//! middle it drops.
//!
//! Rust port of upstream `tests/tools/test_session_search_read_counts.py`:
//! the pinned-snapshot ends read on a file-backed store, the bounded writer
//! fallback without a snapshot reader, the truncated hint that tells the
//! caller how much is missing, and redaction before the per-message cap.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;
use std::sync::Arc;

use hermes_core::{Message, SecretScope, SessionId, SessionMetadata, TokenUsage, ToolCall};
use hermes_skills::SkillManager;
use hermes_storage::StateStore;
use hermes_terminal::{LocalTerminal, TerminalBackend};
use serde_json::{Value, json};
use tempfile::TempDir;
use time::OffsetDateTime;

use hermes_tools::SessionSearchTool;
use hermes_tools::trait_def::{Tool, ToolContext};

fn context(root: &Path, store: StateStore) -> ToolContext {
    let home = hermes_core::HermesHome::new(root, "default").unwrap();
    let terminal: Arc<dyn TerminalBackend> = Arc::new(LocalTerminal::new(root.to_path_buf()));
    ToolContext {
        call_id: None,
        cancel_rx: None,
        workspace_root: root.to_path_buf(),
        path_policy: hermes_security::PathPolicy::new(root).unwrap(),
        approval: hermes_security::ApprovalEngine::new(hermes_core::ApprovalConfig {
            mode: hermes_core::ApprovalMode::Yolo,
            ..hermes_core::ApprovalConfig::default()
        })
        .unwrap(),
        store: Arc::new(store),
        skills: Arc::new(SkillManager::new(&home, Vec::new())),
        hermes_home: home,
        terminal,
        bg_processes: Arc::new(hermes_terminal::BackgroundProcessRegistry::new(
            root.to_path_buf(),
        )),
        session_id: SessionId::generate(),
        secrets: Arc::new(hermes_core::SecretScope::default()),
        delegation_depth: 0,
        max_delegation_depth: 2,
        subagent_runner: None,
        secret_prompt_run: hermes_skills::SecretPromptRun::default(),
        secret_capture: None,
    }
}

/// Seed one session with `count` user messages whose content names their
/// position, so a truncated reply shows exactly which rows it kept.
fn seed_session(store: &StateStore, sid: &str, count: usize) {
    let now = OffsetDateTime::now_utc();
    store
        .create_session(&SessionMetadata {
            id: SessionId(sid.to_owned()),
            title: format!("Session {sid}"),
            platform: "cli".to_owned(),
            provider: "test".to_owned(),
            model: "test".to_owned(),
            cwd: "/workspace".to_owned(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
            turn_started_at: None,
        })
        .unwrap();
    for index in 1..=count {
        store
            .append_message(
                &SessionId(sid.to_owned()),
                &Message::user(format!("msg-{index:03}")),
            )
            .unwrap();
    }
}

async fn read(ctx: &ToolContext, sid: &str) -> Value {
    let result = SessionSearchTool::new()
        .execute(json!({"session_id": sid}), ctx)
        .await
        .unwrap();
    assert!(!result.is_error);
    serde_json::from_str(&result.output).unwrap()
}

fn read_contents(payload: &Value) -> Vec<String> {
    payload["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|message| message["content"].as_str().unwrap().to_owned())
        .collect()
}

#[tokio::test]
async fn a_long_session_read_returns_only_the_visible_ends() {
    let directory = TempDir::new().unwrap();
    let store = StateStore::open(&directory.path().join("state.db")).unwrap();
    seed_session(&store, "long", 45);
    let ctx = context(directory.path(), store);

    let payload = read(&ctx, "long").await;
    assert_eq!(payload["action"], json!("get"));
    assert_eq!(payload["message_count"], json!(45));
    assert_eq!(payload["truncated"], json!(true));
    let contents = read_contents(&payload);
    let expected: Vec<String> = (1..=20)
        .chain(36..=45)
        .map(|index| format!("msg-{index:03}"))
        .collect();
    assert_eq!(contents, expected);
    assert_eq!(
        payload["message"],
        json!("Session has 45 messages; showing 30 messages.")
    );
    // The stored summary block stays part of the reply.
    assert_eq!(payload["session"]["session_id"], json!("long"));
    assert_eq!(payload["session"]["message_count"], json!(45));
}

#[tokio::test]
async fn a_short_session_read_returns_every_message_without_a_hint() {
    let directory = TempDir::new().unwrap();
    let store = StateStore::open(&directory.path().join("state.db")).unwrap();
    seed_session(&store, "short", 12);
    let ctx = context(directory.path(), store);

    let payload = read(&ctx, "short").await;
    assert_eq!(payload["message_count"], json!(12));
    assert_eq!(payload["truncated"], json!(false));
    assert_eq!(read_contents(&payload).len(), 12);
    assert!(payload.get("message").is_none());
}

#[tokio::test]
async fn a_read_without_a_snapshot_reader_uses_the_bounded_writer_fallback() {
    // An in-memory store has no second connection to pin a generation, so the
    // same bounded ends come from one transaction on the writer connection.
    let directory = TempDir::new().unwrap();
    let store = StateStore::open_in_memory().unwrap();
    seed_session(&store, "fallback", 45);
    let ctx = context(directory.path(), store);

    let payload = read(&ctx, "fallback").await;
    assert_eq!(payload["message_count"], json!(45));
    assert_eq!(payload["truncated"], json!(true));
    let contents = read_contents(&payload);
    assert_eq!(contents.first().unwrap(), "msg-001");
    assert_eq!(contents.last().unwrap(), "msg-045");
    assert_eq!(contents.len(), 30);
}

#[tokio::test]
async fn a_read_caps_each_message_content() {
    let directory = TempDir::new().unwrap();
    let store = StateStore::open(&directory.path().join("state.db")).unwrap();
    seed_session(&store, "capped", 1);
    store
        .append_message(
            &SessionId("capped".to_owned()),
            &Message::user("x".repeat(3_000)),
        )
        .unwrap();
    let ctx = context(directory.path(), store);

    let payload = read(&ctx, "capped").await;
    let contents = read_contents(&payload);
    assert_eq!(contents.len(), 2);
    assert_eq!(contents[1].len(), 2_000);
    assert_eq!(
        payload["messages"][1]["content_truncated"],
        json!(true),
        "the archived row must say its content was cut"
    );
    assert!(payload["messages"][0].get("content_truncated").is_none());
}

#[tokio::test]
async fn a_read_redacts_a_secret_before_the_content_cap() {
    let directory = TempDir::new().unwrap();
    let store = StateStore::open(&directory.path().join("state.db")).unwrap();
    seed_session(&store, "secret-cut", 0);
    let needle = ["scope", "fixture", "987654321"].join("-");
    let content = format!("{}{needle}suffix", "x".repeat(1_995));
    store
        .append_message(&SessionId("secret-cut".to_owned()), &Message::user(content))
        .unwrap();
    let mut ctx = context(directory.path(), store);
    let mut secrets = SecretScope::in_memory();
    secrets.set("READ_TEST_SECRET", &needle).unwrap();
    ctx.secrets = Arc::new(secrets);

    let payload = read(&ctx, "secret-cut").await;
    let shown = payload["messages"][0]["content"].as_str().unwrap();
    assert_eq!(shown.len(), 2_000);
    assert!(shown.ends_with("[REDA"));
    assert!(!shown.contains(&needle));
    assert_eq!(payload["messages"][0]["content_truncated"], json!(true));
}

#[tokio::test]
async fn a_read_cuts_multibyte_utf8_only_at_a_character_boundary() {
    let directory = TempDir::new().unwrap();
    let store = StateStore::open(&directory.path().join("state.db")).unwrap();
    seed_session(&store, "utf8-cut", 0);
    store
        .append_message(
            &SessionId("utf8-cut".to_owned()),
            &Message::user(format!("{}étail", "x".repeat(1_999))),
        )
        .unwrap();
    let ctx = context(directory.path(), store);

    let payload = read(&ctx, "utf8-cut").await;
    assert_eq!(payload["messages"][0]["content"], json!("x".repeat(1_999)));
    assert_eq!(payload["messages"][0]["content_truncated"], json!(true));
}

#[tokio::test]
async fn a_read_redacts_tool_identity_and_nested_json_strings() {
    let directory = TempDir::new().unwrap();
    let store = StateStore::open(&directory.path().join("state.db")).unwrap();
    seed_session(&store, "tool-secrets", 0);
    let needle = ["scope", "fixture", "123456789"].join("-");
    let call = ToolCall {
        id: format!("call-{needle}"),
        name: format!("read-{needle}"),
        arguments: json!({
            "access": &needle,
            "nested": {"text": format!("prefix {needle} suffix")},
            "rows": [&needle],
            (format!("key-{needle}")): "value"
        }),
    };
    store
        .append_message(
            &SessionId("tool-secrets".to_owned()),
            &Message::assistant("", None, vec![call]),
        )
        .unwrap();
    store
        .append_message(
            &SessionId("tool-secrets".to_owned()),
            &Message::tool_result(
                format!("result-{needle}"),
                format!("lookup-{needle}"),
                format!("contains {needle}"),
            ),
        )
        .unwrap();
    let mut ctx = context(directory.path(), store);
    let mut secrets = SecretScope::in_memory();
    secrets.set("READ_TEST_SECRET", &needle).unwrap();
    ctx.secrets = Arc::new(secrets);

    let payload = read(&ctx, "tool-secrets").await;
    let call = &payload["messages"][0]["tool_calls"][0];
    assert_eq!(call["id"], json!("call-[REDACTED]"));
    assert_eq!(call["name"], json!("read-[REDACTED]"));
    let arguments: Value = serde_json::from_str(call["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(arguments["access"], json!("[REDACTED]"));
    assert_eq!(
        arguments["nested"]["text"],
        json!("prefix [REDACTED] suffix")
    );
    assert_eq!(arguments["rows"][0], json!("[REDACTED]"));
    assert_eq!(arguments["key-[REDACTED]"], json!("value"));
    assert_eq!(
        payload["messages"][1]["tool_call_id"],
        json!("result-[REDACTED]")
    );
    assert_eq!(payload["messages"][1]["name"], json!("lookup-[REDACTED]"));
    assert_eq!(
        payload["messages"][1]["content"],
        json!("contains [REDACTED]")
    );
    assert!(!payload.to_string().contains(&needle));
}

#[tokio::test]
async fn a_byte_capped_short_read_reports_the_actual_newest_messages() {
    let directory = TempDir::new().unwrap();
    let store = StateStore::open_in_memory().unwrap();
    seed_session(&store, "byte-capped", 0);
    for index in 1..=12 {
        let message = Message::assistant(
            format!("msg-{index:03}"),
            Some("r".repeat(3 * 1024 * 1024)),
            Vec::new(),
        );
        store
            .append_message(&SessionId("byte-capped".to_owned()), &message)
            .unwrap();
    }
    let ctx = context(directory.path(), store);

    let payload = read(&ctx, "byte-capped").await;
    assert_eq!(payload["message_count"], json!(12));
    assert_eq!(payload["truncated"], json!(true));
    assert_eq!(
        payload["message"],
        json!("Session has 12 messages; showing 10 messages.")
    );
    let expected: Vec<String> = (3..=12).map(|index| format!("msg-{index:03}")).collect();
    assert_eq!(read_contents(&payload), expected);
}
