//! Recall windows, later user corrections and undone-turn hiding through the
//! session search tool.
//!
//! Rust port of the upstream session search recall and correction contracts:
//! the first match lists later prompts past its window and bookends, steer
//! corrections surface in the user's own words, redaction happens before the
//! character cap, and undone turns never come back through scroll or a parent
//! rebind.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;
use std::sync::Arc;

use hermes_core::{Message, SecretScope, SessionId, SessionMetadata, TokenUsage};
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
        session_id: SessionId("observer".to_owned()),
        secrets: Arc::new(SecretScope::default()),
        delegation_depth: 0,
        max_delegation_depth: 2,
        subagent_runner: None,
        cancel_rx: None,
        secret_prompt_run: hermes_skills::SecretPromptRun::Interactive,
        secret_capture: None,
    }
}

fn create_session(store: &StateStore, id: &str, title: &str, parent: Option<&str>) {
    let now = OffsetDateTime::now_utc();
    store
        .create_session(&SessionMetadata {
            id: SessionId(id.to_owned()),
            title: title.to_owned(),
            platform: "cli".to_owned(),
            provider: "fixture".to_owned(),
            model: "fixture".to_owned(),
            cwd: String::new(),
            parent_session_id: parent.map(|parent| SessionId(parent.to_owned())),
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
            turn_started_at: None,
        })
        .unwrap();
}

async fn decoded(ctx: &ToolContext, args: Value) -> Value {
    let result = SessionSearchTool::new().execute(args, ctx).await.unwrap();
    assert!(!result.is_error, "{}", result.output);
    serde_json::from_str(&result.output).unwrap()
}

fn short(text: &str) -> String {
    text.chars().take(15).collect()
}

#[tokio::test]
async fn first_match_lists_later_prompts_past_its_window_and_bookends() {
    let directory = TempDir::new().unwrap();
    let store = StateStore::open_in_memory().unwrap();
    let mut ctx = context(directory.path(), store);
    let secret = ["recall", "fixture", "987654321"].join("-");
    let mut secrets = SecretScope::in_memory();
    secrets.set("RECALL_FIXTURE_SECRET", &secret).unwrap();
    ctx.secrets = Arc::new(secrets);
    create_session(&ctx.store, "ports", "Ports", None);
    let sid = SessionId("ports".to_owned());
    ctx.store
        .append_message(&sid, &Message::user("Set up zebrahost on 8080."))
        .unwrap();
    ctx.store
        .append_message(&sid, &Message::assistant("ok", None, Vec::new()))
        .unwrap();
    let mut parts: Vec<String> = (0..12).map(|index| format!("part {index}")).collect();
    parts[4] = "Actually, 9090.".to_owned();
    parts[5] = format!("{} {}", "x ".repeat(150), secret);
    for text in &parts {
        ctx.store
            .append_message(&sid, &Message::user(text))
            .unwrap();
        ctx.store
            .append_message(&sid, &Message::assistant("ok", None, Vec::new()))
            .unwrap();
    }

    let value = decoded(&ctx, json!({"query": "zebrahost", "session_id": "ports"})).await;
    let first = &value["hits"][0];
    let listed: Vec<String> = first["later_user_messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|message| message["content"].as_str().unwrap().to_owned())
        .collect();
    let expected: Vec<String> = parts[2..10].iter().map(|text| short(text)).collect();
    assert_eq!(
        listed.iter().map(|text| short(text)).collect::<Vec<_>>(),
        expected
    );
    assert!(!value.to_string().contains(&secret));
    assert!(listed[3].chars().count() <= 301);
    let continue_at = first["later_user_messages_continue_at"].as_i64().unwrap();
    let around = decoded(
        &ctx,
        json!({"session_id": "ports", "around_message_id": continue_at}),
    )
    .await;
    assert!(
        around["messages"]
            .as_array()
            .unwrap()
            .iter()
            .any(|message| message["content"] == json!("part 10")
                && message["anchor"] == json!(true))
    );
    assert!(around.get("later_user_messages").is_none());

    let sorted = decoded(
        &ctx,
        json!({"query": "zebrahost", "session_id": "ports", "sort": "newest"}),
    )
    .await;
    assert!(sorted["hits"][0].get("later_user_messages").is_none());
}

#[tokio::test]
async fn undone_turns_stay_out_of_scroll_and_parent_rebind() {
    let directory = TempDir::new().unwrap();
    let store = StateStore::open_in_memory().unwrap();
    let ctx = context(directory.path(), store);
    create_session(&ctx.store, "before", "Earlier", None);
    ctx.store
        .stop_session(&SessionId("before".to_owned()), "compression")
        .unwrap();
    create_session(&ctx.store, "colors", "Palette notebook", Some("before"));
    let sid = SessionId("colors".to_owned());
    ctx.store
        .append_message(&sid, &Message::user("Packing checklist"))
        .unwrap();
    ctx.store
        .append_message(&sid, &Message::assistant("Ready", None, Vec::new()))
        .unwrap();
    let undone = ctx
        .store
        .append_message(&sid, &Message::user("Choose marigold"))
        .unwrap();
    ctx.store
        .append_message(
            &sid,
            &Message::assistant("Old confirmation", None, Vec::new()),
        )
        .unwrap();
    let takeback = ctx.store.retry_last_user_turn(&sid).unwrap();
    assert!(takeback.is_some());
    ctx.store
        .append_message(&sid, &Message::user("Choose cyan for lighthouse"))
        .unwrap();
    ctx.store
        .append_message(
            &sid,
            &Message::assistant("Fresh confirmation", None, Vec::new()),
        )
        .unwrap();

    let value = decoded(
        &ctx,
        json!({"session_id": "colors", "around_message_id": undone}),
    )
    .await;
    assert_eq!(value["success"], json!(true));
    assert_ne!(value["around_message_id"], json!(undone));
    let rendered = value.to_string();
    assert!(!rendered.contains("Choose marigold"));
    assert!(!rendered.contains("Old confirmation"));
    assert!(rendered.contains("Choose cyan for lighthouse"));
    assert!(
        value["warning"]
            .as_str()
            .is_some_and(|warning| warning.contains("nearest"))
    );

    let by_parent = decoded(
        &ctx,
        json!({"session_id": "before", "around_message_id": undone}),
    )
    .await;
    assert_eq!(by_parent["session_id"], json!("colors"));
    assert_eq!(by_parent["around_message_id"], value["around_message_id"]);
    assert!(
        by_parent["warning"]
            .as_str()
            .is_some_and(|warning| warning.contains("rebound"))
    );
}

#[tokio::test]
async fn non_compression_parent_is_not_searched_or_rebound() {
    let directory = TempDir::new().unwrap();
    let store = StateStore::open_in_memory().unwrap();
    let mut ctx = context(directory.path(), store);
    create_session(&ctx.store, "plain-parent", "Plain parent", None);
    let parent_id = SessionId("plain-parent".to_owned());
    let parent_message = ctx
        .store
        .append_message(&parent_id, &Message::user("zephyr parent lineage only"))
        .unwrap();
    let holder = "plain-parent-archive";
    assert!(
        ctx.store
            .try_acquire_compression_lock(&parent_id, holder, 60)
            .unwrap()
    );
    let watermark = ctx.store.active_transcript_watermark(&parent_id).unwrap();
    let summary = vec![Message::assistant("summary plain parent", None, Vec::new())];
    ctx.store
        .replace_messages_in_place_compressed(
            &parent_id,
            &summary,
            &[],
            watermark,
            holder,
            "plain parent archive",
        )
        .unwrap();
    ctx.store
        .release_compression_lock(&parent_id, holder)
        .unwrap();
    ctx.store.stop_session(&parent_id, "session_reset").unwrap();
    create_session(
        &ctx.store,
        "plain-child",
        "Plain child",
        Some("plain-parent"),
    );
    let child_id = SessionId("plain-child".to_owned());
    let child_message = ctx
        .store
        .append_message(&child_id, &Message::user("cyan child-only correction"))
        .unwrap();
    assert_eq!(
        ctx.store
            .session_compression_lineage(child_id.as_str())
            .unwrap(),
        vec!["plain-child".to_owned()]
    );

    let parent_own = decoded(
        &ctx,
        json!({"session_id": "plain-parent", "query": "zephyr"}),
    )
    .await;
    assert_eq!(parent_own["count"], 1);
    let child_search = decoded(
        &ctx,
        json!({"session_id": "plain-child", "query": "zephyr"}),
    )
    .await;
    assert_eq!(child_search["count"], 0);
    assert_eq!(
        child_search["hits"].as_array().unwrap().as_slice(),
        &[] as &[serde_json::Value]
    );

    ctx.session_id = child_id;
    let by_parent = decoded(
        &ctx,
        json!({"session_id": "plain-parent", "around_message_id": child_message}),
    )
    .await;
    assert_eq!(by_parent["session_id"], json!("plain-parent"));
    assert!(
        by_parent["warning"]
            .as_str()
            .is_none_or(|warning| !warning.contains("rebound"))
    );
    let rendered = by_parent.to_string();
    assert!(!rendered.contains("cyan child-only correction"));
    assert!(parent_message > 0);
}

#[tokio::test]
async fn scroll_caps_total_shaped_content() {
    let directory = TempDir::new().unwrap();
    let store = StateStore::open_in_memory().unwrap();
    let ctx = context(directory.path(), store);
    create_session(&ctx.store, "scroll-cap", "Scroll cap", None);
    let sid = SessionId("scroll-cap".to_owned());
    let mut anchor = 0_i64;
    for index in 0..24 {
        let content = format!("entry-{index:02} {}", "z".repeat(4_000));
        let row = ctx
            .store
            .append_message(&sid, &Message::user(content))
            .unwrap();
        if index == 12 {
            anchor = row;
        }
    }
    let value = decoded(
        &ctx,
        json!({"session_id": "scroll-cap", "around_message_id": anchor, "window": 50}),
    )
    .await;
    let messages = value["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 24);
    let total_chars: usize = messages
        .iter()
        .map(|message| message["content"].as_str().unwrap().chars().count())
        .sum();
    assert!(
        total_chars <= 8_000,
        "scroll content exceeded the total budget: {total_chars}"
    );
}
