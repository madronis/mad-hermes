//! Grounded tests for session runtime state and failed-start error card gating.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used)]

use hermes_core::{Message, SecretScope, SessionId, SessionMetadata, TokenUsage};
use hermes_gateway::{
    persist_failed_to_start_turn, running_after_delta, session_row_with_live_running,
    should_adopt_configured_route,
};
use hermes_storage::StateStore;
use serde_json::{Value, json};
use time::OffsetDateTime;

fn session(id: &str) -> SessionMetadata {
    let now = OffsetDateTime::UNIX_EPOCH;
    SessionMetadata {
        id: SessionId(id.to_owned()),
        title: "provider setup".to_owned(),
        platform: "gui".to_owned(),
        provider: String::new(),
        model: String::new(),
        cwd: "/".to_owned(),
        parent_session_id: None,
        usage: TokenUsage::default(),
        message_count: 1,
        created_at: now,
        updated_at: now,
        turn_started_at: None,
    }
}

#[test]
fn failed_to_start_error_card_survives_a_store_reload_without_entering_prompt_text() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("state.db");
    let store = StateStore::open(&path).unwrap();
    let id = SessionId("unsigned-chat".to_owned());
    store.create_session(&session(id.as_str())).unwrap();
    let user = Message::user("run this after setup");
    store.append_message(&id, &user).unwrap();
    let mut secrets = SecretScope::in_memory();
    secrets
        .set("TEST_PROVIDER_SECRET", "never-persist-me")
        .unwrap();

    assert!(
        persist_failed_to_start_turn(
            &store,
            &id,
            "No provider configured; secret never-persist-me",
            "",
            "",
            Some(&secrets),
        )
        .unwrap()
    );
    drop(store);

    let reloaded = StateStore::open(&path).unwrap();
    let rows = reloaded.load_messages(&id).unwrap();
    assert_eq!(rows.len(), 2);
    let card = rows.last().unwrap();
    assert_eq!(card.content, hermes_gateway::FAILED_TO_START_NOTICE);
    assert_eq!(card.display_kind.as_deref(), Some("failed_turn"));
    let metadata = card.display_metadata.as_ref().unwrap();
    assert_eq!(metadata["error_surface"]["provider_missing"], true);
    assert_eq!(
        metadata["error"],
        "No provider configured; secret [REDACTED]"
    );
    assert!(!card.content.contains("No provider configured"));
    assert!(!card.content.contains("never-persist-me"));
    assert!(!persist_failed_to_start_turn(&reloaded, &id, "duplicate", "", "", None).unwrap());
    assert_eq!(reloaded.load_messages(&id).unwrap().len(), 2);
}

#[test]
fn served_chat_with_an_unnamed_model_keeps_its_configured_provider() {
    assert!(!should_adopt_configured_route("custom", "", true, 0));
    assert!(!should_adopt_configured_route("custom", "", false, 7));
    assert!(!should_adopt_configured_route("custom", "named", false, 0));
    assert!(should_adopt_configured_route("custom", "", false, 0));
    assert!(should_adopt_configured_route("", "", false, 0));
    assert!(should_adopt_configured_route("auto", "", true, 0));
}

#[test]
fn single_row_delta_preserves_or_clears_only_truthful_running_state() {
    assert_eq!(running_after_delta(None, Some(true), false), Some(true));
    assert_eq!(
        running_after_delta(Some(false), Some(true), false),
        Some(false)
    );
    assert_eq!(running_after_delta(None, Some(true), true), Some(false));
    assert_eq!(running_after_delta(None, Some(false), false), Some(false));
    assert_eq!(running_after_delta(None, None, false), None);

    let stored = json!({"id": "chat-1", "turn_started_at": 1_700_000_000.0});
    assert_eq!(
        session_row_with_live_running(&stored, true)["is_running"],
        Value::Bool(true)
    );
    assert_eq!(
        session_row_with_live_running(&stored, false)["is_running"],
        Value::Bool(false)
    );
    assert_eq!(
        session_row_with_live_running(&json!("not a row"), true),
        json!("not a row")
    );
}
