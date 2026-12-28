#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Grounded native tool-image retention, replay, compaction, and sweep tests.
//!
//! These port the five upstream `test_vision_tool_image_replay.py` assertions
//! onto the Rust tool result, session database, replay state, and compaction
//! helpers, plus the path, symlink, and active-profile safety checks required
//! by the port.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use hermes_agent::ChatRequest;
use hermes_agent::compressor::{retire_stale_tool_result_images, strip_historical_media};
use hermes_agent::image_replay::{
    ClipReplayState, DEFAULT_DELEGATED_MAX_CALLS_PER_IMAGE, MAX_OUTBOUND_TOOL_IMAGES,
    OutboundToolImageBudget, ToolImageRoute, rebuilt_row_has_image, resolve_replay_recent_images,
    retain_tool_image, split_rebuilt_row, strip_rebuilt_tool_images, tool_image_sweep_due,
};
use hermes_core::{
    ApprovalMode, HermesConfig, HermesHome, ImageInput, Message, Role, SecretScope, SessionId,
    SessionMetadata, TokenUsage, ToolCall, VisionConfig,
};
use hermes_security::{
    MEDIA_CACHE_MAX_AGE_HOURS, PathPolicy, ToolImageStore, parse_tool_image_hint_parts,
};
use hermes_storage::StateStore;
use hermes_tools::{Tool, ToolContext, ToolResult, VisionAnalyzeTool};
use serde_json::json;
use time::OffsetDateTime;

fn tool_context(root: &Path) -> ToolContext {
    let home = HermesHome::new(root, "default").expect("profile home");
    let terminal: Arc<dyn hermes_terminal::TerminalBackend> =
        Arc::new(hermes_terminal::LocalTerminal::new(root.to_path_buf()));
    ToolContext {
        call_id: None,
        cancel_rx: None,
        workspace_root: root.to_path_buf(),
        path_policy: PathPolicy::new(root).expect("workspace policy"),
        approval: hermes_security::ApprovalEngine::new(hermes_core::ApprovalConfig {
            mode: ApprovalMode::Yolo,
            ..hermes_core::ApprovalConfig::default()
        })
        .expect("approval engine"),
        store: Arc::new(StateStore::open_in_memory().expect("in-memory store")),
        skills: Arc::new(hermes_skills::SkillManager::new(&home, Vec::new())),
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
        secret_prompt_run: hermes_skills::SecretPromptRun::default(),
        secret_capture: None,
    }
}

fn png(shade: u8) -> ImageInput {
    let bytes = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, shade];
    ImageInput::from_bytes("image/png", &bytes, None).expect("fixture PNG must validate")
}

fn session(id: &str) -> SessionMetadata {
    let now = OffsetDateTime::now_utc();
    SessionMetadata {
        id: SessionId(id.to_owned()),
        title: "vision tool image replay".to_owned(),
        platform: "cli".to_owned(),
        provider: "nous".to_owned(),
        model: "anthropic/claude-sonnet-4".to_owned(),
        cwd: "workspace".to_owned(),
        parent_session_id: None,
        usage: TokenUsage::default(),
        message_count: 0,
        created_at: now,
        updated_at: now,
        turn_started_at: None,
    }
}

fn call(index: usize, tool: &str) -> Message {
    Message::assistant(
        format!("label {index}"),
        None,
        vec![ToolCall {
            id: format!("call_{index}"),
            name: tool.to_owned(),
            arguments: serde_json::json!({}),
        }],
    )
}

fn message_images(messages: &[Message]) -> Vec<ImageInput> {
    messages
        .iter()
        .flat_map(|message| message.images.iter().cloned())
        .collect()
}

#[test]
fn the_tool_result_native_image_transport_round_trips() {
    let directory = tempfile::tempdir().expect("temp dir");
    let root = directory.path().join("native-inputs");
    let retained = retain_tool_image(&root, &png(7))
        .expect("retention must succeed")
        .expect("valid image must retain");
    let result = ToolResult::ok(format!("{}\n[screenshot]", retained.hint()))
        .with_native_image(retained.image().clone(), retained.hint());
    let mut transport = result;
    let native = transport
        .take_native_image()
        .expect("the reserved native image must decode");
    assert_eq!(native.image(), retained.image());
    assert_eq!(native.hint(), retained.hint());
    assert!(transport.metadata.is_null());
}

#[test]
fn next_turn_repeats_every_tool_image_byte_identically() {
    for tool in ["vision_analyze", "browser_exec"] {
        let directory = tempfile::tempdir().expect("temp dir");
        let root = directory.path().join("native-inputs");
        let mut state = ClipReplayState::new(&root);
        let session_id = SessionId(tool.to_owned());
        let mut live = vec![Message::user("Check these labels")];
        for index in 0..12 {
            let retained = retain_tool_image(&root, &png(u8::try_from(index).expect("shade")))
                .expect("retention must succeed")
                .expect("valid image must retain");
            let hint = retained.hint().to_owned();
            let image = retained.image().clone();
            let result = ToolResult::ok(format!("{tool} label {index}\n\n{hint}\n[screenshot]"))
                .with_native_image(image.clone(), hint);
            let mut transport = result.clone();
            let native = transport.take_native_image().expect("native image");
            live.push(call(index, tool));
            let mut row = Message::tool_result(format!("call_{index}"), tool, result.output);
            row.images.push(native.image().clone());
            live.push(row);
        }
        live.push(Message::user("and the expiry dates?"));

        let store = StateStore::open_in_memory().expect("in-memory store");
        let meta = session(&session_id.0);
        store.create_session(&meta).expect("create session");
        for message in &live {
            store
                .append_message(&session_id, message)
                .expect("append message");
        }
        let mut rebuilt = store.load_messages(&session_id).expect("load messages");
        assert!(rebuilt.iter().all(|message| message.images.is_empty()));

        let route = ToolImageRoute::new("nous", "anthropic/claude-sonnet-4", true);
        let outcome = state.replay_tool_images(&session_id, &mut rebuilt, &route, 3);
        assert_eq!(outcome.restored, 12, "{tool}");
        let live_images = message_images(&live);
        let rebuilt_images = message_images(&rebuilt);
        assert_eq!(rebuilt_images.len(), 12, "{tool}");
        assert_eq!(rebuilt_images, live_images, "{tool}");
        assert_eq!(rebuilt.len(), live.len(), "{tool}");
        for (live_message, rebuilt_message) in live.iter().zip(&rebuilt) {
            assert_eq!(live_message.role, rebuilt_message.role, "{tool}");
            assert_eq!(live_message.content, rebuilt_message.content, "{tool}");
            assert_eq!(live_message.images, rebuilt_message.images, "{tool}");
        }
    }
}

#[test]
fn compaction_retires_tool_images_of_a_rebuilt_history() {
    let directory = tempfile::tempdir().expect("temp dir");
    let root = directory.path().join("native-inputs");
    let mut state = ClipReplayState::new(&root);
    let session_id = SessionId("compaction".to_owned());
    let mut history = vec![Message::user("Check these labels")];
    for index in 0..6 {
        let retained = retain_tool_image(&root, &png(index)).expect("retention must succeed");
        let retained = retained.expect("valid image must retain");
        history.push(call(usize::from(index), "vision_analyze"));
        history.push(Message::tool_result(
            format!("call_{index}"),
            "vision_analyze",
            format!("{}\n[screenshot]", retained.hint()),
        ));
    }
    history.push(Message::user("and now?"));

    let route = ToolImageRoute::new("nous", "anthropic/claude-sonnet-4", true);
    let mut replayed = history.clone();
    assert_eq!(
        state
            .replay_tool_images(&session_id, &mut replayed, &route, 3)
            .restored,
        6
    );

    assert_eq!(retire_stale_tool_result_images(&mut history, 3), 3);
    let mut replayed = history.clone();
    assert_eq!(
        state
            .replay_tool_images(&session_id, &mut replayed, &route, 3)
            .restored,
        3
    );

    let mut kept = strip_historical_media(&history);
    assert_eq!(
        state
            .replay_tool_images(&session_id, &mut kept, &route, 3)
            .restored,
        1
    );
    assert_eq!(message_images(&kept).len(), 1);
    let newest = kept
        .iter()
        .rev()
        .find(|message| message.role == Role::Tool && !message.images.is_empty())
        .expect("the newest tool image must remain");
    assert!(newest.content.contains("[screenshot]"));
}

#[test]
fn no_tool_image_goes_to_a_route_that_refuses_them() {
    let directory = tempfile::tempdir().expect("temp dir");
    let root = directory.path().join("native-inputs");
    let mut state = ClipReplayState::new(&root);
    let session_id = SessionId("refusal".to_owned());
    let retained = retain_tool_image(&root, &png(3))
        .expect("retention must succeed")
        .expect("valid image must retain");
    let history = vec![
        Message::user("look"),
        call(0, "vision_analyze"),
        Message::tool_result(
            "call_0",
            "vision_analyze",
            format!("{}\n[screenshot]", retained.hint()),
        ),
        Message::user("and now?"),
    ];

    let accepting = ToolImageRoute::new("nous", "anthropic/claude-sonnet-4", true);
    let mut accepted = history.clone();
    assert_eq!(
        state
            .replay_tool_images(&session_id, &mut accepted, &accepting, 3)
            .restored,
        1
    );

    let refusing = ToolImageRoute::new("xiaomi", "mimo-v2.5", false);
    let mut refused = history.clone();
    assert_eq!(
        state
            .replay_tool_images(&session_id, &mut refused, &refusing, 3)
            .restored,
        0
    );
    assert_eq!(message_images(&refused), Vec::<ImageInput>::new());

    state.latch_tool_image_refusal(&session_id, &accepting);
    let mut latched = history;
    assert_eq!(
        state
            .replay_tool_images(&session_id, &mut latched, &accepting, 3)
            .restored,
        0
    );
    assert!(state.tool_image_refusal_latched(&session_id, &accepting));

    let claude = HermesConfig {
        provider: "nous".to_owned(),
        model: "anthropic/claude-sonnet-4".to_owned(),
        ..HermesConfig::default()
    };
    let xiaomi = HermesConfig {
        provider: "xiaomi".to_owned(),
        model: "mimo-v2.5".to_owned(),
        ..HermesConfig::default()
    };
    assert!(
        ToolImageRoute::from_config(&claude, "nous", "anthropic/claude-sonnet-4")
            .accepts_tool_result_images()
    );
    assert!(
        !ToolImageRoute::from_config(&xiaomi, "xiaomi", "mimo-v2.5").accepts_tool_result_images()
    );
}

#[test]
fn a_changed_kept_copy_never_reaches_the_model() {
    let directory = tempfile::tempdir().expect("temp dir");
    let root = directory.path().join("native-inputs");
    let retained = retain_tool_image(&root, &png(4))
        .expect("retention must succeed")
        .expect("valid image must retain");
    let changed = png(5).decoded_bytes().expect("fixture bytes");
    std::fs::write(retained.path(), changed).expect("tamper retained copy");
    assert!(
        retain_tool_image(&root, &png(4))
            .expect("retention must fail closed")
            .is_none()
    );

    let mut state = ClipReplayState::new(&root);
    let mut history = vec![
        call(0, "vision_analyze"),
        Message::tool_result(
            "call_0",
            "vision_analyze",
            format!("{}\n[screenshot]", retained.hint()),
        ),
    ];
    let route = ToolImageRoute::new("nous", "anthropic/claude-sonnet-4", true);
    assert_eq!(
        state
            .replay_tool_images(&SessionId("changed".to_owned()), &mut history, &route, 3)
            .restored,
        0
    );
    assert_eq!(message_images(&history), Vec::<ImageInput>::new());
}

#[cfg(unix)]
#[test]
fn path_symlink_and_profile_safety_checks_fail_closed() {
    let directory = tempfile::tempdir().expect("temp dir");
    let root = directory.path().join("native-inputs");
    let retained = retain_tool_image(&root, &png(6))
        .expect("retention must succeed")
        .expect("valid image must retain");
    assert!(retained.path().starts_with(&root));
    let outside = directory.path().join("outside.png");
    std::fs::write(&outside, png(7).decoded_bytes().expect("fixture bytes"))
        .expect("write outside fixture");

    // A saved hint outside the profile store never opens the outside file.
    let mut state = ClipReplayState::new(&root);
    let outside_hint = format!("[Image attached at: {}]", outside.display());
    let mut history = vec![
        call(0, "vision_analyze"),
        Message::tool_result(
            "call_0",
            "vision_analyze",
            format!("{outside_hint}\n[screenshot]"),
        ),
    ];
    let route = ToolImageRoute::new("nous", "anthropic/claude-sonnet-4", true);
    assert_eq!(
        state
            .replay_tool_images(&SessionId("outside".to_owned()), &mut history, &route, 3)
            .restored,
        0
    );

    // Replacing the retained entry with a symlink is refused, never followed.
    let link_root = directory.path().join("linked-root");
    let linked = retain_tool_image(&link_root, &png(8))
        .expect("retention must succeed")
        .expect("valid image must retain");
    std::fs::remove_file(linked.path()).expect("remove retained entry");
    std::os::unix::fs::symlink(&outside, linked.path()).expect("create symlink");
    assert!(retain_tool_image(&link_root, &png(8)).is_err());
    assert!(ToolImageStore::new(&link_root).read(linked.path()).is_err());

    // The age sweep for one profile never touches another profile's store.
    let first_home =
        HermesHome::new(directory.path().join("first"), "default").expect("first profile home");
    let second_home =
        HermesHome::new(directory.path().join("second"), "work").expect("second profile home");
    let first = ToolImageStore::for_home(&first_home);
    let second = ToolImageStore::for_home(&second_home);
    let old = first.retain(&png(9)).expect("retain").expect("image");
    let fresh = first.retain(&png(10)).expect("retain").expect("image");
    let other = second.retain(&png(11)).expect("retain").expect("image");
    let aged = SystemTime::now() - Duration::from_hours(25);
    for path in [old.path(), other.path()] {
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .expect("open retained file");
        file.set_times(std::fs::FileTimes::new().set_modified(aged))
            .expect("age retained file");
    }
    assert_eq!(
        first
            .sweep_aged(
                Duration::from_secs(MEDIA_CACHE_MAX_AGE_HOURS * 3600),
                SystemTime::now()
            )
            .expect("sweep"),
        1
    );
    assert!(!old.path().exists());
    assert!(fresh.path().exists());
    assert!(other.path().exists(), "another profile must stay untouched");
}

#[test]
fn vision_policy_window_and_rebuilt_row_helpers_stay_consistent() {
    let config = HermesConfig::default();
    assert_eq!(resolve_replay_recent_images(&config), 3);
    let disabled = HermesConfig {
        vision: hermes_core::VisionConfig {
            replay_recent_images: 0,
            ..hermes_core::VisionConfig::default()
        },
        ..HermesConfig::default()
    };
    assert_eq!(resolve_replay_recent_images(&disabled), 0);

    let row = "[Image attached at: /tmp/native-inputs/d/tool_x.png]\n[screenshot]";
    assert!(rebuilt_row_has_image(row));
    let parts = split_rebuilt_row(row).expect("one paired image");
    assert_eq!(parts.len(), 2);
    assert_eq!(
        strip_rebuilt_tool_images(row).as_deref(),
        Some(
            "[Image attached at: /tmp/native-inputs/d/tool_x.png]\n[screenshot removed to save context]"
        )
    );
    assert!(!rebuilt_row_has_image("[screenshot]"));
}

#[tokio::test]
async fn the_vision_tool_retains_its_own_result_and_a_rebuilt_turn_replays_it() {
    let directory = tempfile::tempdir().expect("temp dir");
    let workspace = directory.path().join("workspace");
    std::fs::create_dir_all(&workspace).expect("workspace");
    std::fs::write(
        workspace.join("label.png"),
        [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0x07],
    )
    .expect("fixture image");
    let ctx = tool_context(&workspace);
    let tool = VisionAnalyzeTool::new()
        .with_native_tool_images(true)
        .with_native_image_budget(262_144);
    let mut result = tool
        .execute(
            json!({"image_url": "label.png", "question": "What is on the label?"}),
            &ctx,
        )
        .await
        .expect("vision tool executes");
    assert!(!result.is_error);
    let native = result
        .take_native_image()
        .expect("the tool must hand back its own native image");
    assert!(result.metadata.is_null());
    assert!(result.output.contains("[screenshot]"));
    let hint = parse_tool_image_hint_parts(native.hint()).expect("retained hint");
    let retained_path = Path::new(hint.path);
    let file_name = retained_path
        .file_name()
        .and_then(|name| name.to_str())
        .expect("retained file name");
    let digest = file_name
        .strip_prefix("tool_")
        .and_then(|rest| rest.strip_suffix(".png"))
        .expect("tool_<sha256[:32]>.png name");
    assert_eq!(digest.len(), 32);
    assert!(
        digest
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    );
    assert!(retained_path.is_file(), "the retained copy must exist");
    assert!(
        retained_path.starts_with(ctx.hermes_home.cache_dir().join("native-inputs")),
        "the retained copy must live under the active profile store"
    );

    // Build the durable row exactly the engine does: a real tool result whose
    // reserved native attachment was moved onto the tool message. No synthetic
    // ToolResult is constructed anywhere in this path.
    let store = StateStore::open_in_memory().expect("in-memory store");
    let session_id = SessionId("native-vision-tool".to_owned());
    store
        .create_session(&session(&session_id.0))
        .expect("session");
    store
        .append_message(&session_id, &Message::user("Check the label"))
        .expect("user row");
    store
        .append_message(&session_id, &call(0, "vision_analyze"))
        .expect("call row");
    let mut tool_row = Message::tool_result("call_0", "vision_analyze", result.output);
    tool_row.images.push(native.image().clone());
    store
        .append_message(&session_id, &tool_row)
        .expect("tool row");
    let mut rebuilt = store.load_messages(&session_id).expect("reload");
    assert!(rebuilt.iter().all(|message| message.images.is_empty()));

    let mut replay = ClipReplayState::new(ctx.hermes_home.cache_dir().join("native-inputs"));
    let config = HermesConfig {
        provider: "nous".to_owned(),
        model: "anthropic/claude-sonnet-4".to_owned(),
        ..HermesConfig::default()
    };
    let route = ToolImageRoute::from_config(&config, "nous", "anthropic/claude-sonnet-4");
    assert!(route.accepts_tool_result_images());
    let outcome = replay.replay_tool_images(&session_id, &mut rebuilt, &route, 3);
    assert_eq!(outcome.restored, 1);
    assert_eq!(message_images(&rebuilt), vec![native.image().clone()]);
}

#[test]
fn a_text_only_model_on_an_approved_provider_never_receives_tool_images() {
    let directory = tempfile::tempdir().expect("temp dir");
    let root = directory.path().join("native-inputs");
    let retained = retain_tool_image(&root, &png(12))
        .expect("retention must succeed")
        .expect("valid image must retain");
    let history = vec![
        call(0, "vision_analyze"),
        Message::tool_result(
            "call_0",
            "vision_analyze",
            format!("{}\n[screenshot]", retained.hint()),
        ),
    ];
    let text_only = HermesConfig {
        provider: "openrouter".to_owned(),
        model: "deepseek/deepseek-chat".to_owned(),
        ..HermesConfig::default()
    };
    let route = ToolImageRoute::from_config(&text_only, "openrouter", "deepseek/deepseek-chat");
    assert!(!route.accepts_tool_result_images());
    let mut state = ClipReplayState::new(&root);
    let mut messages = history;
    let outcome =
        state.replay_tool_images(&SessionId("text-only".to_owned()), &mut messages, &route, 3);
    assert_eq!(outcome.restored, 0);
    assert_eq!(message_images(&messages), Vec::<ImageInput>::new());

    // The same provider serves a vision model, which must still accept images.
    let vision_route =
        ToolImageRoute::from_config(&text_only, "openrouter", "anthropic/claude-sonnet-4");
    assert!(vision_route.accepts_tool_result_images());
}

#[test]
fn outbound_budget_and_replay_lifetime_bound_the_chat_request() {
    let directory = tempfile::tempdir().expect("temp dir");
    let root = directory.path().join("native-inputs");
    let config = HermesConfig {
        vision: VisionConfig {
            embed_target_bytes: 64 * 1024,
            max_calls_per_image: Some(2),
            replay_recent_images: 3,
        },
        ..HermesConfig::default()
    };
    let budget = OutboundToolImageBudget::from_config(&config);
    assert_eq!(budget.per_image_bytes, 64 * 1024);
    assert_eq!(budget.total_bytes, 512 * 1024);
    assert_eq!(budget.max_images, MAX_OUTBOUND_TOOL_IMAGES);
    assert_eq!(budget.max_calls_per_image, Some(2));

    let mut messages = Vec::new();
    for index in 0..12_u8 {
        let mut bytes = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        bytes.resize(40_000, 0xA5);
        bytes.push(index);
        let image = ImageInput::from_bytes("image/png", &bytes, None).expect("fixture image");
        let mut row = Message::tool_result(
            format!("call_{index}"),
            "browser_screenshot",
            "[screenshot]",
        );
        row.images.push(image);
        messages.push(row);
    }
    let mut state = ClipReplayState::new(&root);
    let session_id = SessionId("outbound-budget".to_owned());
    assert!(
        state.evict_stale_outbound_tool_images(&session_id, &mut messages, budget) > 0,
        "an over-budget request must evict stale images"
    );
    let images = message_images(&messages);
    assert!(images.len() <= MAX_OUTBOUND_TOOL_IMAGES);
    assert!(images.iter().map(ImageInput::decoded_len).sum::<usize>() <= budget.total_bytes);
    assert!(
        messages
            .iter()
            .filter(|message| message.role == Role::Tool)
            .any(|message| message
                .content
                .contains("[screenshot removed to save context]")),
        "evicted rows must carry the clean placeholder"
    );

    // Construct the exact outgoing request shape and re-check the bound.
    let request = ChatRequest {
        model: "anthropic/claude-sonnet-4".to_owned(),
        messages: messages.clone(),
        tools: Vec::new(),
        max_tokens: None,
        temperature: None,
        stream: false,
        reasoning_effort: None,
        thinking_budget: None,
        tool_choice: None,
        service_tier: None,
        watched_turn_fast_retry: None,
        response_format: None,
        extra_body: std::collections::BTreeMap::new(),
        auxiliary_metadata: None,
    };
    let request_images = message_images(&request.messages);
    assert!(request_images.len() <= MAX_OUTBOUND_TOOL_IMAGES);
    assert!(
        request_images
            .iter()
            .map(ImageInput::decoded_len)
            .sum::<usize>()
            <= budget.total_bytes
    );

    // Replaying the identical payload more often than the lifetime allows
    // retires it completely instead of growing the request every turn.
    let mut repeated = vec![Message::tool_result(
        "call_same",
        "browser_screenshot",
        "[screenshot]",
    )];
    repeated[0].images.push(png(13).clone());
    repeated[0].images.push(png(13));
    let lifetime_session = SessionId("outbound-lifetime".to_owned());
    assert_eq!(
        state.evict_stale_outbound_tool_images(&lifetime_session, &mut repeated, budget),
        0
    );
    assert_eq!(message_images(&repeated).len(), 2);
    let evicted = state.evict_stale_outbound_tool_images(&lifetime_session, &mut repeated, budget);
    assert_eq!(evicted, 2);
    assert_eq!(message_images(&repeated), Vec::<ImageInput>::new());
    assert!(
        repeated[0]
            .content
            .contains("[screenshot removed to save context]")
    );
}

#[test]
fn unset_per_image_cap_defaults_to_three_only_for_delegated_subagents() {
    let directory = tempfile::tempdir().expect("temp dir");
    let root = directory.path().join("native-inputs");
    let base = VisionConfig {
        embed_target_bytes: 64 * 1024,
        max_calls_per_image: None,
        replay_recent_images: 3,
    };
    let delegated = OutboundToolImageBudget::from_config_for_role(&base, true);
    assert_eq!(DEFAULT_DELEGATED_MAX_CALLS_PER_IMAGE, 3);
    assert_eq!(
        delegated.max_calls_per_image,
        Some(DEFAULT_DELEGATED_MAX_CALLS_PER_IMAGE)
    );

    let top_level = OutboundToolImageBudget::from_config_for_role(&base, false);
    assert_eq!(top_level.max_calls_per_image, None);

    let uncapped = VisionConfig {
        max_calls_per_image: Some(0),
        ..base
    };
    let delegated_uncapped = OutboundToolImageBudget::from_config_for_role(&uncapped, true);
    assert_eq!(delegated_uncapped.max_calls_per_image, None);

    let mut state = ClipReplayState::new(&root);
    let repeated = || {
        let mut message = Message::tool_result("call_same", "browser_screenshot", "[screenshot]");
        message.images.push(png(17));
        message
    };

    // Delegated subagent: sends 1..=3 stay under the default, the 4th evicts.
    let delegated_session = SessionId("delegated-default-cap".to_owned());
    let mut messages = vec![repeated()];
    for send in 1..=3 {
        assert_eq!(
            state.evict_stale_outbound_tool_images(&delegated_session, &mut messages, delegated),
            0,
            "delegated send {send} must keep the image"
        );
        assert_eq!(message_images(&messages).len(), 1);
    }
    assert_eq!(
        state.evict_stale_outbound_tool_images(&delegated_session, &mut messages, delegated),
        1,
        "the 4th delegated send must evict the image"
    );
    assert_eq!(message_images(&messages), Vec::<ImageInput>::new());
    assert!(
        messages[0]
            .content
            .contains("[screenshot removed to save context]")
    );

    // Top-level session: the same repeated sends stay uncapped.
    let top_session = SessionId("top-level-no-cap".to_owned());
    let mut messages = vec![repeated()];
    for send in 1..=5 {
        assert_eq!(
            state.evict_stale_outbound_tool_images(&top_session, &mut messages, top_level),
            0,
            "top-level send {send} must keep the image"
        );
        assert_eq!(message_images(&messages).len(), 1);
    }

    // Explicit Some(0) disables the per-image cap even for delegated subagents.
    let uncapped_session = SessionId("delegated-explicit-off".to_owned());
    let mut messages = vec![repeated()];
    for send in 1..=5 {
        assert_eq!(
            state.evict_stale_outbound_tool_images(
                &uncapped_session,
                &mut messages,
                delegated_uncapped
            ),
            0,
            "explicitly uncapped delegated send {send} must keep the image"
        );
        assert_eq!(message_images(&messages).len(), 1);
    }
}

#[test]
fn the_periodic_tool_image_sweep_is_throttled_to_one_hour() {
    assert!(!tool_image_sweep_due(1_000, 1_000));
    assert!(!tool_image_sweep_due(1_000, 1_000 + 3_599));
    assert!(tool_image_sweep_due(1_000, 1_000 + 3_600));
    assert!(tool_image_sweep_due(1_000, 9_999));
    // A clock that moves backwards must never sweep on every turn.
    assert!(!tool_image_sweep_due(9_999, 1_000));
}
