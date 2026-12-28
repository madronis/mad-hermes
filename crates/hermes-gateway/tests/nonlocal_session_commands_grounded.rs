//! Grounded tests for nonlocal session command admission and viewer reads.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use hermes_agent::{AIAgent, AgentConfig};
use hermes_core::{
    GatewayConfig, HermesConfig, HermesHome, SessionId, SessionMetadata, TokenUsage,
};
use hermes_cron::{CronScheduler, MissedRunPolicy};
use hermes_gateway::{
    CommandKind, GatewayState, LocalSessionRegistry, PROTOCOL_VERSION, SessionAdmission,
    SessionCommand, SessionSource, SessionTurnCoordinator, TurnControls, admit_session_command,
    build_router_with_home, chat_workspace_skill_exists, chat_workspace_skills,
    delivery_adapters_for_profile, enabled_toolsets, parse_slash_command,
};
use hermes_security::PairingGate;
use hermes_storage::{SessionOrigin, StateStore};
use serde_json::{Value, json};
use tempfile::{TempDir, tempdir};
use time::OffsetDateTime;
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};
use zeroize::Zeroizing;

const TOKEN: &str = "nonlocal-session-commands-token";
const OWNER: &str = "runs in the telegram chat that owns this session, not from this viewer";

type TestResult<T> = Result<T, Box<dyn std::error::Error>>;

struct Fixture {
    _directory: TempDir,
    _home: HermesHome,
    workspace: PathBuf,
    address: SocketAddr,
    store: Arc<StateStore>,
    server: JoinHandle<()>,
}

impl Fixture {
    async fn new() -> TestResult<Self> {
        let directory = tempdir()?;
        let home = HermesHome::new(directory.path().join("home"), "default")?;
        home.ensure_layout()?;
        let workspace = directory.path().join("chat-workspace");
        std::fs::create_dir_all(&workspace)?;
        let store = Arc::new(StateStore::open_in_memory()?);
        let mut config = HermesConfig::default();
        config.toolsets.enabled = vec!["web".to_owned(), "terminal".to_owned()];
        config.toolsets.disabled = vec!["terminal".to_owned()];
        let agent = Arc::new(AIAgent::new_scripted(
            AgentConfig {
                config,
                context_window: 32_768,
                workspace_root: workspace.clone(),
                home: home.clone(),
            },
            Arc::clone(&store),
            vec!["no turn runs in these tests".to_owned()],
        )?);
        let cron = Arc::new(CronScheduler::new(
            Arc::clone(&store),
            1,
            MissedRunPolicy::RunOnce,
        )?);
        let pairing = Arc::new(Mutex::new(PairingGate::new(
            b"nonlocal-session-commands-pairing",
        )?));
        let state = Arc::new(GatewayState {
            agent,
            store: Arc::clone(&store),
            cron,
            coordinator: Arc::new(SessionTurnCoordinator::new()),
            controls: Arc::new(TurnControls::default().with_store(Arc::clone(&store))),
            pairing,
            bearer_token: Some(Zeroizing::new(TOKEN.to_owned())),
            webhook_secret: None,
            whatsapp_app_secret: None,
            whatsapp_verify_token: None,
            msgraph_client_state: None,
            matrix_webhook_token: None,
            mattermost_webhook_token: None,
            signal_webhook_token: None,
            google_chat_webhook_token: None,
            line_channel_secret: None,
            bluebubbles_webhook_token: None,
            ntfy_webhook_token: None,
            dingtalk_webhook_token: None,
            feishu_webhook_token: None,
            wecom_webhook_token: None,
            weixin_webhook_token: None,
            qq_webhook_token: None,
            sms_webhook_token: None,
            email_webhook_token: None,
            irc_webhook_token: None,
            simplex_webhook_token: None,
            home_assistant_webhook_token: None,
            approval_broker: None,
            telegram_health: None,
            web_dist_dir: None,
            platform_outbox: None,
            config: GatewayConfig::default(),
        });
        let router = build_router_with_home(state, Some(home.root().to_path_buf()));
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        Ok(Self {
            _directory: directory,
            _home: home,
            workspace,
            address,
            store,
            server,
        })
    }

    fn seed_messaging_session(&self, id: &str) -> TestResult<SessionMetadata> {
        let stamp = OffsetDateTime::from_unix_timestamp(1_704_067_200)?;
        let metadata = SessionMetadata {
            id: SessionId(id.to_owned()),
            title: "Owned elsewhere".to_owned(),
            platform: "telegram".to_owned(),
            provider: "fixture".to_owned(),
            model: "fixture".to_owned(),
            cwd: self.workspace.to_string_lossy().into_owned(),
            parent_session_id: None,
            usage: TokenUsage {
                input_tokens: 11,
                output_tokens: 4,
                ..TokenUsage::default()
            },
            message_count: 2,
            created_at: stamp,
            updated_at: stamp,
            turn_started_at: Some(1_704_067_201.5),
        };
        self.store.create_session(&metadata)?;
        assert!(self.store.set_session_origin(
            &metadata.id,
            &SessionOrigin {
                user_id: Some("human".to_owned()),
                chat_id: Some("owned-chat".to_owned()),
                chat_type: Some("dm".to_owned()),
            },
        )?);
        Ok(metadata)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.server.abort();
    }
}

struct WsClient {
    socket: WebSocketStream<MaybeTlsStream<TcpStream>>,
    next_id: i64,
}

impl WsClient {
    async fn connect(address: SocketAddr) -> TestResult<Self> {
        let (socket, _) = connect_async(format!("ws://{address}/ws")).await?;
        let mut client = Self { socket, next_id: 1 };
        let response = client.call("auth", json!({"token": TOKEN})).await?;
        assert_eq!(response["result"]["authenticated"], json!(true));
        Ok(client)
    }

    async fn call(&mut self, method: &str, params: Value) -> TestResult<Value> {
        let id = self.next_id;
        self.next_id += 1;
        self.socket
            .send(Message::Text(
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "method": method,
                    "params": params,
                })
                .to_string()
                .into(),
            ))
            .await?;
        loop {
            let frame = timeout(Duration::from_secs(15), self.socket.next())
                .await?
                .ok_or("WebSocket closed")??;
            let Message::Text(text) = frame else {
                continue;
            };
            let response: Value = serde_json::from_str(text.as_str())?;
            if response.get("id").and_then(Value::as_i64) == Some(id) {
                assert_eq!(response["protocol"], json!(PROTOCOL_VERSION));
                return Ok(response);
            }
        }
    }
}

fn assert_success(response: &Value) {
    assert!(response.get("result").is_some(), "{response}");
    assert!(response.get("error").is_none(), "{response}");
}

fn assert_owner_refusal(response: &Value, label: &str, secret: &str) {
    let expected = format!("{label} {OWNER}");
    assert_eq!(response["error"]["code"], json!(-32601), "{response}");
    assert_eq!(
        response["error"]["message"],
        json!("unsupported_command"),
        "{response}"
    );
    assert_eq!(
        response["error"]["data"]["reason"],
        json!("unsupported_command"),
        "{response}"
    );
    assert_eq!(
        response["error"]["data"]["field"],
        json!("session_source"),
        "{response}"
    );
    assert_eq!(
        response["error"]["data"]["detail"],
        json!(expected),
        "{response}"
    );
    assert!(!response.to_string().contains(secret), "{response}");
}

#[test]
fn local_identity_precedes_labels_and_refusal_labels_drop_arguments() -> TestResult<()> {
    let registry = LocalSessionRegistry::new();
    let id = SessionId("local-identity".to_owned());
    assert!(registry.register_source(&SessionSource::local_route(&id)));
    assert!(registry.contains(&id));
    assert_eq!(
        admit_session_command(true, "telegram", &SessionCommand::control("/title"))?,
        SessionAdmission::Local
    );

    let parsed = parse_slash_command("/usage reset private-token")?;
    assert_eq!(parsed.kind(), CommandKind::Control);
    assert_eq!(parsed.label(), "/usage reset");
    let refusal = admit_session_command(false, "telegram", &parsed).unwrap_err();
    assert_eq!(refusal.field, "session_source");
    assert_eq!(refusal.detail, format!("/usage reset {OWNER}"));
    assert!(!refusal.data().to_string().contains("private-token"));

    let bare_usage = parse_slash_command("/usage")?;
    assert_eq!(
        admit_session_command(false, "telegram", &bare_usage)?,
        SessionAdmission::ViewerRead
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn real_ws_admits_registered_local_sessions_before_nonlocal_labels() -> TestResult<()> {
    let fixture = Fixture::new().await?;
    let mut client = WsClient::connect(fixture.address).await?;
    let created = client
        .call(
            "session.create",
            json!({"session_id": "local-labelled", "source": "telegram"}),
        )
        .await?;
    assert_success(&created);
    let renamed = client
        .call(
            "session.title",
            json!({"session_id": "local-labelled", "title": "Local rename"}),
        )
        .await?;
    assert_success(&renamed);
    assert!(
        fixture
            .store
            .get_session(&SessionId("local-labelled".to_owned()))?
            .is_some_and(|row| row.title == "Local rename")
    );
    let status = client
        .call(
            "slash.exec",
            json!({"session_id": "local-labelled", "command": "/status"}),
        )
        .await?;
    assert_success(&status);
    assert_eq!(status["result"]["read_only"], json!(true));
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn real_ws_refuses_nonlocal_writes_diff_and_interactive_skills() -> TestResult<()> {
    const SECRET: &str = "private-argument-never-echo";
    let fixture = Fixture::new().await?;
    fixture.seed_messaging_session("owned-chat-session")?;
    let skill_dir = fixture
        .workspace
        .join(".hermes")
        .join("skills")
        .join("interactive-skill");
    std::fs::create_dir_all(&skill_dir)?;
    std::fs::write(
        skill_dir.join("SKILL.md"),
        "---\nname: interactive-skill\ndescription: Integration fixture\n---\nRun interactively.\n",
    )?;
    let mut client = WsClient::connect(fixture.address).await?;

    for method in ["session.title", "session.steer"] {
        let key = if method == "session.title" {
            "title"
        } else {
            "text"
        };
        let response = client
            .call(
                method,
                json!({"session_id": "owned-chat-session", key: SECRET}),
            )
            .await?;
        let label = if method == "session.title" {
            "/title"
        } else {
            "/steer"
        };
        assert_owner_refusal(&response, label, SECRET);
    }
    for (command, label) in [
        (format!("/diff {SECRET}"), "/diff"),
        (format!("/reset {SECRET}"), "/reset"),
        (format!("/interactive-skill {SECRET}"), "/interactive-skill"),
    ] {
        let response = client
            .call(
                "slash.exec",
                json!({"session_id": "owned-chat-session", "command": command}),
            )
            .await?;
        assert_owner_refusal(&response, label, SECRET);
    }

    let stored = fixture
        .store
        .get_session(&SessionId("owned-chat-session".to_owned()))?
        .ok_or("stored row vanished")?;
    assert_eq!(stored.title, "Owned elsewhere");
    assert!(stored.turn_started_at.is_some());
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn real_ws_turn_subscriptions_do_not_claim_or_unlock_messaging_sessions() -> TestResult<()> {
    const SECRET: &str = "subscription-secret-never-echo";
    let fixture = Fixture::new().await?;

    for (index, subscribe_method) in ["turn.subscribe", "session.turn.subscribe"]
        .into_iter()
        .enumerate()
    {
        let session_id = format!("messaging-subscription-{index}");
        let seeded = fixture.seed_messaging_session(&session_id)?;
        let mut viewer = WsClient::connect(fixture.address).await?;
        let response = viewer
            .call(
                subscribe_method,
                json!({"session_id": session_id, "private": SECRET}),
            )
            .await?;
        assert_owner_refusal(&response, subscribe_method, SECRET);

        for (method, key) in [("session.title", "title"), ("session.steer", "text")] {
            let response = viewer
                .call(method, json!({"session_id": session_id, key: SECRET}))
                .await?;
            let label = if method == "session.title" {
                "/title"
            } else {
                "/steer"
            };
            assert_owner_refusal(&response, label, SECRET);
        }
        assert_eq!(
            fixture.store.get_session(&seeded.id)?,
            Some(seeded.clone()),
            "subscription or follow-up control changed {subscribe_method} session"
        );

        let mut observer = WsClient::connect(fixture.address).await?;
        let unclaimed = observer
            .call(subscribe_method, json!({"session_id": session_id}))
            .await?;
        assert_owner_refusal(&unclaimed, subscribe_method, SECRET);
        assert_eq!(fixture.store.get_session(&seeded.id)?, Some(seeded));
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn real_ws_compression_does_not_claim_or_mutate_messaging_sessions() -> TestResult<()> {
    const SECRET: &str = "compression-secret-never-echo";
    let fixture = Fixture::new().await?;
    let seeded = fixture.seed_messaging_session("messaging-compression")?;
    let origin = fixture.store.get_session_origin(&seeded.id)?;
    let mut viewer = WsClient::connect(fixture.address).await?;

    let response = viewer
        .call(
            "session.mutate",
            json!({
                "session_id": "messaging-compression",
                "operation": "compress",
                "private": SECRET,
            }),
        )
        .await?;
    assert_owner_refusal(&response, "/compress", SECRET);
    assert_eq!(fixture.store.get_session(&seeded.id)?, Some(seeded.clone()));
    assert_eq!(fixture.store.get_session_origin(&seeded.id)?, origin);

    let mut observer = WsClient::connect(fixture.address).await?;
    let unclaimed = observer
        .call(
            "session.mutate",
            json!({"session_id": "messaging-compression", "operation": "compress"}),
        )
        .await?;
    assert_owner_refusal(&unclaimed, "/compress", SECRET);
    assert_eq!(fixture.store.get_session(&seeded.id)?, Some(seeded));
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn real_ws_skills_controls_are_refused_without_arguments_while_reads_pass() -> TestResult<()>
{
    const SECRET: &str = "secret-arg";
    let fixture = Fixture::new().await?;
    let seeded = fixture.seed_messaging_session("messaging-skills")?;
    let mut viewer = WsClient::connect(fixture.address).await?;

    for verb in [
        "approve",
        "apply",
        "reject",
        "deny",
        "drop",
        "approval",
        "mode",
        "enable",
        "disable",
        "install",
        "uninstall",
        "remove",
    ] {
        let parsed = parse_slash_command(&format!("/skills {verb} {SECRET}"))?;
        assert_eq!(parsed.kind(), CommandKind::Control);
        assert_eq!(parsed.label(), "/skills");
    }
    let response = viewer
        .call(
            "slash.exec",
            json!({
                "session_id": "messaging-skills",
                "command": format!("/skills approve {SECRET}"),
            }),
        )
        .await?;
    assert_owner_refusal(&response, "/skills", SECRET);
    assert_eq!(fixture.store.get_session(&seeded.id)?, Some(seeded));

    for command in [
        "/skills",
        "/skills list",
        "/skills show example",
        "/skills inspect example",
    ] {
        let response = viewer
            .call(
                "slash.exec",
                json!({"session_id": "messaging-skills", "command": command}),
            )
            .await?;
        assert_success(&response);
        assert_eq!(response["result"]["read_only"], json!(true));
        assert_eq!(response["result"]["command"], json!("skills"));
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn real_ws_viewer_reads_do_not_claim_or_touch_the_stored_row() -> TestResult<()> {
    let fixture = Fixture::new().await?;
    let seeded = fixture.seed_messaging_session("suspended-chat")?;
    let origin = fixture.store.get_session_origin(&seeded.id)?;
    let mut client = WsClient::connect(fixture.address).await?;

    for method in [
        "session.status",
        "session.usage",
        "session.context_breakdown",
    ] {
        let response = client
            .call(method, json!({"session_id": "suspended-chat"}))
            .await?;
        assert_success(&response);
        assert_eq!(response["result"]["session_id"], json!("suspended-chat"));
    }
    let status = client
        .call("session.status", json!({"session_id": "suspended-chat"}))
        .await?;
    assert_eq!(status["result"]["owned_by_connection"], json!(false));
    assert_eq!(status["result"]["enabled_toolsets"], json!(["web"]));
    assert_eq!(status["result"]["delivery_adapters"], json!([]));

    for command in ["/status", "/usage", "/help"] {
        let response = client
            .call(
                "slash.exec",
                json!({"session_id": "suspended-chat", "command": command}),
            )
            .await?;
        assert_success(&response);
        assert_eq!(response["result"]["read_only"], json!(true));
    }
    let after = fixture
        .store
        .get_session(&seeded.id)?
        .ok_or("stored row vanished after reads")?;
    assert_eq!(after, seeded);
    assert_eq!(fixture.store.get_session_origin(&seeded.id)?, origin);

    let mut secret_meta = seeded.clone();
    secret_meta.id = SessionId("secret-titled-chat".to_owned());
    secret_meta.title = format!("token {TOKEN} in title");
    secret_meta.cwd = format!("/srv/{TOKEN}/workspace");
    fixture.store.create_session(&secret_meta)?;
    assert!(fixture.store.set_session_origin(
        &secret_meta.id,
        &SessionOrigin {
            user_id: Some("human".to_owned()),
            chat_id: Some("owned-chat".to_owned()),
            chat_type: Some("dm".to_owned()),
        },
    )?);
    let slash_secret = client
        .call(
            "slash.exec",
            json!({"session_id": "secret-titled-chat", "command": "/status"}),
        )
        .await?;
    assert_success(&slash_secret);
    let slash_wire = serde_json::to_string(&slash_secret)?;
    assert!(
        !slash_wire.contains(TOKEN),
        "slash.exec /status leaked secret: {slash_wire}"
    );
    let direct_secret = client
        .call(
            "session.status",
            json!({"session_id": "secret-titled-chat"}),
        )
        .await?;
    assert_success(&direct_secret);
    let direct_wire = serde_json::to_string(&direct_secret)?;
    assert!(
        !direct_wire.contains(TOKEN),
        "session.status leaked secret: {direct_wire}"
    );

    let missing = client
        .call("session.usage", json!({"session_id": "missing-chat"}))
        .await?;
    assert_eq!(missing["error"]["code"], json!(-32004));
    assert!(
        fixture
            .store
            .get_session(&SessionId("missing-chat".to_owned()))?
            .is_none()
    );
    Ok(())
}

#[test]
fn session_info_uses_enabled_toolsets_and_only_the_owning_profile_adapters() {
    let mut config = HermesConfig::default();
    config.toolsets.enabled = vec!["web".to_owned(), "terminal".to_owned(), "web".to_owned()];
    config.toolsets.disabled = vec!["terminal".to_owned()];
    assert_eq!(enabled_toolsets(&config), vec!["web".to_owned()]);

    let adapters = delivery_adapters_for_profile(
        "default",
        [
            "telegram",
            "default:signal",
            "secondary:matrix",
            "secondary:slack",
        ],
    );
    assert_eq!(adapters, vec!["default:signal", "telegram"]);
    assert_eq!(
        delivery_adapters_for_profile("secondary", ["telegram", "secondary:matrix"]),
        vec!["secondary:matrix"]
    );
    assert_eq!(
        delivery_adapters_for_profile("offline", ["telegram"]),
        Vec::<String>::new()
    );
}

#[tokio::test(flavor = "current_thread")]
async fn chat_workspace_skill_scan_runs_off_loop_and_uses_the_chat_workspace() -> TestResult<()> {
    let directory = tempdir()?;
    let home = HermesHome::new(directory.path().join("home"), "default")?;
    home.ensure_layout()?;
    write_skill(&home.skills_dir().join("profile-skill"), "profile-skill")?;
    let workspace = directory.path().join("owning-chat-workspace");
    write_skill(
        &workspace
            .join(".hermes")
            .join("skills")
            .join("project-skill"),
        "project-skill",
    )?;

    let scan = tokio::spawn(chat_workspace_skills(home.clone(), workspace.clone()));
    tokio::task::yield_now().await;
    let skills = timeout(Duration::from_secs(2), scan).await???;
    assert_eq!(skills, vec!["profile-skill", "project-skill"]);
    assert!(chat_workspace_skill_exists(home.clone(), workspace.clone(), "project-skill").await?);
    assert!(!chat_workspace_skill_exists(home, workspace, "other-skill").await?);
    Ok(())
}

fn write_skill(directory: &Path, name: &str) -> std::io::Result<()> {
    std::fs::create_dir_all(directory)?;
    std::fs::write(
        directory.join("SKILL.md"),
        format!("---\nname: {name}\ndescription: Test fixture\n---\n# {name}\n"),
    )
}
