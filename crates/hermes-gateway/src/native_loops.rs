//! Supervised native platform loops mounted inside the gateway.
//!
//! Seven platforms run a native loop next to their relay webhook route:
//!
//! - IRC keeps a registered TLS client connection (plaintext only to a literal
//!   loopback bouncer) and answers `PRIVMSG` traffic on the same socket.
//! - SimpleX keeps a WebSocket connection to a loopback SimpleX CLI and
//!   answers `newChatItem` events with `/s` send commands.
//! - DingTalk, Feishu, WeCom, SMS (Twilio), and Email accept signed vendor
//!   callbacks on `POST /native/webhooks/{platform}` and reply through the
//!   vendor REST API.
//!
//! Every loop is mounted only when its configuration keys are present. A
//! partially configured or invalid loop fails gateway startup closed with an
//! error that names the missing keys but never their values. Inbound
//! messages are gated by the gateway pairing registry and `allow_from`, run
//! through the shared turn controls, and every loop stops when the gateway
//! shutdown signal flips.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use futures_util::{Sink, SinkExt, Stream, StreamExt};
use hermes_core::{
    ApprovalAudience, ApprovalChoice, HermesError, HermesResult, SecretScope, SessionId,
};
use hermes_platforms::email::EmailRfc5322Message;
use hermes_platforms::irc::{IrcNativeClient, validate_irc_target, validate_nick};
use hermes_platforms::simplex::{
    SIMPLEX_MAX_MESSAGE_CHARS, SIMPLEX_MAX_RPC_FRAME_BYTES, build_simplex_jsonrpc_send,
};
use hermes_platforms::sms::SMS_SIGNATURE_HEADER;
use hermes_platforms::{
    DingTalkAdapter, DingTalkConfig, EmailAdapter, EmailConfig, EmailInbound, FeishuAdapter,
    FeishuConfig, InboundMessage, IrcConfig, IrcMessage, SimpleXAdapter, SimpleXConfig, SmsAdapter,
    SmsConfig, WecomAdapter, WecomConfig,
};
use hermes_security::{PairingGate, Redactor};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::{Semaphore, mpsc, watch};
use tokio::task::{JoinError, JoinSet};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
use tokio_tungstenite::{Connector, client_async_tls_with_config};
use tower_http::set_header::SetResponseHeaderLayer;

use crate::server::{
    ApprovalAudiencePin, ApprovalResponse, ControlAction, GatewayAgent, GatewayApprovalBroker,
    TurnControls, approval_choice_label, cancel_session, control_action,
    run_controlled_turn_prebooked_with_broker, summarize_approval_choices, webhook_session,
};

/// Transport label recorded in the gateway platform map for a mounted loop.
pub const NATIVE_LOOP_TRANSPORT: &str = "native_loop";

/// Path prefix of the signed vendor callback routes served by push loops.
pub const NATIVE_WEBHOOK_PREFIX: &str = "/native/webhooks";

/// Maximum accepted signed vendor callback body, in bytes.
pub const MAX_NATIVE_WEBHOOK_BODY_BYTES: usize = 256 * 1024;

/// Maximum concurrently running agent turns across every native loop.
pub const MAX_CONCURRENT_NATIVE_TURNS: usize = 8;

/// Bounded number of accepted callbacks waiting for a push loop.
pub const NATIVE_INGRESS_QUEUE_CAPACITY: usize = 64;

/// Default IRC TLS port used when `IRC_PORT` is not set.
pub const DEFAULT_IRC_TLS_PORT: u16 = 6697;

const NATIVE_REPLY_QUEUE_CAPACITY: usize = 64;
const MAX_NATIVE_INFLIGHT_PER_LOOP: usize = 32;
const MAX_SIMPLEX_REPLY_MESSAGES: usize = 64;
const NATIVE_CONNECT_TIMEOUT: Duration = Duration::from_secs(20);
const NATIVE_RECONNECT_INITIAL_DELAY: Duration = Duration::from_secs(1);
const NATIVE_RECONNECT_MAX_DELAY: Duration = Duration::from_secs(60);
const NATIVE_TURN_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);
const NATIVE_CLOSE_TIMEOUT: Duration = Duration::from_secs(1);
const NATIVE_LOOP_STOP_TIMEOUT: Duration = Duration::from_secs(6);
// Twice the WeCom signature freshness window, so a tuple cannot be replayed
// while its timestamp still verifies.
const WECOM_REPLAY_TTL: Duration = Duration::from_secs(600);
const WECOM_REPLAY_CAPACITY: usize = 4_096;

const IRC_PLACEHOLDER_RELAY_URL: &str = "https://irc-relay.example.invalid";
const SIMPLEX_PLACEHOLDER_BRIDGE_URL: &str = "https://simplex-bridge.example.invalid";
const IRC_QUIT_LINE: &str = "QUIT :Hermes gateway shutting down";

const NATIVE_BUSY_NOTICE: &str =
    "Hermes is busy with other conversations right now; please try again shortly.";
const NATIVE_SESSION_BUSY_NOTICE: &str =
    "Hermes is still working on your previous message; send /stop to cancel it.";
const NATIVE_FAILURE_NOTICE: &str = "Hermes could not complete that request.";
const NATIVE_PAIRED_NOTICE: &str = "Pairing complete. You can now message Hermes here.";
const NATIVE_PAIRING_FAILED_NOTICE: &str = "Pairing failed. Check the code and try again.";
const NATIVE_PAIRING_LOCKED_NOTICE: &str = "Too many failed pairing attempts; try again later.";
const NATIVE_PAIRING_UNAVAILABLE_NOTICE: &str = "Pairing is unavailable right now.";
const NATIVE_APPROVER_DENIED_NOTICE: &str =
    "Only a configured approver can answer this approval prompt.";
const NATIVE_APPROVALS_UNSUPPORTED_NOTICE: &str =
    "Approval policy changes are not available on this platform; no approval state was changed.";

/// One of the seven platforms served by a native gateway loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NativeLoopPlatform {
    /// DingTalk robot callbacks with REST replies.
    DingTalk,
    /// Feishu / Lark event callbacks with REST replies.
    Feishu,
    /// WeCom application callbacks with REST replies.
    Wecom,
    /// Twilio SMS callbacks with REST replies.
    Sms,
    /// Email gateway deliveries with threaded REST replies.
    Email,
    /// Registered IRC client connection.
    Irc,
    /// Loopback SimpleX CLI WebSocket connection.
    Simplex,
}

impl NativeLoopPlatform {
    /// Every native loop platform in canonical registry order.
    pub const ALL: [Self; 7] = [
        Self::DingTalk,
        Self::Feishu,
        Self::Wecom,
        Self::Sms,
        Self::Email,
        Self::Irc,
        Self::Simplex,
    ];

    /// Canonical registry slug.
    pub const fn slug(self) -> &'static str {
        match self {
            Self::DingTalk => "dingtalk",
            Self::Feishu => "feishu",
            Self::Wecom => "wecom",
            Self::Sms => "sms",
            Self::Email => "email",
            Self::Irc => "irc",
            Self::Simplex => "simplex",
        }
    }

    /// Human-readable platform name.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::DingTalk => "DingTalk",
            Self::Feishu => "Feishu",
            Self::Wecom => "WeCom",
            Self::Sms => "SMS",
            Self::Email => "Email",
            Self::Irc => "IRC",
            Self::Simplex => "SimpleX",
        }
    }

    /// Resolve a canonical slug.
    pub fn from_slug(slug: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|platform| platform.slug() == slug)
    }

    /// Keys that must all be present before the loop mounts.
    ///
    /// This is the registry's outbound configuration key list for the
    /// platform.
    pub const fn required_keys(self) -> &'static [&'static str] {
        match self {
            Self::DingTalk => &["DINGTALK_ACCESS_TOKEN", "DINGTALK_SIGNING_SECRET"],
            Self::Feishu => &[
                "FEISHU_APP_ID",
                "FEISHU_APP_SECRET",
                "FEISHU_VERIFICATION_TOKEN",
                "FEISHU_ENCRYPT_KEY",
            ],
            Self::Wecom => &[
                "WECOM_CORP_ID",
                "WECOM_SECRET",
                "WECOM_AGENT_ID",
                "WECOM_CALLBACK_TOKEN",
            ],
            Self::Sms => &[
                "TWILIO_ACCOUNT_SID",
                "TWILIO_AUTH_TOKEN",
                "TWILIO_PHONE_NUMBER",
                "SMS_WEBHOOK_URL",
            ],
            Self::Email => &[
                "EMAIL_API_BASE",
                "EMAIL_API_KEY",
                "EMAIL_FROM_ADDRESS",
                "EMAIL_WEBHOOK_TOKEN",
            ],
            Self::Irc => &["IRC_SERVER", "IRC_NICK", "IRC_CHANNEL"],
            Self::Simplex => &["SIMPLEX_WS_URL"],
        }
    }

    /// Optional keys read when the loop mounts.
    pub const fn optional_keys(self) -> &'static [&'static str] {
        match self {
            Self::Feishu => &["FEISHU_API_BASE"],
            Self::Irc => &["IRC_PORT", "IRC_SERVER_PASSWORD", "IRC_SASL_PASSWORD"],
            Self::DingTalk | Self::Wecom | Self::Sms | Self::Email | Self::Simplex => &[],
        }
    }

    /// Keys whose presence requests the loop.
    ///
    /// Keys shared with other features stay off this list: the relay webhook
    /// tokens and the `TWILIO_*` credentials used by the telephony skill do
    /// not mount a native loop on their own.
    pub const fn activation_keys(self) -> &'static [&'static str] {
        match self {
            Self::DingTalk => &["DINGTALK_ACCESS_TOKEN", "DINGTALK_SIGNING_SECRET"],
            Self::Feishu => &[
                "FEISHU_APP_ID",
                "FEISHU_APP_SECRET",
                "FEISHU_VERIFICATION_TOKEN",
                "FEISHU_ENCRYPT_KEY",
                "FEISHU_API_BASE",
            ],
            Self::Wecom => &[
                "WECOM_CORP_ID",
                "WECOM_SECRET",
                "WECOM_AGENT_ID",
                "WECOM_CALLBACK_TOKEN",
            ],
            Self::Sms => &["SMS_WEBHOOK_URL"],
            Self::Email => &["EMAIL_API_BASE", "EMAIL_API_KEY", "EMAIL_FROM_ADDRESS"],
            Self::Irc => &[
                "IRC_SERVER",
                "IRC_NICK",
                "IRC_CHANNEL",
                "IRC_PORT",
                "IRC_SERVER_PASSWORD",
                "IRC_SASL_PASSWORD",
            ],
            Self::Simplex => &["SIMPLEX_WS_URL"],
        }
    }

    /// Keys whose values are credentials and are redacted from every error,
    /// log line, and reply produced by the loop.
    pub const fn secret_keys(self) -> &'static [&'static str] {
        match self {
            Self::DingTalk => &["DINGTALK_ACCESS_TOKEN", "DINGTALK_SIGNING_SECRET"],
            Self::Feishu => &[
                "FEISHU_APP_SECRET",
                "FEISHU_VERIFICATION_TOKEN",
                "FEISHU_ENCRYPT_KEY",
            ],
            Self::Wecom => &["WECOM_SECRET", "WECOM_CALLBACK_TOKEN"],
            Self::Sms => &["TWILIO_AUTH_TOKEN"],
            Self::Email => &["EMAIL_API_KEY", "EMAIL_WEBHOOK_TOKEN"],
            Self::Irc => &["IRC_SERVER_PASSWORD", "IRC_SASL_PASSWORD"],
            Self::Simplex => &[],
        }
    }

    /// Signed callback route for push loops, or `None` for socket loops.
    pub const fn ingress_path(self) -> Option<&'static str> {
        match self {
            Self::DingTalk => Some("/native/webhooks/dingtalk"),
            Self::Feishu => Some("/native/webhooks/feishu"),
            Self::Wecom => Some("/native/webhooks/wecom"),
            Self::Sms => Some("/native/webhooks/sms"),
            Self::Email => Some("/native/webhooks/email"),
            Self::Irc | Self::Simplex => None,
        }
    }

    /// Whether the loop keeps a long-lived client socket.
    pub const fn is_socket_loop(self) -> bool {
        matches!(self, Self::Irc | Self::Simplex)
    }

    /// Chat kind used for session isolation and approval audiences.
    ///
    /// DingTalk and Feishu callbacks do not carry a trustworthy direct-chat
    /// marker through the adapters, so they are treated as shared chats.
    pub fn chat_type(self, channel_id: &str) -> &'static str {
        let shared = match self {
            Self::Irc => channel_id.starts_with('#') || channel_id.starts_with('&'),
            Self::Simplex => channel_id.starts_with('#'),
            Self::DingTalk | Self::Feishu => true,
            Self::Wecom | Self::Sms | Self::Email => false,
        };
        if shared { "group" } else { "dm" }
    }
}

impl fmt::Display for NativeLoopPlatform {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.slug())
    }
}

/// One inbound native-loop message prepared for the gateway turn handler.
#[derive(Debug, Clone)]
pub struct NativeInboundTurn {
    /// Platform that delivered the message.
    pub platform: NativeLoopPlatform,
    /// Gateway session derived from the platform, chat, and sender.
    pub session_id: SessionId,
    /// Conversation the reply is sent back to.
    pub channel_id: String,
    /// Platform sender identity used for pairing and approvals.
    pub sender_id: String,
    /// Chat kind (`dm` or `group`).
    pub chat_type: &'static str,
    /// Message text.
    pub text: String,
    /// Approval audience pinned while the turn runs.
    pub approval_audience: ApprovalAudience,
}

impl NativeInboundTurn {
    /// Build a turn with the same session derivation as the relay webhooks.
    pub fn new(
        platform: NativeLoopPlatform,
        channel_id: impl Into<String>,
        sender_id: impl Into<String>,
        text: impl Into<String>,
    ) -> Self {
        let channel_id = channel_id.into();
        let sender_id = sender_id.into();
        let chat_type = platform.chat_type(&channel_id);
        let session_id = webhook_session(
            platform.slug(),
            &sender_id,
            Some(&channel_id),
            Some(chat_type),
        );
        let approval_audience =
            ApprovalAudience::for_chat_type(chat_type).with_requester(sender_id.clone(), None);
        Self {
            platform,
            session_id,
            channel_id,
            sender_id,
            chat_type,
            text: text.into(),
            approval_audience,
        }
    }

    fn from_inbound(platform: NativeLoopPlatform, message: InboundMessage) -> Self {
        Self::new(
            platform,
            message.channel_id,
            message.sender_id,
            message.text,
        )
    }
}

/// Runs one authorized native-loop message through the gateway agent.
#[async_trait]
pub trait NativeTurnHandler: Send + Sync {
    /// Produce the reply text for `turn`.
    async fn handle_turn(&self, turn: &NativeInboundTurn) -> HermesResult<String>;
}

/// Production [`NativeTurnHandler`] backed by the gateway agent, turn
/// controls, and approval broker.
///
/// `/stop`, `/approve`, and `/deny` are answered before a turn is booked so
/// they work while the sender's previous turn is still running.
pub struct GatewayNativeTurnHandler {
    agent: Arc<dyn GatewayAgent>,
    controls: Arc<TurnControls>,
    approval_broker: Arc<GatewayApprovalBroker>,
}

impl GatewayNativeTurnHandler {
    /// Create a handler sharing the gateway's turn controls and broker.
    pub fn new(
        agent: Arc<hermes_agent::AIAgent>,
        controls: Arc<TurnControls>,
        approval_broker: Arc<GatewayApprovalBroker>,
    ) -> Self {
        let agent: Arc<dyn GatewayAgent> = agent;
        Self {
            agent,
            controls,
            approval_broker,
        }
    }

    async fn stop(&self, turn: &NativeInboundTurn) -> HermesResult<String> {
        let agent = Arc::clone(&self.agent);
        let controls = Arc::clone(&self.controls);
        let session_id = turn.session_id.clone();
        let stopped =
            tokio::task::spawn_blocking(move || cancel_session(&agent, &controls, &session_id))
                .await
                .map_err(|_| {
                    HermesError::Io(std::io::Error::other(
                        "native-loop stop task did not complete",
                    ))
                })??;
        Ok(if stopped {
            "Stopped the running request.".to_owned()
        } else {
            "Nothing is running right now.".to_owned()
        })
    }

    fn approve(&self, turn: &NativeInboundTurn, choice: ApprovalChoice) -> String {
        let session = turn.session_id.as_str();
        match self.approval_broker.respond_for_session_settled_by_actor(
            session,
            session,
            choice,
            Some(turn.sender_id.as_str()),
        ) {
            ApprovalResponse::Settled(effective) => format!(
                "Approval decision recorded: {}.",
                approval_choice_label(effective)
            ),
            ApprovalResponse::ActorDenied => NATIVE_APPROVER_DENIED_NOTICE.to_owned(),
            ApprovalResponse::NotFound => self.agent_approval_fallback(session, choice),
        }
    }

    fn approve_all(&self, turn: &NativeInboundTurn, choice: ApprovalChoice) -> String {
        let session = turn.session_id.as_str();
        match self.approval_broker.respond_all_for_session_by_actor(
            session,
            choice,
            Some(turn.sender_id.as_str()),
        ) {
            ApprovalResponse::Settled(settled) if settled.is_empty() => {
                self.agent_approval_fallback(session, choice)
            }
            ApprovalResponse::Settled(settled) => format!(
                "Approval decisions recorded ({}): {}.",
                settled.len(),
                summarize_approval_choices(&settled)
            ),
            ApprovalResponse::ActorDenied => NATIVE_APPROVER_DENIED_NOTICE.to_owned(),
            ApprovalResponse::NotFound => self.agent_approval_fallback(session, choice),
        }
    }

    fn agent_approval_fallback(&self, session: &str, choice: ApprovalChoice) -> String {
        if self.agent.respond_approval(session, choice) {
            "Approval decision recorded.".to_owned()
        } else {
            "No approval prompt is pending.".to_owned()
        }
    }
}

#[async_trait]
impl NativeTurnHandler for GatewayNativeTurnHandler {
    async fn handle_turn(&self, turn: &NativeInboundTurn) -> HermesResult<String> {
        match control_action(&turn.text) {
            ControlAction::Stop => return self.stop(turn).await,
            ControlAction::Approve(choice) => return Ok(self.approve(turn, choice)),
            ControlAction::ApproveAll(choice) => return Ok(self.approve_all(turn, choice)),
            ControlAction::Approvals(_) => {
                return Ok(NATIVE_APPROVALS_UNSUPPORTED_NOTICE.to_owned());
            }
            ControlAction::Pair(_) | ControlAction::None => {}
        }
        self.agent
            .create_session(&turn.session_id, turn.platform.slug())
            .await?;
        let prebooked = self.controls.begin(turn.session_id.clone())?;
        if *prebooked.0.borrow() {
            return Err(HermesError::Cancelled(
                "gateway is shutting down".to_owned(),
            ));
        }
        let _audience_pin = ApprovalAudiencePin::new(
            Arc::clone(&self.agent),
            turn.session_id.clone(),
            turn.approval_audience.clone(),
        );
        let output = run_controlled_turn_prebooked_with_broker(
            Arc::clone(&self.agent),
            Arc::clone(&self.controls),
            Some(Arc::clone(&self.approval_broker)),
            turn.session_id.clone(),
            turn.text.clone(),
            None,
            prebooked,
        )
        .await?;
        Ok(output.content)
    }
}

/// Sender authorization shared with the relay webhooks.
///
/// A sender is authorized when `platform:sender_id` is listed in the gateway
/// `allow_from` configuration or the sender has paired through the shared
/// pairing registry. `/pair CODE` is the only command accepted from an
/// unauthorized sender; every other unauthorized message is dropped without
/// a reply.
#[derive(Clone)]
pub struct NativeSenderPolicy {
    pairing: Arc<Mutex<PairingGate>>,
    allow_from: Arc<[String]>,
}

impl NativeSenderPolicy {
    /// Build a policy over the gateway pairing registry and `allow_from`.
    pub fn new(pairing: Arc<Mutex<PairingGate>>, allow_from: Vec<String>) -> Self {
        Self {
            pairing,
            allow_from: allow_from.into(),
        }
    }

    /// Whether `sender_id` may start turns on `platform`.
    pub fn is_authorized(&self, platform: NativeLoopPlatform, sender_id: &str) -> bool {
        let qualified = format!("{}:{sender_id}", platform.slug());
        if self.allow_from.iter().any(|allowed| allowed == &qualified) {
            return true;
        }
        self.pairing
            .lock()
            .is_ok_and(|gate| gate.is_authorized(platform.slug(), sender_id))
    }

    fn pair(&self, platform: NativeLoopPlatform, sender_id: &str, code: &str) -> &'static str {
        let Ok(mut gate) = self.pairing.lock() else {
            return NATIVE_PAIRING_UNAVAILABLE_NOTICE;
        };
        if gate.is_locked() || gate.is_sender_locked(platform.slug(), sender_id) {
            return NATIVE_PAIRING_LOCKED_NOTICE;
        }
        match gate.pair(platform.slug(), sender_id, code) {
            Ok(()) => NATIVE_PAIRED_NOTICE,
            Err(_) => NATIVE_PAIRING_FAILED_NOTICE,
        }
    }
}

impl fmt::Debug for NativeSenderPolicy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NativeSenderPolicy")
            .field("allow_from_entries", &self.allow_from.len())
            .finish_non_exhaustive()
    }
}

/// Configuration of the native IRC client loop.
pub struct IrcLoopConfig {
    irc: IrcConfig,
    host: String,
    port: u16,
    plaintext_loopback: bool,
}

impl IrcLoopConfig {
    /// Connect to `host:port` with the nickname, channel, and credentials in
    /// `irc`.
    ///
    /// A literal loopback host (`127.0.0.1` or `::1`) connects over plaintext
    /// TCP to a local bouncer; every other host requires TLS with WebPKI
    /// verification and passes the public-address SSRF policy.
    pub fn new(irc: IrcConfig, host: impl AsRef<str>, port: u16) -> HermesResult<Self> {
        let raw = host.as_ref().trim();
        let host = raw
            .strip_prefix('[')
            .and_then(|inner| inner.strip_suffix(']'))
            .unwrap_or(raw);
        if host.is_empty()
            || host.len() > 253
            || host
                .chars()
                .any(|character| character.is_control() || character.is_whitespace())
        {
            return Err(HermesError::Validation(
                "IRC server must be a host name or IP address".to_owned(),
            ));
        }
        if port == 0 {
            return Err(HermesError::Validation(
                "IRC port must be between 1 and 65535".to_owned(),
            ));
        }
        Ok(Self {
            plaintext_loopback: is_strict_loopback_literal(host),
            host: host.to_owned(),
            port,
            irc,
        })
    }

    /// Registered nickname.
    pub fn nick(&self) -> &str {
        self.irc.nick()
    }
}

impl fmt::Debug for IrcLoopConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("IrcLoopConfig")
            .field("host", &self.host)
            .field("port", &self.port)
            .field("plaintext_loopback", &self.plaintext_loopback)
            .field("nick", &self.irc.nick())
            .field("channel", &self.irc.channel())
            .finish_non_exhaustive()
    }
}

fn is_strict_loopback_literal(host: &str) -> bool {
    match host.parse::<IpAddr>() {
        Ok(IpAddr::V4(address)) => address == Ipv4Addr::LOCALHOST,
        Ok(IpAddr::V6(address)) => address == Ipv6Addr::LOCALHOST,
        Err(_) => false,
    }
}

/// Configuration of the native SimpleX CLI WebSocket loop.
pub struct SimplexLoopConfig {
    url: String,
    address: SocketAddr,
    adapter: SimpleXAdapter,
}

impl SimplexLoopConfig {
    /// Connect to a SimpleX CLI WebSocket at `ws://127.0.0.1:PORT` or
    /// `ws://[::1]:PORT`.
    ///
    /// The SimpleX CLI WebSocket API is unauthenticated, so only an explicit
    /// loopback address literal with an explicit port is accepted.
    pub fn new(ws_url: impl AsRef<str>) -> HermesResult<Self> {
        let url = reqwest::Url::parse(ws_url.as_ref().trim()).map_err(|_| {
            HermesError::Validation("SimpleX WebSocket URL is not a valid absolute URL".to_owned())
        })?;
        if url.scheme() != "ws" {
            return Err(HermesError::Validation(
                "SimpleX WebSocket URL must use ws:// to a loopback SimpleX CLI".to_owned(),
            ));
        }
        if !url.username().is_empty() || url.password().is_some() || url.fragment().is_some() {
            return Err(HermesError::Validation(
                "SimpleX WebSocket URL must not embed credentials or a fragment".to_owned(),
            ));
        }
        let ip = match url.host_str() {
            Some("127.0.0.1") => IpAddr::V4(Ipv4Addr::LOCALHOST),
            Some("[::1]") => IpAddr::V6(Ipv6Addr::LOCALHOST),
            _ => {
                return Err(HermesError::Security(
                    "SimpleX WebSocket URL must target 127.0.0.1 or [::1]".to_owned(),
                ));
            }
        };
        let port = url.port().ok_or_else(|| {
            HermesError::Validation("SimpleX WebSocket URL must name an explicit port".to_owned())
        })?;
        let adapter = SimpleXAdapter::new(
            SimpleXConfig::new(SIMPLEX_PLACEHOLDER_BRIDGE_URL, adapter_internal_secret())?,
            adapter_internal_secret(),
        )?;
        Ok(Self {
            url: url.to_string(),
            address: SocketAddr::new(ip, port),
            adapter,
        })
    }
}

impl fmt::Debug for SimplexLoopConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SimplexLoopConfig")
            .field("address", &self.address)
            .finish_non_exhaustive()
    }
}

/// Fresh per-process secret for adapter-internal pairing gates and the
/// placeholder relay credentials of socket loops.
///
/// Native loops authorize senders through the gateway pairing registry, so
/// these values are never shown to anyone and never authorize traffic.
fn adapter_internal_secret() -> String {
    format!("native-loop-{}", uuid::Uuid::new_v4().simple())
}

enum NativePushAdapter {
    DingTalk(Box<DingTalkAdapter>),
    Feishu(Box<FeishuAdapter>),
    Wecom(Box<NativeWecom>),
    Sms(Box<SmsAdapter>),
    Email(Box<EmailAdapter>),
}

/// WeCom adapter plus the replay guard its signed plaintext callbacks need.
struct NativeWecom {
    adapter: WecomAdapter,
    replay: Mutex<HashMap<[u8; 32], Instant>>,
}

impl NativeWecom {
    fn new(adapter: WecomAdapter) -> Self {
        Self {
            adapter,
            replay: Mutex::new(HashMap::new()),
        }
    }

    /// Record a verified callback tuple, refusing one already seen.
    fn first_use(&self, timestamp: &str, nonce: &str, signature: &str) -> bool {
        let mut digest = Sha256::new();
        for part in [
            timestamp.trim(),
            nonce.trim(),
            &signature.trim().to_ascii_lowercase(),
        ] {
            digest.update(u64::try_from(part.len()).unwrap_or(u64::MAX).to_be_bytes());
            digest.update(part.as_bytes());
        }
        let mut key = [0_u8; 32];
        key.copy_from_slice(&digest.finalize());
        let now = Instant::now();
        let mut seen = self.replay.lock().unwrap_or_else(PoisonError::into_inner);
        seen.retain(|_, recorded| now.saturating_duration_since(*recorded) < WECOM_REPLAY_TTL);
        if seen.contains_key(&key) {
            return false;
        }
        if seen.len() >= WECOM_REPLAY_CAPACITY
            && let Some(oldest) = seen
                .iter()
                .min_by_key(|(_, recorded)| **recorded)
                .map(|(digest, _)| *digest)
        {
            seen.remove(&oldest);
        }
        seen.insert(key, now);
        true
    }
}

impl NativePushAdapter {
    fn platform(&self) -> NativeLoopPlatform {
        match self {
            Self::DingTalk(_) => NativeLoopPlatform::DingTalk,
            Self::Feishu(_) => NativeLoopPlatform::Feishu,
            Self::Wecom(_) => NativeLoopPlatform::Wecom,
            Self::Sms(_) => NativeLoopPlatform::Sms,
            Self::Email(_) => NativeLoopPlatform::Email,
        }
    }
}

/// Validated native loop configuration, built before the gateway starts.
pub struct NativeLoopConfig {
    irc: Option<IrcLoopConfig>,
    simplex: Option<SimplexLoopConfig>,
    push: BTreeMap<NativeLoopPlatform, NativePushAdapter>,
    redaction: SecretScope,
}

impl Default for NativeLoopConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for NativeLoopConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NativeLoopConfig")
            .field("platforms", &self.platforms())
            .finish_non_exhaustive()
    }
}

impl NativeLoopConfig {
    /// An empty configuration that mounts no loop.
    pub fn new() -> Self {
        Self {
            irc: None,
            simplex: None,
            push: BTreeMap::new(),
            redaction: SecretScope::in_memory(),
        }
    }

    /// Load every requested native loop from the gateway secret scope.
    ///
    /// A loop is requested when any of its
    /// [`NativeLoopPlatform::activation_keys`] is present. A requested loop
    /// must have every [`NativeLoopPlatform::required_keys`] entry and valid
    /// values; Email additionally requires `EMAIL_TRUST_FROM_HEADER=true`.
    /// Startup fails closed otherwise, and the error names keys but never
    /// values.
    pub fn from_secret_scope(secrets: &SecretScope) -> HermesResult<Self> {
        let mut config = Self::new();
        for platform in NativeLoopPlatform::ALL {
            for key in platform.secret_keys() {
                if let Some(value) = secrets.get(key) {
                    config.redaction.set(key, value.as_str())?;
                }
            }
        }
        for platform in NativeLoopPlatform::ALL {
            let requested = platform
                .activation_keys()
                .iter()
                .any(|key| secrets.get(key).is_some());
            if !requested {
                continue;
            }
            let missing: Vec<&str> = platform
                .required_keys()
                .iter()
                .copied()
                .filter(|key| secrets.get(key).is_none())
                .collect();
            if !missing.is_empty() {
                return Err(HermesError::Config(format!(
                    "native {} loop is partially configured; set {} or remove its keys",
                    platform.display_name(),
                    missing.join(", ")
                )));
            }
            if let Err(error) = config.load_platform(platform, secrets) {
                return Err(HermesError::Config(format!(
                    "native {} loop configuration is invalid: {}",
                    platform.display_name(),
                    Redactor::redact_text(&error.to_string(), Some(&config.redaction))
                )));
            }
        }
        Ok(config)
    }

    fn load_platform(
        &mut self,
        platform: NativeLoopPlatform,
        secrets: &SecretScope,
    ) -> HermesResult<()> {
        let value = |key: &str| {
            secrets
                .get(key)
                .ok_or_else(|| HermesError::Config(format!("{key} is not set")))
        };
        match platform {
            NativeLoopPlatform::DingTalk => self.insert_dingtalk(DingTalkConfig::new(
                value("DINGTALK_ACCESS_TOKEN")?.as_str(),
                value("DINGTALK_SIGNING_SECRET")?.as_str(),
            )?),
            NativeLoopPlatform::Feishu => {
                let mut feishu = FeishuConfig::new(
                    value("FEISHU_APP_ID")?.as_str(),
                    value("FEISHU_APP_SECRET")?.as_str(),
                    value("FEISHU_VERIFICATION_TOKEN")?.as_str(),
                    value("FEISHU_ENCRYPT_KEY")?.as_str(),
                )?;
                if let Some(base) = secrets.get("FEISHU_API_BASE") {
                    feishu = feishu.with_api_base(base.as_str())?;
                }
                self.insert_feishu(feishu)
            }
            NativeLoopPlatform::Wecom => self.insert_wecom(WecomConfig::new(
                value("WECOM_CORP_ID")?.as_str(),
                value("WECOM_SECRET")?.as_str(),
                value("WECOM_AGENT_ID")?.as_str(),
                value("WECOM_CALLBACK_TOKEN")?.as_str(),
            )?),
            NativeLoopPlatform::Sms => self.insert_sms(
                SmsConfig::new(
                    value("TWILIO_ACCOUNT_SID")?.as_str(),
                    value("TWILIO_AUTH_TOKEN")?.as_str(),
                    value("TWILIO_PHONE_NUMBER")?.as_str(),
                )?
                .with_webhook_url(value("SMS_WEBHOOK_URL")?.as_str())?,
            ),
            NativeLoopPlatform::Email => self.insert_email(
                EmailConfig::new_with_private_access(
                    value("EMAIL_API_BASE")?.as_str(),
                    value("EMAIL_FROM_ADDRESS")?.as_str(),
                    value("EMAIL_API_KEY")?.as_str(),
                    value("EMAIL_WEBHOOK_TOKEN")?.as_str(),
                    false,
                )?,
                secret_flag_enabled(secrets, "EMAIL_TRUST_FROM_HEADER"),
            ),
            NativeLoopPlatform::Irc => {
                self.irc = Some(irc_loop_from_secrets(secrets)?);
                Ok(())
            }
            NativeLoopPlatform::Simplex => {
                self.simplex = Some(SimplexLoopConfig::new(value("SIMPLEX_WS_URL")?.as_str())?);
                Ok(())
            }
        }
    }

    fn insert_dingtalk(&mut self, config: DingTalkConfig) -> HermesResult<()> {
        config.register_redaction(&mut self.redaction)?;
        let adapter = DingTalkAdapter::new(config, adapter_internal_secret())?;
        self.insert_push(NativePushAdapter::DingTalk(Box::new(adapter)));
        Ok(())
    }

    fn insert_feishu(&mut self, config: FeishuConfig) -> HermesResult<()> {
        config.register_redaction(&mut self.redaction)?;
        let adapter = FeishuAdapter::new(config, adapter_internal_secret())?;
        self.insert_push(NativePushAdapter::Feishu(Box::new(adapter)));
        Ok(())
    }

    fn insert_wecom(&mut self, config: WecomConfig) -> HermesResult<()> {
        config.register_redaction(&mut self.redaction)?;
        let adapter = WecomAdapter::new(config, adapter_internal_secret())?;
        self.insert_push(NativePushAdapter::Wecom(Box::new(NativeWecom::new(
            adapter,
        ))));
        Ok(())
    }

    fn insert_sms(&mut self, config: SmsConfig) -> HermesResult<()> {
        if !config.has_webhook_url() {
            return Err(HermesError::Config(
                "the native SMS loop requires the public webhook URL Twilio signs".to_owned(),
            ));
        }
        config.register_redaction(&mut self.redaction)?;
        let adapter = SmsAdapter::new(config, adapter_internal_secret())?;
        self.insert_push(NativePushAdapter::Sms(Box::new(adapter)));
        Ok(())
    }

    fn insert_email(&mut self, config: EmailConfig, trust_from_header: bool) -> HermesResult<()> {
        if !trust_from_header {
            return Err(HermesError::Config(
                "the native Email loop requires EMAIL_TRUST_FROM_HEADER=true so the authenticated email gateway's From address can become the sender identity".to_owned(),
            ));
        }
        config.register_redaction(&mut self.redaction)?;
        let adapter = EmailAdapter::new(config, adapter_internal_secret())?;
        self.insert_push(NativePushAdapter::Email(Box::new(adapter)));
        Ok(())
    }

    fn insert_push(&mut self, adapter: NativePushAdapter) {
        self.push.insert(adapter.platform(), adapter);
    }

    /// Mount the DingTalk loop with an explicit configuration.
    pub fn with_dingtalk(mut self, config: DingTalkConfig) -> HermesResult<Self> {
        self.insert_dingtalk(config)?;
        Ok(self)
    }

    /// Mount the Feishu loop with an explicit configuration.
    pub fn with_feishu(mut self, config: FeishuConfig) -> HermesResult<Self> {
        self.insert_feishu(config)?;
        Ok(self)
    }

    /// Mount the WeCom loop with an explicit configuration.
    pub fn with_wecom(mut self, config: WecomConfig) -> HermesResult<Self> {
        self.insert_wecom(config)?;
        Ok(self)
    }

    /// Mount the SMS loop; `config` must carry the signed webhook URL.
    pub fn with_sms(mut self, config: SmsConfig) -> HermesResult<Self> {
        self.insert_sms(config)?;
        Ok(self)
    }

    /// Mount the Email loop; `trust_from_header` must be the explicit
    /// opt-in that lets the authenticated email gateway's `From` address
    /// become the sender identity.
    pub fn with_email(
        mut self,
        config: EmailConfig,
        trust_from_header: bool,
    ) -> HermesResult<Self> {
        self.insert_email(config, trust_from_header)?;
        Ok(self)
    }

    /// Mount the IRC client loop.
    pub fn with_irc(mut self, config: IrcLoopConfig) -> Self {
        if config.irc.register_redaction(&mut self.redaction).is_err() {
            tracing::error!("refusing to mount IRC without complete credential redaction");
            return self;
        }
        self.irc = Some(config);
        self
    }

    /// Mount the SimpleX CLI loop.
    pub fn with_simplex(mut self, config: SimplexLoopConfig) -> Self {
        self.simplex = Some(config);
        self
    }

    /// Mounted platforms in canonical order.
    pub fn platforms(&self) -> Vec<NativeLoopPlatform> {
        NativeLoopPlatform::ALL
            .into_iter()
            .filter(|platform| match platform {
                NativeLoopPlatform::Irc => self.irc.is_some(),
                NativeLoopPlatform::Simplex => self.simplex.is_some(),
                push => self.push.contains_key(push),
            })
            .collect()
    }

    /// Whether no loop is mounted.
    pub fn is_empty(&self) -> bool {
        self.irc.is_none() && self.simplex.is_none() && self.push.is_empty()
    }
}

fn secret_flag_enabled(secrets: &SecretScope, key: &str) -> bool {
    secrets.get(key).is_some_and(|value| {
        let trimmed = value.trim();
        trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
    })
}

fn irc_loop_from_secrets(secrets: &SecretScope) -> HermesResult<IrcLoopConfig> {
    let value = |key: &str| {
        secrets
            .get(key)
            .ok_or_else(|| HermesError::Config(format!("{key} is not set")))
    };
    let port = match secrets.get("IRC_PORT") {
        Some(raw) => raw
            .trim()
            .parse::<u16>()
            .ok()
            .filter(|port| *port > 0)
            .ok_or_else(|| {
                HermesError::Config("IRC_PORT must be a TCP port between 1 and 65535".to_owned())
            })?,
        None => DEFAULT_IRC_TLS_PORT,
    };
    let mut irc = IrcConfig::new(
        IRC_PLACEHOLDER_RELAY_URL,
        value("IRC_NICK")?.as_str(),
        value("IRC_CHANNEL")?.as_str(),
        adapter_internal_secret(),
    )?;
    if let Some(password) = secrets.get("IRC_SERVER_PASSWORD") {
        irc = irc.with_server_password(password.as_str())?;
    }
    if let Some(password) = secrets.get("IRC_SASL_PASSWORD") {
        irc = irc.with_sasl_password(password.as_str())?;
    }
    IrcLoopConfig::new(irc, value("IRC_SERVER")?.as_str(), port)
}

struct NativeDispatcher {
    handler: Arc<dyn NativeTurnHandler>,
    senders: NativeSenderPolicy,
    turn_permits: Arc<Semaphore>,
    redaction: Arc<SecretScope>,
}

impl NativeDispatcher {
    /// Authorize and run one inbound message, returning the reply to send.
    async fn dispatch(&self, turn: &NativeInboundTurn) -> Option<String> {
        let action = control_action(&turn.text);
        if let ControlAction::Pair(code) = &action {
            return Some(
                self.senders
                    .pair(turn.platform, &turn.sender_id, code)
                    .to_owned(),
            );
        }
        if !self.senders.is_authorized(turn.platform, &turn.sender_id) {
            tracing::debug!(
                platform = turn.platform.slug(),
                "dropping a native-loop message from an unpaired sender"
            );
            return None;
        }
        let _permit = if matches!(action, ControlAction::None) {
            let Ok(permit) = Arc::clone(&self.turn_permits).try_acquire_owned() else {
                return Some(NATIVE_BUSY_NOTICE.to_owned());
            };
            Some(permit)
        } else {
            None
        };
        match self.handler.handle_turn(turn).await {
            Ok(reply) => {
                let reply = self.redaction.redact(&reply);
                (!reply.trim().is_empty()).then_some(reply)
            }
            Err(HermesError::Validation(message)) if message.contains("running turn") => {
                Some(NATIVE_SESSION_BUSY_NOTICE.to_owned())
            }
            Err(error) => {
                tracing::warn!(
                    platform = turn.platform.slug(),
                    error = %self.redact_log(&error.to_string()),
                    "native-loop turn failed"
                );
                Some(NATIVE_FAILURE_NOTICE.to_owned())
            }
        }
    }

    fn redact_log(&self, text: &str) -> String {
        Redactor::redact_text(text, Some(self.redaction.as_ref()))
    }
}

/// A mounted set of native loops, ready to run beside the gateway server.
pub struct NativeLoopSupervisor {
    dispatcher: Arc<NativeDispatcher>,
    irc: Option<IrcLoopConfig>,
    simplex: Option<SimplexLoopConfig>,
    push_loops: Vec<NativePushLoop>,
    ingress: Option<Router>,
    platforms: Vec<NativeLoopPlatform>,
}

impl fmt::Debug for NativeLoopSupervisor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NativeLoopSupervisor")
            .field("platforms", &self.platforms)
            .finish_non_exhaustive()
    }
}

/// Router and platform list the gateway server mounts for a supervisor.
pub(crate) struct NativeLoopMount {
    pub(crate) router: Option<Router>,
    pub(crate) platforms: Vec<NativeLoopPlatform>,
}

struct NativePushLoop {
    adapter: Arc<NativePushAdapter>,
    queue: mpsc::Receiver<NativePushItem>,
}

impl NativeLoopSupervisor {
    /// Prepare the configured loops around `handler` and `senders`.
    pub fn new(
        config: NativeLoopConfig,
        handler: Arc<dyn NativeTurnHandler>,
        senders: NativeSenderPolicy,
    ) -> Self {
        let platforms = config.platforms();
        let NativeLoopConfig {
            irc,
            simplex,
            push,
            redaction,
        } = config;
        let dispatcher = Arc::new(NativeDispatcher {
            handler,
            senders,
            turn_permits: Arc::new(Semaphore::new(MAX_CONCURRENT_NATIVE_TURNS)),
            redaction: Arc::new(redaction),
        });
        let mut endpoints = BTreeMap::new();
        let mut push_loops = Vec::new();
        for (platform, adapter) in push {
            let adapter = Arc::new(adapter);
            let (sender, receiver) = mpsc::channel(NATIVE_INGRESS_QUEUE_CAPACITY);
            endpoints.insert(
                platform.slug(),
                NativePushEndpoint {
                    adapter: Arc::clone(&adapter),
                    queue: sender,
                },
            );
            push_loops.push(NativePushLoop {
                adapter,
                queue: receiver,
            });
        }
        let ingress = (!endpoints.is_empty()).then(|| {
            native_ingress_router(NativeIngressState {
                endpoints: Arc::new(endpoints),
            })
        });
        Self {
            dispatcher,
            irc,
            simplex,
            push_loops,
            ingress,
            platforms,
        }
    }

    /// Mounted platforms in canonical order.
    pub fn platforms(&self) -> &[NativeLoopPlatform] {
        &self.platforms
    }

    /// Whether no loop is mounted.
    pub fn is_empty(&self) -> bool {
        self.platforms.is_empty()
    }

    /// Signed callback routes for the mounted push loops.
    ///
    /// The routes authenticate with each vendor's own signature scheme and
    /// are merged outside the gateway bearer-token layer.
    pub fn ingress_router(&self) -> Option<Router> {
        self.ingress.clone()
    }

    pub(crate) fn gateway_mount(&self) -> NativeLoopMount {
        NativeLoopMount {
            router: self.ingress.clone(),
            platforms: self.platforms.clone(),
        }
    }

    /// Run every mounted loop until `shutdown` becomes true.
    ///
    /// The first loop that fails terminally (for example an IRC server that
    /// rejects SASL credentials) stops the remaining loops and is returned
    /// as a redacted error. Socket loops reconnect with exponential backoff
    /// on transport failures.
    pub async fn run(self, shutdown: watch::Receiver<bool>) -> HermesResult<()> {
        let Self {
            dispatcher,
            irc,
            simplex,
            push_loops,
            platforms,
            ..
        } = self;
        let (stop_sender, stop_receiver) = watch::channel(false);
        let mut loops: JoinSet<(NativeLoopPlatform, HermesResult<()>)> = JoinSet::new();
        if let Some(config) = irc {
            let dispatcher = Arc::clone(&dispatcher);
            let stop = stop_receiver.clone();
            loops.spawn(async move {
                let outcome = run_irc_loop(config, dispatcher, stop).await;
                (NativeLoopPlatform::Irc, outcome)
            });
        }
        if let Some(config) = simplex {
            let dispatcher = Arc::clone(&dispatcher);
            let stop = stop_receiver.clone();
            loops.spawn(async move {
                let outcome = run_simplex_loop(config, dispatcher, stop).await;
                (NativeLoopPlatform::Simplex, outcome)
            });
        }
        for push_loop in push_loops {
            let platform = push_loop.adapter.platform();
            let dispatcher = Arc::clone(&dispatcher);
            let stop = stop_receiver.clone();
            loops.spawn(async move {
                let outcome = run_push_loop(push_loop, dispatcher, stop).await;
                (platform, outcome)
            });
        }
        let labels: Vec<&str> = platforms.iter().map(|platform| platform.slug()).collect();
        tracing::info!(platforms = %labels.join(","), "native platform loops started");
        let failure = supervise_native_loops(&mut loops, shutdown, &dispatcher).await;
        let _ = stop_sender.send(true);
        let drained = tokio::time::timeout(NATIVE_LOOP_STOP_TIMEOUT, async {
            while let Some(joined) = loops.join_next().await {
                if let Ok((platform, Err(error))) = joined {
                    tracing::warn!(
                        platform = platform.slug(),
                        error = %dispatcher.redact_log(&error.to_string()),
                        "native platform loop stopped with an error"
                    );
                }
            }
        })
        .await;
        if drained.is_err() {
            loops.shutdown().await;
        }
        tracing::info!("native platform loops stopped");
        failure.map_or(Ok(()), Err)
    }
}

async fn supervise_native_loops(
    loops: &mut JoinSet<(NativeLoopPlatform, HermesResult<()>)>,
    mut shutdown: watch::Receiver<bool>,
    dispatcher: &NativeDispatcher,
) -> Option<HermesError> {
    let joined = tokio::select! {
        biased;
        () = wait_for_native_shutdown(&mut shutdown) => return None,
        joined = loops.join_next(), if !loops.is_empty() => joined,
    };
    match joined {
        None => None,
        Some(Ok((platform, Ok(())))) => {
            if *shutdown.borrow() {
                return None;
            }
            Some(HermesError::Protocol(format!(
                "native {} loop stopped unexpectedly",
                platform.display_name()
            )))
        }
        Some(Ok((platform, Err(error)))) => Some(HermesError::Protocol(format!(
            "native {} loop failed: {}",
            platform.display_name(),
            dispatcher.redact_log(&error.to_string())
        ))),
        Some(Err(_)) => Some(HermesError::Io(std::io::Error::other(
            "a native platform loop task failed",
        ))),
    }
}

async fn wait_for_native_shutdown(shutdown: &mut watch::Receiver<bool>) {
    loop {
        if *shutdown.borrow_and_update() {
            return;
        }
        if shutdown.changed().await.is_err() {
            return;
        }
    }
}

async fn native_backoff(shutdown: &mut watch::Receiver<bool>, delay: &mut Duration) -> bool {
    let wait = *delay;
    *delay = delay.saturating_mul(2).min(NATIVE_RECONNECT_MAX_DELAY);
    tokio::select! {
        biased;
        () = wait_for_native_shutdown(shutdown) => false,
        () = tokio::time::sleep(wait) => true,
    }
}

fn log_turn_join(platform: NativeLoopPlatform, joined: Result<(), JoinError>) {
    if let Err(error) = joined
        && error.is_panic()
    {
        tracing::warn!(
            platform = platform.slug(),
            "a native-loop turn task panicked"
        );
    }
}

async fn drain_native_turns(turns: &mut JoinSet<()>) {
    let drained = tokio::time::timeout(NATIVE_TURN_DRAIN_TIMEOUT, async {
        while turns.join_next().await.is_some() {}
    })
    .await;
    if drained.is_err() {
        turns.shutdown().await;
    }
}

/// Replace characters that IRC and SimpleX reject in message text.
fn sanitize_reply_text(text: &str) -> String {
    text.chars()
        .filter(|character| *character != '\r')
        .map(|character| {
            if character.is_control() && character != '\n' {
                ' '
            } else {
                character
            }
        })
        .collect()
}

struct NativeSocketReply {
    target: String,
    text: String,
}

/// Turn bookkeeping shared by the socket loops across reconnects.
struct NativeSocketTurns {
    platform: NativeLoopPlatform,
    dispatcher: Arc<NativeDispatcher>,
    reply_sender: mpsc::Sender<NativeSocketReply>,
    reply_receiver: mpsc::Receiver<NativeSocketReply>,
    turns: JoinSet<()>,
    dropped_turns: u64,
    dropped_replies: Arc<AtomicU64>,
}

impl NativeSocketTurns {
    fn new(platform: NativeLoopPlatform, dispatcher: Arc<NativeDispatcher>) -> Self {
        let (reply_sender, reply_receiver) = mpsc::channel(NATIVE_REPLY_QUEUE_CAPACITY);
        Self {
            platform,
            dispatcher,
            reply_sender,
            reply_receiver,
            turns: JoinSet::new(),
            dropped_turns: 0,
            dropped_replies: Arc::new(AtomicU64::new(0)),
        }
    }

    fn spawn(&mut self, turn: NativeInboundTurn) {
        if self.turns.len() >= MAX_NATIVE_INFLIGHT_PER_LOOP {
            self.dropped_turns = self.dropped_turns.saturating_add(1);
            bounded_drop_warning(self.platform, "inbound", self.dropped_turns);
            return;
        }
        let dispatcher = Arc::clone(&self.dispatcher);
        let replies = self.reply_sender.clone();
        let dropped_replies = Arc::clone(&self.dropped_replies);
        let platform = self.platform;
        self.turns.spawn(async move {
            if let Some(text) = dispatcher.dispatch(&turn).await {
                let reply = NativeSocketReply {
                    target: turn.channel_id,
                    text,
                };
                if replies.try_send(reply).is_err() {
                    let dropped = dropped_replies
                        .fetch_add(1, Ordering::Relaxed)
                        .saturating_add(1);
                    bounded_drop_warning(platform, "reply", dropped);
                }
            }
        });
    }

    async fn reset_session(&mut self) {
        self.turns.shutdown().await;
        while self.reply_receiver.try_recv().is_ok() {}
    }

    fn redact_log(&self, text: &str) -> String {
        self.dispatcher.redact_log(text)
    }
}

fn bounded_drop_warning(platform: NativeLoopPlatform, queue: &'static str, dropped: u64) {
    if dropped.is_power_of_two() {
        tracing::warn!(
            platform = platform.slug(),
            queue,
            dropped,
            "native socket loop is saturated; dropping messages"
        );
    }
}

enum NativeSessionEnd {
    Shutdown,
    Disconnected,
}

enum NativeConnectError {
    Retry(HermesError),
    Fatal(HermesError),
}

enum IrcEvent {
    Shutdown,
    Reply(NativeSocketReply),
    Joined(Result<(), JoinError>),
    Frame(HermesResult<IrcMessage>),
}

async fn run_irc_loop(
    config: IrcLoopConfig,
    dispatcher: Arc<NativeDispatcher>,
    mut shutdown: watch::Receiver<bool>,
) -> HermesResult<()> {
    let mut state = NativeSocketTurns::new(NativeLoopPlatform::Irc, dispatcher);
    let mut delay = NATIVE_RECONNECT_INITIAL_DELAY;
    let outcome = loop {
        let connected = tokio::select! {
            biased;
            () = wait_for_native_shutdown(&mut shutdown) => None,
            connected = connect_irc(&config) => Some(connected),
        };
        let Some(connected) = connected else {
            break Ok(());
        };
        match connected {
            Ok(mut client) => {
                delay = NATIVE_RECONNECT_INITIAL_DELAY;
                tracing::info!(platform = "irc", "native IRC loop registered");
                let session =
                    run_irc_session(&mut client, &config, &mut state, &mut shutdown).await;
                state.reset_session().await;
                match session {
                    Ok(NativeSessionEnd::Shutdown) => {
                        let _ = tokio::time::timeout(
                            NATIVE_CLOSE_TIMEOUT,
                            client.send_line(IRC_QUIT_LINE),
                        )
                        .await;
                        break Ok(());
                    }
                    Ok(NativeSessionEnd::Disconnected) => {
                        tracing::warn!(platform = "irc", "IRC connection closed; reconnecting");
                    }
                    Err(error) => tracing::warn!(
                        platform = "irc",
                        error = %state.redact_log(&error.to_string()),
                        "IRC session failed; reconnecting"
                    ),
                }
            }
            Err(NativeConnectError::Fatal(error)) => break Err(error),
            Err(NativeConnectError::Retry(error)) => tracing::warn!(
                platform = "irc",
                error = %state.redact_log(&error.to_string()),
                "IRC connection failed; retrying"
            ),
        }
        if !native_backoff(&mut shutdown, &mut delay).await {
            break Ok(());
        }
    };
    state.turns.shutdown().await;
    outcome
}

async fn connect_irc(config: &IrcLoopConfig) -> Result<IrcNativeClient, NativeConnectError> {
    let plaintext = config.plaintext_loopback;
    let connect = IrcNativeClient::connect(&config.host, config.port, plaintext, plaintext);
    let mut client = match tokio::time::timeout(NATIVE_CONNECT_TIMEOUT, connect).await {
        Ok(Ok(client)) => client,
        Ok(Err(error @ (HermesError::Validation(_) | HermesError::Config(_)))) => {
            return Err(NativeConnectError::Fatal(error));
        }
        Ok(Err(error)) => return Err(NativeConnectError::Retry(error)),
        Err(_) => {
            return Err(NativeConnectError::Retry(HermesError::Timeout(
                "IRC connection timed out".to_owned(),
            )));
        }
    };
    match tokio::time::timeout(NATIVE_CONNECT_TIMEOUT, client.register(&config.irc)).await {
        Ok(Ok(())) => Ok(client),
        Ok(Err(
            error
            @ (HermesError::Security(_) | HermesError::Validation(_) | HermesError::Config(_)),
        )) => Err(NativeConnectError::Fatal(error)),
        Ok(Err(error)) => Err(NativeConnectError::Retry(error)),
        Err(_) => Err(NativeConnectError::Retry(HermesError::Timeout(
            "IRC registration timed out".to_owned(),
        ))),
    }
}

async fn run_irc_session(
    client: &mut IrcNativeClient,
    config: &IrcLoopConfig,
    state: &mut NativeSocketTurns,
    shutdown: &mut watch::Receiver<bool>,
) -> HermesResult<NativeSessionEnd> {
    loop {
        let event = tokio::select! {
            biased;
            () = wait_for_native_shutdown(shutdown) => IrcEvent::Shutdown,
            Some(reply) = state.reply_receiver.recv() => IrcEvent::Reply(reply),
            Some(joined) = state.turns.join_next(), if !state.turns.is_empty() => {
                IrcEvent::Joined(joined)
            }
            frame = client.next_frame() => IrcEvent::Frame(frame),
        };
        match event {
            IrcEvent::Shutdown => return Ok(NativeSessionEnd::Shutdown),
            IrcEvent::Reply(reply) => {
                let text = sanitize_reply_text(&reply.text);
                match client.send_privmsg(&reply.target, &text).await {
                    Ok(()) => {}
                    Err(HermesError::Validation(_)) => tracing::warn!(
                        platform = "irc",
                        "dropping an IRC reply that failed protocol validation"
                    ),
                    Err(error) => return Err(error),
                }
            }
            IrcEvent::Joined(joined) => log_turn_join(state.platform, joined),
            IrcEvent::Frame(Ok(message)) => {
                if message.is_command("PING") {
                    match client.answer_ping(&message).await {
                        Ok(_) | Err(HermesError::Validation(_)) => {}
                        Err(error) => return Err(error),
                    }
                } else if message.is_command("ERROR") {
                    return Ok(NativeSessionEnd::Disconnected);
                } else if let Some(turn) = irc_inbound_turn(&message, config.nick()) {
                    state.spawn(turn);
                }
            }
            IrcEvent::Frame(Err(HermesError::Timeout(_) | HermesError::Validation(_))) => {}
            IrcEvent::Frame(Err(HermesError::Protocol(_))) => {
                return Ok(NativeSessionEnd::Disconnected);
            }
            IrcEvent::Frame(Err(error)) => return Err(error),
        }
    }
}

/// Convert a `PRIVMSG` addressed to the bot's channel or nickname.
fn irc_inbound_turn(message: &IrcMessage, own_nick: &str) -> Option<NativeInboundTurn> {
    if !message.is_command("PRIVMSG") || message.params.len() < 2 {
        return None;
    }
    let prefix = message.prefix.as_deref()?;
    let sender = prefix.split_once('!').map_or(prefix, |(nick, _)| nick);
    let sender = validate_nick(sender).ok()?;
    if sender.eq_ignore_ascii_case(own_nick) {
        return None;
    }
    let target = validate_irc_target(message.params.first()?).ok()?;
    let text = message.params.get(1)?.trim();
    if text.is_empty() {
        return None;
    }
    let channel = if target.starts_with('#') || target.starts_with('&') {
        target
    } else {
        sender
    };
    Some(NativeInboundTurn::new(
        NativeLoopPlatform::Irc,
        channel,
        sender,
        text,
    ))
}

enum SimplexEvent {
    Shutdown,
    Reply(NativeSocketReply),
    Joined(Result<(), JoinError>),
    Frame(Message),
    Closed,
    Failed,
}

async fn run_simplex_loop(
    config: SimplexLoopConfig,
    dispatcher: Arc<NativeDispatcher>,
    mut shutdown: watch::Receiver<bool>,
) -> HermesResult<()> {
    let mut state = NativeSocketTurns::new(NativeLoopPlatform::Simplex, dispatcher);
    let corr_ids = AtomicU64::new(0);
    let mut delay = NATIVE_RECONNECT_INITIAL_DELAY;
    loop {
        let connected = tokio::select! {
            biased;
            () = wait_for_native_shutdown(&mut shutdown) => None,
            connected = connect_simplex(&config) => Some(connected),
        };
        let Some(connected) = connected else {
            break;
        };
        match connected {
            Ok(mut socket) => {
                delay = NATIVE_RECONNECT_INITIAL_DELAY;
                tracing::info!(platform = "simplex", "native SimpleX loop connected");
                let session =
                    run_simplex_session(&mut socket, &config, &mut state, &corr_ids, &mut shutdown)
                        .await;
                state.reset_session().await;
                match session {
                    Ok(NativeSessionEnd::Shutdown) => {
                        let _ =
                            tokio::time::timeout(NATIVE_CLOSE_TIMEOUT, socket.close(None)).await;
                        break;
                    }
                    Ok(NativeSessionEnd::Disconnected) => tracing::warn!(
                        platform = "simplex",
                        "SimpleX connection closed; reconnecting"
                    ),
                    Err(error) => tracing::warn!(
                        platform = "simplex",
                        error = %state.redact_log(&error.to_string()),
                        "SimpleX session failed; reconnecting"
                    ),
                }
            }
            Err(error) => tracing::warn!(
                platform = "simplex",
                error = %state.redact_log(&error.to_string()),
                "SimpleX connection failed; retrying"
            ),
        }
        if !native_backoff(&mut shutdown, &mut delay).await {
            break;
        }
    }
    state.turns.shutdown().await;
    Ok(())
}

async fn connect_simplex(
    config: &SimplexLoopConfig,
) -> HermesResult<
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>,
> {
    let connect = async {
        let stream = tokio::net::TcpStream::connect(config.address).await?;
        let socket_config = WebSocketConfig::default()
            .max_message_size(Some(SIMPLEX_MAX_RPC_FRAME_BYTES))
            .max_frame_size(Some(SIMPLEX_MAX_RPC_FRAME_BYTES));
        let (socket, _) = client_async_tls_with_config(
            config.url.as_str(),
            stream,
            Some(socket_config),
            Some(Connector::Plain),
        )
        .await
        .map_err(|_| HermesError::Protocol("SimpleX WebSocket handshake failed".to_owned()))?;
        Ok::<_, HermesError>(socket)
    };
    tokio::time::timeout(NATIVE_CONNECT_TIMEOUT, connect)
        .await
        .map_err(|_| HermesError::Timeout("SimpleX connection timed out".to_owned()))?
}

async fn run_simplex_session<S>(
    socket: &mut S,
    config: &SimplexLoopConfig,
    state: &mut NativeSocketTurns,
    corr_ids: &AtomicU64,
    shutdown: &mut watch::Receiver<bool>,
) -> HermesResult<NativeSessionEnd>
where
    S: Stream<Item = Result<Message, tokio_tungstenite::tungstenite::Error>>
        + Sink<Message, Error = tokio_tungstenite::tungstenite::Error>
        + Unpin,
{
    loop {
        let event = tokio::select! {
            biased;
            () = wait_for_native_shutdown(shutdown) => SimplexEvent::Shutdown,
            Some(reply) = state.reply_receiver.recv() => SimplexEvent::Reply(reply),
            Some(joined) = state.turns.join_next(), if !state.turns.is_empty() => {
                SimplexEvent::Joined(joined)
            }
            frame = socket.next() => match frame {
                Some(Ok(Message::Close(_))) | None => SimplexEvent::Closed,
                Some(Ok(message)) => SimplexEvent::Frame(message),
                Some(Err(_)) => SimplexEvent::Failed,
            },
        };
        match event {
            SimplexEvent::Shutdown => return Ok(NativeSessionEnd::Shutdown),
            SimplexEvent::Reply(reply) => {
                for line in simplex_reply_messages(&reply.text) {
                    let corr_id = format!("hermes-{}", corr_ids.fetch_add(1, Ordering::Relaxed));
                    if let Ok(command) = build_simplex_jsonrpc_send(&corr_id, &reply.target, &line)
                    {
                        socket
                            .send(Message::text(command.to_string()))
                            .await
                            .map_err(|_| simplex_transport_error())?;
                    } else {
                        tracing::warn!(
                            platform = "simplex",
                            "dropping a SimpleX reply line that failed command validation"
                        );
                    }
                }
            }
            SimplexEvent::Joined(joined) => log_turn_join(state.platform, joined),
            SimplexEvent::Frame(Message::Text(text)) => {
                if let Ok(messages) = config.adapter.parse_jsonrpc_frame(text.as_str().as_bytes()) {
                    for message in messages {
                        state.spawn(NativeInboundTurn::from_inbound(
                            NativeLoopPlatform::Simplex,
                            message,
                        ));
                    }
                } else {
                    tracing::debug!(
                        platform = "simplex",
                        "ignoring a SimpleX frame that is not an inbound chat item"
                    );
                }
            }
            SimplexEvent::Frame(Message::Ping(payload)) => socket
                .send(Message::Pong(payload))
                .await
                .map_err(|_| simplex_transport_error())?,
            SimplexEvent::Frame(_) => {}
            SimplexEvent::Closed => return Ok(NativeSessionEnd::Disconnected),
            SimplexEvent::Failed => return Err(simplex_transport_error()),
        }
    }
}

fn simplex_transport_error() -> HermesError {
    HermesError::Protocol("SimpleX WebSocket transport failed".to_owned())
}

/// Split a reply into single-line SimpleX messages that cannot be read as
/// CLI commands.
fn simplex_reply_messages(text: &str) -> Vec<String> {
    let mut messages = Vec::new();
    for line in sanitize_reply_text(text).lines() {
        let mut remaining: Vec<char> = line.trim().chars().collect();
        while !remaining.is_empty() {
            let take = remaining.len().min(SIMPLEX_MAX_MESSAGE_CHARS - 2);
            let chunk: String = remaining.drain(..take).collect();
            let chunk = chunk.trim();
            if chunk.is_empty() {
                continue;
            }
            if messages.len() == MAX_SIMPLEX_REPLY_MESSAGES {
                return messages;
            }
            if chunk.starts_with('/') || chunk.starts_with('\\') {
                messages.push(format!("> {chunk}"));
            } else {
                messages.push(chunk.to_owned());
            }
        }
    }
    messages
}

#[derive(Clone)]
enum NativeReplyTarget {
    Text(String),
    Email(Box<EmailRfc5322Message>),
}

struct NativePushItem {
    turn: NativeInboundTurn,
    reply: NativeReplyTarget,
}

enum NativeIngress {
    Challenge(String),
    Items(Vec<NativePushItem>),
}

struct NativeRejection {
    status: StatusCode,
    message: &'static str,
}

impl NativeRejection {
    const fn new(status: StatusCode, message: &'static str) -> Self {
        Self { status, message }
    }

    fn from_error(error: &HermesError) -> Self {
        if matches!(error, HermesError::Security(_)) {
            Self::unauthorized()
        } else {
            Self::new(
                StatusCode::BAD_REQUEST,
                "Native webhook payload was rejected",
            )
        }
    }

    const fn unauthorized() -> Self {
        Self::new(
            StatusCode::UNAUTHORIZED,
            "Native webhook authentication failed",
        )
    }

    const fn malformed_json() -> Self {
        Self::new(StatusCode::BAD_REQUEST, "Native webhook body must be JSON")
    }
}

fn header_text<'a>(headers: &'a HeaderMap, name: &str) -> &'a str {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
}

fn bearer_token(headers: &HeaderMap) -> Option<&str> {
    let raw = headers.get(header::AUTHORIZATION)?.to_str().ok()?;
    let (scheme, token) = raw.trim().split_once(' ')?;
    scheme
        .eq_ignore_ascii_case("bearer")
        .then_some(token.trim())
        .filter(|token| !token.is_empty())
}

fn parse_json_body(body: &[u8]) -> Result<Value, NativeRejection> {
    serde_json::from_slice(body).map_err(|_| NativeRejection::malformed_json())
}

fn text_items(platform: NativeLoopPlatform, messages: Vec<InboundMessage>) -> Vec<NativePushItem> {
    messages
        .into_iter()
        .map(|message| {
            let turn = NativeInboundTurn::from_inbound(platform, message);
            let target = if platform == NativeLoopPlatform::Wecom {
                format!("touser:{}", turn.sender_id)
            } else {
                turn.channel_id.clone()
            };
            NativePushItem {
                turn,
                reply: NativeReplyTarget::Text(target),
            }
        })
        .collect()
}

fn email_item(message: EmailRfc5322Message) -> NativePushItem {
    let turn = NativeInboundTurn::new(
        NativeLoopPlatform::Email,
        message.from.clone(),
        message.from.clone(),
        message.text.clone(),
    );
    NativePushItem {
        turn,
        reply: NativeReplyTarget::Email(Box::new(message)),
    }
}

fn email_message_from_inbound(inbound: EmailInbound) -> EmailRfc5322Message {
    EmailRfc5322Message {
        from: inbound.from,
        to: inbound.to,
        subject: inbound.subject,
        text: inbound.text,
        message_id: inbound.message_id,
        in_reply_to: inbound.in_reply_to,
        references: Vec::new(),
    }
}

impl NativePushAdapter {
    /// Verify one vendor callback and extract the messages it carries.
    fn accept(
        &self,
        headers: &HeaderMap,
        query: &HashMap<String, String>,
        body: &[u8],
    ) -> Result<NativeIngress, NativeRejection> {
        let platform = self.platform();
        let messages = match self {
            Self::DingTalk(adapter) => {
                let payload = parse_json_body(body)?;
                adapter.verify_and_parse_webhook(
                    &payload,
                    header_text(headers, "timestamp"),
                    header_text(headers, "sign"),
                )
            }
            Self::Feishu(adapter) => {
                let payload = parse_json_body(body)?;
                match adapter.handle_url_verification(&payload) {
                    Ok(Some(challenge)) => return Ok(NativeIngress::Challenge(challenge)),
                    Ok(None) => {}
                    Err(error) => return Err(NativeRejection::from_error(&error)),
                }
                adapter.verify_and_parse_webhook(
                    body,
                    header_text(headers, "x-lark-request-timestamp"),
                    header_text(headers, "x-lark-request-nonce"),
                    header_text(headers, "x-lark-signature"),
                )
            }
            Self::Wecom(wecom) => {
                let text =
                    std::str::from_utf8(body).map_err(|_| NativeRejection::malformed_json())?;
                let field = |name: &str| query.get(name).map_or("", String::as_str);
                let (timestamp, nonce, signature) =
                    (field("timestamp"), field("nonce"), field("msg_signature"));
                if !wecom
                    .adapter
                    .verify_webhook_signature(timestamp, nonce, text, signature)
                    || !wecom.first_use(timestamp, nonce, signature)
                {
                    return Err(NativeRejection::unauthorized());
                }
                wecom.adapter.parse_inbound_events(&parse_json_body(body)?)
            }
            Self::Sms(adapter) => adapter
                .parse_verified_webhook_form(body, header_text(headers, SMS_SIGNATURE_HEADER)),
            Self::Email(adapter) => return Self::accept_email(adapter, headers, body),
        };
        let messages = messages.map_err(|error| NativeRejection::from_error(&error))?;
        Ok(NativeIngress::Items(text_items(platform, messages)))
    }

    fn accept_email(
        adapter: &EmailAdapter,
        headers: &HeaderMap,
        body: &[u8],
    ) -> Result<NativeIngress, NativeRejection> {
        let authorized =
            bearer_token(headers).is_some_and(|token| adapter.verify_webhook_secret(token));
        if !authorized {
            return Err(NativeRejection::unauthorized());
        }
        let content_type = header_text(headers, header::CONTENT_TYPE.as_str()).to_ascii_lowercase();
        let messages = if content_type.starts_with("message/rfc822") {
            let message = adapter
                .parse_inbound_rfc5322_with_trust(body, true)
                .map_err(|error| NativeRejection::from_error(&error))?;
            vec![message]
        } else {
            adapter
                .parse_webhook_payload(&parse_json_body(body)?)
                .map_err(|error| NativeRejection::from_error(&error))?
                .into_iter()
                .map(email_message_from_inbound)
                .collect()
        };
        Ok(NativeIngress::Items(
            messages.into_iter().map(email_item).collect(),
        ))
    }

    /// Send `text` back to the conversation that produced a turn.
    async fn deliver(&self, target: &NativeReplyTarget, text: &str) -> HermesResult<()> {
        match (self, target) {
            (Self::DingTalk(adapter), NativeReplyTarget::Text(target)) => {
                adapter.send_message(target, text).await
            }
            (Self::Feishu(adapter), NativeReplyTarget::Text(target)) => {
                adapter.send_message(target, text).await
            }
            (Self::Wecom(wecom), NativeReplyTarget::Text(target)) => {
                wecom.adapter.send_message(target, text).await
            }
            (Self::Sms(adapter), NativeReplyTarget::Text(target)) => {
                adapter.send_message(target, text).await
            }
            (Self::Email(adapter), NativeReplyTarget::Email(message)) => {
                if message.message_id.is_some() {
                    adapter.send_thread_reply(message, text).await
                } else {
                    let subject = message.reply_subject();
                    adapter
                        .send_email(&message.from, text, subject.as_deref(), None)
                        .await
                }
            }
            _ => Err(HermesError::Validation(
                "native-loop reply target does not match its platform".to_owned(),
            )),
        }
    }
}

struct NativePushEndpoint {
    adapter: Arc<NativePushAdapter>,
    queue: mpsc::Sender<NativePushItem>,
}

#[derive(Clone)]
struct NativeIngressState {
    endpoints: Arc<BTreeMap<&'static str, NativePushEndpoint>>,
}

fn native_ingress_router(state: NativeIngressState) -> Router {
    Router::new()
        .route("/native/webhooks/{platform}", post(native_webhook))
        .layer(DefaultBodyLimit::max(MAX_NATIVE_WEBHOOK_BODY_BYTES))
        .layer(SetResponseHeaderLayer::overriding(
            header::X_CONTENT_TYPE_OPTIONS,
            HeaderValue::from_static("nosniff"),
        ))
        .with_state(state)
}

fn native_error(status: StatusCode, message: &'static str) -> Response {
    (status, Json(json!({ "error": message }))).into_response()
}

async fn native_webhook(
    State(state): State<NativeIngressState>,
    Path(platform): Path<String>,
    Query(query): Query<HashMap<String, String>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let Some(endpoint) = state.endpoints.get(platform.as_str()) else {
        return native_error(StatusCode::NOT_FOUND, "Native platform loop is not mounted");
    };
    let items = match endpoint.adapter.accept(&headers, &query, &body) {
        Ok(NativeIngress::Challenge(challenge)) => {
            return (StatusCode::OK, Json(json!({ "challenge": challenge }))).into_response();
        }
        Ok(NativeIngress::Items(items)) => items,
        Err(rejection) => return native_error(rejection.status, rejection.message),
    };
    let accepted = items.len();
    if accepted > NATIVE_INGRESS_QUEUE_CAPACITY {
        return native_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Native platform webhook batch exceeds the intake limit",
        );
    }
    if accepted > 0 {
        match endpoint.queue.try_reserve_many(accepted) {
            Ok(permits) => {
                for (permit, item) in permits.zip(items) {
                    permit.send(item);
                }
            }
            Err(mpsc::error::TrySendError::Full(())) => {
                return native_error(
                    StatusCode::TOO_MANY_REQUESTS,
                    "Native platform loop is busy",
                );
            }
            Err(mpsc::error::TrySendError::Closed(())) => {
                return native_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Native platform loop is not running",
                );
            }
        }
    }
    if endpoint.adapter.platform() == NativeLoopPlatform::Sms {
        return (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "application/xml")],
            "<Response></Response>",
        )
            .into_response();
    }
    (StatusCode::OK, Json(json!({ "accepted": accepted }))).into_response()
}

enum PushEvent {
    Shutdown,
    Joined(Result<(), JoinError>),
    Item(Box<NativePushItem>),
    Closed,
}

async fn run_push_loop(
    mut push_loop: NativePushLoop,
    dispatcher: Arc<NativeDispatcher>,
    mut shutdown: watch::Receiver<bool>,
) -> HermesResult<()> {
    let platform = push_loop.adapter.platform();
    let mut turns = JoinSet::new();
    tracing::info!(
        platform = platform.slug(),
        "native push loop accepting callbacks"
    );
    let outcome = loop {
        let event = tokio::select! {
            biased;
            () = wait_for_native_shutdown(&mut shutdown) => PushEvent::Shutdown,
            Some(joined) = turns.join_next(), if !turns.is_empty() => PushEvent::Joined(joined),
            item = push_loop.queue.recv(), if turns.len() < MAX_NATIVE_INFLIGHT_PER_LOOP => {
                item.map_or(PushEvent::Closed, |item| PushEvent::Item(Box::new(item)))
            }
        };
        match event {
            PushEvent::Shutdown => break Ok(()),
            PushEvent::Joined(joined) => log_turn_join(platform, joined),
            PushEvent::Closed => {
                break Err(HermesError::Protocol(
                    "native callback ingress closed".to_owned(),
                ));
            }
            PushEvent::Item(item) => {
                let adapter = Arc::clone(&push_loop.adapter);
                let dispatcher = Arc::clone(&dispatcher);
                turns.spawn(async move {
                    let Some(reply) = dispatcher.dispatch(&item.turn).await else {
                        return;
                    };
                    if let Err(error) = adapter.deliver(&item.reply, &reply).await {
                        tracing::warn!(
                            platform = platform.slug(),
                            error = %dispatcher.redact_log(&error.to_string()),
                            "native-loop reply delivery failed"
                        );
                    }
                });
            }
        }
    };
    push_loop.queue.close();
    drain_native_turns(&mut turns).await;
    outcome
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn native_loop_keys_match_the_registry_mount_keys() {
        for platform in NativeLoopPlatform::ALL {
            let Some(descriptor) = hermes_platforms::PlatformRegistry::find(platform.slug()) else {
                panic!("{platform} must be registered");
            };
            assert_eq!(
                descriptor.tier,
                hermes_platforms::PlatformTransportTier::NativeGatewayLoop,
                "{platform}"
            );
            assert_eq!(
                descriptor.outbound_config_keys,
                platform.required_keys(),
                "{platform}"
            );
            assert_eq!(
                NativeLoopPlatform::from_slug(platform.slug()),
                Some(platform)
            );
            for key in platform.activation_keys() {
                assert!(
                    platform.required_keys().contains(key)
                        || platform.optional_keys().contains(key),
                    "{platform}: {key}"
                );
            }
            for key in platform.secret_keys() {
                assert!(
                    platform.required_keys().contains(key)
                        || platform.optional_keys().contains(key),
                    "{platform}: {key}"
                );
            }
            assert_eq!(platform.ingress_path().is_none(), platform.is_socket_loop());
        }
        assert_eq!(
            hermes_platforms::PlatformRegistry::by_tier(
                hermes_platforms::PlatformTransportTier::NativeGatewayLoop
            )
            .len(),
            NativeLoopPlatform::ALL.len()
        );
    }

    #[test]
    fn irc_privmsg_maps_channels_and_direct_messages() {
        let channel = hermes_platforms::irc::parse_irc_frame(
            b":alice!a@example.invalid PRIVMSG #hermes :hello there",
        )
        .unwrap();
        let turn = irc_inbound_turn(&channel, "hermesbot").unwrap();
        assert_eq!(turn.channel_id, "#hermes");
        assert_eq!(turn.sender_id, "alice");
        assert_eq!(turn.chat_type, "group");
        assert_eq!(turn.text, "hello there");

        let direct = hermes_platforms::irc::parse_irc_frame(
            b":alice!a@example.invalid PRIVMSG hermesbot :psst",
        )
        .unwrap();
        let turn = irc_inbound_turn(&direct, "hermesbot").unwrap();
        assert_eq!(turn.channel_id, "alice");
        assert_eq!(turn.chat_type, "dm");

        let own = hermes_platforms::irc::parse_irc_frame(
            b":HermesBot!h@example.invalid PRIVMSG #hermes :echo",
        )
        .unwrap();
        assert!(irc_inbound_turn(&own, "hermesbot").is_none());
        let notice =
            hermes_platforms::irc::parse_irc_frame(b":alice!a@example.invalid NOTICE #hermes :hi")
                .unwrap();
        assert!(irc_inbound_turn(&notice, "hermesbot").is_none());
    }

    #[test]
    fn simplex_replies_are_single_line_and_never_commands() {
        let messages = simplex_reply_messages("first line\r\n/connect evil\n\n\\cmd\tx\nlast");
        assert_eq!(
            messages,
            ["first line", "> /connect evil", "> \\cmd x", "last"]
        );
        let long = "a".repeat(SIMPLEX_MAX_MESSAGE_CHARS * 2);
        let chunks = simplex_reply_messages(&long);
        assert_eq!(chunks.len(), 3);
        assert!(
            chunks
                .iter()
                .all(|chunk| chunk.chars().count() < SIMPLEX_MAX_MESSAGE_CHARS)
        );
    }

    #[test]
    fn simplex_urls_must_be_explicit_loopback_websockets() {
        assert!(SimplexLoopConfig::new("ws://127.0.0.1:5225").is_ok());
        assert!(SimplexLoopConfig::new("ws://[::1]:5225/api").is_ok());
        for rejected in [
            "wss://127.0.0.1:5225",
            "ws://localhost:5225",
            "ws://10.0.0.5:5225",
            "ws://127.0.0.1",
            "ws://user:pass@127.0.0.1:5225",
            "not a url",
        ] {
            assert!(SimplexLoopConfig::new(rejected).is_err(), "{rejected}");
        }
    }

    #[test]
    fn irc_hosts_use_plaintext_only_for_literal_loopback() {
        let irc = || {
            IrcConfig::new(
                IRC_PLACEHOLDER_RELAY_URL,
                "hermesbot",
                "#hermes",
                adapter_internal_secret(),
            )
            .unwrap()
        };
        assert!(
            IrcLoopConfig::new(irc(), "127.0.0.1", 6667)
                .unwrap()
                .plaintext_loopback
        );
        assert!(
            IrcLoopConfig::new(irc(), "[::1]", 6667)
                .unwrap()
                .plaintext_loopback
        );
        assert!(
            !IrcLoopConfig::new(irc(), "127.0.0.2", 6697)
                .unwrap()
                .plaintext_loopback
        );
        assert!(
            !IrcLoopConfig::new(irc(), "irc.example.org", 6697)
                .unwrap()
                .plaintext_loopback
        );
        assert!(IrcLoopConfig::new(irc(), "irc.example.org", 0).is_err());
        assert!(IrcLoopConfig::new(irc(), "bad host", 6697).is_err());
    }

    #[test]
    fn chat_types_isolate_shared_conversations() {
        assert_eq!(NativeLoopPlatform::Irc.chat_type("#hermes"), "group");
        assert_eq!(NativeLoopPlatform::Irc.chat_type("alice"), "dm");
        assert_eq!(NativeLoopPlatform::Simplex.chat_type("#5"), "group");
        assert_eq!(NativeLoopPlatform::Simplex.chat_type("@7"), "dm");
        assert_eq!(NativeLoopPlatform::DingTalk.chat_type("cid-1"), "group");
        assert_eq!(NativeLoopPlatform::Sms.chat_type("+15550001111"), "dm");
        let group = NativeInboundTurn::new(NativeLoopPlatform::Irc, "#hermes", "alice", "hi");
        let direct = NativeInboundTurn::new(NativeLoopPlatform::Irc, "alice", "alice", "hi");
        assert_ne!(group.session_id, direct.session_id);
    }

    struct PausedTurnHandler {
        started: mpsc::UnboundedSender<()>,
        release: watch::Receiver<bool>,
    }

    #[async_trait::async_trait]
    impl NativeTurnHandler for PausedTurnHandler {
        async fn handle_turn(&self, _turn: &NativeInboundTurn) -> HermesResult<String> {
            self.started.send(()).unwrap();
            let mut release = self.release.clone();
            while !*release.borrow_and_update() {
                if release.changed().await.is_err() {
                    break;
                }
            }
            Ok("handled".to_owned())
        }
    }

    #[tokio::test]
    async fn socket_turn_cap_and_full_reply_queue_never_wait() {
        let (started, mut started_rx) = mpsc::unbounded_channel();
        let (release_tx, release_rx) = watch::channel(false);
        let handler: Arc<dyn NativeTurnHandler> = Arc::new(PausedTurnHandler {
            started,
            release: release_rx,
        });
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"socket-turn-cap").unwrap()));
        let dispatcher = Arc::new(NativeDispatcher {
            handler,
            senders: NativeSenderPolicy::new(pairing, vec!["irc:alice".to_owned()]),
            turn_permits: Arc::new(Semaphore::new(MAX_NATIVE_INFLIGHT_PER_LOOP)),
            redaction: Arc::new(SecretScope::in_memory()),
        });
        let mut state = NativeSocketTurns::new(NativeLoopPlatform::Irc, dispatcher);
        for _ in 0..NATIVE_REPLY_QUEUE_CAPACITY {
            state
                .reply_sender
                .try_send(NativeSocketReply {
                    target: "#hermes".to_owned(),
                    text: "queued".to_owned(),
                })
                .unwrap();
        }
        for index in 0..MAX_NATIVE_INFLIGHT_PER_LOOP {
            state.spawn(NativeInboundTurn::new(
                NativeLoopPlatform::Irc,
                "#hermes",
                "alice",
                format!("turn-{index}"),
            ));
            tokio::time::timeout(Duration::from_secs(2), started_rx.recv())
                .await
                .unwrap()
                .unwrap();
        }
        state.spawn(NativeInboundTurn::new(
            NativeLoopPlatform::Irc,
            "#hermes",
            "alice",
            "overflow",
        ));
        assert_eq!(state.turns.len(), MAX_NATIVE_INFLIGHT_PER_LOOP);
        assert!(started_rx.try_recv().is_err());

        release_tx.send(true).unwrap();
        while let Some(joined) =
            tokio::time::timeout(Duration::from_secs(2), state.turns.join_next())
                .await
                .unwrap()
        {
            joined.unwrap();
        }
        assert!(started_rx.try_recv().is_err());
        for _ in 0..NATIVE_REPLY_QUEUE_CAPACITY {
            assert_eq!(state.reply_receiver.try_recv().unwrap().text, "queued");
        }
        assert!(state.reply_receiver.try_recv().is_err());
    }

    #[test]
    fn explicit_configs_register_credentials_for_redaction() {
        let access = "native-dingtalk-access-sentinel";
        let signing = "SECnative-dingtalk-signing-sentinel";
        let dingtalk = NativeLoopConfig::new()
            .with_dingtalk(DingTalkConfig::new(access, signing).unwrap())
            .unwrap();
        let redacted = dingtalk.redaction.redact(&format!("{access} {signing}"));
        assert!(!redacted.contains(access), "{redacted}");
        assert!(!redacted.contains(signing), "{redacted}");

        let server = "native-irc-server-sentinel";
        let sasl = "native-irc-sasl-sentinel";
        let irc = IrcConfig::new(
            IRC_PLACEHOLDER_RELAY_URL,
            "hermes",
            "#hermes",
            "native-irc-relay-sentinel",
        )
        .unwrap()
        .with_server_password(server)
        .unwrap()
        .with_sasl_password(sasl)
        .unwrap();
        let config = NativeLoopConfig::new().with_irc(
            IrcLoopConfig::new(irc, "irc.example.invalid", DEFAULT_IRC_TLS_PORT).unwrap(),
        );
        let redacted = config.redaction.redact(&format!("{server} {sasl}"));
        assert!(!redacted.contains(server), "{redacted}");
        assert!(!redacted.contains(sasl), "{redacted}");
    }

    #[tokio::test]
    async fn oversized_callback_batches_are_rejected_as_payload_too_large() {
        let webhook_secret = "native-email-webhook-sentinel";
        let config = EmailConfig::new(
            "owner@example.org",
            "native-email-key-sentinel",
            webhook_secret,
        )
        .unwrap();
        let adapter = EmailAdapter::new(config, adapter_internal_secret()).unwrap();
        let adapter = Arc::new(NativePushAdapter::Email(Box::new(adapter)));
        let (queue, _receiver) = mpsc::channel(NATIVE_INGRESS_QUEUE_CAPACITY);
        let mut endpoints = BTreeMap::new();
        endpoints.insert("email", NativePushEndpoint { adapter, queue });
        let messages: Vec<Value> = (0..=NATIVE_INGRESS_QUEUE_CAPACITY)
            .map(|index| {
                json!({
                    "from": "sender@example.org",
                    "to": "owner@example.org",
                    "text": format!("message-{index}"),
                    "message_id": format!("<batch-{index}@example.org>")
                })
            })
            .collect();
        let body = Bytes::from(serde_json::to_vec(&json!({ "messages": messages })).unwrap());
        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_str(&format!("Bearer {webhook_secret}")).unwrap(),
        );
        let response = native_webhook(
            State(NativeIngressState {
                endpoints: Arc::new(endpoints),
            }),
            Path("email".to_owned()),
            Query(HashMap::new()),
            headers,
            body,
        )
        .await;
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }
}
