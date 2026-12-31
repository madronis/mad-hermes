//! Supervised native platform loops mounted inside the gateway.
//!
//! Fifteen platforms run a native loop next to their relay webhook route:
//!
//! - IRC keeps a registered TLS client connection (plaintext only to a literal
//!   loopback bouncer) and answers `PRIVMSG` traffic on the same socket.
//! - SimpleX keeps a WebSocket connection to a loopback SimpleX CLI and
//!   answers `newChatItem` events with `/s` send commands.
//! - Signal polls bounded signal-cli SSE batches and resumes their event cursor.
//! - Email can poll IMAP4rev1 unseen mail and deliver threaded SMTP replies.
//! - DingTalk, Feishu, WeCom, SMS (Twilio), Email, Google Chat, LINE,
//!   BlueBubbles, ntfy, Weixin, QQ, and Home Assistant accept signed or
//!   authenticated vendor callbacks on `POST /native/webhooks/{platform}`
//!   and reply through the vendor REST API.
//!
//! Every loop is mounted only when its configuration keys are present. A
//! partially configured or invalid loop fails gateway startup closed with an
//! error that names the missing keys but never their values. LINE, BlueBubbles,
//! ntfy, Home Assistant, Google Chat, Weixin, and QQ keep their outbound-only
//! transports available when their complete outbound credentials are present
//! without native ingress. Inbound messages are gated by the gateway pairing
//! registry and `allow_from`, run through the shared turn controls, and every
//! loop stops when the gateway shutdown signal flips.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::path::{Path as StdPath, PathBuf};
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
use base64::Engine as _;
use futures_util::{Sink, SinkExt, Stream, StreamExt};
use hermes_core::{
    ApprovalAudience, ApprovalChoice, HermesError, HermesResult, SecretScope, SessionId,
};
use hermes_platforms::adapter::OutboundMessage;
use hermes_platforms::email::{
    EmailRfc5322Message, ImapClient, ImapConfig, SmtpClient, SmtpConfig, SmtpMessage,
};
use hermes_platforms::feishu::FeishuReservedWebhook;
use hermes_platforms::google_chat::GoogleChatServiceAccountConfig;
use hermes_platforms::irc::{IrcNativeClient, validate_irc_target, validate_nick};
use hermes_platforms::simplex::{
    SIMPLEX_MAX_MESSAGE_CHARS, SIMPLEX_MAX_RPC_FRAME_BYTES, build_simplex_jsonrpc_send,
};
use hermes_platforms::sms::{SMS_SIGNATURE_HEADER, SmsInbound};
use hermes_platforms::{
    BlueBubblesAdapter, BlueBubblesConfig, DeliveryLedger, DingTalkAdapter, DingTalkConfig,
    EmailAdapter, EmailConfig, EmailInbound, FeishuAdapter, FeishuCallbackReplay, FeishuConfig,
    GoogleChatAdapter, GoogleChatConfig, HomeAssistantAdapter, HomeAssistantConfig, InboundMessage,
    IrcConfig, IrcMessage, LineAdapter, LineConfig, NtfyAdapter, NtfyConfig, PlatformAdapter,
    QqAdapter, QqCallbackReplay, QqConfig, SignalAdapter, SignalConfig, SimpleXAdapter,
    SimpleXConfig, SmsAdapter, SmsConfig, WecomAdapter, WecomConfig, WeixinAdapter,
    WeixinCallbackReplay, WeixinConfig,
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
const SIGNAL_POLL_MAX_EVENTS: usize = 32;
const SIGNAL_POLL_TIMEOUT: Duration = Duration::from_secs(25);
const MAILBOX_POLL_INTERVAL: Duration = Duration::from_secs(1);
const NATIVE_POLL_IDLE_DELAY: Duration = Duration::from_millis(100);
// Twice the WeCom signature freshness window plus one second, so a tuple
// cannot be replayed while its timestamp still verifies, including the
// inclusive 600-second boundary.
const WECOM_REPLAY_TTL: Duration = Duration::from_secs(601);
const NATIVE_SIGNED_REPLAY_CAPACITY: usize = 4_096;
const NATIVE_EVENT_REPLAY_TTL: Duration = Duration::from_secs(601);
const NATIVE_EVENT_REPLAY_CAPACITY: usize = 4_096;
const NATIVE_REPLAY_LEDGER_FILENAME: &str = "native-replay-ledger.json";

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

/// One of the fifteen platforms served by a native gateway loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NativeLoopPlatform {
    /// Signal SSE deliveries with signal-cli REST replies.
    Signal,
    /// DingTalk robot callbacks with REST replies.
    DingTalk,
    /// Feishu / Lark event callbacks with REST replies.
    Feishu,
    /// WeCom application callbacks with REST replies.
    Wecom,
    /// Twilio SMS callbacks with REST replies.
    Sms,
    /// Email gateway and IMAP deliveries with threaded REST or SMTP replies.
    Email,
    /// Registered IRC client connection.
    Irc,
    /// Loopback SimpleX CLI WebSocket connection.
    Simplex,
    /// Google Chat bearer-authenticated callbacks with REST replies.
    GoogleChat,
    /// LINE Messaging API webhooks with push replies.
    Line,
    /// BlueBubbles message webhooks with REST replies.
    BlueBubbles,
    /// ntfy message callbacks with topic publishes.
    Ntfy,
    /// Weixin Official Account XML callbacks with custom-service replies.
    Weixin,
    /// QQ Bot Ed25519-signed callbacks with v2 REST replies.
    Qq,
    /// Home Assistant webhook events with notify service replies.
    HomeAssistant,
}

impl NativeLoopPlatform {
    /// Every native loop platform in canonical registry order.
    pub const ALL: [Self; 15] = [
        Self::Signal,
        Self::DingTalk,
        Self::Feishu,
        Self::Wecom,
        Self::Sms,
        Self::Email,
        Self::Irc,
        Self::Simplex,
        Self::GoogleChat,
        Self::Line,
        Self::BlueBubbles,
        Self::Ntfy,
        Self::Weixin,
        Self::Qq,
        Self::HomeAssistant,
    ];

    /// Canonical registry slug.
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Signal => "signal",
            Self::DingTalk => "dingtalk",
            Self::Feishu => "feishu",
            Self::Wecom => "wecom",
            Self::Sms => "sms",
            Self::Email => "email",
            Self::Irc => "irc",
            Self::Simplex => "simplex",
            Self::GoogleChat => "google_chat",
            Self::Line => "line",
            Self::BlueBubbles => "bluebubbles",
            Self::Ntfy => "ntfy",
            Self::Weixin => "weixin",
            Self::Qq => "qq",
            Self::HomeAssistant => "home_assistant",
        }
    }

    /// Human-readable platform name.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Signal => "Signal",
            Self::DingTalk => "DingTalk",
            Self::Feishu => "Feishu",
            Self::Wecom => "WeCom",
            Self::Sms => "SMS",
            Self::Email => "Email",
            Self::Irc => "IRC",
            Self::Simplex => "SimpleX",
            Self::GoogleChat => "Google Chat",
            Self::Line => "LINE",
            Self::BlueBubbles => "BlueBubbles",
            Self::Ntfy => "ntfy",
            Self::Weixin => "Weixin",
            Self::Qq => "QQ",
            Self::HomeAssistant => "Home Assistant",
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
    /// This is the complete native mount list. The registry's outbound
    /// configuration list can be a subset when the callback credential is
    /// derived from an outbound secret, as it is for BlueBubbles.
    pub const fn required_keys(self) -> &'static [&'static str] {
        match self {
            Self::Signal => &["SIGNAL_HTTP_URL", "SIGNAL_ACCOUNT"],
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
            Self::GoogleChat => &["GOOGLE_CHAT_BEARER_TOKEN", "GOOGLE_CHAT_WEBHOOK_TOKEN"],
            Self::Line => &["LINE_CHANNEL_ACCESS_TOKEN", "LINE_CHANNEL_SECRET"],
            Self::BlueBubbles => &[
                "BLUEBUBBLES_SERVER_URL",
                "BLUEBUBBLES_SERVER_PASSWORD",
                "BLUEBUBBLES_WEBHOOK_TOKEN",
            ],
            Self::Ntfy => &["NTFY_SERVER_URL", "NTFY_WEBHOOK_TOKEN"],
            Self::Weixin => &[
                "WEIXIN_APP_ID",
                "WEIXIN_APP_SECRET",
                "WEIXIN_CALLBACK_TOKEN",
                "WEIXIN_ENCODING_AES_KEY",
            ],
            Self::Qq => &["QQ_BOT_APP_ID", "QQ_BOT_SECRET", "QQ_ED25519_SEED"],
            Self::HomeAssistant => &[
                "HOME_ASSISTANT_API_BASE",
                "HOME_ASSISTANT_ACCESS_TOKEN",
                "HOME_ASSISTANT_WEBHOOK_TOKEN",
            ],
        }
    }

    /// Optional keys read when the loop mounts.
    ///
    /// `EMAIL_TRUST_UNAUTHENTICATED_MAILBOX_FROM=true` is unsafe on public
    /// internet mailboxes because it permits forged sender addresses. It is
    /// reserved for isolated internal MTAs and tests; every other mailbox must
    /// configure `EMAIL_IMAP_AUTH_SERV_ID` for per-message DMARC verification.
    pub const fn optional_keys(self) -> &'static [&'static str] {
        match self {
            Self::Signal => &[
                "SIGNAL_BEARER_TOKEN",
                "SIGNAL_BASIC_USER",
                "SIGNAL_BASIC_PASS",
            ],
            Self::Feishu => &["FEISHU_API_BASE"],
            Self::Irc => &["IRC_PORT", "IRC_SERVER_PASSWORD", "IRC_SASL_PASSWORD"],
            Self::GoogleChat => &[
                "GOOGLE_CHAT_API_BASE",
                "GOOGLE_CHAT_SERVICE_ACCOUNT_EMAIL",
                "GOOGLE_CHAT_PRIVATE_KEY_PEM",
                "GOOGLE_CHAT_PRIVATE_KEY_ID",
                "GOOGLE_CHAT_TOKEN_URI",
            ],
            Self::Email => &[
                "EMAIL_TRUST_FROM_HEADER",
                "EMAIL_IMAP_HOST",
                "EMAIL_IMAP_PORT",
                "EMAIL_IMAP_USER",
                "EMAIL_IMAP_PASSWORD",
                "EMAIL_IMAP_MAILBOX",
                "EMAIL_SMTP_HOST",
                "EMAIL_SMTP_PORT",
                "EMAIL_SMTP_USER",
                "EMAIL_SMTP_PASSWORD",
                "EMAIL_SMTP_STARTTLS",
                "EMAIL_IMAP_AUTH_SERV_ID",
                "EMAIL_TRUST_UNAUTHENTICATED_MAILBOX_FROM",
            ],
            Self::Line => &["LINE_API_BASE"],
            Self::Ntfy => &["NTFY_AUTH_TOKEN"],
            Self::Wecom => &["WECOM_ENCODING_AES_KEY"],
            Self::Weixin => &["WEIXIN_API_BASE", "WEIXIN_ACCOUNT_ID"],
            Self::Qq => &["QQ_API_BASE", "QQ_TOKEN_URL"],
            Self::DingTalk
            | Self::Sms
            | Self::Simplex
            | Self::BlueBubbles
            | Self::HomeAssistant => &[],
        }
    }

    /// Keys whose presence requests the loop.
    ///
    /// Keys shared with other features stay off this list: the relay webhook
    /// tokens and the `TWILIO_*` credentials used by the telephony skill do
    /// not mount a native loop on their own. LINE, BlueBubbles, ntfy, Home
    /// Assistant, Google Chat, Weixin, and QQ are the exceptions that prove
    /// the rule: their shared or optional outbound credentials alone are
    /// usable without native ingress, so [`NativeLoopPlatform::is_requested`]
    /// treats a complete outbound-only key set as an outbound-only deployment.
    pub const fn activation_keys(self) -> &'static [&'static str] {
        match self {
            Self::Signal => &[
                "SIGNAL_HTTP_URL",
                "SIGNAL_ACCOUNT",
                "SIGNAL_BEARER_TOKEN",
                "SIGNAL_BASIC_USER",
                "SIGNAL_BASIC_PASS",
            ],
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
                "WECOM_ENCODING_AES_KEY",
            ],
            Self::Sms => &["SMS_WEBHOOK_URL"],
            Self::Email => &[
                "EMAIL_API_BASE",
                "EMAIL_API_KEY",
                "EMAIL_FROM_ADDRESS",
                "EMAIL_IMAP_HOST",
                "EMAIL_IMAP_PORT",
                "EMAIL_IMAP_USER",
                "EMAIL_IMAP_PASSWORD",
                "EMAIL_IMAP_MAILBOX",
                "EMAIL_SMTP_HOST",
                "EMAIL_SMTP_PORT",
                "EMAIL_SMTP_USER",
                "EMAIL_SMTP_PASSWORD",
                "EMAIL_SMTP_STARTTLS",
                "EMAIL_IMAP_AUTH_SERV_ID",
                "EMAIL_TRUST_UNAUTHENTICATED_MAILBOX_FROM",
            ],
            Self::Irc => &[
                "IRC_SERVER",
                "IRC_NICK",
                "IRC_CHANNEL",
                "IRC_PORT",
                "IRC_SERVER_PASSWORD",
                "IRC_SASL_PASSWORD",
            ],
            Self::Simplex => &["SIMPLEX_WS_URL"],
            Self::GoogleChat => &[
                "GOOGLE_CHAT_API_BASE",
                "GOOGLE_CHAT_BEARER_TOKEN",
                "GOOGLE_CHAT_WEBHOOK_TOKEN",
                "GOOGLE_CHAT_SERVICE_ACCOUNT_EMAIL",
                "GOOGLE_CHAT_PRIVATE_KEY_PEM",
                "GOOGLE_CHAT_PRIVATE_KEY_ID",
                "GOOGLE_CHAT_TOKEN_URI",
            ],
            Self::Line => &[
                "LINE_CHANNEL_ACCESS_TOKEN",
                "LINE_CHANNEL_SECRET",
                "LINE_API_BASE",
            ],
            Self::BlueBubbles => &[
                "BLUEBUBBLES_SERVER_URL",
                "BLUEBUBBLES_SERVER_PASSWORD",
                "BLUEBUBBLES_WEBHOOK_TOKEN",
            ],
            Self::Ntfy => &["NTFY_SERVER_URL", "NTFY_WEBHOOK_TOKEN"],
            Self::Weixin => &[
                "WEIXIN_API_BASE",
                "WEIXIN_APP_ID",
                "WEIXIN_APP_SECRET",
                "WEIXIN_CALLBACK_TOKEN",
                "WEIXIN_ENCODING_AES_KEY",
            ],
            Self::Qq => &[
                "QQ_API_BASE",
                "QQ_TOKEN_URL",
                "QQ_BOT_APP_ID",
                "QQ_BOT_SECRET",
                "QQ_ED25519_SEED",
            ],
            Self::HomeAssistant => &[
                "HOME_ASSISTANT_API_BASE",
                "HOME_ASSISTANT_ACCESS_TOKEN",
                "HOME_ASSISTANT_WEBHOOK_TOKEN",
            ],
        }
    }

    /// Whether the configured keys request this loop.
    ///
    /// Most loops mount when any activation key is present so a partial
    /// configuration fails closed. LINE mounts when its native-only API base
    /// override is present or when both shared channel credentials are
    /// present, leaving relay-only and outbound-only LINE deployments alone.
    /// BlueBubbles mounts when its callback token is present, or when its
    /// outbound URL and password are only partially configured. A complete
    /// outbound pair without `BLUEBUBBLES_WEBHOOK_TOKEN` stays outbound-only.
    /// ntfy mounts only when both its server URL and callback token are
    /// present, so outbound-only and relay-only ntfy deployments stay
    /// unmounted. Home Assistant mounts when its callback token appears with
    /// at least one native-only credential, or when its native-only pair is
    /// only partially configured; relay-only and complete outbound-only
    /// deployments stay unmounted. Google Chat mounts with a static bearer and
    /// callback token, a service-account key set and callback token, or a partial
    /// native configuration that must fail closed. Weixin mounts
    /// when its native-only callback token or API base appears, or when its
    /// app credentials are only partially configured; a complete app pair
    /// without the callback token stays outbound-only. QQ mounts when its
    /// native-only Ed25519 seed, API base, or token URL appears, or when its
    /// app credentials are only partially configured; a complete app pair
    /// without the seed stays outbound-only.
    pub fn is_requested(self, secrets: &SecretScope) -> bool {
        match self {
            Self::Line => {
                secrets.get("LINE_API_BASE").is_some()
                    || (secrets.get("LINE_CHANNEL_ACCESS_TOKEN").is_some()
                        && secrets.get("LINE_CHANNEL_SECRET").is_some())
            }
            Self::BlueBubbles => {
                secrets.get("BLUEBUBBLES_WEBHOOK_TOKEN").is_some()
                    || (secrets.get("BLUEBUBBLES_SERVER_URL").is_some()
                        != secrets.get("BLUEBUBBLES_SERVER_PASSWORD").is_some())
            }
            Self::Ntfy => {
                secrets.get("NTFY_SERVER_URL").is_some()
                    && secrets.get("NTFY_WEBHOOK_TOKEN").is_some()
            }
            Self::HomeAssistant => {
                let api_base = secrets.get("HOME_ASSISTANT_API_BASE").is_some();
                let access_token = secrets.get("HOME_ASSISTANT_ACCESS_TOKEN").is_some();
                let webhook = secrets.get("HOME_ASSISTANT_WEBHOOK_TOKEN").is_some();
                (webhook && (api_base || access_token)) || (api_base != access_token)
            }
            Self::GoogleChat => {
                secrets.get("GOOGLE_CHAT_API_BASE").is_some()
                    || (secrets.get("GOOGLE_CHAT_BEARER_TOKEN").is_some()
                        && secrets.get("GOOGLE_CHAT_WEBHOOK_TOKEN").is_some())
                    || [
                        "GOOGLE_CHAT_SERVICE_ACCOUNT_EMAIL",
                        "GOOGLE_CHAT_PRIVATE_KEY_PEM",
                        "GOOGLE_CHAT_PRIVATE_KEY_ID",
                        "GOOGLE_CHAT_TOKEN_URI",
                    ]
                    .iter()
                    .any(|key| secrets.get(key).is_some())
            }
            Self::Weixin => {
                secrets.get("WEIXIN_API_BASE").is_some()
                    || secrets.get("WEIXIN_CALLBACK_TOKEN").is_some()
                    || secrets.get("WEIXIN_ENCODING_AES_KEY").is_some()
                    || (secrets.get("WEIXIN_APP_ID").is_some()
                        != secrets.get("WEIXIN_APP_SECRET").is_some())
            }
            Self::Qq => {
                secrets.get("QQ_API_BASE").is_some()
                    || secrets.get("QQ_TOKEN_URL").is_some()
                    || secrets.get("QQ_ED25519_SEED").is_some()
                    || (secrets.get("QQ_BOT_APP_ID").is_some()
                        != secrets.get("QQ_BOT_SECRET").is_some())
            }
            _ => self
                .activation_keys()
                .iter()
                .any(|key| secrets.get(key).is_some()),
        }
    }

    /// Keys whose values are credentials and are redacted from every error,
    /// log line, and reply produced by the loop.
    pub const fn secret_keys(self) -> &'static [&'static str] {
        match self {
            Self::Signal => &[
                "SIGNAL_BEARER_TOKEN",
                "SIGNAL_BASIC_USER",
                "SIGNAL_BASIC_PASS",
            ],
            Self::DingTalk => &["DINGTALK_ACCESS_TOKEN", "DINGTALK_SIGNING_SECRET"],
            Self::Feishu => &[
                "FEISHU_APP_SECRET",
                "FEISHU_VERIFICATION_TOKEN",
                "FEISHU_ENCRYPT_KEY",
            ],
            Self::Wecom => &[
                "WECOM_SECRET",
                "WECOM_CALLBACK_TOKEN",
                "WECOM_ENCODING_AES_KEY",
            ],
            Self::Sms => &["TWILIO_AUTH_TOKEN"],
            Self::Email => &[
                "EMAIL_API_KEY",
                "EMAIL_WEBHOOK_TOKEN",
                "EMAIL_IMAP_PASSWORD",
                "EMAIL_SMTP_PASSWORD",
            ],
            Self::Irc => &["IRC_SERVER_PASSWORD", "IRC_SASL_PASSWORD"],
            Self::Simplex => &[],
            Self::GoogleChat => &[
                "GOOGLE_CHAT_BEARER_TOKEN",
                "GOOGLE_CHAT_WEBHOOK_TOKEN",
                "GOOGLE_CHAT_PRIVATE_KEY_PEM",
                "GOOGLE_CHAT_PRIVATE_KEY_ID",
            ],
            Self::Line => &["LINE_CHANNEL_ACCESS_TOKEN", "LINE_CHANNEL_SECRET"],
            Self::BlueBubbles => &["BLUEBUBBLES_SERVER_PASSWORD", "BLUEBUBBLES_WEBHOOK_TOKEN"],
            Self::Ntfy => &["NTFY_AUTH_TOKEN", "NTFY_WEBHOOK_TOKEN"],
            Self::Weixin => &[
                "WEIXIN_APP_SECRET",
                "WEIXIN_CALLBACK_TOKEN",
                "WEIXIN_ENCODING_AES_KEY",
            ],
            Self::Qq => &["QQ_BOT_SECRET", "QQ_ED25519_SEED"],
            Self::HomeAssistant => &[
                "HOME_ASSISTANT_ACCESS_TOKEN",
                "HOME_ASSISTANT_WEBHOOK_TOKEN",
            ],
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
            Self::GoogleChat => Some("/native/webhooks/google_chat"),
            Self::Line => Some("/native/webhooks/line"),
            Self::BlueBubbles => Some("/native/webhooks/bluebubbles"),
            Self::Ntfy => Some("/native/webhooks/ntfy"),
            Self::Weixin => Some("/native/webhooks/weixin"),
            Self::Qq => Some("/native/webhooks/qq"),
            Self::HomeAssistant => Some("/native/webhooks/home_assistant"),
            Self::Signal | Self::Irc | Self::Simplex => None,
        }
    }

    /// Whether the loop keeps a client transport rather than a callback route.
    pub const fn is_socket_loop(self) -> bool {
        matches!(self, Self::Signal | Self::Irc | Self::Simplex)
    }

    /// Chat kind used for session isolation and approval audiences.
    ///
    /// DingTalk and Feishu callbacks do not carry a trustworthy direct-chat
    /// marker through the adapters, so they are treated as shared chats.
    /// Google Chat space names do not encode direct-message status either,
    /// so the fail-safe default is a shared chat; authenticated callbacks
    /// re-classify `DIRECT_MESSAGE` spaces before a turn is queued. LINE
    /// group (`C...`) and room (`R...`) targets are shared; BlueBubbles
    /// chat GUIDs identify direct chats with a `-` kind segment. ntfy topics
    /// are shared broadcast channels, and every Home Assistant conversation
    /// is a shared chat keyed per entity, never a DM. QQ group and channel
    /// targets are shared, and every Weixin follower converses privately
    /// with the account.
    pub fn chat_type(self, channel_id: &str) -> &'static str {
        let shared = match self {
            Self::Signal => channel_id.starts_with("group:"),
            Self::Irc => channel_id.starts_with('#') || channel_id.starts_with('&'),
            Self::Simplex => channel_id.starts_with('#'),
            Self::DingTalk | Self::Feishu | Self::Ntfy | Self::HomeAssistant | Self::GoogleChat => {
                true
            }
            Self::Wecom | Self::Sms | Self::Email | Self::Weixin => false,
            Self::Qq => channel_id.starts_with("group:") || channel_id.starts_with("channel:"),
            Self::Line => channel_id.starts_with('C') || channel_id.starts_with('R'),
            Self::BlueBubbles => !channel_id.contains(";-;"),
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
    /// Provider event identifier used to reject replayed callbacks.
    pub event_id: Option<String>,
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
            event_id: None,
            approval_audience,
        }
    }

    /// Attach the provider event identifier used to reject replayed callbacks.
    ///
    /// Provider identifiers are canonicalized at this ingress boundary so the
    /// in-memory replay cache and durable delivery ledger share one exact key.
    pub fn with_event_id(mut self, event_id: impl Into<String>) -> Self {
        let event_id = event_id.into();
        self.event_id = Some(event_id.trim().to_owned());
        self
    }

    fn from_inbound(platform: NativeLoopPlatform, message: InboundMessage) -> Self {
        Self::new(
            platform,
            message.channel_id,
            message.sender_id,
            message.text,
        )
    }

    fn from_sms_inbound(platform: NativeLoopPlatform, inbound: SmsInbound) -> Self {
        Self::from_inbound(platform, inbound.message).with_event_id(inbound.event_id)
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
            // `/discard` drains the session's lost-turn queue inside the
            // turn pipeline's control interception.
            ControlAction::Pair(_) | ControlAction::Discard | ControlAction::None => {}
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

struct SignalLoopConfig {
    adapter: SignalAdapter,
    max_events: usize,
    poll_timeout: Duration,
}

struct EmailMailboxLoopConfig {
    imap: ImapClient,
    smtp: SmtpClient,
    poll_interval: Duration,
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
    GoogleChat(Box<NativeGoogleChat>),
    Line(Box<NativeLine>),
    BlueBubbles(Box<NativeBlueBubbles>),
    Ntfy(Box<NativeNtfy>),
    Weixin(Box<WeixinAdapter>),
    Qq(Box<QqAdapter>),
    HomeAssistant(Box<NativeHomeAssistant>),
}

/// Committed replay digests for verified and admitted signed callbacks.
struct NativeSignedReplayCache {
    seen: HashMap<[u8; 32], Instant>,
    ttl: Duration,
}

impl NativeSignedReplayCache {
    fn new(ttl: Duration) -> Self {
        Self {
            seen: HashMap::new(),
            ttl,
        }
    }

    /// Atomically commit a digest after authentication and queue admission.
    fn commit(&mut self, digest: [u8; 32]) -> bool {
        let now = Instant::now();
        self.seen
            .retain(|_, recorded| now.saturating_duration_since(*recorded) < self.ttl);
        if self.seen.contains_key(&digest) {
            return false;
        }
        while self.seen.len() >= NATIVE_SIGNED_REPLAY_CAPACITY {
            let Some(oldest) = self
                .seen
                .iter()
                .min_by_key(|(_, recorded)| **recorded)
                .map(|(digest, _)| *digest)
            else {
                break;
            };
            self.seen.remove(&oldest);
        }
        self.seen.insert(digest, now);
        true
    }
}

fn lock_native_signed_replay_cache(
    cache: &Mutex<NativeSignedReplayCache>,
) -> std::sync::MutexGuard<'_, NativeSignedReplayCache> {
    cache.lock().unwrap_or_else(PoisonError::into_inner)
}

fn native_signed_replay_ttl(platform: NativeLoopPlatform) -> Duration {
    match platform {
        NativeLoopPlatform::DingTalk | NativeLoopPlatform::Feishu => Duration::from_secs(7_201),
        _ => WECOM_REPLAY_TTL,
    }
}

/// WeCom adapter plus the callback token needed for non-committing plaintext
/// verification. The token comes from the adapter's redaction registration and
/// remains zeroized; no credential value is exposed through this wrapper.
struct NativeWecom {
    adapter: WecomAdapter,
    callback_token: zeroize::Zeroizing<String>,
}

impl NativeWecom {
    fn new(adapter: WecomAdapter) -> HermesResult<Self> {
        let mut registered = SecretScope::in_memory();
        adapter.config().register_redaction(&mut registered)?;
        let callback_token = registered
            .get("WECOM_CALLBACK_TOKEN")
            .ok_or_else(|| HermesError::Config("WeCom callback token is unavailable".to_owned()))?;
        Ok(Self {
            adapter,
            callback_token,
        })
    }

    fn verify_unencrypted_callback(
        &self,
        timestamp: &str,
        nonce: &str,
        body: &str,
        signature: &str,
    ) -> bool {
        let nonce = nonce.trim();
        let signature = signature.trim();
        let Ok(timestamp_seconds) = timestamp.trim().parse::<i64>() else {
            return false;
        };
        if body.is_empty()
            || nonce.is_empty()
            || nonce.len() > 512
            || nonce.chars().any(char::is_control)
            || timestamp_seconds.abs_diff(time::OffsetDateTime::now_utc().unix_timestamp())
                > hermes_platforms::wecom::WECOM_MAX_CLOCK_SKEW_SECS.unsigned_abs()
        {
            return false;
        }
        let mut parts = [self.callback_token.as_str(), timestamp.trim(), nonce, body];
        parts.sort_unstable();
        let expected = hex::encode(sha1_digest(parts.concat().as_bytes()));
        Redactor::constant_time_eq(expected.as_bytes(), signature.as_bytes())
    }
}

/// Whether `raw` is exactly the digit count the platform's vendor sends.
///
/// The check reads the raw wire value: a header or query value padded with
/// whitespace is not the spelling a vendor sends, so it never passes.
fn native_timestamp_precision_valid(platform: NativeLoopPlatform, raw: &str) -> bool {
    let precision = if platform == NativeLoopPlatform::DingTalk {
        13
    } else {
        10
    };
    raw.len() == precision && raw.bytes().all(|byte| byte.is_ascii_digit())
}

/// Canonical bytes of a verified callback signature.
///
/// DingTalk signs are Base64 and every other signed platform uses hex, so
/// decoding first gives each signature exactly one key.
fn native_canonical_signature(platform: NativeLoopPlatform, signature: &str) -> Option<Vec<u8>> {
    let signature = signature.trim();
    if platform == NativeLoopPlatform::DingTalk {
        base64::engine::general_purpose::STANDARD
            .decode(signature)
            .ok()
    } else {
        hex::decode(signature).ok()
    }
}

/// Digest the length-delimited fields of a replay key.
///
/// Every field is prefixed by its big-endian length, so two field sequences
/// can never read as the same byte string.
fn native_signed_replay_digest(parts: &[&[u8]]) -> [u8; 32] {
    let mut digest = Sha256::new();
    for bytes in parts {
        digest.update(u64::try_from(bytes.len()).unwrap_or(u64::MAX).to_be_bytes());
        digest.update(*bytes);
    }
    let mut key = [0_u8; 32];
    key.copy_from_slice(&digest.finalize());
    key
}

/// Bind replay identity to the exact verified signature bytes and raw payload.
///
/// Returns `None` for a platform whose signature does not cover the body:
/// a body-bound key there would let one captured tuple authenticate every
/// payload, so such a platform uses [`native_body_independent_replay_key`].
fn native_signed_replay_key(
    platform: NativeLoopPlatform,
    timestamp: &str,
    nonce: &str,
    signature: &str,
    body: &[u8],
) -> Option<[u8; 32]> {
    if platform == NativeLoopPlatform::DingTalk {
        return None;
    }
    // The wire value may carry surrounding whitespace; the replay identity
    // binds the trimmed tuple, so one callback has exactly one key.
    let timestamp = timestamp.trim();
    let nonce = nonce.trim();
    if !native_timestamp_precision_valid(platform, timestamp) {
        return None;
    }
    let canonical_signature = native_canonical_signature(platform, signature)?;
    let payload_digest = Sha256::digest(body);
    Some(native_signed_replay_digest(&[
        platform.slug().as_bytes(),
        timestamp.as_bytes(),
        nonce.as_bytes(),
        canonical_signature.as_slice(),
        payload_digest.as_slice(),
    ]))
}

/// Bind replay identity of a platform whose signature ignores the body to
/// its signed `(timestamp, signature)` tuple alone.
///
/// DingTalk signs only `"{timestamp}\n{secret}"`, so a captured
/// `(timestamp, sign)` pair verifies for every body. The key therefore
/// leaves the body out: once one callback with the pair was admitted, the
/// pair is spent and any other body sent under it is refused as a replay.
///
/// Returns `None` for every other platform, whose signature covers the body
/// and which therefore needs the body-bound [`native_signed_replay_key`].
fn native_body_independent_replay_key(
    platform: NativeLoopPlatform,
    timestamp: &str,
    signature: &str,
) -> Option<[u8; 32]> {
    if platform != NativeLoopPlatform::DingTalk {
        return None;
    }
    // The wire value may carry surrounding whitespace; the replay identity
    // binds the trimmed timestamp, so one pair has exactly one key.
    let timestamp = timestamp.trim();
    if !native_timestamp_precision_valid(platform, timestamp) {
        return None;
    }
    let canonical_signature = native_canonical_signature(platform, signature)?;
    Some(native_signed_replay_digest(&[
        platform.slug().as_bytes(),
        timestamp.as_bytes(),
        canonical_signature.as_slice(),
    ]))
}

/// RFC 3174 SHA-1 digest.
#[allow(clippy::similar_names)]
fn sha1_digest(input: &[u8]) -> [u8; 20] {
    let bit_length = u64::try_from(input.len())
        .unwrap_or(u64::MAX)
        .saturating_mul(8);
    let mut padded = input.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_length.to_be_bytes());
    let mut state = [
        0x6745_2301_u32,
        0xefcd_ab89,
        0x98ba_dcfe,
        0x1032_5476,
        0xc3d2_e1f0,
    ];
    for block in padded.as_chunks::<64>().0 {
        let mut words = [0_u32; 80];
        for (index, word) in words.iter_mut().take(16).enumerate() {
            let offset = index.saturating_mul(4);
            *word = u32::from_be_bytes([
                block[offset],
                block[offset + 1],
                block[offset + 2],
                block[offset + 3],
            ]);
        }
        for index in 16..80 {
            words[index] =
                (words[index - 3] ^ words[index - 8] ^ words[index - 14] ^ words[index - 16])
                    .rotate_left(1);
        }
        let [mut work_a, mut work_b, mut work_c, mut work_d, mut work_e] = state;
        for (index, word) in words.iter().enumerate() {
            let (function, constant) = match index {
                0..=19 => ((work_b & work_c) | ((!work_b) & work_d), 0x5a82_7999),
                20..=39 => (work_b ^ work_c ^ work_d, 0x6ed9_eba1),
                40..=59 => (
                    (work_b & work_c) | (work_b & work_d) | (work_c & work_d),
                    0x8f1b_bcdc,
                ),
                _ => (work_b ^ work_c ^ work_d, 0xca62_c1d6),
            };
            let temporary = work_a
                .rotate_left(5)
                .wrapping_add(function)
                .wrapping_add(work_e)
                .wrapping_add(constant)
                .wrapping_add(*word);
            work_e = work_d;
            work_d = work_c;
            work_c = work_b.rotate_left(30);
            work_b = work_a;
            work_a = temporary;
        }
        state[0] = state[0].wrapping_add(work_a);
        state[1] = state[1].wrapping_add(work_b);
        state[2] = state[2].wrapping_add(work_c);
        state[3] = state[3].wrapping_add(work_d);
        state[4] = state[4].wrapping_add(work_e);
    }
    let mut digest = [0_u8; 20];
    for (index, word) in state.iter().enumerate() {
        let offset = index.saturating_mul(4);
        digest[offset..offset + 4].copy_from_slice(&word.to_be_bytes());
    }
    digest
}

/// Bounded TTL cache of authorized callback event identifiers.
///
/// LINE callbacks carry no adapter-owned replay guard, BlueBubbles event
/// GUIDs are independently retried by the vendor, and ntfy and Home Assistant
/// callbacks carry plain provider event identifiers, so a duplicate callback
/// is refused before it can occupy the ingress queue. Only senders that
/// passed authorization may claim capacity here. The durable [`ReplayLedger`]
/// still records every authorized identifier that reaches a turn.
struct NativeEventReplay {
    seen: Mutex<HashMap<[u8; 32], Instant>>,
    capacity: usize,
}

impl NativeEventReplay {
    fn new() -> Self {
        Self::with_capacity(NATIVE_EVENT_REPLAY_CAPACITY)
    }

    fn with_capacity(capacity: usize) -> Self {
        Self {
            seen: Mutex::new(HashMap::new()),
            capacity,
        }
    }

    /// Claim every event identifier in `items`, refusing the whole batch if
    /// any identifier is already present or repeats inside the batch.
    fn claim_items(&self, items: &[NativePushItem]) -> bool {
        let Some(event_ids) = items
            .iter()
            .map(|item| item.turn.event_id.as_deref())
            .collect::<Option<Vec<_>>>()
        else {
            return false;
        };
        if event_ids.is_empty() {
            return true;
        }
        let now = Instant::now();
        let mut seen = self.seen.lock().unwrap_or_else(PoisonError::into_inner);
        seen.retain(|_, recorded| {
            now.saturating_duration_since(*recorded) < NATIVE_EVENT_REPLAY_TTL
        });
        let mut keys = Vec::with_capacity(event_ids.len());
        for event_id in event_ids {
            let key = native_event_replay_key(event_id);
            if seen.contains_key(&key) || keys.contains(&key) {
                return false;
            }
            keys.push(key);
        }
        while seen.len().saturating_add(keys.len()) > self.capacity {
            let Some(oldest) = seen
                .iter()
                .min_by_key(|(_, recorded)| **recorded)
                .map(|(digest, _)| *digest)
            else {
                break;
            };
            seen.remove(&oldest);
        }
        for key in keys {
            seen.insert(key, now);
        }
        true
    }
}

fn native_event_replay_key(event_id: &str) -> [u8; 32] {
    let event_id = event_id.trim();
    let mut digest = Sha256::new();
    digest.update(
        u64::try_from(event_id.len())
            .unwrap_or(u64::MAX)
            .to_be_bytes(),
    );
    digest.update(event_id.as_bytes());
    let mut key = [0_u8; 32];
    key.copy_from_slice(&digest.finalize());
    key
}

/// LINE adapter plus the replay guard its signed webhook needs.
struct NativeLine {
    adapter: LineAdapter,
    replay: NativeEventReplay,
}

impl NativeLine {
    fn new(adapter: LineAdapter) -> Self {
        Self {
            adapter,
            replay: NativeEventReplay::new(),
        }
    }
}

/// BlueBubbles adapter plus the replay guard its message GUIDs need.
struct NativeBlueBubbles {
    adapter: BlueBubblesAdapter,
    replay: NativeEventReplay,
}

impl NativeBlueBubbles {
    fn new(adapter: BlueBubblesAdapter) -> Self {
        Self {
            adapter,
            replay: NativeEventReplay::new(),
        }
    }
}

/// ntfy adapter plus the replay guard its provider event ids need.
struct NativeNtfy {
    adapter: NtfyAdapter,
    replay: NativeEventReplay,
}

impl NativeNtfy {
    fn new(adapter: NtfyAdapter) -> Self {
        Self {
            adapter,
            replay: NativeEventReplay::new(),
        }
    }
}

/// Home Assistant adapter plus the replay guard its event ids need.
struct NativeHomeAssistant {
    adapter: HomeAssistantAdapter,
    replay: NativeEventReplay,
}

impl NativeHomeAssistant {
    fn new(adapter: HomeAssistantAdapter) -> Self {
        Self {
            adapter,
            replay: NativeEventReplay::new(),
        }
    }
}

/// Google Chat adapter plus the replay guard its message names need.
///
/// Google Chat callbacks carry plain provider event ids behind a bearer
/// credential with no adapter-owned replay guard, so a duplicate callback is
/// refused before it can occupy the ingress queue.
struct NativeGoogleChat {
    adapter: GoogleChatAdapter,
    replay: NativeEventReplay,
}

impl NativeGoogleChat {
    fn new(adapter: GoogleChatAdapter) -> Self {
        Self {
            adapter,
            replay: NativeEventReplay::new(),
        }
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
            Self::GoogleChat(_) => NativeLoopPlatform::GoogleChat,
            Self::Line(_) => NativeLoopPlatform::Line,
            Self::BlueBubbles(_) => NativeLoopPlatform::BlueBubbles,
            Self::Ntfy(_) => NativeLoopPlatform::Ntfy,
            Self::Weixin(_) => NativeLoopPlatform::Weixin,
            Self::Qq(_) => NativeLoopPlatform::Qq,
            Self::HomeAssistant(_) => NativeLoopPlatform::HomeAssistant,
        }
    }

    /// Claim adapter-level replay identifiers before an accepted callback is
    /// queued. Platforms with adapter-owned replay guards or durable
    /// dispatch-ledger claims return `true`.
    fn claim_ingress_replay(&self, items: &[NativePushItem]) -> bool {
        match self {
            Self::GoogleChat(google_chat) => google_chat.replay.claim_items(items),
            Self::Line(line) => line.replay.claim_items(items),
            Self::BlueBubbles(bluebubbles) => bluebubbles.replay.claim_items(items),
            Self::Ntfy(ntfy) => ntfy.replay.claim_items(items),
            Self::HomeAssistant(home_assistant) => home_assistant.replay.claim_items(items),
            Self::DingTalk(_)
            | Self::Feishu(_)
            | Self::Wecom(_)
            | Self::Sms(_)
            | Self::Email(_)
            | Self::Weixin(_)
            | Self::Qq(_) => true,
        }
    }

    /// Answer an idempotent URL-verification GET challenge, when the platform
    /// has one. The challenge never consumes replay state; POST callbacks do.
    ///
    /// Weixin verifies the handshake signature before returning `echostr`.
    /// WeCom verifies `msg_signature` before decrypting `echostr` and checks
    /// the embedded receive id against the configured corp.
    fn accept_challenge(
        &self,
        query: &HashMap<String, String>,
    ) -> Option<Result<String, NativeRejection>> {
        let field = |name: &str| query.get(name).map_or("", String::as_str);
        match self {
            Self::Weixin(weixin) => {
                let Ok(echostr) = hermes_platforms::webhook::validate_echo_token(field("echostr"))
                else {
                    return Some(Err(NativeRejection::unauthorized()));
                };
                let verified = native_timestamp_precision_valid(
                    NativeLoopPlatform::Weixin,
                    field("timestamp"),
                ) && weixin.verify_url_challenge(
                    field("timestamp"),
                    field("nonce"),
                    field("signature"),
                );
                Some(if verified {
                    Ok(echostr)
                } else {
                    Err(NativeRejection::unauthorized())
                })
            }
            Self::Wecom(wecom) => {
                if !native_timestamp_precision_valid(NativeLoopPlatform::Wecom, field("timestamp"))
                {
                    return Some(Err(NativeRejection::unauthorized()));
                }
                Some(
                    wecom
                        .adapter
                        .verify_and_decrypt_echo(
                            field("timestamp"),
                            field("nonce"),
                            field("echostr"),
                            field("msg_signature"),
                        )
                        .map_err(|_| NativeRejection::unauthorized()),
                )
            }
            _ => None,
        }
    }

    /// Commit only the adapter-owned reservation after the strong gateway
    /// digest has been accepted.
    fn commit_signed_adapter_replay(&self, replay: NativeSignedAdapterReplay) {
        match (self, replay) {
            (Self::DingTalk(_), NativeSignedAdapterReplay::DingTalk)
            | (Self::Wecom(_), NativeSignedAdapterReplay::Wecom) => {}
            (Self::Feishu(_), NativeSignedAdapterReplay::Feishu(replay)) => replay.commit(),
            (Self::Weixin(weixin), NativeSignedAdapterReplay::Weixin(replay)) => {
                weixin.commit_callback_replay(&replay);
            }
            (adapter, _) => tracing::debug!(
                platform = adapter.platform().slug(),
                "dropping a deferred callback replay commit with no matching platform"
            ),
        }
    }
}

/// Validated native loop configuration, built before the gateway starts.
pub struct NativeLoopConfig {
    signal: Option<SignalLoopConfig>,
    irc: Option<IrcLoopConfig>,
    simplex: Option<SimplexLoopConfig>,
    email_mailbox: Option<EmailMailboxLoopConfig>,
    push: BTreeMap<NativeLoopPlatform, NativePushAdapter>,
    redaction: SecretScope,
    replay_ledger_path: Option<PathBuf>,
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
            signal: None,
            irc: None,
            simplex: None,
            email_mailbox: None,
            push: BTreeMap::new(),
            redaction: SecretScope::in_memory(),
            replay_ledger_path: None,
        }
    }

    /// Load every requested native loop from the gateway secret scope.
    ///
    /// A loop is requested according to [`NativeLoopPlatform::is_requested`],
    /// which for most platforms means any
    /// [`NativeLoopPlatform::activation_keys`] entry is present. LINE,
    /// BlueBubbles, ntfy, Home Assistant, Google Chat, Weixin, and QQ
    /// deliberately leave complete outbound-only or relay-only credential
    /// sets unmounted. A requested loop must have every key in the selected
    /// authentication mode's required set and valid values. Email additionally
    /// requires `EMAIL_TRUST_FROM_HEADER=true` and either a trusted MTA identity
    /// or the explicitly unsafe isolated-mailbox opt-in. Startup fails closed
    /// otherwise, and the error names keys but never values.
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
            if !platform.is_requested(secrets) {
                continue;
            }
            let required_keys: &[&str] = match platform {
                NativeLoopPlatform::Signal
                    if secrets.get("SIGNAL_BASIC_USER").is_some()
                        || secrets.get("SIGNAL_BASIC_PASS").is_some() =>
                {
                    &[
                        "SIGNAL_HTTP_URL",
                        "SIGNAL_ACCOUNT",
                        "SIGNAL_BASIC_USER",
                        "SIGNAL_BASIC_PASS",
                    ]
                }
                NativeLoopPlatform::GoogleChat
                    if google_chat_service_account_requested(secrets) =>
                {
                    &[
                        "GOOGLE_CHAT_SERVICE_ACCOUNT_EMAIL",
                        "GOOGLE_CHAT_PRIVATE_KEY_PEM",
                        "GOOGLE_CHAT_WEBHOOK_TOKEN",
                    ]
                }
                NativeLoopPlatform::Email if email_mailbox_requested(secrets) => &[
                    "EMAIL_IMAP_HOST",
                    "EMAIL_IMAP_USER",
                    "EMAIL_IMAP_PASSWORD",
                    "EMAIL_SMTP_HOST",
                    "EMAIL_SMTP_USER",
                    "EMAIL_SMTP_PASSWORD",
                    "EMAIL_FROM_ADDRESS",
                ],
                _ => platform.required_keys(),
            };
            let missing: Vec<&str> = required_keys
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
            NativeLoopPlatform::Signal => {
                self.insert_signal(signal_loop_from_secrets(secrets)?);
                Ok(())
            }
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
            NativeLoopPlatform::Wecom => {
                let mut wecom = WecomConfig::new(
                    value("WECOM_CORP_ID")?.as_str(),
                    value("WECOM_SECRET")?.as_str(),
                    value("WECOM_AGENT_ID")?.as_str(),
                    value("WECOM_CALLBACK_TOKEN")?.as_str(),
                )?;
                if let Some(key) = secrets.get("WECOM_ENCODING_AES_KEY") {
                    wecom = wecom.with_encoding_aes_key(key.as_str())?;
                }
                self.insert_wecom(wecom)
            }
            NativeLoopPlatform::Sms => self.insert_sms(
                SmsConfig::new(
                    value("TWILIO_ACCOUNT_SID")?.as_str(),
                    value("TWILIO_AUTH_TOKEN")?.as_str(),
                    value("TWILIO_PHONE_NUMBER")?.as_str(),
                )?
                .with_webhook_url(value("SMS_WEBHOOK_URL")?.as_str())?,
            ),
            NativeLoopPlatform::Email => self.load_email(secrets),
            NativeLoopPlatform::Irc => {
                self.irc = Some(irc_loop_from_secrets(secrets)?);
                Ok(())
            }
            NativeLoopPlatform::Simplex => {
                self.simplex = Some(SimplexLoopConfig::new(value("SIMPLEX_WS_URL")?.as_str())?);
                Ok(())
            }
            NativeLoopPlatform::GoogleChat => self.load_google_chat(secrets),
            NativeLoopPlatform::Weixin => {
                let mut weixin = WeixinConfig::new(
                    value("WEIXIN_APP_ID")?.as_str(),
                    value("WEIXIN_APP_SECRET")?.as_str(),
                    value("WEIXIN_CALLBACK_TOKEN")?.as_str(),
                )?
                .with_callback_encryption_key(value("WEIXIN_ENCODING_AES_KEY")?.as_str())?;
                if let Some(base) = secrets.get("WEIXIN_API_BASE") {
                    weixin = weixin.with_api_base(base.as_str())?;
                }
                if let Some(account) = secrets.get("WEIXIN_ACCOUNT_ID") {
                    weixin = weixin.with_account_id(account.as_str())?;
                }
                self.insert_weixin(weixin)
            }
            NativeLoopPlatform::Qq => {
                let mut qq = QqConfig::new(
                    value("QQ_BOT_APP_ID")?.as_str(),
                    value("QQ_BOT_SECRET")?.as_str(),
                    adapter_internal_secret(),
                )?
                .with_ed25519_seed_hex(value("QQ_ED25519_SEED")?.as_str())?;
                if let Some(base) = secrets.get("QQ_API_BASE") {
                    qq = qq.with_api_base(base.as_str())?;
                }
                if let Some(token_url) = secrets.get("QQ_TOKEN_URL") {
                    qq = qq.with_token_url(token_url.as_str())?;
                }
                self.insert_qq(qq)
            }
            NativeLoopPlatform::Line => {
                let mut line = LineConfig::new(
                    value("LINE_CHANNEL_ACCESS_TOKEN")?.as_str(),
                    value("LINE_CHANNEL_SECRET")?.as_str(),
                )?;
                if let Some(base) = secrets.get("LINE_API_BASE") {
                    line = line.with_api_base(base.as_str())?;
                }
                self.insert_line(line)
            }
            NativeLoopPlatform::BlueBubbles => {
                let bluebubbles = BlueBubblesConfig::new(
                    value("BLUEBUBBLES_SERVER_URL")?.as_str(),
                    value("BLUEBUBBLES_SERVER_PASSWORD")?.as_str(),
                )?
                .with_webhook_secret(value("BLUEBUBBLES_WEBHOOK_TOKEN")?.as_str())?;
                self.insert_bluebubbles(bluebubbles)
            }
            NativeLoopPlatform::Ntfy => {
                let mut ntfy = NtfyConfig::new()
                    .with_server_url(value("NTFY_SERVER_URL")?.as_str())?
                    .with_webhook_token(value("NTFY_WEBHOOK_TOKEN")?.as_str())?;
                if let Some(token) = secrets.get("NTFY_AUTH_TOKEN") {
                    ntfy = ntfy.with_auth_token(token.as_str())?;
                }
                self.insert_ntfy(ntfy)
            }
            NativeLoopPlatform::HomeAssistant => {
                self.insert_home_assistant(HomeAssistantConfig::new_with_private_access(
                    value("HOME_ASSISTANT_API_BASE")?.as_str(),
                    value("HOME_ASSISTANT_ACCESS_TOKEN")?.as_str(),
                    value("HOME_ASSISTANT_WEBHOOK_TOKEN")?.as_str(),
                    false,
                )?)
            }
        }
    }

    fn load_email(&mut self, secrets: &SecretScope) -> HermesResult<()> {
        if email_mailbox_requested(secrets) {
            return self.insert_email_mailbox(email_mailbox_from_secrets(secrets)?);
        }
        let value = |key: &str| {
            secrets
                .get(key)
                .ok_or_else(|| HermesError::Config(format!("{key} is not set")))
        };
        self.insert_email(
            EmailConfig::new_with_private_access(
                value("EMAIL_API_BASE")?.as_str(),
                value("EMAIL_FROM_ADDRESS")?.as_str(),
                value("EMAIL_API_KEY")?.as_str(),
                value("EMAIL_WEBHOOK_TOKEN")?.as_str(),
                false,
            )?,
            secret_flag_enabled(secrets, "EMAIL_TRUST_FROM_HEADER"),
        )
    }

    fn load_google_chat(&mut self, secrets: &SecretScope) -> HermesResult<()> {
        if secrets.get("GOOGLE_CHAT_BEARER_TOKEN").is_some()
            && google_chat_service_account_requested(secrets)
        {
            return Err(HermesError::Config(
                "GOOGLE_CHAT_BEARER_TOKEN cannot be combined with GOOGLE_CHAT_SERVICE_ACCOUNT_EMAIL, GOOGLE_CHAT_PRIVATE_KEY_PEM, GOOGLE_CHAT_PRIVATE_KEY_ID, or GOOGLE_CHAT_TOKEN_URI"
                    .to_owned(),
            ));
        }
        let value = |key: &str| {
            secrets
                .get(key)
                .ok_or_else(|| HermesError::Config(format!("{key} is not set")))
        };
        if google_chat_service_account_requested(secrets) {
            let base = secrets.get("GOOGLE_CHAT_API_BASE").map_or_else(
                || hermes_platforms::google_chat::DEFAULT_GOOGLE_CHAT_API_BASE.to_owned(),
                |base| base.as_str().to_owned(),
            );
            let google_chat = GoogleChatConfig::new_service_account_only(base)?
                .with_webhook_token(value("GOOGLE_CHAT_WEBHOOK_TOKEN")?.as_str())?;
            let mut service_account = GoogleChatServiceAccountConfig::new(
                value("GOOGLE_CHAT_SERVICE_ACCOUNT_EMAIL")?.as_str(),
                value("GOOGLE_CHAT_PRIVATE_KEY_PEM")?.as_str(),
            )?;
            if let Some(key_id) = secrets.get("GOOGLE_CHAT_PRIVATE_KEY_ID") {
                service_account = service_account.with_private_key_id(key_id.as_str())?;
            }
            if let Some(token_uri) = secrets.get("GOOGLE_CHAT_TOKEN_URI") {
                service_account = service_account.with_token_uri(token_uri.as_str())?;
            }
            return self.insert_google_chat_service_account(google_chat, service_account);
        }
        let mut google_chat = GoogleChatConfig::new(value("GOOGLE_CHAT_BEARER_TOKEN")?.as_str())?;
        if let Some(base) = secrets.get("GOOGLE_CHAT_API_BASE") {
            google_chat = google_chat.with_api_base(base.as_str())?;
        }
        self.insert_google_chat(
            google_chat.with_webhook_token(value("GOOGLE_CHAT_WEBHOOK_TOKEN")?.as_str())?,
        )
    }

    fn insert_signal(&mut self, config: SignalLoopConfig) {
        self.signal = Some(config);
    }

    fn insert_dingtalk(&mut self, config: DingTalkConfig) -> HermesResult<()> {
        config.register_redaction(&mut self.redaction)?;
        let adapter = DingTalkAdapter::new(config, adapter_internal_secret())?;
        self.insert_push(NativePushAdapter::DingTalk(Box::new(adapter)))?;
        Ok(())
    }

    fn insert_feishu(&mut self, config: FeishuConfig) -> HermesResult<()> {
        config.register_redaction(&mut self.redaction)?;
        let adapter = FeishuAdapter::new(config, adapter_internal_secret())?;
        self.insert_push(NativePushAdapter::Feishu(Box::new(adapter)))?;
        Ok(())
    }

    fn insert_wecom(&mut self, config: WecomConfig) -> HermesResult<()> {
        config.register_redaction(&mut self.redaction)?;
        let adapter = WecomAdapter::new(config, adapter_internal_secret())?;
        self.insert_push(NativePushAdapter::Wecom(Box::new(NativeWecom::new(
            adapter,
        )?)))?;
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
        self.insert_push(NativePushAdapter::Sms(Box::new(adapter)))?;
        Ok(())
    }

    fn insert_email(&mut self, config: EmailConfig, trust_from_header: bool) -> HermesResult<()> {
        if self.email_mailbox.is_some() {
            return Err(HermesError::Config(
                "Email HTTP and mailbox modes cannot both be mounted".to_owned(),
            ));
        }
        if !trust_from_header {
            return Err(HermesError::Config(
                "the native Email loop requires EMAIL_TRUST_FROM_HEADER=true so the authenticated email gateway's From address can become the sender identity".to_owned(),
            ));
        }
        config.register_redaction(&mut self.redaction)?;
        let adapter = EmailAdapter::new(config, adapter_internal_secret())?;
        self.insert_push(NativePushAdapter::Email(Box::new(adapter)))?;
        Ok(())
    }

    fn insert_email_mailbox(&mut self, config: EmailMailboxLoopConfig) -> HermesResult<()> {
        if self.email_mailbox.is_some() || self.push.contains_key(&NativeLoopPlatform::Email) {
            return Err(HermesError::Config(
                "Email HTTP and mailbox modes cannot both be mounted".to_owned(),
            ));
        }
        if !config.imap.config().trust_from_header() {
            return Err(HermesError::Config(
                "the native Email mailbox loop requires EMAIL_TRUST_FROM_HEADER=true to trust the From header".to_owned(),
            ));
        }
        self.email_mailbox = Some(config);
        Ok(())
    }

    fn insert_line(&mut self, config: LineConfig) -> HermesResult<()> {
        config.register_redaction(&mut self.redaction)?;
        let adapter = LineAdapter::new(config, adapter_internal_secret())?;
        self.insert_push(NativePushAdapter::Line(Box::new(NativeLine::new(adapter))))?;
        Ok(())
    }

    fn insert_bluebubbles(&mut self, config: BlueBubblesConfig) -> HermesResult<()> {
        config.register_redaction(&mut self.redaction)?;
        let adapter = BlueBubblesAdapter::new(config, adapter_internal_secret())?;
        self.insert_push(NativePushAdapter::BlueBubbles(Box::new(
            NativeBlueBubbles::new(adapter),
        )))?;
        Ok(())
    }

    fn insert_ntfy(&mut self, config: NtfyConfig) -> HermesResult<()> {
        if !config.has_webhook_token() {
            return Err(HermesError::Config(
                "the native ntfy loop requires NTFY_WEBHOOK_TOKEN to authenticate callbacks"
                    .to_owned(),
            ));
        }
        config.register_redaction(&mut self.redaction)?;
        let adapter = NtfyAdapter::new(config)?;
        self.insert_push(NativePushAdapter::Ntfy(Box::new(NativeNtfy::new(adapter))))?;
        Ok(())
    }

    fn insert_home_assistant(&mut self, config: HomeAssistantConfig) -> HermesResult<()> {
        config.register_redaction(&mut self.redaction)?;
        let adapter = HomeAssistantAdapter::new(config, adapter_internal_secret())?;
        self.insert_push(NativePushAdapter::HomeAssistant(Box::new(
            NativeHomeAssistant::new(adapter),
        )))?;
        Ok(())
    }

    fn insert_google_chat(&mut self, config: GoogleChatConfig) -> HermesResult<()> {
        if !config.has_webhook_token() {
            return Err(HermesError::Config(
                "the native Google Chat loop requires GOOGLE_CHAT_WEBHOOK_TOKEN to authenticate callbacks"
                    .to_owned(),
            ));
        }
        config.register_redaction(&mut self.redaction)?;
        let adapter = GoogleChatAdapter::new(config, adapter_internal_secret())?;
        self.insert_push(NativePushAdapter::GoogleChat(Box::new(
            NativeGoogleChat::new(adapter),
        )))?;
        Ok(())
    }

    fn insert_google_chat_service_account(
        &mut self,
        config: GoogleChatConfig,
        service_account: GoogleChatServiceAccountConfig,
    ) -> HermesResult<()> {
        if !config.has_webhook_token() {
            return Err(HermesError::Config(
                "the native Google Chat loop requires GOOGLE_CHAT_WEBHOOK_TOKEN to authenticate callbacks"
                    .to_owned(),
            ));
        }
        config.register_redaction(&mut self.redaction)?;
        service_account.register_redaction(&mut self.redaction)?;
        let adapter = GoogleChatAdapter::from_service_account(
            config,
            service_account,
            adapter_internal_secret(),
        )?;
        self.insert_push(NativePushAdapter::GoogleChat(Box::new(
            NativeGoogleChat::new(adapter),
        )))?;
        Ok(())
    }

    /// Mount the Weixin loop with encrypted, `msg_signature`-authenticated
    /// callbacks only. Plain XML remains a separate legacy adapter opt-in.
    fn insert_weixin(&mut self, config: WeixinConfig) -> HermesResult<()> {
        if !config.has_callback_encryption_key() {
            return Err(HermesError::Config(
                "the native Weixin loop requires WEIXIN_ENCODING_AES_KEY to decrypt and authenticate callbacks"
                    .to_owned(),
            ));
        }
        config.register_redaction(&mut self.redaction)?;
        let adapter = WeixinAdapter::new(config, adapter_internal_secret())?;
        self.insert_push(NativePushAdapter::Weixin(Box::new(adapter)))?;
        Ok(())
    }

    /// Mount the QQ loop, enabling the Ed25519 challenge signing its opcode
    /// 13 validation callbacks require. The adapter's HMAC bridge secret is
    /// a per-process internal value because the loop always configures the
    /// Ed25519 verification path. A bare Ed25519 public key cannot sign
    /// challenge responses, so the signing seed itself is required.
    fn insert_qq(&mut self, config: QqConfig) -> HermesResult<()> {
        if !config.has_ed25519_seed() {
            return Err(HermesError::Config(
                "the native QQ loop requires QQ_ED25519_SEED to verify Ed25519 webhook signatures and answer opcode 13 validation challenges"
                    .to_owned(),
            ));
        }
        config.register_redaction(&mut self.redaction)?;
        let adapter = QqAdapter::new(
            config.with_validation_challenge(true),
            adapter_internal_secret(),
        )?;
        self.insert_push(NativePushAdapter::Qq(Box::new(adapter)))?;
        Ok(())
    }

    fn insert_push(&mut self, adapter: NativePushAdapter) -> HermesResult<()> {
        let platform = adapter.platform();
        if self.push.contains_key(&platform) {
            return Err(HermesError::Config(format!(
                "native {} push adapter is already mounted",
                platform.display_name()
            )));
        }
        self.push.insert(platform, adapter);
        Ok(())
    }

    /// Mount the Signal SSE polling loop with an explicit configuration.
    pub fn with_signal(mut self, config: SignalConfig) -> HermesResult<Self> {
        config.register_redaction(&mut self.redaction)?;
        let adapter = SignalAdapter::new_with_gateway_managed_pairing(config)?;
        self.insert_signal(SignalLoopConfig {
            adapter,
            max_events: SIGNAL_POLL_MAX_EVENTS,
            poll_timeout: SIGNAL_POLL_TIMEOUT,
        });
        Ok(self)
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

    /// Mount the native IMAP polling and SMTP delivery loop.
    pub fn with_email_mailbox(
        mut self,
        imap_config: ImapConfig,
        smtp_config: SmtpConfig,
    ) -> HermesResult<Self> {
        imap_config.register_redaction(&mut self.redaction)?;
        smtp_config.register_redaction(&mut self.redaction)?;
        let imap = ImapClient::new_with_gateway_managed_pairing(imap_config)?;
        let smtp = SmtpClient::new(smtp_config)?;
        self.insert_email_mailbox(EmailMailboxLoopConfig {
            imap,
            smtp,
            poll_interval: MAILBOX_POLL_INTERVAL,
        })?;
        Ok(self)
    }

    /// Mount the LINE Messaging API loop with an explicit configuration.
    pub fn with_line(mut self, config: LineConfig) -> HermesResult<Self> {
        self.insert_line(config)?;
        Ok(self)
    }

    /// Mount the BlueBubbles loop with an explicit configuration.
    pub fn with_bluebubbles(mut self, config: BlueBubblesConfig) -> HermesResult<Self> {
        self.insert_bluebubbles(config)?;
        Ok(self)
    }

    /// Mount the ntfy loop; `config` must carry the callback token.
    pub fn with_ntfy(mut self, config: NtfyConfig) -> HermesResult<Self> {
        self.insert_ntfy(config)?;
        Ok(self)
    }

    /// Mount the Home Assistant loop with an explicit configuration.
    pub fn with_home_assistant(mut self, config: HomeAssistantConfig) -> HermesResult<Self> {
        self.insert_home_assistant(config)?;
        Ok(self)
    }

    /// Mount the Google Chat loop with an explicit configuration; `config`
    /// must carry the callback verification token.
    pub fn with_google_chat(mut self, config: GoogleChatConfig) -> HermesResult<Self> {
        self.insert_google_chat(config)?;
        Ok(self)
    }

    /// Mount Google Chat with service-account-only outbound authentication.
    pub fn with_google_chat_service_account(
        mut self,
        config: GoogleChatConfig,
        service_account: GoogleChatServiceAccountConfig,
    ) -> HermesResult<Self> {
        self.insert_google_chat_service_account(config, service_account)?;
        Ok(self)
    }

    /// Mount the Weixin loop with an explicit configuration.
    pub fn with_weixin(mut self, config: WeixinConfig) -> HermesResult<Self> {
        self.insert_weixin(config)?;
        Ok(self)
    }

    /// Mount the QQ loop with an explicit configuration; `config` must carry
    /// the Ed25519 signing seed its webhook verification and opcode 13
    /// validation challenge replies are keyed by, not a bare public key.
    pub fn with_qq(mut self, config: QqConfig) -> HermesResult<Self> {
        self.insert_qq(config)?;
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

    /// Store provider event ids in a durable replay ledger at `path`.
    pub fn with_replay_ledger_path(mut self, path: PathBuf) -> Self {
        self.replay_ledger_path = Some(path);
        self
    }

    /// Mounted platforms in canonical order.
    pub fn platforms(&self) -> Vec<NativeLoopPlatform> {
        NativeLoopPlatform::ALL
            .into_iter()
            .filter(|platform| match platform {
                NativeLoopPlatform::Signal => self.signal.is_some(),
                NativeLoopPlatform::Irc => self.irc.is_some(),
                NativeLoopPlatform::Simplex => self.simplex.is_some(),
                NativeLoopPlatform::Email => {
                    self.email_mailbox.is_some() || self.push.contains_key(platform)
                }
                push => self.push.contains_key(push),
            })
            .collect()
    }

    /// Whether no loop is mounted.
    pub fn is_empty(&self) -> bool {
        self.signal.is_none()
            && self.irc.is_none()
            && self.simplex.is_none()
            && self.email_mailbox.is_none()
            && self.push.is_empty()
    }
}

fn secret_flag_enabled(secrets: &SecretScope, key: &str) -> bool {
    secrets.get(key).is_some_and(|value| {
        let trimmed = value.trim();
        trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
    })
}

fn any_secret_key(secrets: &SecretScope, keys: &[&str]) -> bool {
    keys.iter().any(|key| secrets.get(key).is_some())
}

fn google_chat_service_account_requested(secrets: &SecretScope) -> bool {
    any_secret_key(
        secrets,
        &[
            "GOOGLE_CHAT_SERVICE_ACCOUNT_EMAIL",
            "GOOGLE_CHAT_PRIVATE_KEY_PEM",
            "GOOGLE_CHAT_PRIVATE_KEY_ID",
            "GOOGLE_CHAT_TOKEN_URI",
        ],
    )
}

fn email_mailbox_requested(secrets: &SecretScope) -> bool {
    any_secret_key(
        secrets,
        &[
            "EMAIL_IMAP_HOST",
            "EMAIL_IMAP_PORT",
            "EMAIL_IMAP_USER",
            "EMAIL_IMAP_PASSWORD",
            "EMAIL_IMAP_MAILBOX",
            "EMAIL_SMTP_HOST",
            "EMAIL_SMTP_PORT",
            "EMAIL_SMTP_USER",
            "EMAIL_SMTP_PASSWORD",
            "EMAIL_SMTP_STARTTLS",
            "EMAIL_IMAP_AUTH_SERV_ID",
            "EMAIL_TRUST_UNAUTHENTICATED_MAILBOX_FROM",
        ],
    )
}

fn email_http_requested(secrets: &SecretScope) -> bool {
    any_secret_key(
        secrets,
        &["EMAIL_API_BASE", "EMAIL_API_KEY", "EMAIL_WEBHOOK_TOKEN"],
    )
}

fn native_optional_port(secrets: &SecretScope, key: &str) -> HermesResult<Option<u16>> {
    match secrets.get(key) {
        Some(raw) => raw
            .trim()
            .parse::<u16>()
            .ok()
            .filter(|port| *port > 0)
            .map(Some)
            .ok_or_else(|| {
                HermesError::Config(format!("{key} must be a TCP port between 1 and 65535"))
            }),
        None => Ok(None),
    }
}

fn signal_loop_from_secrets(secrets: &SecretScope) -> HermesResult<SignalLoopConfig> {
    if secrets.get("SIGNAL_WEBHOOK_TOKEN").is_some()
        && (secrets.get("SIGNAL_HTTP_URL").is_some() || secrets.get("SIGNAL_ACCOUNT").is_some())
    {
        return Err(HermesError::Config(
            "SIGNAL_WEBHOOK_TOKEN cannot be combined with SIGNAL_HTTP_URL or SIGNAL_ACCOUNT"
                .to_owned(),
        ));
    }
    let value = |key: &str| {
        secrets
            .get(key)
            .ok_or_else(|| HermesError::Config(format!("{key} is not set")))
    };
    let bearer = secrets.get("SIGNAL_BEARER_TOKEN");
    let basic_user = secrets.get("SIGNAL_BASIC_USER");
    let basic_pass = secrets.get("SIGNAL_BASIC_PASS");
    if bearer.is_some() && (basic_user.is_some() || basic_pass.is_some()) {
        return Err(HermesError::Config(
            "SIGNAL_BEARER_TOKEN cannot be combined with SIGNAL_BASIC_USER or SIGNAL_BASIC_PASS"
                .to_owned(),
        ));
    }
    let config = match (bearer, basic_user, basic_pass) {
        (Some(token), None, None) => SignalConfig::new_with_bearer_token(
            value("SIGNAL_HTTP_URL")?.as_str(),
            value("SIGNAL_ACCOUNT")?.as_str(),
            token.as_str(),
            false,
        )?,
        (None, Some(username), Some(password)) => SignalConfig::new_with_basic_auth(
            value("SIGNAL_HTTP_URL")?.as_str(),
            value("SIGNAL_ACCOUNT")?.as_str(),
            username.as_str(),
            password.as_str(),
            false,
        )?,
        (None, None, None) => SignalConfig::new(
            value("SIGNAL_HTTP_URL")?.as_str(),
            value("SIGNAL_ACCOUNT")?.as_str(),
        )?,
        _ => {
            return Err(HermesError::Config(
                "SIGNAL_BASIC_USER and SIGNAL_BASIC_PASS must be set together".to_owned(),
            ));
        }
    };
    let adapter = SignalAdapter::new_with_gateway_managed_pairing(config)?;
    Ok(SignalLoopConfig {
        adapter,
        max_events: SIGNAL_POLL_MAX_EVENTS,
        poll_timeout: SIGNAL_POLL_TIMEOUT,
    })
}

fn email_mailbox_from_secrets(secrets: &SecretScope) -> HermesResult<EmailMailboxLoopConfig> {
    if email_http_requested(secrets) {
        return Err(HermesError::Config(
            "EMAIL_API_BASE, EMAIL_API_KEY, and EMAIL_WEBHOOK_TOKEN cannot be combined with EMAIL_IMAP_HOST, EMAIL_IMAP_USER, EMAIL_IMAP_PASSWORD, EMAIL_SMTP_HOST, EMAIL_SMTP_USER, or EMAIL_SMTP_PASSWORD"
                .to_owned(),
        ));
    }
    let value = |key: &str| {
        secrets
            .get(key)
            .ok_or_else(|| HermesError::Config(format!("{key} is not set")))
    };
    let trust_from_header = secret_flag_enabled(secrets, "EMAIL_TRUST_FROM_HEADER");
    let authserv_id = secrets.get("EMAIL_IMAP_AUTH_SERV_ID");
    let allow_unauthenticated_from =
        secret_flag_enabled(secrets, "EMAIL_TRUST_UNAUTHENTICATED_MAILBOX_FROM");
    if authserv_id.is_some() == allow_unauthenticated_from {
        return Err(HermesError::Config(
            "Email mailbox requires exactly one of EMAIL_IMAP_AUTH_SERV_ID or the explicitly unsafe EMAIL_TRUST_UNAUTHENTICATED_MAILBOX_FROM=true"
                .to_owned(),
        ));
    }
    let mut imap_config = ImapConfig::new(
        value("EMAIL_IMAP_HOST")?.as_str(),
        value("EMAIL_IMAP_USER")?.as_str(),
        value("EMAIL_IMAP_PASSWORD")?.as_str(),
    )?
    .with_trust_from_header(trust_from_header);
    if let Some(authserv_id) = authserv_id {
        imap_config = imap_config.with_authserv_id(authserv_id.as_str())?;
    } else {
        imap_config = imap_config.with_allow_unauthenticated_from(true);
    }
    if let Some(port) = native_optional_port(secrets, "EMAIL_IMAP_PORT")? {
        imap_config = imap_config.with_port(port)?;
    }
    if let Some(mailbox) = secrets.get("EMAIL_IMAP_MAILBOX") {
        imap_config = imap_config.with_mailbox(mailbox.as_str())?;
    }
    let from_address = value("EMAIL_FROM_ADDRESS")?;
    let mut smtp_config = if secret_flag_enabled(secrets, "EMAIL_SMTP_STARTTLS") {
        SmtpConfig::new_starttls(
            value("EMAIL_SMTP_HOST")?.as_str(),
            value("EMAIL_SMTP_USER")?.as_str(),
            value("EMAIL_SMTP_PASSWORD")?.as_str(),
            from_address.as_str(),
        )?
    } else {
        SmtpConfig::new(
            value("EMAIL_SMTP_HOST")?.as_str(),
            value("EMAIL_SMTP_USER")?.as_str(),
            value("EMAIL_SMTP_PASSWORD")?.as_str(),
            from_address.as_str(),
        )?
    };
    if let Some(port) = native_optional_port(secrets, "EMAIL_SMTP_PORT")? {
        smtp_config = smtp_config.with_port(port)?;
    }
    let imap = ImapClient::new_with_gateway_managed_pairing(imap_config)?;
    let smtp = SmtpClient::new(smtp_config)?;
    Ok(EmailMailboxLoopConfig {
        imap,
        smtp,
        poll_interval: MAILBOX_POLL_INTERVAL,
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

struct ReplayLedgerState {
    path: Option<PathBuf>,
    ledger: DeliveryLedger,
    load_failed: bool,
}

/// Durable replay ledger for provider event identifiers delivered to native
/// loops. A configured path is loaded at startup and atomically persisted
/// before a newly claimed event runs; any load or persistence failure fails
/// closed so a replay cannot execute after a restart.
struct ReplayLedger {
    capacity: usize,
    state: Mutex<ReplayLedgerState>,
}

impl ReplayLedger {
    fn in_memory() -> Self {
        let ledger = DeliveryLedger::new();
        let capacity = ledger.capacity();
        Self {
            capacity,
            state: Mutex::new(ReplayLedgerState {
                path: None,
                ledger,
                load_failed: false,
            }),
        }
    }

    fn with_path(path: PathBuf, redaction: &SecretScope) -> Self {
        let state = match Self::read(&path) {
            Ok(ledger) => ReplayLedgerState {
                path: Some(path),
                ledger,
                load_failed: false,
            },
            Err(error) => {
                warn_replay_ledger_load(&error, redaction);
                ReplayLedgerState {
                    path: Some(path),
                    ledger: DeliveryLedger::new(),
                    load_failed: true,
                }
            }
        };
        let capacity = state.ledger.capacity();
        Self {
            capacity,
            state: Mutex::new(state),
        }
    }

    #[cfg(test)]
    fn with_capacity_for_test(path: PathBuf, capacity: usize) -> HermesResult<Self> {
        let ledger = DeliveryLedger::with_capacity(capacity)?;
        let capacity = ledger.capacity();
        Ok(Self {
            capacity,
            state: Mutex::new(ReplayLedgerState {
                path: Some(path),
                ledger,
                load_failed: false,
            }),
        })
    }

    fn configure_path(&self, path: PathBuf, redaction: &SecretScope) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.path.is_some() || state.load_failed {
            return;
        }
        match Self::read(&path) {
            Ok(ledger) => {
                state.path = Some(path);
                state.ledger = ledger;
            }
            Err(error) => {
                warn_replay_ledger_load(&error, redaction);
                state.path = Some(path);
                state.load_failed = true;
            }
        }
    }

    fn read(path: &StdPath) -> HermesResult<DeliveryLedger> {
        match crate::server::read_delivery_ledger_snapshot(path)? {
            Some(snapshot) => DeliveryLedger::from_json(&snapshot),
            None => Ok(DeliveryLedger::new()),
        }
    }

    fn claim(&self, platform: &str, event_id: &str) -> HermesResult<bool> {
        let event_id = event_id.trim();
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.load_failed {
            return Err(HermesError::Validation(
                "native replay ledger is unavailable".to_owned(),
            ));
        }
        if state.ledger.contains(platform, event_id) {
            return Ok(false);
        }
        let before_len = state.ledger.len();
        if before_len >= self.capacity {
            return Err(HermesError::Validation(
                "native replay ledger is full; refusing to evict prior replay ids".to_owned(),
            ));
        }
        let candidate =
            DeliveryLedger::from_json_with_capacity(&state.ledger.to_json()?, self.capacity)?;
        if candidate.len() != before_len {
            return Err(HermesError::Validation(
                "native replay ledger snapshot would drop prior replay ids".to_owned(),
            ));
        }
        if !candidate.claim(platform, event_id) {
            return Ok(false);
        }
        let snapshot = candidate.to_json()?;
        let reloaded = DeliveryLedger::from_json(&snapshot)?;
        if reloaded.len() != before_len + 1 || !reloaded.contains(platform, event_id) {
            return Err(HermesError::Validation(
                "native replay ledger snapshot would evict prior replay ids".to_owned(),
            ));
        }
        if let Some(path) = state.path.as_deref() {
            crate::server::write_delivery_ledger_atomic(path, snapshot.as_bytes())?;
        }
        state.ledger = candidate;
        Ok(true)
    }
}

fn warn_replay_ledger_load(error: &HermesError, redaction: &SecretScope) {
    let sanitized = Redactor::redact_text(&error.to_string(), Some(redaction));
    tracing::warn!(
        error = %sanitized,
        "failed to load native replay ledger; refusing native-loop callbacks with event ids"
    );
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum NativeDispatchOutcome {
    Handled(Option<String>),
    DroppedUnauthorized,
    Duplicate,
    Retryable,
}

struct NativeDispatcher {
    handler: Arc<dyn NativeTurnHandler>,
    senders: NativeSenderPolicy,
    turn_permits: Arc<Semaphore>,
    redaction: Arc<SecretScope>,
    replay: Arc<ReplayLedger>,
}

impl NativeDispatcher {
    /// Authorize and run one inbound message for a push or socket caller.
    async fn dispatch(&self, turn: &NativeInboundTurn) -> Option<String> {
        match self.dispatch_polled(turn).await {
            NativeDispatchOutcome::Handled(reply) => reply,
            NativeDispatchOutcome::Retryable => Some(NATIVE_BUSY_NOTICE.to_owned()),
            NativeDispatchOutcome::DroppedUnauthorized | NativeDispatchOutcome::Duplicate => None,
        }
    }

    /// Run one polled message without consuming replay state before capacity.
    async fn dispatch_polled(&self, turn: &NativeInboundTurn) -> NativeDispatchOutcome {
        let action = control_action(&turn.text);
        if let ControlAction::Pair(code) = &action {
            return NativeDispatchOutcome::Handled(Some(
                self.senders
                    .pair(turn.platform, &turn.sender_id, code)
                    .to_owned(),
            ));
        }
        if !self.senders.is_authorized(turn.platform, &turn.sender_id) {
            tracing::debug!(
                platform = turn.platform.slug(),
                "dropping a native-loop message from an unpaired sender"
            );
            return NativeDispatchOutcome::DroppedUnauthorized;
        }
        let _permit = if matches!(action, ControlAction::None | ControlAction::Discard) {
            let Ok(permit) = Arc::clone(&self.turn_permits).try_acquire_owned() else {
                return NativeDispatchOutcome::Retryable;
            };
            Some(permit)
        } else {
            None
        };
        if let Some(event_id) = turn.event_id.as_deref() {
            match self.replay.claim(turn.platform.slug(), event_id) {
                Ok(true) => {}
                Ok(false) => {
                    tracing::debug!(
                        platform = turn.platform.slug(),
                        "dropping a replayed native-loop callback"
                    );
                    return NativeDispatchOutcome::Duplicate;
                }
                Err(error) => {
                    tracing::warn!(
                        platform = turn.platform.slug(),
                        error = %self.redact_log(&error.to_string()),
                        "deferring native-loop callback without a durable replay ledger"
                    );
                    return NativeDispatchOutcome::Retryable;
                }
            }
        }
        let reply = match self.handler.handle_turn(turn).await {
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
        };
        NativeDispatchOutcome::Handled(reply)
    }

    fn redact_log(&self, text: &str) -> String {
        Redactor::redact_text(text, Some(self.redaction.as_ref()))
    }
}

/// A mounted set of native loops, ready to run beside the gateway server.
pub struct NativeLoopSupervisor {
    dispatcher: Arc<NativeDispatcher>,
    signal: Option<SignalLoopConfig>,
    irc: Option<IrcLoopConfig>,
    simplex: Option<SimplexLoopConfig>,
    email_mailbox: Option<EmailMailboxLoopConfig>,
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
        if senders.allow_from.is_empty()
            && crate::server::allowlist_startup_reminder_needed(
                platforms.iter().map(|platform| platform.slug()),
            )
        {
            tracing::warn!(
                "native messaging platforms have no sender allowlist entries; pair authorized users or set allow_from"
            );
        }
        let NativeLoopConfig {
            signal,
            irc,
            simplex,
            email_mailbox,
            push,
            redaction,
            replay_ledger_path,
        } = config;
        let redaction = Arc::new(redaction);
        let replay = match replay_ledger_path {
            Some(path) => ReplayLedger::with_path(path, &redaction),
            None => ReplayLedger::in_memory(),
        };
        let dispatcher = Arc::new(NativeDispatcher {
            handler,
            senders,
            turn_permits: Arc::new(Semaphore::new(MAX_CONCURRENT_NATIVE_TURNS)),
            redaction: Arc::clone(&redaction),
            replay: Arc::new(replay),
        });
        let mut endpoints = BTreeMap::new();
        let mut push_loops = Vec::new();
        for (platform, adapter) in push {
            let adapter = Arc::new(adapter);
            let (sender, receiver) = mpsc::channel(NATIVE_INGRESS_QUEUE_CAPACITY);
            endpoints.insert(
                platform.slug(),
                NativePushEndpoint::new(Arc::clone(&adapter), sender),
            );
            push_loops.push(NativePushLoop {
                adapter,
                queue: receiver,
            });
        }
        let ingress = (!endpoints.is_empty()).then(|| {
            native_ingress_router(NativeIngressState {
                endpoints: Arc::new(endpoints),
                senders: dispatcher.senders.clone(),
            })
        });
        Self {
            dispatcher,
            signal,
            irc,
            simplex,
            email_mailbox,
            push_loops,
            ingress,
            platforms,
        }
    }

    /// Use a durable replay ledger at `path` unless one is already configured.
    pub fn with_replay_ledger_path(self, path: PathBuf) -> Self {
        self.dispatcher
            .replay
            .configure_path(path, &self.dispatcher.redaction);
        self
    }

    pub(crate) fn with_default_replay_ledger_home(self, home: Option<&StdPath>) -> Self {
        if let Some(home) = home {
            self.with_replay_ledger_path(home.join(NATIVE_REPLAY_LEDGER_FILENAME))
        } else {
            self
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
            signal,
            irc,
            simplex,
            email_mailbox,
            push_loops,
            platforms,
            ..
        } = self;
        let (stop_sender, stop_receiver) = watch::channel(false);
        let mut loops: JoinSet<(NativeLoopPlatform, HermesResult<()>)> = JoinSet::new();
        if let Some(config) = signal {
            let dispatcher = Arc::clone(&dispatcher);
            let stop = stop_receiver.clone();
            loops.spawn(async move {
                let outcome = run_signal_loop(config, dispatcher, stop).await;
                (NativeLoopPlatform::Signal, outcome)
            });
        }
        if let Some(config) = email_mailbox {
            let dispatcher = Arc::clone(&dispatcher);
            let stop = stop_receiver.clone();
            loops.spawn(async move {
                let outcome = run_email_mailbox_loop(config, dispatcher, stop).await;
                (NativeLoopPlatform::Email, outcome)
            });
        }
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
    native_poll_sleep(shutdown, wait).await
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

async fn native_poll_sleep(shutdown: &mut watch::Receiver<bool>, wait: Duration) -> bool {
    tokio::select! {
        biased;
        () = wait_for_native_shutdown(shutdown) => false,
        () = tokio::time::sleep(wait) => true,
    }
}

async fn run_signal_loop(
    config: SignalLoopConfig,
    dispatcher: Arc<NativeDispatcher>,
    mut shutdown: watch::Receiver<bool>,
) -> HermesResult<()> {
    let mut last_event_id: Option<String> = None;
    let mut delay = NATIVE_RECONNECT_INITIAL_DELAY;
    loop {
        let polled = tokio::select! {
            biased;
            () = wait_for_native_shutdown(&mut shutdown) => return Ok(()),
            result = config.adapter.poll_sse_batch(
                config.max_events,
                config.poll_timeout,
                last_event_id.as_deref(),
            ) => result,
        };
        let batch = match polled {
            Ok(batch) => batch,
            Err(error) => {
                if matches!(&error, HermesError::Validation(_)) && last_event_id.is_some() {
                    last_event_id = None;
                }
                tracing::warn!(
                    platform = "signal",
                    error = %dispatcher.redact_log(&error.to_string()),
                    "Signal SSE poll failed; retrying"
                );
                if !native_backoff(&mut shutdown, &mut delay).await {
                    return Ok(());
                }
                continue;
            }
        };
        let batch_cursor = batch.last_event_id.clone();
        let mut pending_frame_id: Option<String> = None;
        let mut made_progress = false;
        let mut retryable = false;
        for envelope in batch.envelopes {
            let sse_id = envelope.sse_id.clone();
            if pending_frame_id.as_deref() != sse_id.as_deref()
                && let Some(done_id) = pending_frame_id.take()
            {
                last_event_id = Some(done_id);
            }
            let turn =
                NativeInboundTurn::from_inbound(NativeLoopPlatform::Signal, envelope.message)
                    .with_event_id(envelope.event_id);
            let outcome = tokio::select! {
                biased;
                () = wait_for_native_shutdown(&mut shutdown) => return Ok(()),
                outcome = dispatcher.dispatch_polled(&turn) => outcome,
            };
            let reply = match outcome {
                NativeDispatchOutcome::Handled(reply) => {
                    made_progress = true;
                    reply
                }
                NativeDispatchOutcome::DroppedUnauthorized | NativeDispatchOutcome::Duplicate => {
                    None
                }
                NativeDispatchOutcome::Retryable => {
                    retryable = true;
                    break;
                }
            };
            if let Some(reply) = reply {
                let outbound =
                    OutboundMessage::new(NativeLoopPlatform::Signal.slug(), turn.channel_id, reply);
                let sent = tokio::select! {
                    biased;
                    () = wait_for_native_shutdown(&mut shutdown) => return Ok(()),
                    result = config.adapter.send(outbound) => result,
                };
                if let Err(error) = sent {
                    tracing::warn!(
                        platform = "signal",
                        error = %dispatcher.redact_log(&error.to_string()),
                        "native-loop reply delivery failed"
                    );
                }
            }
            if let Some(id) = sse_id {
                pending_frame_id = Some(id);
            }
        }
        if retryable {
            if !native_backoff(&mut shutdown, &mut delay).await {
                return Ok(());
            }
            continue;
        }
        if let Some(done_id) = pending_frame_id {
            last_event_id = Some(done_id);
        }
        if let Some(cursor) = batch_cursor {
            last_event_id = Some(cursor);
        }
        delay = NATIVE_RECONNECT_INITIAL_DELAY;
        if !made_progress && !native_poll_sleep(&mut shutdown, NATIVE_POLL_IDLE_DELAY).await {
            return Ok(());
        }
    }
}

async fn run_email_mailbox_loop(
    config: EmailMailboxLoopConfig,
    dispatcher: Arc<NativeDispatcher>,
    mut shutdown: watch::Receiver<bool>,
) -> HermesResult<()> {
    let mut delay = NATIVE_RECONNECT_INITIAL_DELAY;
    loop {
        let polled = tokio::select! {
            biased;
            () = wait_for_native_shutdown(&mut shutdown) => return Ok(()),
            result = config.imap.poll_unseen_without_marking_seen() => result,
        };
        let messages = match polled {
            Ok(messages) => messages,
            Err(error) => {
                tracing::warn!(
                    platform = "email",
                    error = %dispatcher.redact_log(&error.to_string()),
                    "IMAP mailbox poll failed; retrying"
                );
                if !native_backoff(&mut shutdown, &mut delay).await {
                    return Ok(());
                }
                continue;
            }
        };
        let mut made_progress = false;
        let mut retryable = false;
        for message in messages {
            let uid = message.uid;
            let turn =
                NativeInboundTurn::from_inbound(NativeLoopPlatform::Email, message.inbound.clone())
                    .with_event_id(message.event_id.clone());
            let outcome = tokio::select! {
                biased;
                () = wait_for_native_shutdown(&mut shutdown) => return Ok(()),
                outcome = dispatcher.dispatch_polled(&turn) => outcome,
            };
            let (accepted, reply) = match outcome {
                NativeDispatchOutcome::Handled(reply) => {
                    made_progress = true;
                    (true, reply)
                }
                NativeDispatchOutcome::Duplicate => (true, None),
                NativeDispatchOutcome::DroppedUnauthorized => (false, None),
                NativeDispatchOutcome::Retryable => {
                    retryable = true;
                    break;
                }
            };
            if let Some(reply) = reply {
                match smtp_reply(&message.rfc5322, &reply) {
                    Ok(outbound) => {
                        let sent = tokio::select! {
                            biased;
                            () = wait_for_native_shutdown(&mut shutdown) => return Ok(()),
                            result = config.smtp.send(&outbound) => result,
                        };
                        if let Err(error) = sent {
                            tracing::warn!(
                                platform = "email",
                                error = %dispatcher.redact_log(&error.to_string()),
                                "native-loop reply delivery failed"
                            );
                        }
                    }
                    Err(error) => {
                        tracing::warn!(
                            platform = "email",
                            error = %dispatcher.redact_log(&error.to_string()),
                            "native email reply failed validation"
                        );
                    }
                }
            }
            if accepted {
                let uids = [uid];
                let marked = tokio::select! {
                    biased;
                    () = wait_for_native_shutdown(&mut shutdown) => return Ok(()),
                    result = config.imap.mark_seen_for_uidvalidity(message.uidvalidity, &uids) => result,
                };
                match marked {
                    Ok(true) => {}
                    Ok(false) => {
                        retryable = true;
                        break;
                    }
                    Err(error) => {
                        tracing::warn!(
                            platform = "email",
                            error = %dispatcher.redact_log(&error.to_string()),
                            "IMAP mailbox seen update failed; retrying"
                        );
                        retryable = true;
                        break;
                    }
                }
            }
        }
        if retryable {
            if !native_backoff(&mut shutdown, &mut delay).await {
                return Ok(());
            }
            continue;
        }
        delay = NATIVE_RECONNECT_INITIAL_DELAY;
        if !made_progress && !native_poll_sleep(&mut shutdown, config.poll_interval).await {
            return Ok(());
        }
    }
}

fn smtp_reply(message: &EmailRfc5322Message, text: &str) -> HermesResult<SmtpMessage> {
    let mut reply = SmtpMessage::new(&message.from, text)?;
    if let Some(subject) = message.reply_subject() {
        reply = reply.with_subject(subject)?;
    }
    if let Some(message_id) = message.message_id.as_deref() {
        reply = reply.with_in_reply_to(message_id)?;
    }
    let references = message.reply_references();
    if !references.is_empty() {
        reply = reply.with_references(references)?;
    }
    Ok(reply)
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
    Validation(Value),
    Items(Vec<NativePushItem>),
    /// One verified vendor callback plus its deferred replay commit.
    Callback(NativeCallbackIngress),
}

/// One verified vendor callback whose items queue behind a deferred replay
/// commit.
struct NativeCallbackIngress {
    items: Vec<NativePushItem>,
    replay: NativeCallbackReplay,
}

/// Replay data held outside the cache until admission completes.
enum NativeCallbackReplay {
    /// Strong gateway digest plus any adapter-owned in-flight reservation.
    Signed {
        digest: [u8; 32],
        adapter: NativeSignedAdapterReplay,
    },
    /// A QQ `(timestamp, body, signature)` replay reservation.
    Qq(QqCallbackReplay),
}

enum NativeSignedAdapterReplay {
    DingTalk,
    Feishu(FeishuCallbackReplay),
    Wecom,
    Weixin(WeixinCallbackReplay),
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

fn webhook_parse_rejection(error: hermes_platforms::webhook::WebhookParseError) -> NativeRejection {
    NativeRejection::new(StatusCode::BAD_REQUEST, error.message())
}

fn text_item(platform: NativeLoopPlatform, turn: NativeInboundTurn) -> NativePushItem {
    let target = match platform {
        NativeLoopPlatform::Wecom => format!("touser:{}", turn.sender_id),
        NativeLoopPlatform::Weixin => turn.sender_id.clone(),
        _ => turn.channel_id.clone(),
    };
    NativePushItem {
        turn,
        reply: NativeReplyTarget::Text(target),
    }
}

fn text_items(platform: NativeLoopPlatform, messages: Vec<InboundMessage>) -> Vec<NativePushItem> {
    messages
        .into_iter()
        .map(|message| text_item(platform, NativeInboundTurn::from_inbound(platform, message)))
        .collect()
}

/// Convert authenticated inbound webhook records, preserving the provider
/// event identifier used for replay rejection.
fn webhook_items(
    platform: NativeLoopPlatform,
    messages: Vec<hermes_platforms::webhook::InboundWebhook>,
) -> Vec<NativePushItem> {
    messages
        .into_iter()
        .filter_map(|message| {
            let event_id = message.event_id.clone()?;
            let inbound = message.into_inbound_message(platform.slug())?;
            Some(text_item(
                platform,
                NativeInboundTurn::from_inbound(platform, inbound).with_event_id(event_id),
            ))
        })
        .collect()
}

/// Convert authenticated Google Chat webhooks, preserving the payload's
/// `DIRECT_MESSAGE` classification for session isolation and approvals.
fn google_chat_items(
    messages: Vec<hermes_platforms::webhook::InboundWebhook>,
) -> Vec<NativePushItem> {
    messages
        .into_iter()
        .filter_map(|message| {
            let event_id = message.event_id.clone()?;
            let chat_type = if message.chat_type.as_deref() == Some("dm") {
                "dm"
            } else {
                "group"
            };
            let inbound = message.into_inbound_message(NativeLoopPlatform::GoogleChat.slug())?;
            let mut turn = NativeInboundTurn::from_inbound(NativeLoopPlatform::GoogleChat, inbound)
                .with_event_id(event_id);
            turn.chat_type = chat_type;
            turn.session_id = webhook_session(
                turn.platform.slug(),
                &turn.sender_id,
                Some(&turn.channel_id),
                Some(chat_type),
            );
            turn.approval_audience = ApprovalAudience::for_chat_type(chat_type)
                .with_requester(turn.sender_id.clone(), None);
            let reply = NativeReplyTarget::Text(turn.channel_id.clone());
            Some(NativePushItem { turn, reply })
        })
        .collect()
}

/// Convert verified Weixin XML messages. `MsgId` scopes the ledger event id;
/// callbacks without one use the verified callback's deterministic digest.
fn weixin_items(
    messages: Vec<InboundMessage>,
    message_id: Option<&str>,
    replay_event_id: &str,
) -> Vec<NativePushItem> {
    messages
        .into_iter()
        .filter_map(|message| {
            let account = message.channel_id.clone();
            let event_id =
                scoped_message_event_id(&account, message_id.unwrap_or(replay_event_id))?;
            let turn = NativeInboundTurn::from_inbound(NativeLoopPlatform::Weixin, message)
                .with_event_id(event_id);
            let target = turn.sender_id.clone();
            Some(NativePushItem {
                turn,
                reply: NativeReplyTarget::Text(target),
            })
        })
        .collect()
}

/// Length-prefix a message event id by its account scope so distinct accounts
/// cannot collide by concatenation.
fn scoped_message_event_id(account: &str, message_id: &str) -> Option<String> {
    let event_id = format!("{}:{account}:{message_id}", account.len());
    (event_id.len() <= 256 && !event_id.chars().any(char::is_control)).then_some(event_id)
}

/// Convert verified WeCom XML messages. `MsgId` scopes the durable ledger
/// event id when the vendor supplies one.
fn wecom_items(messages: Vec<InboundMessage>, message_id: Option<&str>) -> Vec<NativePushItem> {
    messages
        .into_iter()
        .map(|message| {
            let event_id = message_id
                .and_then(|message_id| scoped_message_event_id(&message.channel_id, message_id));
            let mut turn = NativeInboundTurn::from_inbound(NativeLoopPlatform::Wecom, message);
            if let Some(event_id) = event_id {
                turn = turn.with_event_id(event_id);
            }
            let target = format!("touser:{}", turn.sender_id);
            NativePushItem {
                turn,
                reply: NativeReplyTarget::Text(target),
            }
        })
        .collect()
}

fn sms_items(platform: NativeLoopPlatform, messages: Vec<SmsInbound>) -> Vec<NativePushItem> {
    messages
        .into_iter()
        .map(|message| {
            text_item(
                platform,
                NativeInboundTurn::from_sms_inbound(platform, message),
            )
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
    #[allow(clippy::too_many_lines)]
    fn accept(
        &self,
        headers: &HeaderMap,
        query: &HashMap<String, String>,
        body: &[u8],
    ) -> Result<NativeIngress, NativeRejection> {
        let platform = self.platform();
        match self {
            Self::DingTalk(adapter) => {
                let timestamp = header_text(headers, "timestamp");
                let signature = header_text(headers, "sign");
                if !native_timestamp_precision_valid(platform, timestamp)
                    || !adapter.verify_webhook_signature(timestamp, signature)
                {
                    return Err(NativeRejection::unauthorized());
                }
                let Some(digest) =
                    native_body_independent_replay_key(platform, timestamp, signature)
                else {
                    return Err(NativeRejection::unauthorized());
                };
                let payload = parse_json_body(body)?;
                let messages = adapter
                    .parse_inbound_events(&payload)
                    .map_err(|error| NativeRejection::from_error(&error))?;
                Ok(NativeIngress::Callback(NativeCallbackIngress {
                    items: text_items(platform, messages),
                    replay: NativeCallbackReplay::Signed {
                        digest,
                        adapter: NativeSignedAdapterReplay::DingTalk,
                    },
                }))
            }
            Self::Feishu(adapter) => {
                let timestamp = header_text(headers, "x-lark-request-timestamp");
                let nonce = header_text(headers, "x-lark-request-nonce");
                let signature = header_text(headers, "x-lark-signature");
                if !native_timestamp_precision_valid(platform, timestamp) {
                    return Err(NativeRejection::unauthorized());
                }
                match adapter.check_and_parse_webhook(body, timestamp, nonce, signature) {
                    Ok(FeishuReservedWebhook::Challenge(challenge)) => {
                        Ok(NativeIngress::Challenge(challenge))
                    }
                    Ok(FeishuReservedWebhook::Reserved { messages, replay }) => {
                        let Some(digest) =
                            native_signed_replay_key(platform, timestamp, nonce, signature, body)
                        else {
                            return Err(NativeRejection::unauthorized());
                        };
                        Ok(NativeIngress::Callback(NativeCallbackIngress {
                            items: text_items(platform, messages),
                            replay: NativeCallbackReplay::Signed {
                                digest,
                                adapter: NativeSignedAdapterReplay::Feishu(replay),
                            },
                        }))
                    }
                    Err(error) => Err(NativeRejection::from_error(&error)),
                }
            }
            Self::Wecom(wecom) => {
                let field = |name: &str| query.get(name).map_or("", String::as_str);
                let (timestamp, nonce, signature) =
                    (field("timestamp"), field("nonce"), field("msg_signature"));
                if !native_timestamp_precision_valid(platform, timestamp) {
                    return Err(NativeRejection::unauthorized());
                }
                if wecom.adapter.config().has_encoding_aes_key() {
                    let envelope = wecom
                        .adapter
                        .check_encrypted_webhook_envelope(body, timestamp, nonce, signature)
                        .map_err(|error| NativeRejection::from_error(&error))?;
                    let Some(digest) =
                        native_signed_replay_key(platform, timestamp, nonce, signature, body)
                    else {
                        return Err(NativeRejection::unauthorized());
                    };
                    let (messages, message_id) = wecom
                        .adapter
                        .decrypt_encrypted_webhook_xml(&envelope)
                        .map_err(|error| NativeRejection::from_error(&error))?;
                    return Ok(NativeIngress::Callback(NativeCallbackIngress {
                        items: wecom_items(messages, message_id.as_deref()),
                        replay: NativeCallbackReplay::Signed {
                            digest,
                            adapter: NativeSignedAdapterReplay::Wecom,
                        },
                    }));
                }
                let text =
                    std::str::from_utf8(body).map_err(|_| NativeRejection::malformed_json())?;
                if !wecom.verify_unencrypted_callback(timestamp, nonce, text, signature) {
                    return Err(NativeRejection::unauthorized());
                }
                let Some(digest) =
                    native_signed_replay_key(platform, timestamp, nonce, signature, body)
                else {
                    return Err(NativeRejection::unauthorized());
                };
                let messages = wecom
                    .adapter
                    .parse_inbound_events(&parse_json_body(body)?)
                    .map_err(|error| NativeRejection::from_error(&error))?;
                Ok(NativeIngress::Callback(NativeCallbackIngress {
                    items: text_items(platform, messages),
                    replay: NativeCallbackReplay::Signed {
                        digest,
                        adapter: NativeSignedAdapterReplay::Wecom,
                    },
                }))
            }
            Self::Sms(adapter) => {
                let messages = adapter
                    .parse_verified_webhook_form_with_event_id(
                        body,
                        header_text(headers, SMS_SIGNATURE_HEADER),
                    )
                    .map_err(|error| NativeRejection::from_error(&error))?;
                Ok(NativeIngress::Items(sms_items(platform, messages)))
            }
            Self::Email(adapter) => Self::accept_email(adapter, headers, body),
            Self::GoogleChat(google_chat) => Self::accept_google_chat(google_chat, headers, body),
            Self::Weixin(weixin) => Self::accept_weixin(weixin, query, body),
            Self::Qq(qq) => Self::accept_qq(qq, headers, body),
            Self::Line(line) => {
                if !line
                    .adapter
                    .verify_webhook_signature(body, header_text(headers, "x-line-signature"))
                {
                    return Err(NativeRejection::unauthorized());
                }
                let messages =
                    hermes_platforms::line::parse_gateway_webhook(&parse_json_body(body)?)
                        .map_err(webhook_parse_rejection)?;
                Ok(NativeIngress::Items(webhook_items(platform, messages)))
            }
            Self::BlueBubbles(bluebubbles) => {
                if !bluebubbles
                    .adapter
                    .verify_webhook_secret(header_text(headers, "x-bluebubbles-password"))
                {
                    return Err(NativeRejection::unauthorized());
                }
                let messages =
                    hermes_platforms::bluebubbles::parse_gateway_webhook(&parse_json_body(body)?)
                        .map_err(webhook_parse_rejection)?;
                Ok(NativeIngress::Items(webhook_items(platform, messages)))
            }
            Self::Ntfy(ntfy) => {
                let Some(token) = bearer_token(headers) else {
                    return Err(NativeRejection::unauthorized());
                };
                if !ntfy.adapter.verify_webhook_token(token) {
                    return Err(NativeRejection::unauthorized());
                }
                let messages =
                    hermes_platforms::ntfy::parse_gateway_webhook(&parse_json_body(body)?)
                        .map_err(webhook_parse_rejection)?;
                Ok(NativeIngress::Items(webhook_items(platform, messages)))
            }
            Self::HomeAssistant(home_assistant) => {
                let Some(token) = bearer_token(headers) else {
                    return Err(NativeRejection::unauthorized());
                };
                if !home_assistant.adapter.verify_webhook_secret(token) {
                    return Err(NativeRejection::unauthorized());
                }
                let messages = hermes_platforms::home_assistant::parse_gateway_webhook(
                    &parse_json_body(body)?,
                )
                .map_err(webhook_parse_rejection)?;
                Ok(NativeIngress::Items(webhook_items(platform, messages)))
            }
        }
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

    /// Verify a Google Chat bearer credential in constant time before the
    /// payload is parsed, so unauthenticated callers cannot trigger JSON
    /// parsing or body deserialization. Authenticated callbacks keep their
    /// payload's direct-message classification and provider event ids.
    fn accept_google_chat(
        google_chat: &NativeGoogleChat,
        headers: &HeaderMap,
        body: &[u8],
    ) -> Result<NativeIngress, NativeRejection> {
        let authorized = bearer_token(headers)
            .is_some_and(|token| google_chat.adapter.verify_webhook_token(token));
        if !authorized {
            return Err(NativeRejection::unauthorized());
        }
        let payload = parse_json_body(body)?;
        let messages = hermes_platforms::google_chat::parse_gateway_webhook(&payload)
            .map_err(webhook_parse_rejection)?;
        Ok(NativeIngress::Items(google_chat_items(messages)))
    }

    /// Verify `msg_signature` over `<Encrypt>`, decrypt the inner XML, and
    /// reserve replay state until sender and queue admission complete.
    fn accept_weixin(
        weixin: &WeixinAdapter,
        query: &HashMap<String, String>,
        body: &[u8],
    ) -> Result<NativeIngress, NativeRejection> {
        let field = |name: &str| query.get(name).map_or("", String::as_str);
        let timestamp = field("timestamp");
        let nonce = field("nonce");
        let signature = field("msg_signature");
        if !native_timestamp_precision_valid(NativeLoopPlatform::Weixin, timestamp)
            || signature.is_empty()
        {
            return Err(NativeRejection::unauthorized());
        }
        let (messages, message_id, replay) = weixin
            .check_and_parse_encrypted_webhook_xml(body, timestamp, nonce, signature)
            .map_err(|error| NativeRejection::from_error(&error))?;
        let Some(digest) = native_signed_replay_key(
            NativeLoopPlatform::Weixin,
            timestamp,
            nonce,
            signature,
            body,
        ) else {
            return Err(NativeRejection::unauthorized());
        };
        let replay_event_id = hex::encode(digest);
        Ok(NativeIngress::Callback(NativeCallbackIngress {
            items: weixin_items(messages, message_id.as_deref(), &replay_event_id),
            replay: NativeCallbackReplay::Signed {
                digest,
                adapter: NativeSignedAdapterReplay::Weixin(replay),
            },
        }))
    }

    /// Verify a QQ Bot Ed25519 signature over the timestamp and raw body
    /// before anything is parsed, then answer opcode 13 validation events
    /// with an Ed25519-signed challenge. The callback's replay commit is
    /// deferred until its items clear sender authorization and ingress
    /// admission.
    fn accept_qq(
        qq: &QqAdapter,
        headers: &HeaderMap,
        body: &[u8],
    ) -> Result<NativeIngress, NativeRejection> {
        let timestamp = header_text(headers, "x-signature-timestamp");
        let signature = header_text(headers, "x-signature-ed25519");
        let Some(replay) = qq.check_webhook_signature(timestamp, body, signature) else {
            return Err(NativeRejection::unauthorized());
        };
        let payload = parse_json_body(body)?;
        match qq.handle_validation_event(&payload) {
            Ok(Some(challenge)) => return Ok(NativeIngress::Validation(challenge)),
            Ok(None) => {}
            Err(error) => return Err(NativeRejection::from_error(&error)),
        }
        let messages = hermes_platforms::qq::parse_gateway_webhook(&payload)
            .map_err(webhook_parse_rejection)?;
        Ok(NativeIngress::Callback(NativeCallbackIngress {
            items: webhook_items(NativeLoopPlatform::Qq, messages),
            replay: NativeCallbackReplay::Qq(replay),
        }))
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
            (Self::GoogleChat(google_chat), NativeReplyTarget::Text(target)) => {
                google_chat.adapter.send_message(target, text, None).await
            }
            (Self::Line(line), NativeReplyTarget::Text(target)) => {
                line.adapter.send_message(target, text).await
            }
            (Self::BlueBubbles(bluebubbles), NativeReplyTarget::Text(target)) => {
                bluebubbles.adapter.send_message(target, text).await
            }
            (Self::Ntfy(ntfy), NativeReplyTarget::Text(target)) => {
                ntfy.adapter.send_message(target, text).await
            }
            (Self::Weixin(weixin), NativeReplyTarget::Text(target)) => {
                weixin.send_message(target, text).await
            }
            (Self::Qq(qq), NativeReplyTarget::Text(target)) => qq.send_message(target, text).await,
            (Self::HomeAssistant(home_assistant), NativeReplyTarget::Text(target)) => {
                home_assistant.adapter.send_message(target, text).await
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
    signed_replay: Arc<Mutex<NativeSignedReplayCache>>,
}

impl NativePushEndpoint {
    fn new(adapter: Arc<NativePushAdapter>, queue: mpsc::Sender<NativePushItem>) -> Self {
        let ttl = native_signed_replay_ttl(adapter.platform());
        Self {
            adapter,
            queue,
            signed_replay: Arc::new(Mutex::new(NativeSignedReplayCache::new(ttl))),
        }
    }

    fn commit_callback_replay(&self, replay: NativeCallbackReplay) -> bool {
        match replay {
            NativeCallbackReplay::Signed { digest, adapter } => {
                if !lock_native_signed_replay_cache(&self.signed_replay).commit(digest) {
                    return false;
                }
                self.adapter.commit_signed_adapter_replay(adapter);
                true
            }
            NativeCallbackReplay::Qq(replay) => {
                let NativePushAdapter::Qq(qq) = self.adapter.as_ref() else {
                    return false;
                };
                qq.commit_callback_replay(&replay);
                true
            }
        }
    }
}

#[derive(Clone)]
struct NativeIngressState {
    endpoints: Arc<BTreeMap<&'static str, NativePushEndpoint>>,
    senders: NativeSenderPolicy,
}

fn native_ingress_router(state: NativeIngressState) -> Router {
    Router::new()
        .route(
            "/native/webhooks/{platform}",
            post(native_webhook).get(native_webhook_challenge),
        )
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

/// Answer a platform's URL-verification GET challenge. Weixin and WeCom carry
/// one; every other mounted loop rejects the request.
async fn native_webhook_challenge(
    State(state): State<NativeIngressState>,
    Path(platform): Path<String>,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    let Some(endpoint) = state.endpoints.get(platform.as_str()) else {
        return native_error(StatusCode::NOT_FOUND, "Native platform loop is not mounted");
    };
    match endpoint.adapter.accept_challenge(&query) {
        Some(Ok(echostr)) => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            echostr,
        )
            .into_response(),
        Some(Err(rejection)) => native_error(rejection.status, rejection.message),
        None => native_error(
            StatusCode::METHOD_NOT_ALLOWED,
            "Native platform loop has no URL-verification challenge",
        ),
    }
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
    let (items, callback_replay) = match endpoint.adapter.accept(&headers, &query, &body) {
        Ok(NativeIngress::Challenge(challenge)) => {
            return (StatusCode::OK, Json(json!({ "challenge": challenge }))).into_response();
        }
        Ok(NativeIngress::Validation(challenge)) => {
            return (StatusCode::OK, Json(challenge)).into_response();
        }
        Ok(NativeIngress::Items(items)) => (items, None),
        Ok(NativeIngress::Callback(callback)) => (callback.items, Some(callback.replay)),
        Err(rejection) => return native_error(rejection.status, rejection.message),
    };
    let parsed = items.len();
    if parsed > NATIVE_INGRESS_QUEUE_CAPACITY {
        return native_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Native platform webhook batch exceeds the intake limit",
        );
    }
    let mut replay_items = Vec::new();
    let mut pairing_items = Vec::new();
    for item in items {
        if state
            .senders
            .is_authorized(item.turn.platform, &item.turn.sender_id)
        {
            replay_items.push(item);
        } else if matches!(control_action(&item.turn.text), ControlAction::Pair(_)) {
            // Pairing admission stays on the bounded ingress queue but cannot
            // claim shared replay capacity until the gate accepts the code.
            pairing_items.push(item);
        } else {
            tracing::debug!(
                platform = item.turn.platform.slug(),
                "dropping a native-loop callback from an unauthorized sender before replay claim"
            );
        }
    }
    let accepted = replay_items.len().saturating_add(pairing_items.len());
    if accepted > 0 {
        match endpoint.queue.try_reserve_many(accepted) {
            Ok(permits) => {
                if !endpoint.adapter.claim_ingress_replay(&replay_items) {
                    let rejection = NativeRejection::unauthorized();
                    return native_error(rejection.status, rejection.message);
                }
                // A Feishu, WeCom, Weixin, or QQ callback's replay key commits only here,
                // after every item cleared sender authorization and the
                // queue slots were reserved, so a rejected delivery never
                // poisons the provider's legitimate retry.
                if let Some(replay) = callback_replay
                    && !endpoint.commit_callback_replay(replay)
                {
                    let rejection = NativeRejection::unauthorized();
                    return native_error(rejection.status, rejection.message);
                }
                for (permit, item) in permits.zip(replay_items.into_iter().chain(pairing_items)) {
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

    use hmac::{Hmac, Mac};
    use time::OffsetDateTime;

    fn native_test_line_body(sender: &str, event_id: &str, text: &str) -> String {
        json!({
            "destination": "Uhermes",
            "events": [{
                "type": "message",
                "timestamp": 1_700_000_000_000_i64,
                "source": { "type": "user", "userId": sender },
                "message": {
                    "id": event_id,
                    "type": "text",
                    "text": text,
                },
            }],
        })
        .to_string()
    }

    fn native_test_line_signature(body: &str, secret: &str) -> String {
        let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes()).unwrap();
        mac.update(body.as_bytes());
        base64::engine::general_purpose::STANDARD.encode(mac.finalize().into_bytes())
    }

    async fn native_test_line_response(
        state: &NativeIngressState,
        body: &str,
        secret: &str,
    ) -> (StatusCode, Value) {
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-line-signature",
            HeaderValue::from_str(&native_test_line_signature(body, secret)).unwrap(),
        );
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        let response = native_webhook(
            State(state.clone()),
            Path("line".to_owned()),
            Query(HashMap::new()),
            headers,
            Bytes::from(body.to_owned()),
        )
        .await;
        let status = response.status();
        let body = axum::body::to_bytes(response.into_body(), 8_192)
            .await
            .unwrap();
        let value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        (status, value)
    }

    fn native_test_qq_body(event_id: &str, sender: &str) -> String {
        json!({
            "op": 0,
            "d": {
                "id": event_id,
                "content": "hello qq",
                "author": { "openid": sender },
                "timestamp": 1_700_000_000_i64,
            },
        })
        .to_string()
    }

    fn native_test_qq_signature(secret: &str, timestamp: &str, body: &str) -> String {
        let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes()).unwrap();
        mac.update(timestamp.as_bytes());
        mac.update(body.as_bytes());
        hex::encode(mac.finalize().into_bytes())
    }

    async fn native_test_qq_response(
        state: &NativeIngressState,
        body: &str,
        timestamp: &str,
        secret: &str,
    ) -> (StatusCode, Value) {
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-signature-timestamp",
            HeaderValue::from_str(timestamp).unwrap(),
        );
        headers.insert(
            "x-signature-ed25519",
            HeaderValue::from_str(&native_test_qq_signature(secret, timestamp, body)).unwrap(),
        );
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        let response = native_webhook(
            State(state.clone()),
            Path("qq".to_owned()),
            Query(HashMap::new()),
            headers,
            Bytes::from(body.to_owned()),
        )
        .await;
        let status = response.status();
        let raw = axum::body::to_bytes(response.into_body(), 8_192)
            .await
            .unwrap();
        let value = serde_json::from_slice(&raw).unwrap_or(Value::Null);
        (status, value)
    }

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
            for key in descriptor.outbound_config_keys {
                assert!(platform.required_keys().contains(key), "{platform}: {key}");
            }
            for key in platform.required_keys() {
                assert!(
                    descriptor.outbound_config_keys.contains(key)
                        || descriptor.required_secret_keys.contains(key),
                    "{platform}: {key}"
                );
            }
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
        let domain = ["example", "invalid"].join(".");
        let channel = hermes_platforms::irc::parse_irc_frame(
            format!(":alice!a@{domain} PRIVMSG #hermes :hello there").as_bytes(),
        )
        .unwrap();
        let turn = irc_inbound_turn(&channel, "hermesbot").unwrap();
        assert_eq!(turn.channel_id, "#hermes");
        assert_eq!(turn.sender_id, "alice");
        assert_eq!(turn.chat_type, "group");
        assert_eq!(turn.text, "hello there");

        let direct = hermes_platforms::irc::parse_irc_frame(
            format!(":alice!a@{domain} PRIVMSG hermesbot :psst").as_bytes(),
        )
        .unwrap();
        let turn = irc_inbound_turn(&direct, "hermesbot").unwrap();
        assert_eq!(turn.channel_id, "alice");
        assert_eq!(turn.chat_type, "dm");

        let own = hermes_platforms::irc::parse_irc_frame(
            format!(":HermesBot!h@{domain} PRIVMSG #hermes :echo").as_bytes(),
        )
        .unwrap();
        assert!(irc_inbound_turn(&own, "hermesbot").is_none());
        let notice = hermes_platforms::irc::parse_irc_frame(
            format!(":alice!a@{domain} NOTICE #hermes :hi").as_bytes(),
        )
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
        assert_eq!(NativeLoopPlatform::Line.chat_type("Uallowed"), "dm");
        assert_eq!(NativeLoopPlatform::Line.chat_type("Cgroup"), "group");
        assert_eq!(NativeLoopPlatform::Line.chat_type("Rroom"), "group");
        assert_eq!(
            NativeLoopPlatform::BlueBubbles.chat_type("iMessage;-;+15550001111"),
            "dm"
        );
        assert_eq!(
            NativeLoopPlatform::BlueBubbles.chat_type("iMessage;+;chat123"),
            "group"
        );
        assert_eq!(NativeLoopPlatform::Ntfy.chat_type("hermes_alerts"), "group");
        assert_eq!(
            NativeLoopPlatform::HomeAssistant.chat_type("light.kitchen"),
            "group"
        );
        assert_eq!(
            NativeLoopPlatform::HomeAssistant.chat_type("notify.mobile_app_phone"),
            "group"
        );
        assert_eq!(
            NativeLoopPlatform::GoogleChat.chat_type("spaces/AAAA"),
            "group"
        );
        assert_eq!(NativeLoopPlatform::Weixin.chat_type("gh_native_loop"), "dm");
        assert_eq!(NativeLoopPlatform::Qq.chat_type("openid_1"), "dm");
        assert_eq!(NativeLoopPlatform::Qq.chat_type("group:group_1"), "group");
        assert_eq!(
            NativeLoopPlatform::Qq.chat_type("channel:channel_1"),
            "group"
        );
        let group = NativeInboundTurn::new(NativeLoopPlatform::Irc, "#hermes", "alice", "hi");
        let direct = NativeInboundTurn::new(NativeLoopPlatform::Irc, "alice", "alice", "hi");
        assert_ne!(group.session_id, direct.session_id);
        let kitchen = NativeInboundTurn::new(
            NativeLoopPlatform::HomeAssistant,
            "light.kitchen",
            "user_1",
            "hi",
        );
        let garage = NativeInboundTurn::new(
            NativeLoopPlatform::HomeAssistant,
            "switch.garage",
            "user_1",
            "hi",
        );
        assert_ne!(kitchen.session_id, garage.session_id);
        assert_eq!(kitchen.chat_type, "group");

        let google_sender = ["user", "example.invalid"].join("@");
        let google_room = NativeInboundTurn::new(
            NativeLoopPlatform::GoogleChat,
            "spaces/AAAA",
            &google_sender,
            "hi",
        );
        let google_dm = NativeInboundTurn::new(
            NativeLoopPlatform::GoogleChat,
            "spaces/BBBB",
            &google_sender,
            "hi",
        );
        assert_ne!(google_room.session_id, google_dm.session_id);
        assert_eq!(google_room.chat_type, "group");
        let qq_group =
            NativeInboundTurn::new(NativeLoopPlatform::Qq, "group:group_1", "openid_1", "hi");
        let qq_direct =
            NativeInboundTurn::new(NativeLoopPlatform::Qq, "openid_1", "openid_1", "hi");
        assert_ne!(qq_group.session_id, qq_direct.session_id);
        assert_eq!(qq_group.chat_type, "group");
        assert_eq!(qq_direct.chat_type, "dm");
    }

    #[test]
    fn google_chat_items_preserve_payload_direct_message_classification() {
        let sender = ["user", "example.invalid"].join("@");
        let messages = vec![hermes_platforms::webhook::InboundWebhook {
            sender_id: Some(sender.clone()),
            channel_id: Some("spaces/BBBB".to_owned()),
            chat_type: Some("dm".to_owned()),
            reported_chat_type: None,
            event_id: Some("7:spaces/BBBB:gc-1".to_owned()),
            text: "hello dm".to_owned(),
            timestamp: OffsetDateTime::UNIX_EPOCH,
        }];
        let items = google_chat_items(messages);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].turn.chat_type, "dm");
        assert_eq!(items[0].turn.channel_id, "spaces/BBBB");
        assert_eq!(items[0].turn.sender_id, sender);
        assert_eq!(
            items[0].turn.event_id.as_deref(),
            Some("7:spaces/BBBB:gc-1")
        );
        let NativeReplyTarget::Text(target) = &items[0].reply else {
            panic!("google chat replies target the space");
        };
        assert_eq!(target, "spaces/BBBB");

        let room = hermes_platforms::webhook::InboundWebhook {
            sender_id: Some(sender.clone()),
            channel_id: Some("spaces/AAAA".to_owned()),
            chat_type: None,
            reported_chat_type: None,
            event_id: Some("7:spaces/AAAA:gc-1".to_owned()),
            text: "hello room".to_owned(),
            timestamp: OffsetDateTime::UNIX_EPOCH,
        };
        let items = google_chat_items(vec![room]);
        assert_eq!(items[0].turn.chat_type, "group");
        assert_eq!(items[0].turn.channel_id, "spaces/AAAA");
        let expected =
            NativeInboundTurn::new(NativeLoopPlatform::GoogleChat, "spaces/AAAA", &sender, "hi");
        assert_eq!(items[0].turn.session_id, expected.session_id);
    }

    #[test]
    fn weixin_event_ids_use_msgid_or_verified_replay_fallback() {
        assert_eq!(
            scoped_message_event_id("gh_abc", "1001").as_deref(),
            Some("6:gh_abc:1001")
        );
        assert_ne!(
            scoped_message_event_id("gh_abc", "1001"),
            scoped_message_event_id("gh_def", "1001")
        );
        assert_ne!(
            scoped_message_event_id("a", "bc"),
            scoped_message_event_id("ab", "c")
        );
        let message = || {
            InboundMessage::new(
                NativeLoopPlatform::Weixin.slug(),
                "gh_abc",
                "openid_1",
                "hello",
            )
        };
        let items = weixin_items(vec![message()], Some("1001"), "verified-digest");
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].turn.event_id.as_deref(), Some("6:gh_abc:1001"));
        let NativeReplyTarget::Text(target) = &items[0].reply else {
            panic!("weixin replies target the sender openid");
        };
        assert_eq!(target, "openid_1");

        let items = weixin_items(vec![message()], None, "verified-digest");
        assert_eq!(
            items[0].turn.event_id,
            scoped_message_event_id("gh_abc", "verified-digest")
        );
        assert!(items[0].turn.event_id.is_some());
    }

    #[test]
    fn native_event_replay_claims_batches_all_or_none() {
        let replay = NativeEventReplay::new();
        let item = |event_id: &str| NativePushItem {
            turn: NativeInboundTurn::new(NativeLoopPlatform::Line, "Uallowed", "Uallowed", "hi")
                .with_event_id(event_id),
            reply: NativeReplyTarget::Text("Uallowed".to_owned()),
        };
        assert!(replay.claim_items(&[item("event-a"), item("event-b")]));
        assert!(!replay.claim_items(&[item("event-a")]));
        assert!(replay.claim_items(&[item("event-c")]));
        assert!(!replay.claim_items(&[item("event-c"), item("event-d")]));
        assert!(replay.claim_items(&[item("event-d")]));
        assert!(!replay.claim_items(&[item("event-d")]));
    }

    struct CountingTurnHandler {
        turns: Arc<AtomicU64>,
    }

    #[async_trait::async_trait]
    impl NativeTurnHandler for CountingTurnHandler {
        async fn handle_turn(&self, _turn: &NativeInboundTurn) -> HermesResult<String> {
            self.turns.fetch_add(1, Ordering::SeqCst);
            Ok("handled".to_owned())
        }
    }

    fn replay_len(replay: &ReplayLedger) -> usize {
        match replay.state.lock() {
            Ok(state) => state.ledger.len(),
            Err(poisoned) => poisoned.into_inner().ledger.len(),
        }
    }

    #[tokio::test]
    async fn polling_retries_do_not_consume_replay_ids_before_permits()
    -> Result<(), Box<dyn std::error::Error>> {
        let turns = Arc::new(AtomicU64::new(0));
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"native-polling-retry")?));
        let dispatcher = NativeDispatcher {
            handler: Arc::new(CountingTurnHandler {
                turns: Arc::clone(&turns),
            }),
            senders: NativeSenderPolicy::new(
                pairing,
                vec![
                    "signal:+15550000001".to_owned(),
                    "email:sender@example.org".to_owned(),
                ],
            ),
            turn_permits: Arc::new(Semaphore::new(1)),
            redaction: Arc::new(SecretScope::in_memory()),
            replay: Arc::new(ReplayLedger::in_memory()),
        };

        for (platform, sender, event_id) in [
            (
                NativeLoopPlatform::Signal,
                "+15550000001",
                "shared-signal-id",
            ),
            (
                NativeLoopPlatform::Email,
                "sender@example.org",
                "shared-email-id",
            ),
        ] {
            let before = replay_len(&dispatcher.replay);
            let unauthorized = NativeInboundTurn::new(platform, sender, "intruder", "hello")
                .with_event_id(event_id);
            assert_eq!(
                dispatcher.dispatch_polled(&unauthorized).await,
                NativeDispatchOutcome::DroppedUnauthorized
            );
            assert_eq!(replay_len(&dispatcher.replay), before);

            let turn =
                NativeInboundTurn::new(platform, sender, sender, "hello").with_event_id(event_id);
            let Ok(held_permit) = Arc::clone(&dispatcher.turn_permits).try_acquire_owned() else {
                panic!("test permit must be available");
            };
            assert_eq!(
                dispatcher.dispatch_polled(&turn).await,
                NativeDispatchOutcome::Retryable
            );
            assert_eq!(replay_len(&dispatcher.replay), before);
            drop(held_permit);

            assert_eq!(
                dispatcher.dispatch_polled(&turn).await,
                NativeDispatchOutcome::Handled(Some("handled".to_owned()))
            );
            assert_eq!(replay_len(&dispatcher.replay), before + 1);
            assert_eq!(
                dispatcher.dispatch_polled(&turn).await,
                NativeDispatchOutcome::Duplicate
            );
        }
        assert_eq!(turns.load(Ordering::SeqCst), 2);
        assert_eq!(replay_len(&dispatcher.replay), 2);
        Ok(())
    }

    /// RFC 3174 SHA-1 digest used to sign the loopback Twilio callback.
    fn test_sha1_digest(data: &[u8]) -> [u8; 20] {
        let mut state = [
            0x6745_2301_u32,
            0xEFCD_AB89_u32,
            0x98BA_DCFE_u32,
            0x1032_5476_u32,
            0xC3D2_E1F0_u32,
        ];
        let bit_len = u64::try_from(data.len())
            .unwrap_or(u64::MAX)
            .saturating_mul(8);
        let mut padded = Vec::with_capacity(data.len().saturating_add(72));
        padded.extend_from_slice(data);
        padded.push(0x80);
        while padded.len() % 64 != 56 {
            padded.push(0);
        }
        padded.extend_from_slice(&bit_len.to_be_bytes());
        for chunk in padded.as_chunks::<64>().0 {
            let mut words = [0_u32; 80];
            for (index, word) in words.iter_mut().take(16).enumerate() {
                let offset = index * 4;
                *word = u32::from_be_bytes([
                    chunk[offset],
                    chunk[offset + 1],
                    chunk[offset + 2],
                    chunk[offset + 3],
                ]);
            }
            for index in 16..80 {
                let value =
                    words[index - 3] ^ words[index - 8] ^ words[index - 14] ^ words[index - 16];
                words[index] = value.rotate_left(1);
            }
            let mut work_a = state[0];
            let mut work_b = state[1];
            let mut work_c = state[2];
            let mut work_d = state[3];
            let mut work_e = state[4];
            for (index, word) in words.iter().enumerate() {
                let (function, constant) = match index {
                    0..=19 => ((work_b & work_c) | ((!work_b) & work_d), 0x5A82_7999_u32),
                    20..=39 => (work_b ^ work_c ^ work_d, 0x6ED9_EBA1_u32),
                    40..=59 => (
                        (work_b & work_c) | (work_b & work_d) | (work_c & work_d),
                        0x8F1B_BCDC_u32,
                    ),
                    _ => (work_b ^ work_c ^ work_d, 0xCA62_C1D6_u32),
                };
                let temporary = work_a
                    .rotate_left(5)
                    .wrapping_add(function)
                    .wrapping_add(work_e)
                    .wrapping_add(constant)
                    .wrapping_add(*word);
                work_e = work_d;
                work_d = work_c;
                work_c = work_b.rotate_left(30);
                work_b = work_a;
                work_a = temporary;
            }
            state[0] = state[0].wrapping_add(work_a);
            state[1] = state[1].wrapping_add(work_b);
            state[2] = state[2].wrapping_add(work_c);
            state[3] = state[3].wrapping_add(work_d);
            state[4] = state[4].wrapping_add(work_e);
        }
        let mut digest = [0_u8; 20];
        for (index, word) in state.iter().enumerate() {
            let offset = index * 4;
            digest[offset..offset + 4].copy_from_slice(&word.to_be_bytes());
        }
        digest
    }

    /// HMAC-SHA1 over the Twilio canonical signature string.
    fn test_hmac_sha1(key: &[u8], data: &[u8]) -> [u8; 20] {
        let mut block = [0_u8; 64];
        if key.len() > block.len() {
            block[..20].copy_from_slice(&test_sha1_digest(key));
        } else {
            block[..key.len()].copy_from_slice(key);
        }
        let mut inner = Vec::with_capacity(block.len().saturating_add(data.len()));
        inner.extend(block.iter().map(|byte| byte ^ 0x36));
        inner.extend_from_slice(data);
        let inner_digest = test_sha1_digest(&inner);
        let mut outer = Vec::with_capacity(block.len().saturating_add(inner_digest.len()));
        outer.extend(block.iter().map(|byte| byte ^ 0x5C));
        outer.extend_from_slice(&inner_digest);
        test_sha1_digest(&outer)
    }

    fn test_twilio_signature(token: &str, url: &str, params: &BTreeMap<String, String>) -> String {
        let mut canonical = String::from(url);
        for (key, value) in params {
            canonical.push_str(key);
            canonical.push_str(value);
        }
        base64::engine::general_purpose::STANDARD
            .encode(test_hmac_sha1(token.as_bytes(), canonical.as_bytes()))
    }

    fn test_sms_params(from: &str, to: &str, sid: &str, body: &str) -> BTreeMap<String, String> {
        BTreeMap::from([
            ("From".to_owned(), from.to_owned()),
            ("To".to_owned(), to.to_owned()),
            ("Body".to_owned(), body.to_owned()),
            ("MessageSid".to_owned(), sid.to_owned()),
        ])
    }

    fn test_sms_form_body(params: &BTreeMap<String, String>) -> Vec<u8> {
        let mut body = String::new();
        for (key, value) in params {
            if !body.is_empty() {
                body.push('&');
            }
            body.push_str(key);
            body.push('=');
            for byte in value.bytes() {
                match byte {
                    b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                        body.push(char::from(byte));
                    }
                    b' ' => body.push('+'),
                    other => {
                        use std::fmt::Write as _;
                        let _ = write!(body, "%{other:02X}");
                    }
                }
            }
        }
        body.into_bytes()
    }

    #[tokio::test]
    async fn replayed_direct_sms_callback_executes_one_turn() {
        let from = "+15557654321";
        let to = "+15550001111";
        let url = "https://hooks.example.org/twilio";
        let token = "sms-loopback-signing-token";
        let sid = format!("SM{}", "a".repeat(32));
        let config = SmsConfig::new(
            concat!("AC", "0123456789abcdef", "0123456789abcdef"),
            token,
            to,
        )
        .unwrap()
        .with_webhook_url(url)
        .unwrap();
        let adapter = SmsAdapter::new(config, "sms-loopback-pairing-secret").unwrap();
        let params = test_sms_params(from, to, &sid, "replay me");
        let body = test_sms_form_body(&params);
        let signature = test_twilio_signature(token, url, &params);

        let push = NativePushAdapter::Sms(Box::new(adapter));
        let mut headers = HeaderMap::new();
        let _ = headers.insert(
            SMS_SIGNATURE_HEADER,
            HeaderValue::from_str(&signature).unwrap(),
        );
        let query = HashMap::new();
        let Ok(first) = push.accept(&headers, &query, &body) else {
            panic!("SMS callback must be accepted");
        };
        let Ok(replay) = push.accept(&headers, &query, &body) else {
            panic!("SMS replay must be accepted");
        };
        let NativeIngress::Items(first) = first else {
            panic!("SMS callback must return messages");
        };
        let NativeIngress::Items(replay) = replay else {
            panic!("SMS replay must return messages");
        };
        assert_eq!(first.len(), 1);
        assert_eq!(replay.len(), 1);
        assert_eq!(first[0].turn.event_id, replay[0].turn.event_id);
        let event_id = first[0].turn.event_id.clone().unwrap();
        assert!(event_id.contains(&sid));
        assert!(event_id.contains(from));

        let turns = Arc::new(AtomicU64::new(0));
        let handler = Arc::new(CountingTurnHandler {
            turns: Arc::clone(&turns),
        });
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"native-sms-replay").unwrap()));
        let dispatcher = NativeDispatcher {
            handler,
            senders: NativeSenderPolicy::new(pairing, vec![format!("sms:{from}")]),
            turn_permits: Arc::new(Semaphore::new(1)),
            redaction: Arc::new(SecretScope::in_memory()),
            replay: Arc::new(ReplayLedger::in_memory()),
        };
        let first_turn = first.into_iter().next().unwrap().turn;
        let replay_turn = replay.into_iter().next().unwrap().turn;
        assert_eq!(
            dispatcher.dispatch(&first_turn).await.as_deref(),
            Some("handled")
        );
        assert!(dispatcher.dispatch(&replay_turn).await.is_none());
        assert_eq!(turns.load(Ordering::SeqCst), 1);

        let unique_sid = format!("SM{}", "b".repeat(32));
        let unique_params = test_sms_params(from, to, &unique_sid, "unique message");
        let unique_body = test_sms_form_body(&unique_params);
        let unique_signature = test_twilio_signature(token, url, &unique_params);
        let _ = headers.insert(
            SMS_SIGNATURE_HEADER,
            HeaderValue::from_str(&unique_signature).unwrap(),
        );
        let Ok(unique) = push.accept(&headers, &query, &unique_body) else {
            panic!("unique SMS callback must be accepted");
        };
        let NativeIngress::Items(unique) = unique else {
            panic!("unique SMS callback must return messages");
        };
        let unique_turn = unique.into_iter().next().unwrap().turn;
        assert_eq!(
            dispatcher.dispatch(&unique_turn).await.as_deref(),
            Some("handled")
        );
        assert_eq!(turns.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn replayed_sms_callback_does_not_execute_after_restart() {
        const SM_RESTART_DURABLE_1: &str = "SM0123456789abcdef0123456789abcdef";
        let from = "+15557654321";
        let to = "+15550001111";
        let url = "https://hooks.example.org/twilio";
        let token = "sms-restart-signing-token";
        let sms_config = || {
            SmsConfig::new(
                concat!("AC", "0123456789abcdef", "0123456789abcdef"),
                token,
                to,
            )
            .unwrap()
            .with_webhook_url(url)
            .unwrap()
        };
        let params = test_sms_params(from, to, SM_RESTART_DURABLE_1, "restart once");
        let body = test_sms_form_body(&params);
        let signature = test_twilio_signature(token, url, &params);
        let mut headers = HeaderMap::new();
        let _ = headers.insert(
            SMS_SIGNATURE_HEADER,
            HeaderValue::from_str(&signature).unwrap(),
        );
        let query = HashMap::new();
        let signed_turn = || {
            let adapter = SmsAdapter::new(sms_config(), "sms-restart-pairing").unwrap();
            let push = NativePushAdapter::Sms(Box::new(adapter));
            let Ok(NativeIngress::Items(mut items)) = push.accept(&headers, &query, &body) else {
                panic!("signed SMS callback must be accepted");
            };
            assert_eq!(items.len(), 1);
            items.remove(0).turn
        };

        let home = tempfile::tempdir().unwrap();
        let ledger_path = home.path().join("native-replay-ledger.json");
        let turns = Arc::new(AtomicU64::new(0));
        let handler = Arc::new(CountingTurnHandler {
            turns: Arc::clone(&turns),
        });
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"native-sms-restart").unwrap()));
        let sender_policy =
            || NativeSenderPolicy::new(Arc::clone(&pairing), vec![format!("sms:{from}")]);

        let first_config = NativeLoopConfig::new()
            .with_sms(sms_config())
            .unwrap()
            .with_replay_ledger_path(ledger_path.clone());
        let first_supervisor = NativeLoopSupervisor::new(
            first_config,
            Arc::clone(&handler) as Arc<dyn NativeTurnHandler>,
            sender_policy(),
        );
        let first_turn = signed_turn();
        assert_eq!(
            first_supervisor
                .dispatcher
                .dispatch(&first_turn)
                .await
                .as_deref(),
            Some("handled")
        );
        assert_eq!(turns.load(Ordering::SeqCst), 1);
        assert!(ledger_path.is_file());
        drop(first_supervisor);

        let second_config = NativeLoopConfig::new()
            .with_sms(sms_config())
            .unwrap()
            .with_replay_ledger_path(ledger_path);
        let second_supervisor = NativeLoopSupervisor::new(
            second_config,
            handler as Arc<dyn NativeTurnHandler>,
            sender_policy(),
        );
        let replay_turn = signed_turn();
        assert_eq!(replay_turn.event_id, first_turn.event_id);
        assert!(
            second_supervisor
                .dispatcher
                .dispatch(&replay_turn)
                .await
                .is_none()
        );
        assert_eq!(turns.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn replay_ledger_fails_closed_at_capacity_without_evicting_prior_ids() {
        let home = tempfile::tempdir().unwrap();
        let path = home.path().join("native-replay-ledger.json");
        let replay = ReplayLedger::with_capacity_for_test(path.clone(), 2).unwrap();

        assert!(replay.claim("sms", "SM-1").unwrap());
        assert!(replay.claim("sms", "SM-2").unwrap());

        let error = replay.claim("sms", "SM-3").unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));

        assert!(!replay.claim("sms", "SM-1").unwrap());
        assert!(!replay.claim("sms", "SM-2").unwrap());

        let reloaded = ReplayLedger::with_path(path, &SecretScope::in_memory());
        assert!(!reloaded.claim("sms", "SM-1").unwrap());
        assert!(!reloaded.claim("sms", "SM-2").unwrap());
    }

    #[test]
    fn signed_replay_still_rejects_entries_at_the_600_second_boundary() {
        let signature = "ab".repeat(20);
        let key = native_signed_replay_key(
            NativeLoopPlatform::Wecom,
            "1700000000",
            "nonce",
            &signature,
            br#"{"text":"bound"}"#,
        )
        .unwrap();
        let recorded = Instant::now()
            .checked_sub(Duration::from_secs(600))
            .unwrap();
        let mut cache = NativeSignedReplayCache::new(WECOM_REPLAY_TTL);
        cache.seen.insert(key, recorded);
        assert!(!cache.commit(key));
    }

    #[test]
    fn signed_replay_key_canonicalizes_signatures_and_binds_payload_and_fields() {
        let lowercase = "ab".repeat(20);
        let uppercase = lowercase.to_ascii_uppercase();
        let base = native_signed_replay_key(
            NativeLoopPlatform::Wecom,
            "1700000000",
            "nonce-a",
            &lowercase,
            b"first payload",
        )
        .unwrap();
        let canonical = native_signed_replay_key(
            NativeLoopPlatform::Wecom,
            "1700000000",
            "nonce-a",
            &uppercase,
            b"first payload",
        )
        .unwrap();
        assert_eq!(base, canonical);
        for altered in [
            native_signed_replay_key(
                NativeLoopPlatform::Wecom,
                "1700000000",
                "nonce-a",
                &lowercase,
                b"second payload",
            ),
            native_signed_replay_key(
                NativeLoopPlatform::Wecom,
                "1700000000",
                "nonce-b",
                &lowercase,
                b"first payload",
            ),
            native_signed_replay_key(
                NativeLoopPlatform::Weixin,
                "1700000000",
                "nonce-a",
                &lowercase,
                b"first payload",
            ),
            native_signed_replay_key(
                NativeLoopPlatform::Wecom,
                "1700000001",
                "nonce-a",
                &lowercase,
                b"first payload",
            ),
        ] {
            assert_ne!(base, altered.unwrap());
        }
    }

    #[test]
    fn dingtalk_replay_key_covers_only_the_signed_tuple() {
        let secret = "SEC-native-dingtalk-key";
        let signature = native_test_dingtalk_signature(secret, "1700000000000");
        let key = native_body_independent_replay_key(
            NativeLoopPlatform::DingTalk,
            "1700000000000",
            &signature,
        )
        .unwrap();

        // The key covers exactly the length-delimited slug, timestamp, and
        // decoded signature. Nothing derived from a body takes part.
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(&signature)
            .unwrap();
        let mut digest = Sha256::new();
        for field in [
            b"dingtalk".as_slice(),
            b"1700000000000".as_slice(),
            decoded.as_slice(),
        ] {
            digest.update(u64::try_from(field.len()).unwrap().to_be_bytes());
            digest.update(field);
        }
        assert_eq!(key.as_slice(), digest.finalize().as_slice());

        // One tuple has one key: surrounding whitespace cannot fork it.
        let padded = native_body_independent_replay_key(
            NativeLoopPlatform::DingTalk,
            " 1700000000000 ",
            &format!(" {signature} "),
        )
        .unwrap();
        assert_eq!(key, padded);
        for altered in [
            native_body_independent_replay_key(
                NativeLoopPlatform::DingTalk,
                "1700000000001",
                &signature,
            ),
            native_body_independent_replay_key(
                NativeLoopPlatform::DingTalk,
                "1700000000000",
                &native_test_dingtalk_signature(secret, "1700000000001"),
            ),
        ] {
            assert_ne!(key, altered.unwrap());
        }

        // A malformed timestamp or signature has no key.
        for malformed in [
            native_body_independent_replay_key(
                NativeLoopPlatform::DingTalk,
                "1700000000",
                &signature,
            ),
            native_body_independent_replay_key(
                NativeLoopPlatform::DingTalk,
                "1700000000000",
                "sign-not-base64!",
            ),
        ] {
            assert!(malformed.is_none());
        }
    }

    #[test]
    fn signed_replay_keys_fail_closed_for_the_platforms_they_do_not_protect() {
        let signature =
            native_test_dingtalk_signature("SEC-native-dingtalk-guard", "1700000000000");
        // A body digest would let a captured DingTalk pair authenticate a
        // modified payload, so the body-bound key refuses the platform.
        assert!(
            native_signed_replay_key(
                NativeLoopPlatform::DingTalk,
                "1700000000000",
                "",
                &signature,
                b"any body",
            )
            .is_none()
        );
        // The body-independent key exists only for DingTalk: platforms whose
        // signatures cover the body keep the body-bound key.
        for platform in [
            NativeLoopPlatform::Feishu,
            NativeLoopPlatform::Wecom,
            NativeLoopPlatform::Weixin,
        ] {
            assert!(
                native_body_independent_replay_key(platform, "1700000000", &"ab".repeat(20))
                    .is_none()
            );
        }
    }

    #[test]
    fn native_callback_timestamps_use_vendor_precision() {
        assert!(native_timestamp_precision_valid(
            NativeLoopPlatform::DingTalk,
            "1700000000000"
        ));
        assert!(!native_timestamp_precision_valid(
            NativeLoopPlatform::DingTalk,
            "1700000000"
        ));
        assert!(!native_timestamp_precision_valid(
            NativeLoopPlatform::DingTalk,
            "17000000000000"
        ));
        for platform in [
            NativeLoopPlatform::Feishu,
            NativeLoopPlatform::Wecom,
            NativeLoopPlatform::Weixin,
        ] {
            assert!(native_timestamp_precision_valid(platform, "1700000000"));
            for invalid in ["1700000000000", "170000000x", "1700000000\n"] {
                assert!(!native_timestamp_precision_valid(platform, invalid));
            }
        }
    }

    #[test]
    fn local_sha1_matches_the_standard_vector() {
        assert_eq!(
            hex::encode(sha1_digest(b"abc")),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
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
            replay: Arc::new(ReplayLedger::in_memory()),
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

        let line_token = "native-line-access-sentinel";
        let line_secret = "native-line-channel-sentinel";
        let line = NativeLoopConfig::new()
            .with_line(
                LineConfig::new_with_private_access(
                    "https://api.line.me",
                    line_token,
                    line_secret,
                    false,
                )
                .unwrap(),
            )
            .unwrap();
        let redacted = line
            .redaction
            .redact(&format!("{line_token} {line_secret}"));
        assert!(!redacted.contains(line_token), "{redacted}");
        assert!(!redacted.contains(line_secret), "{redacted}");

        let bluebubbles_password = "native-bluebubbles-password-sentinel";
        let bluebubbles_token = "native-bluebubbles-token-sentinel";
        let bluebubbles = NativeLoopConfig::new()
            .with_bluebubbles(
                BlueBubblesConfig::new("https://bluebubbles.example.org", bluebubbles_password)
                    .unwrap()
                    .with_webhook_secret(bluebubbles_token)
                    .unwrap(),
            )
            .unwrap();
        let redacted = bluebubbles
            .redaction
            .redact(&format!("{bluebubbles_password} {bluebubbles_token}"));
        assert!(!redacted.contains(bluebubbles_password), "{redacted}");
        assert!(!redacted.contains(bluebubbles_token), "{redacted}");

        let ntfy_auth = "native-ntfy-auth-sentinel";
        let ntfy_webhook = "native-ntfy-webhook-sentinel";
        let ntfy = NativeLoopConfig::new()
            .with_ntfy(
                NtfyConfig::new()
                    .with_private_access(true)
                    .with_server_url("http://127.0.0.1:8080")
                    .unwrap()
                    .with_auth_token(ntfy_auth)
                    .unwrap()
                    .with_webhook_token(ntfy_webhook)
                    .unwrap(),
            )
            .unwrap();
        let redacted = ntfy
            .redaction
            .redact(&format!("{ntfy_auth} {ntfy_webhook}"));
        assert!(!redacted.contains(ntfy_auth), "{redacted}");
        assert!(!redacted.contains(ntfy_webhook), "{redacted}");

        let ha_access = "native-home-assistant-access-sentinel";
        let ha_webhook = "native-home-assistant-webhook-sentinel";
        let home_assistant = NativeLoopConfig::new()
            .with_home_assistant(
                HomeAssistantConfig::new_with_private_access(
                    "http://127.0.0.1:8123",
                    ha_access,
                    ha_webhook,
                    true,
                )
                .unwrap(),
            )
            .unwrap();
        let redacted = home_assistant
            .redaction
            .redact(&format!("{ha_access} {ha_webhook}"));
        assert!(!redacted.contains(ha_access), "{redacted}");
        assert!(!redacted.contains(ha_webhook), "{redacted}");
    }

    #[test]
    fn google_chat_weixin_qq_configs_register_credentials_for_redaction() {
        let google_bearer = "native-google-chat-bearer-sentinel";
        let google_webhook = "native-google-chat-webhook-sentinel";
        let google_chat = NativeLoopConfig::new()
            .with_google_chat(
                GoogleChatConfig::new_with_private_access(
                    "http://127.0.0.1:8085",
                    google_bearer,
                    true,
                )
                .unwrap()
                .with_webhook_token(google_webhook)
                .unwrap(),
            )
            .unwrap();
        let redacted = google_chat
            .redaction
            .redact(&format!("{google_bearer} {google_webhook}"));
        assert!(!redacted.contains(google_bearer), "{redacted}");
        assert!(!redacted.contains(google_webhook), "{redacted}");

        let weixin_secret = ["native", "weixin", "app", "secret", "sentinel"].join("-");
        let weixin_callback = ["native", "weixin", "callback", "sentinel"].join("-");
        let weixin_encryption_key = {
            let encoded =
                base64::engine::general_purpose::STANDARD.encode((0_u8..32).collect::<Vec<_>>());
            encoded.trim_end_matches('=').to_owned()
        };
        let weixin = NativeLoopConfig::new()
            .with_weixin(
                WeixinConfig::new_with_private_access(
                    "http://127.0.0.1:8086",
                    "wx_native_loop",
                    &weixin_secret,
                    &weixin_callback,
                    true,
                )
                .unwrap()
                .with_callback_encryption_key(&weixin_encryption_key)
                .unwrap(),
            )
            .unwrap();
        let redacted = weixin.redaction.redact(&format!(
            "{weixin_secret} {weixin_callback} {weixin_encryption_key}"
        ));
        assert!(!redacted.contains(&weixin_secret), "{redacted}");
        assert!(!redacted.contains(&weixin_callback), "{redacted}");
        assert!(!redacted.contains(&weixin_encryption_key), "{redacted}");

        let qq_secret = "native-qq-bot-secret-sentinel";
        let qq_seed = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
        let qq = NativeLoopConfig::new()
            .with_qq(
                QqConfig::new_with_private_access(
                    "http://127.0.0.1:8087",
                    "1024",
                    qq_secret,
                    "native-qq-hmac-bridge-placeholder",
                    true,
                )
                .unwrap()
                .with_ed25519_seed_hex(qq_seed)
                .unwrap(),
            )
            .unwrap();
        let redacted = qq.redaction.redact(&format!("{qq_secret} {qq_seed}"));
        assert!(!redacted.contains(qq_secret), "{redacted}");
        assert!(!redacted.contains(qq_seed), "{redacted}");
    }

    #[test]
    fn ntfy_and_home_assistant_activation_needs_complete_native_keys() {
        let scope = |entries: &[(&str, &str)]| {
            let mut secrets = SecretScope::in_memory();
            for (key, value) in entries {
                secrets.set(key, *value).unwrap();
            }
            secrets
        };
        // ntfy mounts only with both the server URL and callback token, so
        // outbound-only, relay-only, and optional-token deployments stay down.
        for entries in [
            &[("NTFY_SERVER_URL", "https://ntfy.example.org")] as &[(&str, &str)],
            &[("NTFY_WEBHOOK_TOKEN", "ntfy-token")],
            &[
                ("NTFY_SERVER_URL", "https://ntfy.example.org"),
                ("NTFY_AUTH_TOKEN", "ntfy-auth"),
            ],
        ] {
            assert!(
                !NativeLoopPlatform::Ntfy.is_requested(&scope(entries)),
                "ntfy was requested by {entries:?}"
            );
        }
        assert!(NativeLoopPlatform::Ntfy.is_requested(&scope(&[
            ("NTFY_SERVER_URL", "https://ntfy.example.org"),
            ("NTFY_WEBHOOK_TOKEN", "ntfy-token"),
        ])));

        // Home Assistant stays down for relay-only and outbound-only
        // deployments, and fails closed for partial native-only key sets.
        for entries in [
            &[("HOME_ASSISTANT_WEBHOOK_TOKEN", "ha-token")] as &[(&str, &str)],
            &[
                ("HOME_ASSISTANT_API_BASE", "https://ha.example.org"),
                ("HOME_ASSISTANT_ACCESS_TOKEN", "ha-access"),
            ],
        ] {
            assert!(
                !NativeLoopPlatform::HomeAssistant.is_requested(&scope(entries)),
                "home assistant was requested by {entries:?}"
            );
        }
        for entries in [
            &[("HOME_ASSISTANT_API_BASE", "https://ha.example.org")] as &[(&str, &str)],
            &[("HOME_ASSISTANT_ACCESS_TOKEN", "ha-access")],
            &[
                ("HOME_ASSISTANT_API_BASE", "https://ha.example.org"),
                ("HOME_ASSISTANT_WEBHOOK_TOKEN", "ha-token"),
            ],
            &[
                ("HOME_ASSISTANT_ACCESS_TOKEN", "ha-access"),
                ("HOME_ASSISTANT_WEBHOOK_TOKEN", "ha-token"),
            ],
            &[
                ("HOME_ASSISTANT_API_BASE", "https://ha.example.org"),
                ("HOME_ASSISTANT_ACCESS_TOKEN", "ha-access"),
                ("HOME_ASSISTANT_WEBHOOK_TOKEN", "ha-token"),
            ],
        ] {
            assert!(
                NativeLoopPlatform::HomeAssistant.is_requested(&scope(entries)),
                "home assistant was not requested by {entries:?}"
            );
        }
    }

    #[test]
    fn google_chat_weixin_qq_activation_needs_complete_native_keys() {
        let scope = |entries: &[(&str, &str)]| {
            let mut secrets = SecretScope::in_memory();
            for (key, value) in entries {
                secrets.set(key, *value).unwrap();
            }
            secrets
        };
        // Outbound-only and relay-only key sets never mount these loops.
        for entries in [
            &[("GOOGLE_CHAT_BEARER_TOKEN", "google-bearer")] as &[(&str, &str)],
            &[("GOOGLE_CHAT_WEBHOOK_TOKEN", "google-webhook")],
            &[
                ("WEIXIN_APP_ID", "wx_native_loop"),
                ("WEIXIN_APP_SECRET", "weixin-secret"),
            ],
            &[("WEIXIN_WEBHOOK_TOKEN", "weixin-relay-token")],
            &[
                ("QQ_BOT_APP_ID", "1024"),
                ("QQ_BOT_SECRET", "qq-bot-secret"),
            ],
            &[("QQ_WEBHOOK_TOKEN", "qq-relay-token")],
        ] {
            let tested: [(&str, NativeLoopPlatform); 3] = [
                ("google chat", NativeLoopPlatform::GoogleChat),
                ("weixin", NativeLoopPlatform::Weixin),
                ("qq", NativeLoopPlatform::Qq),
            ];
            for (label, platform) in tested {
                assert!(
                    !platform.is_requested(&scope(entries)),
                    "{label} was requested by {entries:?}"
                );
            }
        }
        // Complete native key sets mount, and partial native key sets fail
        // closed by requesting the loop.
        let google_chat = scope(&[
            ("GOOGLE_CHAT_BEARER_TOKEN", "google-bearer"),
            ("GOOGLE_CHAT_WEBHOOK_TOKEN", "google-webhook"),
        ]);
        assert!(NativeLoopPlatform::GoogleChat.is_requested(&google_chat));
        let weixin = scope(&[
            ("WEIXIN_APP_ID", "wx_native_loop"),
            ("WEIXIN_APP_SECRET", "weixin-secret"),
            ("WEIXIN_CALLBACK_TOKEN", "weixin-callback"),
        ]);
        assert!(NativeLoopPlatform::Weixin.is_requested(&weixin));
        let qq_seed = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
        let qq = scope(&[
            ("QQ_BOT_APP_ID", "1024"),
            ("QQ_BOT_SECRET", "qq-bot-secret"),
            ("QQ_ED25519_SEED", qq_seed),
        ]);
        assert!(NativeLoopPlatform::Qq.is_requested(&qq));
        let partial: [(NativeLoopPlatform, &[(&str, &str)]); 9] = [
            (
                NativeLoopPlatform::GoogleChat,
                &[("GOOGLE_CHAT_API_BASE", "https://chat.example.org")],
            ),
            (
                NativeLoopPlatform::GoogleChat,
                &[
                    ("GOOGLE_CHAT_BEARER_TOKEN", "google-bearer"),
                    ("GOOGLE_CHAT_API_BASE", "https://chat.example.org"),
                ],
            ),
            (
                NativeLoopPlatform::GoogleChat,
                &[
                    ("GOOGLE_CHAT_WEBHOOK_TOKEN", "google-webhook"),
                    ("GOOGLE_CHAT_API_BASE", "https://chat.example.org"),
                ],
            ),
            (
                NativeLoopPlatform::Weixin,
                &[("WEIXIN_CALLBACK_TOKEN", "weixin-callback")],
            ),
            (
                NativeLoopPlatform::Weixin,
                &[("WEIXIN_APP_ID", "wx_native_loop")],
            ),
            (
                NativeLoopPlatform::Weixin,
                &[("WEIXIN_APP_SECRET", "weixin-secret")],
            ),
            (NativeLoopPlatform::Qq, &[("QQ_ED25519_SEED", qq_seed)]),
            (NativeLoopPlatform::Qq, &[("QQ_BOT_APP_ID", "1024")]),
            (
                NativeLoopPlatform::Qq,
                &[("QQ_TOKEN_URL", "https://bot.example.org/token")],
            ),
        ];
        for (platform, entries) in partial {
            assert!(
                platform.is_requested(&scope(entries)),
                "{platform} was not requested by {entries:?}"
            );
        }
    }

    #[test]
    fn ntfy_loop_without_a_webhook_token_fails_closed() {
        let error = NativeLoopConfig::new()
            .with_ntfy(
                NtfyConfig::new()
                    .with_server_url("https://ntfy.example.org")
                    .unwrap(),
            )
            .unwrap_err();
        assert!(matches!(error, HermesError::Config(_)), "{error:?}");
        let message = error.to_string();
        assert!(message.contains("NTFY_WEBHOOK_TOKEN"), "{message}");
    }

    /// LINE ingress rig with one authorized `line:Uallowed` sender, an adapter
    /// replay of capacity one, and a dispatcher over a durable replay ledger.
    struct NativeLineLedgerHarness {
        pairing: Arc<Mutex<PairingGate>>,
        state: NativeIngressState,
        receiver: mpsc::Receiver<NativePushItem>,
        dispatcher: NativeDispatcher,
        adapter: Arc<NativePushAdapter>,
        turns: Arc<AtomicU64>,
        line_secret: &'static str,
        _home: tempfile::TempDir,
    }

    fn native_line_ledger_harness(
        pairing_seed: &[u8],
        line_secret: &'static str,
        line_token: &'static str,
    ) -> NativeLineLedgerHarness {
        let pairing = Arc::new(Mutex::new(PairingGate::new(pairing_seed).unwrap()));
        let senders =
            NativeSenderPolicy::new(Arc::clone(&pairing), vec!["line:Uallowed".to_owned()]);
        let line = LineAdapter::new(
            LineConfig::new_with_private_access(
                "https://api.line.me",
                line_token,
                line_secret,
                false,
            )
            .unwrap(),
            adapter_internal_secret(),
        )
        .unwrap();
        let adapter = Arc::new(NativePushAdapter::Line(Box::new(NativeLine {
            adapter: line,
            replay: NativeEventReplay::with_capacity(1),
        })));
        let (queue, receiver) = mpsc::channel(NATIVE_INGRESS_QUEUE_CAPACITY);
        let mut endpoints = BTreeMap::new();
        endpoints.insert("line", NativePushEndpoint::new(Arc::clone(&adapter), queue));
        let state = NativeIngressState {
            endpoints: Arc::new(endpoints),
            senders: senders.clone(),
        };
        let turns = Arc::new(AtomicU64::new(0));
        let home = tempfile::tempdir().unwrap();
        let dispatcher = NativeDispatcher {
            handler: Arc::new(CountingTurnHandler {
                turns: Arc::clone(&turns),
            }),
            senders,
            turn_permits: Arc::new(Semaphore::new(1)),
            redaction: Arc::new(SecretScope::in_memory()),
            replay: Arc::new(
                ReplayLedger::with_capacity_for_test(
                    home.path().join("native-replay-ledger.json"),
                    8,
                )
                .unwrap(),
            ),
        };
        NativeLineLedgerHarness {
            pairing,
            state,
            receiver,
            dispatcher,
            adapter,
            turns,
            line_secret,
            _home: home,
        }
    }

    impl NativeLineLedgerHarness {
        async fn callback(&self, body: &str) -> (StatusCode, Value) {
            native_test_line_response(&self.state, body, self.line_secret).await
        }

        fn replay_len(&self) -> usize {
            match self.adapter.as_ref() {
                NativePushAdapter::Line(line) => line
                    .replay
                    .seen
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .len(),
                _ => 0,
            }
        }

        fn ledger_len(&self) -> usize {
            self.dispatcher
                .replay
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .ledger
                .len()
        }
    }

    #[tokio::test]
    async fn unauthorized_native_senders_cannot_poison_replay_or_durable_ledger() {
        const LINE_SECRET: &str = "native-line-auth-before-replay-secret";
        const LINE_TOKEN: &str = "native-line-auth-before-replay-token";
        let mut harness =
            native_line_ledger_harness(b"native-line-auth-before-replay", LINE_SECRET, LINE_TOKEN);

        for index in 0..NATIVE_INGRESS_QUEUE_CAPACITY {
            let body = native_test_line_body(
                "Uintruder",
                &format!("unauthorized-before-{index}"),
                "unauthorized callback",
            );
            let (status, response) = harness.callback(&body).await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(response, json!({ "accepted": 0 }));
            assert!(harness.receiver.try_recv().is_err());
        }
        assert_eq!(harness.replay_len(), 0);
        assert_eq!(harness.ledger_len(), 0);

        let direct_unauthorized =
            NativeInboundTurn::new(NativeLoopPlatform::Line, "Uintruder", "Uintruder", "direct")
                .with_event_id("direct-unauthorized");
        assert_eq!(
            harness.dispatcher.dispatch(&direct_unauthorized).await,
            None,
            "unauthorized direct dispatch must not claim durable replay"
        );
        assert_eq!(harness.ledger_len(), 0);

        let authorized =
            native_test_line_body("Uallowed", "line-authorized-1", "authorized callback");
        let (status, response) = harness.callback(&authorized).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(response, json!({ "accepted": 1 }));
        let item = harness.receiver.try_recv().unwrap();
        assert!(
            item.turn
                .event_id
                .as_deref()
                .is_some_and(|event_id| event_id.ends_with(":line-authorized-1"))
        );
        assert_eq!(
            harness.dispatcher.dispatch(&item.turn).await.as_deref(),
            Some("handled")
        );
        assert_eq!(harness.turns.load(Ordering::SeqCst), 1);
        assert_eq!(harness.replay_len(), 1);
        assert_eq!(harness.ledger_len(), 1);

        for index in 0..NATIVE_INGRESS_QUEUE_CAPACITY {
            let body = native_test_line_body(
                "Uintruder",
                &format!("unauthorized-after-{index}"),
                "unauthorized callback",
            );
            let (status, response) = harness.callback(&body).await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(response, json!({ "accepted": 0 }));
            assert!(harness.receiver.try_recv().is_err());
        }
        assert_eq!(harness.replay_len(), 1);
        assert_eq!(harness.ledger_len(), 1);

        let (status, response) = harness.callback(&authorized).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(
            response,
            json!({ "error": "Native webhook authentication failed" })
        );
        assert!(harness.receiver.try_recv().is_err());
        assert_eq!(harness.replay_len(), 1);
        assert_eq!(harness.ledger_len(), 1);
        assert_eq!(harness.turns.load(Ordering::SeqCst), 1);

        let padded = native_test_line_body("Uallowed", "line-authorized-1 ", "authorized callback");
        let (status, response) = harness.callback(&padded).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(
            response,
            json!({ "error": "Native webhook authentication failed" })
        );
        assert!(harness.receiver.try_recv().is_err());
        assert_eq!(harness.replay_len(), 1);
        assert_eq!(harness.ledger_len(), 1);
        assert_eq!(harness.turns.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn pairing_gate_graduates_native_senders_into_durable_ledger() {
        const LINE_SECRET: &str = "native-line-pairing-graduation-secret";
        const LINE_TOKEN: &str = "native-line-pairing-graduation-token";
        let mut harness =
            native_line_ledger_harness(b"native-line-pairing-graduation", LINE_SECRET, LINE_TOKEN);

        let authorized =
            native_test_line_body("Uallowed", "line-authorized-1", "authorized callback");
        let (status, response) = harness.callback(&authorized).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(response, json!({ "accepted": 1 }));
        let item = harness.receiver.try_recv().unwrap();
        assert_eq!(
            harness.dispatcher.dispatch(&item.turn).await.as_deref(),
            Some("handled")
        );
        assert_eq!(harness.turns.load(Ordering::SeqCst), 1);
        assert_eq!(harness.replay_len(), 1);
        assert_eq!(harness.ledger_len(), 1);

        let code = harness.pairing.lock().unwrap().issue_code().unwrap();
        let pairing_body =
            native_test_line_body("Unewpair", "line-pairing-1", &format!("/pair {code}"));
        let (status, response) = harness.callback(&pairing_body).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(response, json!({ "accepted": 1 }));
        assert_eq!(harness.replay_len(), 1);
        let item = harness.receiver.try_recv().unwrap();
        assert_eq!(
            harness.dispatcher.dispatch(&item.turn).await.as_deref(),
            Some(NATIVE_PAIRED_NOTICE)
        );
        assert_eq!(harness.ledger_len(), 1);
        assert!(
            harness
                .pairing
                .lock()
                .unwrap()
                .is_authorized("line", "Unewpair")
        );

        let paired = native_test_line_body("Unewpair", "line-paired-1", "paired callback");
        let (status, response) = harness.callback(&paired).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(response, json!({ "accepted": 1 }));
        let item = harness.receiver.try_recv().unwrap();
        assert_eq!(
            harness.dispatcher.dispatch(&item.turn).await.as_deref(),
            Some("handled")
        );
        assert_eq!(harness.turns.load(Ordering::SeqCst), 2);
        assert_eq!(harness.ledger_len(), 2);
    }

    #[test]
    fn native_event_replay_trims_provider_event_ids() {
        let replay = NativeEventReplay::with_capacity(4);
        let item = |event_id: &str| NativePushItem {
            turn: NativeInboundTurn::new(NativeLoopPlatform::Line, "Uallowed", "Uallowed", "hi")
                .with_event_id(event_id),
            reply: NativeReplyTarget::Text("Uallowed".to_owned()),
        };
        assert_eq!(item("evt-1 ").turn.event_id.as_deref(), Some("evt-1"));
        assert!(replay.claim_items(&[item("evt-1")]));
        assert!(!replay.claim_items(&[item("evt-1 ")]));
        assert_eq!(
            native_event_replay_key("evt-1"),
            native_event_replay_key("evt-1 ")
        );
        let durable = ReplayLedger::in_memory();
        assert!(durable.claim("line", "evt-1").unwrap());
        assert!(!durable.claim("line", "evt-1 ").unwrap());
    }

    #[tokio::test]
    async fn oversized_callback_batches_are_rejected_as_payload_too_large() {
        let webhook_secret = ["native", "email", "webhook", "sentinel"].join("-");
        let owner = ["owner", "example.invalid"].join("@");
        let sender = ["sender", "example.invalid"].join("@");
        let config = EmailConfig::new(
            &owner,
            ["native", "email", "key", "sentinel"].join("-"),
            &webhook_secret,
        )
        .unwrap();
        let adapter = EmailAdapter::new(config, adapter_internal_secret()).unwrap();
        let adapter = Arc::new(NativePushAdapter::Email(Box::new(adapter)));
        let (queue, _receiver) = mpsc::channel(NATIVE_INGRESS_QUEUE_CAPACITY);
        let mut endpoints = BTreeMap::new();
        endpoints.insert("email", NativePushEndpoint::new(adapter, queue));
        let messages: Vec<Value> = (0..=NATIVE_INGRESS_QUEUE_CAPACITY)
            .map(|index| {
                json!({
                    "from": sender.clone(),
                    "to": owner.clone(),
                    "text": format!("message-{index}"),
                    "message_id": format!("<batch-{index}@{}>", ["example", "invalid"].join("."))
                })
            })
            .collect();
        let body = Bytes::from(serde_json::to_vec(&json!({ "messages": messages })).unwrap());
        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_str(&format!("Bearer {webhook_secret}")).unwrap(),
        );
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"oversized-email").unwrap()));
        let response = native_webhook(
            State(NativeIngressState {
                endpoints: Arc::new(endpoints),
                senders: NativeSenderPolicy::new(pairing, Vec::new()),
            }),
            Path("email".to_owned()),
            Query(HashMap::new()),
            headers,
            body,
        )
        .await;
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }

    /// QQ callbacks rejected by sender authorization or by a full ingress
    /// queue never consume their replay key, so the provider's legitimate
    /// retry of the exact same callback stays admissible.
    #[tokio::test]
    async fn rejected_qq_callbacks_do_not_consume_their_replay_key() {
        let webhook_secret = "native-qq-hmac-secret-sentinel";
        let config =
            QqConfig::new("1024", "native-qq-app-secret-sentinel", webhook_secret).unwrap();
        let adapter = Arc::new(NativePushAdapter::Qq(Box::new(
            QqAdapter::new(config, adapter_internal_secret()).unwrap(),
        )));
        let (queue, mut receiver) = mpsc::channel(1);
        let mut endpoints = BTreeMap::new();
        endpoints.insert("qq", NativePushEndpoint::new(adapter, queue));
        let pairing = Arc::new(Mutex::new(
            PairingGate::new(b"qq-replay-rejection").unwrap(),
        ));
        let state = NativeIngressState {
            endpoints: Arc::new(endpoints),
            senders: NativeSenderPolicy::new(pairing, vec!["qq:openid_allowed".to_owned()]),
        };
        let timestamp = OffsetDateTime::now_utc().unix_timestamp().to_string();

        // An unauthorized sender's callback is dropped before the replay
        // commit, so repeating the exact tuple is re-verified and dropped
        // again instead of being answered as a replay.
        let intruder = native_test_qq_body("qq-unauthorized", "openid_intruder");
        for _ in 0..2 {
            let (status, response) =
                native_test_qq_response(&state, &intruder, &timestamp, webhook_secret).await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(response, json!({ "accepted": 0 }));
        }

        // A backpressure-rejected delivery never consumes its replay key
        // either: the single-slot queue is occupied, the callback is
        // refused with 429, and the exact same tuple is admitted once the
        // queue drains.
        let filler = NativePushItem {
            turn: NativeInboundTurn::new(
                NativeLoopPlatform::Qq,
                "openid_allowed",
                "openid_allowed",
                "hi",
            ),
            reply: NativeReplyTarget::Text("openid_allowed".to_owned()),
        };
        state
            .endpoints
            .get("qq")
            .unwrap()
            .queue
            .try_send(filler)
            .unwrap();
        let allowed = native_test_qq_body("qq-backpressure", "openid_allowed");
        let (status, response) =
            native_test_qq_response(&state, &allowed, &timestamp, webhook_secret).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(response, json!({ "error": "Native platform loop is busy" }));
        assert!(receiver.try_recv().is_ok());
        let (status, response) =
            native_test_qq_response(&state, &allowed, &timestamp, webhook_secret).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(response, json!({ "accepted": 1 }));
        assert!(receiver.try_recv().is_ok());

        // Once admitted, the tuple's replay key is committed and the exact
        // same callback is refused.
        let (status, response) =
            native_test_qq_response(&state, &allowed, &timestamp, webhook_secret).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(
            response,
            json!({ "error": "Native webhook authentication failed" })
        );
    }

    fn native_test_dingtalk_signature(secret: &str, timestamp: &str) -> String {
        let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes()).unwrap();
        mac.update(format!("{timestamp}\n{secret}").as_bytes());
        base64::engine::general_purpose::STANDARD.encode(mac.finalize().into_bytes())
    }

    async fn native_test_dingtalk_response(
        state: &NativeIngressState,
        headers: &HeaderMap,
        body: &str,
    ) -> (StatusCode, Value) {
        let response = native_webhook(
            State(state.clone()),
            Path("dingtalk".to_owned()),
            Query(HashMap::new()),
            headers.clone(),
            Bytes::from(body.to_owned()),
        )
        .await;
        let status = response.status();
        let raw = axum::body::to_bytes(response.into_body(), 8_192)
            .await
            .unwrap();
        (status, serde_json::from_slice(&raw).unwrap_or(Value::Null))
    }

    fn native_test_wecom_signature(
        token: &str,
        timestamp: &str,
        nonce: &str,
        body: &str,
    ) -> String {
        let mut parts = [token, timestamp, nonce, body];
        parts.sort_unstable();
        hex::encode(sha1_digest(parts.concat().as_bytes()))
    }

    fn native_test_callback_item(platform: NativeLoopPlatform, sender: &str) -> NativePushItem {
        NativePushItem {
            turn: NativeInboundTurn::new(platform, sender, sender, "queued"),
            reply: NativeReplyTarget::Text(sender.to_owned()),
        }
    }

    #[tokio::test]
    async fn dingtalk_authenticates_before_json_and_defers_replay_until_admission() {
        let secret = "SEC-native-dingtalk-replay-test";
        let adapter = Arc::new(NativePushAdapter::DingTalk(Box::new(
            DingTalkAdapter::new(
                DingTalkConfig::new("native-dingtalk-access", secret).unwrap(),
                adapter_internal_secret(),
            )
            .unwrap(),
        )));
        let (queue, mut receiver) = mpsc::channel(1);
        let mut endpoints = BTreeMap::new();
        endpoints.insert("dingtalk", NativePushEndpoint::new(adapter, queue));
        let state = NativeIngressState {
            endpoints: Arc::new(endpoints),
            senders: NativeSenderPolicy::new(
                Arc::new(Mutex::new(
                    PairingGate::new(b"native-dingtalk-replay-test").unwrap(),
                )),
                vec!["dingtalk:staff-allowed".to_owned()],
            ),
        };
        let timestamp = (OffsetDateTime::now_utc().unix_timestamp_nanos() / 1_000_000).to_string();
        let headers_for = |signature: &str, timestamp: &str| {
            let mut headers = HeaderMap::new();
            headers.insert("timestamp", HeaderValue::from_str(timestamp).unwrap());
            headers.insert("sign", HeaderValue::from_str(signature).unwrap());
            headers
        };

        let forged = native_webhook(
            State(state.clone()),
            Path("dingtalk".to_owned()),
            Query(HashMap::new()),
            headers_for("Zm9yZ2Vk", &timestamp),
            Bytes::from_static(b"{not-json"),
        )
        .await;
        assert_eq!(forged.status(), StatusCode::UNAUTHORIZED);

        for (sender, nonce) in [("staff-intruder", "a"), ("staff-allowed", "b")] {
            let body = json!({
                "msgtype": "text",
                "conversationId": "native-replay",
                "senderStaffId": sender,
                "text": { "content": format!("message-{nonce}") },
            })
            .to_string();
            let signature = native_test_dingtalk_signature(secret, &timestamp);
            if sender == "staff-allowed" {
                state
                    .endpoints
                    .get("dingtalk")
                    .unwrap()
                    .queue
                    .try_send(native_test_callback_item(
                        NativeLoopPlatform::DingTalk,
                        sender,
                    ))
                    .unwrap();
            }
            let first = native_webhook(
                State(state.clone()),
                Path("dingtalk".to_owned()),
                Query(HashMap::new()),
                headers_for(&signature, &timestamp),
                Bytes::from(body.clone()),
            )
            .await;
            let second = native_webhook(
                State(state.clone()),
                Path("dingtalk".to_owned()),
                Query(HashMap::new()),
                headers_for(&signature, &timestamp),
                Bytes::from(body),
            )
            .await;
            if sender == "staff-intruder" {
                assert_eq!(first.status(), StatusCode::OK);
                assert_eq!(second.status(), StatusCode::OK);
            } else {
                assert_eq!(first.status(), StatusCode::TOO_MANY_REQUESTS);
                assert!(receiver.try_recv().is_ok());
                let retry = native_webhook(
                    State(state.clone()),
                    Path("dingtalk".to_owned()),
                    Query(HashMap::new()),
                    headers_for(&signature, &timestamp),
                    Bytes::from(
                        json!({
                            "msgtype": "text",
                            "conversationId": "native-replay",
                            "senderStaffId": sender,
                            "text": { "content": format!("message-{nonce}") },
                        })
                        .to_string(),
                    ),
                )
                .await;
                assert_eq!(retry.status(), StatusCode::OK);
                assert!(receiver.try_recv().is_ok());
                assert_eq!(second.status(), StatusCode::TOO_MANY_REQUESTS);
            }
        }
    }

    /// A captured DingTalk `(timestamp, sign)` pair verifies for every body,
    /// so the first admitted callback must spend the pair: the same headers
    /// fail with 401 when the body they carry is replaced.
    #[tokio::test]
    async fn dingtalk_replayed_signature_cannot_be_replayed_with_a_modified_body() {
        let secret = "SEC-native-dingtalk-body-replay";
        let adapter = Arc::new(NativePushAdapter::DingTalk(Box::new(
            DingTalkAdapter::new(
                DingTalkConfig::new("native-dingtalk-access", secret).unwrap(),
                adapter_internal_secret(),
            )
            .unwrap(),
        )));
        let (queue, mut receiver) = mpsc::channel(NATIVE_INGRESS_QUEUE_CAPACITY);
        let mut endpoints = BTreeMap::new();
        endpoints.insert("dingtalk", NativePushEndpoint::new(adapter, queue));
        let state = NativeIngressState {
            endpoints: Arc::new(endpoints),
            senders: NativeSenderPolicy::new(
                Arc::new(Mutex::new(
                    PairingGate::new(b"native-dingtalk-body-replay").unwrap(),
                )),
                vec!["dingtalk:staff-allowed".to_owned()],
            ),
        };
        let timestamp = (OffsetDateTime::now_utc().unix_timestamp_nanos() / 1_000_000).to_string();
        let mut captured = HeaderMap::new();
        captured.insert("timestamp", HeaderValue::from_str(&timestamp).unwrap());
        captured.insert(
            "sign",
            HeaderValue::from_str(&native_test_dingtalk_signature(secret, &timestamp)).unwrap(),
        );
        let body = |text: &str| {
            json!({
                "msgtype": "text",
                "conversationId": "native-body-replay",
                "senderStaffId": "staff-allowed",
                "text": { "content": text },
            })
            .to_string()
        };

        // The captured callback is admitted and its tuple committed.
        let (status, response) =
            native_test_dingtalk_response(&state, &captured, &body("captured")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(response, json!({ "accepted": 1 }));
        assert_eq!(receiver.try_recv().unwrap().turn.text, "captured");

        // Replaying the captured headers with a modified body is refused as
        // a replay, and the forged turn never reaches the queue.
        let (status, response) =
            native_test_dingtalk_response(&state, &captured, &body("forged")).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(
            response,
            json!({ "error": "Native webhook authentication failed" })
        );
        // The unchanged body is refused as well.
        let (status, _) = native_test_dingtalk_response(&state, &captured, &body("captured")).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert!(receiver.try_recv().is_err());
    }

    #[tokio::test]
    async fn plaintext_wecom_replay_commits_only_after_sender_and_queue_admission() {
        let token = "native-wecom-replay-token";
        let adapter = WecomAdapter::new(
            WecomConfig::new("ww_corp", "native-wecom-corp-secret", "100001", token).unwrap(),
            adapter_internal_secret(),
        )
        .unwrap();
        let adapter = Arc::new(NativePushAdapter::Wecom(Box::new(
            NativeWecom::new(adapter).unwrap(),
        )));
        let (queue, mut receiver) = mpsc::channel(1);
        let mut endpoints = BTreeMap::new();
        endpoints.insert("wecom", NativePushEndpoint::new(adapter, queue));
        let state = NativeIngressState {
            endpoints: Arc::new(endpoints),
            senders: NativeSenderPolicy::new(
                Arc::new(Mutex::new(
                    PairingGate::new(b"native-wecom-replay-test").unwrap(),
                )),
                vec!["wecom:alice".to_owned()],
            ),
        };
        let timestamp = OffsetDateTime::now_utc().unix_timestamp().to_string();

        for sender in ["mallory", "alice"] {
            let nonce = format!("nonce-{sender}");
            let body = json!({
                "ToUserName": "ww_corp",
                "FromUserName": sender,
                "MsgType": "text",
                "Content": "retry me",
                "AgentID": 100_001,
            })
            .to_string();
            let signature = native_test_wecom_signature(token, &timestamp, &nonce, &body);
            let query = HashMap::from([
                ("timestamp".to_owned(), timestamp.clone()),
                ("nonce".to_owned(), nonce),
                ("msg_signature".to_owned(), signature),
            ]);
            if sender == "alice" {
                state
                    .endpoints
                    .get("wecom")
                    .unwrap()
                    .queue
                    .try_send(native_test_callback_item(NativeLoopPlatform::Wecom, sender))
                    .unwrap();
            }
            let response = native_webhook(
                State(state.clone()),
                Path("wecom".to_owned()),
                Query(query.clone()),
                HeaderMap::new(),
                Bytes::from(body.clone()),
            )
            .await;
            if sender == "mallory" {
                for _ in 0..2 {
                    let duplicate = native_webhook(
                        State(state.clone()),
                        Path("wecom".to_owned()),
                        Query(query.clone()),
                        HeaderMap::new(),
                        Bytes::from(body.clone()),
                    )
                    .await;
                    assert_eq!(duplicate.status(), StatusCode::OK);
                }
                assert_eq!(response.status(), StatusCode::OK);
            } else {
                assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
                assert!(receiver.try_recv().is_ok());
                let retry = native_webhook(
                    State(state.clone()),
                    Path("wecom".to_owned()),
                    Query(query.clone()),
                    HeaderMap::new(),
                    Bytes::from(body.clone()),
                )
                .await;
                assert_eq!(retry.status(), StatusCode::OK);
                assert!(receiver.try_recv().is_ok());
                let duplicate = native_webhook(
                    State(state.clone()),
                    Path("wecom".to_owned()),
                    Query(query),
                    HeaderMap::new(),
                    Bytes::from(body),
                )
                .await;
                assert_eq!(duplicate.status(), StatusCode::UNAUTHORIZED);
            }
        }
    }
}
