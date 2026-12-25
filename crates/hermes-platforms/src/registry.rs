//! Canonical typed registry of the gateway chat platforms.
//!
//! The registry is the single source of truth for the platform slugs, display
//! names, webhook routes, transport tiers, capability flags, default parity
//! tier, gateway ingress webhook authentication keys, and outbound adapter
//! configuration keys of every platform mounted by the gateway. The two key
//! roles are kept strictly separate: [`PlatformDescriptor::required_secret_keys`]
//! names the keys that authenticate inbound webhook traffic, while
//! [`PlatformDescriptor::outbound_config_keys`] names the keys that construct
//! and configure the outbound adapter.
//!
//! The registry is a typed catalog of names and flags only. The gateway and
//! its platform inspection commands read the same environment keys directly
//! from their own secret scopes and drive ordering, lookup, webhook paths, and
//! status reporting from this catalog; descriptor values never include secret
//! material.
//!
//! The canonical order groups the four built-in gateway adapters first (with
//! Telegram as the sole native bidirectional transport), followed by the four
//! core webhook-routed adapters, followed by the native gateway
//! loops and relay platforms in their published sequence. Native gateway
//! loops are not required to be contiguous: LINE, BlueBubbles, ntfy,
//! Weixin, QQ, and Home Assistant keep their later catalog positions.
//! [`PlatformRegistry::all`] always returns this order so JSON reports and
//! generated documentation remain byte-stable, and
//! [`PlatformRegistry::by_tier`] preserves it within each tier.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Maximum accepted length, in bytes, for a platform slug or alias lookup.
///
/// Longer inputs are rejected before any allocation so untrusted callers
/// cannot force unbounded normalization work.
pub const MAX_PLATFORM_LOOKUP_BYTES: usize = 64;

/// Transport tier describing how a platform reaches the gateway.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlatformTransportTier {
    /// Native bidirectional vendor transport (Telegram today).
    NativeBidirectional,
    /// Adapter built into the gateway (Discord, Slack, and the generic
    /// webhook).
    BuiltinGatewayAdapter,
    /// Core webhook-routed platform adapter (WhatsApp, Microsoft Graph,
    /// Matrix, and Mattermost).
    CoreWebhook,
    /// Native platform loop supervised by the gateway (Signal, DingTalk, Feishu,
    /// WeCom, SMS, Email, IRC, SimpleX, Google Chat, LINE, BlueBubbles,
    /// ntfy, Weixin, QQ, and Home Assistant): a vendor socket client or a
    /// signed vendor callback feeds gateway turns and replies leave through
    /// the vendor API, alongside the platform's relay webhook route.
    NativeGatewayLoop,
    /// Relay-dispatched platform adapter mounted under `/webhooks`.
    GatewayRelay,
}

impl PlatformTransportTier {
    /// Every transport tier in canonical order.
    pub const ALL: [Self; 5] = [
        Self::NativeBidirectional,
        Self::BuiltinGatewayAdapter,
        Self::CoreWebhook,
        Self::NativeGatewayLoop,
        Self::GatewayRelay,
    ];

    /// Stable lowercase tier label used by the [`PlatformRegistry`] report.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::NativeBidirectional => "native_bidirectional",
            Self::BuiltinGatewayAdapter => "builtin_gateway_adapter",
            Self::CoreWebhook => "core_webhook",
            Self::NativeGatewayLoop => "native_gateway_loop",
            Self::GatewayRelay => "gateway_relay",
        }
    }

    /// Whether this tier is one of the four built-in gateway adapters.
    #[must_use]
    pub const fn is_builtin(&self) -> bool {
        matches!(
            self,
            Self::NativeBidirectional | Self::BuiltinGatewayAdapter
        )
    }
}

impl fmt::Display for PlatformTransportTier {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl PartialEq<&str> for PlatformTransportTier {
    fn eq(&self, other: &&str) -> bool {
        self.as_str().eq_ignore_ascii_case(other)
    }
}

/// Honest default parity classification for a platform.
///
/// `Verified` means a verified two-way transport is shipped today; `Ported`
/// means a pure-Rust adapter and mounted route exist without a verified native
/// vendor transport.
#[derive(
    Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum PlatformParityTier {
    /// Verified native two-way transport.
    Verified,
    /// Ported adapter with a mounted route but no verified native transport.
    #[default]
    Ported,
}

impl PlatformParityTier {
    /// Every parity tier in canonical order.
    pub const ALL: [Self; 2] = [Self::Verified, Self::Ported];

    /// Stable lowercase parity label.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Verified => "verified",
            Self::Ported => "ported",
        }
    }

    /// Whether this tier claims a verified native transport.
    #[must_use]
    pub const fn is_verified(&self) -> bool {
        matches!(self, Self::Verified)
    }
}

impl fmt::Display for PlatformParityTier {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl PartialEq<&str> for PlatformParityTier {
    fn eq(&self, other: &&str) -> bool {
        self.as_str().eq_ignore_ascii_case(other)
    }
}

/// Alias for [`PlatformParityTier`].
pub type ParityTier = PlatformParityTier;

/// Ordered lifecycle state of a mounted platform.
///
/// The variants are ordered from the weakest to the strongest evidence:
/// `Mounted < Configured < Enabled < Running < RoundTripVerified`. The default
/// is [`PlatformRuntimeStatus::Mounted`], because a mounted route does not by
/// itself prove configuration, enablement, or a successful round trip.
#[derive(
    Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum PlatformRuntimeStatus {
    /// The webhook route is mounted.
    #[default]
    Mounted,
    /// Required configuration and secret keys are present.
    Configured,
    /// The operator has enabled the platform.
    Enabled,
    /// The runtime is serving inbound and outbound traffic.
    Running,
    /// A full inbound-to-outbound two-way round trip has been verified.
    RoundTripVerified,
}

impl PlatformRuntimeStatus {
    /// Every runtime state in ascending order.
    pub const ALL: [Self; 5] = [
        Self::Mounted,
        Self::Configured,
        Self::Enabled,
        Self::Running,
        Self::RoundTripVerified,
    ];

    /// Stable lowercase state label.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Mounted => "mounted",
            Self::Configured => "configured",
            Self::Enabled => "enabled",
            Self::Running => "running",
            Self::RoundTripVerified => "round_trip_verified",
        }
    }

    /// Zero-based ordinal position in the lifecycle.
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::Mounted => 0,
            Self::Configured => 1,
            Self::Enabled => 2,
            Self::Running => 3,
            Self::RoundTripVerified => 4,
        }
    }

    /// The next state in the lifecycle, or `None` at the terminal state.
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub const fn next(self) -> Option<Self> {
        match self {
            Self::Mounted => Some(Self::Configured),
            Self::Configured => Some(Self::Enabled),
            Self::Enabled => Some(Self::Running),
            Self::Running => Some(Self::RoundTripVerified),
            Self::RoundTripVerified => None,
        }
    }

    /// Whether this state is at least as advanced as `other`.
    #[must_use]
    pub const fn is_at_least(&self, other: Self) -> bool {
        self.rank() >= other.rank()
    }

    /// Whether a transition from this state to `next` is legal.
    ///
    /// A state may stay where it is or advance exactly one step; skipping
    /// states and moving backwards are both rejected.
    #[must_use]
    pub const fn can_transition_to(&self, next: Self) -> bool {
        matches!(self.next(), Some(step) if step.rank() == next.rank())
            || self.rank() == next.rank()
    }

    /// Whether this state records a verified two-way round trip.
    #[must_use]
    pub const fn is_round_trip_verified(&self) -> bool {
        matches!(self, Self::RoundTripVerified)
    }
}

impl fmt::Display for PlatformRuntimeStatus {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl PartialEq<&str> for PlatformRuntimeStatus {
    fn eq(&self, other: &&str) -> bool {
        self.as_str().eq_ignore_ascii_case(other)
    }
}

/// Feature flags and acknowledgement constraints for one platform.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PlatformCapabilities {
    /// Whether the integration can target or preserve platform threads.
    pub supports_threads: bool,
    /// Whether outbound media attachments are accepted.
    pub supports_media: bool,
    /// Whether native slash commands are exposed.
    pub supports_slash_commands: bool,
    /// Whether interactive approval prompts are supported.
    pub supports_approvals: bool,
    /// Whether the platform supports outbound push delivery.
    pub supports_outbound_push: bool,
    /// Maximum time, in milliseconds, the platform allows before an inbound
    /// webhook must be acknowledged. `None` means no explicit deadline is
    /// advertised by this integration.
    pub ack_deadline_ms: Option<u64>,
}

/// Static metadata for one gateway platform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub struct PlatformDescriptor {
    /// Canonical lowercase platform slug.
    pub slug: &'static str,
    /// Human-readable platform name.
    pub display_name: &'static str,
    /// Gateway webhook path, or `None` when the platform has no ingress route.
    pub webhook_path: Option<&'static str>,
    /// Transport tier.
    pub tier: PlatformTransportTier,
    /// Capability flags and acknowledgement constraints.
    pub capabilities: PlatformCapabilities,
    /// Honest default parity tier.
    pub default_parity_tier: PlatformParityTier,
    /// Gateway ingress webhook authentication keys.
    ///
    /// Environment keys the gateway reads to authenticate inbound traffic on
    /// this platform's mounted route. Telegram authenticates its native
    /// bidirectional long-poll transport with its bot token; Discord, Slack,
    /// and the generic webhook authenticate their signed webhook routes with
    /// the shared `HERMES_GATEWAY_WEBHOOK_SECRET`; every core and relay
    /// platform authenticates with its per-platform webhook credential (for
    /// example `MATRIX_WEBHOOK_TOKEN`, `MATTERMOST_WEBHOOK_TOKEN`,
    /// `SIGNAL_WEBHOOK_TOKEN`, and `NTFY_WEBHOOK_TOKEN`). Outbound adapter
    /// configuration keys never belong in this list; they are tracked
    /// separately in [`PlatformDescriptor::outbound_config_keys`].
    pub required_secret_keys: &'static [&'static str],
    /// Environment keys that construct and configure the platform's outbound
    /// adapter.
    ///
    /// These are the keys the platform inspection commands require, as a
    /// complete set, to build the platform's outbound adapter: for example
    /// `matrix` requires `MATRIX_HOMESERVER_URL` and `MATRIX_ACCESS_TOKEN`,
    /// `mattermost` requires `MATTERMOST_URL` and `MATTERMOST_TOKEN`,
    /// `signal` requires `SIGNAL_HTTP_URL` and `SIGNAL_ACCOUNT`, `ntfy`
    /// requires only `NTFY_SERVER_URL` because its `NTFY_AUTH_TOKEN` is
    /// optional, and `line` requires both `LINE_CHANNEL_ACCESS_TOKEN` and
    /// `LINE_CHANNEL_SECRET`. A key that the adapter genuinely needs for both
    /// roles (such as `LINE_CHANNEL_SECRET`) appears in this list and in
    /// [`PlatformDescriptor::required_secret_keys`]. For a
    /// [`PlatformTransportTier::NativeGatewayLoop`] platform the list is the
    /// complete key set the gateway requires before it mounts the native
    /// loop, for example `IRC_SERVER`, `IRC_NICK`, and `IRC_CHANNEL` for
    /// `irc` or `SIMPLEX_WS_URL` for `simplex`. An empty list means the
    /// platform's outbound adapter is constructed from programmatically
    /// supplied configuration and no environment keys configure its outbound
    /// delivery; only keys the product actually reads are recorded. Complete
    /// alternative authentication-mode sets are listed separately by
    /// [`PlatformDescriptor::alternate_config_key_sets`].
    pub outbound_config_keys: &'static [&'static str],
}

impl PlatformDescriptor {
    /// Default runtime status for a freshly mounted descriptor.
    ///
    /// Telegram is the only platform with a verified native bidirectional
    /// transport, so it starts at
    /// [`PlatformRuntimeStatus::RoundTripVerified`]. Every other platform
    /// starts at [`PlatformRuntimeStatus::Mounted`] until its configuration,
    /// enablement, operation, and round trip are observed independently;
    /// a native gateway loop is only verified against loopback fixtures, so
    /// it also starts at [`PlatformRuntimeStatus::Mounted`].
    #[must_use]
    pub const fn default_runtime_status(&self) -> PlatformRuntimeStatus {
        match self.tier {
            PlatformTransportTier::NativeBidirectional => PlatformRuntimeStatus::RoundTripVerified,
            PlatformTransportTier::BuiltinGatewayAdapter
            | PlatformTransportTier::CoreWebhook
            | PlatformTransportTier::NativeGatewayLoop
            | PlatformTransportTier::GatewayRelay => PlatformRuntimeStatus::Mounted,
        }
    }

    /// Whether this descriptor is round-trip verified by default.
    #[must_use]
    pub const fn is_round_trip_verified(&self) -> bool {
        self.default_runtime_status().is_round_trip_verified()
    }

    /// Whether `key` is one of this platform's gateway ingress webhook
    /// authentication keys.
    ///
    /// Matching trims surrounding whitespace and ignores ASCII case.
    #[must_use]
    pub fn requires_secret_key(&self, key: &str) -> bool {
        let candidate = key.trim();
        self.required_secret_keys
            .iter()
            .any(|required| required.eq_ignore_ascii_case(candidate))
    }

    /// Whether `key` is one of this platform's outbound adapter
    /// configuration keys.
    ///
    /// Matching trims surrounding whitespace and ignores ASCII case.
    #[must_use]
    pub fn requires_outbound_config_key(&self, key: &str) -> bool {
        let candidate = key.trim();
        self.outbound_config_keys
            .iter()
            .any(|required| required.eq_ignore_ascii_case(candidate))
    }

    /// Complete alternative key sets that configure a supported auth mode.
    #[must_use]
    pub const fn alternate_config_key_sets(&self) -> &'static [&'static [&'static str]] {
        match self.slug.as_bytes() {
            b"email" => EMAIL_MAILBOX_CONFIG_KEY_SETS,
            b"google_chat" => GOOGLE_CHAT_SERVICE_ACCOUNT_CONFIG_KEY_SETS,
            _ => NO_ALTERNATE_CONFIG_KEY_SETS,
        }
    }

    /// Whether any complete ingress, outbound, or alternate mode is configured.
    #[must_use]
    pub fn is_configured_by<F>(&self, has_key: F) -> bool
    where
        F: Fn(&str) -> bool,
    {
        let complete = |keys: &[&str]| !keys.is_empty() && keys.iter().all(|key| has_key(key));
        complete(self.required_secret_keys)
            || complete(self.outbound_config_keys)
            || self
                .alternate_config_key_sets()
                .iter()
                .any(|keys| complete(keys))
    }
}

/// Exact-size iterator over the platforms in one transport tier.
struct PlatformTierIter {
    inner: std::slice::Iter<'static, PlatformDescriptor>,
    tier: PlatformTransportTier,
    remaining: usize,
}

impl Iterator for PlatformTierIter {
    type Item = &'static PlatformDescriptor;

    fn next(&mut self) -> Option<Self::Item> {
        for descriptor in self.inner.by_ref() {
            if descriptor.tier == self.tier {
                self.remaining = self.remaining.saturating_sub(1);
                return Some(descriptor);
            }
        }
        self.remaining = 0;
        None
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for PlatformTierIter {}

/// Query surface over the canonical 23-platform registry.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PlatformRegistry;

impl PlatformRegistry {
    /// Every registered platform in deterministic canonical order.
    ///
    /// The order is four built-in gateway adapters, four core webhook-routed
    /// adapters, fifteen native gateway loops, and no gateway relay
    /// adapters.
    #[must_use]
    pub fn all() -> &'static [PlatformDescriptor] {
        &PLATFORMS
    }

    /// Look up a platform by canonical slug or ASCII alias.
    ///
    /// The lookup trims surrounding ASCII spaces and compares ASCII
    /// case-insensitively. Hyphens are treated as underscores. Empty, longer
    /// than [`MAX_PLATFORM_LOOKUP_BYTES`], control-character, non-ASCII, and
    /// otherwise malformed inputs return `None` without panicking.
    #[must_use]
    pub fn find(slug_or_alias: &str) -> Option<&'static PlatformDescriptor> {
        let normalized = normalize_lookup(slug_or_alias)?;
        let candidate = normalized.as_str();
        PLATFORMS.iter().find(|descriptor| {
            descriptor.slug == candidate || aliases_for(descriptor.slug).contains(&candidate)
        })
    }

    /// Alias for [`PlatformRegistry::find`] used by the gateway inspection
    /// surfaces. Lookup is bounded to [`MAX_PLATFORM_LOOKUP_BYTES`], trims
    /// surrounding ASCII whitespace, and matches canonical slugs and aliases
    /// case-insensitively.
    #[must_use]
    pub fn lookup(slug_or_alias: &str) -> Option<&'static PlatformDescriptor> {
        Self::find(slug_or_alias)
    }

    /// Platforms in one transport tier, preserving canonical order.
    ///
    /// The returned iterator is exact-sized, so callers can obtain the count
    /// with `.len()` without consuming it. Tiers are not required to be
    /// contiguous in the canonical registry order.
    pub fn by_tier(
        tier: PlatformTransportTier,
    ) -> impl ExactSizeIterator<Item = &'static PlatformDescriptor> {
        let remaining = PLATFORMS
            .iter()
            .filter(|descriptor| descriptor.tier == tier)
            .count();
        PlatformTierIter {
            inner: PLATFORMS.iter(),
            tier,
            remaining,
        }
    }

    /// Exact platform counts as
    /// `(builtin, core_webhook, native_gateway_loop, gateway_relay, total)`.
    ///
    /// Built-in platforms include both the native bidirectional transport and
    /// the built-in gateway adapters.
    #[must_use]
    pub fn counts() -> (usize, usize, usize, usize, usize) {
        let mut builtin = 0;
        let mut core_webhook = 0;
        let mut native_gateway_loop = 0;
        let mut gateway_relay = 0;
        for descriptor in &PLATFORMS {
            match descriptor.tier {
                PlatformTransportTier::NativeBidirectional
                | PlatformTransportTier::BuiltinGatewayAdapter => builtin += 1,
                PlatformTransportTier::CoreWebhook => core_webhook += 1,
                PlatformTransportTier::NativeGatewayLoop => native_gateway_loop += 1,
                PlatformTransportTier::GatewayRelay => gateway_relay += 1,
            }
        }
        (
            builtin,
            core_webhook,
            native_gateway_loop,
            gateway_relay,
            PLATFORMS.len(),
        )
    }

    /// Default runtime status for a slug or alias, when registered.
    #[must_use]
    pub fn default_runtime_status(slug_or_alias: &str) -> Option<PlatformRuntimeStatus> {
        Self::find(slug_or_alias).map(PlatformDescriptor::default_runtime_status)
    }
}

/// Normalize a lookup value to lowercase ASCII with hyphen-to-underscore
/// canonicalization, rejecting unsafe or oversized input.
fn normalize_lookup(input: &str) -> Option<String> {
    if input.len() > MAX_PLATFORM_LOOKUP_BYTES || input.chars().any(char::is_control) {
        return None;
    }
    let trimmed = input.trim_matches(|ch: char| ch.is_ascii_whitespace());
    if trimmed.is_empty() {
        return None;
    }
    let mut normalized = String::with_capacity(trimmed.len());
    for ch in trimmed.chars() {
        if !ch.is_ascii() {
            return None;
        }
        let lowered = ch.to_ascii_lowercase();
        match lowered {
            'a'..='z' | '0'..='9' => normalized.push(lowered),
            '_' | '-' => normalized.push('_'),
            _ => return None,
        }
    }
    Some(normalized)
}

/// Non-canonical aliases accepted by [`PlatformRegistry::find`].
fn aliases_for(slug: &str) -> &'static [&'static str] {
    match slug {
        "telegram" => &["tg", "telegram_bot"],
        "discord" => &["discord_bot"],
        "slack" => &["slack_bot"],
        "webhook" => &["webhooks", "generic_webhook"],
        "whatsapp" => &["whats_app", "wa"],
        "msgraph" => &[
            "ms_graph",
            "microsoft_graph",
            "teams",
            "msteams",
            "microsoft_teams",
        ],
        "matrix" => &["matrix_client"],
        "mattermost" => &["matter_most"],
        "signal" => &["signal_cli"],
        "google_chat" => &["googlechat", "gchat"],
        "line" => &["line_messaging", "line_bot"],
        "bluebubbles" => &["blue_bubbles"],
        "dingtalk" => &["ding_talk"],
        "feishu" => &["lark"],
        "wecom" => &["we_com", "wechat_work", "wechat_enterprise"],
        "weixin" => &["wechat", "wechat_mp", "wechat_official_account"],
        "qq" => &["qq_bot"],
        "sms" => &["twilio"],
        "email" => &["e_mail", "mail"],
        "irc" => &["ircv3"],
        "simplex" => &["simple_x"],
        "home_assistant" => &["homeassistant", "hass", "ha"],
        _ => &[],
    }
}

// Capability presets keep the descriptor table readable and consistent.
const PUSH_ONLY: PlatformCapabilities = PlatformCapabilities {
    supports_threads: false,
    supports_media: false,
    supports_slash_commands: false,
    supports_approvals: false,
    supports_outbound_push: true,
    ack_deadline_ms: None,
};

const THREADS_AND_PUSH: PlatformCapabilities = PlatformCapabilities {
    supports_threads: true,
    supports_media: false,
    supports_slash_commands: false,
    supports_approvals: false,
    supports_outbound_push: true,
    ack_deadline_ms: None,
};

const TELEGRAM_CAPABILITIES: PlatformCapabilities = PlatformCapabilities {
    supports_threads: true,
    supports_media: true,
    supports_slash_commands: true,
    supports_approvals: true,
    supports_outbound_push: true,
    ack_deadline_ms: None,
};

const DISCORD_CAPABILITIES: PlatformCapabilities = PlatformCapabilities {
    supports_threads: true,
    supports_media: false,
    supports_slash_commands: true,
    supports_approvals: true,
    supports_outbound_push: true,
    ack_deadline_ms: None,
};

const SLACK_CAPABILITIES: PlatformCapabilities = PlatformCapabilities {
    supports_threads: true,
    supports_media: false,
    supports_slash_commands: true,
    supports_approvals: true,
    supports_outbound_push: true,
    ack_deadline_ms: Some(3_000),
};

const WEBHOOK_CAPABILITIES: PlatformCapabilities = PlatformCapabilities {
    supports_threads: false,
    supports_media: false,
    supports_slash_commands: false,
    supports_approvals: true,
    supports_outbound_push: true,
    ack_deadline_ms: None,
};

const MATTERMOST_CAPABILITIES: PlatformCapabilities = PlatformCapabilities {
    supports_threads: true,
    supports_media: false,
    supports_slash_commands: true,
    supports_approvals: false,
    supports_outbound_push: true,
    ack_deadline_ms: None,
};

const GOOGLE_CHAT_CAPABILITIES: PlatformCapabilities = PlatformCapabilities {
    supports_threads: true,
    supports_media: false,
    supports_slash_commands: true,
    supports_approvals: false,
    supports_outbound_push: true,
    ack_deadline_ms: None,
};

// Gateway ingress webhook authentication keys, kept in the order the catalog
// reports them. Telegram authenticates its native long-poll transport with
// its bot token; the three built-in webhook routes share the generic webhook
// secret; every core and relay platform carries its own webhook credential.
const TELEGRAM_SECRETS: &[&str] = &["TELEGRAM_BOT_TOKEN"];
const DISCORD_SECRETS: &[&str] = &["HERMES_GATEWAY_WEBHOOK_SECRET"];
const SLACK_SECRETS: &[&str] = &["HERMES_GATEWAY_WEBHOOK_SECRET"];
const WEBHOOK_SECRETS: &[&str] = &["HERMES_GATEWAY_WEBHOOK_SECRET"];
const WHATSAPP_SECRETS: &[&str] = &["WHATSAPP_APP_SECRET", "WHATSAPP_VERIFY_TOKEN"];
const MSGRAPH_SECRETS: &[&str] = &["MSGRAPH_CLIENT_STATE"];
const MATRIX_SECRETS: &[&str] = &["MATRIX_WEBHOOK_TOKEN"];
const MATTERMOST_SECRETS: &[&str] = &["MATTERMOST_WEBHOOK_TOKEN"];
const SIGNAL_SECRETS: &[&str] = &["SIGNAL_WEBHOOK_TOKEN"];
const GOOGLE_CHAT_SECRETS: &[&str] = &["GOOGLE_CHAT_WEBHOOK_TOKEN"];
const LINE_SECRETS: &[&str] = &["LINE_CHANNEL_SECRET"];
const BLUEBUBBLES_SECRETS: &[&str] = &["BLUEBUBBLES_WEBHOOK_TOKEN"];
const NTFY_SECRETS: &[&str] = &["NTFY_WEBHOOK_TOKEN"];
const DINGTALK_SECRETS: &[&str] = &["DINGTALK_WEBHOOK_TOKEN"];
const FEISHU_SECRETS: &[&str] = &["FEISHU_WEBHOOK_TOKEN"];
const WECOM_SECRETS: &[&str] = &["WECOM_WEBHOOK_TOKEN"];
const WEIXIN_SECRETS: &[&str] = &["WEIXIN_WEBHOOK_TOKEN"];
const QQ_SECRETS: &[&str] = &["QQ_WEBHOOK_TOKEN"];
const SMS_SECRETS: &[&str] = &["SMS_WEBHOOK_TOKEN"];
const EMAIL_SECRETS: &[&str] = &["EMAIL_WEBHOOK_TOKEN"];
const IRC_SECRETS: &[&str] = &["IRC_WEBHOOK_TOKEN"];
const SIMPLEX_SECRETS: &[&str] = &["SIMPLEX_WEBHOOK_TOKEN"];
const HOME_ASSISTANT_SECRETS: &[&str] = &["HOME_ASSISTANT_WEBHOOK_TOKEN"];

// Outbound adapter configuration keys, kept in the order the adapters report
// them. Only platforms whose outbound adapters are configured from
// environment keys carry entries; `NTFY_AUTH_TOKEN` stays off the ntfy list
// because the adapter treats it as optional.
const TELEGRAM_OUTBOUND: &[&str] = &["TELEGRAM_BOT_TOKEN"];
const WHATSAPP_OUTBOUND: &[&str] = &[
    "WHATSAPP_PHONE_NUMBER_ID",
    "WHATSAPP_ACCESS_TOKEN",
    "WHATSAPP_APP_SECRET",
    "WHATSAPP_VERIFY_TOKEN",
];
const MSGRAPH_OUTBOUND: &[&str] = &[
    "MSGRAPH_TENANT_ID",
    "MSGRAPH_ACCESS_TOKEN",
    "MSGRAPH_CLIENT_STATE",
];
const MATRIX_OUTBOUND: &[&str] = &["MATRIX_HOMESERVER_URL", "MATRIX_ACCESS_TOKEN"];
const MATTERMOST_OUTBOUND: &[&str] = &["MATTERMOST_URL", "MATTERMOST_TOKEN"];
const SIGNAL_OUTBOUND: &[&str] = &["SIGNAL_HTTP_URL", "SIGNAL_ACCOUNT"];
const NTFY_OUTBOUND: &[&str] = &["NTFY_SERVER_URL"];
const LINE_OUTBOUND: &[&str] = &["LINE_CHANNEL_ACCESS_TOKEN", "LINE_CHANNEL_SECRET"];

// Native gateway loop outbound configuration keys. Ingress credentials stay
// in `required_secret_keys`; BlueBubbles derives its callback credential from
// the outbound server password, so `BLUEBUBBLES_WEBHOOK_TOKEN` is an ingress
// key and not a mandatory `BlueBubblesConfig::new` input. Home Assistant's
// `HomeAssistantConfig::new` takes its webhook secret as a constructor
// input, so `HOME_ASSISTANT_WEBHOOK_TOKEN` appears in both its ingress and
// outbound lists. Optional loop keys (such as `IRC_PORT`, `FEISHU_API_BASE`,
// or the optional ntfy bearer token) stay off these lists. Google Chat's
// callback credential is shared with its relay route, so
// `GOOGLE_CHAT_WEBHOOK_TOKEN` appears in both its ingress and outbound lists,
// while Weixin and QQ carry native-only callback credentials
// (`WEIXIN_CALLBACK_TOKEN`, `WEIXIN_ENCODING_AES_KEY`, and the Ed25519 seed)
// beside their relay tokens.
const DINGTALK_OUTBOUND: &[&str] = &["DINGTALK_ACCESS_TOKEN", "DINGTALK_SIGNING_SECRET"];
const FEISHU_OUTBOUND: &[&str] = &[
    "FEISHU_APP_ID",
    "FEISHU_APP_SECRET",
    "FEISHU_VERIFICATION_TOKEN",
    "FEISHU_ENCRYPT_KEY",
];
const WECOM_OUTBOUND: &[&str] = &[
    "WECOM_CORP_ID",
    "WECOM_SECRET",
    "WECOM_AGENT_ID",
    "WECOM_CALLBACK_TOKEN",
];
const SMS_OUTBOUND: &[&str] = &[
    "TWILIO_ACCOUNT_SID",
    "TWILIO_AUTH_TOKEN",
    "TWILIO_PHONE_NUMBER",
    "SMS_WEBHOOK_URL",
];
const EMAIL_OUTBOUND: &[&str] = &[
    "EMAIL_API_BASE",
    "EMAIL_API_KEY",
    "EMAIL_FROM_ADDRESS",
    "EMAIL_WEBHOOK_TOKEN",
];
const IRC_OUTBOUND: &[&str] = &["IRC_SERVER", "IRC_NICK", "IRC_CHANNEL"];
const SIMPLEX_OUTBOUND: &[&str] = &["SIMPLEX_WS_URL"];
const GOOGLE_CHAT_OUTBOUND: &[&str] = &["GOOGLE_CHAT_BEARER_TOKEN", "GOOGLE_CHAT_WEBHOOK_TOKEN"];
const BLUEBUBBLES_OUTBOUND: &[&str] = &["BLUEBUBBLES_SERVER_URL", "BLUEBUBBLES_SERVER_PASSWORD"];
const HOME_ASSISTANT_OUTBOUND: &[&str] = &[
    "HOME_ASSISTANT_API_BASE",
    "HOME_ASSISTANT_ACCESS_TOKEN",
    "HOME_ASSISTANT_WEBHOOK_TOKEN",
];
const WEIXIN_OUTBOUND: &[&str] = &[
    "WEIXIN_APP_ID",
    "WEIXIN_APP_SECRET",
    "WEIXIN_CALLBACK_TOKEN",
    "WEIXIN_ENCODING_AES_KEY",
];
const QQ_OUTBOUND: &[&str] = &["QQ_BOT_APP_ID", "QQ_BOT_SECRET", "QQ_ED25519_SEED"];

// Platforms whose outbound adapters are constructed from programmatically
// supplied configuration; no environment keys configure their outbound
// delivery.
const NO_OUTBOUND_KEYS: &[&str] = &[];

const NO_ALTERNATE_CONFIG_KEY_SETS: &[&[&str]] = &[];
const EMAIL_MAILBOX_CONFIG_KEY_SETS: &[&[&str]] = &[
    &[
        "EMAIL_IMAP_HOST",
        "EMAIL_IMAP_USER",
        "EMAIL_IMAP_PASSWORD",
        "EMAIL_SMTP_HOST",
        "EMAIL_SMTP_USER",
        "EMAIL_SMTP_PASSWORD",
        "EMAIL_FROM_ADDRESS",
        "EMAIL_TRUST_FROM_HEADER",
        "EMAIL_IMAP_AUTH_SERV_ID",
    ],
    &[
        "EMAIL_IMAP_HOST",
        "EMAIL_IMAP_USER",
        "EMAIL_IMAP_PASSWORD",
        "EMAIL_SMTP_HOST",
        "EMAIL_SMTP_USER",
        "EMAIL_SMTP_PASSWORD",
        "EMAIL_FROM_ADDRESS",
        "EMAIL_TRUST_FROM_HEADER",
        "EMAIL_TRUST_UNAUTHENTICATED_MAILBOX_FROM",
    ],
];
const GOOGLE_CHAT_SERVICE_ACCOUNT_CONFIG_KEY_SETS: &[&[&str]] = &[&[
    "GOOGLE_CHAT_SERVICE_ACCOUNT_EMAIL",
    "GOOGLE_CHAT_PRIVATE_KEY_PEM",
    "GOOGLE_CHAT_WEBHOOK_TOKEN",
]];

static PLATFORMS: [PlatformDescriptor; 23] = [
    PlatformDescriptor {
        slug: "telegram",
        display_name: "Telegram",
        webhook_path: Some("/webhooks/telegram"),
        tier: PlatformTransportTier::NativeBidirectional,
        capabilities: TELEGRAM_CAPABILITIES,
        default_parity_tier: PlatformParityTier::Verified,
        required_secret_keys: TELEGRAM_SECRETS,
        outbound_config_keys: TELEGRAM_OUTBOUND,
    },
    PlatformDescriptor {
        slug: "discord",
        display_name: "Discord",
        webhook_path: Some("/webhooks/discord"),
        tier: PlatformTransportTier::BuiltinGatewayAdapter,
        capabilities: DISCORD_CAPABILITIES,
        default_parity_tier: PlatformParityTier::Ported,
        required_secret_keys: DISCORD_SECRETS,
        outbound_config_keys: NO_OUTBOUND_KEYS,
    },
    PlatformDescriptor {
        slug: "slack",
        display_name: "Slack",
        webhook_path: Some("/webhooks/slack"),
        tier: PlatformTransportTier::BuiltinGatewayAdapter,
        capabilities: SLACK_CAPABILITIES,
        default_parity_tier: PlatformParityTier::Ported,
        required_secret_keys: SLACK_SECRETS,
        outbound_config_keys: NO_OUTBOUND_KEYS,
    },
    PlatformDescriptor {
        slug: "webhook",
        display_name: "Webhook",
        webhook_path: Some("/webhooks/webhook"),
        tier: PlatformTransportTier::BuiltinGatewayAdapter,
        capabilities: WEBHOOK_CAPABILITIES,
        default_parity_tier: PlatformParityTier::Ported,
        required_secret_keys: WEBHOOK_SECRETS,
        outbound_config_keys: NO_OUTBOUND_KEYS,
    },
    PlatformDescriptor {
        slug: "whatsapp",
        display_name: "WhatsApp",
        webhook_path: Some("/webhooks/whatsapp"),
        tier: PlatformTransportTier::CoreWebhook,
        capabilities: PUSH_ONLY,
        default_parity_tier: PlatformParityTier::Ported,
        required_secret_keys: WHATSAPP_SECRETS,
        outbound_config_keys: WHATSAPP_OUTBOUND,
    },
    PlatformDescriptor {
        slug: "msgraph",
        display_name: "Microsoft Teams",
        webhook_path: Some("/webhooks/msgraph"),
        tier: PlatformTransportTier::CoreWebhook,
        capabilities: PUSH_ONLY,
        default_parity_tier: PlatformParityTier::Ported,
        required_secret_keys: MSGRAPH_SECRETS,
        outbound_config_keys: MSGRAPH_OUTBOUND,
    },
    PlatformDescriptor {
        slug: "matrix",
        display_name: "Matrix",
        webhook_path: Some("/webhooks/matrix"),
        tier: PlatformTransportTier::CoreWebhook,
        capabilities: PUSH_ONLY,
        default_parity_tier: PlatformParityTier::Ported,
        required_secret_keys: MATRIX_SECRETS,
        outbound_config_keys: MATRIX_OUTBOUND,
    },
    PlatformDescriptor {
        slug: "mattermost",
        display_name: "Mattermost",
        webhook_path: Some("/webhooks/mattermost"),
        tier: PlatformTransportTier::CoreWebhook,
        capabilities: MATTERMOST_CAPABILITIES,
        default_parity_tier: PlatformParityTier::Ported,
        required_secret_keys: MATTERMOST_SECRETS,
        outbound_config_keys: MATTERMOST_OUTBOUND,
    },
    PlatformDescriptor {
        slug: "signal",
        display_name: "Signal",
        webhook_path: Some("/webhooks/signal"),
        tier: PlatformTransportTier::NativeGatewayLoop,
        capabilities: PUSH_ONLY,
        default_parity_tier: PlatformParityTier::Ported,
        required_secret_keys: SIGNAL_SECRETS,
        outbound_config_keys: SIGNAL_OUTBOUND,
    },
    PlatformDescriptor {
        slug: "dingtalk",
        display_name: "DingTalk",
        webhook_path: Some("/webhooks/dingtalk"),
        tier: PlatformTransportTier::NativeGatewayLoop,
        capabilities: PUSH_ONLY,
        default_parity_tier: PlatformParityTier::Ported,
        required_secret_keys: DINGTALK_SECRETS,
        outbound_config_keys: DINGTALK_OUTBOUND,
    },
    PlatformDescriptor {
        slug: "feishu",
        display_name: "Feishu",
        webhook_path: Some("/webhooks/feishu"),
        tier: PlatformTransportTier::NativeGatewayLoop,
        capabilities: PUSH_ONLY,
        default_parity_tier: PlatformParityTier::Ported,
        required_secret_keys: FEISHU_SECRETS,
        outbound_config_keys: FEISHU_OUTBOUND,
    },
    PlatformDescriptor {
        slug: "wecom",
        display_name: "WeCom",
        webhook_path: Some("/webhooks/wecom"),
        tier: PlatformTransportTier::NativeGatewayLoop,
        capabilities: PUSH_ONLY,
        default_parity_tier: PlatformParityTier::Ported,
        required_secret_keys: WECOM_SECRETS,
        outbound_config_keys: WECOM_OUTBOUND,
    },
    PlatformDescriptor {
        slug: "sms",
        display_name: "SMS",
        webhook_path: Some("/webhooks/sms"),
        tier: PlatformTransportTier::NativeGatewayLoop,
        capabilities: PUSH_ONLY,
        default_parity_tier: PlatformParityTier::Ported,
        required_secret_keys: SMS_SECRETS,
        outbound_config_keys: SMS_OUTBOUND,
    },
    PlatformDescriptor {
        slug: "email",
        display_name: "Email",
        webhook_path: Some("/webhooks/email"),
        tier: PlatformTransportTier::NativeGatewayLoop,
        capabilities: THREADS_AND_PUSH,
        default_parity_tier: PlatformParityTier::Ported,
        required_secret_keys: EMAIL_SECRETS,
        outbound_config_keys: EMAIL_OUTBOUND,
    },
    PlatformDescriptor {
        slug: "irc",
        display_name: "IRC",
        webhook_path: Some("/webhooks/irc"),
        tier: PlatformTransportTier::NativeGatewayLoop,
        capabilities: PUSH_ONLY,
        default_parity_tier: PlatformParityTier::Ported,
        required_secret_keys: IRC_SECRETS,
        outbound_config_keys: IRC_OUTBOUND,
    },
    PlatformDescriptor {
        slug: "simplex",
        display_name: "SimpleX",
        webhook_path: Some("/webhooks/simplex"),
        tier: PlatformTransportTier::NativeGatewayLoop,
        capabilities: PUSH_ONLY,
        default_parity_tier: PlatformParityTier::Ported,
        required_secret_keys: SIMPLEX_SECRETS,
        outbound_config_keys: SIMPLEX_OUTBOUND,
    },
    PlatformDescriptor {
        slug: "google_chat",
        display_name: "Google Chat",
        webhook_path: Some("/webhooks/google_chat"),
        tier: PlatformTransportTier::NativeGatewayLoop,
        capabilities: GOOGLE_CHAT_CAPABILITIES,
        default_parity_tier: PlatformParityTier::Ported,
        required_secret_keys: GOOGLE_CHAT_SECRETS,
        outbound_config_keys: GOOGLE_CHAT_OUTBOUND,
    },
    PlatformDescriptor {
        slug: "line",
        display_name: "LINE",
        webhook_path: Some("/webhooks/line"),
        tier: PlatformTransportTier::NativeGatewayLoop,
        capabilities: PUSH_ONLY,
        default_parity_tier: PlatformParityTier::Ported,
        required_secret_keys: LINE_SECRETS,
        outbound_config_keys: LINE_OUTBOUND,
    },
    PlatformDescriptor {
        slug: "bluebubbles",
        display_name: "BlueBubbles",
        webhook_path: Some("/webhooks/bluebubbles"),
        tier: PlatformTransportTier::NativeGatewayLoop,
        capabilities: PUSH_ONLY,
        default_parity_tier: PlatformParityTier::Ported,
        required_secret_keys: BLUEBUBBLES_SECRETS,
        outbound_config_keys: BLUEBUBBLES_OUTBOUND,
    },
    PlatformDescriptor {
        slug: "ntfy",
        display_name: "ntfy",
        webhook_path: Some("/webhooks/ntfy"),
        tier: PlatformTransportTier::NativeGatewayLoop,
        capabilities: PUSH_ONLY,
        default_parity_tier: PlatformParityTier::Ported,
        required_secret_keys: NTFY_SECRETS,
        outbound_config_keys: NTFY_OUTBOUND,
    },
    PlatformDescriptor {
        slug: "weixin",
        display_name: "Weixin",
        webhook_path: Some("/webhooks/weixin"),
        tier: PlatformTransportTier::NativeGatewayLoop,
        capabilities: PUSH_ONLY,
        default_parity_tier: PlatformParityTier::Ported,
        required_secret_keys: WEIXIN_SECRETS,
        outbound_config_keys: WEIXIN_OUTBOUND,
    },
    PlatformDescriptor {
        slug: "qq",
        display_name: "QQ",
        webhook_path: Some("/webhooks/qq"),
        tier: PlatformTransportTier::NativeGatewayLoop,
        capabilities: PUSH_ONLY,
        default_parity_tier: PlatformParityTier::Ported,
        required_secret_keys: QQ_SECRETS,
        outbound_config_keys: QQ_OUTBOUND,
    },
    PlatformDescriptor {
        slug: "home_assistant",
        display_name: "Home Assistant",
        webhook_path: Some("/webhooks/home_assistant"),
        tier: PlatformTransportTier::NativeGatewayLoop,
        capabilities: PUSH_ONLY,
        default_parity_tier: PlatformParityTier::Ported,
        required_secret_keys: HOME_ASSISTANT_SECRETS,
        outbound_config_keys: HOME_ASSISTANT_OUTBOUND,
    },
];

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    const EXPECTED_SLUGS: [&str; 23] = [
        "telegram",
        "discord",
        "slack",
        "webhook",
        "whatsapp",
        "msgraph",
        "matrix",
        "mattermost",
        "signal",
        "dingtalk",
        "feishu",
        "wecom",
        "sms",
        "email",
        "irc",
        "simplex",
        "google_chat",
        "line",
        "bluebubbles",
        "ntfy",
        "weixin",
        "qq",
        "home_assistant",
    ];

    const EXPECTED_WEBHOOK_PATHS: [&str; 23] = [
        "/webhooks/telegram",
        "/webhooks/discord",
        "/webhooks/slack",
        "/webhooks/webhook",
        "/webhooks/whatsapp",
        "/webhooks/msgraph",
        "/webhooks/matrix",
        "/webhooks/mattermost",
        "/webhooks/signal",
        "/webhooks/dingtalk",
        "/webhooks/feishu",
        "/webhooks/wecom",
        "/webhooks/sms",
        "/webhooks/email",
        "/webhooks/irc",
        "/webhooks/simplex",
        "/webhooks/google_chat",
        "/webhooks/line",
        "/webhooks/bluebubbles",
        "/webhooks/ntfy",
        "/webhooks/weixin",
        "/webhooks/qq",
        "/webhooks/home_assistant",
    ];

    const EXPECTED_NATIVE_GATEWAY_LOOPS: [&str; 15] = [
        "signal",
        "dingtalk",
        "feishu",
        "wecom",
        "sms",
        "email",
        "irc",
        "simplex",
        "google_chat",
        "line",
        "bluebubbles",
        "ntfy",
        "weixin",
        "qq",
        "home_assistant",
    ];

    #[test]
    fn all_platforms_have_exact_canonical_slugs_and_order() {
        let all = PlatformRegistry::all();
        assert_eq!(all.len(), 23);
        let slugs: Vec<&str> = all.iter().map(|descriptor| descriptor.slug).collect();
        assert_eq!(slugs, EXPECTED_SLUGS);

        let unique: BTreeSet<&str> = slugs.iter().copied().collect();
        assert_eq!(unique.len(), 23);
        assert_eq!(unique.len(), slugs.len());
    }

    #[test]
    fn webhook_paths_are_present_unique_and_exact() {
        let all = PlatformRegistry::all();
        let paths: Vec<&str> = all
            .iter()
            .filter_map(|descriptor| descriptor.webhook_path)
            .collect();
        assert_eq!(paths, EXPECTED_WEBHOOK_PATHS);
        assert_eq!(paths.len(), all.len());
        assert_eq!(
            all.iter()
                .filter(|descriptor| descriptor.webhook_path.is_none())
                .count(),
            0
        );

        let unique: BTreeSet<&str> = paths.iter().copied().collect();
        assert_eq!(unique.len(), paths.len());
        for path in paths {
            assert!(path.starts_with("/webhooks/"), "{path}");
            assert!(!path.ends_with('/'), "{path}");
        }
    }

    #[test]
    fn tier_counts_match_the_mounted_catalog() {
        assert_eq!(PlatformRegistry::counts(), (4, 4, 15, 0, 23));
        assert_eq!(
            PlatformRegistry::by_tier(PlatformTransportTier::NativeBidirectional).len(),
            1
        );
        assert_eq!(
            PlatformRegistry::by_tier(PlatformTransportTier::BuiltinGatewayAdapter).len(),
            3
        );
        assert_eq!(
            PlatformRegistry::by_tier(PlatformTransportTier::CoreWebhook).len(),
            4
        );
        assert_eq!(
            PlatformRegistry::by_tier(PlatformTransportTier::NativeGatewayLoop).len(),
            15
        );
        assert_eq!(
            PlatformRegistry::by_tier(PlatformTransportTier::GatewayRelay).len(),
            0
        );

        let total: usize = PlatformTransportTier::ALL
            .iter()
            .map(|tier| PlatformRegistry::by_tier(*tier).len())
            .sum();
        assert_eq!(total, 23);

        for tier in PlatformTransportTier::ALL {
            for descriptor in PlatformRegistry::by_tier(tier) {
                assert_eq!(descriptor.tier, tier, "{}", descriptor.slug);
            }
        }
        let native_loops: Vec<&str> =
            PlatformRegistry::by_tier(PlatformTransportTier::NativeGatewayLoop)
                .map(|descriptor| descriptor.slug)
                .collect();
        assert_eq!(native_loops, EXPECTED_NATIVE_GATEWAY_LOOPS);
    }

    #[test]
    fn native_gateway_loops_name_their_complete_mount_key_set() {
        for descriptor in PlatformRegistry::by_tier(PlatformTransportTier::NativeGatewayLoop) {
            assert_ne!(
                descriptor.outbound_config_keys.len(),
                0,
                "{}",
                descriptor.slug
            );
            assert!(
                descriptor.webhook_path.is_some(),
                "{} keeps its relay webhook route",
                descriptor.slug
            );
            assert_eq!(
                descriptor.default_runtime_status(),
                PlatformRuntimeStatus::Mounted,
                "{}",
                descriptor.slug
            );
        }
    }

    #[test]
    fn telegram_is_the_only_native_and_round_trip_verified_platform() {
        let all = PlatformRegistry::all();
        let native: Vec<&str> = all
            .iter()
            .filter(|descriptor| descriptor.tier == PlatformTransportTier::NativeBidirectional)
            .map(|descriptor| descriptor.slug)
            .collect();
        assert_eq!(native, ["telegram"]);

        let verified: Vec<&str> = all
            .iter()
            .filter(|descriptor| {
                descriptor.default_runtime_status() == PlatformRuntimeStatus::RoundTripVerified
            })
            .map(|descriptor| descriptor.slug)
            .collect();
        assert_eq!(verified, ["telegram"]);
        assert_eq!(
            PlatformRegistry::default_runtime_status("TELEGRAM"),
            Some(PlatformRuntimeStatus::RoundTripVerified)
        );

        for descriptor in all
            .iter()
            .filter(|descriptor| descriptor.slug != "telegram")
        {
            assert_eq!(
                descriptor.default_runtime_status(),
                PlatformRuntimeStatus::Mounted,
                "{}",
                descriptor.slug
            );
            assert!(!descriptor.is_round_trip_verified(), "{}", descriptor.slug);
            assert_eq!(
                descriptor.default_parity_tier,
                PlatformParityTier::Ported,
                "{}",
                descriptor.slug
            );
        }

        assert_eq!(
            PlatformRegistry::find("telegram").map(|descriptor| descriptor.default_parity_tier),
            Some(PlatformParityTier::Verified)
        );
    }

    #[test]
    fn slack_advertises_a_three_second_acknowledgement_deadline() {
        let Some(slack) = PlatformRegistry::find("slack") else {
            panic!("slack must be registered");
        };
        assert_eq!(slack.capabilities.ack_deadline_ms, Some(3_000));
        assert_eq!(
            PlatformRegistry::all()
                .iter()
                .filter(|descriptor| descriptor.capabilities.ack_deadline_ms.is_some())
                .count(),
            1
        );
    }

    #[test]
    fn lookup_accepts_canonical_slugs_aliases_case_and_spaces() {
        let cases = [
            ("telegram", "telegram"),
            ("  TELEGRAM  ", "telegram"),
            ("MS_GRAPH", "msgraph"),
            ("teams", "msgraph"),
            ("Microsoft-Graph", "msgraph"),
            ("WeChat", "weixin"),
            ("wechat_mp", "weixin"),
            ("HA", "home_assistant"),
            ("GCHAT", "google_chat"),
            ("google-chat", "google_chat"),
            (" lark ", "feishu"),
            ("twilio", "sms"),
            ("ircv3", "irc"),
        ];
        for (input, expected) in cases {
            let Some(descriptor) = PlatformRegistry::find(input) else {
                panic!("lookup failed for {input:?}");
            };
            assert_eq!(descriptor.slug, expected, "input={input:?}");
        }
    }

    #[test]
    fn lookup_rejects_empty_malformed_control_and_oversized_inputs() {
        let oversized = "a".repeat(MAX_PLATFORM_LOOKUP_BYTES + 1);
        let cases = [
            "",
            "   ",
            "unknown",
            "telegram/../slack",
            "telegram\n",
            "telegram\t",
            "telegram\0",
            "\u{7f}",
            "télegram",
            "google chat",
            oversized.as_str(),
        ];
        for input in cases {
            assert!(
                PlatformRegistry::find(input).is_none(),
                "lookup accepted invalid input {input:?}"
            );
        }
        assert!(PlatformRegistry::find(&"x".repeat(MAX_PLATFORM_LOOKUP_BYTES)).is_none());
    }

    #[test]
    fn every_descriptor_has_a_name_and_unique_uppercase_keys() {
        let mut ingress_keys = BTreeSet::new();
        let mut outbound_keys = BTreeSet::new();
        for descriptor in PlatformRegistry::all() {
            assert_ne!(descriptor.display_name.len(), 0, "{}", descriptor.slug);
            assert_ne!(
                descriptor.required_secret_keys.len(),
                0,
                "{}",
                descriptor.slug
            );
            let unique_ingress: BTreeSet<&str> =
                descriptor.required_secret_keys.iter().copied().collect();
            assert_eq!(
                unique_ingress.len(),
                descriptor.required_secret_keys.len(),
                "{}",
                descriptor.slug
            );
            let unique_outbound: BTreeSet<&str> =
                descriptor.outbound_config_keys.iter().copied().collect();
            assert_eq!(
                unique_outbound.len(),
                descriptor.outbound_config_keys.len(),
                "{}",
                descriptor.slug
            );
            for key in descriptor.required_secret_keys {
                assert_eq!(key.trim(), *key, "{}", descriptor.slug);
                assert!(
                    key.chars()
                        .all(|ch| ch.is_ascii_uppercase() || ch.is_ascii_digit() || ch == '_'),
                    "{}: {key}",
                    descriptor.slug
                );
                assert!(
                    descriptor.requires_secret_key(&key.to_ascii_lowercase()),
                    "{}: {key}",
                    descriptor.slug
                );
                ingress_keys.insert(*key);
            }
            for key in descriptor.outbound_config_keys {
                assert_eq!(key.trim(), *key, "{}", descriptor.slug);
                assert!(
                    key.chars()
                        .all(|ch| ch.is_ascii_uppercase() || ch.is_ascii_digit() || ch == '_'),
                    "{}: {key}",
                    descriptor.slug
                );
                assert!(
                    descriptor.requires_outbound_config_key(&key.to_ascii_lowercase()),
                    "{}: {key}",
                    descriptor.slug
                );
                outbound_keys.insert(*key);
            }
        }
        assert_eq!(ingress_keys.len(), 22);
        assert_eq!(outbound_keys.len(), 53);
    }

    /// Exact per-platform ingress and outbound key sets, pinned against the
    /// gateway webhook authentication reads and the outbound adapter
    /// constructor reads.
    #[test]
    fn ingress_and_outbound_keys_match_the_mounted_routes_and_adapters() {
        let expected: [(&str, &[&str], &[&str]); 16] = [
            ("telegram", &["TELEGRAM_BOT_TOKEN"], &["TELEGRAM_BOT_TOKEN"]),
            ("discord", &["HERMES_GATEWAY_WEBHOOK_SECRET"], &[]),
            ("slack", &["HERMES_GATEWAY_WEBHOOK_SECRET"], &[]),
            ("webhook", &["HERMES_GATEWAY_WEBHOOK_SECRET"], &[]),
            (
                "whatsapp",
                &["WHATSAPP_APP_SECRET", "WHATSAPP_VERIFY_TOKEN"],
                &[
                    "WHATSAPP_PHONE_NUMBER_ID",
                    "WHATSAPP_ACCESS_TOKEN",
                    "WHATSAPP_APP_SECRET",
                    "WHATSAPP_VERIFY_TOKEN",
                ],
            ),
            (
                "msgraph",
                &["MSGRAPH_CLIENT_STATE"],
                &[
                    "MSGRAPH_TENANT_ID",
                    "MSGRAPH_ACCESS_TOKEN",
                    "MSGRAPH_CLIENT_STATE",
                ],
            ),
            (
                "matrix",
                &["MATRIX_WEBHOOK_TOKEN"],
                &["MATRIX_HOMESERVER_URL", "MATRIX_ACCESS_TOKEN"],
            ),
            (
                "mattermost",
                &["MATTERMOST_WEBHOOK_TOKEN"],
                &["MATTERMOST_URL", "MATTERMOST_TOKEN"],
            ),
            (
                "signal",
                &["SIGNAL_WEBHOOK_TOKEN"],
                &["SIGNAL_HTTP_URL", "SIGNAL_ACCOUNT"],
            ),
            (
                "dingtalk",
                &["DINGTALK_WEBHOOK_TOKEN"],
                &["DINGTALK_ACCESS_TOKEN", "DINGTALK_SIGNING_SECRET"],
            ),
            (
                "feishu",
                &["FEISHU_WEBHOOK_TOKEN"],
                &[
                    "FEISHU_APP_ID",
                    "FEISHU_APP_SECRET",
                    "FEISHU_VERIFICATION_TOKEN",
                    "FEISHU_ENCRYPT_KEY",
                ],
            ),
            (
                "wecom",
                &["WECOM_WEBHOOK_TOKEN"],
                &[
                    "WECOM_CORP_ID",
                    "WECOM_SECRET",
                    "WECOM_AGENT_ID",
                    "WECOM_CALLBACK_TOKEN",
                ],
            ),
            (
                "sms",
                &["SMS_WEBHOOK_TOKEN"],
                &[
                    "TWILIO_ACCOUNT_SID",
                    "TWILIO_AUTH_TOKEN",
                    "TWILIO_PHONE_NUMBER",
                    "SMS_WEBHOOK_URL",
                ],
            ),
            (
                "email",
                &["EMAIL_WEBHOOK_TOKEN"],
                &[
                    "EMAIL_API_BASE",
                    "EMAIL_API_KEY",
                    "EMAIL_FROM_ADDRESS",
                    "EMAIL_WEBHOOK_TOKEN",
                ],
            ),
            (
                "irc",
                &["IRC_WEBHOOK_TOKEN"],
                &["IRC_SERVER", "IRC_NICK", "IRC_CHANNEL"],
            ),
            ("simplex", &["SIMPLEX_WEBHOOK_TOKEN"], &["SIMPLEX_WS_URL"]),
        ];
        for (slug, ingress, outbound) in expected {
            let Some(descriptor) = PlatformRegistry::find(slug) else {
                panic!("{slug} must be registered");
            };
            assert_eq!(descriptor.required_secret_keys, ingress, "{slug}");
            assert_eq!(descriptor.outbound_config_keys, outbound, "{slug}");
        }
    }

    /// Exact key sets for the extended native loops beyond the first native
    /// batch (Google Chat, LINE, BlueBubbles, ntfy, Weixin, QQ, and Home
    /// Assistant), pinned against the same gateway reads.
    #[test]
    fn extended_native_loops_ingress_and_outbound_keys_match_the_mounted_routes_and_adapters() {
        let expected: [(&str, &[&str], &[&str]); 7] = [
            (
                "google_chat",
                &["GOOGLE_CHAT_WEBHOOK_TOKEN"],
                &["GOOGLE_CHAT_BEARER_TOKEN", "GOOGLE_CHAT_WEBHOOK_TOKEN"],
            ),
            (
                "line",
                &["LINE_CHANNEL_SECRET"],
                &["LINE_CHANNEL_ACCESS_TOKEN", "LINE_CHANNEL_SECRET"],
            ),
            (
                "bluebubbles",
                &["BLUEBUBBLES_WEBHOOK_TOKEN"],
                &["BLUEBUBBLES_SERVER_URL", "BLUEBUBBLES_SERVER_PASSWORD"],
            ),
            ("ntfy", &["NTFY_WEBHOOK_TOKEN"], &["NTFY_SERVER_URL"]),
            (
                "weixin",
                &["WEIXIN_WEBHOOK_TOKEN"],
                &[
                    "WEIXIN_APP_ID",
                    "WEIXIN_APP_SECRET",
                    "WEIXIN_CALLBACK_TOKEN",
                    "WEIXIN_ENCODING_AES_KEY",
                ],
            ),
            (
                "qq",
                &["QQ_WEBHOOK_TOKEN"],
                &["QQ_BOT_APP_ID", "QQ_BOT_SECRET", "QQ_ED25519_SEED"],
            ),
            (
                "home_assistant",
                &["HOME_ASSISTANT_WEBHOOK_TOKEN"],
                &[
                    "HOME_ASSISTANT_API_BASE",
                    "HOME_ASSISTANT_ACCESS_TOKEN",
                    "HOME_ASSISTANT_WEBHOOK_TOKEN",
                ],
            ),
        ];
        for (slug, ingress, outbound) in expected {
            let Some(descriptor) = PlatformRegistry::find(slug) else {
                panic!("{slug} must be registered");
            };
            assert_eq!(descriptor.required_secret_keys, ingress, "{slug}");
            assert_eq!(descriptor.outbound_config_keys, outbound, "{slug}");
        }

        // The optional ntfy bearer token is deliberately absent from both of
        // its key lists.
        let Some(ntfy) = PlatformRegistry::find("ntfy") else {
            panic!("ntfy must be registered");
        };
        assert!(!ntfy.requires_outbound_config_key("NTFY_AUTH_TOKEN"));
        assert!(!ntfy.requires_secret_key("NTFY_AUTH_TOKEN"));
    }

    #[test]
    fn alternate_modes_report_mailbox_email_and_service_account_chat_configured() {
        let Some(email) = PlatformRegistry::find("email") else {
            panic!("email must be registered");
        };
        let mailbox_keys = BTreeSet::from([
            "EMAIL_IMAP_HOST",
            "EMAIL_IMAP_USER",
            "EMAIL_IMAP_PASSWORD",
            "EMAIL_SMTP_HOST",
            "EMAIL_SMTP_USER",
            "EMAIL_SMTP_PASSWORD",
            "EMAIL_FROM_ADDRESS",
            "EMAIL_TRUST_FROM_HEADER",
        ]);
        assert!(!email.is_configured_by(|key| mailbox_keys.contains(key)));
        let mut authenticated_keys = mailbox_keys.clone();
        authenticated_keys.insert("EMAIL_IMAP_AUTH_SERV_ID");
        assert!(email.is_configured_by(|key| authenticated_keys.contains(key)));
        let mut isolated_keys = mailbox_keys;
        isolated_keys.insert("EMAIL_TRUST_UNAUTHENTICATED_MAILBOX_FROM");
        assert!(email.is_configured_by(|key| isolated_keys.contains(key)));
        assert!(!email.is_configured_by(|_| false));
        assert_eq!(
            email.alternate_config_key_sets(),
            EMAIL_MAILBOX_CONFIG_KEY_SETS
        );
        assert_eq!(email.alternate_config_key_sets().len(), 2);

        let Some(google_chat) = PlatformRegistry::find("google_chat") else {
            panic!("google_chat must be registered");
        };
        let service_account_keys = BTreeSet::from([
            "GOOGLE_CHAT_SERVICE_ACCOUNT_EMAIL",
            "GOOGLE_CHAT_PRIVATE_KEY_PEM",
            "GOOGLE_CHAT_WEBHOOK_TOKEN",
        ]);
        assert!(!service_account_keys.contains("GOOGLE_CHAT_BEARER_TOKEN"));
        assert!(google_chat.is_configured_by(|key| service_account_keys.contains(key)));
        assert_eq!(
            google_chat.alternate_config_key_sets(),
            GOOGLE_CHAT_SERVICE_ACCOUNT_CONFIG_KEY_SETS
        );
    }

    /// Thread support is claimed only by the integrations that target or
    /// preserve platform threads; the plain-text-only adapters stay false.
    #[test]
    fn thread_support_is_claimed_only_by_thread_capable_integrations() {
        let threaded = [
            "telegram",
            "discord",
            "slack",
            "mattermost",
            "google_chat",
            "email",
        ];
        for descriptor in PlatformRegistry::all() {
            let expected = threaded.contains(&descriptor.slug);
            assert_eq!(
                descriptor.capabilities.supports_threads, expected,
                "{}",
                descriptor.slug
            );
        }
    }

    #[test]
    fn aliases_are_unique_and_resolve_to_their_own_platform() {
        let mut tokens = BTreeSet::new();
        for descriptor in PlatformRegistry::all() {
            assert!(
                tokens.insert(descriptor.slug),
                "duplicate slug {}",
                descriptor.slug
            );
            for alias in aliases_for(descriptor.slug) {
                assert!(tokens.insert(alias), "duplicate alias {alias}");
                let Some(found) = PlatformRegistry::find(alias) else {
                    panic!("alias {alias} did not resolve");
                };
                assert_eq!(found.slug, descriptor.slug, "alias={alias}");
            }
        }
    }

    #[test]
    fn runtime_status_is_ordered_and_serializes_deterministically() {
        let ordered = [
            PlatformRuntimeStatus::Mounted,
            PlatformRuntimeStatus::Configured,
            PlatformRuntimeStatus::Enabled,
            PlatformRuntimeStatus::Running,
            PlatformRuntimeStatus::RoundTripVerified,
        ];
        assert_eq!(
            PlatformRuntimeStatus::default(),
            PlatformRuntimeStatus::Mounted
        );
        for window in ordered.windows(2) {
            assert!(window[0] < window[1]);
            assert_eq!(window[0].next(), Some(window[1]));
            assert!(window[0].can_transition_to(window[1]));
        }
        assert_eq!(PlatformRuntimeStatus::RoundTripVerified.next(), None);
        assert!(
            !PlatformRuntimeStatus::RoundTripVerified
                .can_transition_to(PlatformRuntimeStatus::Mounted)
        );
        assert!(PlatformRuntimeStatus::Running.is_at_least(PlatformRuntimeStatus::Configured));
        assert!(!PlatformRuntimeStatus::Configured.is_at_least(PlatformRuntimeStatus::Running));

        for status in ordered {
            let rendered = status.to_string();
            assert_eq!(rendered.as_str(), status.as_str());
            let Ok(encoded) = serde_json::to_string(&status) else {
                panic!("status must serialize");
            };
            assert_eq!(encoded, format!("\"{}\"", status.as_str()));
        }
    }

    #[test]
    fn tier_and_parity_serialize_with_stable_lowercase_labels() {
        for tier in PlatformTransportTier::ALL {
            let rendered = tier.to_string();
            assert_eq!(rendered.as_str(), tier.as_str());
            let Ok(encoded) = serde_json::to_string(&tier) else {
                panic!("tier must serialize");
            };
            assert_eq!(encoded, format!("\"{}\"", tier.as_str()));
        }
        for parity in PlatformParityTier::ALL {
            let rendered = parity.to_string();
            assert_eq!(rendered.as_str(), parity.as_str());
            assert_eq!(parity, parity.as_str());
            let Ok(encoded) = serde_json::to_string(&parity) else {
                panic!("parity must serialize");
            };
            assert_eq!(encoded, format!("\"{}\"", parity.as_str()));
        }
        assert_eq!(PlatformParityTier::default(), PlatformParityTier::Ported);
        assert!(PlatformTransportTier::NativeBidirectional.is_builtin());
        assert!(PlatformTransportTier::BuiltinGatewayAdapter.is_builtin());
        assert!(!PlatformTransportTier::CoreWebhook.is_builtin());
        assert!(!PlatformTransportTier::NativeGatewayLoop.is_builtin());
        assert!(!PlatformTransportTier::GatewayRelay.is_builtin());
        assert_eq!(
            PlatformTransportTier::NativeGatewayLoop.as_str(),
            "native_gateway_loop"
        );
    }

    #[test]
    fn registry_json_is_deterministic_and_starts_with_telegram() {
        let first = serde_json::to_string(PlatformRegistry::all()).expect("registry serializes");
        let second = serde_json::to_string(PlatformRegistry::all()).expect("registry serializes");
        assert_eq!(first, second);
        assert!(first.starts_with(
            "[{\"slug\":\"telegram\",\"display_name\":\"Telegram\",\
             \"webhook_path\":\"/webhooks/telegram\",\
             \"tier\":\"native_bidirectional\",\
             \"capabilities\":{\"supports_threads\":true,\"supports_media\":true,\
             \"supports_slash_commands\":true,\"supports_approvals\":true,\
             \"supports_outbound_push\":true,\"ack_deadline_ms\":null},\
             \"default_parity_tier\":\"verified\",\
             \"required_secret_keys\":[\"TELEGRAM_BOT_TOKEN\"],\
             \"outbound_config_keys\":[\"TELEGRAM_BOT_TOKEN\"]}"
        ));
        assert!(first.contains(
            "\"slug\":\"slack\",\"display_name\":\"Slack\",\
             \"webhook_path\":\"/webhooks/slack\",\
             \"tier\":\"builtin_gateway_adapter\""
        ));
        assert!(first.contains("\"ack_deadline_ms\":3000"));
        assert!(first.contains(
            "\"slug\":\"irc\",\"display_name\":\"IRC\",\
             \"webhook_path\":\"/webhooks/irc\",\
             \"tier\":\"native_gateway_loop\""
        ));
        assert!(
            first.ends_with(
                "\"slug\":\"home_assistant\",\"display_name\":\"Home Assistant\",\
                 \"webhook_path\":\"/webhooks/home_assistant\",\
                 \"tier\":\"native_gateway_loop\",\
                 \"capabilities\":{\"supports_threads\":false,\"supports_media\":false,\
                 \"supports_slash_commands\":false,\"supports_approvals\":false,\
                 \"supports_outbound_push\":true,\"ack_deadline_ms\":null},\
                 \"default_parity_tier\":\"ported\",\
                 \"required_secret_keys\":[\"HOME_ASSISTANT_WEBHOOK_TOKEN\"],\
                 \"outbound_config_keys\":[\"HOME_ASSISTANT_API_BASE\",\
                 \"HOME_ASSISTANT_ACCESS_TOKEN\",\"HOME_ASSISTANT_WEBHOOK_TOKEN\"]}]"
            ),
            "{first}"
        );
    }
}
