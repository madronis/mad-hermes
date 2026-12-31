#![forbid(unsafe_code)]

//! Session seeding for cron deliveries into existing named threads and topics.
//!
//! A mirror can append only when its lookup finds an existing conversation. The
//! first delivery into a named thread therefore needs a seed whose routing shape
//! and session key are exactly those of a later human reply. Unknown routing
//! facts fail closed to the append-only mirror instead of creating an orphan or
//! borrowing another chat's identity. Existing idle and stopped conversations
//! retain their lifecycle and activity timestamp.

use std::collections::BTreeMap;
use std::fmt;

/// The fallback participant used for participant-shared cron threads.
pub const SYSTEM_CRON_USER_ID: &str = "system:cron";

/// Routing types that affect session-key construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatType {
    /// A private, two-party chat.
    Dm,
    /// A group, channel, or forum.
    Group,
    /// A platform-native thread container.
    Thread,
    /// A channel with platform-specific thread behavior.
    Channel,
    /// Another adapter-defined chat type.
    Other,
}

impl ChatType {
    /// Stable adapter spelling used in persisted origins and session keys.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dm => "dm",
            Self::Group => "group",
            Self::Thread | Self::Other => "thread",
            Self::Channel => "channel",
        }
    }

    /// Parse a persisted adapter chat type without rejecting unknown plugins.
    #[must_use]
    pub fn parse(value: &str) -> Self {
        match value.to_ascii_lowercase().as_str() {
            "dm" => Self::Dm,
            "group" => Self::Group,
            "channel" => Self::Channel,
            "thread" => Self::Thread,
            _ => Self::Other,
        }
    }
}

/// The origin persisted when a cron job was created.
#[derive(Clone, PartialEq, Eq, Default)]
pub struct CronOrigin {
    /// Adapter name.
    pub platform: String,
    /// Chat identifier in the creating conversation.
    pub chat_id: String,
    /// Optional room shape; old origins may not contain it.
    pub chat_type: Option<ChatType>,
    /// Thread in which the job was created, when present.
    pub thread_id: Option<String>,
    /// Scheduling user's adapter-local identifier.
    pub user_id: Option<String>,
    /// Slack workspace or relay scope.
    pub scope_id: Option<String>,
}

impl fmt::Debug for CronOrigin {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CronOrigin")
            .field("platform", &self.platform)
            .field("chat_type", &self.chat_type)
            .field("chat_id", &"[REDACTED]")
            .field("thread_id", &self.thread_id.as_ref().map(|_| "[REDACTED]"))
            .field("user_id", &self.user_id.as_ref().map(|_| "[REDACTED]"))
            .field("scope_id", &self.scope_id.as_ref().map(|_| "[REDACTED]"))
            .finish()
    }
}

/// The source shape an inbound reply carries.
#[derive(Clone, PartialEq, Eq)]
pub struct SessionSource {
    /// Adapter name.
    pub platform: String,
    /// Chat identifier.
    pub chat_id: String,
    /// Reply chat shape.
    pub chat_type: ChatType,
    /// Replying participant, when the adapter supplies one.
    pub user_id: Option<String>,
    /// Topic or thread identifier.
    pub thread_id: Option<String>,
    /// Slack workspace or relay scope.
    pub scope_id: Option<String>,
}

impl SessionSource {
    /// Construct a source with no participant, thread, or workspace metadata.
    #[must_use]
    pub fn new(
        platform: impl Into<String>,
        chat_id: impl Into<String>,
        chat_type: ChatType,
    ) -> Self {
        Self {
            platform: platform.into(),
            chat_id: chat_id.into(),
            chat_type,
            user_id: None,
            thread_id: None,
            scope_id: None,
        }
    }

    /// Add the replying participant.
    #[must_use]
    pub fn with_user_id(mut self, user_id: impl Into<String>) -> Self {
        self.user_id = Some(user_id.into());
        self
    }

    /// Add the reply thread.
    #[must_use]
    pub fn with_thread_id(mut self, thread_id: impl Into<String>) -> Self {
        self.thread_id = Some(thread_id.into());
        self
    }

    /// Add the reply workspace scope.
    #[must_use]
    pub fn with_scope_id(mut self, scope_id: impl Into<String>) -> Self {
        self.scope_id = Some(scope_id.into());
        self
    }

    fn non_empty_user_id(&self) -> Option<&str> {
        self.user_id.as_deref().filter(|value| !value.is_empty())
    }
}

impl fmt::Debug for SessionSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SessionSource")
            .field("platform", &self.platform)
            .field("chat_type", &self.chat_type)
            .field("chat_id", &"[REDACTED]")
            .field("user_id", &self.user_id.as_ref().map(|_| "[REDACTED]"))
            .field("thread_id", &self.thread_id.as_ref().map(|_| "[REDACTED]"))
            .field("scope_id", &self.scope_id.as_ref().map(|_| "[REDACTED]"))
            .finish()
    }
}

/// A live delivery target after target parsing and mirror opt-in.
#[derive(Clone, PartialEq, Eq)]
pub struct DeliveryTarget {
    /// Adapter name.
    pub platform: String,
    /// Target chat identifier.
    pub chat_id: String,
    /// Existing topic or thread named by the delivery target or job origin.
    pub thread_id: Option<String>,
    /// Whether this delivery has session-mirror opt-in.
    pub mirror_this_target: bool,
    /// Whether the target is delivered flat into its channel.
    pub in_channel_surface: bool,
}

impl DeliveryTarget {
    /// Construct an existing-thread delivery with mirror opt-in.
    #[must_use]
    pub fn named_thread(
        platform: impl Into<String>,
        chat_id: impl Into<String>,
        thread_id: impl Into<String>,
    ) -> Self {
        Self {
            platform: platform.into(),
            chat_id: chat_id.into(),
            thread_id: Some(thread_id.into()),
            mirror_this_target: true,
            in_channel_surface: false,
        }
    }
}

impl fmt::Debug for DeliveryTarget {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DeliveryTarget")
            .field("platform", &self.platform)
            .field("chat_id", &"[REDACTED]")
            .field("thread_id", &self.thread_id.as_ref().map(|_| "[REDACTED]"))
            .field("mirror_this_target", &self.mirror_this_target)
            .field("in_channel_surface", &self.in_channel_surface)
            .finish()
    }
}

/// Per-user session-key settings in effect at the replying gateway.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionKeySettings {
    /// Isolate non-thread group sessions by participant.
    pub group_sessions_per_user: bool,
    /// Isolate thread sessions by participant.
    pub thread_sessions_per_user: bool,
}

impl Default for SessionKeySettings {
    fn default() -> Self {
        Self {
            group_sessions_per_user: true,
            thread_sessions_per_user: false,
        }
    }
}

/// Launch-store and job-profile views of thread keying.
///
/// A gateway-wide store can host jobs from several profiles. Its launch setting
/// is authoritative for replies; the job's own platform and top-level settings
/// are fallbacks only when no authoritative store value is available.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ThreadSessionSettings {
    /// The running session store's value, when available.
    pub store: Option<bool>,
    /// The job profile's platform-extra value.
    pub platform: bool,
    /// The job profile's top-level value.
    pub top_level: bool,
}

impl ThreadSessionSettings {
    /// Resolve the value used by the live reply session store.
    #[must_use]
    pub const fn per_user_threads(self) -> bool {
        match self.store {
            Some(value) => value,
            None => self.platform || self.top_level,
        }
    }

    /// Convert to the settings used by session-key construction.
    #[must_use]
    pub const fn key_settings(self) -> SessionKeySettings {
        SessionKeySettings {
            group_sessions_per_user: true,
            thread_sessions_per_user: self.per_user_threads(),
        }
    }
}

/// A fully resolved first-delivery seed.
#[derive(Clone, PartialEq, Eq)]
pub struct NamedThreadSeed {
    /// Source shape that a reply will carry.
    pub source: SessionSource,
    /// Whether creation and mirroring must preserve existing activity and state.
    pub keep_existing: bool,
}

impl fmt::Debug for NamedThreadSeed {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NamedThreadSeed")
            .field("source", &self.source)
            .field("keep_existing", &self.keep_existing)
            .finish()
    }
}

/// Whether two platform chat identifiers describe the same origin chat.
#[must_use]
pub fn is_origin_chat(origin: &CronOrigin, platform: &str, chat_id: &str) -> bool {
    origin.platform.eq_ignore_ascii_case(platform) && origin.chat_id == chat_id
}

/// Whether a target has Telegram's positive integer private-chat shape.
#[must_use]
pub fn looks_like_telegram_private_chat_id(chat_id: &str) -> bool {
    chat_id.trim().parse::<i128>().is_ok_and(|value| value > 0)
}

/// Determine DM shape from an origin only for its own chat, otherwise from the
/// target's own identifier.
#[must_use]
pub fn target_is_dm(origin: &CronOrigin, platform: &str, chat_id: &str) -> bool {
    if let Some(chat_type) = origin.chat_type
        && is_origin_chat(origin, platform, chat_id)
    {
        return chat_type == ChatType::Dm;
    }
    if chat_id.starts_with('D') {
        return true;
    }
    platform.eq_ignore_ascii_case("telegram") && looks_like_telegram_private_chat_id(chat_id)
}

/// Whether a flat in-channel seed creates a key that a reply can resolve.
#[must_use]
pub fn inchannel_seed_allowed(is_dm: bool, user_id: Option<&str>) -> bool {
    is_dm || user_id.is_some_and(|value| !value.is_empty())
}

/// Whether a non-origin DM may receive the flat seed without borrowing unsafe
/// origin workspace or replacing a stopped session from an unrelated group job.
#[must_use]
pub fn flat_dm_seedable(origin: &CronOrigin, chat_id: &str) -> bool {
    origin.chat_type == Some(ChatType::Dm)
        || (origin.chat_type.is_none() && chat_id.starts_with('D'))
}

/// Whether a delivery names the job's exact origin lane, including a pinned
/// origin thread. Another topic in the same chat is a different lane.
#[must_use]
pub fn is_origin_target(target: &DeliveryTarget, origin: &CronOrigin) -> bool {
    is_origin_chat(origin, &target.platform, &target.chat_id)
        && origin.thread_id.as_deref().is_none_or(|origin_thread| {
            target.thread_id.as_deref().unwrap_or_default() == origin_thread
        })
}

fn origin_user_id<'a>(target: &DeliveryTarget, origin: &'a CronOrigin) -> Option<&'a str> {
    if is_origin_target(target, origin) {
        origin.user_id.as_deref()
    } else {
        None
    }
}

/// Apply the shared flat-seed gate used by delivery flattening and seeding.
#[must_use]
pub fn inchannel_continuable(target: &DeliveryTarget, origin: &CronOrigin) -> bool {
    let origin_target = is_origin_target(target, origin);
    let is_dm = target_is_dm(origin, &target.platform, &target.chat_id)
        && flat_dm_seedable(origin, &target.chat_id);
    origin_target
        || (target.mirror_this_target
            && inchannel_seed_allowed(is_dm, origin_user_id(target, origin)))
}

fn reply_scope_id<'a>(
    target: &DeliveryTarget,
    origin: &'a CronOrigin,
    adapter_scope_id: Option<&'a str>,
) -> Option<&'a str> {
    let origin_scope = if is_origin_chat(origin, &target.platform, &target.chat_id) {
        origin.scope_id.as_deref()
    } else {
        None
    };
    origin_scope
        .filter(|value| !value.is_empty())
        .or_else(|| adapter_scope_id.filter(|value| !value.is_empty()))
}

/// Resolve a seed for an existing named thread or leave the delivery to the
/// append-only mirror when the exact reply key cannot be known.
#[must_use]
pub fn named_thread_seed(
    target: &DeliveryTarget,
    origin: &CronOrigin,
    adapter_scope_id: Option<&str>,
    thread_settings: ThreadSessionSettings,
    existing_reply_session: bool,
) -> Option<NamedThreadSeed> {
    if !target.mirror_this_target
        || target.in_channel_surface
        || target.thread_id.as_deref().is_none_or(str::is_empty)
    {
        return None;
    }

    let platform = target.platform.to_ascii_lowercase();
    match platform.as_str() {
        "matrix" => {
            if !is_origin_chat(origin, &target.platform, &target.chat_id)
                || !matches!(origin.chat_type, Some(ChatType::Dm | ChatType::Group))
            {
                return None;
            }
        }
        "telegram" | "slack" | "discord" => {}
        _ => return None,
    }

    let scope_id = reply_scope_id(target, origin, adapter_scope_id);
    if platform == "slack" && scope_id.is_none() {
        return None;
    }
    let is_dm = target_is_dm(origin, &target.platform, &target.chat_id);
    if platform == "telegram" {
        let numeric_id = target.chat_id.trim_start_matches('-');
        if numeric_id.is_empty() || !numeric_id.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
    }

    let per_user = !is_dm && thread_settings.per_user_threads();
    let scheduling_user = origin_user_id(target, origin);
    if per_user && scheduling_user.is_none_or(str::is_empty) {
        return None;
    }
    if !per_user && existing_reply_session {
        return None;
    }

    let chat_type = if is_dm {
        ChatType::Dm
    } else {
        match platform.as_str() {
            "telegram" | "slack" | "matrix" => ChatType::Group,
            _ => ChatType::Thread,
        }
    };
    let user_id = if platform == "telegram" && is_dm {
        target.chat_id.clone()
    } else if per_user {
        scheduling_user.unwrap_or_default().to_owned()
    } else {
        SYSTEM_CRON_USER_ID.to_owned()
    };

    Some(NamedThreadSeed {
        source: SessionSource {
            platform: target.platform.clone(),
            chat_id: target.chat_id.clone(),
            chat_type,
            user_id: Some(user_id),
            thread_id: target.thread_id.clone(),
            scope_id: scope_id.map(str::to_owned),
        },
        keep_existing: true,
    })
}

/// Build the deterministic default-profile key used by a reply session.
#[must_use]
pub fn build_session_key(source: &SessionSource, settings: SessionKeySettings) -> String {
    let is_dm = source.chat_type == ChatType::Dm;
    let has_thread = source
        .thread_id
        .as_deref()
        .is_some_and(|value| !value.is_empty());
    let isolate_user = if is_dm {
        source.chat_id.is_empty()
    } else {
        settings.group_sessions_per_user && (!has_thread || settings.thread_sessions_per_user)
    };
    let participant = source.non_empty_user_id().filter(|_| isolate_user);

    let mut parts = vec![
        "agent:main".to_owned(),
        source.platform.clone(),
        source.chat_type.as_str().to_owned(),
    ];
    if source.platform.eq_ignore_ascii_case("slack")
        && let Some(scope_id) = source.scope_id.as_deref().filter(|value| !value.is_empty())
    {
        parts.push(scope_id.to_owned());
    }
    if !source.chat_id.is_empty() {
        parts.push(source.chat_id.clone());
    }
    if is_dm {
        if let Some(participant) = participant {
            parts.push(participant.to_owned());
        }
        if let Some(thread_id) = source
            .thread_id
            .as_deref()
            .filter(|value| !value.is_empty())
        {
            parts.push(thread_id.to_owned());
        }
    } else {
        if let Some(thread_id) = source
            .thread_id
            .as_deref()
            .filter(|value| !value.is_empty())
        {
            parts.push(thread_id.to_owned());
        }
        if let Some(participant) = participant {
            parts.push(participant.to_owned());
        }
    }
    parts.join(":")
}

/// Lifecycle state that first-delivery seeding must not reset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConversationLifecycle {
    /// A live, recently active conversation.
    Active,
    /// A conversation outside its activity window.
    Idle,
    /// A stopped conversation that must not receive an automatic append.
    Suspended,
}

/// Testable in-memory representation of the session-store seeding contract.
#[derive(Clone, PartialEq, Eq)]
pub struct SeededConversation {
    /// Exact source shape used by replies.
    pub source: SessionSource,
    /// Brief text appended to the transcript.
    pub transcript: Vec<String>,
    /// Lifecycle preserved across automatic deliveries.
    pub lifecycle: ConversationLifecycle,
    /// Monotonic activity value, replaced only by explicit test/user activity.
    pub activity_revision: u64,
}

impl fmt::Debug for SeededConversation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SeededConversation")
            .field("source", &self.source)
            .field("transcript_items", &self.transcript.len())
            .field("lifecycle", &self.lifecycle)
            .field("activity_revision", &self.activity_revision)
            .finish()
    }
}

/// Observable result of one seed-or-mirror delivery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DeliverySeedOutcome {
    /// Whether a new conversation row was created.
    pub created: bool,
    /// Whether the brief reached the reply transcript.
    pub appended: bool,
    /// Whether an existing row's lifecycle and activity were left untouched.
    pub preserved_existing: bool,
}

/// Minimal in-memory session store for deterministic delivery planning.
#[derive(Default)]
pub struct SessionSeedingLedger {
    conversations: BTreeMap<String, SeededConversation>,
}

impl fmt::Debug for SessionSeedingLedger {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SessionSeedingLedger")
            .field("conversation_count", &self.conversations.len())
            .field("session_keys", &"[REDACTED]")
            .finish()
    }
}

impl SessionSeedingLedger {
    /// Create an empty ledger.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert user history at a chosen lifecycle and activity revision.
    pub fn insert_conversation(
        &mut self,
        source: SessionSource,
        settings: SessionKeySettings,
        lifecycle: ConversationLifecycle,
        activity_revision: u64,
    ) -> String {
        let key = build_session_key(&source, settings);
        self.conversations.insert(
            key.clone(),
            SeededConversation {
                source,
                transcript: Vec::new(),
                lifecycle,
                activity_revision,
            },
        );
        key
    }

    /// Append user-authored text, not an automatic cron message.
    pub fn append_user_text(&mut self, session_key: &str, text: impl Into<String>) -> bool {
        let Some(conversation) = self.conversations.get_mut(session_key) else {
            return false;
        };
        conversation.transcript.push(text.into());
        true
    }

    /// Number of distinct conversations in the ledger.
    #[must_use]
    pub fn len(&self) -> usize {
        self.conversations.len()
    }

    /// Whether no conversation exists.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.conversations.is_empty()
    }

    /// Read one conversation by its redacted-from-debug session key.
    #[must_use]
    pub fn conversation(&self, session_key: &str) -> Option<&SeededConversation> {
        self.conversations.get(session_key)
    }

    /// Apply a resolved seed, or the append-only mirror when no seed was safe.
    pub fn deliver(
        &mut self,
        seed: Option<&NamedThreadSeed>,
        reply_source: &SessionSource,
        settings: SessionKeySettings,
        brief: &str,
    ) -> DeliverySeedOutcome {
        let source = seed.map_or(reply_source, |seed| &seed.source);
        let key = build_session_key(source, settings);
        if let Some(conversation) = self.conversations.get_mut(&key) {
            let appended = conversation.lifecycle != ConversationLifecycle::Suspended;
            if appended {
                conversation.transcript.push(brief.to_owned());
            }
            return DeliverySeedOutcome {
                created: false,
                appended,
                preserved_existing: true,
            };
        }
        let Some(seed) = seed else {
            return DeliverySeedOutcome::default();
        };
        self.conversations.insert(
            key,
            SeededConversation {
                source: seed.source.clone(),
                transcript: vec![brief.to_owned()],
                lifecycle: ConversationLifecycle::Active,
                activity_revision: 0,
            },
        );
        DeliverySeedOutcome {
            created: true,
            appended: true,
            preserved_existing: false,
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::assert_is_empty,
    clippy::too_many_lines
)]
mod tests {
    use super::*;

    const BRIEF: &str = "the tiler offers Tuesday";
    const TS: &str = "1700000000.000100";
    const DISCORD_THREAD: &str = "223456789012345678";

    fn origin(platform: &str, chat_id: &str, chat_type: Option<ChatType>) -> CronOrigin {
        CronOrigin {
            platform: platform.to_owned(),
            chat_id: chat_id.to_owned(),
            chat_type,
            ..CronOrigin::default()
        }
    }

    fn reply(name: &str) -> SessionSource {
        match name {
            "telegram" => SessionSource::new("telegram", "-1001234567", ChatType::Group)
                .with_user_id("4242")
                .with_thread_id("77"),
            "telegram-dm" => SessionSource::new("telegram", "4242", ChatType::Dm)
                .with_user_id("4242")
                .with_thread_id("88"),
            "slack" => SessionSource::new("slack", "C0BBBB2222", ChatType::Group)
                .with_user_id("U1")
                .with_thread_id(TS)
                .with_scope_id("T0BBBB222"),
            "discord" => SessionSource::new("discord", DISCORD_THREAD, ChatType::Thread)
                .with_user_id("7")
                .with_thread_id(DISCORD_THREAD),
            "mattermost" => SessionSource::new("mattermost", "chan", ChatType::Channel)
                .with_user_id("u")
                .with_thread_id("root72"),
            "google_chat" => SessionSource::new("google_chat", "spaces/A", ChatType::Group)
                .with_user_id("person-1")
                .with_thread_id("spaces/A/threads/T"),
            "matrix" => SessionSource::new("matrix", "!room:x.org", ChatType::Dm)
                .with_user_id("@a:x.org")
                .with_thread_id("$ev"),
            _ => panic!("unknown test case"),
        }
    }

    fn named_target(name: &str) -> DeliveryTarget {
        match name {
            "telegram" => DeliveryTarget::named_thread("telegram", "-1001234567", "77"),
            "telegram-dm" => DeliveryTarget::named_thread("telegram", "4242", "88"),
            "slack" => DeliveryTarget::named_thread("slack", "C0BBBB2222", TS),
            "discord" => DeliveryTarget::named_thread("discord", DISCORD_THREAD, DISCORD_THREAD),
            "matrix" => DeliveryTarget::named_thread("matrix", "!room:x.org", "$ev"),
            _ => panic!("platform has no named-thread test target"),
        }
    }

    #[test]
    fn target_dm_shape_matches_every_upstream_case() {
        let cases = [
            (
                origin("slack", "C0AAAAAAAA", Some(ChatType::Dm)),
                "slack",
                "C0AAAAAAAA",
                true,
            ),
            (
                origin("telegram", "1234567", Some(ChatType::Group)),
                "telegram",
                "1234567",
                false,
            ),
            (
                origin("telegram", "1234567", Some(ChatType::Dm)),
                "telegram",
                "-1001234567",
                false,
            ),
            (
                origin("telegram", "-1001234567", Some(ChatType::Group)),
                "telegram",
                "7654321",
                true,
            ),
            (
                origin("discord", "1234567", Some(ChatType::Group)),
                "telegram",
                "1234567",
                true,
            ),
            (
                CronOrigin {
                    thread_id: Some("5".to_owned()),
                    ..origin("telegram", "1234567", Some(ChatType::Dm))
                },
                "telegram",
                "1234567",
                true,
            ),
            (
                origin("telegram", "1234567", None),
                "telegram",
                "1234567",
                true,
            ),
            (CronOrigin::default(), "slack", "D0BJTDCSR7C", true),
            (CronOrigin::default(), "slack", "C0AAAAAAAA", false),
            (CronOrigin::default(), "telegram", "1234567", true),
            (CronOrigin::default(), "telegram", "-1001234567", false),
            (CronOrigin::default(), "telegram", "-4567", false),
            (CronOrigin::default(), "discord", "1234567", false),
            (CronOrigin::default(), "telegram", "@channel", false),
        ];
        for (origin, platform, chat_id, expected) in cases {
            assert_eq!(
                target_is_dm(&origin, platform, chat_id),
                expected,
                "{platform}:{chat_id}"
            );
        }
    }

    #[test]
    fn originless_telegram_dm_topic_seeds_the_dm_reply_key() {
        let target = DeliveryTarget::named_thread("telegram", "1234567", "88");
        let seed = named_thread_seed(
            &target,
            &CronOrigin::default(),
            None,
            ThreadSessionSettings::default(),
            false,
        )
        .expect("a positive Telegram id has a known DM shape");
        let source = seed.source;
        let reply = SessionSource::new("telegram", "1234567", ChatType::Dm)
            .with_user_id("1234567")
            .with_thread_id("88");
        let settings = SessionKeySettings::default();
        assert_eq!(source.chat_type, ChatType::Dm);
        assert_eq!(
            build_session_key(&source, settings),
            build_session_key(&reply, settings)
        );
        assert_eq!(
            build_session_key(&source, settings),
            "agent:main:telegram:dm:1234567:88"
        );
    }

    #[test]
    fn a_dm_origin_does_not_make_another_supergroup_a_dm() {
        let origin = origin("telegram", "1234567", Some(ChatType::Dm));
        let target = DeliveryTarget::named_thread("telegram", "-1001234567", "77");
        let seed = named_thread_seed(
            &target,
            &origin,
            None,
            ThreadSessionSettings::default(),
            false,
        )
        .expect("negative Telegram ids are groups");
        let reply = SessionSource::new("telegram", "-1001234567", ChatType::Group)
            .with_user_id("42")
            .with_thread_id("77");
        let settings = SessionKeySettings::default();
        assert_eq!(seed.source.chat_type, ChatType::Group);
        assert_eq!(
            build_session_key(&seed.source, settings),
            build_session_key(&reply, settings)
        );
        assert_eq!(
            build_session_key(&seed.source, settings),
            "agent:main:telegram:group:-1001234567:77"
        );
    }

    #[test]
    fn explicit_group_and_dm_topics_are_seeded_without_opening_replacements() {
        for (chat_id, chat_type, topic, expected) in [
            (
                "-1001234567",
                ChatType::Group,
                "77",
                "agent:main:telegram:group:-1001234567:77",
            ),
            (
                "1234567",
                ChatType::Dm,
                "88",
                "agent:main:telegram:dm:1234567:88",
            ),
        ] {
            let target = DeliveryTarget::named_thread("telegram", chat_id, topic);
            let seed = named_thread_seed(
                &target,
                &CronOrigin::default(),
                None,
                ThreadSessionSettings::default(),
                false,
            )
            .expect("both Telegram topic shapes are seedable");
            assert_eq!(seed.source.chat_type, chat_type);
            assert_eq!(
                build_session_key(&seed.source, SessionKeySettings::default()),
                expected
            );
            assert_eq!(seed.source.thread_id.as_deref(), Some(topic));
        }
    }

    #[test]
    fn named_topic_keys_honor_platform_and_top_level_per_user_settings() {
        for settings in [
            ThreadSessionSettings {
                store: None,
                platform: true,
                top_level: false,
            },
            ThreadSessionSettings {
                store: None,
                platform: false,
                top_level: true,
            },
        ] {
            let target = DeliveryTarget::named_thread("telegram", "-1001234567", "77");
            let mut origin = origin("telegram", "-1001234567", Some(ChatType::Group));
            origin.user_id = Some("4242".to_owned());
            let seed = named_thread_seed(&target, &origin, None, settings, false)
                .expect("the scheduling user is available");
            let reply = reply("telegram");
            assert_eq!(seed.source.user_id.as_deref(), Some("4242"));
            assert_eq!(
                build_session_key(&seed.source, settings.key_settings()),
                build_session_key(&reply, settings.key_settings())
            );
            assert_eq!(
                build_session_key(&seed.source, settings.key_settings()),
                "agent:main:telegram:group:-1001234567:77:4242"
            );
        }
    }

    #[test]
    fn launch_store_setting_beats_a_disagreeing_job_profile() {
        for (launch, profile) in [(true, false), (false, true)] {
            let settings = ThreadSessionSettings {
                store: Some(launch),
                platform: false,
                top_level: profile,
            };
            let target = DeliveryTarget::named_thread("telegram", "-1001234567", "77");
            let mut origin = origin("telegram", "-1001234567", Some(ChatType::Group));
            origin.user_id = Some("4242".to_owned());
            let seed = named_thread_seed(&target, &origin, None, settings, false)
                .expect("both launch modes have a user or shared seed");
            let expected_user = if launch {
                Some("4242")
            } else {
                Some(SYSTEM_CRON_USER_ID)
            };
            assert_eq!(seed.source.user_id.as_deref(), expected_user);
            assert_eq!(
                build_session_key(&seed.source, settings.key_settings()),
                build_session_key(&reply("telegram"), settings.key_settings())
            );
        }
    }

    #[test]
    fn per_user_threads_refuse_an_unknown_scheduling_user() {
        let target = DeliveryTarget::named_thread("telegram", "-1001234567", "77");
        let settings = ThreadSessionSettings {
            store: Some(true),
            platform: false,
            top_level: false,
        };
        assert!(
            named_thread_seed(&target, &CronOrigin::default(), None, settings, false).is_none()
        );
    }

    #[test]
    fn a_different_named_topic_does_not_borrow_the_origin_threads_user() {
        let target = DeliveryTarget::named_thread("telegram", "-1001234567", "77");
        let mut origin = origin("telegram", "-1001234567", Some(ChatType::Group));
        origin.thread_id = Some("5".to_owned());
        origin.user_id = Some("4242".to_owned());
        let settings = ThreadSessionSettings {
            store: Some(true),
            platform: false,
            top_level: false,
        };
        assert!(!is_origin_target(&target, &origin));
        assert!(
            named_thread_seed(&target, &origin, None, settings, false).is_none(),
            "another topic's replier is not necessarily the origin user"
        );
    }

    #[test]
    fn slack_uses_the_target_workspace_not_the_origin_workspace() {
        let target = DeliveryTarget::named_thread("slack", "C0BBBB2222", TS);
        let mut origin = origin("telegram", "-1001234567", Some(ChatType::Group));
        origin.platform = "slack".to_owned();
        origin.chat_id = "C0AAAA111".to_owned();
        origin.scope_id = Some("T0AAAA111".to_owned());
        let seed = named_thread_seed(
            &target,
            &origin,
            Some("T0BBBB222"),
            ThreadSessionSettings::default(),
            false,
        )
        .expect("the adapter resolved workspace B");
        assert_eq!(seed.source.scope_id.as_deref(), Some("T0BBBB222"));
        assert_eq!(
            build_session_key(&seed.source, SessionKeySettings::default()),
            "agent:main:slack:group:T0BBBB222:C0BBBB2222:1700000000.000100"
        );
    }

    #[test]
    fn slack_without_a_workspace_is_left_to_the_mirror() {
        let target = DeliveryTarget::named_thread("slack", "C0BBBB2222", TS);
        assert!(
            named_thread_seed(
                &target,
                &CronOrigin::default(),
                None,
                ThreadSessionSettings::default(),
                false
            )
            .is_none()
        );
        assert!(
            named_thread_seed(
                &target,
                &CronOrigin::default(),
                None,
                ThreadSessionSettings::default(),
                true
            )
            .is_none()
        );
    }

    #[test]
    fn matrix_room_type_must_come_from_the_same_origin_chat() {
        for (matrix_origin, seeded) in [
            (origin("matrix", "!room:x.org", Some(ChatType::Dm)), true),
            (origin("matrix", "!room:x.org", None), false),
            (origin("matrix", "!other:x.org", Some(ChatType::Dm)), false),
        ] {
            let target = DeliveryTarget::named_thread("matrix", "!room:x.org", "$ev");
            assert_eq!(
                named_thread_seed(
                    &target,
                    &matrix_origin,
                    None,
                    ThreadSessionSettings::default(),
                    false
                )
                .is_some(),
                seeded
            );
        }
    }

    #[test]
    fn non_numeric_telegram_names_and_unsupported_platforms_fail_closed() {
        let named = DeliveryTarget::named_thread("telegram", "@channel", "77");
        assert!(
            named_thread_seed(
                &named,
                &CronOrigin::default(),
                None,
                ThreadSessionSettings::default(),
                false
            )
            .is_none()
        );
        let mattermost = DeliveryTarget::named_thread("mattermost", "chan", "root72");
        assert!(
            named_thread_seed(
                &mattermost,
                &CronOrigin::default(),
                None,
                ThreadSessionSettings::default(),
                false
            )
            .is_none()
        );
        let google = DeliveryTarget::named_thread("google_chat", "spaces/A", "spaces/A/threads/T");
        assert!(
            named_thread_seed(
                &google,
                &CronOrigin::default(),
                None,
                ThreadSessionSettings::default(),
                false
            )
            .is_none()
        );
    }

    #[test]
    fn an_existing_shared_thread_is_left_to_the_mirror_but_per_user_is_seeded() {
        let target = DeliveryTarget::named_thread("telegram", "-1001234567", "77");
        let mut origin = origin("telegram", "-1001234567", Some(ChatType::Group));
        origin.user_id = Some("4242".to_owned());
        assert!(
            named_thread_seed(
                &target,
                &origin,
                None,
                ThreadSessionSettings::default(),
                true
            )
            .is_none()
        );
        let per_user = ThreadSessionSettings {
            store: Some(true),
            platform: false,
            top_level: false,
        };
        let seed = named_thread_seed(&target, &origin, None, per_user, true)
            .expect("per-user lookup must not settle for another member");
        assert!(seed.keep_existing);
        assert_eq!(seed.source.user_id.as_deref(), Some("4242"));
    }

    #[test]
    fn mirror_opt_in_and_surface_gates_match_delivery() {
        let mut target = DeliveryTarget::named_thread("telegram", "1234567", "88");
        target.mirror_this_target = false;
        assert!(
            named_thread_seed(
                &target,
                &CronOrigin::default(),
                None,
                ThreadSessionSettings::default(),
                false
            )
            .is_none()
        );
        target.mirror_this_target = true;
        target.in_channel_surface = true;
        assert!(
            named_thread_seed(
                &target,
                &CronOrigin::default(),
                None,
                ThreadSessionSettings::default(),
                false
            )
            .is_none()
        );
    }

    #[test]
    fn inchannel_rules_stay_beside_the_other_origin_rules() {
        assert!(inchannel_seed_allowed(true, None));
        assert!(inchannel_seed_allowed(false, Some("U123")));
        assert!(!inchannel_seed_allowed(false, None));
        assert!(!inchannel_seed_allowed(false, Some("")));

        let group = origin("slack", "C1", Some(ChatType::Group));
        assert!(!flat_dm_seedable(&group, "D1"));
        assert!(flat_dm_seedable(&CronOrigin::default(), "D1"));
        assert!(flat_dm_seedable(
            &origin("slack", "D1", Some(ChatType::Dm)),
            "D1"
        ));
        assert!(!flat_dm_seedable(&CronOrigin::default(), "1234567"));
    }

    #[test]
    fn inchannel_group_job_does_not_seed_another_private_chat() {
        let group = origin("telegram", "-1001234567", Some(ChatType::Group));
        let target = DeliveryTarget {
            platform: "telegram".to_owned(),
            chat_id: "7654321".to_owned(),
            thread_id: Some("9".to_owned()),
            mirror_this_target: true,
            in_channel_surface: true,
        };
        assert!(target_is_dm(&group, &target.platform, &target.chat_id));
        assert!(!inchannel_continuable(&target, &group));
    }

    #[test]
    fn every_reply_state_and_delivery_way_matches_the_upstream_matrix() {
        let names = [
            "telegram",
            "telegram-dm",
            "slack",
            "discord",
            "mattermost",
            "google_chat",
            "matrix",
        ];
        for name in names {
            for way in ["named", "origin"] {
                if way == "named" && matches!(name, "mattermost" | "google_chat") {
                    continue;
                }
                for state in ["new", "existing", "idle", "stopped"] {
                    let source = reply(name);
                    let target = if way == "named" {
                        named_target(name)
                    } else {
                        DeliveryTarget::named_thread(
                            source.platform.clone(),
                            source.chat_id.clone(),
                            source
                                .thread_id
                                .as_deref()
                                .expect("every reply has a thread"),
                        )
                    };
                    let origin = if way == "origin" {
                        CronOrigin {
                            platform: source.platform.clone(),
                            chat_id: source.chat_id.clone(),
                            chat_type: Some(source.chat_type),
                            thread_id: source.thread_id.clone(),
                            user_id: source.user_id.clone(),
                            scope_id: source.scope_id.clone(),
                        }
                    } else {
                        CronOrigin::default()
                    };
                    let settings = ThreadSessionSettings::default();
                    let key_settings = settings.key_settings();
                    let key = build_session_key(&source, key_settings);
                    let mut ledger = SessionSeedingLedger::new();
                    let before = if state == "new" {
                        None
                    } else {
                        let lifecycle = match state {
                            "existing" => ConversationLifecycle::Active,
                            "idle" => ConversationLifecycle::Idle,
                            "stopped" => ConversationLifecycle::Suspended,
                            _ => unreachable!(),
                        };
                        let revision = match state {
                            "idle" => 1,
                            _ => 7,
                        };
                        let inserted = ledger.insert_conversation(
                            source.clone(),
                            key_settings,
                            lifecycle,
                            revision,
                        );
                        assert_eq!(inserted, key);
                        assert!(ledger.append_user_text(&key, "hello"));
                        Some((lifecycle, revision, 1_usize))
                    };

                    let existing = before.is_some();
                    let seed =
                        named_thread_seed(&target, &origin, Some("T0BBBB222"), settings, existing);
                    let outcome = ledger.deliver(seed.as_ref(), &source, key_settings, BRIEF);
                    let seeded = matches!(name, "telegram" | "telegram-dm" | "slack" | "discord")
                        || (name == "matrix" && way == "origin");
                    assert_eq!(
                        outcome.created,
                        state == "new" && seeded,
                        "{name}:{way}:{state}"
                    );
                    assert_eq!(
                        ledger.len(),
                        usize::from(state != "new" || seeded),
                        "{name}:{way}:{state}"
                    );
                    assert_eq!(
                        outcome.appended,
                        state != "stopped" && (state != "new" || seeded),
                        "{name}:{way}:{state}"
                    );
                    assert_eq!(
                        outcome.preserved_existing,
                        state != "new",
                        "{name}:{way}:{state}"
                    );

                    let conversation = ledger.conversation(&key);
                    if state == "new" && !seeded {
                        assert!(
                            conversation.is_none(),
                            "{name}:{way} must not create an orphan"
                        );
                        continue;
                    }
                    let conversation = conversation.expect("the reply row exists");
                    let transcript_has_brief = conversation
                        .transcript
                        .iter()
                        .any(|text| text.contains(BRIEF));
                    assert_eq!(
                        transcript_has_brief,
                        state != "stopped",
                        "{name}:{way}:{state}"
                    );
                    if let Some((lifecycle, revision, items_before)) = before {
                        assert_eq!(conversation.lifecycle, lifecycle, "{name}:{way}:{state}");
                        assert_eq!(
                            conversation.activity_revision, revision,
                            "{name}:{way}:{state}"
                        );
                        let expected_items = items_before + usize::from(state != "stopped");
                        assert_eq!(
                            conversation.transcript.len(),
                            expected_items,
                            "{name}:{way}:{state}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_group_job_leaves_a_stopped_slack_dm_untouched() {
        let source = SessionSource::new("slack", "D1", ChatType::Dm)
            .with_user_id("U1")
            .with_scope_id("T1");
        let settings = SessionKeySettings::default();
        let key = build_session_key(&source, settings);
        let mut ledger = SessionSeedingLedger::new();
        ledger.insert_conversation(
            source.clone(),
            settings,
            ConversationLifecycle::Suspended,
            19,
        );
        let group = origin("slack", "C1", Some(ChatType::Group));
        let target = DeliveryTarget {
            platform: "slack".to_owned(),
            chat_id: "D1".to_owned(),
            thread_id: Some("9".to_owned()),
            mirror_this_target: true,
            in_channel_surface: true,
        };
        assert!(!inchannel_continuable(&target, &group));
        let outcome = ledger.deliver(None, &source, settings, BRIEF);
        assert!(!outcome.created);
        assert!(!outcome.appended);
        assert!(outcome.preserved_existing);
        let conversation = ledger.conversation(&key).expect("stopped row remains");
        assert_eq!(conversation.activity_revision, 19);
        assert_eq!(conversation.transcript.len(), 0);
    }

    #[test]
    fn debug_output_never_contains_session_or_workspace_identifiers() {
        let mut origin = origin("telegram", "1234567", Some(ChatType::Dm));
        origin.user_id = Some("private-user".to_owned());
        origin.scope_id = Some("private-workspace".to_owned());
        let target = DeliveryTarget::named_thread("telegram", "1234567", "88");
        let seed = named_thread_seed(
            &target,
            &origin,
            None,
            ThreadSessionSettings::default(),
            false,
        )
        .expect("DM seed");
        let key = build_session_key(&seed.source, SessionKeySettings::default());
        let mut ledger = SessionSeedingLedger::new();
        ledger.deliver(
            Some(&seed),
            &seed.source,
            SessionKeySettings::default(),
            BRIEF,
        );
        for debug in [
            format!("{origin:?}"),
            format!("{target:?}"),
            format!("{seed:?}"),
            format!("{:?}", ledger.conversation(&key)),
            format!("{ledger:?}"),
        ] {
            assert!(!debug.contains("1234567"), "{debug}");
            assert!(!debug.contains("private-user"), "{debug}");
            assert!(!debug.contains("private-workspace"), "{debug}");
            assert!(!debug.contains(&key), "{debug}");
        }
    }
}
