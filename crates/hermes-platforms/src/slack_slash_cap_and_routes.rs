#![forbid(unsafe_code)]

//! Slack slash-command manifest curation and runtime routing.
//!
//! Slack rejects an app manifest that declares more than 25 slash commands.
//! The manifest therefore carries `/hermes` plus the highest-value canonical
//! commands, then plugin commands, then aliases. Runtime routing is deliberately
//! wider than the manifest: a grandfathered app may still deliver a command
//! declared under Slack's older, larger ceiling, and a renamed command may
//! still be declared by an app created before the rename. Both are answered
//! rather than dropped on the floor.

use std::collections::BTreeSet;
use std::fmt;

/// Slack's hard per-app slash-command ceiling.
pub const SLACK_MANIFEST_SLASH_CAP: usize = 25;

/// Maximum length of a Slack slash-command name.
pub const SLACK_SLASH_NAME_LIMIT: usize = 32;

/// Maximum description length retained in a Slack manifest.
pub const SLACK_MANIFEST_DESCRIPTION_LIMIT: usize = 140;

/// Maximum usage-hint length retained in a Slack manifest.
pub const SLACK_MANIFEST_USAGE_LIMIT: usize = 100;

/// The always-present command that reaches everything not given a native slot.
pub const HERMES_SLASH_NAME: &str = "hermes";

/// Slack built-ins that an app cannot register.
pub const SLACK_RESERVED_COMMANDS: &[&str] = &[
    "me",
    "status",
    "away",
    "dnd",
    "shrug",
    "remind",
    "msg",
    "feed",
    "who",
    "collapse",
    "expand",
    "leave",
    "join",
    "open",
    "search",
    "topic",
    "mute",
    "pro",
    "shortcuts",
];

/// Canonical commands deliberately reached through `/hermes <command>` on Slack.
///
/// Keeping this list explicit makes the curation reviewable. A command may be
/// demoted from the native manifest without ever leaving the runtime routing
/// universe.
pub const DEFAULT_DEMOTED_SLACK_COMMANDS: &[&str] = &[
    "billing",
    "moa",
    "debug",
    "init",
    "version",
    "diff",
    "update",
    "refine",
    "review",
    "pause",
    "whoami",
    "platforms",
    "insights",
    "login",
    "title",
    "compress",
    "rollback",
    "profile",
    "sethome",
    "personality",
    "footer",
    "yolo",
    "reasoning",
    "fast",
    "voice",
    "busy",
    "bundles",
    "learn",
    "suggestions",
    "blueprint",
    "curator",
    "reload",
    "help",
    "restart",
    "usage",
    "discard",
    "autoprune",
];

/// Setup instructions that name the route a newly generated manifest declares.
pub const SETUP_HOME_CHANNEL_HINT: &str =
    "Set the home channel later with /hermes sethome in a Slack channel.";

/// One canonical gateway command exposed as a Slack slash candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlackCommand {
    /// Canonical command name.
    pub name: String,
    /// Human-readable description.
    pub description: String,
    /// Optional argument hint.
    pub usage_hint: String,
    /// Alternate names routed to the same command.
    pub aliases: Vec<String>,
}

impl SlackCommand {
    /// Construct a canonical command candidate.
    #[must_use]
    pub fn new<A, I>(
        name: impl Into<String>,
        description: impl Into<String>,
        usage_hint: impl Into<String>,
        aliases: I,
    ) -> Self
    where
        A: Into<String>,
        I: IntoIterator<Item = A>,
    {
        Self {
            name: name.into(),
            description: description.into(),
            usage_hint: usage_hint.into(),
            aliases: aliases.into_iter().map(Into::into).collect(),
        }
    }
}

/// One installed plugin command offered a native Slack slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlackPluginCommand {
    /// Plugin command name.
    pub name: String,
    /// Human-readable description.
    pub description: String,
    /// Optional argument hint.
    pub usage_hint: String,
}

impl SlackPluginCommand {
    /// Construct a plugin command candidate.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        usage_hint: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            usage_hint: usage_hint.into(),
        }
    }
}

/// A command Slack still delivers to an app created before a rename.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetiredSlash {
    /// The old slash name.
    pub name: String,
    /// The rename notice returned to the sender.
    pub notice: String,
}

impl RetiredSlash {
    /// Construct a retired command and its rename notice.
    #[must_use]
    pub fn new(name: impl Into<String>, notice: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            notice: notice.into(),
        }
    }
}

/// One native slash entry in a Slack app manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlackSlashEntry {
    /// Sanitized slash name without the leading `/`.
    pub name: String,
    /// Description sent to Slack.
    pub description: String,
    /// Optional usage hint.
    pub usage_hint: Option<String>,
}

/// The `features.slash_commands` portion of a Slack app manifest.
///
/// `request_url` is retained for manifest generation but redacted from
/// `Debug`: deployments can include a private socket or webhook endpoint.
pub struct SlackManifest {
    request_url: String,
    slash_commands: Vec<SlackSlashEntry>,
}

impl SlackManifest {
    /// Request URL written into every manifest entry.
    #[must_use]
    pub fn request_url(&self) -> &str {
        &self.request_url
    }

    /// Manifest entries in deterministic slot order.
    #[must_use]
    pub fn slash_commands(&self) -> &[SlackSlashEntry] {
        &self.slash_commands
    }

    /// Number of declared slash commands.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slash_commands.len()
    }

    /// Whether no slash commands were declared.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slash_commands.is_empty()
    }

    /// Native command names in manifest order.
    #[must_use]
    pub fn command_names(&self) -> Vec<&str> {
        self.slash_commands
            .iter()
            .map(|entry| entry.name.as_str())
            .collect()
    }

    /// Render the manifest portion as JSON.
    #[must_use]
    pub fn to_json(&self) -> serde_json::Value {
        let commands = self
            .slash_commands
            .iter()
            .map(|entry| {
                let mut value = serde_json::Map::new();
                value.insert(
                    "command".to_owned(),
                    serde_json::Value::String(format!("/{}", entry.name)),
                );
                value.insert(
                    "description".to_owned(),
                    serde_json::Value::String(entry.description.clone()),
                );
                value.insert("should_escape".to_owned(), serde_json::Value::Bool(false));
                value.insert(
                    "url".to_owned(),
                    serde_json::Value::String(self.request_url.clone()),
                );
                if let Some(hint) = &entry.usage_hint {
                    value.insert(
                        "usage_hint".to_owned(),
                        serde_json::Value::String(hint.clone()),
                    );
                }
                serde_json::Value::Object(value)
            })
            .collect::<Vec<_>>();
        serde_json::json!({"features": {"slash_commands": commands}})
    }
}

impl fmt::Debug for SlackManifest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SlackManifest")
            .field("request_url", &"<redacted>")
            .field("slash_commands", &self.slash_commands)
            .finish()
    }
}

/// How the runtime answers one Slack slash.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlackRoute {
    /// The `/hermes <subcommand>` dispatcher owns the command.
    Hermes,
    /// A canonical, plugin, or alias command owns the command.
    Native {
        /// Sanitized name that matched.
        name: String,
    },
    /// A retired name is answered with its rename notice.
    Renamed {
        /// Old name that matched.
        old_name: String,
        /// Notice to return to Slack.
        notice: String,
    },
}

/// Fixed command/plugin/retired registry used to build manifests and routes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SlackRegistry {
    commands: Vec<SlackCommand>,
    plugins: Vec<SlackPluginCommand>,
    retired: Vec<RetiredSlash>,
}

impl SlackRegistry {
    /// Construct a registry from canonical commands, plugins, and retired names.
    #[must_use]
    pub fn new(
        commands: Vec<SlackCommand>,
        plugins: Vec<SlackPluginCommand>,
        retired: Vec<RetiredSlash>,
    ) -> Self {
        Self {
            commands,
            plugins,
            retired,
        }
    }

    /// Canonical commands in registry order.
    #[must_use]
    pub fn commands(&self) -> &[SlackCommand] {
        &self.commands
    }

    /// Plugin commands in registry order.
    #[must_use]
    pub fn plugins(&self) -> &[SlackPluginCommand] {
        &self.plugins
    }

    /// Retired names in registry order.
    #[must_use]
    pub fn retired(&self) -> &[RetiredSlash] {
        &self.retired
    }

    /// Build a manifest at Slack's hard ceiling.
    #[must_use]
    pub fn manifest(&self, demoted: &BTreeSet<String>, request_url: &str) -> SlackManifest {
        self.manifest_with_cap(demoted, request_url, SLACK_MANIFEST_SLASH_CAP)
    }

    /// Build a manifest with a smaller test/configuration ceiling.
    ///
    /// Values above [`SLACK_MANIFEST_SLASH_CAP`] are clamped to the hard
    /// ceiling, so this method cannot emit an installable-invalid manifest.
    #[must_use]
    pub fn manifest_with_cap(
        &self,
        demoted: &BTreeSet<String>,
        request_url: &str,
        cap: usize,
    ) -> SlackManifest {
        let cap = cap.min(SLACK_MANIFEST_SLASH_CAP);
        let mut entries = Vec::new();
        if cap == 0 {
            return SlackManifest {
                request_url: request_url.to_owned(),
                slash_commands: entries,
            };
        }
        entries.push(SlackSlashEntry {
            name: HERMES_SLASH_NAME.to_owned(),
            description: "Hermes command router and free-form assistant".to_owned(),
            usage_hint: Some("[subcommand] [args]".to_owned()),
        });
        let mut seen = BTreeSet::from([HERMES_SLASH_NAME.to_owned()]);

        for command in &self.commands {
            push_manifest_entry(
                &mut entries,
                &mut seen,
                demoted,
                cap,
                &command.name,
                &command.description,
                &command.usage_hint,
            );
        }
        for plugin in &self.plugins {
            push_manifest_entry(
                &mut entries,
                &mut seen,
                demoted,
                cap,
                &plugin.name,
                &plugin.description,
                &plugin.usage_hint,
            );
        }
        for command in &self.commands {
            for alias in &command.aliases {
                let description = format!("Alias for /{} ({})", command.name, command.description);
                push_manifest_entry(
                    &mut entries,
                    &mut seen,
                    demoted,
                    cap,
                    alias,
                    &description,
                    &command.usage_hint,
                );
            }
        }

        SlackManifest {
            request_url: request_url.to_owned(),
            slash_commands: entries,
        }
    }

    /// Every name a Slack app may ever have declared, in deterministic order.
    ///
    /// This list is intentionally uncapped. It includes canonical commands,
    /// plugins, aliases, and retired names, but never Slack built-ins.
    #[must_use]
    pub fn registrable_names(&self) -> Vec<String> {
        let mut names = vec![HERMES_SLASH_NAME.to_owned()];
        let mut seen = BTreeSet::from([HERMES_SLASH_NAME.to_owned()]);
        let mut wanted = Vec::new();
        wanted.extend(self.commands.iter().map(|command| command.name.as_str()));
        wanted.extend(self.plugins.iter().map(|plugin| plugin.name.as_str()));
        wanted.extend(
            self.commands
                .iter()
                .flat_map(|command| command.aliases.iter().map(String::as_str)),
        );
        wanted.extend(self.retired.iter().map(|retired| retired.name.as_str()));

        for raw in wanted {
            let name = sanitize_slack_name(raw);
            if name.is_empty()
                || seen.contains(&name)
                || SLACK_RESERVED_COMMANDS.contains(&name.as_str())
            {
                continue;
            }
            names.push(name.clone());
            seen.insert(name);
        }
        names
    }

    /// Names reachable through the `/hermes <subcommand>` dispatcher.
    #[must_use]
    pub fn hermes_subcommands(&self) -> BTreeSet<String> {
        let mut names = BTreeSet::new();
        for command in &self.commands {
            let name = sanitize_slack_name(&command.name);
            if !name.is_empty() {
                names.insert(name);
            }
            for alias in &command.aliases {
                let alias = sanitize_slack_name(alias);
                if !alias.is_empty() {
                    names.insert(alias);
                }
            }
        }
        for plugin in &self.plugins {
            let name = sanitize_slack_name(&plugin.name);
            if !name.is_empty() {
                names.insert(name);
            }
        }
        names
    }

    /// Whether every demoted canonical command remains reachable through
    /// `/hermes <subcommand>`.
    #[must_use]
    pub fn demoted_are_reachable(&self, demoted: &BTreeSet<String>) -> bool {
        let subcommands = self.hermes_subcommands();
        demoted.iter().all(|name| subcommands.contains(name))
    }

    /// Route an exact slash command, including any trailing arguments.
    ///
    /// Matching is anchored to a whole sanitized name. `/hermes-evil` cannot
    /// borrow the `/hermes` prefix, and reserved Slack built-ins are never
    /// answered by this registry.
    #[must_use]
    pub fn route(&self, input: &str) -> Option<SlackRoute> {
        let tail = input.strip_prefix('/')?;
        let name = tail.split_whitespace().next()?;
        if name.is_empty() || sanitize_slack_name(name) != name {
            return None;
        }
        if SLACK_RESERVED_COMMANDS.contains(&name) {
            return None;
        }
        if name == HERMES_SLASH_NAME {
            return Some(SlackRoute::Hermes);
        }
        if let Some(retired) = self
            .retired
            .iter()
            .find(|retired| sanitize_slack_name(&retired.name) == name)
        {
            return Some(SlackRoute::Renamed {
                old_name: name.to_owned(),
                notice: retired.notice.clone(),
            });
        }
        let mut available = Vec::new();
        available.extend(self.commands.iter().map(|command| command.name.as_str()));
        available.extend(self.plugins.iter().map(|plugin| plugin.name.as_str()));
        available.extend(
            self.commands
                .iter()
                .flat_map(|command| command.aliases.iter().map(String::as_str)),
        );
        if available
            .into_iter()
            .any(|candidate| sanitize_slack_name(candidate) == name)
        {
            return Some(SlackRoute::Native {
                name: name.to_owned(),
            });
        }
        None
    }

    /// Whether a slash command is answerable by the runtime.
    #[must_use]
    pub fn answers(&self, input: &str) -> bool {
        self.route(input).is_some()
    }
}

fn push_manifest_entry(
    entries: &mut Vec<SlackSlashEntry>,
    seen: &mut BTreeSet<String>,
    demoted: &BTreeSet<String>,
    cap: usize,
    raw_name: &str,
    raw_description: &str,
    raw_usage_hint: &str,
) {
    if entries.len() >= cap {
        return;
    }
    let name = sanitize_slack_name(raw_name);
    if name.is_empty()
        || seen.contains(&name)
        || SLACK_RESERVED_COMMANDS.contains(&name.as_str())
        || demoted.contains(name.as_str())
    {
        return;
    }
    let description = truncate_chars(raw_description.trim(), SLACK_MANIFEST_DESCRIPTION_LIMIT);
    let description = if description.is_empty() {
        format!("Hermes command /{name}")
    } else {
        description
    };
    let usage = truncate_chars(raw_usage_hint.trim(), SLACK_MANIFEST_USAGE_LIMIT);
    entries.push(SlackSlashEntry {
        name: name.clone(),
        description,
        usage_hint: (!usage.is_empty()).then_some(usage),
    });
    seen.insert(name);
}

/// Lowercase, strip characters outside `[a-z0-9_-]`, trim edge separators,
/// and clamp to Slack's slash-name limit.
#[must_use]
pub fn sanitize_slack_name(raw: &str) -> String {
    let mut sanitized = String::with_capacity(raw.len());
    for character in raw.chars() {
        let character = character.to_ascii_lowercase();
        if character.is_ascii_alphanumeric() || character == '_' || character == '-' {
            sanitized.push(character);
        }
    }
    let trimmed = sanitized.trim_matches(|character| character == '-' || character == '_');
    trimmed.chars().take(SLACK_SLASH_NAME_LIMIT).collect()
}

/// The curated demotion set used by the account-wide Slack manifest.
#[must_use]
pub fn default_demoted_slack_commands() -> BTreeSet<String> {
    DEFAULT_DEMOTED_SLACK_COMMANDS
        .iter()
        .map(|name| (*name).to_owned())
        .collect()
}

fn truncate_chars(text: &str, limit: usize) -> String {
    if limit == 0 {
        return String::new();
    }
    text.chars().take(limit).collect()
}

/// Slack bot event that displays and delivers the native Stop control.
pub const SLACK_NATIVE_STOP_EVENT: &str = "agent_session_stopped";

/// Raw slash-payload key that restricts Stop to one thread, shared with the
/// gateway's canonical `/stop` handler.
pub const STOP_ONLY_THREAD_KEY: &str = "stop_only_thread";

/// One validated `agent_session_stopped` payload and its install routing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlackNativeStopPayload {
    /// Channel containing the thread whose Stop control was pressed.
    pub channel_id: String,
    /// Root timestamp of that thread.
    pub thread_ts: String,
    /// User who pressed Stop.
    pub user_id: String,
    /// Team that serves the active turn, when the install has one.
    pub team_id: Option<String>,
    /// Enterprise grid identity used by an org-wide install.
    pub enterprise_id: Option<String>,
}

impl SlackNativeStopPayload {
    /// Parse Slack's event and envelope using the same team precedence as a
    /// message turn. An org-wide authorization may supply the team while the
    /// enterprise identity remains available for client selection.
    #[must_use]
    pub fn parse(
        event: &serde_json::Value,
        body: Option<&serde_json::Value>,
        installed_team_id: Option<&str>,
    ) -> Option<Self> {
        let channel_id = slack_stop_id(event.get("channel")?.as_str()?)?;
        let thread_ts = slack_stop_id(event.get("thread_ts")?.as_str()?)?;
        let user_id = slack_stop_id(event.get("user")?.as_str()?)?;
        let authorization = body
            .and_then(|value| value.get("authorizations"))
            .and_then(serde_json::Value::as_array)
            .and_then(|items| items.first());
        let team_id = authorization
            .and_then(|value| value.get("team_id"))
            .and_then(serde_json::Value::as_str)
            .or_else(|| {
                body.and_then(|value| value.get("team_id"))
                    .and_then(serde_json::Value::as_str)
            })
            .or_else(|| {
                event
                    .get("team_id")
                    .or_else(|| event.get("team"))
                    .and_then(serde_json::Value::as_str)
            })
            .or(installed_team_id);
        let team_id = match team_id {
            Some(value) => {
                let value = slack_stop_id(value)?;
                if installed_team_id.is_some_and(|installed| installed != value) {
                    return None;
                }
                Some(value.to_owned())
            }
            None => None,
        };
        let enterprise_id = event
            .get("enterprise_id")
            .and_then(serde_json::Value::as_str)
            .or_else(|| body?.get("enterprise_id")?.as_str())
            .or_else(|| authorization?.get("enterprise_id")?.as_str())
            .and_then(|value| slack_stop_id(value).map(str::to_owned));
        Some(Self {
            channel_id: channel_id.to_owned(),
            thread_ts: thread_ts.to_owned(),
            user_id: user_id.to_owned(),
            team_id,
            enterprise_id,
        })
    }

    /// Canonical, unambiguous Stop scope key. Length prefixes prevent team,
    /// enterprise, channel, or timestamp delimiters from changing the tuple.
    #[must_use]
    pub fn stop_scope_key(&self) -> String {
        let mut key = "slack-native-stop-v1|".to_owned();
        for value in [
            self.team_id.as_deref(),
            self.enterprise_id.as_deref(),
            Some(self.channel_id.as_str()),
            Some(self.thread_ts.as_str()),
        ] {
            match value {
                Some(value) => {
                    key.push_str(&value.len().to_string());
                    key.push(':');
                    key.push_str(value);
                }
                None => key.push_str("-1:"),
            }
            key.push('|');
        }
        key
    }

    /// Convert the click into the gateway's canonical `/stop` slash payload.
    /// The thread travels both as `thread_ts` and under
    /// [`STOP_ONLY_THREAD_KEY`], so a one-session DM cannot stop a newer turn
    /// in another thread.
    #[must_use]
    pub fn to_stop_command(&self) -> serde_json::Value {
        let mut command = serde_json::json!({
            "command": "/stop",
            "text": "",
            "user_id": self.user_id,
            "channel_id": self.channel_id,
            "team_id": self.team_id,
            "enterprise_id": self.enterprise_id,
            "thread_ts": self.thread_ts,
        });
        command[STOP_ONLY_THREAD_KEY] = serde_json::Value::String(self.thread_ts.clone());
        command
    }
}

fn slack_stop_id(raw: &str) -> Option<&str> {
    (!raw.is_empty()
        && raw.len() <= 256
        && raw
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.')))
    .then_some(raw)
}

/// The thread identity captured from the turn that is currently active.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SlackActiveTurnThread {
    /// Source thread, when the source carried one.
    pub thread_id: Option<String>,
    /// Root message id used by threadless DMs.
    pub message_id: Option<String>,
    /// Raw Slack `thread_ts` retained on the inbound event.
    pub raw_thread_ts: Option<String>,
}

/// Whether a native Stop pressed in one thread may interrupt this active turn.
/// A typed `/stop` does not call this helper and therefore keeps its broader
/// chat-wide behavior.
#[must_use]
pub fn native_stop_may_interrupt(
    stop: &SlackNativeStopPayload,
    active: &SlackActiveTurnThread,
) -> bool {
    [
        active.thread_id.as_deref(),
        active.message_id.as_deref(),
        active.raw_thread_ts.as_deref(),
    ]
    .into_iter()
    .flatten()
    .any(|thread| thread == stop.thread_ts)
}

/// Slack Agent Sessions status to apply after a Stop completes. A refused
/// interrupt or a newer active stream/status must remain untouched.
#[must_use]
pub const fn native_stop_completion_status(
    interrupt_accepted: bool,
    newer_turn_active: bool,
) -> Option<&'static str> {
    if interrupt_accepted && !newer_turn_active {
        Some("active")
    } else {
        None
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use serde_json::json;

    use super::*;

    fn command(name: &str) -> SlackCommand {
        SlackCommand::new(name, format!("{name} command"), "", Vec::<String>::new())
    }

    fn command_with_aliases(name: &str, aliases: &[&str]) -> SlackCommand {
        SlackCommand::new(
            name,
            format!("{name} command"),
            "",
            aliases.iter().map(|alias| (*alias).to_owned()),
        )
    }

    #[test]
    fn ceiling_constant_is_pinned_and_manifest_never_exceeds_it() {
        assert_eq!(SLACK_MANIFEST_SLASH_CAP, 25);
        let commands = (0..60)
            .map(|index| command(&format!("command-{index}")))
            .collect();
        let registry = SlackRegistry::new(commands, Vec::new(), Vec::new());
        let manifest =
            registry.manifest(&BTreeSet::new(), "https://example.invalid/slack/commands");
        assert_eq!(manifest.len(), SLACK_MANIFEST_SLASH_CAP);
        assert!(manifest.len() <= SLACK_MANIFEST_SLASH_CAP);
        assert_eq!(
            manifest
                .slash_commands()
                .first()
                .map(|entry| entry.name.as_str()),
            Some(HERMES_SLASH_NAME)
        );
    }

    #[test]
    fn demotion_filter_drives_the_fixed_registry() {
        let registry = SlackRegistry::new(
            vec![command("alpha"), command("beta"), command("gamma")],
            Vec::new(),
            Vec::new(),
        );
        let demoted = BTreeSet::from(["beta".to_owned()]);
        assert_eq!(
            registry
                .manifest(&demoted, "https://example.invalid/hook")
                .command_names(),
            vec!["hermes", "alpha", "gamma"]
        );
        assert_eq!(
            registry
                .manifest(&BTreeSet::new(), "https://example.invalid/hook")
                .command_names(),
            vec!["hermes", "alpha", "beta", "gamma"]
        );
    }

    #[test]
    fn plugin_commands_win_cap_slots_ahead_of_aliases() {
        let registry = SlackRegistry::new(
            vec![
                command_with_aliases("alpha", &["al"]),
                command_with_aliases("beta", &["be"]),
            ],
            vec![
                SlackPluginCommand::new("plug-alpha", "First plugin", ""),
                SlackPluginCommand::new("plug-beta", "Second plugin", ""),
            ],
            Vec::new(),
        );
        let manifest =
            registry.manifest_with_cap(&BTreeSet::new(), "https://example.invalid/hook", 5);
        assert_eq!(
            manifest.command_names(),
            vec!["hermes", "alpha", "beta", "plug-alpha", "plug-beta"]
        );
        assert!(!manifest.command_names().contains(&"al"));
        assert!(!manifest.command_names().contains(&"be"));
    }

    #[test]
    fn zero_headroom_drops_aliases_but_never_demoted_names() {
        let mut commands = (0..24)
            .map(|index| command(&format!("kept-{index}")))
            .collect::<Vec<_>>();
        commands.push(command_with_aliases("version", &["ver"]));
        commands.push(command_with_aliases("alpha", &["alpha-alias"]));
        let registry = SlackRegistry::new(commands, Vec::new(), Vec::new());
        let demoted = BTreeSet::from(["version".to_owned()]);
        let manifest = registry.manifest(&demoted, "https://example.invalid/slack/commands");
        assert_eq!(manifest.len(), SLACK_MANIFEST_SLASH_CAP);
        assert!(!manifest.command_names().contains(&"version"));
        assert!(!manifest.command_names().contains(&"ver"));
        assert!(!manifest.command_names().contains(&"alpha-alias"));
    }

    #[test]
    fn demoted_names_never_leak_and_stay_reachable_via_hermes() {
        let commands = DEFAULT_DEMOTED_SLACK_COMMANDS
            .iter()
            .copied()
            .map(command)
            .collect::<Vec<_>>();
        let registry = SlackRegistry::new(commands, Vec::new(), Vec::new());
        let demoted = default_demoted_slack_commands();
        let manifest = registry.manifest(&demoted, "https://example.invalid/hook");
        let native = manifest
            .command_names()
            .into_iter()
            .collect::<BTreeSet<_>>();
        let leaked = demoted
            .iter()
            .filter(|name| native.contains(name.as_str()))
            .cloned()
            .collect::<Vec<_>>();
        assert_eq!(leaked, [] as [String; 0]);
        assert!(registry.demoted_are_reachable(&demoted));
        for name in &demoted {
            assert_eq!(
                registry.route(&format!("/{name}")),
                Some(SlackRoute::Native { name: name.clone() })
            );
            assert!(registry.hermes_subcommands().contains(name));
        }
    }

    #[test]
    fn runtime_universe_stays_uncapped_for_grandfathered_apps() {
        let commands = (0..40)
            .map(|index| command(&format!("grandfathered-{index}")))
            .collect::<Vec<_>>();
        let registry = SlackRegistry::new(commands, Vec::new(), Vec::new());
        let manifest = registry.manifest_with_cap(
            &BTreeSet::new(),
            "https://example.invalid/hook",
            SLACK_MANIFEST_SLASH_CAP,
        );
        assert_eq!(manifest.len(), SLACK_MANIFEST_SLASH_CAP);
        let universe = registry.registrable_names();
        assert!(universe.len() > SLACK_MANIFEST_SLASH_CAP);
        for index in 0..40 {
            let slash = format!("/grandfathered-{index}");
            assert!(registry.answers(&slash));
        }
        assert!(registry.answers("/hermes"));
        assert!(!registry.answers("/topic"));
        assert!(!registry.answers("/hermes-evil"));
    }

    #[test]
    fn retired_names_are_answered_with_a_rename_notice() {
        let registry = SlackRegistry::new(
            vec![command("nickname")],
            Vec::new(),
            vec![RetiredSlash::new(
                "name",
                "The /name command is now /nickname.",
            )],
        );
        assert_eq!(
            registry.route("/name"),
            Some(SlackRoute::Renamed {
                old_name: "name".to_owned(),
                notice: "The /name command is now /nickname.".to_owned(),
            })
        );
        assert!(registry.registrable_names().contains(&"name".to_owned()));
        assert!(
            !registry
                .manifest(&BTreeSet::new(), "https://example.invalid/hook")
                .command_names()
                .contains(&"name")
        );
        assert!(!registry.answers("/name-evil"));
    }

    #[test]
    fn setup_names_the_route_new_manifests_declare() {
        assert!(SETUP_HOME_CHANNEL_HINT.contains("/hermes sethome"));
        let registry = SlackRegistry::new(vec![command("sethome")], Vec::new(), Vec::new());
        let manifest = registry.manifest(
            &default_demoted_slack_commands(),
            "https://example.invalid/hook",
        );
        assert_eq!(manifest.command_names(), vec!["hermes"]);
        assert!(registry.answers("/hermes sethome"));
        assert!(registry.answers("/sethome"));
    }

    #[test]
    fn names_are_sanitized_to_slacks_grammar_and_limit() {
        assert_eq!(sanitize_slack_name(" Hello.World! "), "helloworld");
        assert_eq!(sanitize_slack_name("__--"), "");
        assert_eq!(sanitize_slack_name("UPPER-case_Name"), "upper-case_name");
        let long = "a".repeat(SLACK_SLASH_NAME_LIMIT + 10);
        assert_eq!(
            sanitize_slack_name(&long).chars().count(),
            SLACK_SLASH_NAME_LIMIT
        );
        assert_eq!(sanitize_slack_name("name/evil"), "nameevil");
    }

    #[test]
    fn manifest_json_keeps_required_fields_and_redacts_debug() {
        let registry = SlackRegistry::new(vec![command("alpha")], Vec::new(), Vec::new());
        let manifest =
            registry.manifest(&BTreeSet::new(), "https://example.invalid/private/socket");
        let value = manifest.to_json();
        assert_eq!(
            value["features"]["slash_commands"][0]["command"],
            json!("/hermes")
        );
        assert_eq!(
            value["features"]["slash_commands"][1]["should_escape"],
            json!(false)
        );
        let debug = format!("{manifest:?}");
        assert!(debug.contains("<redacted>"));
        assert!(!debug.contains("example.invalid"));
    }

    #[test]
    fn native_stop_carries_its_own_thread_and_canonical_scope() {
        let stop = SlackNativeStopPayload::parse(
            &json!({"channel": "C1", "thread_ts": "1700.001", "user": "U1", "team": "T1"}),
            None,
            None,
        )
        .unwrap();
        let command = stop.to_stop_command();
        assert_eq!(command["command"], "/stop");
        assert_eq!(command["thread_ts"], "1700.001");
        assert_eq!(command[STOP_ONLY_THREAD_KEY], "1700.001");
        assert_eq!(command["team_id"], "T1");
        assert!(
            stop.stop_scope_key()
                .starts_with("slack-native-stop-v1|2:T1|")
        );

        let same = SlackActiveTurnThread {
            thread_id: None,
            message_id: Some("1700.001".to_owned()),
            raw_thread_ts: None,
        };
        let other = SlackActiveTurnThread {
            thread_id: Some("1700.002".to_owned()),
            message_id: None,
            raw_thread_ts: None,
        };
        assert!(native_stop_may_interrupt(&stop, &same));
        assert!(!native_stop_may_interrupt(&stop, &other));
    }

    #[test]
    fn org_wide_stop_resolves_the_active_team_and_enterprise() {
        let stop = SlackNativeStopPayload::parse(
            &json!({"channel": "D1", "thread_ts": "42.100", "user": "U9"}),
            Some(&json!({
                "enterprise_id": "E1",
                "authorizations": [{"team_id": "T-active", "enterprise_id": "E1", "is_enterprise_install": true}]
            })),
            Some("T-active"),
        )
        .unwrap();
        assert_eq!(stop.team_id.as_deref(), Some("T-active"));
        assert_eq!(stop.enterprise_id.as_deref(), Some("E1"));
        assert_eq!(stop.to_stop_command()["channel_id"], "D1");

        for malformed in [
            json!({"channel": "C1", "user": "U1"}),
            json!({"channel": "C1", "thread_ts": "bad/thread", "user": "U1"}),
            json!({"channel": "C1", "thread_ts": "1.1"}),
        ] {
            assert!(SlackNativeStopPayload::parse(&malformed, None, None).is_none());
        }
    }

    #[test]
    fn slack_connect_stop_uses_authorization_then_envelope_before_event_team() {
        let event = json!({
            "channel": "C1",
            "thread_ts": "1700.001",
            "user": "U1",
            "team_id": "T-inner-id",
            "team": "T-foreign"
        });
        let authorized = SlackNativeStopPayload::parse(
            &event,
            Some(&json!({
                "team_id": "T-envelope",
                "authorizations": [{"team_id": "T-installed"}]
            })),
            Some("T-installed"),
        )
        .unwrap();
        assert_eq!(authorized.team_id.as_deref(), Some("T-installed"));

        let enveloped = SlackNativeStopPayload::parse(
            &event,
            Some(&json!({"team_id": "T-envelope"})),
            Some("T-envelope"),
        )
        .unwrap();
        assert_eq!(enveloped.team_id.as_deref(), Some("T-envelope"));
    }

    #[test]
    fn native_stop_rejects_a_team_outside_the_authenticated_install() {
        let event = json!({
            "channel": "C1",
            "thread_ts": "1700.001",
            "user": "U1",
            "team": "T-foreign"
        });
        for body in [
            json!({"authorizations": [{"team_id": "T-foreign"}]}),
            json!({"team_id": "T-foreign"}),
            json!({}),
        ] {
            assert!(
                SlackNativeStopPayload::parse(&event, Some(&body), Some("T-installed")).is_none(),
                "accepted foreign team from {body}"
            );
        }
    }

    #[test]
    fn native_stop_status_clears_only_an_accepted_stop_without_a_new_turn() {
        assert_eq!(native_stop_completion_status(true, false), Some("active"));
        assert_eq!(native_stop_completion_status(false, false), None);
        assert_eq!(native_stop_completion_status(true, true), None);
        assert_eq!(SLACK_NATIVE_STOP_EVENT, "agent_session_stopped");
    }
}
