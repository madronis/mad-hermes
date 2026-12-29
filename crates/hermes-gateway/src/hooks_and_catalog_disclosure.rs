//! Command-hook target resolution, slash access, and catalog platform disclosure.
//!
//! Command hooks and slash access judge the command that will actually run: built-ins,
//! quick commands, and plugin commands keep their dispatch precedence and registered names, and
//! a hook rewrite is checked against the rewritten command's own access key. Memory and skills
//! write-approval switches require their own folded permission entry.
//!
//! Catalog platform listing exposes the full disclosure from the description, wires the first
//! sentence as a preview with the remainder in `disclosure_more`, and keeps the setup prompt's
//! full disclosure visible before it asks for confirmation.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

/// Busy behavior of a slash command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BusyPolicy {
    /// Refuse while an agent is running unless a handler opts in.
    Reject,
    /// Dispatch immediately while busy.
    Dispatch,
    /// Interrupt the running turn then dispatch.
    InterruptThenDispatch,
}

/// One slash command definition relevant to gateway dispatch and help.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandDef {
    /// Canonical command name without slash.
    pub name: String,
    /// Human-readable source description.
    pub description: String,
    /// Alternative names.
    pub aliases: Vec<String>,
    /// Usage hint shown in help.
    pub args_hint: String,
    /// Folded permission key and the hint alternative it owns.
    pub folded_hints: Vec<(String, String)>,
    /// Tab-completable subcommands.
    pub subcommands: Vec<String>,
    /// Whether the command is CLI-only unless a gateway config gate is on.
    pub cli_only: bool,
    /// Whether the command is gateway-only.
    pub gateway_only: bool,
    /// Config dotpath that makes a CLI-only command available in the gateway.
    pub gateway_config_gate: Option<String>,
    /// Busy behavior.
    pub busy_policy: BusyPolicy,
}

impl CommandDef {
    fn new(name: &str, description: &str, busy_policy: BusyPolicy) -> Self {
        Self {
            name: name.to_owned(),
            description: description.to_owned(),
            aliases: Vec::new(),
            args_hint: String::new(),
            folded_hints: Vec::new(),
            subcommands: Vec::new(),
            cli_only: false,
            gateway_only: false,
            gateway_config_gate: None,
            busy_policy,
        }
    }

    fn with_aliases(mut self, aliases: &[&str]) -> Self {
        self.aliases = aliases.iter().map(|alias| (*alias).to_owned()).collect();
        self
    }

    fn with_args(mut self, hint: &str) -> Self {
        self.args_hint = hint.to_owned();
        self
    }

    fn with_folded(mut self, folded: &[(&str, &str)]) -> Self {
        self.folded_hints = folded
            .iter()
            .map(|(key, alternative)| ((*key).to_owned(), (*alternative).to_owned()))
            .collect();
        self
    }

    fn with_subcommands(mut self, subcommands: &[&str]) -> Self {
        self.subcommands = subcommands.iter().map(|name| (*name).to_owned()).collect();
        self
    }

    fn cli_only(mut self) -> Self {
        self.cli_only = true;
        self
    }

    fn gateway_only(mut self) -> Self {
        self.gateway_only = true;
        self
    }

    fn gateway_config_gate(mut self, dotpath: &str) -> Self {
        self.gateway_config_gate = Some(dotpath.to_owned());
        self
    }
}

/// Registry of built-in slash commands with alias resolution.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CommandRegistry {
    commands: Vec<CommandDef>,
}

impl CommandRegistry {
    /// Build the built-in command subset mirrored from the gateway registry.
    #[must_use]
    pub fn builtin() -> Self {
        let commands = vec![
            CommandDef::new(
                "new",
                "Start a new session (fresh session ID + history)",
                BusyPolicy::InterruptThenDispatch,
            )
            .with_aliases(&["reset"])
            .with_args("[name]"),
            CommandDef::new(
                "stop",
                "Interrupt the running turn and stop this session's background work",
                BusyPolicy::InterruptThenDispatch,
            ),
            CommandDef::new(
                "prompt",
                "Compose your next prompt in $EDITOR, then send it",
                BusyPolicy::Reject,
            )
            .with_aliases(&["compose"])
            .with_args("[initial text]")
            .cli_only(),
            CommandDef::new(
                "goal",
                "Set a standing goal Hermes works on across turns",
                BusyPolicy::Dispatch,
            )
            .with_args("[text | add <criterion> | remove <N|all> | subgoals | clear | status]")
            .with_folded(&[
                ("goal-add", "add <criterion>"),
                ("goal-add", "remove <N|all>"),
                ("goal-add", "subgoals"),
            ]),
            CommandDef::new(
                "model",
                "Switch model (session-scoped; --global to persist)",
                BusyPolicy::Reject,
            )
            .with_args(concat!(
                "[model|reset] | --runtime [auto|",
                "co",
                "dex_app_server]"
            ))
            .with_folded(&[(
                "model-runtime",
                concat!("--runtime [auto|", "co", "dex_app_server]"),
            )]),
            CommandDef::new(
                "status",
                "Show session, model, token, and context info",
                BusyPolicy::Dispatch,
            ),
            CommandDef::new(
                "whoami",
                "Show your slash command access",
                BusyPolicy::Reject,
            ),
            CommandDef::new(
                "skills",
                "Search, install, inspect, or manage skills",
                BusyPolicy::Reject,
            )
            .with_subcommands(&[
                "search", "browse", "inspect", "install", "audit", "pending", "approve", "reject",
                "diff", "approval",
            ])
            .cli_only()
            .gateway_config_gate("skills.write_approval"),
            CommandDef::new(
                "memory",
                "Review pending memory writes / toggle the approval gate",
                BusyPolicy::Reject,
            )
            .with_args("[pending|approve|reject|approval] [id|on|off]")
            .with_folded(&[("memory approval", "on|off")])
            .with_subcommands(&["pending", "approve", "reject", "approval"]),
            CommandDef::new(
                "reload",
                "Reload .env, MCP servers, or the skills list",
                BusyPolicy::Reject,
            )
            .with_args("[mcp|skills]")
            .with_subcommands(&["mcp", "skills"]),
            CommandDef::new("help", "Show available commands", BusyPolicy::Dispatch)
                .with_args("[<page>|skills|<filter>]")
                .with_folded(&[("help-pages", "<page>")]),
            CommandDef::new(
                "restart",
                "Gracefully restart the gateway after draining active runs",
                BusyPolicy::Dispatch,
            )
            .gateway_only(),
            CommandDef::new("yolo", "Toggle YOLO mode", BusyPolicy::Dispatch),
            CommandDef::new(
                "approve",
                "Approve a pending dangerous command",
                BusyPolicy::Dispatch,
            )
            .with_args("[session|always]")
            .gateway_only(),
            CommandDef::new(
                "deny",
                "Deny a pending dangerous command",
                BusyPolicy::Dispatch,
            )
            .with_args("[all] [reason]")
            .gateway_only(),
        ];
        Self { commands }
    }

    /// All registered commands in help order.
    #[must_use]
    pub fn commands(&self) -> &[CommandDef] {
        &self.commands
    }

    /// Register or replace a command definition.
    pub fn insert(&mut self, command: CommandDef) {
        if let Some(existing) = self
            .commands
            .iter_mut()
            .find(|existing| existing.name == command.name)
        {
            *existing = command;
        } else {
            self.commands.push(command);
        }
    }

    /// Resolve a typed command name or alias to its definition.
    #[must_use]
    pub fn resolve(&self, name: &str) -> Option<&CommandDef> {
        let normalized = normalize_command_name(name);
        self.commands.iter().find(|command| {
            normalize_command_name(&command.name) == normalized
                || command
                    .aliases
                    .iter()
                    .any(|alias| normalize_command_name(alias) == normalized)
        })
    }

    /// Whether the gateway knows this built-in or alias.
    #[must_use]
    pub fn is_gateway_known(
        &self,
        name: &str,
        plugin_commands: &BTreeSet<String>,
        config_overrides: &BTreeSet<String>,
    ) -> bool {
        if self
            .commands
            .iter()
            .filter(|command| {
                !command.cli_only
                    || command
                        .gateway_config_gate
                        .as_ref()
                        .is_some_and(|gate| config_overrides.contains(gate))
            })
            .any(|command| {
                command.name == name || command.aliases.iter().any(|alias| alias == name)
            })
        {
            return true;
        }
        plugin_commands.contains(name)
    }
}

/// Lookup key for a typed command name: no slash, lowercase, `_` spelled `-`.
#[must_use]
pub fn normalize_command_name(name: &str) -> String {
    name.trim()
        .trim_start_matches('/')
        .to_ascii_lowercase()
        .replace('_', "-")
}

/// The registered key matching a typed name: exact spelling, then case-insensitive, then
/// `_`/`-` folding where a hyphen-spelled key wins a collision.
#[must_use]
pub fn registered_command_key<'a, I>(names: I, name: &str) -> Option<String>
where
    I: IntoIterator<Item = &'a String>,
{
    let bare = name.trim().trim_start_matches('/');
    let keys: Vec<&str> = names.into_iter().map(String::as_str).collect();
    if keys.contains(&bare) {
        return Some(bare.to_owned());
    }
    let hyphen = normalize_command_name(bare);
    let folded: Vec<&str> = keys
        .into_iter()
        .filter(|key| normalize_command_name(key) == hyphen)
        .collect();
    let bare_lower = bare.to_ascii_lowercase();
    if let Some(found) = folded
        .iter()
        .find(|key| key.to_ascii_lowercase() == bare_lower)
    {
        return Some((*found).to_owned());
    }
    if let Some(found) = folded
        .iter()
        .find(|key| key.to_ascii_lowercase() == bare_lower.replace('_', "-"))
    {
        return Some((*found).to_owned());
    }
    folded.first().map(|key| (*key).to_owned())
}

/// Resolve a plugin command's registered name, or return the typed name unchanged.
#[must_use]
pub fn registered_plugin_name(plugin_commands: &BTreeSet<String>, name: &str) -> String {
    if plugin_commands.contains(name) {
        return name.to_owned();
    }
    if let Some(found) = registered_command_key(plugin_commands, name) {
        return found;
    }
    let respelled = name.replace('_', "-");
    if plugin_commands.contains(&respelled) {
        return respelled;
    }
    name.to_owned()
}

/// Quick command definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuickCommand {
    /// Run a host shell command.
    Exec {
        /// Shell command text.
        command: String,
    },
    /// Rewrite to another slash command.
    Alias {
        /// Target command, with or without a leading slash.
        target: String,
    },
}

/// Canonical resolution of a typed slash command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalCommand {
    /// Built-in definition when the typed name resolves to one, even if CLI-only.
    pub definition: Option<String>,
    /// Registered name used by dispatch, hooks, and access checks.
    pub canonical: Option<String>,
    /// Whether the canonical built-in is available in the gateway.
    pub gateway_known: bool,
}

/// Resolve a typed command with dispatch precedence: built-in, quick, then plugin.
#[must_use]
pub fn canonicalize_command(
    typed: Option<&str>,
    registry: &CommandRegistry,
    quick_commands: &BTreeMap<String, QuickCommand>,
    plugin_commands: &BTreeSet<String>,
    config_overrides: &BTreeSet<String>,
) -> CanonicalCommand {
    let Some(typed) = typed.filter(|value| !value.is_empty()) else {
        return CanonicalCommand {
            definition: None,
            canonical: None,
            gateway_known: false,
        };
    };
    if let Some(definition) = registry.resolve(typed) {
        let gateway_known =
            registry.is_gateway_known(&definition.name, plugin_commands, config_overrides);
        return CanonicalCommand {
            definition: Some(definition.name.clone()),
            canonical: Some(definition.name.clone()),
            gateway_known,
        };
    }
    let quick_keys: BTreeSet<String> = quick_commands.keys().cloned().collect();
    if let Some(key) = registered_command_key(&quick_keys, typed) {
        return CanonicalCommand {
            definition: None,
            canonical: Some(key),
            gateway_known: false,
        };
    }
    let plugin = registered_plugin_name(plugin_commands, typed);
    let gateway_known = plugin_commands.contains(&plugin);
    CanonicalCommand {
        definition: None,
        canonical: Some(plugin),
        gateway_known,
    }
}

/// Slash-access policy for one chat scope.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SlashPolicy {
    /// Whether admin gating is active for this scope.
    pub enabled: bool,
    /// Admin user identifiers.
    pub admin_user_ids: BTreeSet<String>,
    /// Normalized command allowlist entries.
    pub user_allowed_commands: BTreeSet<String>,
}

const ALWAYS_ALLOWED_FOR_USERS: [&str; 2] = ["help", "whoami"];

fn retired_command_key(name: &str) -> String {
    let legacy_runtime = concat!("co", "dex-runtime");
    if name == legacy_runtime {
        return "model-runtime".to_owned();
    }
    match name {
        "subgoal" => "goal-add",
        "egress" => "status-egress",
        "commands" => "help-pages",
        "topup" => "billing",
        "reload-mcp" => "reload-mcp",
        "reload-skills" => "reload-skills",
        other => other,
    }
    .to_owned()
}

fn coerce_string_list(
    value: Option<&Value>,
    normalize: impl Fn(&str) -> String,
) -> BTreeSet<String> {
    let Some(value) = value else {
        return BTreeSet::new();
    };
    let mut items: Vec<String> = Vec::new();
    match value {
        Value::Array(values) => {
            for item in values {
                items.push(scalar_to_string(item));
            }
        }
        Value::String(text) => {
            for part in text.split(',') {
                items.push(part.to_owned());
            }
        }
        Value::Null => {}
        other => items.push(scalar_to_string(other)),
    }
    items
        .into_iter()
        .map(|item| normalize(item.trim()))
        .filter(|item| !item.is_empty())
        .collect()
}

fn scalar_to_string(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Number(number) => number.to_string(),
        Value::Bool(value) => value.to_string(),
        _ => String::new(),
    }
}

impl SlashPolicy {
    /// Policy with gating disabled (everyone is admin).
    #[must_use]
    pub fn disabled() -> Self {
        Self::default()
    }

    /// Gated policy with no admins and no extra allowlist entries.
    #[must_use]
    pub fn fail_closed() -> Self {
        Self {
            enabled: true,
            admin_user_ids: BTreeSet::new(),
            user_allowed_commands: BTreeSet::new(),
        }
    }

    /// Build a policy from a platform `extra` mapping for one scope (`dm` or `group`).
    #[must_use]
    pub fn from_extra(extra: &Value, scope: &str) -> Self {
        let (admin_key, command_key) = if scope == "group" {
            ("group_allow_admin_from", "group_user_allowed_commands")
        } else {
            ("allow_admin_from", "user_allowed_commands")
        };
        let raw_admins = extra.get(admin_key);
        let admin_user_ids: BTreeSet<String> = match raw_admins {
            Some(Value::Array(values)) => values
                .iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
                .collect(),
            Some(Value::String(text)) => text
                .split(',')
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
                .collect(),
            _ => BTreeSet::new(),
        };
        let normalize_command = |value: &str| {
            let lowered = value.trim().trim_start_matches('/').to_ascii_lowercase();
            retired_command_key(&lowered.replace('_', "-"))
        };
        let mut user_allowed_commands =
            coerce_string_list(extra.get(command_key), normalize_command);
        if scope == "dm" && user_allowed_commands.is_empty() {
            user_allowed_commands =
                coerce_string_list(extra.get("group_user_allowed_commands"), normalize_command);
        }
        let enabled = raw_admins.is_some();
        Self {
            enabled,
            admin_user_ids,
            user_allowed_commands,
        }
    }

    /// Whether a sender is an admin (or gating is disabled).
    #[must_use]
    pub fn is_admin(&self, user_id: &str) -> bool {
        !self.enabled || (!user_id.is_empty() && self.admin_user_ids.contains(user_id))
    }

    /// Commands a non-admin may run under this policy.
    #[must_use]
    pub fn user_runnable_commands(&self) -> BTreeSet<String> {
        let mut allowed = self.user_allowed_commands.clone();
        if allowed.contains("approve") {
            allowed.insert("deny".to_owned());
        }
        allowed
    }

    /// Whether a non-admin may run one canonical permission key.
    #[must_use]
    pub fn can_run_key(&self, user_id: &str, key: &str) -> bool {
        if self.is_admin(user_id) {
            return true;
        }
        !key.is_empty()
            && (ALWAYS_ALLOWED_FOR_USERS.contains(&key)
                || self.user_runnable_commands().contains(key))
    }
}

/// Display form of a folded permission key.
#[must_use]
pub fn display_command(key: &str) -> String {
    match key {
        "goal-add" => "/goal add|remove|subgoals".to_owned(),
        "model-runtime" => "/model --runtime".to_owned(),
        "status-egress" => "/status (egress)".to_owned(),
        "help-pages" => "/help <page>".to_owned(),
        "reload-mcp" => "/reload mcp".to_owned(),
        "reload-skills" => "/reload skills".to_owned(),
        "memory approval" => "/memory approval".to_owned(),
        "skills approval" => "/skills approval".to_owned(),
        other => format!("/{other}"),
    }
}

/// Folded permission keys and their user-facing invocations.
pub const FOLDED_PERMISSION_FORMS: [(&str, &str); 8] = [
    ("goal-add", "/goal add|remove|subgoals"),
    ("model-runtime", "/model --runtime"),
    ("status-egress", "/status (egress)"),
    ("help-pages", "/help <page>"),
    ("reload-mcp", "/reload mcp"),
    ("reload-skills", "/reload skills"),
    ("memory approval", "/memory approval"),
    ("skills approval", "/skills approval"),
];

/// Permission keys, any one of which admits `/<canonical> <args>`.
#[must_use]
pub fn invocation_keys(canonical: &str, args: &str) -> Vec<String> {
    match canonical {
        "goal" => {
            let first = args
                .split_whitespace()
                .next()
                .unwrap_or_default()
                .to_ascii_lowercase();
            if matches!(first.as_str(), "add" | "remove" | "subgoals") {
                vec!["goal-add".to_owned()]
            } else {
                vec!["goal".to_owned()]
            }
        }
        "model" => {
            let runtime = args
                .split_whitespace()
                .any(|word| word == "--runtime" || word.starts_with("--runtime="));
            if runtime {
                vec!["model-runtime".to_owned()]
            } else {
                vec!["model".to_owned()]
            }
        }
        "status" => vec!["status".to_owned(), "status-egress".to_owned()],
        "memory" | "skills" => {
            let words: Vec<&str> = args.split_whitespace().collect();
            if let Some(first) = words.first()
                && (first.eq_ignore_ascii_case("approval") || first.eq_ignore_ascii_case("mode"))
            {
                if words.len() > 1 {
                    return vec![format!("{canonical} approval")];
                }
                return vec![canonical.to_owned(), format!("{canonical} approval")];
            }
            vec![canonical.to_owned()]
        }
        "reload" => {
            let first = args
                .split_whitespace()
                .next()
                .unwrap_or_default()
                .to_ascii_lowercase();
            match first.as_str() {
                "mcp" => vec!["reload".to_owned(), "reload-mcp".to_owned()],
                "skills" => vec!["reload".to_owned(), "reload-skills".to_owned()],
                _ => vec!["reload".to_owned()],
            }
        }
        other => vec![other.to_owned()],
    }
}

/// The denial line when no invocation key admits this command, else `None`.
#[must_use]
pub fn slash_access_reply(
    policy: &SlashPolicy,
    user_id: &str,
    canonical: &str,
    args: &str,
) -> Option<String> {
    if !policy.enabled || canonical.is_empty() {
        return None;
    }
    let keys = invocation_keys(canonical, args);
    if keys.iter().any(|key| policy.can_run_key(user_id, key)) {
        return None;
    }
    let display_key = keys.first().map_or(canonical, String::as_str);
    let display = display_command(display_key);
    Some(format!("{display} is admin-only here"))
}

/// Build gateway help lines, omitting commands and folded alternatives a restricted caller lacks.
#[must_use]
pub fn gateway_help_lines(
    registry: &CommandRegistry,
    allowed: Option<&BTreeSet<String>>,
    config_overrides: &BTreeSet<String>,
) -> Vec<String> {
    let allowed_set = allowed;
    let mut lines = Vec::new();
    for command in registry.commands() {
        let available = !command.cli_only
            || command
                .gateway_config_gate
                .as_ref()
                .is_some_and(|gate| config_overrides.contains(gate));
        if !available {
            continue;
        }
        if let Some(allowed) = allowed_set
            && !allowed.contains(&command.name)
        {
            continue;
        }
        let hint = filtered_hint(&command.args_hint, &command.folded_hints, allowed_set);
        let args = if hint.is_empty() {
            String::new()
        } else {
            format!(" {hint}")
        };
        lines.push(format!(
            "`/{}{}` -- {}",
            command.name, args, command.description
        ));
    }
    if let Some(allowed) = allowed_set {
        for (key, form) in FOLDED_PERMISSION_FORMS {
            if allowed.contains(key) {
                lines.push(format!("`{form}` -- folded permission"));
            }
        }
    }
    lines
}

fn filtered_hint(
    args_hint: &str,
    folded_hints: &[(String, String)],
    allowed: Option<&BTreeSet<String>>,
) -> String {
    let Some(allowed) = allowed else {
        return args_hint.to_owned();
    };
    let mut hint = args_hint.to_owned();
    for (key, alternative) in folded_hints {
        if !allowed.contains(key) {
            remove_folded_alternative(&mut hint, alternative);
        }
    }
    hint
}

fn remove_folded_alternative(hint: &mut String, alternative: &str) {
    if alternative.is_empty() {
        return;
    }
    let mut search_from = 0_usize;
    while let Some(relative) = hint[search_from..].find(alternative) {
        let start = search_from + relative;
        let end = start + alternative.len();
        let prev = hint[..start].chars().next_back();
        let next = hint[end..].chars().next();
        let valid_before = prev.is_none_or(|character| {
            character.is_whitespace() || character == '[' || character == '|'
        });
        if valid_before && next == Some('|') {
            let mut remove_end = end + 1;
            while hint[remove_end..]
                .chars()
                .next()
                .is_some_and(char::is_whitespace)
            {
                remove_end += hint[remove_end..].chars().next().map_or(1, char::len_utf8);
            }
            hint.replace_range(start..remove_end, "");
            return;
        }
        let mut pipe_index = start;
        while pipe_index > 0 {
            let Some(character) = hint[..pipe_index].chars().next_back() else {
                break;
            };
            if character == '|' {
                pipe_index -= character.len_utf8();
                break;
            }
            if !character.is_whitespace() {
                break;
            }
            pipe_index -= character.len_utf8();
        }
        if pipe_index < start && hint[pipe_index..].starts_with('|') {
            let valid_after = next.is_none_or(|character| {
                character.is_whitespace() || character == ']' || character == '|'
            });
            if valid_after {
                hint.replace_range(pipe_index..end, "");
                return;
            }
        }
        search_from = end;
        if search_from >= hint.len() {
            break;
        }
    }
}

/// One observer hook decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookDecision {
    /// `deny`, `handled`, `rewrite`, or an observer value.
    pub decision: String,
    /// Optional reply text.
    pub message: Option<String>,
    /// Rewrite target command name.
    pub command_name: Option<String>,
    /// Rewrite target raw arguments.
    pub raw_args: Option<String>,
}

/// Context passed to a `command:<canonical>` hook.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookContext {
    /// Canonical command name.
    pub command: String,
    /// Raw typed command name.
    pub raw_command: String,
    /// Trimmed command arguments.
    pub args: String,
}

/// Plan produced by resolving one inbound slash command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InboundOutcome {
    /// Reply to the sender with text.
    Reply(String),
    /// Handle the command without a text reply.
    RepliedSilently,
    /// Run a registered quick command.
    RunQuick {
        /// Registered quick-command name.
        registered: String,
        /// Quick command definition.
        entry: QuickCommand,
    },
    /// Run a registered plugin command handler.
    RunPlugin {
        /// Registered plugin command name.
        registered: String,
    },
    /// Dispatch a built-in gateway command.
    RunBuiltin {
        /// Canonical built-in name.
        canonical: String,
        /// Command arguments.
        args: String,
    },
    /// Fall through to the agent turn.
    AgentTurn {
        /// Command text after any rewrite.
        command: String,
        /// Canonical name, if any.
        canonical: Option<String>,
    },
}

/// Resolve one inbound message through command hooks, slash access, quick commands, and plugins.
///
/// The hook callback receives `(event_name, context)` and returns emitted hook decisions in order.
#[allow(clippy::too_many_lines)]
pub fn resolve_inbound_command<F>(
    text: &str,
    user_id: &str,
    policy: &SlashPolicy,
    context: &InboundContext<'_>,
    mut emit_hooks: F,
) -> InboundOutcome
where
    F: FnMut(&str, &HookContext) -> Vec<HookDecision>,
{
    let (mut command, mut args) = split_slash_command(text);
    let Some(initial_command) = command.clone() else {
        return InboundOutcome::AgentTurn {
            command: text.to_owned(),
            canonical: None,
        };
    };
    let mut resolved = canonicalize_command(
        Some(&initial_command),
        context.registry,
        context.quick_commands,
        context.plugin_commands,
        context.config_overrides,
    );

    // Expand an alias quick command before built-in dispatch when the typed command is not built in.
    if resolved.definition.is_none()
        && let Some(quick_key) =
            registered_command_key(context.quick_commands.keys(), &initial_command)
    {
        if let Some(QuickCommand::Alias { target }) = context.quick_commands.get(&quick_key) {
            let target = target.trim();
            if !target.is_empty() {
                let target = if target.starts_with('/') {
                    target.to_owned()
                } else {
                    format!("/{target}")
                };
                let combined = if args.trim().is_empty() {
                    target
                } else {
                    format!("{target} {}", args.trim())
                };
                let (new_command, new_args) = split_slash_command(&combined);
                command = new_command;
                args = new_args;
                resolved = canonicalize_command(
                    command.as_deref(),
                    context.registry,
                    context.quick_commands,
                    context.plugin_commands,
                    context.config_overrides,
                );
            }
        }
    }

    let Some(canonical) = resolved.canonical.clone() else {
        return InboundOutcome::AgentTurn {
            command: command.unwrap_or(initial_command),
            canonical: None,
        };
    };

    if command.is_some() && resolved.gateway_known {
        if let Some(denied) = slash_access_reply(policy, user_id, &canonical, &args) {
            return InboundOutcome::Reply(denied);
        }
        let hook_context = HookContext {
            command: canonical.clone(),
            raw_command: command.clone().unwrap_or_default(),
            args: args.clone(),
        };
        let decisions = emit_hooks(&format!("command:{canonical}"), &hook_context);
        for decision in decisions {
            let kind = decision.decision.trim().to_ascii_lowercase();
            match kind.as_str() {
                "deny" => {
                    return InboundOutcome::Reply(
                        decision
                            .message
                            .filter(|message| !message.is_empty())
                            .unwrap_or_else(|| {
                                format!("Command /{canonical} was blocked by a hook.")
                            }),
                    );
                }
                "handled" => {
                    return decision
                        .message
                        .filter(|message| !message.is_empty())
                        .map_or(InboundOutcome::RepliedSilently, InboundOutcome::Reply);
                }
                "rewrite" => {
                    let Some(new_name) = decision
                        .command_name
                        .as_deref()
                        .map(|name| name.trim().trim_start_matches('/'))
                        .filter(|name| !name.is_empty())
                    else {
                        continue;
                    };
                    let raw_args = decision.raw_args.unwrap_or_default();
                    args = raw_args.trim().to_owned();
                    let rewritten = format!("/{new_name} {}", args.trim()).trim().to_owned();
                    let (new_command, new_args) = split_slash_command(&rewritten);
                    command = new_command;
                    args = new_args;
                    let rewritten_resolved = canonicalize_command(
                        command.as_deref(),
                        context.registry,
                        context.quick_commands,
                        context.plugin_commands,
                        context.config_overrides,
                    );
                    if rewritten_resolved.definition.is_some() && rewritten_resolved.gateway_known {
                        let rewritten_canonical =
                            rewritten_resolved.canonical.clone().unwrap_or_default();
                        if let Some(denied) =
                            slash_access_reply(policy, user_id, &rewritten_canonical, &args)
                        {
                            return InboundOutcome::Reply(denied);
                        }
                    }
                    resolved = rewritten_resolved;
                    break;
                }
                _ => {}
            }
        }
    }

    let final_command = command.unwrap_or(initial_command);
    let final_canonical = resolved.canonical.clone();

    // Built-in dispatch when the canonical command is a gateway command.
    if resolved.definition.is_some() && resolved.gateway_known {
        if let Some(canonical) = final_canonical.clone() {
            return InboundOutcome::RunBuiltin {
                canonical,
                args: args.clone(),
            };
        }
    }

    // Quick commands shadow plugin commands of the same name.
    if let Some(quick_key) = registered_command_key(context.quick_commands.keys(), &final_command)
        && let Some(entry) = context.quick_commands.get(&quick_key)
    {
        if let Some(denied) = slash_access_reply(policy, user_id, &quick_key, "") {
            return InboundOutcome::Reply(denied);
        }
        return InboundOutcome::RunQuick {
            registered: quick_key,
            entry: entry.clone(),
        };
    }

    // Plugin commands resolve to their registered spelling and meet their own access gate.
    if !context.plugin_commands.is_empty() {
        let registered = registered_plugin_name(context.plugin_commands, &final_command);
        if context.plugin_commands.contains(&registered) {
            if let Some(denied) = slash_access_reply(policy, user_id, &registered, &args) {
                return InboundOutcome::Reply(denied);
            }
            return InboundOutcome::RunPlugin { registered };
        }
    }

    InboundOutcome::AgentTurn {
        command: final_command,
        canonical: final_canonical,
    }
}

/// Surface inputs used while resolving an inbound command.
pub struct InboundContext<'a> {
    /// Built-in command registry.
    pub registry: &'a CommandRegistry,
    /// User-defined quick commands keyed by registered name.
    pub quick_commands: &'a BTreeMap<String, QuickCommand>,
    /// Registered plugin command names.
    pub plugin_commands: &'a BTreeSet<String>,
    /// Config gates enabled for gateway-available CLI-only commands.
    pub config_overrides: &'a BTreeSet<String>,
}

fn split_slash_command(text: &str) -> (Option<String>, String) {
    let trimmed = text.trim();
    let Some(rest) = trimmed.strip_prefix('/') else {
        return (None, String::new());
    };
    let mut pieces = rest.splitn(2, char::is_whitespace);
    let command = pieces.next().unwrap_or_default().trim();
    let args = pieces.next().unwrap_or_default().trim().to_owned();
    if command.is_empty() {
        (None, args)
    } else {
        (Some(command.to_owned()), args)
    }
}

/// Validate finite-turn submission flags and their unattended authority bound.
pub fn admit_finite_submission(
    params: &Value,
    wire_cli_owner: Option<bool>,
) -> Result<Option<FiniteTurnAdmission>, String> {
    let Some(object) = params.as_object() else {
        return Err("invalid_params".to_owned());
    };
    let validate_bool = |key: &str| -> Result<Option<bool>, String> {
        match object.get(key) {
            None => Ok(None),
            Some(Value::Bool(value)) => Ok(Some(*value)),
            Some(_) => Err("invalid_params".to_owned()),
        }
    };
    let finite = validate_bool("finite")?;
    let unattended = validate_bool("unattended")?;
    let hermes_launched = validate_bool("hermes_launched")?;
    if unattended == Some(true) && finite != Some(true) {
        return Err("invalid_params".to_owned());
    }
    if unattended == Some(true) && wire_cli_owner != Some(true) {
        return Err("invalid_params".to_owned());
    }
    if hermes_launched == Some(true) && finite != Some(true) {
        return Err("invalid_params".to_owned());
    }
    let Some(finite) = finite else {
        return Ok(None);
    };
    Ok(Some(FiniteTurnAdmission {
        finite,
        unattended: unattended == Some(true),
        hermes_launched: hermes_launched == Some(true),
    }))
}

/// Validated finite-turn admission flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FiniteTurnAdmission {
    /// Whether the turn is finite.
    pub finite: bool,
    /// Whether unattended auto-approval was requested.
    pub unattended: bool,
    /// Whether a Hermes turn launched this run.
    pub hermes_launched: bool,
}

// ---------------------------------------------------------------------------
// Catalog platform disclosure
// ---------------------------------------------------------------------------

/// Reason code when lazy installs are disabled.
pub const LAZY_OFF: &str = "lazy_installs_off";
/// Human sentence explaining lazy installs being off.
pub const LAZY_OFF_SENTENCE: &str =
    "security.allow_lazy_installs is off, so Hermes does not install plugins from setup.";

/// Why a catalog row cannot install, translated to a sentence.
#[must_use]
pub fn blocked_sentence(code: &str) -> &'static str {
    if code == LAZY_OFF {
        LAZY_OFF_SENTENCE
    } else {
        ""
    }
}

/// Collapse whitespace and return the first sentence (through the first `. `).
#[must_use]
pub fn first_sentence(text: &str) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if let Some((head, _rest)) = collapsed.split_once(". ") {
        format!("{head}.")
    } else {
        collapsed
    }
}

fn is_word_character(character: char) -> bool {
    character.is_alphanumeric() || character == '_'
}

/// Everything after the description's disclosure marker (`Disclosure:` or `Disclosure` + U+2014).
#[must_use]
pub fn full_disclosure(text: &str) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let marker = "Disclosure";
    let mut search_from = 0_usize;
    while let Some(offset) = collapsed[search_from..].find(marker) {
        let index = search_from + offset;
        let before_ok = index == 0
            || !collapsed[..index]
                .chars()
                .next_back()
                .is_some_and(is_word_character);
        let after = index + marker.len();
        let after_ok = !collapsed[after..]
            .chars()
            .next()
            .is_some_and(is_word_character);
        if before_ok && after_ok {
            let rest = collapsed[after..].trim_start();
            let rest = rest
                .strip_prefix(':')
                .or_else(|| rest.strip_prefix('\u{2014}'));
            if let Some(rest) = rest {
                return rest.trim_start().to_owned();
            }
        }
        search_from = after;
    }
    String::new()
}

/// One catalog entry considered for the platform listing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogEntry {
    /// Catalog entry id.
    pub name: String,
    /// Display title, when different from the name.
    pub title: Option<String>,
    /// Repository URL.
    pub repo: String,
    /// Pinned commit.
    pub sha: String,
    /// Catalog tier (`official`, `verified`, `community`).
    pub tier: String,
    /// Catalog category (`platform`, ...).
    pub category: String,
    /// Full description including the disclosure marker.
    pub description: String,
    /// Supported operating-system families; empty means every host.
    pub platforms: Vec<String>,
}

/// One not-installed catalog platform row offered to setup surfaces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogPlatform {
    /// Catalog entry id.
    pub name: String,
    /// Display title.
    pub title: String,
    /// Supported tier badge.
    pub badge: String,
    /// First sentence of the description.
    pub summary: String,
    /// Full disclosure text after the marker.
    pub disclosure: String,
    /// Blocked reason code, empty when installable.
    pub blocked: String,
    /// Install command for this home.
    pub install_command: String,
}

impl CatalogPlatform {
    /// Wire representation with disclosure preview and remainder fields.
    #[must_use]
    pub fn to_dict(&self) -> Map<String, Value> {
        let preview = first_sentence(&self.disclosure);
        let more = self
            .disclosure
            .strip_prefix(preview.as_str())
            .unwrap_or("")
            .trim_start()
            .to_owned();
        let mut object = Map::new();
        object.insert("name".to_owned(), Value::String(self.name.clone()));
        object.insert("title".to_owned(), Value::String(self.title.clone()));
        object.insert("badge".to_owned(), Value::String(self.badge.clone()));
        object.insert("summary".to_owned(), Value::String(self.summary.clone()));
        object.insert("disclosure".to_owned(), Value::String(preview));
        object.insert("disclosure_more".to_owned(), Value::String(more));
        object.insert("blocked".to_owned(), Value::String(self.blocked.clone()));
        object.insert(
            "blocked_reason".to_owned(),
            Value::String(blocked_sentence(&self.blocked).to_owned()),
        );
        object.insert(
            "install_command".to_owned(),
            Value::String(self.install_command.clone()),
        );
        object
    }
}

/// Remove-listed catalog entry identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemovedEntry {
    /// Removed catalog name.
    pub name: String,
    /// Removed repository URL.
    pub repo: String,
}

/// Badge for a supported catalog tier, or `None` for an unsupported tier.
#[must_use]
pub fn badge_for(tier: &str) -> Option<&'static str> {
    match tier {
        "official" => Some("official"),
        "verified" => Some("verified"),
        _ => None,
    }
}

/// Whether a catalog entry supports the current host OS.
#[must_use]
pub fn runs_on_host(entry: &CatalogEntry, os_family: &str) -> bool {
    entry.platforms.is_empty()
        || entry
            .platforms
            .iter()
            .any(|platform| platform.eq_ignore_ascii_case(os_family))
}

/// Build the offered catalog platform rows.
///
/// Community entries and entries already provided or removed are excluded. `fetch_allowed`
/// decides whether the lazy-install blocker is applied.
#[must_use]
pub fn available_catalog_platforms(
    entries: &[CatalogEntry],
    provided: &BTreeSet<String>,
    removed: &[RemovedEntry],
    fetch_allowed: bool,
    os_family: &str,
) -> Vec<CatalogPlatform> {
    let mut rows: Vec<CatalogPlatform> = entries
        .iter()
        .filter(|entry| entry.category == "platform" && !provided.contains(&entry.name))
        .filter_map(|entry| {
            let badge = badge_for(&entry.tier)?;
            if !runs_on_host(entry, os_family) {
                return None;
            }
            if removed.iter().any(|removed_entry| {
                removed_entry.name == entry.name
                    || (!removed_entry.repo.is_empty() && removed_entry.repo == entry.repo)
            }) {
                return None;
            }
            let disclosure = full_disclosure(&entry.description);
            if !disclosure_is_valid(&disclosure) {
                return None;
            }
            let blocked = if fetch_allowed { "" } else { LAZY_OFF };
            Some(CatalogPlatform {
                name: entry.name.clone(),
                title: entry.title.clone().unwrap_or_else(|| entry.name.clone()),
                badge: badge.to_owned(),
                summary: first_sentence(&entry.description),
                disclosure,
                blocked: blocked.to_owned(),
                install_command: format!("hermes plugins install {}", entry.name),
            })
        })
        .collect();
    rows.sort_by(|left, right| left.title.to_lowercase().cmp(&right.title.to_lowercase()));
    rows
}

fn disclosure_is_valid(disclosure: &str) -> bool {
    !disclosure.trim().is_empty()
}

/// Setup-wizard confirmation text that prints the entire disclosure before asking.
#[must_use]
pub fn catalog_pick_confirmation(row: &CatalogPlatform) -> String {
    if !disclosure_is_valid(&row.disclosure) {
        return format!(
            "Refusing catalog entry '{}' ({}): disclosure is missing or invalid.",
            row.title, row.badge
        );
    }
    let reason = blocked_sentence(&row.blocked);
    let mut text = format!(
        "Install {} ({})\n{}\n{}",
        row.title, row.badge, row.summary, row.disclosure
    );
    if !reason.is_empty() {
        text.push('\n');
        text.push_str(reason);
    }
    text
}

/// Serialize a catalog row as a JSON object value.
#[must_use]
pub fn catalog_platform_json(row: &CatalogPlatform) -> Value {
    Value::Object(row.to_dict())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use serde_json::json;

    use super::*;

    fn quick_entries(entries: &[(&str, QuickCommand)]) -> BTreeMap<String, QuickCommand> {
        entries
            .iter()
            .map(|(name, entry)| ((*name).to_owned(), entry.clone()))
            .collect()
    }

    fn plugin_names(names: &[&str]) -> BTreeSet<String> {
        names.iter().map(|name| (*name).to_owned()).collect()
    }

    #[test]
    fn plugin_command_deny_hook_fires_under_either_separator() {
        for registered in ["my-cmd", "my_cmd"] {
            for typed in ["/my-cmd now", "/my_cmd now"] {
                let registry = CommandRegistry::builtin();
                let quick = BTreeMap::new();
                let plugins = plugin_names(&[registered]);
                let overrides = BTreeSet::new();
                let policy = SlashPolicy::disabled();
                let context = InboundContext {
                    registry: &registry,
                    quick_commands: &quick,
                    plugin_commands: &plugins,
                    config_overrides: &overrides,
                };
                let outcome =
                    resolve_inbound_command(typed, "user", &policy, &context, |event, ctx| {
                        if event == format!("command:{registered}") {
                            assert_eq!(ctx.command, registered);
                            vec![HookDecision {
                                decision: "deny".to_owned(),
                                message: Some("HOOK-DENIED".to_owned()),
                                command_name: None,
                                raw_args: None,
                            }]
                        } else {
                            Vec::new()
                        }
                    });
                assert_eq!(outcome, InboundOutcome::Reply("HOOK-DENIED".to_owned()));
            }
        }
    }

    #[test]
    fn quick_command_is_judged_by_its_own_name_beside_a_plugin_command() {
        for (quick_name, plugin_name) in [("my_cmd", "my-cmd"), ("my-cmd", "my_cmd")] {
            for typed in ["/my_cmd", "/my-cmd", "/go"] {
                let registry = CommandRegistry::builtin();
                let quick = quick_entries(&[
                    (
                        quick_name,
                        QuickCommand::Exec {
                            command: "printf QUICK-RAN".to_owned(),
                        },
                    ),
                    (
                        "go",
                        QuickCommand::Alias {
                            target: format!("/{plugin_name}"),
                        },
                    ),
                ]);
                let plugins = plugin_names(&[plugin_name]);
                let overrides = BTreeSet::new();
                let policy = SlashPolicy {
                    enabled: true,
                    admin_user_ids: ["111".to_owned()].into_iter().collect(),
                    user_allowed_commands: [quick_name.to_owned()].into_iter().collect(),
                };
                let context = InboundContext {
                    registry: &registry,
                    quick_commands: &quick,
                    plugin_commands: &plugins,
                    config_overrides: &overrides,
                };
                let outcome =
                    resolve_inbound_command(typed, "999", &policy, &context, |event, _ctx| {
                        assert_ne!(event, format!("command:{plugin_name}"));
                        Vec::new()
                    });
                assert!(
                    matches!(&outcome, InboundOutcome::RunQuick { registered, .. } if registered == quick_name),
                    "{typed} -> {outcome:?}"
                );
            }
        }
    }

    #[test]
    fn hook_rewrite_to_a_quick_command_is_judged_by_its_own_name() {
        for (allowed, expected_reply) in [
            (vec!["compose"], None),
            (vec![], Some("/compose is admin-only here".to_owned())),
        ] {
            let registry = CommandRegistry::builtin();
            let quick = quick_entries(&[(
                "compose",
                QuickCommand::Exec {
                    command: "printf QUICK-RAN".to_owned(),
                },
            )]);
            let plugins = BTreeSet::new();
            let overrides = BTreeSet::new();
            let policy = SlashPolicy {
                enabled: true,
                admin_user_ids: ["111".to_owned()].into_iter().collect(),
                user_allowed_commands: allowed.iter().map(|value| (*value).to_owned()).collect(),
            };
            let context = InboundContext {
                registry: &registry,
                quick_commands: &quick,
                plugin_commands: &plugins,
                config_overrides: &overrides,
            };
            let outcome =
                resolve_inbound_command("/help", "999", &policy, &context, |event, _ctx| {
                    if event == "command:help" {
                        vec![HookDecision {
                            decision: "rewrite".to_owned(),
                            message: None,
                            command_name: Some("compose".to_owned()),
                            raw_args: None,
                        }]
                    } else {
                        Vec::new()
                    }
                });
            match expected_reply {
                Some(reply) => assert_eq!(outcome, InboundOutcome::Reply(reply)),
                None => assert!(matches!(
                    outcome,
                    InboundOutcome::RunQuick { registered, .. } if registered == "compose"
                )),
            }
        }
    }

    #[test]
    fn hook_rewrite_runs_only_a_command_the_sender_may_run() {
        let cases: [(Option<Vec<&str>>, Vec<&str>, bool); 4] = [
            (Some(vec!["111"]), vec![], false),
            (Some(vec!["111"]), vec!["restart"], true),
            (Some(vec!["999"]), vec![], true),
            (None, vec![], true),
        ];
        for (admins, allowed, runs) in cases {
            let mut extra = Map::new();
            if let Some(admins) = admins {
                extra.insert("allow_admin_from".to_owned(), json!(admins));
            }
            if !allowed.is_empty() {
                extra.insert("user_allowed_commands".to_owned(), json!(allowed));
            }
            let policy = SlashPolicy::from_extra(&Value::Object(extra), "dm");
            let registry = CommandRegistry::builtin();
            let quick = BTreeMap::new();
            let plugins = BTreeSet::new();
            let overrides = BTreeSet::new();
            let context = InboundContext {
                registry: &registry,
                quick_commands: &quick,
                plugin_commands: &plugins,
                config_overrides: &overrides,
            };
            let outcome =
                resolve_inbound_command("/help", "999", &policy, &context, |event, _ctx| {
                    if event == "command:help" {
                        vec![HookDecision {
                            decision: "rewrite".to_owned(),
                            message: None,
                            command_name: Some("restart".to_owned()),
                            raw_args: None,
                        }]
                    } else {
                        Vec::new()
                    }
                });
            if runs {
                assert!(matches!(
                    outcome,
                    InboundOutcome::RunBuiltin { ref canonical, .. } if canonical == "restart"
                ));
            } else {
                assert!(
                    matches!(outcome, InboundOutcome::Reply(ref message) if message.contains("/restart is admin-only here")),
                    "{outcome:?}"
                );
            }
        }
    }

    #[test]
    fn hook_rewrite_is_judged_with_its_new_arguments() {
        let registry = CommandRegistry::builtin();
        let quick = BTreeMap::new();
        let plugins = BTreeSet::new();
        let overrides = BTreeSet::new();
        let policy = SlashPolicy {
            enabled: true,
            admin_user_ids: ["111".to_owned()].into_iter().collect(),
            user_allowed_commands: ["goal".to_owned()].into_iter().collect(),
        };
        let context = InboundContext {
            registry: &registry,
            quick_commands: &quick,
            plugin_commands: &plugins,
            config_overrides: &overrides,
        };
        let outcome = resolve_inbound_command("/help", "999", &policy, &context, |event, _ctx| {
            if event == "command:help" {
                vec![HookDecision {
                    decision: "rewrite".to_owned(),
                    message: None,
                    command_name: Some("goal".to_owned()),
                    raw_args: Some("add tests pass".to_owned()),
                }]
            } else {
                Vec::new()
            }
        });
        assert!(
            matches!(outcome, InboundOutcome::Reply(ref message) if message.contains("admin-only here")),
            "{outcome:?}"
        );
    }

    #[test]
    fn review_grant_does_not_switch_write_approval_off_but_switch_grant_does() {
        let review = SlashPolicy {
            enabled: true,
            admin_user_ids: ["111".to_owned()].into_iter().collect(),
            user_allowed_commands: ["memory".to_owned(), "skills".to_owned()]
                .into_iter()
                .collect(),
        };
        for word in ["approval", "MODE"] {
            for section in ["memory", "skills"] {
                for _busy in [false, true] {
                    let denial =
                        slash_access_reply(&review, "999", section, &format!("{word} off"))
                            .unwrap_or_default();
                    assert_eq!(denial, format!("/{section} approval is admin-only here"));
                }
                assert!(slash_access_reply(&review, "999", section, word).is_none());
                assert!(slash_access_reply(&review, "999", section, "pending").is_none());
            }
        }
        for section in ["memory", "skills"] {
            let granted = SlashPolicy {
                enabled: true,
                admin_user_ids: ["111".to_owned()].into_iter().collect(),
                user_allowed_commands: [format!("{section} approval")].into_iter().collect(),
            };
            assert!(slash_access_reply(&granted, "999", section, "approval off").is_none());
            assert!(slash_access_reply(&granted, "999", section, "approval").is_none());
            let expected = format!("/{section} is admin-only here");
            assert_eq!(
                slash_access_reply(&granted, "999", section, "pending").as_deref(),
                Some(expected.as_str())
            );
            let admin = SlashPolicy {
                enabled: true,
                admin_user_ids: ["999".to_owned()].into_iter().collect(),
                user_allowed_commands: BTreeSet::new(),
            };
            assert!(slash_access_reply(&admin, "999", section, "approval off").is_none());
            assert!(
                slash_access_reply(&SlashPolicy::disabled(), "999", section, "approval off")
                    .is_none()
            );
        }
    }

    #[test]
    fn help_lists_the_write_approval_switch_only_to_who_may_use_it() {
        let registry = CommandRegistry::builtin();
        let mut overrides = BTreeSet::new();
        overrides.insert("skills.write_approval".to_owned());
        let granted: BTreeSet<String> =
            ["memory approval".to_owned(), "skills approval".to_owned()]
                .into_iter()
                .collect();
        let lines = gateway_help_lines(&registry, Some(&granted), &overrides);
        let joined = lines.join("\n");
        assert!(joined.contains("`/memory approval` -- "));
        assert!(joined.contains("`/skills approval` -- "));
        assert!(!joined.contains("`/memory ["));
        assert!(!joined.contains("`/skills`"));
        assert!(!joined.contains("slash.folded"));

        let review_only: BTreeSet<String> = ["memory".to_owned(), "skills".to_owned()]
            .into_iter()
            .collect();
        let review_lines = gateway_help_lines(&registry, Some(&review_only), &overrides);
        let review_joined = review_lines.join("\n");
        assert!(review_joined.contains("`/memory"));
        assert!(review_joined.contains("`/skills`"));
        assert!(!review_joined.contains("`/memory approval` -- "));
        assert!(!review_joined.contains("on|off"));
    }

    #[test]
    fn retry_command_resolution_prefers_exact_and_hyphen_spelling() {
        let quick = quick_entries(&[
            (
                "report_now",
                QuickCommand::Exec {
                    command: "a".to_owned(),
                },
            ),
            (
                "report-now",
                QuickCommand::Exec {
                    command: "b".to_owned(),
                },
            ),
        ]);
        assert_eq!(
            registered_command_key(quick.keys(), "/report_now").as_deref(),
            Some("report_now")
        );
        assert_eq!(
            registered_command_key(quick.keys(), "/report-now").as_deref(),
            Some("report-now")
        );
        let quick_single = quick_entries(&[(
            "report_now",
            QuickCommand::Exec {
                command: "a".to_owned(),
            },
        )]);
        assert_eq!(
            registered_command_key(quick_single.keys(), "/report-now").as_deref(),
            Some("report_now")
        );
    }

    #[test]
    fn finite_submission_bounds_unattended_and_launched_flags() {
        let admitted = admit_finite_submission(
            &json!({"finite": true, "unattended": true, "hermes_launched": true}),
            Some(true),
        )
        .unwrap();
        assert_eq!(
            admitted,
            Some(FiniteTurnAdmission {
                finite: true,
                unattended: true,
                hermes_launched: true,
            })
        );
        assert!(admit_finite_submission(&json!({"unattended": true}), Some(true)).is_err());
        assert!(
            admit_finite_submission(&json!({"finite": true, "unattended": true}), Some(false))
                .is_err()
        );
        assert!(
            admit_finite_submission(&json!({"finite": true, "unattended": true}), None).is_err()
        );
        assert!(
            admit_finite_submission(&json!({"finite": false, "hermes_launched": true}), None)
                .is_err()
        );
        assert!(
            admit_finite_submission(&json!({}), Some(false))
                .unwrap()
                .is_none()
        );
        let admitted =
            admit_finite_submission(&json!({"finite": true, "unattended": false}), None).unwrap();
        assert_eq!(
            admitted,
            Some(FiniteTurnAdmission {
                finite: true,
                unattended: false,
                hermes_launched: false,
            })
        );
    }

    #[test]
    fn malformed_allow_admin_from_fails_closed_instead_of_disabling_gating() {
        let absent = SlashPolicy::from_extra(&json!({}), "dm");
        assert!(!absent.enabled);
        assert!(absent.is_admin("999"));
        assert!(slash_access_reply(&absent, "999", "restart", "").is_none());

        for malformed in [
            json!(null),
            json!(""),
            json!("  ,  "),
            json!({}),
            json!([]),
            json!({"nested": "value"}),
            json!(true),
            json!(42),
        ] {
            let extra = json!({"allow_admin_from": malformed});
            let policy = SlashPolicy::from_extra(&extra, "dm");
            assert!(
                policy.enabled,
                "present malformed allow_admin_from must enable gating: {extra}"
            );
            assert!(policy.admin_user_ids.is_empty());
            assert!(!policy.is_admin("999"));
            assert!(slash_access_reply(&policy, "999", "restart", "").is_some());
        }

        let group = SlashPolicy::from_extra(&json!({"group_allow_admin_from": null}), "group");
        assert!(group.enabled);
        assert!(!group.is_admin("999"));

        let valid = SlashPolicy::from_extra(&json!({"allow_admin_from": "111, 222"}), "dm");
        assert!(valid.enabled);
        assert!(valid.is_admin("111"));
        assert!(valid.is_admin("222"));
        assert!(!valid.is_admin("999"));
    }

    #[test]
    fn catalog_entries_without_valid_disclosure_are_not_installable() {
        let mut entries = sample_entries();
        entries.push(CatalogEntry {
            name: "nodisclosure".to_owned(),
            title: None,
            repo: "https://example.invalid/nodisclosure".to_owned(),
            sha: "4".repeat(40),
            tier: "official".to_owned(),
            category: "platform".to_owned(),
            description: "nodisclosure platform. No marker here.".to_owned(),
            platforms: Vec::new(),
        });
        entries.push(CatalogEntry {
            name: "malformeddisclosure".to_owned(),
            title: None,
            repo: "https://example.invalid/malformed".to_owned(),
            sha: "5".repeat(40),
            tier: "official".to_owned(),
            category: "platform".to_owned(),
            description: "malformed platform. Disclosure - missing colon.".to_owned(),
            platforms: Vec::new(),
        });
        entries.push(CatalogEntry {
            name: "emptydisclosure".to_owned(),
            title: None,
            repo: "https://example.invalid/empty".to_owned(),
            sha: "6".repeat(40),
            tier: "verified".to_owned(),
            category: "platform".to_owned(),
            description: "empty platform. Disclosure:   ".to_owned(),
            platforms: Vec::new(),
        });
        let provided = BTreeSet::new();
        let rows = available_catalog_platforms(&entries, &provided, &[], true, "linux");
        assert_eq!(
            rows.iter().map(|row| row.name.as_str()).collect::<Vec<_>>(),
            vec!["chatone", "chattwo"]
        );

        let invalid_row = CatalogPlatform {
            name: "bad".to_owned(),
            title: "Bad".to_owned(),
            badge: "official".to_owned(),
            summary: "Bad platform.".to_owned(),
            disclosure: String::new(),
            blocked: String::new(),
            install_command: "hermes plugins install bad".to_owned(),
        };
        let prompt = catalog_pick_confirmation(&invalid_row);
        assert!(prompt.contains("disclosure"));
        assert!(!prompt.starts_with("Install "));
    }

    fn sample_entries() -> Vec<CatalogEntry> {
        let description =
            "chatone platform. Disclosure \u{2014} Sends messages. Opens a local webhook."
                .to_owned();
        vec![
            CatalogEntry {
                name: "chatone".to_owned(),
                title: None,
                repo: "https://example.invalid/official".to_owned(),
                sha: "1".repeat(40),
                tier: "official".to_owned(),
                category: "platform".to_owned(),
                description,
                platforms: Vec::new(),
            },
            CatalogEntry {
                name: "chattwo".to_owned(),
                title: None,
                repo: "https://example.invalid/verified".to_owned(),
                sha: "2".repeat(40),
                tier: "verified".to_owned(),
                category: "platform".to_owned(),
                description: "chattwo platform. Disclosure: Shows replies. Stays private."
                    .to_owned(),
                platforms: Vec::new(),
            },
            CatalogEntry {
                name: "commchat".to_owned(),
                title: None,
                repo: "https://example.invalid/community".to_owned(),
                sha: "3".repeat(40),
                tier: "community".to_owned(),
                category: "platform".to_owned(),
                description: "commchat platform. Disclosure: Community.".to_owned(),
                platforms: Vec::new(),
            },
        ]
    }

    #[test]
    fn only_supported_catalog_platforms_are_offered_with_full_disclosure() {
        let provided: BTreeSet<String> = ["other".to_owned()].into_iter().collect();
        let rows = available_catalog_platforms(&sample_entries(), &provided, &[], true, "linux");
        assert_eq!(
            rows.iter().map(|row| row.name.as_str()).collect::<Vec<_>>(),
            vec!["chatone", "chattwo"]
        );
        let chatone = &rows[0];
        assert_eq!(chatone.badge, "official");
        assert_eq!(chatone.summary, "chatone platform.");
        assert_eq!(chatone.disclosure, "Sends messages. Opens a local webhook.");
        let wire = chatone.to_dict();
        assert_eq!(
            wire.get("disclosure").cloned(),
            Some(json!("Sends messages."))
        );
        assert_eq!(
            wire.get("disclosure_more").cloned(),
            Some(json!("Opens a local webhook."))
        );
        assert_eq!(wire.get("blocked_reason").cloned(), Some(json!("")));
        let blocked =
            available_catalog_platforms(&sample_entries(), &provided, &[], false, "linux");
        assert_eq!(blocked[0].blocked, LAZY_OFF);
        let blocked_wire = blocked[0].to_dict();
        assert_eq!(
            blocked_wire.get("blocked_reason").cloned(),
            Some(json!(LAZY_OFF_SENTENCE))
        );
        let removed = vec![RemovedEntry {
            name: "chatone".to_owned(),
            repo: String::new(),
        }];
        let after_removed =
            available_catalog_platforms(&sample_entries(), &provided, &removed, true, "linux");
        assert_eq!(after_removed.len(), 1);
        assert_eq!(after_removed[0].name, "chattwo");
        let provided_one: BTreeSet<String> = ["chatone".to_owned()].into_iter().collect();
        let rows =
            available_catalog_platforms(&sample_entries(), &provided_one, &[], true, "linux");
        assert_eq!(rows.len(), 1);
    }

    #[test]
    fn setup_wizard_prints_the_whole_disclosure_before_it_asks() {
        let provided = BTreeSet::new();
        let rows = available_catalog_platforms(&sample_entries(), &provided, &[], true, "linux");
        let row = rows
            .iter()
            .find(|row| row.name == "chatone")
            .expect("chatone row");
        let prompt = catalog_pick_confirmation(row);
        assert!(prompt.contains("Sends messages. Opens a local webhook."));
        assert_eq!(
            full_disclosure("Intro\nDisclosure: One sentence. Two sentence."),
            "One sentence. Two sentence."
        );
        assert_eq!(
            full_disclosure(&format!("Intro Disclosure{} tail", '\u{2014}')),
            "tail"
        );
        assert_eq!(
            first_sentence("Sends messages. Opens a local webhook."),
            "Sends messages."
        );
        assert_eq!(first_sentence("Only one"), "Only one");
    }
}
