//! Gateway startup hygiene and fail-closed administrative policy primitives.
//!
//! These functions are deterministic and side-effect free. Environment maps
//! are explicit values rather than process-global state, session filters are
//! checked before a caller selects or mutates sessions, and terminal-facing
//! summaries contain measured token counts rather than inferred charges.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde_json::{Map, Value};

/// Security note for A2A no-token mode on hosts that cannot identify the
/// operating-system account owning a loopback connection.
pub const A2A_UNCHECKED_LOCAL_CALLERS_NOTE: &str = "With no token every account on this machine \
can send tasks: this OS has no unprivileged way to see which account owns a local connection. \
On a machine other people log into, set A2A_PEER_TOKENS or A2A_BEARER_TOKEN.";

fn normalized_env_name(name: &str) -> String {
    name.trim().to_ascii_uppercase()
}

fn is_starting_shell_credential(name: &str) -> bool {
    const KNOWN_CREDENTIALS: [&str; 24] = [
        "OPENAI_API_KEY",
        "OPENAI_CODEX_API_KEY",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_TOKEN",
        "OPENROUTER_API_KEY",
        "COMPATIBLE_API_KEY",
        "LOCAL_API_KEY",
        "TELEGRAM_BOT_TOKEN",
        "DISCORD_BOT_TOKEN",
        "SLACK_BOT_TOKEN",
        "SLACK_APP_TOKEN",
        "MATRIX_ACCESS_TOKEN",
        "A2A_BEARER_TOKEN",
        "A2A_PEER_TOKENS",
        "GH_TOKEN",
        "MODAL_TOKEN_SECRET",
        "VERCEL_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "EMAIL_PASSWORD",
        "WHATSAPP_APP_SECRET",
        "WHATSAPP_VERIFY_TOKEN",
        "MSGRAPH_CLIENT_STATE",
        "SIGNAL_WEBHOOK_TOKEN",
        "GOOGLE_CHAT_WEBHOOK_TOKEN",
    ];
    KNOWN_CREDENTIALS.contains(&name)
        || name.ends_with("_API_KEY")
        || name.ends_with("_BOT_TOKEN")
        || name.ends_with("_WEBHOOK_SECRET")
}

fn removed_from_starting_shell(name: &str) -> bool {
    const MISDIRECTING_ENV: [&str; 12] = [
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_CONFIG",
        "GIT_SSH_COMMAND",
        "GIT_EXEC_PATH",
        "PYTHONHOME",
        "PYTHONPATH",
        "BASH_ENV",
        "ENV",
        "NODE_OPTIONS",
        "RUSTC_WRAPPER",
        "RUSTC_WORKSPACE_WRAPPER",
    ];
    name.starts_with("HERMES_")
        || name.starts_with("LD_")
        || name.starts_with("DYLD_")
        || name.starts_with("GIT_CONFIG_")
        || MISDIRECTING_ENV.contains(&name)
        || is_starting_shell_credential(name)
}

/// Build the environment inherited by a gateway auto-started by the CLI.
///
/// Search paths and ordinary application settings remain inherited, as do
/// custom values Hermes cannot recognize as credentials. Provider keys, bot
/// tokens, launch-scoped `HERMES_*` settings, and variables that redirect tool
/// execution are removed. This makes the persisted starting-shell boundary
/// explicit without reading or changing the current process environment.
#[must_use]
pub fn cli_started_gateway_environment(
    starting_shell: &BTreeMap<String, String>,
) -> BTreeMap<String, String> {
    starting_shell
        .iter()
        .filter(|(name, _)| !removed_from_starting_shell(&normalized_env_name(name)))
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect()
}

/// Whether a name is eligible for per-client terminal environment passthrough.
///
/// Credential-looking names and every `HERMES_*` name are ignored even when an
/// operator includes them in `terminal.client_env_passthrough`.
#[must_use]
pub fn client_env_passthrough_allowed(name: &str) -> bool {
    let name = normalized_env_name(name);
    if name.is_empty() || name.starts_with("HERMES_") {
        return false;
    }
    ![
        "KEY",
        "TOKEN",
        "SECRET",
        "PASSWORD",
        "PASSWD",
        "AUTH",
        "CREDENTIAL",
        "CREDS",
        "PRIVATE",
        "COOKIE",
        "BEARER",
        "DSN",
        "WEBHOOK",
    ]
    .iter()
    .any(|marker| name.contains(marker))
}

/// Apply allowed per-client environment values to a gateway environment.
///
/// An allowed name absent from `client_environment` is explicitly removed, so
/// a later client cannot silently inherit the first shell's value. Ineligible
/// requested names leave the gateway environment unchanged.
pub fn apply_client_env_passthrough(
    gateway_environment: &mut BTreeMap<String, String>,
    client_environment: &BTreeMap<String, String>,
    requested_names: &[String],
) {
    for requested in requested_names {
        if !client_env_passthrough_allowed(requested) {
            continue;
        }
        if let Some(value) = client_environment.get(requested) {
            gateway_environment.insert(requested.clone(), value.clone());
        } else {
            gateway_environment.remove(requested);
        }
    }
}

fn slash_command_name(command: &str) -> &str {
    command
        .split_whitespace()
        .next()
        .unwrap_or_default()
        .trim_start_matches('/')
}

/// Decide access to a slash command under an optional admin allowlist.
///
/// `None` means the setting was absent or had no value, preserving the legacy
/// ungated behavior. `Some([])` and a list containing only blanks are explicit
/// policies with no administrators: only `user_allowed_commands` remains
/// available. Admins receive every command, and an empty sender never matches.
#[must_use]
pub fn slash_command_allowed(
    admin_list: Option<&[String]>,
    sender_id: &str,
    command: &str,
    user_allowed_commands: &[String],
) -> bool {
    let Some(admin_list) = admin_list else {
        return true;
    };
    let sender = sender_id.trim();
    if !sender.is_empty()
        && admin_list
            .iter()
            .any(|admin| !admin.trim().is_empty() && admin.trim() == sender)
    {
        return true;
    }
    let command = slash_command_name(command);
    !command.is_empty()
        && user_allowed_commands
            .iter()
            .any(|allowed| slash_command_name(allowed) == command)
}

/// Explain when A2A no-token mode cannot distinguish local OS accounts.
///
/// Linux has an owner check and emits no note. On other platforms, a configured
/// bearer or peer-token setting suppresses the warning because callers are then
/// authenticated. The platform value is injected to keep startup policy tests
/// independent of the host running them.
#[must_use]
pub fn a2a_unchecked_local_callers_note(
    platform: &str,
    token_configured: bool,
) -> Option<&'static str> {
    if token_configured || platform.trim().eq_ignore_ascii_case("linux") {
        None
    } else {
        Some(A2A_UNCHECKED_LOCAL_CALLERS_NOTE)
    }
}

/// One retired session-cost bound supplied by a caller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetiredSessionCostFilter {
    /// Original request-field spelling that was refused.
    pub name: String,
}

impl RetiredSessionCostFilter {
    /// Operator-safe explanation with replacement filters and a no-mutation
    /// guarantee suitable for returning before session selection starts.
    #[must_use]
    pub fn message(&self) -> String {
        format!(
            "{} was removed because Hermes cannot know what a session cost. No sessions were changed. Filter by tokens or age instead.",
            self.name
        )
    }
}

fn retired_cost_filter(name: &str) -> bool {
    let normalized = name.trim().to_ascii_lowercase().replace('-', "_");
    matches!(
        normalized.as_str(),
        "min_cost"
            | "max_cost"
            | "mincost"
            | "maxcost"
            | "min_cost_usd"
            | "max_cost_usd"
            | "minimum_cost"
            | "maximum_cost"
    )
}

/// Refuse retired cost bounds in programmatic as well as parsed session filters.
///
/// A non-null bound is refused even when its value is zero. Older clients that
/// send explicit nulls remain harmless. Ignoring a real bound would widen a
/// prune or deletion, so every recognized spelling fails before selection.
#[must_use]
pub fn refuse_retired_session_cost_filters(
    filters: &Map<String, Value>,
) -> Result<(), RetiredSessionCostFilter> {
    for name in filters.keys() {
        if retired_cost_filter(name) && filters.get(name).is_some_and(|value| !value.is_null()) {
            return Err(RetiredSessionCostFilter { name: name.clone() });
        }
    }
    Ok(())
}

/// Measured token totals suitable for a usage summary.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TokenUsageSummary {
    /// Provider-reported input tokens.
    pub input_tokens: u64,
    /// Provider-reported generated tokens.
    pub output_tokens: u64,
    /// Tokens read from a provider cache.
    pub cache_read_tokens: u64,
    /// Tokens written to a provider cache.
    pub cache_write_tokens: u64,
}

impl TokenUsageSummary {
    /// Sum all reported token categories without overflowing.
    #[must_use]
    pub const fn total_tokens(self) -> u64 {
        self.input_tokens
            .saturating_add(self.output_tokens)
            .saturating_add(self.cache_read_tokens)
            .saturating_add(self.cache_write_tokens)
    }
}

fn grouped_digits(number: u64) -> String {
    let mut remaining = number.to_string();
    let mut groups = Vec::new();
    while remaining.len() > 3 {
        let tail = remaining.split_off(remaining.len() - 3);
        groups.push(tail);
    }
    groups.push(remaining);
    groups.reverse();
    groups.join(",")
}

/// Format only measured token counts, with no prices or inferred dollar total.
#[must_use]
pub fn format_token_usage_summary(usage: TokenUsageSummary) -> String {
    format!(
        "Tokens: {} input, {} output, {} cache read, {} cache write ({} total)",
        grouped_digits(usage.input_tokens),
        grouped_digits(usage.output_tokens),
        grouped_digits(usage.cache_read_tokens),
        grouped_digits(usage.cache_write_tokens),
        grouped_digits(usage.total_tokens()),
    )
}

/// Interpretation of argument text following `/goal`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GoalCommand {
    /// Clear the active goal rather than starting replacement work.
    Clear,
    /// Report the current goal without modifying it.
    Status,
    /// Pause the active goal without replacing it.
    Pause,
    /// Resume the paused goal without replacing it.
    Resume,
    /// Continue the active goal with an optional argument.
    Continue(Option<String>),
    /// Wait for the active goal with an optional argument.
    Wait(Option<String>),
    /// Replace the goal with the contained objective.
    Set(String),
}

/// Parse the argument text following `/goal`.
///
/// `cancel` joins `clear`, `stop`, and `done` as an exact, case-insensitive
/// destructive control verb. Status, pause, resume, continue, and wait are
/// recognized from their first word, so trailing control arguments never
/// replace the active objective. Continue and wait retain their trimmed
/// optional argument.
#[must_use]
pub fn parse_goal_command(arguments: &str) -> GoalCommand {
    let arguments = arguments.trim();
    if arguments.is_empty() {
        return GoalCommand::Status;
    }
    if ["cancel", "clear", "stop", "done"]
        .iter()
        .any(|verb| arguments.eq_ignore_ascii_case(verb))
    {
        return GoalCommand::Clear;
    }
    let (verb, remainder) = arguments
        .split_once(char::is_whitespace)
        .map_or((arguments, ""), |(verb, remainder)| {
            (verb, remainder.trim())
        });
    let optional_argument = || (!remainder.is_empty()).then(|| remainder.to_owned());
    match verb.to_ascii_lowercase().as_str() {
        "status" | "show" => GoalCommand::Status,
        "pause" => GoalCommand::Pause,
        "resume" => GoalCommand::Resume,
        "continue" => GoalCommand::Continue(optional_argument()),
        "wait" => GoalCommand::Wait(optional_argument()),
        _ => GoalCommand::Set(arguments.to_owned()),
    }
}

/// Render the Codex account credits row using the provider's wire schema.
///
/// Unlimited wins even when `has_credits` is false. Without credits the row is
/// omitted. A hidden, malformed, zero, negative, or non-finite balance reads as
/// `available`; positive string or numeric balances are rounded half up and
/// labelled in credits, never dollars.
#[must_use]
pub fn codex_credits_balance_line(credits: Option<&Value>) -> Option<String> {
    let object = credits?.as_object()?;
    if object.get("unlimited").and_then(Value::as_bool) == Some(true) {
        return Some("Credits balance: unlimited".to_owned());
    }
    if object.get("has_credits").and_then(Value::as_bool) != Some(true) {
        return None;
    }
    let balance = match object.get("balance") {
        Some(Value::String(raw)) => raw.trim().parse::<f64>().ok(),
        Some(Value::Number(raw)) => raw.as_f64(),
        _ => None,
    };
    if let Some(value) = balance
        && value.is_finite()
        && value > 0.0
    {
        return Some(format!(
            "Credits balance: {} credits",
            (value + 0.5).floor()
        ));
    }
    Some("Credits balance: available".to_owned())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use serde_json::json;

    use super::*;

    fn environment(values: &[(&str, &str)]) -> BTreeMap<String, String> {
        values
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect()
    }

    #[test]
    fn cli_started_gateway_keeps_search_paths_but_drops_launch_credentials_and_redirects() {
        let inherited = cli_started_gateway_environment(&environment(&[
            ("PATH", "/custom/bin"),
            ("VIRTUAL_ENV", "/work/.venv"),
            ("DEPLOY_TARGET", "staging"),
            ("HTTPS_PROXY", "http://proxy.local"),
            ("SSH_AUTH_SOCK", "/tmp/agent.sock"),
            ("MYAPP_DB_PASSWORD", "custom-value-not-logged"),
            ("OPENAI_API_KEY", "synthetic-provider-key"),
            ("TELEGRAM_BOT_TOKEN", "synthetic-bot-token"),
            ("HERMES_YOLO_MODE", "1"),
            ("GIT_DIR", "/unexpected/repo"),
            ("PYTHONHOME", "/unexpected/python"),
        ]));
        for retained in [
            "PATH",
            "VIRTUAL_ENV",
            "DEPLOY_TARGET",
            "HTTPS_PROXY",
            "SSH_AUTH_SOCK",
            "MYAPP_DB_PASSWORD",
        ] {
            assert!(inherited.contains_key(retained), "lost {retained}");
        }
        for removed in [
            "OPENAI_API_KEY",
            "TELEGRAM_BOT_TOKEN",
            "HERMES_YOLO_MODE",
            "GIT_DIR",
            "PYTHONHOME",
        ] {
            assert!(!inherited.contains_key(removed), "retained {removed}");
        }
    }

    #[test]
    fn per_client_passthrough_uses_the_client_value_or_explicitly_unsets_it() {
        let mut gateway = environment(&[
            ("DEPLOY_TARGET", "staging"),
            ("OPENAI_API_KEY", "must-not-pass-through"),
        ]);
        apply_client_env_passthrough(
            &mut gateway,
            &environment(&[("DEPLOY_TARGET", "production")]),
            &["DEPLOY_TARGET".to_owned(), "OPENAI_API_KEY".to_owned()],
        );
        assert_eq!(
            gateway.get("DEPLOY_TARGET").map(String::as_str),
            Some("production")
        );
        assert!(gateway.contains_key("OPENAI_API_KEY"));
        apply_client_env_passthrough(
            &mut gateway,
            &BTreeMap::new(),
            &["DEPLOY_TARGET".to_owned()],
        );
        assert!(!gateway.contains_key("DEPLOY_TARGET"));
        assert!(!client_env_passthrough_allowed("HERMES_YOLO_MODE"));
        assert!(!client_env_passthrough_allowed("MYAPP_DB_PASSWORD"));
    }

    #[test]
    fn cli_started_gateway_drops_all_upstream_credentials_and_execution_hooks() {
        let blocked = [
            "GH_TOKEN",
            "EMAIL_PASSWORD",
            "ANTHROPIC_TOKEN",
            "MODAL_TOKEN_SECRET",
            "VERCEL_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
            "BASH_ENV",
            "ENV",
            "LD_AUDIT",
            "LD_PRELOAD",
            "DYLD_PRINT_LIBRARIES",
            "GIT_CONFIG_KEY_0",
            "GIT_CONFIG_VALUE_0",
            "GIT_CONFIG_PARAMETERS",
            "GIT_SSH_COMMAND",
            "GIT_EXEC_PATH",
            "PYTHONPATH",
        ];
        let starting_shell = blocked
            .iter()
            .map(|name| ((*name).to_owned(), "synthetic".to_owned()))
            .collect::<BTreeMap<_, _>>();
        let inherited = cli_started_gateway_environment(&starting_shell);
        for name in blocked {
            assert!(!inherited.contains_key(name), "retained {name}");
        }
    }

    #[test]
    fn per_client_passthrough_blocks_all_upstream_secret_substrings() {
        for name in [
            "DATABASE_DSN",
            "SLACK_WEBHOOK_URL",
            "AWS_CREDS",
            "MYSQL_PASSWD",
        ] {
            assert!(!client_env_passthrough_allowed(name), "allowed {name}");
        }
        assert!(client_env_passthrough_allowed("DEPLOY_TARGET"));
    }

    #[test]
    fn explicit_empty_admin_list_gates_with_no_admins() {
        let allowed = vec!["status".to_owned()];
        for admins in [Vec::new(), vec![String::new()], vec!["  ".to_owned()]] {
            assert!(!slash_command_allowed(
                Some(&admins),
                "999",
                "/restart",
                &allowed
            ));
            assert!(slash_command_allowed(
                Some(&admins),
                "999",
                "/status now",
                &allowed
            ));
        }
        let admins = vec!["42".to_owned()];
        assert!(slash_command_allowed(
            Some(&admins),
            "42",
            "/restart",
            &allowed
        ));
        assert!(slash_command_allowed(None, "999", "/restart", &allowed));
    }

    #[test]
    fn a2a_warning_appears_only_for_unchecked_non_linux_local_accounts() {
        assert_eq!(a2a_unchecked_local_callers_note("linux", false), None);
        assert_eq!(a2a_unchecked_local_callers_note("macos", true), None);
        assert_eq!(
            a2a_unchecked_local_callers_note("macos", false),
            Some(A2A_UNCHECKED_LOCAL_CALLERS_NOTE)
        );
        assert!(A2A_UNCHECKED_LOCAL_CALLERS_NOTE.contains("every account"));
        assert!(A2A_UNCHECKED_LOCAL_CALLERS_NOTE.contains("A2A_PEER_TOKENS"));
    }

    #[test]
    fn retired_cost_bounds_are_refused_even_programmatically_and_at_zero() {
        for name in [
            "min_cost",
            "max_cost",
            "min-cost",
            "maxCost",
            "max_cost_usd",
        ] {
            let mut filters = Map::new();
            filters.insert("source".to_owned(), json!("cli"));
            filters.insert(name.to_owned(), json!(0));
            let refusal = refuse_retired_session_cost_filters(&filters).unwrap_err();
            assert_eq!(refusal.name, name);
            assert!(refusal.message().contains("No sessions were changed"));
            assert!(refusal.message().contains("tokens or age"));
        }
        let harmless = json!({"source": "cli", "min_cost": null, "max_cost": null});
        assert_eq!(
            refuse_retired_session_cost_filters(harmless.as_object().unwrap()),
            Ok(())
        );
    }

    #[test]
    fn usage_summary_has_only_measured_token_counts() {
        let summary = format_token_usage_summary(TokenUsageSummary {
            input_tokens: 1_000,
            output_tokens: 500,
            cache_read_tokens: 100,
            cache_write_tokens: 50,
        });
        assert!(summary.contains("1,000 input"));
        assert!(summary.contains("500 output"));
        assert!(summary.contains("1,650 total"));
        assert!(!summary.contains('$'));
        assert!(!summary.to_ascii_lowercase().contains("cost"));
    }

    #[test]
    fn goal_cancel_clears_instead_of_replacing_the_goal() {
        for verb in ["cancel", "Cancel", "STOP", "done", "clear"] {
            assert_eq!(parse_goal_command(verb), GoalCommand::Clear);
        }
        assert_eq!(
            parse_goal_command("cancel this later"),
            GoalCommand::Set("cancel this later".to_owned())
        );
        assert_eq!(
            parse_goal_command("original objective"),
            GoalCommand::Set("original objective".to_owned())
        );
    }

    #[test]
    fn goal_control_verbs_never_replace_the_active_objective() {
        for arguments in ["", "status", "status now", "SHOW details"] {
            assert_eq!(parse_goal_command(arguments), GoalCommand::Status);
        }
        for arguments in ["pause", "PAUSE later"] {
            assert_eq!(parse_goal_command(arguments), GoalCommand::Pause);
        }
        for arguments in ["resume", "RESUME now"] {
            assert_eq!(parse_goal_command(arguments), GoalCommand::Resume);
        }
        assert_eq!(parse_goal_command("continue"), GoalCommand::Continue(None));
        assert_eq!(
            parse_goal_command("continue 30"),
            GoalCommand::Continue(Some("30".to_owned()))
        );
        assert_eq!(parse_goal_command("wait"), GoalCommand::Wait(None));
        assert_eq!(
            parse_goal_command("wait 123"),
            GoalCommand::Wait(Some("123".to_owned()))
        );
        assert_eq!(
            parse_goal_command("continue this later"),
            GoalCommand::Continue(Some("this later".to_owned()))
        );
    }

    #[test]
    fn codex_credit_wire_strings_render_in_credits_and_unlimited_wins() {
        assert_eq!(
            codex_credits_balance_line(Some(&json!({
                "has_credits": true, "unlimited": false, "balance": "12.5"
            })))
            .as_deref(),
            Some("Credits balance: 13 credits")
        );
        assert_eq!(
            codex_credits_balance_line(Some(&json!({
                "has_credits": false, "unlimited": true, "balance": null
            })))
            .as_deref(),
            Some("Credits balance: unlimited")
        );
        for credits in [
            json!({"has_credits": true, "balance": null}),
            json!({"has_credits": true, "balance": "not-a-number"}),
            json!({"has_credits": true, "balance": 0}),
        ] {
            assert_eq!(
                codex_credits_balance_line(Some(&credits)).as_deref(),
                Some("Credits balance: available")
            );
        }
        assert_eq!(
            codex_credits_balance_line(Some(&json!({"has_credits": true, "balance": 1234})))
                .as_deref(),
            Some("Credits balance: 1234 credits")
        );
        assert_eq!(
            codex_credits_balance_line(Some(&json!({"has_credits": false, "balance": "0"}))),
            None
        );
        assert_eq!(codex_credits_balance_line(None), None);
    }
}
