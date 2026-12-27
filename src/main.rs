//! Unified command-line entry point for the Hermes agent runtime.

#![forbid(unsafe_code)]

mod app;
mod backup_restore;
mod backup_results;
mod commands;
mod commands_extra;
mod delegation_notices;
mod doctor;
mod driver;
mod output;

#[cfg(test)]
mod cli_contract_tests;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{ArgAction, CommandFactory, Parser, Subcommand, ValueEnum};
use hermes_core::{ApprovalMode, HermesError, SecretScope, ThemeName};
use serde_json::json;
use tracing_subscriber::EnvFilter;

/// Hermes command-line arguments.
#[derive(Debug, Parser)]
#[command(
    name = "hermes",
    version,
    about = "Hermes Agent runtime, gateway, and terminal UI",
    propagate_version = true
)]
pub(crate) struct Cli {
    /// Override the Hermes home root.
    #[arg(long, env = "HERMES_HOME", global = true, value_name = "PATH")]
    pub(crate) home: Option<PathBuf>,

    /// Select a profile below the Hermes home root.
    #[arg(
        long,
        env = "HERMES_PROFILE",
        default_value = "default",
        global = true,
        value_name = "NAME",
        value_parser = parse_profile_name
    )]
    pub(crate) profile: String,

    /// Override the configured language model for this invocation.
    #[arg(long, global = true, value_name = "MODEL")]
    pub(crate) model: Option<String>,

    /// Override the configured provider, or filter `model list` results.
    #[arg(long, global = true, value_name = "PROVIDER")]
    pub(crate) provider: Option<String>,

    /// Override the TUI color theme.
    #[arg(long, global = true, value_parser = parse_theme, value_name = "THEME")]
    pub(crate) theme: Option<ThemeName>,

    /// Disable ANSI colors and chromatic TUI palettes (also respects `NO_COLOR`).
    #[arg(long, action = ArgAction::SetTrue, global = true)]
    pub(crate) no_color: bool,

    /// Emit structured JSON where the selected command supports it.
    #[arg(long, action = ArgAction::SetTrue, global = true)]
    pub(crate) json: bool,

    /// Run one headless prompt, or provide the prompt for `cron add`.
    #[arg(short = 'p', long, global = true, value_name = "TEXT")]
    pub(crate) prompt: Option<String>,

    /// Run one unattended scripted prompt (`-z`/`--oneshot`) and exit.
    #[arg(
        short = 'z',
        long = "oneshot",
        global = true,
        value_name = "TEXT",
        conflicts_with = "prompt"
    )]
    pub(crate) scripted_prompt: Option<String>,

    /// Override the tool approval policy for this invocation.
    #[arg(long, global = true, value_enum, value_name = "MODE")]
    pub(crate) approval: Option<ApprovalArgument>,

    /// Command to execute instead of the default chat interface.
    #[command(subcommand)]
    pub(crate) command: Option<Command>,
}

impl Cli {
    /// Return the headless prompt from either `--prompt` or the unattended
    /// `-z`/`--oneshot` scripted surface.
    pub(crate) fn headless_prompt(&self) -> Option<&str> {
        self.scripted_prompt.as_deref().or(self.prompt.as_deref())
    }

    /// Whether `-z`/`--oneshot` selected the unattended scripted surface.
    pub(crate) fn scripted_surface(&self) -> bool {
        self.scripted_prompt.is_some()
    }

    /// Return whether color output is disabled via `--no-color` or a non-empty `NO_COLOR` env var.
    pub(crate) fn effective_no_color(&self) -> bool {
        self.no_color || std::env::var_os("NO_COLOR").is_some_and(|value| !value.is_empty())
    }
}

/// Build a deterministic read-only inventory of declared command paths.
///
/// Keys are parent command paths rooted at `hermes` (for example
/// `hermes auth`); values are the sorted canonical child command names.
/// Option argument metadata is intentionally excluded from the inventory.
#[allow(dead_code)]
pub fn cli_command_tree() -> BTreeMap<String, Vec<String>> {
    fn visit(command: &clap::Command, path: &str, tree: &mut BTreeMap<String, Vec<String>>) {
        let mut children: Vec<String> = command
            .get_subcommands()
            .filter(|subcommand| subcommand.get_name() != "help")
            .map(|subcommand| subcommand.get_name().to_owned())
            .collect();
        children.sort_unstable();
        children.dedup();
        if !children.is_empty() {
            tree.insert(path.to_owned(), children);
        }
        for subcommand in command
            .get_subcommands()
            .filter(|subcommand| subcommand.get_name() != "help")
        {
            let child_path = format!("{path} {}", subcommand.get_name());
            visit(subcommand, &child_path, tree);
        }
    }

    let mut tree = BTreeMap::new();
    visit(&Cli::command(), "hermes", &mut tree);
    tree
}

/// Top-level Hermes commands.
#[derive(Debug, Subcommand)]
pub(crate) enum Command {
    /// Resume or create an interactive or single-turn chat session.
    Chat(ChatArguments),
    /// Inspect and select language models.
    #[command(subcommand)]
    Model(ModelCommand),
    /// Inspect the native tool registry.
    #[command(subcommand)]
    Tools(ToolsCommand),
    /// Inspect browsers and profiles available for real-profile browsing.
    #[command(subcommand)]
    Browser(BrowserCommand),
    /// Read and atomically mutate profile configuration.
    #[command(subcommand)]
    Config(ConfigCommand),
    /// Inspect configured local profiles without reading secrets.
    #[command(subcommand)]
    Profile(ProfileCommand),
    /// Inspect and revoke durable gateway pairing allowlist entries.
    #[command(subcommand)]
    Pairing(PairingCommand),
    /// Manage persisted chat sessions and backups.
    #[command(subcommand)]
    Sessions(SessionsCommand),
    /// Inspect and roll back shadow-git workspace checkpoints.
    #[command(subcommand)]
    Checkpoints(CheckpointsCommand),
    /// Show a concise, secret-free summary of installed tool interceptors.
    Hooks,
    /// Discover and manage reusable skills.
    #[command(subcommand)]
    Skills(SkillsCommand),
    /// Manage durable profile memory.
    #[command(subcommand)]
    Memory(MemoryCommand),
    /// Manage and preview scheduled jobs.
    #[command(subcommand)]
    Cron(CronCommand),
    /// Run or query the network gateway.
    #[command(subcommand)]
    Gateway(GatewayCommand),
    /// Serve Agent Client Protocol JSON-RPC 2.0 over stdio.
    Acp,
    /// List configured Model Context Protocol servers.
    #[command(subcommand)]
    Mcp(McpCommand),
    /// Run one read-only connected-app call for a script.
    #[command(subcommand)]
    Connectors(ConnectorsCommand),
    /// Manage OAuth 2.0 PKCE authorization and stored provider tokens.
    #[command(subcommand)]
    Auth(AuthCommand),
    /// Manage local capability-guarded plugins.
    #[command(subcommand)]
    Plugins(PluginsCommand),
    /// Manage persistent profile Kanban cards.
    #[command(subcommand)]
    Kanban(KanbanCommand),
    /// Manage isolated Git worktrees.
    #[command(subcommand)]
    Worktree(WorktreeCommand),
    /// Inspect and execute JSONL evaluation suites.
    #[command(subcommand)]
    Eval(EvalCommand),
    /// Run and inspect the external evolution binary.
    #[command(subcommand)]
    Evolve(EvolveCommand),
    /// Check for release updates verified by SHA-256, with downgrade protection
    #[command(subcommand)]
    Update(UpdateCommand),
    /// Inspect voice/media runtime readiness and streaming TTS chunking.
    #[command(subcommand)]
    Voice(VoiceCommand),
    /// Inspect and serve the React 19 web dashboard.
    #[command(subcommand)]
    Web(WebCommand),
    /// Import instructions, memory, skills, and MCP configuration from another
    /// agent home, or chat sessions from a Python Hermes `state.db`.
    Import(ImportArguments),
    /// Rewrite profile configuration left on retired xAI models.
    #[command(subcommand)]
    Migrate(MigrateCommand),
    /// Check the health of the active profile without exposing secrets.
    Doctor,
    /// Show a concise, secret-free summary of the active profile.
    Status,
    /// Create, verify, and restore secret-free profile backup bundles.
    #[command(subcommand)]
    Backup(BackupCommand),
    /// Initialize the profile layout, default configuration, and database.
    Setup,
    /// List, select, and preview TUI themes.
    #[command(subcommand)]
    Theme(ThemeCommand),
    /// Print binary, workspace crate, and toolchain metadata.
    Version,
}

/// Arguments for the `chat` command.
#[derive(Debug, clap::Args)]
pub(crate) struct ChatArguments {
    /// Resume this session ID, creating it when absent.
    #[arg(long, value_name = "ID")]
    pub(crate) session: Option<String>,

    /// Title assigned to a newly created session.
    #[arg(long, value_name = "TITLE")]
    pub(crate) title: Option<String>,

    /// Headless one-shot query alias for the global `--prompt` option.
    #[arg(
        short = 'q',
        long,
        value_name = "TEXT",
        conflicts_with_all = ["prompt", "scripted_prompt"]
    )]
    pub(crate) query: Option<String>,
}

/// Arguments for the `import` command.
///
/// Every flag defaults to the safe choice: the command plans a dry run, blocks
/// secret-bearing files, and never replaces existing targets unless asked.
///
/// The optional [`ImportCommand::Sessions`] subcommand can be invoked on its
/// own; the flat `hermes import --from <SOURCE> <SOURCE_DIR>` form behaves
/// exactly as before.
#[derive(Debug, clap::Args)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct ImportArguments {
    /// External agent home format to read.
    #[arg(long, value_enum, value_name = "SOURCE", default_value = "hermes")]
    pub(crate) from: ImportSourceArg,

    /// Path to the source agent home directory (required without a subcommand).
    #[arg(value_name = "SOURCE_DIR")]
    pub(crate) source_dir: Option<PathBuf>,

    /// Write the import; without this flag the command only prints the plan.
    #[arg(long)]
    pub(crate) apply: bool,

    /// Scrub detected secrets and import scrubbed copies instead of blocking their files.
    #[arg(long)]
    pub(crate) redact_secrets: bool,

    /// Replace target files that already exist.
    #[arg(long)]
    pub(crate) overwrite: bool,

    /// Emit a structured JSON summary.
    ///
    /// The root `--json` flag is global and therefore already selects JSON output
    /// for this subcommand; this field mirrors it for direct construction.
    #[arg(skip)]
    pub(crate) json: bool,

    /// Optional subcommand; `hermes import sessions --from <PATH>` imports an
    /// upstream Python Hermes `state.db` read-only.
    #[command(subcommand)]
    pub(crate) command: Option<ImportCommand>,
}

/// Subcommands of `hermes import`.
#[derive(Debug, Subcommand)]
pub(crate) enum ImportCommand {
    /// Import chat sessions and ordered transcripts from an upstream Python
    /// Hermes `state.db` without writing to it.
    Sessions(ImportSessionsArguments),
}

/// Subcommands of `hermes migrate`.
#[derive(Debug, Subcommand)]
pub(crate) enum MigrateCommand {
    /// Diagnose and (with `--apply`) rewrite references to xAI models
    /// retired on May 15, 2026.
    Xai {
        /// Rewrite the config in place; without this flag the command only
        /// prints the plan.
        #[arg(long)]
        apply: bool,

        /// Explicitly print the plan without rewriting, even without `--apply`.
        #[arg(long, conflicts_with = "apply")]
        dry_run: bool,

        /// Skip the automatic pre-migration backup copy.
        #[arg(long)]
        no_backup: bool,
    },
}

/// Arguments for `hermes import sessions`.
#[derive(Debug, clap::Args)]
pub(crate) struct ImportSessionsArguments {
    /// Path to the upstream Python Hermes `state.db` (opened strictly read-only).
    #[arg(long, value_name = "PATH")]
    pub(crate) from: PathBuf,
}

/// External agent home formats accepted by `hermes import --from`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum ImportSourceArg {
    /// A Hermes profile home.
    Hermes,
    /// A Claude Code home or project directory.
    #[value(name = "claude-code")]
    ClaudeCode,
    /// An OpenAI Codex home or project directory.
    Codex,
    /// A Cursor home or project directory.
    Cursor,
    /// An OpenClaw home.
    #[value(name = "openclaw")]
    OpenClaw,
}

impl ImportSourceArg {
    /// Convert into the ecosystem import source.
    pub(crate) const fn as_ecosystem(self) -> hermes_ecosystem::ImportSource {
        match self {
            Self::Hermes => hermes_ecosystem::ImportSource::HermesHome,
            Self::ClaudeCode => hermes_ecosystem::ImportSource::ClaudeCode,
            Self::Codex => hermes_ecosystem::ImportSource::Codex,
            Self::Cursor => hermes_ecosystem::ImportSource::Cursor,
            Self::OpenClaw => hermes_ecosystem::ImportSource::OpenClaw,
        }
    }
}

/// Model inspection and selection commands.
#[derive(Debug, Subcommand)]
pub(crate) enum ModelCommand {
    /// List catalog models, optionally using global `--provider` as a filter.
    List,
    /// Set the default model in `config.yaml`.
    Set {
        /// Catalog or provider-specific model identifier.
        model: String,
    },
    /// Show metadata for one model.
    Info {
        /// Catalog model identifier.
        model: String,
    },
}

/// Native registry commands.
#[derive(Debug, Subcommand)]
pub(crate) enum ToolsCommand {
    /// List registered native tools and their toolsets.
    List,
}

/// Real-profile browser inspection commands.
#[derive(Debug, Subcommand)]
pub(crate) enum BrowserCommand {
    /// List browsers and source profiles a real-profile launch could accept.
    Profiles,
}

/// Configuration commands.
#[derive(Debug, Subcommand)]
pub(crate) enum ConfigCommand {
    /// Print the complete redacted configuration.
    Show,
    /// Read one dot-separated configuration path.
    Get {
        /// Dot-separated key path.
        dot_path: String,
    },
    /// Set one dot-separated path and save atomically.
    Set {
        /// Dot-separated key path.
        dot_path: String,
        /// Scalar or JSON value.
        value: String,
    },
    /// Print the active profile's `config.yaml` path.
    Path,
}

/// Local profile inspection commands.
#[derive(Debug, Subcommand)]
pub(crate) enum ProfileCommand {
    /// List known local profiles and mark the active profile.
    List,
    /// Print the active profile name.
    Current,
    /// Show secret-free metadata for the active or named profile.
    Show {
        /// Optional profile name (defaults to the active profile).
        name: Option<String>,
    },
}

/// Durable gateway pairing allowlist commands.
#[derive(Debug, Subcommand)]
pub(crate) enum PairingCommand {
    /// List durable `gateway.allow_from` sender entries (pending codes are in-memory only).
    List {
        /// Filter entries to a single platform name (e.g. `telegram`, `webhook`).
        #[arg(long, value_name = "PLATFORM")]
        platform: Option<String>,
    },
    /// Remove a `platform:sender_id` entry from durable `gateway.allow_from` in `config.yaml`.
    Revoke {
        /// Platform name (e.g. `telegram`, `webhook`).
        platform: String,
        /// Platform-scoped sender identifier.
        sender_id: String,
    },
}

/// Secret-free profile backup bundle commands.
///
/// Backups never include `.env`, private keys, or `state.db`.
#[derive(Debug, Subcommand)]
pub(crate) enum BackupCommand {
    /// Create a SHA-256-verified JSON backup bundle without `.env` or `state.db`.
    Create {
        /// Destination file path written atomically with owner-only permissions.
        #[arg(long, value_name = "PATH")]
        output: PathBuf,
    },
    /// Verify schema, allowlist, sizes, and SHA-256 digests of a backup bundle.
    Verify {
        /// Path to the JSON backup bundle to verify.
        path: PathBuf,
    },
    /// Restore profile files and saved tool results from a backup bundle.
    Restore {
        /// Path to the JSON backup bundle to restore.
        path: PathBuf,
    },
}

/// Persisted session commands.
#[derive(Debug, Subcommand)]
pub(crate) enum SessionsCommand {
    /// List most recently updated sessions.
    List {
        /// Maximum number of sessions to return.
        #[arg(long, default_value_t = 50)]
        limit: usize,
    },
    /// Search persisted transcripts.
    Search {
        /// Full-text search query.
        query: String,
    },
    /// Show one session and its transcript.
    Show {
        /// Session identifier.
        id: String,
    },
    /// Rename a session.
    Rename {
        /// Session identifier.
        id: String,
        /// New human-readable title.
        title: String,
    },
    /// Delete a session and its transcript.
    Delete {
        /// Session identifier.
        id: String,
    },
    /// Fork a session and its transcript into a new root session.
    Fork {
        /// Source session identifier.
        id: String,
        /// Optional title override for the forked session.
        #[arg(long, value_name = "TITLE")]
        title: Option<String>,
    },
    /// Export a redacted session transcript as JSON or Markdown.
    Export {
        /// Session identifier.
        id: String,
        /// Output serialization format.
        #[arg(long, value_enum, default_value_t = SessionExportFormat::Json)]
        format: SessionExportFormat,
        /// Optional destination file path (writes to stdout when omitted).
        #[arg(long, value_name = "PATH")]
        output: Option<PathBuf>,
    },
    /// Compact a persisted session transcript to reclaim context window space.
    Compress {
        /// Session identifier.
        id: String,
    },
    /// Write a consistent SQLite backup to a destination path.
    Backup {
        /// Destination file path.
        dest: PathBuf,
    },
}

/// Workspace checkpoint commands.
#[derive(Debug, Subcommand)]
pub(crate) enum CheckpointsCommand {
    /// List workspace checkpoints recorded for a session.
    List {
        /// Session identifier.
        session_id: String,
    },
    /// Roll back the current workspace to a prior checkpoint (latest when omitted).
    Rollback {
        /// Session identifier.
        session_id: String,
        /// Optional checkpoint identifier; defaults to the latest checkpoint for the session.
        checkpoint_id: Option<String>,
    },
}

/// Skill lifecycle commands.
#[derive(Debug, Subcommand)]
pub(crate) enum SkillsCommand {
    /// Select enabled skills while keeping revoked rows as notices only.
    Configure,
    /// List discovered skills.
    List,
    /// Search skill names, descriptions, tags, and triggers.
    Search {
        /// Case-insensitive search query.
        query: String,
    },
    /// Show one skill and its full body.
    Show {
        /// Skill name.
        name: String,
    },
    /// Create a user skill.
    Create {
        /// Skill name.
        name: String,
        /// Human-readable description.
        #[arg(long)]
        description: String,
        /// Markdown skill body.
        #[arg(long)]
        body: String,
    },
    /// Remove a user skill.
    Remove {
        /// Skill name.
        name: String,
    },
    /// Search, audit, and install skills from the remote Skills Hub.
    ///
    /// Hermes no longer sources skills from skills.sh or ClawHub. Install
    /// supported skills by plain GitHub `owner/repo/skill` identifiers.
    #[command(subcommand)]
    Hub(SkillsHubCommand),
}

/// Remote Skills Hub commands.
#[derive(Debug, Subcommand)]
pub(crate) enum SkillsHubCommand {
    /// Search remote Skills Hub indices (skills.sh and ClawHub are refused).
    Search {
        /// Case-insensitive search query.
        query: String,
        /// Restrict results to one upstream Skills Hub source.
        #[arg(long, value_enum)]
        source: Option<SkillHubSourceArgument>,
        /// Register the index URL for the selected source.
        #[arg(long, value_name = "URL", requires = "source")]
        index_url: Option<String>,
    },
    /// Run the static security scanner over a local skill file or directory.
    Audit {
        /// Path to a `SKILL.md` file or skill directory.
        path: PathBuf,
    },
    /// Download, verify, audit, and atomically install a skill from the Skills Hub.
    ///
    /// Plain GitHub `owner/repo/skill` identifiers use the GitHub source;
    /// skills.sh and ClawHub identifiers are refused.
    Install {
        /// Exact skill slug or supported source identifier to install.
        name: String,
        /// Restrict lookup to one supported upstream Skills Hub source.
        #[arg(long, value_enum)]
        source: Option<SkillHubSourceArgument>,
        /// Register the index URL for the selected source.
        #[arg(long, value_name = "URL", requires = "source")]
        index_url: Option<String>,
        /// Replace an existing skill or reinstall a tracked skill (never overrides a dangerous audit verdict).
        #[arg(long)]
        force: bool,
        /// Force a refresh of the published revoked skills list first (bounded,
        /// ten seconds). An online install refreshes by default; the shipped
        /// and saved lists apply either way.
        #[arg(long)]
        refresh_revocation_list: bool,
    },
}

/// CLI selector for remote Skills Hub sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum SkillHubSourceArgument {
    /// Official curated Hermes registry.
    Official,
    /// GitHub community registry; resolves plain `owner/repo/skill` identifiers.
    #[value(name = "github")]
    GitHub,
    /// ClawHub ecosystem registry; excluded, so sourcing it is refused.
    #[value(name = "clawhub", alias = "claw_hub")]
    ClawHub,
    /// SkillsSh public index, also written `skills.sh`; excluded, so sourcing it is refused.
    #[value(
        name = "skills-sh",
        alias = "skillssh",
        alias = "skills.sh",
        alias = "skills_sh",
        alias = "skils-sh",
        alias = "skils.sh"
    )]
    SkillsSh,
}

impl SkillHubSourceArgument {
    /// Convert into the ecosystem source enum.
    pub(crate) const fn as_ecosystem(self) -> hermes_ecosystem::SkillHubSource {
        match self {
            Self::Official => hermes_ecosystem::SkillHubSource::Official,
            Self::GitHub => hermes_ecosystem::SkillHubSource::GitHub,
            Self::ClawHub => hermes_ecosystem::SkillHubSource::ClawHub,
            Self::SkillsSh => hermes_ecosystem::SkillHubSource::SkillsSh,
        }
    }

    /// The Skills Hub policy-layer source id this selector names.
    pub(crate) const fn policy_id(self) -> &'static str {
        match self {
            Self::Official => "official",
            Self::GitHub => "github",
            Self::ClawHub => "clawhub",
            Self::SkillsSh => "skills-sh",
        }
    }
}

/// Durable memory commands.
#[derive(Debug, Subcommand)]
pub(crate) enum MemoryCommand {
    /// List memories, optionally filtered by scope.
    List {
        /// Restrict results to one scope.
        #[arg(long, value_enum)]
        scope: Option<MemoryScopeArgument>,
    },
    /// Insert or replace a memory entry.
    Set {
        /// Memory visibility scope.
        #[arg(value_enum)]
        scope: MemoryScopeArgument,
        /// Scope-unique key.
        key: String,
        /// Memory body.
        content: String,
    },
    /// Delete a memory entry.
    Delete {
        /// Memory visibility scope.
        #[arg(value_enum)]
        scope: MemoryScopeArgument,
        /// Scope-unique key.
        key: String,
    },
    /// Search keys, content, and tags.
    Search {
        /// Case-insensitive search query.
        query: String,
    },
}

/// Scheduled job commands.
#[derive(Debug, Subcommand)]
pub(crate) enum CronCommand {
    /// List enabled and paused jobs.
    List,
    /// Create a scheduled job; global `--prompt` supplies its prompt.
    Add {
        /// Human-readable job name.
        name: String,
        /// Five-field expression, macro, or friendly schedule phrase.
        #[arg(long)]
        schedule: String,
    },
    /// Pause a job.
    Pause {
        /// Job identifier.
        id: String,
    },
    /// Resume a paused job.
    Resume {
        /// Job identifier.
        id: String,
    },
    /// Delete a job and its run history.
    Delete {
        /// Job identifier.
        id: String,
    },
    /// Execute a scheduled job immediately and record its run result.
    Run {
        /// Job identifier.
        id: String,
    },
    /// List recent runs for one job.
    Runs {
        /// Job identifier.
        id: String,
    },
    /// Preview upcoming UTC occurrences.
    Preview {
        /// Five-field expression, macro, or friendly schedule phrase.
        expression: String,
        /// Number of occurrences to preview.
        #[arg(long, default_value_t = 5, value_parser = clap::value_parser!(u16).range(1..=100))]
        count: u16,
    },
}

/// Network gateway commands.
#[derive(Debug, Subcommand)]
pub(crate) enum GatewayCommand {
    /// Serve HTTP and WebSocket APIs until interrupted.
    Serve {
        /// Override the configured bind address.
        #[arg(long, value_name = "ADDR")]
        bind: Option<String>,
        /// Override the configured TCP port.
        #[arg(long, value_parser = clap::value_parser!(u16).range(1..))]
        port: Option<u16>,
        /// Optional built React 19 dashboard directory to serve as SPA fallback.
        #[arg(long, env = "HERMES_WEB_DIST_DIR", value_name = "DIR")]
        web_dist_dir: Option<PathBuf>,
        /// Reject unknown or invalid `session.create` params with JSON-RPC `-32602`.
        #[arg(long, action = ArgAction::SetTrue)]
        strict_session_create: bool,
    },
    /// Query the configured gateway's `/healthz` endpoint.
    Health,
    /// List supported chat platforms, pairing status, and delivery ledger telemetry.
    Platforms {
        /// Restrict output to one canonical slug or alias.
        #[arg(long, value_name = "SLUG_OR_ALIAS")]
        platform: Option<String>,
    },
}

/// Model Context Protocol commands.
#[derive(Debug, Subcommand)]
pub(crate) enum McpCommand {
    /// List configured servers without exposing arguments or credentials.
    List,
    /// Add or overwrite a configured MCP server entry in `config.yaml`.
    Add(Box<McpAddArguments>),
    /// Remove a configured MCP server entry from `config.yaml`.
    Remove {
        /// Configured MCP server name.
        name: String,
    },
    /// Pin a tool's expected SHA-256 descriptor digest on a configured MCP server.
    Pin {
        /// Configured MCP server name.
        name: String,
        /// Remote tool name to pin.
        tool: String,
        /// 64-character SHA-256 hex digest (optional `sha256:` prefix).
        sha256: String,
    },
    /// Remove a pinned SHA-256 tool digest from a configured MCP server.
    Unpin {
        /// Configured MCP server name.
        name: String,
        /// Remote tool name to unpin.
        tool: String,
    },
}

/// Arguments for the `mcp add` command.
#[derive(Debug, clap::Args)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct McpAddArguments {
    /// Unique MCP server name.
    pub(crate) name: String,
    /// Transport protocol (`stdio`, `http`, `https`, or `sse`).
    #[arg(
        long,
        default_value = "stdio",
        value_name = "TRANSPORT",
        value_parser = parse_mcp_transport
    )]
    pub(crate) transport: String,
    /// Command binary for `stdio` transport (forbidden for HTTP transports).
    #[arg(long, value_name = "BIN")]
    pub(crate) command: Option<String>,
    /// Repeatable argument for `stdio` transport (forbidden for HTTP transports).
    #[arg(long = "arg", value_name = "ARG", allow_hyphen_values = true)]
    pub(crate) args: Vec<String>,
    /// Endpoint URL for `http`, `https`, or `sse` transport (forbidden for `stdio`).
    #[arg(long, value_name = "URL", conflicts_with_all = ["command", "args"])]
    pub(crate) url: Option<String>,
    /// Environment key whose scoped secret supplies the bearer token or stdio credential.
    #[arg(long, value_name = "ENV_KEY")]
    pub(crate) bearer_token_env: Option<String>,
    /// Allow trusted private or loopback endpoints (required for loopback `http://`).
    #[arg(long, action = ArgAction::SetTrue)]
    pub(crate) allow_private: bool,
    /// Require every discovered tool to have a preconfigured SHA-256 pin.
    #[arg(long, action = ArgAction::SetTrue)]
    pub(crate) require_pinned_tools: bool,
    /// Store the server as disabled (`enabled = false`).
    #[arg(long, action = ArgAction::SetTrue)]
    pub(crate) disabled: bool,
    /// Replace an existing MCP server with the same name.
    #[arg(long, action = ArgAction::SetTrue)]
    pub(crate) overwrite: bool,
}

/// Connected-app commands that do not need an interactive session.
#[derive(Debug, Subcommand)]
pub(crate) enum ConnectorsCommand {
    /// Run one read-only app call and print its result as JSON.
    ///
    /// For scripts: no model, no prompts, and no browser. Only tools labelled
    /// read-only run. Prints one JSON document. Exit codes: 0 result, 1 failed
    /// or refused, 2 bad usage, 3 sign-in needed.
    Call(ConnectorCallArguments),
}

/// Arguments for `connectors call`.
#[derive(Debug, clap::Args)]
pub(crate) struct ConnectorCallArguments {
    /// App, for example gmail, or `mcp:<server>` for a configured MCP server.
    pub(crate) connector: String,
    /// Tool to run, for example GMAIL_FETCH_EMAILS.
    pub(crate) tool: String,
    /// The tool's arguments as a JSON object.
    #[arg(
        long = "args",
        value_name = "JSON",
        default_value = "{}",
        value_parser = parse_connector_call_arguments
    )]
    pub(crate) call_args: serde_json::Value,
}

/// Parse `--args` as a JSON object, rejecting every other top-level shape.
fn parse_connector_call_arguments(raw: &str) -> Result<serde_json::Value, String> {
    let value: serde_json::Value =
        serde_json::from_str(raw).map_err(|error| format!("not valid JSON: {error}"))?;
    if !value.is_object() {
        return Err("must be a JSON object".to_owned());
    }
    Ok(value)
}

/// OAuth 2.0 authentication commands.
#[derive(Debug, Subcommand)]
pub(crate) enum AuthCommand {
    /// Build an SSRF-validated PKCE S256 authorization URL and CSRF state token.
    PkceUrl {
        /// Logical provider name (e.g. `github`, `openai`).
        provider: String,
        /// Provider OAuth authorization endpoint URL.
        #[arg(long, value_name = "URL")]
        authorize_url: String,
        /// Provider OAuth token endpoint URL.
        #[arg(long, value_name = "URL")]
        token_url: String,
        /// Public OAuth client identifier.
        #[arg(long, value_name = "ID")]
        client_id: String,
        /// Optional OAuth redirect URI.
        #[arg(long, value_name = "URL")]
        redirect_uri: Option<String>,
        /// Optional requested OAuth scopes (repeatable).
        #[arg(long = "scope", value_name = "SCOPE")]
        scopes: Vec<String>,
    },
    /// Show persisted OAuth token metadata without exposing secrets.
    Status {
        /// Optional logical provider name to inspect.
        provider: Option<String>,
    },
    /// Remove persisted OAuth tokens for a provider from the active profile.
    Logout {
        /// Logical provider name to clear.
        provider: String,
    },
}

/// Local plugin lifecycle commands.
#[derive(Debug, Subcommand)]
pub(crate) enum PluginsCommand {
    /// List installed plugins tracked in `plugins.lock.json`.
    List,
    /// Install a plugin from a local directory after manifest and SHA-256 verification.
    Install {
        /// Source plugin directory containing `plugin.json` or `plugin.yaml`.
        path: PathBuf,
    },
    /// Update an already-installed plugin from a local directory after manifest, name, and SHA-256 verification.
    Update {
        /// Installed plugin slug.
        name: String,
        /// Source plugin directory containing `plugin.json` or `plugin.yaml`.
        path: PathBuf,
    },
    /// Re-verify an installed plugin against its manifest and lockfile digest.
    Verify {
        /// Installed plugin slug.
        name: String,
    },
    /// Re-verify and enable an installed plugin.
    Enable {
        /// Installed plugin slug.
        name: String,
    },
    /// Disable an installed plugin in `plugins.lock.json`.
    Disable {
        /// Installed plugin slug.
        name: String,
    },
    /// Remove an installed plugin from disk and `plugins.lock.json`.
    Uninstall {
        /// Installed plugin slug.
        name: String,
    },
}

/// Persistent Kanban board commands.
#[derive(Debug, Subcommand)]
pub(crate) enum KanbanCommand {
    /// List cards on the profile Kanban board.
    List {
        /// Optional column filter (`backlog`, `in_progress`, `review`, `done`).
        #[arg(long, value_name = "COLUMN")]
        column: Option<String>,
    },
    /// Create a new card on the profile Kanban board.
    Create {
        /// Card title.
        title: String,
        /// Detailed card description.
        #[arg(long, default_value = "")]
        description: String,
        /// Initial column (`backlog`, `in_progress`, `review`, `done`).
        #[arg(long, default_value = "backlog")]
        column: String,
        /// Priority tier (`low`, `medium`, `high`, `critical`).
        #[arg(long, default_value = "medium")]
        priority: String,
        /// Optional assignee handle.
        #[arg(long)]
        assignee: Option<String>,
        /// Optional categorization labels (repeatable).
        #[arg(long = "label", value_name = "LABEL")]
        labels: Vec<String>,
    },
    /// Move an existing card to another workflow column.
    Move {
        /// Card UUID.
        id: String,
        /// Target column (`backlog`, `in_progress`, `review`, `done`).
        column: String,
    },
    /// Delete a card by ID.
    Delete {
        /// Card UUID.
        id: String,
    },
}

/// Isolated Git worktree commands.
#[derive(Debug, Subcommand)]
pub(crate) enum WorktreeCommand {
    /// List Git worktrees enriched with Hermes registry metadata.
    List {
        /// Optional Git repository root (defaults to the current workspace).
        #[arg(long, value_name = "PATH")]
        repo: Option<PathBuf>,
    },
    /// Create an isolated Git worktree on a new branch.
    Create {
        /// Logical worktree identifier.
        name: String,
        /// New branch name (defaults to `name`).
        #[arg(long, value_name = "BRANCH")]
        branch: Option<String>,
        /// Optional starting Git ref (defaults to `HEAD`).
        #[arg(long, value_name = "REF")]
        base: Option<String>,
        /// Optional Git repository root (defaults to the current workspace).
        #[arg(long, value_name = "PATH")]
        repo: Option<PathBuf>,
    },
    /// Remove an isolated Git worktree.
    Remove {
        /// Worktree identifier to remove.
        name: String,
        /// Pass `--force` to `git worktree remove`.
        #[arg(long, action = ArgAction::SetTrue)]
        force: bool,
        /// Optional Git repository root (defaults to the current workspace).
        #[arg(long, value_name = "PATH")]
        repo: Option<PathBuf>,
    },
    /// Prune stale worktree metadata and reconcile the registry.
    Prune {
        /// Optional Git repository root (defaults to the current workspace).
        #[arg(long, value_name = "PATH")]
        repo: Option<PathBuf>,
    },
}

/// Evaluation suite commands.
#[derive(Debug, Subcommand)]
pub(crate) enum EvalCommand {
    /// Load and execute a JSONL evaluation suite.
    Run {
        /// Path to the JSONL evaluation suite.
        suite: PathBuf,
        /// Maximum concurrent evaluation tasks.
        #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(usize))]
        concurrency: usize,
        /// Optional destination path for a JSON report.
        #[arg(long, value_name = "PATH")]
        out_json: Option<PathBuf>,
        /// Optional destination path for a JSONL report.
        #[arg(long, value_name = "PATH")]
        out_jsonl: Option<PathBuf>,
        /// Evaluate deterministically by echoing case prompts instead of calling a remote LLM.
        #[arg(long, action = ArgAction::SetTrue)]
        dry_run: bool,
    },
    /// Parse and inspect cases in a JSONL evaluation suite without executing them.
    Inspect {
        /// Path to the JSONL evaluation suite.
        suite: PathBuf,
    },
}

/// External evolution binary commands.
#[derive(Debug, Subcommand)]
pub(crate) enum EvolveCommand {
    /// Resolve the external binary and report readiness without running it.
    Status,
    /// Print the external binary version.
    Version,
    /// Verify and summarize the continuation manifest.
    Continuation,
    /// Validate a skill document or target suite.
    Validate {
        /// Skill document or target suite JSON file to validate.
        #[arg(long, value_name = "PATH")]
        file: PathBuf,
        /// Override the maximum skill size in characters.
        #[arg(long = "max-skill-size", value_name = "CHARS")]
        max_skill_size: Option<usize>,
    },
    /// Run an offline verification subcommand with safe file transport.
    Verify {
        /// Verification subcommand to run, for example `workload-reach`.
        #[arg(value_name = "COMMAND")]
        command: String,
        /// Arguments forwarded to the verification subcommand.
        #[arg(
            value_name = "ARG",
            trailing_var_arg = true,
            allow_hyphen_values = true,
            required = false
        )]
        args: Vec<String>,
    },
    /// Inspect one saved run directory.
    Report {
        /// Evolution run directory containing `metrics.json` and saved artifacts.
        #[arg(long = "run-dir", value_name = "PATH")]
        run_dir: PathBuf,
    },
    /// Run the skill workflow through the external binary.
    Skill {
        /// Skill name, directory path, or `SKILL.md` path.
        #[arg(long, value_name = "SKILL")]
        skill: String,
        /// Optional hermes-agent repository path used for skill discovery.
        #[arg(long = "hermes-path", value_name = "PATH")]
        hermes_path: Option<PathBuf>,
        /// Golden dataset path or output path for generated datasets.
        #[arg(long, value_name = "PATH")]
        dataset: Option<PathBuf>,
        /// Model identifier for the optimizer role.
        #[arg(long = "optimizer-model", value_name = "MODEL")]
        optimizer_model: Option<String>,
        /// Model identifier for the evaluation role.
        #[arg(long = "eval-model", value_name = "MODEL")]
        eval_model: Option<String>,
        /// Directory receiving run artifacts.
        #[arg(long = "output-dir", value_name = "PATH")]
        output_dir: Option<PathBuf>,
        /// Validate setup and return without running the optimizer.
        #[arg(long = "dry-run", action = ArgAction::SetTrue)]
        dry_run: bool,
        /// Overwrite the source skill after a significant improvement.
        #[arg(long, action = ArgAction::SetTrue)]
        apply: bool,
        /// Maximum optimization iterations.
        #[arg(long = "max-iterations", value_name = "N")]
        max_iterations: Option<usize>,
        /// Additional argument forwarded verbatim.
        #[arg(long = "arg", value_name = "ARG", allow_hyphen_values = true)]
        extra_args: Vec<String>,
    },
}

/// Self-update commands.
#[derive(Debug, Subcommand)]
pub(crate) enum UpdateCommand {
    /// Check a release manifest for available updates under strict SemVer downgrade protection.
    Check {
        /// Remote release manifest URL (SSRF-validated).
        #[arg(long, value_name = "URL")]
        manifest_url: Option<String>,
        /// Optional local release manifest JSON file to evaluate offline.
        #[arg(long, value_name = "PATH")]
        manifest_file: Option<PathBuf>,
        /// Explicitly allow evaluating release versions older than the current binary.
        #[arg(long, action = ArgAction::SetTrue)]
        allow_downgrade: bool,
        /// Trusted 64-character hex Ed25519 public key for release manifest signatures.
        #[arg(long, value_name = "HEX")]
        signing_key: Option<String>,
        /// Require a valid Ed25519 release manifest signature (the default).
        #[arg(long, action = ArgAction::SetTrue, conflicts_with = "allow_unsigned")]
        require_signature: bool,
        /// Explicitly allow unsigned release manifests without a trusted signing key.
        #[arg(long, action = ArgAction::SetTrue)]
        allow_unsigned: bool,
    },
}

/// Voice and speech runtime commands.
#[derive(Debug, Subcommand)]
pub(crate) enum VoiceCommand {
    /// Show voice mode defaults, audio formats, and provider key readiness.
    Status,
    /// Split text into sentence-aware streaming TTS chunks.
    Chunk {
        /// Input text to chunk for speech synthesis.
        text: String,
        /// Maximum characters per chunk.
        #[arg(long, default_value_t = hermes_media::DEFAULT_TTS_CHUNK_CHARS)]
        max_chars: usize,
    },
}

/// Web dashboard commands.
#[derive(Debug, Subcommand)]
pub(crate) enum WebCommand {
    /// Inspect React 19 dashboard build availability and gateway target settings.
    Status {
        /// Optional built dashboard directory override.
        #[arg(long, env = "HERMES_WEB_DIST_DIR", value_name = "DIR")]
        dist_dir: Option<PathBuf>,
    },
    /// Start `hermes-gateway` serving the React 19 web dashboard.
    Serve {
        /// Override the configured bind address.
        #[arg(long, value_name = "ADDR")]
        bind: Option<String>,
        /// Override the configured TCP port.
        #[arg(long, value_parser = clap::value_parser!(u16).range(1..))]
        port: Option<u16>,
        /// Override the built dashboard directory (defaults to `web/dist` or `/usr/share/hermes/web`).
        #[arg(long, env = "HERMES_WEB_DIST_DIR", value_name = "DIR")]
        dist_dir: Option<PathBuf>,
    },
}

/// TUI theme commands.
#[derive(Debug, Subcommand)]
pub(crate) enum ThemeCommand {
    /// List all supported themes.
    List,
    /// Set the persisted theme.
    Set {
        /// Theme name or alias.
        #[arg(value_parser = parse_theme)]
        theme: ThemeName,
    },
    /// Preview the selected theme's semantic palette roles.
    Preview,
}

/// CLI representation of the core approval mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum ApprovalArgument {
    /// Allow read-only operations automatically.
    Safe,
    /// Ask before elevated operations.
    Ask,
    /// Apply the balanced development policy.
    Smart,
    /// Disable interactive approval gating.
    Yolo,
}

impl ApprovalArgument {
    /// Convert into the workspace's persisted approval mode.
    pub(crate) const fn as_core(self) -> ApprovalMode {
        match self {
            Self::Safe => ApprovalMode::Safe,
            Self::Ask => ApprovalMode::Ask,
            Self::Smart => ApprovalMode::Smart,
            Self::Yolo => ApprovalMode::Yolo,
        }
    }
}

/// Output format supported by `hermes sessions export`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum SessionExportFormat {
    /// Structured redacted JSON payload.
    Json,
    /// Human-readable redacted Markdown transcript.
    Markdown,
}

/// CLI representation of a durable memory scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum MemoryScopeArgument {
    /// Agent working guidance.
    Agent,
    /// Durable user facts.
    User,
}

impl MemoryScopeArgument {
    /// Convert into the storage scope.
    pub(crate) const fn as_storage(self) -> hermes_storage::MemoryScope {
        match self {
            Self::Agent => hermes_storage::MemoryScope::Agent,
            Self::User => hermes_storage::MemoryScope::User,
        }
    }
}

/// Parse a supported theme identifier without panicking.
fn parse_theme(raw: &str) -> Result<ThemeName, String> {
    ThemeName::parse(raw)
        .ok_or_else(|| format!("unknown theme '{raw}'; expected dark, light, hc-dark, or hc-light"))
}

/// Parse a `--profile` / `HERMES_PROFILE` value as one safe path segment.
///
/// The profile name is joined below the Hermes home root, so anything that
/// could escape that root is rejected before parsing completes: NUL and
/// other control characters, `.` and `..` (and any name starting with `.` or
/// `-`, which clap could otherwise re-parse as a flag), and every rule the
/// shared [`hermes_core::paths::validate_profile_name`] enforces - the
/// exact `1..=64` ASCII `[A-Za-z0-9_-]` allowlist (no dots), no trailing
/// dots or spaces, and no Windows reserved device names in any casing. The
/// character allowlist is never duplicated here, so the parser and every
/// runtime consumer accept exactly the same names.
fn parse_profile_name(raw: &str) -> Result<String, String> {
    if raw.chars().any(char::is_control) {
        return Err("profile name must not contain control characters".to_owned());
    }
    if raw.starts_with('.') || raw.starts_with('-') {
        return Err("profile name must not start with '.' or '-'".to_owned());
    }
    hermes_core::paths::validate_profile_name(raw).map_err(|error| error.to_string())
}

/// Parse and canonicalize an MCP transport name without panicking.
fn parse_mcp_transport(raw: &str) -> Result<String, String> {
    let lower = raw.to_ascii_lowercase();
    if matches!(lower.as_str(), "stdio" | "http" | "https" | "sse") {
        Ok(lower)
    } else {
        Err("invalid MCP transport: expected stdio, http, https, or sse".to_owned())
    }
}

/// Install stderr logging before executing a parsed command.
fn init_tracing(no_color: bool) {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(io::stderr)
        .with_ansi(!no_color)
        .try_init();
}

/// Unix `EIO`, returned when a terminal's peer disappears.
#[cfg(unix)]
const UNIX_EIO: i32 = 5;

/// Return whether an error means stdout disappeared (closed pipe or terminal).
pub(crate) fn is_lost_stdout_error(error: &HermesError) -> bool {
    let HermesError::Io(io_err) = error else {
        return false;
    };
    if io_err.kind() == io::ErrorKind::BrokenPipe {
        return true;
    }
    #[cfg(unix)]
    {
        io_err.raw_os_error() == Some(UNIX_EIO)
    }
    #[cfg(not(unix))]
    {
        false
    }
}

/// Translate a command result into a process exit code, reporting real failures.
fn exit_code_for_command_result(cli: &Cli, result: hermes_core::HermesResult<i32>) -> ExitCode {
    match result {
        Ok(exit_code) => ExitCode::from(process_exit_code(exit_code)),
        Err(error) if is_lost_stdout_error(&error) => ExitCode::SUCCESS,
        Err(error) => {
            report_error(cli, &error);
            ExitCode::FAILURE
        }
    }
}

/// Print a redacted terminal error in text or JSON form.
fn report_error(cli: &Cli, error: &HermesError) {
    let message = format_error_message(cli, error);
    if cli.json {
        let _ = writeln!(io::stderr(), "{}", json!({ "error": message }));
    } else {
        let _ = writeln!(io::stderr(), "hermes: {message}");
    }
}

/// Redact a fatal error's text with the profile's secret scope for display.
///
/// Control or bidi marks can split a credential so the first redaction pass
/// misses it. ANSI/OSC sequences and Unicode bidi controls are stripped
/// between two redaction passes, reassembling the credential for the complete
/// redactor instead of emitting raw terminal escape payloads on stderr.
fn format_error_message(cli: &Cli, error: &HermesError) -> String {
    let scope = HermesHomeForError::resolve(cli)
        .and_then(|home| {
            let allow_env = home.profile() == hermes_core::DEFAULT_PROFILE;
            SecretScope::load(&home.env_file(), allow_env).ok()
        })
        .unwrap_or_else(SecretScope::in_memory);
    sanitize_fatal_error_text(&error.to_string(), &scope)
}

/// Apply two-pass profile redaction around terminal escape and bidi stripping.
fn sanitize_fatal_error_text(text: &str, secrets: &SecretScope) -> String {
    let redacted = output::redact_display_text(text, secrets);
    let stripped = strip_terminal_escape_sequences(&redacted);
    output::redact_display_text(&stripped, secrets)
}

/// Drop ANSI/OSC/CSI/DCS escape sequences, C0/C1 controls, and Unicode bidi or
/// invisible formatting characters from a fatal error before it reaches stderr.
fn strip_terminal_escape_sequences(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(character) = chars.next() {
        match character {
            '\u{1b}' => skip_escape_sequence(&mut chars),
            '\u{9b}' => skip_csi_sequence(&mut chars),
            '\u{90}' | '\u{98}' | '\u{9d}' | '\u{9e}' | '\u{9f}' => {
                skip_control_string(&mut chars);
            }
            other if other.is_control() || is_bidi_or_format_char(other) => {}
            other => output.push(other),
        }
    }
    output
}

/// Consume one ESC-prefixed sequence from the remaining character stream.
fn skip_escape_sequence(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    match chars.peek().copied() {
        Some('[') => {
            let _ = chars.next();
            skip_csi_sequence(chars);
        }
        Some(']' | 'P' | '^' | '_' | 'X') => {
            let _ = chars.next();
            skip_control_string(chars);
        }
        Some(next) if next.is_ascii() && ('\u{20}'..='\u{2f}').contains(&next) => {
            while chars
                .peek()
                .is_some_and(|peeked| peeked.is_ascii() && ('\u{20}'..='\u{2f}').contains(peeked))
            {
                let _ = chars.next();
            }
            if chars
                .peek()
                .is_some_and(|peeked| peeked.is_ascii() && ('\u{30}'..='\u{7e}').contains(peeked))
            {
                let _ = chars.next();
            }
        }
        Some(next) if next.is_ascii() && ('\u{30}'..='\u{7e}').contains(&next) => {
            let _ = chars.next();
        }
        Some('\u{9c}') => {
            let _ = chars.next();
        }
        _ => {}
    }
}

/// Consume a CSI sequence through its final byte.
fn skip_csi_sequence(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    for character in chars.by_ref() {
        if character.is_ascii() && ('\u{40}'..='\u{7e}').contains(&character) {
            break;
        }
        if character == '\r' || character == '\n' {
            break;
        }
    }
}

/// Consume an OSC/DCS/SOS/PM/APC string through BEL, ST, or a line break.
fn skip_control_string(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    while let Some(character) = chars.next() {
        match character {
            '\u{07}' | '\u{9c}' | '\r' | '\n' => break,
            '\u{1b}' => {
                if chars.peek() == Some(&'\\') {
                    let _ = chars.next();
                }
                break;
            }
            _ => {}
        }
    }
}

/// Whether `character` can reorder or hide terminal text.
///
/// This mirrors the TUI terminal sanitizer so a control, bidi mark, or other
/// invisible format character cannot split a credential past both redaction
/// passes in either the interactive or fatal-error path.
const fn is_bidi_or_format_char(character: char) -> bool {
    matches!(
        character,
        '\u{00AD}'
            | '\u{034F}'
            | '\u{0600}'..='\u{0605}'
            | '\u{061C}'
            | '\u{06DD}'
            | '\u{070F}'
            | '\u{0890}'..='\u{0891}'
            | '\u{08E2}'
            | '\u{115F}'..='\u{1160}'
            | '\u{17B4}'..='\u{17B5}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200F}'
            | '\u{2028}'..='\u{202E}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{206F}'
            | '\u{3164}'
            | '\u{FEFF}'
            | '\u{FFA0}'
            | '\u{FFF9}'..='\u{FFFB}'
            | '\u{110BD}'
            | '\u{110CD}'
            | '\u{13430}'..='\u{1343F}'
            | '\u{1BCA0}'..='\u{1BCA3}'
            | '\u{1D173}'..='\u{1D17A}'
            | '\u{E0000}'..='\u{E001F}'
            | '\u{E0020}'..='\u{E007F}'
    )
}

/// Small error-path helper that avoids exposing home-resolution failures.
struct HermesHomeForError;

impl HermesHomeForError {
    fn resolve(cli: &Cli) -> Option<hermes_core::HermesHome> {
        hermes_core::HermesHome::resolve(cli.home.as_deref(), Some(&cli.profile)).ok()
    }
}

fn process_exit_code(exit_code: i32) -> u8 {
    u8::try_from(exit_code).unwrap_or(1)
}

/// Run the selected command and translate its outcome into a process exit code.
#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    init_tracing(cli.effective_no_color());
    tracing::debug!(
        has_subcommand = cli.command.is_some(),
        "dispatching Hermes command"
    );

    // Do NOT hold `stdout.lock()` across async subcommands (`acp` and interactive TUI
    // perform their own stdout I/O via Tokio/Crossterm and would otherwise deadlock).
    let mut output = io::stdout();
    if let Some(Command::Connectors(command)) = &cli.command {
        return ExitCode::from(
            commands_extra::run_connectors_cli(&cli, command, &mut output).await,
        );
    }
    exit_code_for_command_result(&cli, commands::execute(&cli, &mut output).await)
}

#[cfg(test)]
mod command_result_tests {
    use super::*;

    fn cli() -> Cli {
        Cli::parse_from(["hermes", "version"])
    }

    fn io_error(kind: io::ErrorKind) -> HermesError {
        HermesError::Io(io::Error::new(kind, "test error"))
    }

    #[test]
    fn broken_pipe_is_a_lost_stdout_error() {
        let error = io_error(io::ErrorKind::BrokenPipe);
        assert!(is_lost_stdout_error(&error));
        assert_eq!(
            exit_code_for_command_result(&cli(), Err(error)),
            ExitCode::SUCCESS
        );
    }

    #[cfg(unix)]
    #[test]
    fn unix_eio_is_a_lost_stdout_error() {
        let error = HermesError::Io(io::Error::from_raw_os_error(UNIX_EIO));
        assert!(is_lost_stdout_error(&error));
        assert_eq!(
            exit_code_for_command_result(&cli(), Err(error)),
            ExitCode::SUCCESS
        );
    }

    #[test]
    fn other_io_and_config_errors_are_failures() {
        for error in [
            io_error(io::ErrorKind::PermissionDenied),
            io_error(io::ErrorKind::NotFound),
            HermesError::Config("test error".to_owned()),
        ] {
            assert!(!is_lost_stdout_error(&error));
            assert_eq!(
                exit_code_for_command_result(&cli(), Err(error)),
                ExitCode::FAILURE
            );
        }
    }

    #[test]
    fn successful_commands_pass_through_exit_codes() {
        assert_eq!(
            exit_code_for_command_result(&cli(), Ok(0)),
            ExitCode::SUCCESS
        );
        assert_eq!(
            exit_code_for_command_result(&cli(), Ok(2)),
            ExitCode::from(2)
        );
    }

    #[test]
    fn fatal_error_text_strips_esc_osc_bidi_and_redacts_a_reassembled_secret() {
        let secret = "opaque-fatal-error-secret-9988";
        let (head, tail) = secret.split_at(12);
        let mut scope = SecretScope::in_memory();
        assert!(scope.set("FATAL_ERROR_TEST_TOKEN", secret).is_ok());

        let raw = format!("request failed {head}\x1b[31m{tail}\x1b]0;title\x07\u{202E}\nnext line");
        let clean = sanitize_fatal_error_text(&raw, &scope);

        assert!(clean.contains("request failed"), "{clean}");
        assert!(!clean.contains(secret), "{clean}");
        assert!(!clean.contains(head) && !clean.contains(tail), "{clean}");
        assert!(!clean.contains('\x1b'), "{clean:?}");
        assert!(!clean.contains('\x07'), "{clean:?}");
        assert!(!clean.contains("title"), "{clean:?}");
        assert!(!clean.contains('\u{202E}'), "{clean:?}");
        assert!(
            !clean.chars().any(char::is_control),
            "fatal errors must be single-line control-free text: {clean:?}"
        );
    }

    #[test]
    fn fatal_error_text_strips_invisible_splitters_before_redaction() {
        let secret = "opaque-fatal-error-secret-9988";
        let (head, tail) = secret.split_at(12);
        let mut scope = SecretScope::in_memory();
        assert!(scope.set("FATAL_ERROR_TEST_TOKEN", secret).is_ok());

        for splitter in ['\u{034F}', '\u{180E}', '\u{E0000}'] {
            let raw = format!("request failed {head}{splitter}{tail}");
            let clean = sanitize_fatal_error_text(&raw, &scope);

            assert!(clean.contains("request failed"), "{clean}");
            assert!(!clean.contains(secret), "{clean}");
            assert!(!clean.contains(head) && !clean.contains(tail), "{clean}");
            assert!(!clean.contains(splitter), "{clean:?}");
        }
    }
}
